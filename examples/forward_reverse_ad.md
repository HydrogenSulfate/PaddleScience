# 反向模式与前向模式自动微分：以 PINN 为例

PINN 的损失里含有网络输出对输入坐标的导数，例如 $u_t$、$u_{xx}$、$u_{xxxx}$。
PaddleScience 默认用反向模式（`paddle.grad`）计算这些导数，高阶导数靠多次嵌套调用。
本文先说明两种模式的区别，用欧拉梁方程演示 Taylor-mode 前向的原理；然后介绍 PaddleScience 已经提供的前向求导选项 `use_jet` 怎么用，以及什么场景值得开启。

## 1. 两种模式在算什么

设网络是若干层的复合 $y = f_3(f_2(f_1(x)))$，由链式法则，整体 Jacobian 是各层 Jacobian 的乘积：

$$
J = J_3 \, J_2 \, J_1
$$

自动微分从不显式构造 $J$，而是把它和一个向量相乘。乘的方向不同，就是两种模式：

| | 前向模式（JVP） | 反向模式（VJP） |
|---|---|---|
| 计算 | $J v = J_3 (J_2 (J_1 v))$，从右往左乘 | $v^\top J = ((v^\top J_3) J_2) J_1$，从左往右乘 |
| 执行顺序 | 和前向计算同步，一层层往后传 | 先完整前向并保存中间结果，再从输出往回传 |
| 一次得到 | 所有输出对**一个输入方向**的导数 | **一个输出**对所有输入的导数 |
| 适合 | 输入少、输出多 | 输入多、输出少 |

神经网络训练时，损失是一个标量，参数有成千上万个，所以对参数求梯度一定用反向模式。
PINN 里对**输入坐标**求导的情况正好相反：输入只有 $t, x, y, z$ 中的几个，输出 $u, v, p$ 也只有几个，两种模式的单次代价接近。
真正拉开差距的是**高阶导数**。

## 2. 高阶导数：嵌套反向 vs Taylor 前向

### 2.1 嵌套反向

求 $u_{xxxx}$ 时，反向模式要调用 4 次 `paddle.grad`：

```python
d = u
for _ in range(4):
    d = paddle.grad(d, x, create_graph=True)[0]
```

每次 `create_graph=True` 都会把这一次反向传播本身记录成一张新的计算图，下一次求导要在这张更大的图上再反传。
所以图的规模随阶数大致按倍数增长，耗时和显存也一样。

### 2.2 Taylor-mode 前向

前向模式可以一次把高阶导数也带出来。做法是在每个中间量 $h$ 上，同时携带它沿 $x$ 方向的各阶 Taylor 系数：

$$
h_k = \frac{1}{k!}\frac{\partial^k h}{\partial x^k}, \quad k = 0, 1, \dots, K
$$

然后为每种层写出"系数怎么传播"的规则。对 PINN 最常见的 MLP，只需要两条：

- **线性层** $z = hW + b$：对每个系数都是线性的，$z_0 = h_0 W + b$，$z_k = h_k W$（$k \ge 1$）。
  $K+1$ 路数据可以拼成一个大矩阵，只做一次矩阵乘。
- **tanh 激活** $y = \tanh(z)$：令 $s = 1 - y^2$，由 $y' = s\,z'$ 和 $s' = -2yy'$ 可得递推

$$
y_k = \frac{1}{k}\sum_{j=1}^{k} j\, z_j\, s_{k-j}, \qquad
s_k = -\sum_{i=0}^{k} y_i\, y_{k-i} \quad (k \ge 1)
$$

输入端 $x_0 = x$，$x_1 = 1$，更高阶为 0。走完整个网络后，$u_{xxxx} = 4! \cdot u_4$。
整个过程是一次前向，算子数随 $K$ 大致按 $K^2$ 增长，没有嵌套的图。

### 2.3 "先前向再反向"指什么

高阶导数常推荐把两种模式组合使用，常见的有两种组合：

1. **PINN 训练：** 对输入坐标的导数用前向（Taylor-mode）算，对参数的梯度用反向算。
   前向部分产出的残差仍然是普通张量，最后调用一次 `loss.backward()` 就能拿到参数梯度。
   本文的例子和 PaddleScience 的 `use_jet` 都是这种配置。
2. **Hessian：** 先反向求梯度，再对梯度做前向求导，即 forward-over-reverse。JAX 的 `jax.hessian` 就是 `jacfwd(jacrev(f))`。
   内层反向一次得到所有一阶导，外层前向沿每个方向再求一次导，比反向套反向少保存一层图。

两种组合的共同点是：最外层对参数求导一定是反向；对少量输入坐标的高阶导数，用前向更合适。

## 3. 例子：欧拉梁方程

欧拉梁方程是 PaddleScience 中 `examples/euler_beam` 的案例：

$$
\frac{\partial^4 u}{\partial x^4} = \frac{q}{D}, \quad x \in [0, 1]
$$

它只有一个输入、一个输出，却需要四阶导数，正好能单独体现"高阶导数"这个因素。
网络与 `examples/euler_beam/conf/euler_beam.yaml` 相同：`MLP(("x",), ("u",), num_layers=3, hidden_size=20)`，激活为 tanh。

下面的代码为了讲清原理，手写了 2.2 节的递推。实际使用时不需要自己写，见第 4 节。

```python
import math
import time

import paddle

import ppsci

paddle.seed(42)
model = ppsci.arch.MLP(("x",), ("u",), num_layers=3, hidden_size=20)  # 与 euler_beam 相同
K = 4  # 欧拉梁方程需要 u_xxxx


def reverse_derivative(x, order=K):
    """反向模式：对 x 连续调用 order 次 paddle.grad。"""
    d = model.forward_tensor(x)
    for _ in range(order):
        d = paddle.grad(d, x, create_graph=True)[0]
    return d


def taylor_derivative(x, order=K):
    """前向模式（Taylor-mode）：一次前向同时传播 u 和它对 x 的 1~order 阶 Taylor 系数。

    jet[k] 表示归一化 Taylor 系数 (1/k!) * d^k(.)/dx^k。
    """
    jet = [x, paddle.ones_like(x)] + [paddle.zeros_like(x)] * (order - 1)
    layers = list(model.linears) + [model.last_fc]
    for i, linear in enumerate(layers):
        # 线性层对每个系数都是线性的：order+1 路数据拼起来做一次矩阵乘
        z = paddle.split(paddle.concat(jet, axis=0) @ linear.weight, order + 1, axis=0)
        z = [z[0] + linear.bias] + list(z[1:])  # bias 只加在 0 阶上
        if i == len(layers) - 1:
            return math.factorial(order) * z[order]
        # tanh 的 Taylor 递推：y = tanh(z)，s = 1 - y^2，y' = s * z'
        y = [paddle.tanh(z[0])]
        s = [1 - y[0] * y[0]]
        for k in range(1, order + 1):
            y.append(sum(j * z[j] * s[k - j] for j in range(1, k + 1)) / k)
            s.append(-sum(y[j] * y[k - j] for j in range(k + 1)))
        jet = y


def bench(fn, n=20):
    for _ in range(3):
        fn()
    paddle.device.synchronize()
    tic = time.perf_counter()
    for _ in range(n):
        fn()
    paddle.device.synchronize()
    return (time.perf_counter() - tic) / n * 1e3


def train_step(derivative_fn):
    def step():
        residual = derivative_fn() + 1.0  # 仅用于计时的残差
        (residual**2).mean().backward()
        model.clear_gradients()

    return step


if __name__ == "__main__":
    x = paddle.rand([100000, 1])
    x.stop_gradient = False

    a, b = reverse_derivative(x), taylor_derivative(x)
    print(f"u_xxxx 相对误差: {float((a - b).abs().max() / a.abs().max()):.1e}")

    print("阶数 | 反向: 求导 / 训练一步 (ms) | 前向: 求导 / 训练一步 (ms)")
    for k in range(1, K + 1):
        rev = lambda: reverse_derivative(x, k)  # noqa: E731
        fwd = lambda: taylor_derivative(x, k)  # noqa: E731
        print(
            f"{k}    | {bench(rev):5.2f} / {bench(train_step(rev)):5.2f}"
            f"              | {bench(fwd):5.2f} / {bench(train_step(fwd)):5.2f}"
        )
```

"训练一步"包含求导、计算损失、`backward()` 求参数梯度，也就是 2.3 节的第 1 种组合：坐标导数走前向，参数梯度走反向。

### 结果

A100 单卡，10 万个配点，Paddle 3.5（多次运行之间有 10%~20% 的波动）：

| 阶数 | 反向：求导 | 反向：训练一步 | 前向：求导 | 前向：训练一步 |
|---|---|---|---|---|
| 1 | 0.67 ms | 1.43 ms | 1.32 ms | 2.57 ms |
| 2 | 1.19 ms | 2.98 ms | 2.07 ms | 3.96 ms |
| 3 | 2.83 ms | 7.53 ms | 3.55 ms | 6.20 ms |
| 4 | 7.69 ms | 26.28 ms | 5.89 ms | **12.30 ms** |

- **正确性：** 两种方法的 $u_{xxxx}$ 相对误差 1.7e-6，参数梯度相对误差 7e-7，都是 fp32 的舍入误差。
- **阶数低时反向更快。** 一、二阶导数的反向图很小，Python 写的 Taylor 递推每层多出十几个小算子，反而更慢。
- **阶数越高，前向优势越大。** 嵌套反向的训练耗时随阶数从 1.43 ms 涨到 26.28 ms，涨了 18 倍；前向只涨了 4.8 倍。到四阶时前向快 2.1 倍，峰值显存从 3471 MiB 降到 2521 MiB，减少 27%。

## 4. 在 PaddleScience 中使用 `use_jet`

第 3 节的递推已经实现为 `ppsci.autodiff.jet`，并接入了 `ppsci.lambdify` 和 `Solver`。默认关闭，需要显式开启。

### 4.1 怎么开启

基于 Hydra 配置的案例，在命令行加一个参数：

```sh
python euler_beam.py use_jet=true
# 可以和静态图、CINN 一起用
python euler_beam.py use_jet=true to_static=True full_graph=True
```

也可以写进 yaml 的顶层：

```yaml
use_jet: true
```

不使用 `cfg` 时，给 `ppsci.solver.Solver(..., use_jet=True)` 传参；单独调用 `ppsci.lambdify` 时，传 `use_jet=True`。

### 4.2 开启后做了什么

1. **找出可以用 jet 的导数。** `lambdify` 构建时收集方程里"模型输出对模型输入的导数"，包括纯导数（如 `u__x__x__x__x`、`u__t`）和混合偏导（如 `u__x__x__y__y`）。
2. **规划求导方向。** 纯导数沿坐标轴传播；出现混合偏导时，再沿几个斜方向传播，然后用线性组合把混合偏导读出来，见 4.3 节。
3. **插入 `JetNode`。** 在节点序列最前面加一个 `JetNode`，它调用 `model.forward_jet`，一次前向就算出模型输出和所有需要的导数，写进 `data_dict`。后面的 `DerivativeNode`、`FusedDerivativeNode` 先查缓存，命中就不再调用 `paddle.grad`。
4. **省掉一次模型前向。** 训练、评估、可视化时，`ExpressionSolver` 原本会先单独调用一次 `model(...)`。如果这个约束的表达式里有该模型的 `JetNode`，就直接用 `JetNode` 算出的输出，不再重复前向。约束是 Python 函数（如 `lambda out: out["u"]`）或者没有开 `use_jet` 时，仍然照常调用模型。

jet 算不了的导数（例如 `(nu*u__x).diff(x)` 这类复合表达式的导数，或者不支持 jet 的模型的导数）照常走反向。

开启后，日志里会打印实际使用 jet 的导数和方向数，例如二维 Biharmonic 方程：

```text
ppsci MESSAGE: Use jet for derivatives of MLP: ['x__x__x__x', 'x__x__y__y', 'y__y__y__y'], 5 direction(s)
```

### 4.3 混合偏导：沿多个方向求导

Taylor-mode 一次只沿一个方向 $v$ 求导。沿 $v$ 的 $k$ 阶 Taylor 系数，是所有 $k$ 阶偏导的加权和：

$$
c_k(v) = \frac{1}{k!}\frac{d^k}{dt^k} u(x + t v)\Big|_{t=0} = \sum_{|\alpha| = k} \frac{v^\alpha}{\alpha!}\, \partial^\alpha u
$$

其中 $\alpha$ 是多重指标，例如二维 4 阶的 $\alpha = (2, 2)$ 对应 $u_{xxyy}$，$v^\alpha / \alpha! = \frac{v_x^2}{2!}\frac{v_y^2}{2!}$。沿坐标轴 $v = e_x$ 时，只剩下纯导数 $u_{xxxx}/4!$，这就是第 3 节的情况。

要得到混合偏导，就多取几个方向。二维 $k$ 阶偏导共有 $k+1$ 个，取 $k+1$ 个互不平行的方向就能列出一个 $(k+1) \times (k+1)$ 的线性方程组，解出每个偏导。系数矩阵只依赖方向，在构建期解好，运行时只是把各方向的 Taylor 系数做一次加权求和。

PaddleScience 对 $m$ 个变量、最高 $K$ 阶的混合偏导，取方向 $\{g / |g| : g_1 + \dots + g_m = K,\ g_i \ge 0\}$，共 $\binom{K+m-1}{m-1}$ 个。这组方向有三个好处：

- 包含坐标轴，所以纯导数仍然直接从坐标轴方向读出；
- 对每个 $k \le K$，方程组都可解，所以 $2 \sim K$ 阶的所有混合偏导一次全部得到；
- 系数矩阵的条件数小：二维 4 阶时最大约为 10，fp32 下的误差和纯导数处在同一量级。

例如二维 Biharmonic 方程 $u_{xxxx} + 2u_{xxyy} + u_{yyyy}$ 用 5 个方向：$e_x$、$e_y$，以及 $(3,1)$、$(1,1)$、$(1,3)$ 归一化后的三个斜方向。所有方向的 Taylor 系数堆叠在一起，每个线性层仍然只做一次矩阵乘。

**和 Forward Laplacian 的关系。** 只需要 Laplacian $\Delta u = \sum_i u_{x_i x_i}$ 时，可以沿 $D$ 个坐标轴各做一个二阶 jet，再把二阶系数相加。由于二阶系数在线性层、tanh 等规则里都是线性出现的（tanh 的规则是 $y_2 = \tanh'(z_0)\,z_2 + \tfrac{1}{2}\tanh''(z_0)\,z_1^2$，后一项只用到一阶系数），这 $D$ 路二阶系数可以在每一层提前合成一路，得到的就是 Forward Laplacian（Li et al., 2023）的规则 $\Delta y = \tanh'(z)\,\Delta z + \tanh''(z)\,|\nabla z|^2$。所以 Forward Laplacian 是"多方向 jet + 最高阶提前求和"的特例：每层携带 $D+2$ 路数据，而不是 $2D+1$ 路。

在 4 层隐藏层的 tanh MLP 上实测 Laplacian 残差的训练一步（A100，动态图），表中是每步耗时 / 峰值显存：

| 维度 $D$ | 隐藏层宽度 | 配点数 | 反向 | 多方向 jet | Forward Laplacian |
|---|---|---|---|---|---|
| 2 | 20 | 8000 | 6.73 ms / 29 MiB | 5.48 ms / 41 MiB | 4.80 ms / 36 MiB |
| 3 | 64 | 8000 | 9.29 ms / 114 MiB | 4.68 ms / 185 MiB | 4.15 ms / 138 MiB |
| 10 | 64 | 4096 | 23.98 ms / 166 MiB | 4.81 ms / 287 MiB | 4.22 ms / 156 MiB |
| 30 | 128 | 2048 | 67.85 ms / 472 MiB | 12.02 ms / 838 MiB | 6.15 ms / 402 MiB |

- 2～10 维时，Forward Laplacian 比多方向 jet 快 13%～14%；30 维时快 1.95 倍，峰值显存不到多方向 jet 的一半。
- 多方向 jet 每一行都比反向快，但峰值显存更高：每层要同时保存多路 Taylor 系数和 tanh 递推的中间张量，供最后对参数反向时使用。

PaddleScience 的 PINN 案例大多是 1～3 维，所以目前统一使用多方向 jet，它能处理任意混合偏导及其线性组合；高维问题再考虑 Forward Laplacian 这类针对单个算子的专用规则。

### 4.4 什么时候会自动退回反向模式

`use_jet=true` 只是允许使用 jet。下面这些情况会自动退回反向模式，结果和不开启时一致，程序不会因此报错：

| 情况 | 日志提示 |
|---|---|
| 模型的最高阶导数小于 3（一、二阶时反向通常更快，见第 3 节） | `Skip jet for MLP as its highest derivative order(2) < 3, reverse mode is used.` |
| 模型没有实现 `forward_jet`，例如 `ModifiedMLP` | `ModifiedMLP does not support jet(it has no jet_supported method), its derivatives are still computed by reverse mode.` |
| 模型用了 jet 不支持的配置 | 同样带原因，例如 `MLP does not support jet(activation Stan is not supported), ...` |

目前 `MLP` 和 `PirateNet` 实现了 `forward_jet`。它们的下列配置会被判定为不支持，警告里会写明是哪一条：

- 激活函数不在 tanh、sigmoid、silu、sin、cos、siren、identity 之内，例如 gelu、stan；
- 注册了输入或输出变换（`register_input_transform`、`register_output_transform`）；
- 设置了 `input_dim` 或 `output_dim`，导致输入、输出的列数和 `input_keys`、`output_keys` 对不上；
- 子类重写了 `forward` 或 `forward_tensor`。

**输出变换可以改写进方程。** 注册了输出变换的模型不能用 jet，因为 jet 只对网络本身做 Taylor 展开。如果输出变换是"硬约束"型的试探解（trial solution，让解自动满足边值），可以把它写成 sympy 表达式传给方程，再对整个表达式求导，导数的阶数不变，jet 就能用。`examples/gpinn/poisson_1d.py` 就是这么做的：

```python
def trial_solution(invar: str, outvar: str) -> sp.Basic:
    x = sp.symbols(invar)
    n = sp.Function(outvar)(x)                        # n 是网络输出
    return x + sp.tanh(x) * sp.tanh(sp.pi - x) * n

u_trial = trial_solution(invar, outvar)
equation = {"gPINN": gPINN1D(invar, u_trial)}         # 方程内部对 u_trial 求导
```

同一个 sympy 对象还能直接当 `output_expr` 用，不用再写一份 Python 实现：

```python
ppsci.validate.GeometryValidator({outvar: u_trial}, ...)   # Solver 会自动 lambdify
```

此时 `u` 不再是模型输出，而是网络输出，所以 `solver.predict` 的 `expr_dict` 里要传 `ppsci.lambdify(u_trial, model)`（`predict` 不会替调用方转换 sympy 表达式）。

另外，在 `Solver` 里，只有写成 sympy 表达式的方程才会经过 `lambdify`。用 Python 函数写的约束（例如 `euler_beam.py` 里边界条件的 `lambda`，内部直接调用 `jacobian`、`hessian`）不受 `use_jet` 影响，仍用反向模式。

### 4.5 实测效果

以下数据在 A100 单卡上用案例脚本测得，统计 Solver 日志里的每步耗时 `batch_cost`（中位数）。动态图下的耗时容易受同机其他任务和主进程所在 CPU 核的影响，所以每次只跑一个任务，并把进程固定在 GPU 所在 NUMA 节点的空闲核上。峰值显存统计的是 `Solver.train()` 期间的 `max_memory_allocated`。

**euler_beam（四阶，100 个配点）：** 每组跑 3 次。

| | 反向 | `use_jet=true` |
|---|---|---|
| 动态图每步耗时 | 26.0 ms | 15.7 ms（快 1.66 倍） |
| to_static + CINN 每步耗时 | 4.65 ms | 3.28 ms（快 1.42 倍） |
| 动态图峰值显存 | 1.64 MiB | 0.52 MiB |
| CINN 峰值显存 | 1.57 MiB | 0.56 MiB |

训练 1000 个 epoch 后，两种方式的 loss 和 L2Rel 处在同一水平。这个案例只有 PDE 约束走 jet，边界条件里的三阶导仍是反向。

**biharmonic2d（二维四阶，含混合偏导 $u_{xxyy}$，8000 个内部配点）：** 统计默认配置中 1000 个 epoch 的 Adam 阶段（不含之后的 L-BFGS 阶段），每组跑 2 次。

| | 反向 | `use_jet=true` |
|---|---|---|
| 动态图每步耗时 | 147.3 ms | 72.2 ms（快 2.04 倍） |
| to_static + CINN 每步耗时 | 33.9 ms | 22.1 ms（快 1.53 倍） |
| 动态图峰值显存 | 561 MiB | 249 MiB（低 56%） |
| CINN 峰值显存 | 540 MiB | 248 MiB（低 54%） |
| CINN 首个 iter 耗时（含编译） | 176 s | 93 s |

1000 个 epoch 后四组的 loss 完全相同（0.01913）。这个案例的 9 个约束里，只有内部点的 PDE 残差走 jet，8 个边界约束是 Python 函数，仍然走反向。单看 PDE 残差这一项，训练一步从 86.0 ms 降到 15.4 ms（动态图），从 10.6 ms 降到 2.0 ms（CINN）。

混合偏导改用多方向 jet 之前，$u_{xxyy}$ 要在 jet 的输出上再反向求两次导。按同样的方法测得，那时 to_static + CINN 下开启 `use_jet` 只快 1.23 倍，峰值显存反而比反向高 33%，首个 iter 耗时从 178 s 增加到 266 s；单看 PDE 残差这一项，动态图下开启 `use_jet` 反而慢 10%。

**allen_cahn_causal（二阶）：** 最高只有二阶导，开启 `use_jet` 后会自动退回反向，耗时和显存与不开启时相同。为了验证阈值的合理性，我们把阈值临时改成 1，强制使用 jet：

| | 反向 | 强制 jet |
|---|---|---|
| 动态图每步耗时 | 8.89 ms | 9.78 ms（慢 10%） |
| to_static + CINN 每步耗时 | 4.11 ms | 4.47 ms（慢 9%） |
| 动态图峰值显存 | 152.2 MiB | 232.1 MiB（高 52%） |
| CINN 峰值显存 | 227.8 MiB | 206.0 MiB（低 10%） |

二阶时 jet 在速度上不占优，动态图下显存也更高：每层激活要同时携带多路 Taylor 系数，tanh 的递推还会产生一批中间张量，这些都要保存到最后的参数反向。

**多输出、多方向的二阶方程，jet 仍可能更快。** 二维非定常 NS（`examples/cylinder/2d_unsteady` 的网络和方程，28 万配点）需要 u、v、p 对 t、x、y 的一阶导和对 x、y 的二阶导。我们通过 `lambdify` 强制使用 jet、并跳过多余的模型前向，在动态图下测得训练一步从 106.5 ms 降到 76.7 ms，峰值显存从 12159 MiB 降到 10680 MiB，残差相对误差 5e-6。
原因是反向模式要调用 7 次 `paddle.grad`，而 jet 的六路数据共享同一次矩阵乘。
这类方程目前仍会按阈值走反向；如果你的方程也是多输出、多方向，可以像 allen_cahn_causal 那样，临时把 `ppsci/utils/symbolic.py` 里的阈值 `_JET_MIN_ORDER` 改成 1，自己测一下。

### 4.6 建议

- **三阶及以上导数（梁、板、KdV、Kuramoto–Sivashinsky 等）建议开启。** 含混合偏导的高阶方程（如二维 Biharmonic）同样适用。先对比几百步的 loss 和最终指标，确认和反向一致后再长时间训练。
- **一、二阶方程不用开启**，开了也会自动退回反向。
- **sin、sigmoid 激活的高阶方程只能用 jet。** Paddle 没有 `sin`、`cos`、`sigmoid` 的四阶反向算子（报错 `sin_triple_grad doesn't have any grad op`）。训练时还要在导数上再对参数反向一次，所以用嵌套反向时，三阶导数方程就训练不了。jet 只用到这些算子的一阶反向，所以可以训练。
- **训练轨迹可能不完全相同。** jet 和反向的数值结果只差 fp32 舍入误差（相对误差 1e-7 量级），但这类误差会在训练中累积。在 allen_cahn_causal 上强制使用 jet 时，同一个 seed 下我们观察到过一次训练落入更差的区域，换一个 seed 则和反向一致。

## 5. `paddle.incubate.autograd.jvp` 能不能用

`jvp` 在动态图下用 double-backward trick 实现（`paddle/incubate/autograd/functional.py` 的 `_double_backward_trick`）：

```python
ys_grad = zeros_like(ys)              # 一个占位的 cotangent
xs_grad = grad(ys, xs, ys_grad)       # 第 1 次反向：得到 v^T J，它是 ys_grad 的线性函数
return grad(xs_grad, ys_grad, v)      # 第 2 次反向：对 ys_grad 求导，得到 J v
```

它的**结果**和前向模式一样，但**计算**是两次反向，还要保存第一次反向的图。实测（同样的网络和 10 万配点）：

| | `paddle.grad` | `jvp` |
|---|---|---|
| 一阶导 | 0.57 ms | 1.01 ms |
| 二阶导（嵌套两次） | 1.17 ms | 2.96 ms |
| 四阶导（嵌套四次） | 7.39 ms | 32.40 ms |
| $u_{xx}$，forward-over-reverse | 1.54 ms（反向套反向） | 2.90 ms |

每一行 `jvp` 都更慢，四阶时慢 4.4 倍，因为每嵌套一层，要反传的图就多一倍。
Paddle 里真正的前向模式是 `paddle.incubate.autograd.forward_grad`，它只能在静态图加 `enable_prim()` 下使用。在 Paddle 3.5（PIR 静态图）上，即使是一个 `tanh` 也调用失败（`RuntimeError: Variable in inputs and targets should exist in current block`）。
所以 PaddleScience 没有用这两个 API，而是在 `ppsci.autodiff.jet` 里为每种层写了系数传播规则。

## 6. 实现结构与后续工作

### 6.1 代码在哪里

| 位置 | 内容 |
|---|---|
| `ppsci/autodiff/jet.py` | `Jet` 数据结构和各种层的系数传播规则：线性层（含 `WeightNormLinear`、`RandomWeightFactorization`）、加减乘、拼接、tanh / sigmoid / sin / cos 激活、周期嵌入、Fourier 嵌入；`Plan`、`make_plan` 负责选取求导方向，并给出从各方向 Taylor 系数读出混合偏导的权重 |
| `ppsci/arch/mlp.py` | `MLP`、`PirateNet` 的 `forward_jet` 和 `jet_supported` |
| `ppsci/utils/symbolic.py` | `JetNode`，以及 `lambdify(use_jet=...)` 里收集纯导数和混合偏导、插入 `JetNode` 的逻辑 |
| `ppsci/utils/expression.py` | 有 `JetNode` 时跳过多余的模型前向 |
| `ppsci/solver/solver.py`、`ppsci/utils/config.py` | `use_jet` 配置项 |

多个方向时，`Jet` 把各方向、各阶的 Taylor 系数堆叠在一起，每个线性层只做一次二维矩阵乘。在 CINN 下，二维矩阵乘的反向拆分（prim）比批量矩阵乘快得多。

### 6.2 给其他模型添加 jet 支持

要让自定义模型使用 jet，需要实现两个方法：

- `forward_jet(x_dict, derivatives)`：`derivatives` 可以是形如 `{"t": 1, "x": 2}` 的各变量最高阶数，也可以是形如 `[("x", "x", "y", "y")]` 的导数列表，或者 `jet.make_plan` 生成的 `Plan`。返回模型输出和各个导数，键名与 `lambdify` 的命名一致，例如 `u`、`u__t`、`u__x__x__y__y`。可以参考 `MLP.forward_jet`，用 `jet.seed` 构造输入，用 `jet.linear`、`jet.activation` 等规则逐层传播，最后用 `jet.extract` 取出结果。模型内部只需要处理 `Jet`，不用关心方向和混合偏导，这些都由 `seed` 和 `extract` 完成。
- `jet_supported()`：返回 `(bool, str)`，即当前配置下 `forward_jet` 的结果是否与 `forward` 一致，以及不支持时的原因。原因会原样打进警告里，所以对不确定的配置应返回 `False` 并写清原因。

### 6.3 尚未支持的部分

- **混合偏导的方向数。** $m$ 个变量、$K$ 阶的方向数是 $\binom{K+m-1}{m-1}$，三维 4 阶时为 15 个，高维时增长很快。如果方程只需要偏导的某个固定组合（如 $\Delta^2 u$），可以只取恰好满足这个组合的方向（二维 $\Delta^2$ 只要 3 个方向），或者像 Forward Laplacian 那样把最高阶提前求和。
- **更多激活函数。** gelu、stan 等需要逐阶写出导数，或者实现一个通用的 Faà di Bruno 公式。silu 因为可以写成 $z \cdot \sigma(z)$，直接由已有的 `sigmoid` 和 `mul` 两条规则复合得到，不需要新写递推。
- **输入、输出变换。** 需要为变换函数本身写传播规则。输出变换如果是硬约束型的试探解，可以先改写进方程，见 4.4 节。
- **按代价自动选择。** 现在只按最高阶数选择是否使用 jet。第 4.5 节的 NS 例子说明，多输出、多方向的二阶方程也可能受益，更准确的判断需要综合考虑阶数、方向数和输出个数。
- **数值稳定性。** Taylor 系数带 $1/k!$ 归一化，阶数高、输入范围大时，需要检查 fp32 和 AMP 下的误差。

## 参考资料

- Griewank & Walther, *Evaluating Derivatives*, 2nd ed., SIAM 2008（第 13 章，Taylor 系数传播）
- Bettencourt, Johnson & Duvenaud, *Taylor-Mode Automatic Differentiation for Higher-Order Derivatives in JAX*, 2019（`jax.experimental.jet`）
- Li et al., *A Computational Framework for Neural Network-based Variational Monte Carlo with Forward Laplacian*, 2023
- J. Townsend, *A new trick for calculating Jacobian vector products*, 2017（double-backward trick）
