# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Taylor-mode(jet) forward differentiation.

A `Jet` carries a tensor together with its normalized Taylor coefficients along
several input directions, so pure derivatives such as `u__t`, `u__x__x` and
`u__x__x__x__x` can be computed in one forward pass instead of nested
`paddle.grad` calls. Gradients w.r.t. parameters are still computed by ordinary
reverse mode on the returned tensors.
"""

from __future__ import annotations

import math
from typing import Dict
from typing import List
from typing import Optional
from typing import Sequence
from typing import Tuple
from typing import Union

import paddle

__all__ = [
    "Jet",
    "seed",
    "extract",
    "linear",
    "matmul",
    "add",
    "sub",
    "mul",
    "scale",
    "concat",
    "tanh",
    "sigmoid",
    "sin_cos",
    "sin",
    "cos",
    "activation",
    "is_supported_activation",
    "period_embedding",
    "fourier_embedding",
]


class Jet:
    """Truncated Taylor expansion of a tensor along several input directions.

    `coeffs[0]` is the value with shape [N, F]. `coeffs[k]` (k >= 1) has shape
    [D_k, N, F], where row d holds (1/k!) * d^k(value)/dv_d^k along direction d.
    Directions are sorted by descending order, so the directions that need order
    k always form a prefix of length `sizes[k]` (D_k).

    Args:
        coeffs (List[paddle.Tensor]): Taylor coefficients from order 0 to K.
        sizes (Tuple[int, ...]): Number of directions for each order, sizes[0] is 1.
    """

    def __init__(self, coeffs: List["paddle.Tensor"], sizes: Tuple[int, ...]):
        self.coeffs = coeffs
        self.sizes = sizes

    @property
    def order(self) -> int:
        return len(self.coeffs) - 1

    def _get(self, k: int, num: int) -> "paddle.Tensor":
        """Return k-th coefficient of the first `num` directions, order 0 broadcasts."""
        if k == 0 or self.sizes[k] == num:
            return self.coeffs[k]
        return self.coeffs[k][:num]


JetLike = Union[Jet, "paddle.Tensor", float]


def seed(
    inputs: Dict[str, "paddle.Tensor"], directions: Dict[str, int]
) -> Tuple[Dict[str, Jet], List[Tuple[str, int]]]:
    """Build input jets for taking pure derivatives w.r.t. given input variables.

    Args:
        inputs (Dict[str, paddle.Tensor]): Input tensors with shape [N, 1].
        directions (Dict[str, int]): Highest derivative order of each input
            variable, e.g. {"t": 1, "x": 2} for `u__t` and `u__x__x`.

    Returns:
        Tuple[Dict[str, Jet], List[Tuple[str, int]]]: Input jets and the sorted
            directions which should be passed to `extract`.
    """
    dirs = sorted(directions.items(), key=lambda item: -item[1])
    for name, order in dirs:
        if name not in inputs:
            raise KeyError(f"Direction '{name}' is not in inputs {tuple(inputs)}.")
        if order < 1:
            raise ValueError(f"Order of direction '{name}' should >= 1, got {order}.")
    max_order = dirs[0][1]
    sizes = tuple([1] + [sum(o >= k for _, o in dirs) for k in range(1, max_order + 1)])

    jets = {}
    for key, x in inputs.items():
        zero = paddle.zeros_like(x)
        coeffs = [x]
        # d(input)/d(direction) is 1 for its own direction, 0 otherwise
        coeffs.append(
            paddle.stack(
                [
                    paddle.ones_like(x) if name == key else zero
                    for name, _ in dirs[: sizes[1]]
                ]
            )
        )
        for k in range(2, max_order + 1):
            coeffs.append(paddle.stack([zero] * sizes[k]))
        # NOTE: seeds follow x.stop_gradient. A matmul input mixing grad and no-grad
        # parts breaks the double backward in Paddle, which runs when a reverse-mode
        # derivative(e.g. a mixed one like u__x__y) is taken on jet outputs
        for c in coeffs[1:]:
            c.stop_gradient = x.stop_gradient
        jets[key] = Jet(coeffs, sizes)
    return jets, dirs


def extract(
    jet: Jet, keys: Sequence[str], dirs: List[Tuple[str, int]]
) -> Dict[str, "paddle.Tensor"]:
    """Convert output jet into named tensors, e.g. {"u": ..., "u__x__x": ...}.

    Args:
        jet (Jet): Output jet with F == len(keys).
        keys (Sequence[str]): Output names of each feature column.
        dirs (List[Tuple[str, int]]): Sorted directions returned by `seed`.

    Returns:
        Dict[str, paddle.Tensor]: Value and all pure derivatives up to the order
            of each direction, named in the same way as `ppsci.lambdify`.
    """
    out = {}
    for i, key in enumerate(keys):
        out[key] = jet.coeffs[0][:, i : i + 1]
        for d, (name, order) in enumerate(dirs):
            for k in range(1, order + 1):
                coeff = jet.coeffs[k][d][:, i : i + 1]
                out[key + f"__{name}" * k] = (
                    coeff if k == 1 else coeff * float(math.factorial(k))
                )
    return out


def _new(a: Jet, coeffs: List["paddle.Tensor"]) -> Jet:
    return Jet(coeffs, a.sizes)


def matmul(
    a: Jet, weight: "paddle.Tensor", bias: Optional["paddle.Tensor"] = None
) -> Jet:
    """Linear map on every coefficient, computed by one matmul.

    Args:
        a (Jet): Input jet.
        weight (paddle.Tensor): Weight with shape [F_in, F_out].
        bias (Optional[paddle.Tensor]): Bias with shape [F_out], only added on the
            value. Defaults to None.

    Returns:
        Jet: Output jet.
    """
    stacked = paddle.concat([a.coeffs[0].unsqueeze(0)] + a.coeffs[1:], axis=0)
    # use a 2-D matmul, the decomposed(prim) grad of a batched matmul is much
    # slower under CINN
    out = stacked.reshape([-1, stacked.shape[-1]]) @ weight
    out = out.reshape([sum(a.sizes), -1, weight.shape[-1]])
    coeffs = paddle.split(out, list(a.sizes), axis=0)
    coeffs[0] = coeffs[0].squeeze(0)
    if bias is not None:
        coeffs[0] = coeffs[0] + bias
    return _new(a, coeffs)


def linear(a: Jet, layer: paddle.nn.Layer) -> Jet:
    """Apply nn.Linear / WeightNormLinear / RandomWeightFactorization on jet."""
    if isinstance(layer, paddle.nn.Linear):
        weight = layer.weight
    elif type(layer).__name__ == "WeightNormLinear":
        norm = layer.weight_v.norm(p=2, axis=0, keepdim=True)
        weight = layer.weight_g * layer.weight_v / norm
    elif type(layer).__name__ == "RandomWeightFactorization":
        weight = layer.weight_g * layer.weight_v
    else:
        raise NotImplementedError(f"Jet is not supported for {type(layer).__name__}.")
    return matmul(a, weight, layer.bias)


def add(a: JetLike, b: JetLike) -> Jet:
    """a + b, at least one of them should be Jet."""
    if not isinstance(a, Jet):
        a, b = b, a
    if not isinstance(b, Jet):
        return _new(a, [a.coeffs[0] + b] + a.coeffs[1:])
    return _new(a, [x + y for x, y in zip(a.coeffs, b.coeffs)])


def sub(a: Jet, b: Jet) -> Jet:
    """a - b."""
    return _new(a, [x - y for x, y in zip(a.coeffs, b.coeffs)])


def scale(a: Jet, factor: Union["paddle.Tensor", float]) -> Jet:
    """a * factor, where factor is a scalar or a tensor broadcastable to [N, F]."""
    return _new(a, [c * factor for c in a.coeffs])


def mul(a: Jet, b: Jet) -> Jet:
    """Elementwise a * b by Cauchy product of Taylor coefficients."""
    coeffs = [a.coeffs[0] * b.coeffs[0]]
    for k in range(1, a.order + 1):
        num = a.sizes[k]
        acc = a._get(0, num) * b._get(k, num) + a._get(k, num) * b._get(0, num)
        for j in range(1, k):
            acc = acc + a._get(j, num) * b._get(k - j, num)
        coeffs.append(acc)
    return _new(a, coeffs)


def concat(jets: Sequence[Jet], axis: int = -1) -> Jet:
    """Concatenate jets along feature axis."""
    if len(jets) == 1:
        return jets[0]
    return _new(
        jets[0],
        [
            paddle.concat([j.coeffs[k] for j in jets], axis=axis)
            for k in range(jets[0].order + 1)
        ],
    )


def _chain(z: Jet, y0: "paddle.Tensor", dy_fn) -> Jet:
    """Taylor coefficients of y = f(z) given y' = g * z'.

    Uses y_k = (1/k) * sum_{j=1..k} j * z_j * g_{k-j}, where `dy_fn(y, g, k)`
    returns g_k from coefficients y[0..k] (and g[0..k-1]).
    """
    y, g = [y0], [dy_fn([y0], [], 0)]
    for k in range(1, z.order + 1):
        num = z.sizes[k]
        acc = z._get(k, num) * g[0] * float(k)
        for j in range(1, k):
            acc = acc + z._get(j, num) * _prefix(g[k - j], num) * float(j)
        y.append(acc * (1.0 / k))
        if k < z.order:
            g.append(dy_fn(y, g, k))
    return _new(z, y)


def _prefix(c: "paddle.Tensor", num: int) -> "paddle.Tensor":
    """Slice first `num` directions of a coefficient with shape [D, N, F]."""
    return c if c.shape[0] == num else c[:num]


def _self_product(y: List["paddle.Tensor"], k: int) -> "paddle.Tensor":
    """k-th coefficient of y * y with leading direction prefix of y[k]."""
    num = y[k].shape[0]
    acc = y[0] * y[k] * 2.0
    for i in range(1, (k + 1) // 2):
        acc = acc + _prefix(y[i], num) * _prefix(y[k - i], num) * 2.0
    if k % 2 == 0 and k > 0:
        acc = acc + _prefix(y[k // 2], num) * _prefix(y[k // 2], num)
    return acc


def tanh(z: Jet) -> Jet:
    """y = tanh(z), y' = (1 - y^2) * z'."""

    def dy_fn(y, g, k):
        return 1.0 - y[0] * y[0] if k == 0 else -_self_product(y, k)

    return _chain(z, paddle.tanh(z.coeffs[0]), dy_fn)


def sigmoid(z: Jet) -> Jet:
    """y = sigmoid(z), y' = (y - y^2) * z'."""

    def dy_fn(y, g, k):
        return y[0] - y[0] * y[0] if k == 0 else y[k] - _self_product(y, k)

    return _chain(z, paddle.nn.functional.sigmoid(z.coeffs[0]), dy_fn)


def sin_cos(z: Jet) -> Tuple[Jet, Jet]:
    """(sin(z), cos(z)), using sin' = cos * z' and cos' = -sin * z'."""
    s, c = [paddle.sin(z.coeffs[0])], [paddle.cos(z.coeffs[0])]
    for k in range(1, z.order + 1):
        num = z.sizes[k]
        acc_s = z._get(k, num) * c[0] * float(k)
        acc_c = z._get(k, num) * s[0] * float(k)
        for j in range(1, k):
            zj = z._get(j, num) * float(j)
            acc_s = acc_s + zj * _prefix(c[k - j], num)
            acc_c = acc_c + zj * _prefix(s[k - j], num)
        s.append(acc_s * (1.0 / k))
        c.append(acc_c * (-1.0 / k))
    return _new(z, s), _new(z, c)


def sin(z: Jet) -> Jet:
    return sin_cos(z)[0]


def cos(z: Jet) -> Jet:
    return sin_cos(z)[1]


def activation(z: Jet, layer: paddle.nn.Layer) -> Jet:
    """Apply activation layer of `ppsci.arch.activation` on jet."""
    name = type(layer).__name__
    if name == "Tanh":
        return tanh(z)
    if name == "Sigmoid":
        return sigmoid(z)
    if name == "Sin":
        return sin(z)
    if name == "Cos":
        return cos(z)
    if name == "Siren":
        return sin(scale(z, float(layer.w0)))
    if name == "Identity":
        return z
    raise NotImplementedError(f"Jet is not supported for activation {name}.")


def is_supported_activation(layer: paddle.nn.Layer) -> bool:
    """Whether `activation` supports given activation layer."""
    return type(layer).__name__ in (
        "Tanh",
        "Sigmoid",
        "Sin",
        "Cos",
        "Siren",
        "Identity",
    )


def period_embedding(x: Dict[str, Jet], layer: paddle.nn.Layer) -> Dict[str, Jet]:
    """Apply `ppsci.arch.mlp.PeriodEmbedding` on dict of jets."""
    y = dict(x)
    for k, w in layer.freqs_dict.items():
        s, c = sin_cos(scale(x[k], w))
        y[k] = concat([c, s], axis=-1)
    return y


def fourier_embedding(x: Jet, layer: paddle.nn.Layer) -> Jet:
    """Apply `ppsci.arch.mlp.FourierEmbedding` on jet."""
    s, c = sin_cos(matmul(x, layer.kernel))
    return concat([c, s], axis=-1)
