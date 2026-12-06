# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import paddle
import pytest

from ppsci import arch
from ppsci.autodiff import jet


def _reverse(model, inputs, derivatives):
    out = model(inputs)
    ref = dict(out)
    for key in model.output_keys:
        for name, order in derivatives.items():
            d = out[key]
            for k in range(1, order + 1):
                d = paddle.grad(d, inputs[name], create_graph=True)[0]
                ref[key + f"__{name}" * k] = d
    return ref


def _inputs(keys, n=16):
    paddle.seed(0)
    inputs = {k: paddle.rand([n, 1]) * 2 - 1 for k in keys}
    for v in inputs.values():
        v.stop_gradient = False
    return inputs


def _check(model, inputs, derivatives, rtol=1e-4):
    ref = _reverse(model, inputs, derivatives)
    out = model.forward_jet(inputs, derivatives)
    assert set(out) == set(ref)
    for key in ref:
        scale = float(ref[key].abs().max()) + 1e-6
        err = float((out[key] - ref[key]).abs().max())
        assert err <= rtol * scale, f"{key}: err={err}, scale={scale}"

    # gradients w.r.t. parameters flow through the jet outputs as well
    def loss(d):
        return sum((v**2).mean() for v in d.values())

    params = [p for p in model.parameters() if not p.stop_gradient]
    g_ref = paddle.grad(loss(ref), params, allow_unused=True)
    g_out = paddle.grad(loss(out), params, allow_unused=True)
    for a, b in zip(g_ref, g_out):
        if a is None:
            assert b is None or float(b.abs().max()) == 0
            continue
        assert float((a - b).abs().max()) <= rtol * (float(a.abs().max()) + 1e-6)


@pytest.mark.parametrize(
    "activation, order",
    # Paddle has no 4th-order grad of sin/cos/sigmoid, so the nested reverse-mode
    # reference (plus the parameter gradient) is only available up to order 2
    [("tanh", 4), ("sin", 2), ("sigmoid", 2), ("siren", 2)],
)
def test_mlp_jet_activations(activation, order):
    model = arch.MLP(("x",), ("u",), 3, 16, activation=activation)
    _check(model, _inputs("x"), {"x": order})


@pytest.mark.parametrize("activation", ["sin", "sigmoid"])
def test_mlp_jet_high_order_beyond_reverse(activation):
    # jet only uses first-order grads of elementwise ops, so u__x__x__x__x and its
    # parameter gradient still work where nested paddle.grad is unavailable
    model = arch.MLP(("x",), ("u",), 3, 16, activation=activation)
    out = model.forward_jet(_inputs("x"), {"x": 4})
    (out["u__x__x__x__x"] ** 2).mean().backward()
    assert bool(paddle.isfinite(out["u__x__x__x__x"]).all())
    assert model.last_fc.weight.grad is not None


def test_mlp_jet_multi_directions():
    model = arch.MLP(("t", "x", "y"), ("u", "v", "p"), 3, 16, skip_connection=True)
    _check(model, _inputs("txy"), {"t": 1, "x": 2, "y": 2})


def test_mlp_jet_embeddings():
    model = arch.MLP(
        ("t", "x"),
        ("u",),
        2,
        16,
        periods={"x": [2.0, False]},
        fourier={"dim": 16, "scale": 1.0},
        random_weight={"mean": 1.0, "std": 0.1},
    )
    _check(model, _inputs("tx"), {"t": 1, "x": 2})


def test_mlp_jet_weight_norm():
    model = arch.MLP(("x", "y"), ("u",), 2, 16, weight_norm=True)
    _check(model, _inputs("xy"), {"x": 2, "y": 1})


@pytest.mark.parametrize("fourier", [None, {"dim": 32, "scale": 2.0}])
def test_piratenet_jet(fourier):
    model = arch.PirateNet(
        ("t", "x"),
        ("u",),
        2,
        32,
        periods={"x": [2.0, False]},
        fourier=fourier,
        random_weight={"mean": 1.0, "std": 0.1},
    )
    # alpha is initialized to 0, set it non-zero to exercise the block body
    for block in model.blocks:
        block.alpha.set_value(paddle.full([1], 0.3))
    _check(model, _inputs("tx"), {"t": 1, "x": 2})


def test_jet_unsupported_activation():
    model = arch.MLP(("x",), ("u",), 2, 8, activation="silu")
    with pytest.raises(NotImplementedError):
        model.forward_jet(_inputs("x"), {"x": 2})


@pytest.mark.parametrize(
    "model",
    [
        arch.MLP(("x",), ("u",), 2, 8, activation="silu"),
        arch.MLP(("x",), ("u",), 2, 8, input_dim=2),
        arch.MLP(("x",), ("u",), 2, 8, output_dim=2),
        arch.PirateNet(("x",), ("u",), 1, 8, output_dim=2),
    ],
)
def test_jet_unsupported_model(model):
    # input/output columns of these models do not match input/output keys
    assert not model.jet_supported()
    assert arch.MLP(("x",), ("u",), 2, 8).jet_supported()


def test_jet_seed_sorted_directions():
    jets, dirs = jet.seed(_inputs("tx"), {"t": 1, "x": 3})
    assert dirs == [("x", 3), ("t", 1)]
    assert jets["x"].sizes == (1, 2, 1, 1)


if __name__ == "__main__":
    pytest.main()
