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

"""Tests for `ppsci.geometry.sdf` and `SDFMesh` (requires warp)."""

import numpy as np
import pytest

wp = pytest.importorskip("warp")
wp.init()

from ppsci.geometry import sdf as sdf_module  # noqa: E402

# unit cube: 8 vertices, 12 triangles
_CUBE_VERTICES = [
    (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 1.0, 0.0),
    (0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (0.0, 1.0, 1.0), (1.0, 1.0, 1.0),
]
# NOTE: winding must be consistent and outward-facing, otherwise warp's
# `sign_normal` query flips the sign of exterior points.
_CUBE_INDICES = np.array(
    [0, 2, 1, 1, 2, 3, 4, 5, 6, 5, 7, 6, 0, 1, 4, 1, 5, 4,
     2, 6, 3, 3, 6, 7, 0, 4, 2, 2, 4, 6, 1, 3, 5, 3, 7, 5],
    dtype="int32",
)


def test_signed_distance_field_sign_and_magnitude():
    sdf = sdf_module.signed_distance_field(
        _CUBE_VERTICES,
        _CUBE_INDICES,
        [(0.5, 0.5, 0.5), (2.0, 0.5, 0.5)],
    ).numpy().ravel()
    # interior point is at signed distance -0.5, exterior +1.0
    assert sdf[0] == pytest.approx(-0.5, abs=1e-4)
    assert sdf[1] == pytest.approx(1.0, abs=1e-4)


def test_signed_distance_field_optional_outputs():
    sdf, hit_points = sdf_module.signed_distance_field(
        _CUBE_VERTICES,
        _CUBE_INDICES,
        [(0.5, 0.5, 0.5)],
        include_hit_points=True,
    )
    assert sdf.numpy().shape == (1,)
    assert hit_points.numpy().shape == (1, 3)

    sdf, hit_ids = sdf_module.signed_distance_field(
        _CUBE_VERTICES,
        _CUBE_INDICES,
        [(0.5, 0.5, 0.5)],
        include_hit_points_id=True,
    )
    assert hit_ids.numpy().shape == (1,)

    triple = sdf_module.signed_distance_field(
        _CUBE_VERTICES,
        _CUBE_INDICES,
        [(0.5, 0.5, 0.5)],
        include_hit_points=True,
        include_hit_points_id=True,
    )
    assert len(triple) == 3


def test_sdf_requires_warp(monkeypatch):
    """When warp is unavailable the function must raise a clear error."""
    import importlib.util as iu

    real_find_spec = iu.find_spec
    monkeypatch.setattr(
        iu, "find_spec", lambda name, *a, **k: None if name == "warp" else real_find_spec(name, *a, **k)
    )
    # re-check against the module's own lookup
    monkeypatch.setattr(sdf_module.importlib.util, "find_spec", iu.find_spec)
    with pytest.raises(ModuleNotFoundError, match="warp"):
        sdf_module.signed_distance_field(_CUBE_VERTICES, _CUBE_INDICES, [(0.5, 0.5, 0.5)])


def test_sdfmesh_from_warp_sdf():
    """SDFMesh pairs triangle geometry with the warp SDF evaluator."""
    from ppsci.geometry import mesh

    vertices = np.asarray(_CUBE_VERTICES, dtype="float32")
    indices = _CUBE_INDICES.reshape(-1, 3)
    vectors = vertices[indices]

    def _sdf(points, compute_sdf_derivatives=False):
        out = sdf_module.signed_distance_field(
            _CUBE_VERTICES, _CUBE_INDICES, [tuple(p) for p in np.asarray(points)]
        )
        return out.numpy().reshape(-1, 1)

    sdf_mesh = mesh.SDFMesh(vectors, np.zeros((len(indices), 3), "float32"), _sdf)
    assert sdf_mesh.ndim == 3

    pts = np.array([[0.5, 0.5, 0.5], [2.0, 0.5, 0.5]], dtype="float32")
    values = sdf_mesh.sdf_func(pts)
    assert values.shape == (2, 1)
    assert values[0, 0] < 0 < values[1, 0]

    inside = sdf_mesh.is_inside(pts)
    np.testing.assert_array_equal(np.asarray(inside).ravel(), [True, False])


if __name__ == "__main__":
    pytest.main()
