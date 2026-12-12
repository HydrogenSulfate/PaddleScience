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

"""Tests for the PointCloud geometry."""

import numpy as np
import pytest

from ppsci import geometry


def _cloud(with_boundary=True):
    interior = {
        "x": np.linspace(0.0, 2.0, 5, dtype="float32").reshape(-1, 1),
        "y": np.linspace(0.0, 2.0, 5, dtype="float32").reshape(-1, 1),
    }
    kwargs = {}
    if with_boundary:
        kwargs["boundary"] = {
            "x": np.array([[0.0], [0.0]], dtype="float32"),
            "y": np.array([[0.0], [2.0]], dtype="float32"),
        }
        kwargs["boundary_normal"] = {
            "x_normal": np.array([[-1.0], [-1.0]], dtype="float32"),
            "y_normal": np.array([[0.0], [0.0]], dtype="float32"),
        }
    return geometry.PointCloud(interior, ("x", "y"), **kwargs)


def test_pointcloud_basic_queries():
    _seed = 0
    np.random.seed(_seed)
    cloud = _cloud()

    assert cloud.ndim == 2
    assert cloud.dim_keys == ("x", "y")
    assert cloud.len == 5

    interior_sample = cloud.interior[[0, 2]]
    np.testing.assert_array_equal(cloud.is_inside(interior_sample), [True, True])
    np.testing.assert_array_equal(
        cloud.is_inside(np.array([[9.0, 9.0]], dtype="float32")), [False]
    )

    np.testing.assert_array_equal(
        cloud.on_boundary(cloud.boundary), [True, True]
    )


def test_pointcloud_sampling():
    np.random.seed(0)
    cloud = _cloud()

    pts = cloud.random_points(3)
    assert pts.shape == (3, 2)

    bpts = cloud.random_boundary_points(2)
    assert bpts.shape == (2, 2)

    assert cloud.uniform_points(3).shape == (3, 2)

    with pytest.raises(AssertionError, match="can't be more than"):
        cloud.random_points(99)
    with pytest.raises(AssertionError, match="can't be more than"):
        cloud.random_boundary_points(99)


def test_pointcloud_on_boundary_requires_boundary():
    cloud = _cloud(with_boundary=False)
    with pytest.raises(ValueError, match="boundary must be initialized"):
        cloud.on_boundary(np.array([[0.0, 0.0]], dtype="float32"))


def test_pointcloud_translate_and_scale():
    cloud = _cloud(with_boundary=False)
    translated = cloud.translate(np.array([1.0, 3.0], dtype="float32"))
    np.testing.assert_allclose(translated.interior[0], [1.0, 3.0])

    scaled = _cloud(with_boundary=False).scale(np.array([2.0, 0.5], dtype="float32"))
    np.testing.assert_allclose(scaled.interior[-1], [4.0, 1.0])


def test_pointcloud_rejects_mismatched_normal_shape():
    interior = {"x": np.zeros((3, 1), "float32")}
    boundary = {"x": np.zeros((3, 1), "float32")}
    normal = {"x_normal": np.zeros((2, 1), "float32")}  # wrong length
    with pytest.raises(ValueError, match="must equal"):
        geometry.PointCloud(interior, ("x",), boundary, normal)


def test_pointcloud_unsupported_set_ops():
    a = _cloud(with_boundary=False)
    b = _cloud(with_boundary=False)
    for op in ("union", "difference", "intersection"):
        with pytest.raises(NotImplementedError):
            getattr(a, op)(b)


def test_pointcloud_str_and_uniform_boundary_points():
    cloud = _cloud()
    text = str(cloud)
    assert "PointCloud" in text
    assert "dim_keys" in text
    with pytest.raises(NotImplementedError):
        cloud.uniform_boundary_points(2)


if __name__ == "__main__":
    pytest.main()
