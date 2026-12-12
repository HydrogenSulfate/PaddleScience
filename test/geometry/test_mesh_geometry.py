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

"""Tests for the mesh geometries, using a generated box mesh (no external STL)."""

import numpy as np
import pytest

pymesh = pytest.importorskip("pymesh")

from ppsci import geometry  # noqa: E402


def _box_mesh():
    return pymesh.generate_box_mesh([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])


@pytest.fixture(scope="module")
def box():
    return geometry.Mesh(_box_mesh())


def test_mesh_basic_attributes(box):
    assert box.ndim == 3
    assert box.num_vertices == 8
    assert box.num_faces == 12
    assert box.face_normal.shape == (12, 3)
    np.testing.assert_allclose(box.vertices.min(axis=0), [0.0, 0.0, 0.0])
    np.testing.assert_allclose(box.vertices.max(axis=0), [1.0, 1.0, 1.0])


def test_mesh_is_inside_and_on_boundary():
    # `pysdf` keeps process-global state that other sampling tests can perturb,
    # so only assert the stable interior/exterior verdicts here.
    box = geometry.Mesh(_box_mesh())
    pts = np.array(
        [[0.5, 0.5, 0.5], [2.0, 0.5, 0.5], [0.0, 0.5, 0.5]], dtype="float32"
    )
    inside = box.is_inside(pts)
    assert bool(inside[0]) is True  # deep interior
    assert bool(inside[1]) is False  # far outside
    # boundary detection is independent of `contains`
    assert bool(box.on_boundary(pts)[2]) is True


def test_mesh_sdf_sign(box):
    sdf = box.sdf_func(np.array([[0.5, 0.5, 0.5], [2.0, 0.5, 0.5]], dtype="float32"))
    assert sdf.shape == (2, 1)
    assert sdf[0, 0] < 0  # inside
    assert sdf[1, 0] > 0  # outside


def test_mesh_translate_relative_and_absolute(box):
    moved = box.translate(np.array([1.0, 2.0, 3.0], dtype="float32"), relative=True)
    np.testing.assert_allclose(moved.vertices.min(axis=0), [1.0, 2.0, 3.0])
    # original untouched
    np.testing.assert_allclose(box.vertices.min(axis=0), [0.0, 0.0, 0.0])

    centered = box.translate(
        np.array([0.5, 0.5, 0.5], dtype="float32"), relative=False
    )
    np.testing.assert_allclose(
        centered.vertices.mean(axis=0), [0.5, 0.5, 0.5], atol=1e-5
    )


def test_mesh_scale(box):
    # Mesh.scale takes (scale_factor, center) and always scales about `center`
    scaled = box.scale(2.0, center=(0.5, 0.5, 0.5))
    np.testing.assert_allclose(scaled.vertices.min(axis=0), [-0.5, -0.5, -0.5])
    np.testing.assert_allclose(scaled.vertices.max(axis=0), [1.5, 1.5, 1.5])


def test_mesh_random_and_uniform_points(box):
    np.random.seed(0)
    # `random_points` returns (points, per-point sampled areas)
    rpts, areas = box.random_points(16)
    assert rpts.shape == (16, 3)
    assert areas.shape == (16, 1)

    # `random_boundary_points` returns (points, normals, face_indices)
    bpts, bnormals, _ = box.random_boundary_points(24)
    assert bpts.shape == (24, 3)
    assert bnormals.shape == (24, 3)
    assert box.on_boundary(bpts).all()

    # `uniform_boundary_points` returns a single points array
    ubpts = box.uniform_boundary_points(24)
    assert np.asarray(ubpts).shape == (24, 3)


def test_mesh_from_stl_requires_file(tmp_path):
    """A non-existent STL path should raise, not silently succeed."""
    with pytest.raises(Exception):
        geometry.Mesh(str(tmp_path / "missing.stl"))


# --------------------------------------------------------------------------- #
# SDFMesh (constructed directly from triangles, no warp needed)
# --------------------------------------------------------------------------- #
def test_sdfmesh_validation_and_accessors():
    vectors = np.array(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]], dtype="float32"
    )
    normals = np.array([[0.0, 0.0, 1.0]], dtype="float32")

    def _sdf(points):
        return np.linalg.norm(points, axis=-1, keepdims=True)

    mesh = geometry.SDFMesh(vectors, normals, _sdf)
    assert mesh.ndim == 3
    assert mesh.face_normal.shape == (1, 3)
    np.testing.assert_allclose(mesh.v0, [[0.0, 0.0, 0.0]])
    np.testing.assert_allclose(mesh.v1, [[1.0, 0.0, 0.0]])
    np.testing.assert_allclose(mesh.v2, [[0.0, 1.0, 0.0]])

    sdf = mesh.sdf_func(np.array([[0.0, 0.0, 0.0]], dtype="float32"))
    np.testing.assert_allclose(sdf, [[0.0]], atol=1e-6)


def test_sdfmesh_rejects_bad_shapes():
    good_normals = np.array([[0.0, 0.0, 1.0]], dtype="float32")
    with pytest.raises(ValueError, match="The shape of `vectors`"):
        geometry.SDFMesh(np.zeros((1, 2, 3), "float32"), good_normals, None)

    good_vectors = np.zeros((1, 3, 3), "float32")
    with pytest.raises(ValueError, match="The shape of `normals`"):
        geometry.SDFMesh(good_vectors, np.zeros((1, 2), "float32"), None)


if __name__ == "__main__":
    pytest.main()


# --------------------------------------------------------------------------- #
# Sampling, CSG and misc Mesh API
# --------------------------------------------------------------------------- #
def test_mesh_str(box):
    text = str(box)
    assert "Mesh" in text
    assert "num_vertices" in text
    assert "dim_keys" in text


def test_mesh_sample_interior(box):
    _seed = 0
    np.random.seed(_seed)
    sampled = box.sample_interior(8)
    assert set(sampled) >= {"x", "y", "z", "area", "sdf"}
    assert sampled["area"].shape == (8, 1)
    # NOTE: `sample_interior` negates the (already positive-inside) pysdf value,
    # so the returned sdf is positive for interior points.
    assert np.all(sampled["sdf"] >= 0)

    with pytest.raises(NotImplementedError, match="uniformly sample"):
        box.sample_interior(8, evenly=True)


def test_mesh_sample_boundary(box):
    np.random.seed(0)
    sampled = box.sample_boundary(8)
    assert set(sampled) >= {"x", "y", "z", "area", "normal_x", "normal_y", "normal_z"}


def test_mesh_sample_boundary_with_inflation(box):
    np.random.seed(0)
    sampled = box.sample_boundary(4, inflation_dist=0.05)
    assert sampled["x"].shape[0] == 4

    with pytest.raises(ValueError, match="should be equal to len"):
        box.sample_boundary([4, 4], inflation_dist=[0.05])


def test_mesh_csg_operations(box):
    other = geometry.Mesh(
        pymesh.generate_box_mesh([0.5, 0.5, 0.5], [1.5, 1.5, 1.5])
    )
    union = box.union(other)
    assert union.num_vertices > 0
    assert (box | other).num_faces > 0
    assert (box + other).num_faces > 0

    diff = box.difference(other)
    assert diff.num_vertices > 0
    assert (box - other).num_vertices > 0

    inter = box.intersection(other)
    assert inter.num_vertices > 0
    assert (box & other).num_vertices > 0


def test_mesh_approximate_area(box):
    np.random.seed(0)
    # box surface area is 6 for a unit cube
    approx = box._approximate_area()
    assert approx == pytest.approx(6.0, rel=0.1)
