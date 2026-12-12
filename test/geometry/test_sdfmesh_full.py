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

"""Full-surface tests for `SDFMesh` built from an in-memory cube."""

import numpy as np
import pytest

pytest.importorskip("warp")
pytest.importorskip("pymesh")

from ppsci.geometry import mesh as mesh_module  # noqa: E402

# unit cube with outward-facing winding (see test_sdf_warp.py)
_VERTS = np.array(
    [
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0],
        [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 1.0],
    ],
    dtype="float32",
)
_FACES = np.array(
    [0, 2, 1, 1, 2, 3, 4, 5, 6, 5, 7, 6, 0, 1, 4, 1, 5, 4,
     2, 6, 3, 3, 6, 7, 0, 4, 2, 2, 4, 6, 1, 3, 5, 3, 7, 5],
    dtype="int32",
).reshape(-1, 3)


@pytest.fixture(scope="module")
def cube():
    vectors = _VERTS[_FACES]
    face_normals = np.cross(
        vectors[:, 1] - vectors[:, 0], vectors[:, 2] - vectors[:, 0]
    )
    face_normals /= np.linalg.norm(face_normals, axis=1, keepdims=True)
    return mesh_module.SDFMesh(vectors, face_normals, mesh_module.make_sdf(vectors))


def test_sdfmesh_sdf_and_inside(cube):
    pts = np.array([[0.5, 0.5, 0.5], [2.0, 0.5, 0.5]], dtype="float32")
    values = cube.sdf_func(pts)
    assert values.shape == (2, 1)
    np.testing.assert_array_equal(
        np.asarray(cube.is_inside(pts)).ravel(), [True, False]
    )


def test_sdfmesh_sdf_derivatives(cube):
    pts = np.array([[0.5, 0.5, 0.5]], dtype="float32")
    values, grads = cube.sdf_func(pts, compute_sdf_derivatives=True)
    assert values.shape == (1, 1)
    assert grads.shape[1] == 3


def test_sdfmesh_translate_and_scale(cube):
    moved = cube.translate(np.array([1.0, 2.0, 3.0], dtype="float32"))
    moved_min = moved.vectors.reshape(-1, 3).min(axis=0)
    np.testing.assert_allclose(moved_min, [1.0, 2.0, 3.0], atol=1e-5)

    scaled = cube.scale(2.0)
    scaled_max = scaled.vectors.reshape(-1, 3).max(axis=0)
    np.testing.assert_allclose(scaled_max, [2.0, 2.0, 2.0], atol=1e-5)


def test_sdfmesh_unsupported_methods(cube):
    with pytest.raises(NotImplementedError, match="uniform_boundary_points"):
        cube.uniform_boundary_points(4)
    with pytest.raises(NotImplementedError, match="inflated_random_points"):
        cube.inflated_random_points(4, 0.1)


def test_sdfmesh_random_boundary_points(cube):
    np.random.seed(0)
    # returns (points, normals, per-point areas)
    pts, normals, areas = cube.random_boundary_points(24)
    assert pts.shape == (24, 3)
    assert normals.shape == (24, 3)
    assert areas.shape == (24, 1)
    # sampled points lie on the surface (SDF ~ 0)
    np.testing.assert_allclose(np.asarray(cube.sdf_func(pts)).ravel(), 0.0, atol=1e-2)


def test_sdfmesh_random_points(cube):
    np.random.seed(0)
    # returns (points, areas) just like Mesh.random_points
    points, areas = cube.random_points(8)
    assert points.shape == (8, 3)
    assert areas.shape == (8, 1)


def test_sdfmesh_sample_boundary_and_interior(cube):
    np.random.seed(0)
    boundary = cube.sample_boundary(8)
    assert set(boundary) >= {"x", "y", "z", "area", "normal_x", "normal_y", "normal_z"}

    interior = cube.sample_interior(8)
    assert set(interior) >= {"x", "y", "z", "area", "sdf"}


def test_sdfmesh_approximate_area(cube):
    np.random.seed(0)
    area = cube._approximate_area(n_appr=2000)
    assert area == pytest.approx(6.0, rel=0.15)


def test_sdfmesh_approximate_area_with_criteria(cube):
    np.random.seed(0)

    def criteria(x, y, z):
        return np.ones((x.shape[0], 1), dtype=bool)

    area = cube._approximate_area(criteria=criteria, n_appr=2000)
    assert area == pytest.approx(6.0, rel=0.15)


def test_sdfmesh_union_and_difference(cube):
    shifted = cube.translate(np.array([0.5, 0.0, 0.0], dtype="float32"))

    union = cube.union(shifted)
    # union concatenates both triangle sets and builds a combined sdf
    assert union.vectors.shape[0] == cube.vectors.shape[0] + shifted.vectors.shape[0]
    assert callable(union.sdf_func)
    assert union.face_normal.shape == union.vectors.shape[:2]

    diff = cube.difference(shifted)
    # difference likewise concatenates the two triangle sets
    assert diff.vectors.shape[0] == cube.vectors.shape[0] + shifted.vectors.shape[0]
    assert callable(diff.sdf_func)

    inter = cube.intersection(shifted)
    assert inter.vectors.shape[0] == cube.vectors.shape[0] + shifted.vectors.shape[0]
    assert callable(inter.sdf_func)


def test_sdfmesh_from_stl_roundtrip(cube, tmp_path):
    pymesh = pytest.importorskip("pymesh")
    stl_file = str(tmp_path / "cube.stl")
    raw = pymesh.form_mesh(_VERTS.astype("float64"), _FACES.astype("int32"))
    pymesh.save_mesh(stl_file, raw)
    loaded = mesh_module.SDFMesh.from_stl(stl_file)
    assert loaded.vectors.shape[1:] == (3, 3)
    values = loaded.sdf_func(np.array([[0.5, 0.5, 0.5]], dtype="float32"))
    assert values.shape == (1, 1)


if __name__ == "__main__":
    pytest.main()
