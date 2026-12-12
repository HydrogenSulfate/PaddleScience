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

"""Tests for mesh inflation (needs both pymesh and open3d)."""

import numpy as np
import pytest

pymesh = pytest.importorskip("pymesh")
open3d = pytest.importorskip("open3d")

from ppsci.geometry import inflation  # noqa: E402


def _cube_open3d():
    return open3d.geometry.TriangleMesh.create_box(1.0, 1.0, 1.0)


def test_pymesh_inflation_grows_and_shrinks():
    box = pymesh.generate_box_mesh([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    original_extent = box.vertices.max(axis=0) - box.vertices.min(axis=0)

    grown = inflation.pymesh_inflation(box, 0.1)
    grown_extent = grown.vertices.max(axis=0) - grown.vertices.min(axis=0)
    assert grown_extent.max() > original_extent.max()

    shrunk = inflation.pymesh_inflation(box, -0.1)
    shrunk_extent = shrunk.vertices.max(axis=0) - shrunk.vertices.min(axis=0)
    assert shrunk_extent.max() < original_extent.max()


def test_open3d_inflation_returns_triangle_mesh():
    mesh = _cube_open3d()
    inflated = inflation.open3d_inflation(mesh, 0.05)

    assert isinstance(inflated, open3d.geometry.TriangleMesh)
    assert len(inflated.vertices) > 0
    assert len(inflated.triangles) > 0


def test_open3d_inflation_interior_direction_shrinks():
    mesh = _cube_open3d()
    outside = np.asarray(inflation.open3d_inflation(mesh, 0.1).vertices)
    inside = np.asarray(inflation.open3d_inflation(mesh, 0.1, -1).vertices)
    # interior inflation produces a strictly smaller volume
    assert np.ptp(inside, axis=0).max() < np.ptp(outside, axis=0).max()


def test_offset_requires_2d_mesh():
    mesh = _cube_open3d()
    # a 3-D mesh has non-zero x/y normal components -> offset rejects it
    with pytest.raises(ValueError, match="The mesh is not 2D"):
        inflation.offset(mesh, 0.1)


def test_offset_on_flat_mesh():
    # a quad lying in the z=0 plane with normals (0, 0, 1)
    vertices = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]
    )
    triangles = np.array([[0, 1, 2], [0, 2, 3]])
    mesh = open3d.geometry.TriangleMesh(
        open3d.utility.Vector3dVector(vertices),
        open3d.utility.Vector3iVector(triangles),
    )
    mesh.compute_triangle_normals()

    offset_mesh = inflation.offset(mesh, 0.1)
    assert isinstance(offset_mesh, open3d.geometry.TriangleMesh)
    assert len(offset_mesh.vertices) > 0


if __name__ == "__main__":
    pytest.main()
