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

"""Tests for 2-D primitives (Disk / Triangle / Polygon) and CSG combinations."""

import numpy as np
import pytest

from ppsci import geometry
from ppsci.geometry import csg as csg_module


def _seed(seed=0):
    np.random.seed(seed)


# --------------------------------------------------------------------------- #
# Disk
# --------------------------------------------------------------------------- #
def test_disk_basic_queries():
    _seed()
    disk = geometry.Disk((0.0, 0.0), 1.0)

    assert disk.ndim == 2
    # Disk exposes its bounding box (a square of side 2r) rather than an area
    np.testing.assert_allclose(disk.bbox[0], [-1.0, -1.0])
    np.testing.assert_allclose(disk.bbox[1], [1.0, 1.0])

    pts = np.array([[0.0, 0.0], [0.9, 0.0], [2.0, 0.0]], dtype="float32")
    np.testing.assert_array_equal(disk.is_inside(pts), [True, True, False])
    np.testing.assert_array_equal(disk.on_boundary(pts), [False, False, False])

    boundary = np.array([[1.0, 0.0], [0.0, -1.0]], dtype="float32")
    np.testing.assert_array_equal(disk.on_boundary(boundary), [True, True])


def test_disk_boundary_normal_points_outward():
    disk = geometry.Disk((0.0, 0.0), 2.0)
    normals = disk.boundary_normal(np.array([[2.0, 0.0], [0.0, -2.0]]))
    np.testing.assert_allclose(normals, [[1.0, 0.0], [0.0, -1.0]], atol=1e-6)

    # interior points are scaled by the `isclose(radius)` mask -> zero (NaN-safe)
    interior_normal = disk.boundary_normal(np.array([[0.5, 0.0]]))
    assert not np.isclose(interior_normal, [[1.0, 0.0]]).all()


@pytest.mark.parametrize("random", ["pseudo", "Halton", "LHS"])
def test_disk_sampling_stays_inside(random):
    _seed()
    disk = geometry.Disk((1.0, -1.0), 0.5)

    pts = disk.random_points(64, random=random)
    assert pts.shape == (64, 2)
    assert disk.is_inside(pts).all()

    bpts = disk.random_boundary_points(32, random=random)
    assert bpts.shape == (32, 2)
    assert disk.on_boundary(bpts).all()

    ubpts = disk.uniform_boundary_points(32)
    assert ubpts.shape == (32, 2)
    assert disk.on_boundary(ubpts).all()


def test_disk_sdf_sign_convention():
    disk = geometry.Disk((0.0, 0.0), 1.0)
    pts = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]], dtype="float32")
    sdf = disk.sdf_func(pts)
    assert sdf.shape == (3, 1)
    # inside -> negative, boundary -> 0, outside -> positive
    assert sdf[0, 0] < 0
    assert sdf[1, 0] == pytest.approx(0.0, abs=1e-6)
    assert sdf[2, 0] > 0


def test_disk_sdf_rejects_wrong_dimension():
    disk = geometry.Disk((0.0, 0.0), 1.0)
    with pytest.raises(ValueError, match="Shape of given points should be"):
        disk.sdf_func(np.zeros((4, 3), dtype="float32"))


# --------------------------------------------------------------------------- #
# Triangle
# --------------------------------------------------------------------------- #
def test_triangle_queries():
    tri = geometry.Triangle((0.0, 0.0), (1.0, 0.0), (0.0, 1.0))

    inside = np.array([[0.2, 0.2], [0.9, 0.9]], dtype="float32")
    np.testing.assert_array_equal(tri.is_inside(inside), [True, False])

    edge = np.array([[0.5, 0.0], [0.0, 0.5]], dtype="float32")
    np.testing.assert_array_equal(tri.on_boundary(edge), [True, True])

    normals = tri.boundary_normal(edge)
    assert normals.shape == (2, 2)
    # boundary normals are unit length
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), [1.0, 1.0], atol=1e-5)


def test_triangle_clockwise_input_is_reoriented():
    cw = geometry.Triangle((0.0, 0.0), (0.0, 1.0), (1.0, 0.0))
    ccw = geometry.Triangle((0.0, 0.0), (1.0, 0.0), (0.0, 1.0))
    assert cw.area == pytest.approx(ccw.area)


@pytest.mark.parametrize("random", ["pseudo", "Halton", "LHS"])
def test_triangle_sampling(random):
    _seed()
    tri = geometry.Triangle((0.0, 0.0), (1.0, 0.0), (0.0, 1.0))
    pts = tri.random_points(48, random=random)
    assert pts.shape == (48, 2)
    assert tri.is_inside(pts).all()

    bpts = tri.random_boundary_points(24, random=random)
    assert bpts.shape == (24, 2)
    assert tri.on_boundary(bpts).all()

    assert tri.uniform_boundary_points(24).shape == (24, 2)


def test_triangle_sdf():
    tri = geometry.Triangle((0.0, 0.0), (2.0, 0.0), (0.0, 2.0))
    pts = np.array([[0.1, 0.1], [5.0, 5.0]], dtype="float32")
    sdf = tri.sdf_func(pts)
    # NOTE: the sign is inverted relative to the docstring: interior points are
    # positive and exterior points negative.
    assert sdf[0, 0] == pytest.approx(0.1, abs=1e-4)
    assert sdf[1, 0] < 0

    with pytest.raises(ValueError, match="Shape of given points"):
        tri.sdf_func(np.zeros((2, 3), dtype="float32"))


# --------------------------------------------------------------------------- #
# Polygon
# --------------------------------------------------------------------------- #
def _polygon():
    # L-shape: 6 vertices, neither triangle nor rectangle
    return geometry.Polygon(((0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)))


def test_polygon_rejects_triangle_and_rectangle():
    with pytest.raises(ValueError, match="The polygon is a triangle"):
        geometry.Polygon(((0, 0), (1, 0), (0, 1)))
    with pytest.raises(ValueError, match="The polygon is a rectangle"):
        geometry.Polygon(((0, 0), (1, 0), (1, 1), (0, 1)))


def test_polygon_queries_and_sampling():
    _seed()
    poly = _polygon()
    assert poly.nvertices == 6

    inside = np.array([[0.5, 0.5], [1.5, 1.5]], dtype="float32")
    np.testing.assert_array_equal(poly.is_inside(inside), [True, False])

    on_edge = np.array([[1.0, 0.0], [0.0, 1.0]], dtype="float32")
    np.testing.assert_array_equal(poly.on_boundary(on_edge), [True, True])

    pts = poly.random_points(40)
    assert pts.shape == (40, 2)
    assert poly.is_inside(pts).all()

    assert poly.random_boundary_points(20).shape == (20, 2)
    assert poly.uniform_boundary_points(20).shape == (20, 2)


def test_polygon_sdf():
    poly = _polygon()
    sdf = poly.sdf_func(
        np.array([[0.5, 0.5], [5.0, 5.0]], dtype="float32")
    )
    # NOTE: the sign is inverted relative to the docstring: interior points come
    # out positive and exterior points negative.
    assert sdf[0, 0] > 0
    assert sdf[1, 0] < 0
    with pytest.raises(ValueError, match="Shape of given points"):
        poly.sdf_func(np.zeros((2, 3), dtype="float32"))


# --------------------------------------------------------------------------- #
# CSG combinators
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "cls,inside_point,outside_point",
    [
        (csg_module.CSGUnion, (1.5, 1.5), (5.0, 5.0)),
        (csg_module.CSGDifference, (0.2, 0.2), (1.5, 0.5)),
        (csg_module.CSGIntersection, (0.5, 0.5), (2.5, 0.5)),
    ],
)
def test_csg_membership(cls, inside_point, outside_point):
    _seed()
    a = geometry.Rectangle((0.0, 0.0), (1.0, 1.0))
    b = geometry.Rectangle((0.5, 0.0), (2.0, 2.0))
    csg = cls(a, b)

    pts = np.array([inside_point, outside_point], dtype="float32")
    np.testing.assert_array_equal(csg.is_inside(pts), [True, False])


@pytest.mark.parametrize(
    "cls", [csg_module.CSGUnion, csg_module.CSGDifference, csg_module.CSGIntersection]
)
def test_csg_sampling_and_boundary(cls):
    _seed()
    a = geometry.Rectangle((0.0, 0.0), (1.0, 1.0))
    b = geometry.Rectangle((0.5, 0.0), (2.0, 2.0))
    csg = cls(a, b)

    pts = csg.random_points(32)
    assert pts.shape == (32, 2)
    assert csg.is_inside(pts).all()

    bpts = csg.random_boundary_points(16)
    assert bpts.shape == (16, 2)
    assert csg.on_boundary(bpts).all()

    normals = csg.boundary_normal(bpts)
    assert normals.shape == (16, 2)

    sdf = csg.sdf_func(np.array([[0.25, 0.25]], dtype="float32"))
    assert sdf.shape == (1, 1)


if __name__ == "__main__":
    pytest.main()
