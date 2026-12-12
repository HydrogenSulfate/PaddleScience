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

"""Tests for 1-D/3-D/N-D primitives, samplers and the time domain."""

import numpy as np
import pytest

from ppsci import geometry
from ppsci.geometry import sampler


def _seed(seed=0):
    np.random.seed(seed)


# --------------------------------------------------------------------------- #
# Interval (1-D)
# --------------------------------------------------------------------------- #
def test_interval_full_api():
    _seed()
    interval = geometry.Interval(-1.0, 1.0)

    pts = np.array([[-1.0], [0.0], [1.0], [2.0]], dtype="float32")
    np.testing.assert_array_equal(interval.is_inside(pts), [True, True, True, False])
    np.testing.assert_array_equal(interval.on_boundary(pts), [True, False, True, False])

    normals = interval.boundary_normal(np.array([[-1.0], [1.0]], dtype="float32"))
    np.testing.assert_array_equal(normals, [[-1.0], [1.0]])

    assert interval.uniform_points(5).shape == (5, 1)
    assert interval.uniform_points(4, boundary=False).shape == (4, 1)
    assert interval.random_points(8).shape == (8, 1)
    assert interval.uniform_boundary_points(2).shape == (2, 1)
    np.testing.assert_allclose(
        np.sort(interval.uniform_boundary_points(2).ravel()), [-1.0, 1.0]
    )
    assert interval.random_boundary_points(8).shape == (8, 1)


def test_interval_periodic_point_and_sdf():
    interval = geometry.Interval(0.0, 1.0)
    # `periodic_point` returns the point plus a `normal_<key>` companion axis;
    # it does not numerically wrap the coordinate itself.
    periodic = interval.periodic_point(
        {"x": np.array([[1.5], [-0.25]], dtype="float32")}
    )
    assert set(periodic) == {"x", "normal_x"}
    assert periodic["x"].shape == (2, 1)
    assert periodic["normal_x"].shape == (2, 1)

    sdf = interval.sdf_func(np.array([[0.0], [0.5], [1.0], [2.0]], dtype="float32"))
    assert sdf.shape == (4, 1)
    assert sdf[1, 0] < 0  # interior -> negative
    assert sdf[3, 0] > 0  # outside  -> positive


# --------------------------------------------------------------------------- #
# Hypercube / Cuboid
# --------------------------------------------------------------------------- #
def test_hypercube_nd_api():
    _seed()
    cube = geometry.Hypercube((0.0, 0.0, 0.0), (1.0, 2.0, 3.0))

    inside = np.array([[0.5, 1.0, 1.0], [2.0, 1.0, 1.0]], dtype="float32")
    np.testing.assert_array_equal(cube.is_inside(inside), [True, False])

    assert cube.uniform_points(16).shape == (16, 3)
    assert cube.random_points(16).shape == (16, 3)
    assert cube.random_boundary_points(16).shape == (16, 3)

    normals = cube.boundary_normal(np.array([[0.0, 1.0, 1.0]], dtype="float32"))
    np.testing.assert_array_equal(normals, [[-1.0, 0.0, 0.0]])


def test_hypercube_periodic_point():
    cube = geometry.Hypercube((0.0, 0.0), (1.0, 1.0))
    periodic = cube.periodic_point(
        {
            "x": np.array([[1.5]], dtype="float32"),
            "y": np.array([[0.5]], dtype="float32"),
        },
        0,
    )
    assert set(periodic) == {"x", "y", "normal_x", "normal_y"}
    assert periodic["x"].shape == (1, 1)


def test_cuboid_boundary_points_and_sdf():
    _seed()
    cuboid = geometry.Cuboid((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))

    bpts = cuboid.random_boundary_points(24)
    assert bpts.shape == (24, 3)
    assert cuboid.on_boundary(bpts).all()

    ubpts = cuboid.uniform_boundary_points(24)
    assert ubpts.shape == (24, 3)
    assert cuboid.on_boundary(ubpts).all()

    sdf = cuboid.sdf_func(
        np.array([[0.5, 0.5, 0.5], [2.0, 0.5, 0.5]], dtype="float32")
    )
    assert sdf.shape == (2, 1)

    with pytest.raises(ValueError, match="Shape of given points"):
        cuboid.sdf_func(np.zeros((2, 2), dtype="float32"))


# --------------------------------------------------------------------------- #
# Hypersphere / Sphere
# --------------------------------------------------------------------------- #
def test_hypersphere_api():
    _seed()
    sphere = geometry.Hypersphere((0.0, 0.0, 0.0), 1.0)

    inside = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype="float32")
    np.testing.assert_array_equal(sphere.is_inside(inside), [True, False])

    boundary = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype="float32")
    np.testing.assert_array_equal(sphere.on_boundary(boundary), [True, True])

    assert sphere.random_points(16).shape == (16, 3)
    assert sphere.random_boundary_points(16).shape == (16, 3)

    normals = sphere.boundary_normal(boundary)
    np.testing.assert_allclose(normals, [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], atol=1e-6)


def test_sphere_uniform_boundary_points_and_sdf():
    sphere = geometry.Sphere((0.0, 0.0, 0.0), 2.0)

    bpts = sphere.uniform_boundary_points(16)
    assert bpts.shape == (16, 3)
    np.testing.assert_allclose(np.linalg.norm(bpts, axis=1), 2.0, atol=1e-5)

    sdf = sphere.sdf_func(
        np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]], dtype="float32")
    )
    assert sdf.shape == (2, 1)
    # NOTE: Sphere.sdf_func returns radius - distance, i.e. inverted sign
    # relative to the "inside is negative" convention.
    assert sdf[0, 0] == pytest.approx(-2.0, abs=1e-6)
    assert sdf[1, 0] == pytest.approx(1.0, abs=1e-6)

    with pytest.raises(ValueError, match="Shape of given points"):
        sphere.sdf_func(np.zeros((2, 2), dtype="float32"))


# --------------------------------------------------------------------------- #
# sampler
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("method", ["pseudo", "LHS", "Halton", "Hammersley", "Sobol"])
def test_sampler_methods(method):
    _seed()
    samples = sampler.sample(32, 3, method)
    assert samples.shape == (32, 3)
    if method != "pseudo":
        assert np.all(samples >= 0.0) and np.all(samples <= 1.0)


def test_sampler_rejects_unknown_method():
    with pytest.raises(ValueError, match="Sampling method"):
        sampler.sample(8, 2, "nonexistent")


def test_sampler_hammersley_1d_and_sobol_lowdim():
    # exercises the Hammersly(ndim==1) and Sobol(ndim<3) branches
    assert sampler.sample(8, 1, "Hammersley").shape == (8, 1)
    assert sampler.sample(8, 2, "Sobol").shape == (8, 2)
    assert sampler.sample(8, 4, "Sobol").shape == (8, 4)


# --------------------------------------------------------------------------- #
# TimeDomain / TimeXGeometry
# --------------------------------------------------------------------------- #
def test_timedomain_construction_variants():
    td_step = geometry.TimeDomain(0.0, 1.0, time_step=0.25)
    assert td_step.num_timestamps == 4
    np.testing.assert_allclose(td_step.timestamps, [0.0, 0.25, 0.5, 0.75])

    td_stamps = geometry.TimeDomain(0.0, 1.0, timestamps=(0.0, 0.3, 0.7))
    assert td_stamps.num_timestamps == 3
    np.testing.assert_allclose(td_stamps.timestamps, [0.0, 0.3, 0.7])

    td_plain = geometry.TimeDomain(0.0, 1.0)
    assert td_plain.timestamps is None

    with pytest.raises(AssertionError, match="cannot be both set"):
        geometry.TimeDomain(0.0, 1.0, time_step=0.1, timestamps=(0.0, 0.5))


def test_timedomain_on_initial():
    td = geometry.TimeDomain(0.0, 1.0)
    np.testing.assert_array_equal(
        td.on_initial(np.array([0.0, 0.01, 0.5])), [True, False, False]
    )


def test_timexgeometry_basic_queries():
    _seed()
    td = geometry.TimeDomain(0.0, 1.0, time_step=0.25)
    geom = geometry.Rectangle((0.0, 0.0), (1.0, 1.0))
    tx = geometry.TimeXGeometry(td, geom)

    assert tx.dim_keys == ("t", "x", "y")

    pts = np.array(
        [[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.5]], dtype="float32"
    )
    np.testing.assert_array_equal(tx.on_initial(pts), [True, False, False])
    np.testing.assert_array_equal(tx.on_boundary(pts), [False, True, False])

    normals = tx.boundary_normal(np.array([[0.0, 0.0, 0.5]], dtype="float32"))
    assert normals.shape == (1, 3)


def test_timexgeometry_uniform_points_with_time_step():
    td = geometry.TimeDomain(0.0, 1.0, time_step=0.25)
    geom = geometry.Rectangle((0.0, 0.0), (1.0, 1.0))
    tx = geometry.TimeXGeometry(td, geom)

    pts = tx.uniform_points(20)
    assert pts.shape == (20, 3)


def test_timexgeometry_uniform_points_without_time_step():
    td = geometry.TimeDomain(0.0, 1.0)
    geom = geometry.Rectangle((0.0, 0.0), (1.0, 1.0))
    tx = geometry.TimeXGeometry(td, geom)

    pts = tx.uniform_points(50)
    assert pts.shape[1] == 3
    assert len(pts) <= 50


def test_timexgeometry_uniform_points_with_timestamps():
    td = geometry.TimeDomain(0.0, 1.0, timestamps=(0.0, 0.25, 0.5, 1.0))
    geom = geometry.Rectangle((0.0, 0.0), (1.0, 1.0))
    tx = geometry.TimeXGeometry(td, geom)

    pts = tx.uniform_points(12)
    assert pts.shape == (12, 3)


def test_timedomain_sdf_module_requires_warp():
    """`sdf.signed_distance_field` must fail clearly when warp is absent."""
    import importlib.util

    from ppsci.geometry import sdf as sdf_module

    if importlib.util.find_spec("warp") is not None:
        pytest.skip("warp is installed; the guard branch is unreachable")
    with pytest.raises(ModuleNotFoundError, match="warp"):
        sdf_module.signed_distance_field(
            [(0.0, 0.0, 0.0)], np.array([0]), [(0.0, 0.0, 0.0)]
        )


if __name__ == "__main__":
    pytest.main()


# --------------------------------------------------------------------------- #
# TimeXGeometry: sampling variants
# --------------------------------------------------------------------------- #
def _time_geoms():
    td = geometry.TimeDomain(0.0, 1.0)
    td_step = geometry.TimeDomain(0.0, 1.0, time_step=0.25)
    td_stamps = geometry.TimeDomain(0.0, 1.0, timestamps=(0.0, 0.5, 1.0))
    rect = geometry.Rectangle((0.0, 0.0), (1.0, 1.0))
    return {
        "plain": geometry.TimeXGeometry(td, rect),
        "step": geometry.TimeXGeometry(td_step, rect),
        "stamps": geometry.TimeXGeometry(td_stamps, rect),
    }


def test_timex_random_points_requires_time_step_or_timestamps():
    td = geometry.TimeDomain(0.0, 1.0)
    tx = geometry.TimeXGeometry(td, geometry.Rectangle((0.0, 0.0), (1.0, 1.0)))
    with pytest.raises(ValueError, match="Either time_step or timestamps"):
        tx.random_points(16)


def test_timex_random_points_with_time_step():
    _seed()
    tx = _time_geoms()["step"]
    pts = tx.random_points(24)
    assert pts.shape[1] == 3


def test_timex_random_points_interval_and_cuboid_geoms():
    _seed()
    td = geometry.TimeDomain(0.0, 1.0, time_step=0.2)
    for geom in (
        geometry.Interval(0.0, 1.0),
        geometry.Cuboid((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
    ):
        tx = geometry.TimeXGeometry(td, geom)
        pts = tx.random_points(12)
        assert pts.shape[1] == 1 + geom.ndim


def test_timex_uniform_boundary_points():
    _seed()
    tx = _time_geoms()["step"]
    pts = tx.uniform_boundary_points(20)
    assert pts.shape[1] == 3


def test_timex_random_boundary_points_with_timestamps():
    _seed()
    tx = _time_geoms()["stamps"]
    pts = tx.random_boundary_points(20)
    assert pts.shape[1] == 3


def test_timex_random_boundary_points_with_time_step():
    _seed()
    tx = _time_geoms()["step"]
    pts = tx.random_boundary_points(20)
    assert pts.shape[1] == 3


def test_timex_initial_points():
    _seed()
    tx = _time_geoms()["plain"]
    uniform = tx.uniform_initial_points(12)
    assert uniform.shape == (12, 3)
    np.testing.assert_allclose(uniform[:, 0], 0.0)

    random_pts = tx.random_initial_points(12)
    assert random_pts.shape == (12, 3)
    np.testing.assert_allclose(random_pts[:, 0], 0.0)


def test_timex_periodic_point():
    tx = _time_geoms()["plain"]
    periodic = tx.periodic_point(
        {
            "t": np.array([[0.5]], dtype="float32"),
            "x": np.array([[0.0]], dtype="float32"),
            "y": np.array([[0.5]], dtype="float32"),
        },
        1,
    )
    assert "t" in periodic
    assert periodic["t"].shape == (1, 1)


def test_timex_sample_initial_interior_with_criteria_and_sdf():
    _seed()
    tx = _time_geoms()["plain"]
    # `criteria` keeps x >= 0.5; the rectangle exposes an sdf_func
    sampled = tx.sample_initial_interior(
        12, criteria=lambda t, x, y: (x >= 0.5).ravel()
    )
    assert set(sampled) >= {"t", "x", "y", "sdf"}
    assert sampled["sdf"].shape == (12, 1)
    assert np.all(sampled["x"] >= 0.5)

    # evenly=True takes the uniform-initial-points branch
    even = tx.sample_initial_interior(8, evenly=True)
    assert even["t"].shape == (8, 1)


def test_timex_sample_initial_interior_unsatisfiable_raises():
    tx = _time_geoms()["plain"]
    # NOTE: criteria must return a boolean mask; a float mask would be used as
    # an index and raise IndexError before the retry limit is reached.
    with pytest.raises(ValueError, match="Sample initial interior points failed"):
        tx.sample_initial_interior(
            4, criteria=lambda t, x, y: np.zeros(x.shape, dtype=bool).ravel()
        )


def test_timex_str():
    tx = _time_geoms()["plain"]
    text = str(tx)
    assert "TimeXGeometry" in text
    assert "dim_keys" in text
