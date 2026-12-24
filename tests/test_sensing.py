"""Occlusion geometry, negative evidence and memory of hidden obstacles."""
import numpy as np
import pytest

from uavnav.agents import make_const_vel, make_pillar
from uavnav.configs import METHODS, planner_params
from uavnav.scenes import Scene
from uavnav.sensing import Sensor, surely_visible, visible_mask
from uavnav.sim import run_episode

P0, V0, GOAL = np.array([0.0, 0, 5]), np.zeros(3), np.array([20.0, 0, 5])
SPHERE = Sensor(10.0)


def _vis(centers, radii, vert, sensor=SPHERE, p=P0):
    return visible_mask(p, V0, GOAL, np.array(centers, float), np.array(radii, float), np.array(vert), sensor)


def test_object_behind_pillar_is_hidden():
    vis = _vis([[4, 0, 5], [7, 0, 2]], [0.6, 0.4], [True, False])   # pillar blocks at every altitude
    assert vis.tolist() == [True, False]
    vis = _vis([[4, 0, 5], [7, 2.5, 5]], [0.6, 0.4], [True, False])
    assert vis.tolist() == [True, True]


def test_partial_occlusion_counts_as_visible():
    # the occluder covers the center ray but not the rim of the larger object behind it
    vis = _vis([[3, 0, 5], [6, 0, 5]], [0.25, 0.7], [False, False])
    assert vis.tolist() == [True, True]
    vis = _vis([[3, 0, 5], [6, 0, 5]], [0.6, 0.4], [False, False])
    assert vis.tolist() == [True, False]


def test_range_and_no_occlusion_option():
    assert _vis([[11.0, 0, 5]], [0.5], [False]).tolist() == [False]                # surface 10.5 m away
    assert _vis([[10.3, 0, 5]], [0.5], [False]).tolist() == [True]
    no_occ = Sensor(10.0, None, occlusion=False)
    assert _vis([[4, 0, 5], [7, 0, 5]], [0.6, 0.4], [True, False], no_occ).tolist() == [True, True]


def test_uav_inside_occluder_is_ignored():
    vis = _vis([[0.2, 0, 5], [5, 0, 5]], [0.5, 0.4], [False, False])
    assert vis.tolist() == [True, True]


def test_negative_evidence_ignores_positions_behind_occluders():
    pred = np.array([[7.0, 0, 5]]); rad = np.array([0.5])
    clear = surely_visible(P0, V0, GOAL, pred, rad, np.array([False]), SPHERE)
    occluders = (np.array([[4.0, 0, 5]]), np.array([0.6]), np.array([True]), np.array([0]), np.array([1]))
    behind = surely_visible(P0, V0, GOAL, pred, rad, np.array([False]), SPHERE, occluders=occluders)
    assert clear.tolist() == [True] and behind.tolist() == [False]


def _crossing_scene():
    """A pillar between the UAV and a drone that crosses behind it; the UAV backs away
    along the axis, so it stays in the pillar's shadow line."""
    rng = np.random.default_rng(0)
    specs = [make_pillar(rng, 3.5, 0.0, r=0.8),
             make_const_vel(rng, np.array([7.0, -2.5, 5.0]), np.array([0.0, 1.0, 0.0]))]
    return Scene("crossing_test", specs, np.array([0.0, 0, 5]), np.array([-2.0, 0, 5]), t_max=5.0)


@pytest.mark.slow
@pytest.mark.parametrize("key, expect_memory", [("dca", True), ("dca_wm_cbf", True), ("dca_wm_cbf_nomem", False)])
def test_hidden_drone_is_remembered(key, expect_memory):
    r = run_episode(_crossing_scene(), METHODS[key], prm=planner_params(), sensor=SPHERE, seed=0,
                    log=True)
    vis = np.array(r["trace"]["vis"])[:, 1]
    assert (~vis).any() and vis.any()                       # the drone does get hidden
    if expect_memory:
        mem = np.array(r["trace"]["mem"])[:, 1]
        assert mem[~vis].any()
    else:
        assert "mem" not in r["trace"]
