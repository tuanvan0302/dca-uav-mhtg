"""The shared flight envelope holds in every layer."""
import numpy as np
import pytest

from uavnav import envelope as env
from uavnav.configs import METHODS, planner_params
from uavnav.planning.cbf import cbf_filter
from uavnav.planning.cem import phys_rollout
from uavnav.planning.dca import plan
from uavnav.scenes.pilot import pilot_scene
from uavnav.sensing import parse_sensor
from uavnav.sim import run_episode

DT = 0.25


def _random_inside(rng, n):
    v = env.project_velocity(rng.normal(0, 3, size=(n, 3)))
    return v * rng.uniform(0.3, 1.0, size=(n, 1))


def test_polygon_loss_is_small():
    assert env.MAX_RADIUS_LOSS < 0.0193                     # 1 - cos(pi / 16) = 1.92 %
    ang = np.linspace(0, 2 * np.pi, 3601)
    rim = env.V_XY_MAX * np.stack([np.cos(ang), np.sin(ang), np.zeros_like(ang)], 1)
    r = np.linalg.norm(env.project_velocity(rim)[:, :2], axis=1)
    assert r.min() >= env.V_XY_MAX * (1 - 0.0193) and r.max() <= env.V_XY_MAX + 1e-9


def test_projections_land_inside():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 6, size=(5000, 3))
    assert env.velocity_ok(env.project_velocity(x))
    assert env.accel_ok(env.project_accel(x))
    v = _random_inside(rng, 5000)
    u = env.limit_command(v, rng.normal(0, 10, size=(5000, 3)), DT)
    assert env.accel_ok(u) and env.velocity_ok(v + DT * u)


def test_dca_respects_envelope():
    rng = np.random.default_rng(1)
    prm = planner_params()
    for _ in range(10):
        p0 = np.array([0.0, rng.uniform(-1, 1), 5.0]); v0 = _random_inside(rng, 1)[0]
        obs = [dict(centers=np.array([rng.uniform(3, 8), rng.uniform(-1, 1), rng.uniform(4, 6)]),
                    radii=0.5, rho=0.2) for _ in range(3)]
        res = plan(p0, v0, np.array([20.0, 0, 5]), obs, prm)
        # the solver tolerance is small; the executor saturates the command exactly
        assert env.velocity_ok(res.V[1:], 1e-5) and env.accel_ok(res.U, 1e-5)


def test_cbf_respects_envelope():
    rng = np.random.default_rng(2)
    for _ in range(300):
        p = rng.uniform([0, -3, 1], [20, 3, 9]); v = _random_inside(rng, 1)[0]
        M = rng.integers(0, 6)
        c = p + rng.normal(0, 1.2, size=(M, 3)); r = rng.uniform(0.3, 0.7, M); vo = rng.normal(0, 1, (M, 3))
        u, _ = cbf_filter(p, v, rng.normal(0, 8, 3), c, r, vo, dt=DT, z_ceil=10.0)
        assert env.accel_ok(u, 1e-6) and env.velocity_ok(v + DT * u, 1e-6)


def test_cem_rollout_respects_envelope():
    rng = np.random.default_rng(3)
    P, V, A = phys_rollout(np.zeros(3), np.array([2.5, 0.5, 0.0]), rng.normal(0, 5, size=(200, 16, 3)), DT)
    assert env.velocity_ok(V) and env.accel_ok(A)


@pytest.mark.slow
def test_episode_never_leaves_envelope():
    r = run_episode(pilot_scene("mixed", 1), METHODS["dca_wm_cbf"], prm=planner_params(),
                    sensor=parse_sensor("sphere10"), seed=0)
    assert r["envelope_violations"] == 0
    assert r["vxy_max"] <= env.V_XY_MAX + 1e-6 and env.VZ_MIN - 1e-6 <= r["vz_min"] and r["vz_max"] <= env.VZ_MAX + 1e-6
