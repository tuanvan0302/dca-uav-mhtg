"""DCA planner: the distance constraint holds at every time of the horizon, and the near-pair
selection returns the solution of the full cone program."""
from dataclasses import replace

import numpy as np
import pytest

from uavnav import envelope as env
from uavnav.agents import H_SUB
from uavnav.clearance import step_clearance
from uavnav.configs import planner_params
from uavnav.planning.cem import segment_distance
from uavnav.planning.dca import nearest_point, plan, rollout, stop_distance

GOAL = np.array([20.0, 0.0, 5.0])


def _random_case(rng, M, K=16, dt=0.25):
    p0 = np.array([rng.uniform(0, 12), rng.uniform(-1, 1), rng.uniform(4, 6)])
    v0 = env.project_velocity(np.array([rng.uniform(0, 2.5), *rng.normal(0, 0.4, 2)]))
    obs = []
    while len(obs) < M:
        c = p0 + np.array([rng.uniform(-2, 9), rng.uniform(-4, 4), rng.uniform(-2, 2)])
        ob = dict(centers=c + np.arange(K + 1)[:, None] * dt * rng.normal(0, 0.8, 3), radii=rng.uniform(0.3, 0.6),
                  rho=np.linspace(0.1, 0.5, K + 1), acc=rng.choice([3.5, 4.0, 8.1]), vertical=False)
        if rng.random() < 0.25:
            ob.update(centers=np.repeat(c[None], K + 1, axis=0), acc=0.0, vertical=True)
        d = (p0 - ob["centers"][0]) * [1, 1, not ob["vertical"]]
        if np.linalg.norm(d) > 2.2:
            obs.append(ob)
    return p0, v0, obs


def _true_margin(res, obs, prm, n=60):
    """min over obstacles and a fine time grid of distance - required distance (radius + d + rho)."""
    K, dt, out = prm.K, prm.dt, np.inf
    s = np.linspace(0, dt, n)[:, None]
    for ob in obs:
        c, rho = np.asarray(ob["centers"]), np.asarray(ob["rho"])
        w = np.array([1.0, 1.0, 0.0 if ob["vertical"] else 1.0])
        for k in range(K):
            p = res.P[k] + s * res.V[k] + 0.5 * s ** 2 * res.U[k]
            f = s / dt
            d = np.linalg.norm((p - (1 - f) * c[k] - f * c[k + 1]) * w, axis=1)
            need = ob["radii"] + prm.d_safe + (1 - f[:, 0]) * rho[k] + f[:, 0] * rho[k + 1] + ob["acc"] * dt * dt / 8
            out = min(out, float((d - need).min()))
    return out


def test_plan_without_slack_keeps_the_distance_at_every_time():
    rng, checked = np.random.default_rng(0), 0
    prm = planner_params()
    for _ in range(25):
        p0, v0, obs = _random_case(rng, 8)
        res = plan(p0, v0, GOAL, obs, prm)
        assert res.solved
        P, V = rollout(p0, v0, res.U, prm.dt)
        assert np.allclose(P, res.P, atol=1e-5) and np.allclose(V, res.V, atol=1e-5)
        if res.success:
            checked += 1
            assert _true_margin(res, obs, prm) >= -1e-2 - 1e-6          # total slack tolerance of success
            if res.total_slack < 1e-6:
                assert _true_margin(res, obs, prm) >= -1e-5
    assert checked >= 15


def test_near_pairs_give_the_solution_of_the_full_program():
    rng, prm, fewer = np.random.default_rng(1), planner_params(), 0
    full = replace(prm, near_margin=np.inf)
    U = None
    for _ in range(15):
        p0, v0, obs = _random_case(rng, 10)
        a, b = plan(p0, v0, GOAL, obs, prm, seed_U=U), plan(p0, v0, GOAL, obs, full, seed_U=U)
        assert b.iterations == 1
        np.testing.assert_allclose(a.U, b.U, atol=2e-3)
        assert abs(a.total_slack - b.total_slack) < 1e-4
        fewer += a.n_pairs < b.n_pairs
    assert fewer >= 10


def test_a_violated_far_pair_is_added():
    """With a tiny margin almost every pair is left out at first; the check brings back what matters."""
    rng, prm = np.random.default_rng(2), planner_params(near_margin=0.05)
    more = 0
    for _ in range(12):
        p0, v0, obs = _random_case(rng, 8)
        a, b = plan(p0, v0, GOAL, obs, prm), plan(p0, v0, GOAL, obs, replace(prm, near_margin=np.inf))
        np.testing.assert_allclose(a.U, b.U, atol=2e-3)
        more += a.iterations > 1
    assert more >= 1


def test_goal_velocity_switch():
    prm = planner_params()
    assert stop_distance(prm) == pytest.approx(9.75)
    far = plan(np.array([5.0, 0, 5]), np.array([2.9, 0, 0]), GOAL, [], prm)
    near = plan(np.array([11.0, 0, 5]), np.array([2.9, 0, 0]), GOAL, [], prm)
    assert np.linalg.norm(far.V[-1]) > 2.5
    assert np.linalg.norm(near.V[-1]) < 0.5 and np.linalg.norm(near.P[-1] - GOAL) < 0.5


def test_no_preferred_altitude():
    prm = planner_params()
    for z in (2.0, 8.0):
        res = plan(np.array([0.0, 0, z]), np.zeros(3), np.array([20.0, 0, z]), [], prm)
        np.testing.assert_allclose(res.P[:, 2], z, atol=1e-4)


def test_blocked_uav_still_gets_a_plan():
    """Inside the required distance: the slack keeps the problem solvable and the plan moves away."""
    ob = dict(centers=np.array([0.7, 0.0, 5.0]), radii=0.5, rho=0.1, acc=8.1)
    res = plan(np.array([0.0, 0, 5]), np.zeros(3), GOAL, [ob], planner_params())
    assert res.solved and not res.success and res.total_slack > 0.1
    assert np.linalg.norm(res.P[4] - ob["centers"]) > 1.1


def test_nearest_point_of_triangles():
    rng = np.random.default_rng(3)
    T = rng.normal(0, 1, (200, 3, 3)) + rng.normal(0, 1, (200, 1, 3))
    y = np.linalg.norm(nearest_point(T), axis=1)
    g = np.linspace(0, 1, 61)
    a, b = (x.ravel() for x in np.meshgrid(g, g))
    a, b = a[a + b <= 1], b[a + b <= 1]
    W = np.stack([1 - a - b, a, b], 1)
    brute = np.linalg.norm(np.einsum("wj,qji->qwi", W, T), axis=-1).min(1)
    assert np.all(y <= brute + 1e-9) and np.all(brute - y < 0.12)


def test_step_clearance_matches_a_fine_grid():
    rng, dt, n = np.random.default_rng(4), 0.25, 5
    for _ in range(50):
        p, v, u = rng.normal(0, 0.5, 3), rng.normal(0, 2, 3), rng.normal(0, 3, 3)
        M = 4
        C = rng.normal(0, 1.5, (1, M, 3)) + np.cumsum(rng.normal(0, 0.1, (n + 1, M, 3)), axis=0)
        r, vert = rng.uniform(0.2, 0.5, M), np.array([False, True, False, False])
        got = step_clearance(p, v, u, dt, C, r, vert)
        s = np.linspace(0, dt, 5001)
        k = np.minimum((s / H_SUB).astype(int), n - 1); f = (s / H_SUB - k)[:, None, None]
        c = (1 - f) * C[k] + f * C[k + 1]
        d = (p + s[:, None] * v + 0.5 * s[:, None] ** 2 * u)[:, None] - c
        d[:, vert, 2] = 0.0
        np.testing.assert_allclose(got, np.linalg.norm(d, axis=-1).min(0) - r, atol=6e-4)
        assert np.all(got <= np.linalg.norm(d[[0, 2500, 5000]], axis=-1).min(0) - r + 1e-9)


def test_segment_distance_sees_a_crossing_between_nodes():
    X = np.array([[-1.0, 0.1, 0.0], [1.0, 0.1, 0.0], [1.0, 2.0, 0.0]])
    np.testing.assert_allclose(segment_distance(X), [0.1, np.sqrt(1.01)])


def test_restart_leaves_a_plan_that_crosses_a_pillar():
    """The warm start flies straight through a pillar; one round stays pinned there, the extra
    round from a braking trajectory finds a plan without slack. Without slack nothing is restarted."""
    prm = planner_params()
    p0, v0 = np.array([0.0, 0.05, 5.0]), np.array([2.9, 0.0, 0.0])
    ob = dict(centers=np.array([7.0, 0.0, 5.0]), radii=0.6, rho=0.1, acc=0.0, vertical=True)
    wall = [ob] + [dict(ob, centers=np.array([7.0, y, 5.0])) for y in (-1.6, 1.6)]
    stuck = plan(p0, v0, GOAL, wall, prm, seed_U=np.zeros((prm.K, 3)))
    free = plan(p0, v0, GOAL, wall, replace(prm, restart=True), seed_U=np.zeros((prm.K, 3)))
    assert stuck.total_slack > 0.1 and not stuck.restarted
    assert free.restarted and free.total_slack < 1e-6
    easy = plan(p0, v0, GOAL, [], replace(prm, restart=True))
    assert not easy.restarted
