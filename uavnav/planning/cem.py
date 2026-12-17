"""Coarse planning by the cross-entropy method (CEM) inside an obstacle predictor.

Every CEM candidate is scored against the obstacles' OWN reaction to that candidate
(the predictor is conditioned on the candidate UAV trajectory; the UAV itself follows
exact double-integrator physics). The best candidate becomes a time-consistent initial
guess for DCA. Candidates are kept inside the flight envelope by construction: sampled
accelerations are projected into the acceleration envelope and the rollout projects
every velocity into the velocity envelope.
"""
import numpy as np

from uavnav import envelope as env

D_SAFE = 0.5


def phys_rollout(p, v, A, dt):
    """A: (R, H, 3) commanded accelerations -> P, V: (R, H+1, 3) and the accelerations
    actually applied after saturation into the envelope (R, H, 3)."""
    R, Hh, _ = A.shape
    P = np.empty((R, Hh + 1, 3)); V = np.empty((R, Hh + 1, 3)); A_eff = np.empty_like(A)
    P[:, 0] = p; V[:, 0] = v
    for k in range(Hh):
        A_eff[:, k] = env.limit_command(V[:, k], A[:, k], dt)
        P[:, k + 1] = P[:, k] + dt * V[:, k] + 0.5 * dt * dt * A_eff[:, k]
        V[:, k + 1] = V[:, k] + dt * A_eff[:, k]
    return P, V, A_eff


def extend_to_goal(P, V, goal, n_more, dt, v_cruise=1.5):
    """Append n_more steps of a PD controller towards the goal (physics), so the initial
    guess covers the whole DCA horizon while staying consistent in time."""
    P = list(P); V = list(V)
    p, v = P[-1].copy(), V[-1].copy()
    for _ in range(n_more):
        e = goal - p
        dist = np.linalg.norm(e)
        v_ref = e / max(dist, 1e-6) * min(v_cruise, 0.8 * dist)
        u = env.limit_command(v, 1.5 * (v_ref - v), dt)
        p = p + dt * v + 0.5 * dt * dt * u; v = v + dt * u
        P.append(p.copy()); V.append(v.copy())
    return np.array(P), np.array(V)


def cem_plan(p, v, goal, predictor, radii, prefix_P, dt=0.25, horizon=16, pop=200,
             elites=40, iters=4, z_floor=0.8, z_band=None, rng=None,
             z_cruise=None, w_cruise=0.0, std_z=None, vert=None):
    """CEM with obstacles reacting to EACH candidate. prefix_P: (L+1, 3) UAV trajectory
    from now until the plan takes effect (shared by all candidates); the predictor rolls
    out from now. Returns (P_best (H+1, 3), V_best, cost).

    z_cruise / w_cruise penalize deviation from cruise altitude; std_z narrows the
    vertical sampling; vert (M,) marks pillars."""
    rng = rng or np.random.default_rng(0)
    L = len(prefix_P) - 1
    mean = np.zeros((horizon, 3)); std = np.full((horizon, 3), 1.5)
    if std_z is not None:
        std[:, 2] = std_z
    vert = np.zeros(len(radii), dtype=bool) if vert is None else np.asarray(vert, bool)
    r = np.asarray(radii, dtype=float)
    best = (None, None, np.inf)
    lo, hi = (z_floor, np.inf) if z_band is None else z_band
    for _ in range(iters):
        A = env.project_accel(rng.normal(mean, std, size=(pop, horizon, 3)))
        P, V, A = phys_rollout(p, v, A, dt)
        full = np.concatenate([np.repeat(prefix_P[None, :-1], pop, axis=0), P], axis=1)
        C = predictor.rollout(full, dt)[:, :, L:]                     # (pop, M, H+1, 3)
        dv = P[:, None, 1:] - C[:, :, 1:]
        if vert.any():
            dv[:, vert, :, 2] = 0.0                                    # pillar: horizontal distance
        d = np.linalg.norm(dv, axis=-1)                               # (pop, M, H)
        viol = np.maximum(0.0, r[None, :, None] + D_SAFE - d)
        cost = 10.0 * (viol ** 2).sum(axis=(1, 2))
        cost += 0.1 * np.linalg.norm(P[:, 1:] - goal, axis=-1).sum(axis=1)
        cost += 1.0 * np.linalg.norm(P[:, -1] - goal, axis=-1)
        zb = np.maximum(0.0, lo - P[:, 1:, 2]) + np.maximum(0.0, P[:, 1:, 2] - hi)
        cost += 200.0 * (zb + zb ** 2).sum(axis=1)
        if z_cruise is not None and w_cruise > 0:
            cost += w_cruise * ((P[:, 1:, 2] - z_cruise) ** 2).sum(axis=1)
        el = np.argsort(cost)[:elites]
        if cost[el[0]] < best[2]:
            best = (P[el[0]].copy(), V[el[0]].copy(), float(cost[el[0]]))
        mean = A[el].mean(axis=0); std = A[el].std(axis=0) + 0.05
    return best


def straight_seed(p, goal, K, dt, v_cruise=1.5):
    """Straight-line initial guess towards the goal at cruise speed (before any plan exists)."""
    e = goal - p; dist = np.linalg.norm(e)
    s = np.minimum(np.arange(K + 1) * dt * v_cruise, dist)
    return p[None] + (e / max(dist, 1e-9))[None] * s[:, None]
