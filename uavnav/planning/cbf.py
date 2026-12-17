"""Independent safety layer: a CBF-QP that minimally modifies the nominal acceleration.

For each obstacle a barrier h (below) is imposed in the linearized discrete form h' >= (1 - gamma) h over one double-integrator step, together with the
flight band. Obstacle and band constraints have heavily penalized slacks, so the filter
is never infeasible. The flight envelope (uavnav.envelope) is HARD: the command lies in
the acceleration envelope and the next velocity v + dt u lies in the velocity envelope
(u = 0 is always feasible for these rows because the current velocity is inside).
The filter knows nothing about the upper layers except the nominal command and the
current obstacle state. The QP (3 + M + 1 variables) is built directly for OSQP.

Two obstacle barriers (argument `barrier`):
  "sq"     h = ||p - o||^2 - (r + d)^2 (the P5 filter). Its decay condition limits the
           rate of change of the squared distance, so the UAV brakes whenever it passes an
           obstacle at a moderate distance, even tangentially (a wall of pillars).
  "brake"  h = ||p - o|| - (r + d) - max(0, -dd)^2 / (2 a_b), dd = d/dt ||p - o|| (range
           rate, obstacle at constant velocity). h >= 0: the UAV can stop closing the
           distance with deceleration a_b before the margin is reached. A tangential
           pass has a small closing speed and is barely constrained; a head-on approach
           or an obstacle dashing at the UAV is. The one-step condition
           h(next) >= (1 - gamma) h is evaluated exactly at u = 0 and linearized in u.

Obstacle motion in the "brake" barrier (argument `fc_vel`):
  None     constant velocity: the obstacle moves with `vels` over the step and in the
           braking term.
  array    forecast velocities (M, W, 3) from the planner's obstacle forecast (world model or
           ideal), fc_vel[m, j] = velocity over step j from now (NaN row: no forecast). The
           forecast ADDS a second row for the obstacle, the constant-velocity row is kept:
           the command must be safe for both. In the forecast row the obstacle moves by
           dt fc_vel[m, 0] over the step, and the braking term uses the threat velocity: the
           forecast velocity, within the next W - 1 steps, that closes the distance fastest
           (j = 0..W-2 for h now, j = 1..W-1 for h next). A dash or a turn that the forecast
           expects within the look-ahead is braked for in advance, and a dash the forecast
           missed is still seen by the measured velocity (first design, forecast replacing the
           measurement: the filter missed dashes that had already started; PLAN.md, P8).
"""
import numpy as np
from scipy import sparse

from uavnav import envelope as env

GAMMA = 0.3
SLACK_WEIGHT = 1e4
# With a ceiling (z_ceil set): altitude has relative degree 2, so a one-step constraint
# z+ <= z_ceil cannot brake in time once v_z is large. Second-order (exponential) CBFs
#   h = z - z_floor  and  h = z_ceil - z:   h'' + K1 h' + K0 h >= 0   (double pole at -2)
# are used instead, and the band slack is penalized BAND_W times more than obstacle slack.
K0_BAND, K1_BAND, BAND_W = 4.0, 4.0, 100.0

_OSQP_SETTINGS = dict(eps_abs=1e-5, eps_rel=1e-5, max_iter=10000, polishing=True, verbose=False)


A_BRAKE = 2.0       # braking deceleration of the "brake" barrier (m/s^2, half the UAV limit)
LOOKAHEAD_S = 1.0   # look-ahead of the forecast threat velocity (s)


def _brake_h(pr, vr, R, a_b):
    """Braking barrier and its gradients w.r.t. relative position and velocity."""
    d = max(float(np.linalg.norm(pr)), 1e-6)
    n = pr / d
    rd = float(n @ vr)
    sn = max(0.0, -rd)
    h = d - R - sn * sn / (2.0 * a_b)
    g_p = n + (sn / a_b) * (vr - n * rd) / d
    g_v = (sn / a_b) * n
    return h, g_p, g_v


def _threat(n, V):
    """Row of V (candidate obstacle velocities) that closes the distance fastest along n."""
    return V[int(np.argmax(V @ n))]


def cbf_filter(p, v, u_nom, centers, radii, vels, dt=0.25, d_safe=0.5, z_floor=0.8, z_ceil=None,
               barrier="sq", a_brake=A_BRAKE, fc_vel=None):
    """Return (filtered u, total slack). centers / radii / vels: current obstacle
    snapshot (pillars already moved to the UAV altitude with zero velocity by the caller).
    fc_vel: forecast obstacle velocities for the "brake" barrier (module docstring)."""
    if barrier not in ("sq", "brake"):
        raise ValueError(f"unknown barrier {barrier}")
    if fc_vel is not None and barrier != "brake":
        raise ValueError("forecast velocities need the brake barrier")
    import osqp
    p = np.asarray(p, dtype=float); v = np.asarray(v, dtype=float)
    u_nom = np.asarray(u_nom, dtype=float)
    INF = osqp.constant("OSQP_INFTY")
    M = len(centers)
    fc_rows = ([] if fc_vel is None else
               [m for m in range(M) if np.all(np.isfinite(fc_vel[m]))])   # obstacles with a forecast row
    F = env.N_FACES
    nrm = env.FACE_NORMALS
    n = 3 + M + 1                      # x = [u (3) | s (M+1)]
    # ||u - u_nom||^2 + w ||s||^2  =  1/2 x'Hx + q'x + const
    w_s = np.full(M + 1, 2.0 * SLACK_WEIGHT)
    if z_ceil is not None:
        w_s[M] *= BAND_W
    H = sparse.diags(np.concatenate([np.full(3, 2.0), w_s]), format="csc")
    q = np.concatenate([-2.0 * u_nom, np.zeros(M + 1)])
    n_rows = (F + 1) + (F + 1) + (M + 1) + M + len(fc_rows) + 1 + (z_ceil is not None)
    A = np.zeros((n_rows, n))
    lo = np.empty(n_rows); up = np.empty(n_rows)
    r = 0
    # acceleration envelope
    A[r:r + F, 0:2] = nrm; lo[r:r + F] = -INF; up[r:r + F] = env.A_FACE; r += F
    A[r, 2] = 1.0; lo[r] = -env.A_Z_MAX; up[r] = env.A_Z_MAX; r += 1
    # velocity envelope on v + dt u (each bound relaxed to the current value if v is outside)
    A[r:r + F, 0:2] = dt * nrm; lo[r:r + F] = -INF
    up[r:r + F] = np.maximum(env.V_FACE, nrm @ v[:2]) - nrm @ v[:2]; r += F
    A[r, 2] = dt
    lo[r] = min(env.VZ_MIN, v[2]) - v[2]; up[r] = max(env.VZ_MAX, v[2]) - v[2]; r += 1
    # slacks >= 0
    A[r:r + M + 1, 3:] = np.eye(M + 1); lo[r:r + M + 1] = 0.0; up[r:r + M + 1] = INF; r += M + 1
    for m in range(M):
        rel = p - centers[m]
        if barrier == "sq":
            h = float(rel @ rel - (radii[m] + d_safe) ** 2)
            A[r, 0:3] = dt * dt * rel; A[r, 3 + m] = 1.0
            lo[r] = -GAMMA * h - 2 * dt * float(rel @ (v - vels[m])); up[r] = INF
        else:
            R = radii[m] + d_safe
            vr = v - vels[m]                                             # measured velocity
            h0, _, _ = _brake_h(rel, vr, R, a_brake)
            h1, g_p, g_v = _brake_h(rel + dt * vr, vr, R, a_brake)      # next step with u = 0
            A[r, 0:3] = 0.5 * dt * dt * g_p + dt * g_v; A[r, 3 + m] = 1.0
            lo[r] = (1.0 - GAMMA) * h0 - h1; up[r] = INF
            if m in fc_rows:                                             # forecast row, same slack
                r += 1
                Vf = fc_vel[m]
                rel1 = rel + dt * (v - Vf[0])
                n0 = rel / max(float(np.linalg.norm(rel)), 1e-6)
                n1 = rel1 / max(float(np.linalg.norm(rel1)), 1e-6)
                h0, _, _ = _brake_h(rel, v - _threat(n0, Vf[:-1]), R, a_brake)
                h1, g_p, g_v = _brake_h(rel1, v - _threat(n1, Vf[1:]), R, a_brake)
                A[r, 0:3] = 0.5 * dt * dt * g_p + dt * g_v; A[r, 3 + m] = 1.0
                lo[r] = (1.0 - GAMMA) * h0 - h1; up[r] = INF
        r += 1
    if z_ceil is None:                           # one-step floor
        A[r, 2] = 0.5 * dt * dt; A[r, 3 + M] = 1.0
        lo[r] = z_floor - p[2] - dt * v[2]; up[r] = INF
    else:                                        # band: ECBF floor + ceiling
        A[r, 2] = 1.0; A[r, 3 + M] = 1.0         # u_z + s >= -K0 (z - z_floor) - K1 v_z
        lo[r] = -K0_BAND * (p[2] - z_floor) - K1_BAND * v[2]; up[r] = INF
        r += 1
        A[r, 2] = 1.0; A[r, 3 + M] = -1.0        # u_z - s <= K0 (z_ceil - z) - K1 v_z
        lo[r] = -INF; up[r] = K0_BAND * (z_ceil - p[2]) - K1_BAND * v[2]
    if barrier == "brake":                       # nominal command already safe: it is the QP optimum
        x0 = np.concatenate([u_nom, np.zeros(M + 1)])
        ax = A @ x0
        if np.all(ax >= lo - 1e-9) and np.all(ax <= up + 1e-9):
            return env.limit_command(v, u_nom, dt), 0.0
    solver = osqp.OSQP()
    solver.setup(H, q, sparse.csc_matrix(A), lo, up, **_OSQP_SETTINGS)
    res = solver.solve(raise_error=False)
    if res.info.status_val not in (1, 2) or res.x is None:
        return env.limit_command(v, u_nom, dt), float("inf")
    x = res.x
    return env.limit_command(v, x[0:3], dt), float(np.sum(np.maximum(x[3:], 0)))
