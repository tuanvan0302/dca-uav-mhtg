"""DCA trajectory optimizer for one UAV avoiding moving obstacles, safe at every time of the horizon.

Problem of one control cycle: minimize over the accelerations U = (u_0 .. u_{K-1})
    J = alpha sum_k ||u_k||^2 + beta sum_k ||u_{k+1} - u_k||^2 + gamma ||p_K - goal||^2
        + gamma_v sigma ||v_K||^2
subject to the double-integrator dynamics, the flight envelope (uavnav.envelope), the flight band
and the distance constraint below. sigma = 1 when the UAV can still stop at the goal within the
horizon (||p_0 - goal|| <= stop_distance(prm)) and 0 otherwise; it is computed before solving.

Distance constraint. On step k the position relative to obstacle m (forecast center moving on a
straight line between nodes) is a quadratic Bezier curve with the control points
    r0 = p_k - o_k,   r1 = p_k + dt/2 v_k - (o_k + o_{k+1})/2,   r2 = p_{k+1} - o_{k+1}.
One wall with normal n, moving with the obstacle, separates the whole curve from the obstacle:
    n . r_j >= c_j - xi  (j = 0, 1, 2),   ||n|| <= 1,   xi >= 0 with cost tau xi,
where c_k = radius + d_safe + rho_k + acc dt^2 / 8 (acc: acceleration bound of the obstacle, which
covers its bending between two nodes) and c_1 is the mean of c_0 and c_2. The normals n are
variables. Pillars ('vertical': True) use horizontal distances.

One DCA round. n . r = ||n + r||^2 / 4 - ||n - r||^2 / 4; the first square is linearized at the
current point (n^i, r^i) and the convex problem that remains is a second-order cone program in
(U, n, xi), solved by Clarabel. Each control cycle runs prm.rounds = 1 round from the plan of the
previous cycle.
Option prm.restart: when that round ends with slack, one more round starts from a braking trajectory
and the plan with less slack is kept. A warm start that crosses an obstacle pins the
walls before and behind it in opposite directions, and one round cannot leave such a plan; the
braking start has no such crossing.

Pairs (obstacle, step) that the UAV cannot reach are dropped: their constraint always holds. Pairs
far from the warm start are left out at first; after the solve, each one is checked against its own
linearized constraint and added if the check fails. When every check passes, the solution is the
solution of the program with all pairs.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from functools import lru_cache

import clarabel
import numpy as np
from scipy import sparse

from uavnav import envelope as env

SLACK_TOL = 1e-2          # total slack (m) below which the constraints count as satisfied
SPEED_BOUND = float(np.hypot(env.V_XY_MAX, max(env.VZ_MAX, -env.VZ_MIN)))   # largest speed in 3D (m/s)


@dataclass
class PlannerParams:
    K: int = 16               # horizon steps
    dt: float = 0.25          # step (s)
    alpha: float = 1.0        # energy weight
    beta: float = 0.5         # smoothness weight
    gamma: float = 30.0       # goal weight on p_K
    gamma_v: float = 30.0     # weight of ||v_K||^2 when the UAV can stop at the goal within the horizon
    a_stop: float = 2.0       # gentle braking deceleration (m/s^2) that defines stop_distance
    z_floor: float = 0.8      # minimum altitude (m)
    z_ceil: float | None = None   # ceiling (m); None = no ceiling
    w_band: float = 20.0      # penalty multiplier of the flight-band slack relative to tau
    d_safe: float = 0.5       # safety margin added to the radius (m)
    tau: float = 1000.0       # penalty weight of the distance slack
    rounds: int = 1           # DCA rounds per call
    restart: bool = False     # extra round from a braking trajectory when the plan has slack
    near_margin: float = 2.0  # pairs closer than this to their wall at the warm start enter the first solve (m)


@dataclass
class PlanResult:
    P: np.ndarray             # (K+1, 3) positions
    V: np.ndarray             # (K+1, 3) velocities
    U: np.ndarray             # (K, 3) commanded accelerations
    success: bool             # solved, and distance and band constraints hold without slack
    min_clearance: float      # lower bound of min_t,m ||p(t) - o_m(t)|| - r_m over the horizon (forecast)
    total_slack: float        # sum of the distance and band slacks (m)
    iterations: int           # cone programs solved
    solve_time: float         # seconds
    n_pairs: int = 0          # (obstacle, step) pairs in the last cone program
    solved: bool = True       # False: solver failure, the plan is a braking trajectory
    restarted: bool = False   # an extra round from the braking trajectory was run


def stop_distance(prm: PlannerParams):
    """Longest distance (m) from which a UAV flying at top speed can still stop at the goal
    within the horizon, braking at a_stop."""
    return env.V_XY_MAX * prm.K * prm.dt - env.V_XY_MAX ** 2 / (2 * prm.a_stop)


def rollout(p0, v0, U, dt):
    """Double-integrator trajectory (P (K+1, 3), V (K+1, 3)) of the accelerations U."""
    V = np.vstack([v0, v0 + dt * np.cumsum(U, axis=0)])
    P = np.vstack([p0, p0 + np.cumsum(dt * V[:-1] + 0.5 * dt * dt * U, axis=0)])
    return P, V


def _normalize_obstacles(obstacles, K, d_safe, dt):
    """Forecast dicts -> centers O (M, K+1, 3), radii R (M, K+1), required distances C (M, K+1)
    and the pillar mask (M,). Keys: 'centers' ((K+1, 3) or (3,)), 'radii' and optional 'rho'
    ((K+1,) or scalar), optional 'acc' (acceleration bound, m/s^2) and 'vertical'."""
    M = len(obstacles)
    O, R, C, vert = np.zeros((M, K + 1, 3)), np.zeros((M, K + 1)), np.zeros((M, K + 1)), np.zeros(M, bool)
    for m, ob in enumerate(obstacles):
        O[m] = ob["centers"]
        R[m] = ob["radii"]
        rho = ob.get("rho")
        C[m] = R[m] + d_safe + (0.0 if rho is None else np.asarray(rho, float)) + ob.get("acc", 0.0) * dt * dt / 8
        vert[m] = ob.get("vertical", False)
    return O, R, C, vert


def nearest_point(T):
    """Point nearest to the origin of each triangle T (n, 3 vertices, 3)."""
    cand = [T[:, 0], T[:, 1], T[:, 2]]
    for a, b in ((0, 1), (1, 2), (0, 2)):
        d = T[:, b] - T[:, a]
        t = np.clip(-(T[:, a] * d).sum(1) / np.maximum((d * d).sum(1), 1e-14), 0.0, 1.0)
        cand.append(T[:, a] + t[:, None] * d)
    e, f = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    ee, ef, ff = (e * e).sum(1), (e * f).sum(1), (f * f).sum(1)
    be, bf = -(e * T[:, 0]).sum(1), -(f * T[:, 0]).sum(1)
    det = ee * ff - ef * ef
    good = det > 1e-12
    dd = np.where(good, det, 1.0)
    x, y = (ff * be - ef * bf) / dd, (ee * bf - ef * be) / dd
    inside = good & (x >= 0) & (y >= 0) & (x + y <= 1)
    q = T[:, 0] + x[:, None] * e + y[:, None] * f
    q[~inside] = 1e6
    cand.append(q)
    S = np.stack(cand, axis=1)
    return S[np.arange(len(T)), (S ** 2).sum(-1).argmin(1)]


class _Pairs:
    """All (obstacle, step) pairs of one call: geometry of the distance constraint."""

    def __init__(self, O, C, vert, dt):
        M, K = len(O), O.shape[1] - 1
        self.dt = dt
        self.m, self.k = (a.ravel() for a in np.meshgrid(np.arange(M), np.arange(K), indexing="ij"))
        m, k = self.m, self.k
        self.S = np.ones((M * K, 3))                                   # pillars: horizontal components only
        self.S[vert[m], 2] = 0.0
        self.D = np.stack([O[m, k], 0.5 * (O[m, k] + O[m, k + 1]), O[m, k + 1]], axis=1) * self.S[:, None]
        self.c = np.stack([C[m, k], 0.5 * (C[m, k] + C[m, k + 1]), C[m, k + 1]], axis=1)
        self.vert = vert[m]

    def relative(self, P, V):
        """Control points relative to the obstacle, (n pairs, 3 points, 3)."""
        k = self.k
        ctrl = np.stack([P[k], P[k] + 0.5 * self.dt * V[k], P[k + 1]], axis=1)
        return ctrl * self.S[:, None] - self.D

    def reachable(self, p0):
        """False where the constraint holds for every trajectory: the ball the UAV can reach by the
        end of the step stays farther than the required distance from the obstacle's path."""
        a = p0 * self.S - self.D[:, 0]
        d = self.D[:, 0] - self.D[:, 2]
        t = np.clip(-(a * d).sum(1) / np.maximum((d * d).sum(1), 1e-14), 0.0, 1.0)
        dist = np.linalg.norm(a + t[:, None] * d, axis=1)
        speed = np.where(self.vert, env.V_XY_MAX, SPEED_BOUND)
        return dist < self.c.max(axis=1) + speed * (self.k + 1) * self.dt


@lru_cache(maxsize=16)
def _base(K, dt, z_floor, z_ceil):
    """Rows that do not depend on the obstacles, for x = [P | V | U | e (band slack, K) | ...]:
    COO triplets of A, right-hand side b and the row indices filled in at every call."""
    iP, iV, iU, iE = 0, 3 * (K + 1), 6 * (K + 1), 9 * K + 6
    rows, cols, vals, b = [], [], [], []

    def add(cs, vs, rhs):
        rows.extend([len(b)] * len(cs)); cols.extend(cs); vals.extend(vs); b.append(rhs)

    for i in range(3):
        add([iP + i], [1.0], 0.0)
    for i in range(3):
        add([iV + i], [1.0], 0.0)
    for k in range(K):
        for i in range(3):
            p, v, u = iP + 3 * k + i, iV + 3 * k + i, iU + 3 * k + i
            add([p + 3, p, v, u], [1.0, -1.0, -dt, -0.5 * dt * dt], 0.0)
            add([v + 3, v, u], [1.0, -1.0, -dt], 0.0)
    n_eq = len(b)
    v_rows = []                                         # per step: horizontal faces, vz upper, vz lower
    for k in range(K):
        v, u, z = iV + 3 * k + 3, iU + 3 * k, iP + 3 * k + 5
        v_rows.append(len(b))
        for n in env.FACE_NORMALS:
            add([v, v + 1], n, env.V_FACE)
        add([v + 2], [1.0], env.VZ_MAX); add([v + 2], [-1.0], -env.VZ_MIN)
        for n in env.FACE_NORMALS:
            add([u, u + 1], n, env.A_FACE)
        add([u + 2], [1.0], env.A_Z_MAX); add([u + 2], [-1.0], env.A_Z_MAX)
        add([z, iE + k], [-1.0, -1.0], -z_floor)
        if z_ceil is not None:
            add([z, iE + k], [1.0, -1.0], z_ceil)
        add([iE + k], [-1.0], 0.0)
    v_rows = np.array(v_rows)[:, None] + np.arange(env.N_FACES + 2)
    return np.array(rows), np.array(cols), np.array(vals, float), np.array(b, float), n_eq, v_rows


def _objective(K, prm, sigma):
    """Upper triangle (rows, cols, values) of the Hessian of J in x."""
    Df = np.diff(np.eye(K), axis=0)
    Hu = 2 * prm.alpha * np.eye(K) + 2 * prm.beta * Df.T @ Df
    a, b = np.nonzero(np.triu(Hu))
    iU, pK, vK = 6 * (K + 1), 3 * K + np.arange(3), 3 * (K + 1) + 3 * K + np.arange(3)
    r = np.concatenate([iU + 3 * a + i for i in range(3)] + [pK, vK])
    c = np.concatenate([iU + 3 * b + i for i in range(3)] + [pK, vK])
    v = np.concatenate([np.tile(Hu[a, b], 3), np.full(3, 2 * prm.gamma), np.full(3, 2 * prm.gamma_v * sigma)])
    return r, c, v


def _solve_cone_program(p0, v0, goal, prm, pairs, q, n_i, r_i, sigma):
    """Convex problem of one DCA round with the pairs q (indices), linearized at (n_i, r_i).
    Returns (P, V, U, normals (len(q), 3), distance slacks (len(q),), band slacks (K,)) or None."""
    K, dt, n = prm.K, prm.dt, len(q)
    iV, iE = 3 * (K + 1), 9 * K + 6
    iN = iE + K
    iX = iN + 3 * n
    nv = iX + n
    R0, C0, W0, b0, n_eq, v_rows = _base(K, dt, prm.z_floor, prm.z_ceil)
    b0 = b0.copy()
    b0[:3], b0[3:6] = p0, v0
    # a measured velocity slightly outside the envelope must not make the problem infeasible
    v_lim = np.append(env.FACE_NORMALS @ v0[:2], [v0[2], -v0[2]]) + 1e-6
    b0[v_rows] = np.maximum(b0[v_rows], v_lim)
    m0 = len(b0)
    rows, cols, vals, b = [R0], [C0], [W0], [b0]
    a = np.arange(n)
    if n:
        S, D, c, k = pairs.S[q], pairs.D[q], pairs.c[q], pairs.k[q]
        z = n_i[q][:, None] + r_i[q]                                                  # (n, 3, 3)
        g = -0.5 * np.einsum("qji,qji->qj", z, D) - 0.25 * (z ** 2).sum(-1) - c
        rows.append(m0 + a); cols.append(iX + a); vals.append(-np.ones(n)); b.append(np.zeros(n))    # xi >= 0
        at = m0 + n + 19 * a                                   # 19 rows per pair: 3 cones of 5 rows, 1 of 4
        bb = np.zeros((n, 19))

        def put(r, cc, w):
            rows.append(r); cols.append(cc); vals.append(np.broadcast_to(w, (n,)))

        for j in range(3):
            ctrl = [(3 * k, 1.0), (iV + 3 * k, 0.5 * dt)] if j == 1 else [(3 * k + (3 if j == 2 else 0), 1.0)]
            bb[:, 5 * j], bb[:, 5 * j + 1] = g[:, j] + 1.0, g[:, j] - 1.0
            bb[:, 5 * j + 2:5 * j + 5] = D[:, j]
            for off in (0, 1):                                 # s_j + 1 and s_j - 1
                put(at + 5 * j + off, iX + a, -1.0)
                for i in range(3):
                    put(at + 5 * j + off, iN + 3 * a + i, -0.5 * z[:, j, i])
                    for o, w in ctrl:
                        put(at + 5 * j + off, o + i, -0.5 * w * z[:, j, i] * S[:, i])
            for i in range(3):                                 # n - r_j
                put(at + 5 * j + 2 + i, iN + 3 * a + i, -1.0)
                for o, w in ctrl:
                    put(at + 5 * j + 2 + i, o + i, w * S[:, i])
        bb[:, 15] = 1.0                                        # ||n|| <= 1
        for i in range(3):
            put(at + 16 + i, iN + 3 * a + i, -1.0)
        b.append(bb.ravel())
    b = np.concatenate(b)
    A = sparse.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(b), nv))
    hr, hc, hv = _objective(K, prm, sigma)
    H = sparse.csc_matrix((hv, (hr, hc)), shape=(nv, nv))
    lin = np.zeros(nv)
    lin[3 * K:3 * K + 3] = -2 * prm.gamma * goal
    lin[iE:iN] = prm.tau * prm.w_band
    lin[iX:] = prm.tau
    cones = [clarabel.ZeroConeT(n_eq), clarabel.NonnegativeConeT(m0 - n_eq + n)]
    cones += [clarabel.SecondOrderConeT(d) for d in (5, 5, 5, 4)] * n
    st = clarabel.DefaultSettings()
    st.verbose = False
    st.direct_solve_method = "qdldl"                           # single thread, reproducible
    sol = clarabel.DefaultSolver(H, lin, A, b, cones, st).solve()
    if sol.status not in (clarabel.SolverStatus.Solved, clarabel.SolverStatus.AlmostSolved):
        return None
    x = np.array(sol.x)
    return (x[:iV].reshape(K + 1, 3), x[iV:2 * iV].reshape(K + 1, 3), x[2 * iV:iE].reshape(K, 3),
            x[iN:iX].reshape(n, 3), np.maximum(x[iX:], 0.0), np.maximum(x[iE:iN], 0.0))


def _braking(v0, K, dt):
    """Accelerations that bring the UAV to a standstill as fast as the envelope allows."""
    U, v = np.empty((K, 3)), v0.copy()
    for k in range(K):
        U[k] = env.brake(v, dt)
        v = v + dt * U[k]
    return U


@dataclass
class _Rounds:
    U: np.ndarray | None      # None: solver failure
    P: np.ndarray | None
    V: np.ndarray | None
    slack: float
    solves: int
    n_pairs: int


def _dca_rounds(p0, v0, goal, prm, pairs, reach, sigma, U):
    """prm.rounds DCA rounds from the trajectory of the accelerations U."""
    P, V = rollout(p0, v0, U, prm.dt)
    solves, slack = 0, np.inf
    r_i = pairs.relative(P, V)
    y = nearest_point(r_i)
    ny = np.linalg.norm(y, axis=1, keepdims=True)
    n_i = np.where(ny > 1e-3, y / np.maximum(ny, 1e-12), [0.0, 1.0, 0.0])     # first wall: faces the nearest point
    for _ in range(max(1, prm.rounds)):
        margin = (np.einsum("qji,qi->qj", r_i, n_i) - pairs.c).min(axis=1)
        keep = reach & (margin < prm.near_margin)
        while True:
            q = np.nonzero(keep)[0]
            sol = _solve_cone_program(p0, v0, goal, prm, pairs, q, n_i, r_i, sigma)
            solves += 1
            if sol is None:
                return _Rounds(None, None, None, np.inf, solves, len(q))
            r_new = pairs.relative(sol[0], sol[1])
            # linearized constraint at n = n_i, xi = 0
            held = (np.einsum("qji,qi->qj", r_new, n_i) - 0.25 * ((r_new - r_i) ** 2).sum(-1) >= pairs.c - 1e-6).all(axis=1)
            missed = reach & ~keep & ~held
            if not missed.any():
                break
            keep = keep | missed
        P, V, U = sol[:3]
        slack = float(sol[4].sum() + sol[5].sum())
        r_i = r_new
        n_i = n_i.copy()
        n_i[q] = sol[3]
    return _Rounds(U, P, V, slack, solves, len(q))


def plan(p0, v0, goal, obstacles, prm: PlannerParams, seed_U=None) -> PlanResult:
    """Plan of one control cycle. obstacles: see _normalize_obstacles. seed_U: accelerations
    (K, 3) of the warm-start trajectory (None = zero)."""
    t_start = time.perf_counter()
    K, dt = prm.K, prm.dt
    p0, v0, goal = (np.asarray(x, dtype=float) for x in (p0, v0, goal))
    O, R, C, vert = _normalize_obstacles(obstacles, K, prm.d_safe, dt)
    pairs = _Pairs(O, C, vert, dt)
    reach = pairs.reachable(p0)
    sigma = float(np.linalg.norm(p0 - goal) <= stop_distance(prm))
    best = _dca_rounds(p0, v0, goal, prm, pairs, reach, sigma,
                       np.zeros((K, 3)) if seed_U is None else np.asarray(seed_U, dtype=float))
    solves, restarted = best.solves, bool(prm.restart and best.slack > SLACK_TOL)
    if restarted:
        other = _dca_rounds(p0, v0, goal, prm, pairs, reach, sigma, _braking(v0, K, dt))
        solves += other.solves
        if other.slack < best.slack:
            best = other
    solved, P, V, U = best.U is not None, best.P, best.V, best.U
    if not solved:                                             # brake to standstill
        U = _braking(v0, K, dt)
        P, V = rollout(p0, v0, U, dt)
    min_clear = np.inf
    if len(obstacles):
        near = np.linalg.norm(nearest_point(pairs.relative(P, V)), axis=1)
        min_clear = float((near - np.maximum(R[pairs.m, pairs.k], R[pairs.m, pairs.k + 1])).min())
    return PlanResult(P=P, V=V, U=U, success=bool(solved and best.slack <= SLACK_TOL), min_clearance=min_clear,
                      total_slack=best.slack, iterations=solves, solve_time=time.perf_counter() - t_start,
                      n_pairs=best.n_pairs, solved=solved, restarted=restarted)
