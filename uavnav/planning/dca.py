"""Penalty DCA trajectory optimizer for one UAV avoiding obstacles.

Problem: minimize
    J = sum_k [ alpha ||u_k||^2 + beta ||u_{k+1} - u_k||^2 ] + gamma ||p_K - goal||^2
        + gamma_v ||v_K||^2 + w_cruise sum_k (z_k - z_cruise)^2
subject to
    (R1) double-integrator dynamics, (R2) initial state,
    (R3) speed / acceleration / flight-band limits,
    (R4) safety ||p_k - o_mk|| >= r_mk + d + rho_k for every obstacle m and step k.

(R4) is a difference of convex functions. The algorithm linearizes the Euclidean norm
at the visited points (the set of linearization points accumulates, so the safety
condition tightens monotonically), adds a penalty proportional to the slack variables
s_mk >= 0 and increases the penalty weight (exact penalty theory). Each subproblem is a
convex QP solved directly with OSQP on a matrix built once per call.

Obstacles are time-varying: centers o_mk, radii r_mk and forecast margin rho_k per
horizon step. Pillars ('vertical': True) use the horizontal distance.

(R3) speed and acceleration limits are the shared flight envelope (uavnav.envelope):
horizontal speed and acceleration inside inscribed 16-gons, vertical speed in
[VZ_MIN, VZ_MAX], |u_z| <= A_Z_MAX. They are hard constraints.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy import sparse

from uavnav import envelope as env


@dataclass
class PlannerParams:
    K: int = 28               # horizon steps
    dt: float = 0.25          # step (s)
    alpha: float = 1.0        # energy weight
    beta: float = 0.5         # smoothness weight
    gamma: float = 30.0       # terminal goal weight
    z_floor: float = 0.8      # minimum altitude (m), part of (R3)
    z_ceil: float | None = None   # ceiling (m); None = no ceiling
    w_band: float = 1.0       # penalty multiplier of flight-band slack (floor/ceiling) vs obstacle slack
    z_cruise: float | None = None  # preferred cruise altitude
    w_cruise: float = 0.0     # weight of sum_k (z_k - z_cruise)^2
    gamma_v: float = 0.0      # terminal velocity weight gamma_v ||v_K||^2
    d_safe: float = 0.5       # safety margin added to the radius (m)
    tau0: float = 10.0        # initial penalty weight
    tau_factor: float = 4.0   # penalty growth factor
    tau_max: float = 2.0e4
    max_iter: int = 15        # DCA iteration cap per penalty level
    slack_tol: float = 1e-3   # total slack tolerance (m)
    obj_tol: float = 1e-6
    move_tol: float = 1e-3    # convergence: largest move between iterates (m), at the QP accuracy
    qp_max_iter: int = 4000   # OSQP iterations per QP
    qp_accept_max_iter: bool = False   # use the OSQP iterate when the QP hits qp_max_iter
    max_lin_points: int = 6   # linearization points kept per constraint
    reset_lin_on_tau: bool = False
    # Continuous-time padding: (R4) is also imposed at the midpoint of every segment,
    # plus a constant extra margin (0.03 m, calibrated on the dynamic scenarios of paper 1).
    midpoint_cuts: bool = True
    extra_margin: float = 0.03
    # Wall-clock budget (s) for one plan() call; None = unlimited. When exceeded, stop
    # after the current DCA iteration and return the last iterate (anytime solver).
    time_budget: float | None = None
    # Cap on the TOTAL number of DCA iterations of one plan() call (all penalty levels);
    # None = unlimited. The deterministic counterpart of time_budget.
    iter_cap: int | None = None


@dataclass
class PlanResult:
    P: np.ndarray             # (K+1, 3) positions
    V: np.ndarray             # (K+1, 3) velocities
    U: np.ndarray             # (K, 3) commanded accelerations
    success: bool
    min_clearance: float      # min_k,m (||p_k - o_m|| - r_m)
    total_slack: float
    iterations: int
    solve_time: float         # seconds
    obj_history: list = field(default_factory=list)
    budget_hit: bool = False  # stopped early by time_budget or iter_cap


def _normalize_obstacles(obstacles, K: int):
    """Forecast dicts -> O (M, K+1, 3) centers, R (M, K+1) radii, RHO (M, K+1) margins.
    Each dict has 'centers' ((K+1, 3) or (3,)), 'radii' ((K+1,) or scalar) and
    optionally 'rho' ((K+1,) or scalar). A (center, radius) tuple is a static obstacle."""
    M = len(obstacles)
    O = np.zeros((M, K + 1, 3))
    R = np.zeros((M, K + 1))
    RHO = np.zeros((M, K + 1))
    for m, ob in enumerate(obstacles):
        if isinstance(ob, dict):
            c = np.asarray(ob["centers"], dtype=float)
            O[m] = c if c.shape == (K + 1, 3) else np.repeat(c.reshape(1, 3), K + 1, axis=0)
            r = np.asarray(ob["radii"], dtype=float)
            R[m] = r if r.shape == (K + 1,) else float(r) * np.ones(K + 1)
            if "rho" in ob and ob["rho"] is not None:
                rho = np.asarray(ob["rho"], dtype=float)
                RHO[m] = rho if rho.shape == (K + 1,) else float(rho) * np.ones(K + 1)
        else:
            o, r = ob
            O[m] = np.asarray(o, dtype=float)[None, :].repeat(K + 1, axis=0)
            R[m] = float(r)
    return O, R, RHO


def _vertical_mask(obstacles):
    return np.array([bool(isinstance(ob, dict) and ob.get("vertical", False)) for ob in obstacles],
                    dtype=bool)


def _dist(P, O, vert):
    """||P - O|| (horizontal if vert)."""
    d = P - O
    if vert:
        d = d[..., :2]
    return np.linalg.norm(d, axis=-1)


def _midpoint_arrays(O, R, RHO):
    """Centers, radii and margins at segment midpoints (linear interpolation)."""
    return (0.5 * (O[:, :-1] + O[:, 1:]),
            0.5 * (R[:, :-1] + R[:, 1:]),
            0.5 * (RHO[:, :-1] + RHO[:, 1:]))


def _true_penalized_objective(P, V, U, goal, O, R, RHO, prm: PlannerParams, tau: float, vert=None):
    """Penalized objective evaluated with the TRUE Euclidean distance (not linearized),
    at the nodes and, with midpoint cuts, at segment midpoints."""
    K, dt = prm.K, prm.dt
    if vert is None:
        vert = np.zeros(O.shape[0], dtype=bool)
    cost = prm.alpha * float(np.sum(U ** 2))
    if K > 1:
        cost += prm.beta * float(np.sum(np.diff(U, axis=0) ** 2))
    cost += prm.gamma * float(np.sum((P[-1] - goal) ** 2))
    if prm.gamma_v > 0:
        cost += prm.gamma_v * float(np.sum(V[-1] ** 2))
    if prm.z_cruise is not None and prm.w_cruise > 0:
        cost += prm.w_cruise * float(np.sum((P[1:, 2] - prm.z_cruise) ** 2))
    pen = 0.0
    for m in range(O.shape[0]):
        dist = _dist(P[1:], O[m, 1:], vert[m])
        pen += float(np.sum(np.maximum(
            0.0, R[m, 1:] + prm.d_safe + prm.extra_margin + RHO[m, 1:] - dist)))
    if prm.midpoint_cuts and O.shape[0]:
        O_mid, R_mid, RHO_mid = _midpoint_arrays(O, R, RHO)
        P_mid = P[:-1] + 0.5 * dt * V[:-1] + 0.125 * dt * dt * U
        for m in range(O.shape[0]):
            dist = _dist(P_mid, O_mid[m], vert[m])
            pen += float(np.sum(np.maximum(
                0.0, R_mid[m] + prm.d_safe + prm.extra_margin + RHO_mid[m] - dist)))
    return cost + tau * pen, pen


class _OsqpSubproblem:
    """DCA convex subproblem built ONCE as a sparse OSQP matrix:
    min 1/2 x'Hx + q'x  s.t.  l <= Ax <= u.

    The sparsity pattern is fixed: every constraint (m, k) owns L = max_lin_points cut
    rows (L more for the segment midpoint). Each DCA iteration only updates the cut
    normals, their lower bounds (unused rows get -inf) and the penalty weight in q;
    OSQP keeps the structure and warm-starts from the previous solution.

    Variables x = [P (K+1)x3 | V (K+1)x3 | U Kx3 | S MxK (k=1..K) | Sfl K+1 | S_mid MxK]."""

    _OK_STATUS = (1, 2)   # OSQP_SOLVED, OSQP_SOLVED_INACCURATE (7 = OSQP_MAX_ITER_REACHED)
    # 1 mm accuracy is enough for a trajectory; the iteration cap removes the rare very slow
    # solves (a failed solve keeps the previous DCA iterate).
    SETTINGS = dict(eps_abs=1e-3, eps_rel=1e-3, max_iter=4000, polishing=True,
                    warm_starting=True, verbose=False)

    def __init__(self, p0, v0, goal, O, R, RHO, O_mid, R_mid, RHO_mid, prm: PlannerParams):
        import osqp
        self._osqp = osqp
        self.settings = dict(self.SETTINGS, max_iter=prm.qp_max_iter)
        self.ok_status = self._OK_STATUS + ((7,) if prm.qp_accept_max_iter else ())
        INF = osqp.constant("OSQP_INFTY")
        self.INF = INF
        K, dt, L = prm.K, prm.dt, prm.max_lin_points
        M = O.shape[0]
        self.K, self.M, self.L, self.dt = K, M, L, dt
        self.use_mid = bool(prm.midpoint_cuts and M)

        # ---- variable offsets
        iP = 0
        iV = iP + 3 * (K + 1)
        iU = iV + 3 * (K + 1)
        iS = iU + 3 * K
        nS = M * K
        iSfl = iS + nS
        iSm = iSfl + (K + 1)
        nSm = M * K if self.use_mid else 0
        n = iSm + nSm
        self.iP, self.iV, self.iU, self.n = iP, iV, iU, n

        # ---- objective: alpha||U||^2 + beta||dU||^2 + gamma||p_K - goal||^2 + tau * sum(slack)
        Hu = 2.0 * prm.alpha * sparse.eye(K, format="csc")
        if K > 1:
            Dm = sparse.diags([-np.ones(K - 1), np.ones(K - 1)], [0, 1], shape=(K - 1, K))
            Hu = Hu + 2.0 * prm.beta * (Dm.T @ Dm)
        Hu3 = sparse.kron(Hu, sparse.eye(3)).tocoo()   # U layout: index 3k + i
        h_rows = np.concatenate([Hu3.row + iU, iP + 3 * K + np.arange(3)])
        h_cols = np.concatenate([Hu3.col + iU, iP + 3 * K + np.arange(3)])
        h_vals = np.concatenate([Hu3.data, np.full(3, 2.0 * prm.gamma)])
        if prm.gamma_v > 0:                           # gamma_v ||v_K||^2 (target velocity 0)
            iv = iV + 3 * K + np.arange(3)
            h_rows = np.concatenate([h_rows, iv]); h_cols = np.concatenate([h_cols, iv])
            h_vals = np.concatenate([h_vals, np.full(3, 2.0 * prm.gamma_v)])
        cruise = prm.z_cruise is not None and prm.w_cruise > 0
        if cruise:                                    # w * sum_{k>=1} (z_k - z_cruise)^2
            iz = iP + 3 * np.arange(1, K + 1) + 2
            h_rows = np.concatenate([h_rows, iz]); h_cols = np.concatenate([h_cols, iz])
            h_vals = np.concatenate([h_vals, np.full(K, 2.0 * prm.w_cruise)])
        H = sparse.csc_matrix((h_vals, (h_rows, h_cols)), shape=(n, n))
        self.H = sparse.triu(H, format="csc")
        self.q0 = np.zeros(n)
        self.q0[iP + 3 * K: iP + 3 * K + 3] = -2.0 * prm.gamma * np.asarray(goal, dtype=float)
        if cruise:
            self.q0[iz] += -2.0 * prm.w_cruise * prm.z_cruise
        self.vert = np.zeros(M, dtype=bool)
        self.band_idx = np.arange(iSfl, iSfl + K + 1)
        self.w_band = prm.w_band
        self.slack_idx = np.concatenate([np.arange(iS, iS + nS),
                                         np.arange(iSfl, iSfl + K + 1),
                                         np.arange(iSm, iSm + nSm)]).astype(int)

        # ---- constraints, assembled block by block (rows, cols, values, bounds)
        rows, cols, vals, lo, up = [], [], [], [], []
        nrow = [0]

        def block(n_rows, r_local, c, v, l, u):
            r0 = nrow[0]
            rows.append(np.asarray(r_local, dtype=np.int64) + r0)
            cols.append(np.asarray(c, dtype=np.int64))
            vals.append(np.asarray(v, dtype=float))
            lo.append(np.broadcast_to(np.asarray(l, dtype=float), (n_rows,)).copy())
            up.append(np.broadcast_to(np.asarray(u, dtype=float), (n_rows,)).copy())
            nrow[0] += n_rows
            return r0

        def entries():
            return sum(len(v) for v in vals)

        a3 = np.arange(3)
        # (R2) p_0, v_0
        block(6, np.arange(6), np.concatenate([iP + a3, iV + a3]), np.ones(6),
              np.concatenate([p0, v0]), np.concatenate([p0, v0]))
        # (R1) dynamics: 3K position rows then 3K velocity rows
        j = np.arange(3 * K)                      # j = 3k + i
        block(3 * K, np.repeat(j, 4),
              np.stack([iP + j + 3, iP + j, iV + j, iU + j], axis=1).ravel(),
              np.tile([1.0, -1.0, -dt, -0.5 * dt * dt], 3 * K), 0.0, 0.0)
        block(3 * K, np.repeat(j, 3),
              np.stack([iV + j + 3, iV + j, iU + j], axis=1).ravel(),
              np.tile([1.0, -1.0, -dt], 3 * K), 0.0, 0.0)
        # (R3) flight envelope, k = 1..K (v_0 is given). Each bound is relaxed to the value
        # at v_0 when v_0 is (numerically) outside it, so the QP is always feasible.
        kk = np.arange(K + 1)
        kv = np.arange(1, K + 1)
        F = env.N_FACES
        nrm = env.FACE_NORMALS
        v0 = np.asarray(v0, dtype=float)
        # horizontal speed: n_f . v_xy,k <= V_FACE  (F rows per step)
        b_v = np.maximum(env.V_FACE, nrm @ v0[:2])                       # (F,)
        r_loc = np.repeat(np.arange(F * K), 2)
        c_loc = (iV + 3 * np.repeat(kv, F)[:, None] + np.arange(2)[None, :]).ravel()
        block(F * K, r_loc, c_loc, np.tile(nrm, (K, 1)).ravel(), -INF, np.tile(b_v, K))
        # vertical speed: VZ_MIN <= v_z,k <= VZ_MAX
        block(K, np.arange(K), iV + 3 * kv + 2, np.ones(K),
              min(env.VZ_MIN, float(v0[2])), max(env.VZ_MAX, float(v0[2])))
        # horizontal acceleration: n_f . u_xy,k <= A_FACE
        ku = np.arange(K)
        c_loc = (iU + 3 * np.repeat(ku, F)[:, None] + np.arange(2)[None, :]).ravel()
        block(F * K, r_loc, c_loc, np.tile(nrm, (K, 1)).ravel(), -INF, env.A_FACE)
        # vertical acceleration: |u_z,k| <= A_Z_MAX
        block(K, np.arange(K), iU + 3 * ku + 2, np.ones(K), -env.A_Z_MAX, env.A_Z_MAX)
        # (R3) floor: Sfl >= 0 and z_k + Sfl_k >= z_floor
        block(K + 1, np.arange(K + 1), iSfl + kk, np.ones(K + 1), 0.0, INF)
        block(K + 1, np.repeat(kk, 2),
              np.stack([iP + 3 * kk + 2, iSfl + kk], axis=1).ravel(),
              np.ones(2 * (K + 1)), prm.z_floor, INF)
        # (R3) ceiling (optional): z_k - Sfl_k <= z_ceil, sharing the floor slack
        if prm.z_ceil is not None:
            block(K + 1, np.repeat(kk, 2),
                  np.stack([iP + 3 * kk + 2, iSfl + kk], axis=1).ravel(),
                  np.tile([1.0, -1.0], K + 1), -INF, prm.z_ceil)
        # slacks >= 0
        if nS:
            block(nS, np.arange(nS), iS + np.arange(nS), np.ones(nS), 0.0, INF)
        if nSm:
            block(nSm, np.arange(nSm), iSm + np.arange(nSm), np.ones(nSm), 0.0, INF)
        # (R4) node cuts: row (m, k, j), 4 entries [n_x, n_y, n_z | S_mk]
        if M:
            nc = M * K * L
            mm, kq, _ = np.meshgrid(np.arange(M), np.arange(1, K + 1), np.arange(L), indexing="ij")
            mm, kq = mm.ravel(), kq.ravel()
            c_cut = np.stack([iP + 3 * kq, iP + 3 * kq + 1, iP + 3 * kq + 2,
                              iS + mm * K + (kq - 1)], axis=1).ravel()
            self.cut_e0 = entries()
            self.cut_r0 = block(nc, np.repeat(np.arange(nc), 4), c_cut,
                                np.tile([1.0, 0.0, 0.0, 1.0], nc), -INF, INF)
            self.need = R[:, 1:] + prm.d_safe + prm.extra_margin + RHO[:, 1:]   # (M, K)
            self.Ok = O[:, 1:]                                                   # (M, K, 3)
        # (R4) midpoint cuts: n . (p_k + dt/2 v_k + dt^2/8 u_k) + S_mid >= ...
        if self.use_mid:
            nc = M * K * L
            mm, kq, _ = np.meshgrid(np.arange(M), np.arange(K), np.arange(L), indexing="ij")
            mm, kq = mm.ravel(), kq.ravel()
            c_mid = np.stack([iP + 3 * kq, iP + 3 * kq + 1, iP + 3 * kq + 2,
                              iV + 3 * kq, iV + 3 * kq + 1, iV + 3 * kq + 2,
                              iU + 3 * kq, iU + 3 * kq + 1, iU + 3 * kq + 2,
                              iSm + mm * K + kq], axis=1).ravel()
            base = np.array([1.0, 0.0, 0.0, 0.5 * dt, 0.0, 0.0, 0.125 * dt * dt, 0.0, 0.0, 1.0])
            self.mid_e0 = entries()
            self.mid_r0 = block(nc, np.repeat(np.arange(nc), 10), c_mid,
                                np.tile(base, nc), -INF, INF)
            self.need_mid = R_mid + prm.d_safe + prm.extra_margin + RHO_mid       # (M, K)
            self.Om = O_mid                                                       # (M, K, 3)

        rows = np.concatenate(rows); cols = np.concatenate(cols)
        self.vals0 = np.concatenate(vals)
        self.l0 = np.concatenate(lo); self.u0 = np.concatenate(up)
        m_rows = nrow[0]
        # permutation from assembly (COO) order to the CSC data order used by OSQP
        nnz = len(self.vals0)
        tag = sparse.csc_matrix((np.arange(1, nnz + 1, dtype=float), (rows, cols)),
                                shape=(m_rows, n))
        tag.sort_indices()
        if tag.nnz != nnz:
            raise RuntimeError("duplicate entries in the constraint matrix")
        self.perm = tag.data.astype(np.int64) - 1
        self.A_indices, self.A_indptr, self.A_shape = tag.indices, tag.indptr, tag.shape
        self.solver = None

    @staticmethod
    def _cuts(points, O_mk, need, L, INF, vert=None):
        """points: list of Lc arrays (K, 3) (linearization points, shared by every
        obstacle m); returns normals (M, K, L, 3) (unused rows borrow row 0's normal for
        numerical balance) and lower bounds (M, K, L)."""
        Qs = np.stack(points, axis=1)                       # (K, Lc, 3)
        Lc = Qs.shape[1]
        d = Qs[None, :, :, :] - O_mk[:, :, None, :]         # (M, K, Lc, 3)
        if vert is not None and vert.any():                 # pillar: horizontal normal
            d[vert, ..., 2] = 0.0
        nrm = np.linalg.norm(d, axis=-1)
        ok = nrm >= 1e-9
        unit = np.where(ok[..., None], d / np.maximum(nrm, 1e-300)[..., None], 0.0)
        unit[~ok] = np.array([1.0, 0.0, 0.0])
        rhs = need[:, :, None] + np.einsum("mkjc,mkc->mkj", unit, O_mk)
        M, K = need.shape
        U = np.empty((M, K, L, 3))
        U[:, :, :Lc] = unit
        U[:, :, Lc:] = unit[:, :, :1]
        lo = np.full((M, K, L), -INF)
        lo[:, :, :Lc] = np.where(ok, rhs, -INF)
        return U, lo

    def solve(self, tau, hist, hist_mid):
        K, M, L, dt, INF = self.K, self.M, self.L, self.dt, self.INF
        q = self.q0.copy()
        q[self.slack_idx] = tau
        q[self.band_idx] = tau * self.w_band
        vals = self.vals0.copy()
        l = self.l0.copy()
        if M:
            nc = M * K * L
            U, lo = self._cuts(hist, self.Ok, self.need, L, INF, self.vert)
            vv = vals[self.cut_e0: self.cut_e0 + 4 * nc].reshape(M, K, L, 4)
            vv[..., 0:3] = U
            l[self.cut_r0: self.cut_r0 + nc] = lo.ravel()
        if self.use_mid:
            nc = M * K * L
            U, lo = self._cuts(hist_mid, self.Om, self.need_mid, L, INF, self.vert)
            vv = vals[self.mid_e0: self.mid_e0 + 10 * nc].reshape(M, K, L, 10)
            vv[..., 0:3] = U
            vv[..., 3:6] = 0.5 * dt * U
            vv[..., 6:9] = 0.125 * dt * dt * U
            l[self.mid_r0: self.mid_r0 + nc] = lo.ravel()
        Ax = vals[self.perm]
        if self.solver is None:
            A = sparse.csc_matrix((Ax, self.A_indices, self.A_indptr), shape=self.A_shape)
            self.solver = self._osqp.OSQP()
            self.solver.setup(self.H, q, A, l, self.u0, **self.settings)
        else:
            self.solver.update(q=q, l=l, Ax=Ax)
        res = self.solver.solve(raise_error=False)
        if res.info.status_val not in self.ok_status or res.x is None:
            return None
        x = res.x
        P = x[self.iP:self.iV].reshape(K + 1, 3)
        V = x[self.iV:self.iU].reshape(K + 1, 3)
        Uc = x[self.iU:self.iU + 3 * K].reshape(K, 3)
        return P.copy(), V.copy(), Uc.copy()


def plan(p0, v0, goal, obstacles, prm: PlannerParams, seed_P=None) -> PlanResult:
    """Run penalty DCA. obstacles: see _normalize_obstacles."""
    t_start = time.perf_counter()
    K, dt = prm.K, prm.dt
    M = len(obstacles)
    O, R, RHO = _normalize_obstacles(obstacles, K)
    VERT = _vertical_mask(obstacles)
    p0 = np.asarray(p0, dtype=float)
    v0 = np.asarray(v0, dtype=float)
    goal = np.asarray(goal, dtype=float)

    # initial guess: straight line to the goal, or the warm trajectory passed in
    if seed_P is not None and seed_P.shape == (K + 1, 3):
        P_cur = seed_P.copy()
    else:
        ts = np.linspace(0.0, 1.0, K + 1)[:, None]
        P_cur = p0[None, :] * (1 - ts) + goal[None, :] * ts

    O_mid, R_mid, RHO_mid = _midpoint_arrays(O, R, RHO) if M else (None, None, None)
    use_mid = bool(prm.midpoint_cuts and M)

    # Linearization points. Every constraint (m, k) receives a new point at the same
    # iteration and that point is p_k of the iterate, so the point set of (m, k) is the
    # history of visited trajectories at step k, shared by all m:
    #   hist[j][k-1]   = j-th point of node constraint (m, k),      k = 1..K
    #   hist_mid[j][k] = j-th point of midpoint constraint (m, k),  k = 0..K-1
    hist = [P_cur[1:].copy()]
    hist_mid = [0.5 * (P_cur[:-1] + P_cur[1:])] if use_mid else []

    sub = _OsqpSubproblem(p0, v0, goal, O, R, RHO, O_mid, R_mid, RHO_mid, prm)
    sub.vert = VERT

    tau = prm.tau0
    obj_history: list = []
    total_iter = 0
    P_best, V_best, U_best = None, None, None
    total_slack = np.inf
    budget_hit = False

    while True:
        for _ in range(prm.max_iter):
            total_iter += 1
            sol = sub.solve(tau, hist, hist_mid)
            if sol is None:
                break
            P_new, V_new, U_new = sol
            obj_true, pen = _true_penalized_objective(P_new, V_new, U_new, goal, O, R, RHO, prm, tau, VERT)
            obj_history.append(obj_true)
            floor_slack = float(np.sum(np.maximum(0.0, prm.z_floor - P_new[:, 2])))
            if prm.z_ceil is not None:
                floor_slack += float(np.sum(np.maximum(0.0, P_new[:, 2] - prm.z_ceil)))
            total_slack = pen + floor_slack
            P_best, V_best, U_best = P_new, V_new, U_new
            moved = float(np.max(np.abs(P_new - P_cur)))
            hist.append(P_new[1:].copy())
            if len(hist) > prm.max_lin_points:
                del hist[0]
            if use_mid:
                hist_mid.append(P_new[:-1] + 0.5 * dt * V_new[:-1] + 0.125 * dt * dt * U_new)
                if len(hist_mid) > prm.max_lin_points:
                    del hist_mid[0]
            P_cur = P_new
            if prm.time_budget is not None and time.perf_counter() - t_start >= prm.time_budget:
                budget_hit = True
                break
            if prm.iter_cap is not None and total_iter >= prm.iter_cap:
                budget_hit = True
                break
            if moved < prm.move_tol and pen <= prm.slack_tol:
                # Stopping rule: a still trajectory is not enough, old cuts in the window
                # (especially the one built at the initial guess) may pin the trajectory at
                # a point that is not a DCA stationary point. Stop only when every cut in
                # the window sits at the current point; otherwise drop the old cuts.
                spread = max(float(np.max(np.abs(h - P_cur[1:]))) for h in hist)
                if spread <= prm.move_tol:
                    break
                hist = [P_cur[1:].copy()]
                hist_mid = ([P_cur[:-1] + 0.5 * dt * V_new[:-1] + 0.125 * dt * dt * U_new]
                            if use_mid else [])
        # increase the penalty while violations remain; otherwise stop
        if budget_hit or total_slack <= prm.slack_tol or tau >= prm.tau_max or P_best is None:
            break
        tau = min(tau * prm.tau_factor, prm.tau_max)
        if prm.reset_lin_on_tau:
            hist = [P_cur[1:].copy()]
            hist_mid = [0.5 * (P_cur[:-1] + P_cur[1:])] if use_mid else []

    solve_time = time.perf_counter() - t_start
    if P_best is None:
        # complete solver failure: return a BRAKING trajectory to standstill
        P_best = np.empty((K + 1, 3)); V_best = np.empty((K + 1, 3))
        U_best = np.empty((K, 3))
        P_best[0], V_best[0] = p0, v0
        for k in range(K):
            U_best[k] = env.brake(V_best[k], dt)
            V_best[k + 1] = V_best[k] + dt * U_best[k]
            P_best[k + 1] = P_best[k] + dt * V_best[k] + 0.5 * dt * dt * U_best[k]
    if M:
        # true clearance w.r.t. the forecast centers and radii (rho is a planning margin)
        min_clear = min(float(np.min(_dist(P_best, O[m], VERT[m]) - R[m])) for m in range(M))
    else:
        min_clear = np.inf
    success = bool(total_slack <= max(prm.slack_tol, 1e-2))
    return PlanResult(P=P_best, V=V_best, U=U_best, success=success,
                      min_clearance=min_clear, total_slack=float(total_slack),
                      iterations=total_iter, solve_time=solve_time,
                      obj_history=obj_history, budget_hit=budget_hit)
