"""Closed-loop episode simulation.

Two timing modes.

Deterministic (default, used for all main results): every plan takes effect a fixed
number of control cycles after it was started (L = 1; CEM_CYCLES for a call that also runs
CEM) and DCA stops after at most `dca_iters` iterations in total (instead of a wall-clock
budget). Results depend only on the seed, never on the machine. `dca_iters` is chosen so
that a planning call fits in its cycles on the reference machine (see the timing report).

Realtime: compute time advances the simulation clock, like a real system.

  * The control loop runs every dt: measure obstacles -> take the nominal command of
    the active plan -> CBF filters it against the current state -> the UAV flies dt.
    This loop does NOT wait for the planner.
  * The planner (CEM + DCA) runs as a separate thread: it starts at a cycle boundary,
    its wall-clock time T is measured (times compute_scale to emulate slower hardware)
    and its result becomes usable at the first boundary after T, i.e. ceil(T / dt)
    cycles later. Meanwhile the UAV keeps flying the old plan and obstacles keep moving.
  * Latency compensation: the plan is computed from the UAV state PREDICTED at the time
    it takes effect (rolling the current state through the commands executed in
    between) and from obstacle forecasts shifted accordingly; the expected latency is
    the previous one. A late plan is aligned in time (U[s - start] is used).
  * DCA has a time budget (budget_frac * dt minus the time CEM used): it stops after the
    iteration that exceeds the budget and returns the last iterate.
  * The CBF QP (3 + M + 1 variables, milliseconds) is assumed to fit in the control
    cycle; its time is measured and reported.

"""
import math
import time
from dataclasses import replace

import numpy as np

from uavnav import envelope as env
from uavnav.agents import KIND_NAMES, PILLAR, STATIC
from uavnav.dynamics import energy_increment, step
from uavnav.paths import MODEL_SETS, OCWM_CHECKPOINT
from uavnav.planning.cbf import LOOKAHEAD_S as CBF_LOOKAHEAD_S, cbf_filter
from uavnav.planning.cem import cem_plan, extend_to_goal, straight_seed
from uavnav.planning.dca import PlannerParams, plan
from uavnav.predictors import forecast_for_dca, make_predictor, rho_for
from uavnav.rho import FRESH, ClosedLoopScale, RhoModel
from uavnav.sensing import _heading, surely_visible, visible_mask
from uavnav.tracking import fast_snapshot, kalman_lagged, kalman_partial

CEM_PERIOD = 4        # CEM runs every 4 control cycles of 0.25 s = 1 Hz
CEM_CYCLES = 2        # cycles granted to a planning call that runs CEM (DCA-only call: 1)


def lead_cycles(cem_call):
    """Nominal latency (cycles) of a planning call."""
    return CEM_CYCLES if cem_call else 1


# With a cruise altitude (prm.z_cruise), CEM penalizes altitude deviation w * sum (z - z_cruise)^2
# and samples vertical accelerations narrower than horizontal ones (std_z < std_xy = 1.5):
# dodge sideways by default, climb only when needed.
CEM_W_CRUISE = 0.1
CEM_STD_Z = 0.6
MEM_RHO_MAX = 2.5     # current rho above this -> uncertainty tube too wide, forget the obstacle
RHO_FRESH = 0.1       # rho of a freshly measured obstacle (2 sigma); the excess is uncertainty from hiding
TRACK_CAP = 16        # longest track counted (the OC-WM predictor clips it to its own history length)


def _shift_obstacles(obs, lead):
    """Forecast dicts of length K + lead + 1 -> starting at t + lead * dt."""
    if lead == 0:
        return obs
    return [dict(centers=np.asarray(ob["centers"])[lead:], radii=np.asarray(ob["radii"])[lead:],
                 rho=np.asarray(ob["rho"])[lead:], vertical=bool(ob.get("vertical", False)))
            for ob in obs]


def _shift_traj(P, s):
    """Shift a trajectory s steps forward, repeating the last point."""
    if s <= 0:
        return P.copy()
    s = min(s, len(P) - 1)
    return np.vstack([P[s:], np.repeat(P[-1:], s, axis=0)])


def clearance_along(p_a, p_b, truth_mid, truth_end, vert=None, return_index=False):
    """Smallest clearance on the executed segment, sampled at its midpoint and end
    against the true obstacles at the corresponding times (pillars: horizontal).
    return_index: also return the index of the closest obstacle (None if there is none)."""
    best, arg = np.inf, None
    for pos, truth in ((0.5 * (p_a + p_b), truth_mid), (p_b, truth_end)):
        for i, (c, r) in enumerate(truth):
            d = pos - c
            if vert is not None and vert[i]:
                d = d[:2]
            di = float(np.linalg.norm(d) - r)
            if di < best:
                best, arg = di, i
    return (best, arg) if return_index else best


FC_HORIZONS = (4, 8, 16)          # forecast horizons logged (steps after the measurement)


def _rho_source(fc_mode, mem_mode, hidden):
    """Forecaster behind an obstacle's forecast and rho: "kalman", "ocwm" or "ideal"."""
    if fc_mode == "ideal" or (hidden and mem_mode == "ideal"):
        return "ideal"
    if fc_mode == "kalman" or (hidden and mem_mode == "cv"):
        return "kalman"
    return "ocwm"


def _forecast_summary(records, world, steps, dt, vert):
    """Closed-loop forecast errors against the true obstacle positions.

    Returns (summary, ratios): summary[kind|case|h] = [count, summed error, count with
    error <= rho, count with error <= capped rho]; ratios[source|kind|case|h] = list of
    error / rho (rho before the cap), used to recalibrate rho in closed loop."""
    acc, ratios = {}, {}
    for start, i, hidden, C, R, lead, src, Rc in records:
        kind, case = KIND_NAMES[int(world.S["kind"][i])], "hidden" if hidden else "visible"
        for h in FC_HORIZONS:
            k = h - lead                               # index in the plan-time forecast
            if k < 0 or k >= len(C) or start + k > steps:
                continue
            d = C[k] - world.pos(i, (start + k) * dt)
            if vert[i]:
                d = d[:2]
            e = float(np.linalg.norm(d))
            a = acc.setdefault(f"{kind}|{case}|{h}", [0, 0.0, 0, 0])
            a[0] += 1; a[1] += e; a[2] += int(e <= R[k]); a[3] += int(e <= Rc[k])
            ratios.setdefault(f"{src}|{kind}|{case}|{h}", []).append(round(e / max(float(R[k]), 1e-6), 3))
    return {k: [a[0], round(a[1], 4), a[2], a[3]] for k, a in acc.items()}, ratios


def _forecast_velocities(fc, s, gid, vert, W, dt):
    """Forecast velocities (len(gid), W, 3) for the CBF at step s from the latest plan's forecast
    fc = (start step, {obstacle id: centers (K+1, 3)}): row j = velocity over step s + j. NaN rows
    (constant velocity in the CBF) for obstacles without a forecast and for pillars."""
    start, C = fc
    out = np.full((len(gid), W, 3), np.nan)
    k0 = s - start
    for j, i in enumerate(gid):
        c = C.get(int(i))
        if c is None or (vert is not None and vert[j]) or k0 < 0 or k0 >= len(c) - 1:
            continue
        V = np.diff(c, axis=0) / dt                       # (K, 3): velocity over each forecast step
        sel = np.minimum(k0 + np.arange(W), len(V) - 1)    # past the horizon: hold the last velocity
        out[j] = V[sel]
    return out


def run_episode(scene, method, prm=None, sensor=None, seed=0, timing="deterministic", dca_iters=None,
                compute_scale=1.0, budget_frac=0.8, checkpoint=OCWM_CHECKPOINT, verbose=False, log=False,
                log_timing=False, rho_quantile=None, rho_cap="method", retime=1, cem_period=CEM_PERIOD,
                log_forecast=False, rho_scale=False, model_set=None, cbf_a_brake=None, cbf_lookahead=None,
                on_step=None):
    """Simulate one episode. Returns a dict of metrics (plus a per-step trace if log).

    log: add out["trace"], per step: time, UAV state, true obstacles, known / remembered
    obstacles, clearance, the plan being flown and the CEM coarse path; plus the obstacle
    forecasts DCA used (trace["fc"]: one entry per plan that took effect, with the global
    obstacle ids, forecast centers and rho after the cap; trace["fc_idx"][s] = entry in
    effect at step s, -1 = none). Logging never changes the result.
    on_step: called with the simulated time (s) after every control cycle (progress display).

    timing: "deterministic" (latency 1 cycle, CEM_CYCLES for a call that runs CEM; DCA capped
    at dca_iters iterations, None = run DCA to convergence) or "realtime" (latency from the
    measured compute time x compute_scale; the DCA wall-clock budget is budget_frac of the
    call's nominal cycles).
    log_timing: add the per-plan compute times (other, CEM, DCA seconds, DCA iterations).
    rho_quantile: use the calibrated rho tables at this quantile for both forecasters
    (None = filter covariance for Kalman, checkpoint tables for OC-WM).
    rho_cap: cap on rho fed to DCA; "method" = the method's own value.
    cbf_a_brake: braking deceleration of the "brake" CBF barrier (None = cbf.A_BRAKE).
    cbf_lookahead: look-ahead (s) of the forecast threat velocity when method.cbf_velocity ==
        "forecast" (None = cbf.LOOKAHEAD_S). The forecast is the one of the latest plan that took
        effect (computed with the planner, so it respects the planning latency).
    retime: solve every CEM / DCA problem this many times with identical inputs and record
    the median time (timing study; results are unchanged).
    cem_period: CEM runs every cem_period control cycles.
    log_forecast: add closed-loop forecast errors of the moving obstacles fed to DCA, per
    kind x visible / hidden x horizon 1, 2, 4 s: count, summed error, count with error <= rho
    (before and after the cap), and the ratios error / rho.
    rho_scale: multiply rho fed to DCA by the closed-loop scale factors fitted at
    rho_quantile (uavnav.rho.ClosedLoopScale, step P4.3)."""
    if timing not in ("deterministic", "realtime"):
        raise ValueError(f"unknown timing mode: {timing}")
    deterministic = timing == "deterministic"
    prm = prm or PlannerParams()
    if deterministic:
        prm = replace(prm, iter_cap=dca_iters, time_budget=None)
    zc = scene.meta.get("z_ceil") if scene.meta else None
    if zc is not None:                           # per-scene flight band (e.g. a tunnel)
        prm = replace(prm, z_ceil=float(zc), z_cruise=float(scene.meta.get("z_cruise", prm.z_cruise)))
    dt, K = prm.dt, prm.K
    rng = np.random.default_rng(seed)
    rng_fast = np.random.default_rng(seed + 100_000)
    world = scene.make_world()
    truth_fns = world.truth_fns()
    t_max = scene.t_max
    goal = np.asarray(scene.goal, dtype=float)
    p = np.asarray(scene.start, dtype=float).copy()
    v = np.zeros(3)
    use_cem, use_dca, use_cbf = method.use_cem, method.use_dca, method.use_cbf
    fc_mode = method.forecaster
    rng_fc = np.random.default_rng(seed + 200_000)
    vert = world.vert
    has_vert = bool(vert.any())
    cruise = prm.z_cruise is not None
    cem_kw = dict(z_cruise=prm.z_cruise, w_cruise=CEM_W_CRUISE, std_z=CEM_STD_Z) if cruise else {}
    ms = MODEL_SETS[model_set] if model_set is not None else None     # world model + rho tables + factors
    if ms is not None:
        checkpoint = ms["checkpoint"]
    rm = (RhoModel(rho_quantile, ms["rho_tables"]) if ms else RhoModel(rho_quantile)) if rho_quantile is not None else None
    if rho_scale and rho_quantile is None:
        raise ValueError("rho_scale needs rho_quantile")
    scale = ((ClosedLoopScale(rho_quantile, ms["closed_loop"]) if ms else ClosedLoopScale(rho_quantile))
             if rho_scale else None)
    kind_names = [KIND_NAMES[int(k)] for k in world.S["kind"]]
    cap_val = method.rho_cap if rho_cap == "method" else rho_cap
    cbf_kw = {} if cbf_a_brake is None else dict(a_brake=float(cbf_a_brake))
    fc_cbf = method.use_cbf and method.cbf_velocity == "forecast"
    la_steps = int(round((CBF_LOOKAHEAD_S if cbf_lookahead is None else float(cbf_lookahead)) / dt))
    cbf_fc = None                         # (start step, {obstacle id: forecast centers}) for the CBF
    if fc_mode == "ideal":
        cap_val = None
    fixed = np.isin(world.S["kind"], [STATIC, PILLAR])         # fixed objects: once seen, kept in the map
    cls_all = world.cls
    d_seen = np.full(len(world.r), np.inf)                     # UAV-obstacle distance at the latest sighting
    zs_flown, vz_flown, energy = [float(p[2])], [], 0.0
    vxy_flown, cbf_mod, env_viol = [], [], 0
    fc_records = [] if log_forecast else None

    if sensor is not None:
        seen_fixed = np.zeros(len(world.r), dtype=bool)
        ever_seen = np.zeros(len(world.r), dtype=bool)
        run_len = np.zeros(len(world.r), dtype=int)          # latest run of consecutive sightings (<= 8)
        run_long = np.zeros(len(world.r), dtype=int)         # same, up to TRACK_CAP (OC-WM with a long history)
        n_known = []
    # memory of hidden dynamic obstacles (only meaningful with a limited sensor)
    mem_mode = method.memory_mode if sensor is not None else None
    n_fov_obs, n_occ_obs = 0, 0                  # occlusion statistics (objects x steps)
    if mem_mode:
        Mo = len(world.r)
        mem_steps = int(round(float(method.memory_s) / dt))
        last_seen = np.full(Mo, -1, dtype=int)
        run_at_last = np.zeros(Mo, dtype=int)                # track length at the last sighting
        run_at_last_long = np.zeros(Mo, dtype=int)
        mem_drop = np.zeros(Mo, dtype=bool)                  # forgotten (until seen again)
        rng_mem = np.random.default_rng(seed + 300_000)
        P_hist, V_hist = [], []                              # true UAV trajectory per step
        n_mem, n_neg, n_rho = [], 0, 0

    def truth_at(t):
        return [fn(t) for fn in truth_fns]

    # Active plans: list of (start step, U); the newest one that has started is used.
    # Coarse trajectory (CEM, used when there is no DCA): (start step, positions).
    plans = []
    coarse, coarse_start = None, 0

    def nominal(s, ps, vs):
        """Nominal command at step s for state (ps, vs): what the executor issues before the CBF."""
        if use_dca:
            for st, U in reversed(plans):
                if st <= s:
                    i = s - st
                    if i < len(U):
                        return U[i]
                    break
            return env.brake(vs, dt)                           # out of plan: brake
        if coarse is None:
            return env.brake(vs, dt)
        idx = min(max(1 + s - coarse_start, 1), len(coarse) - 1)
        ref_p = coarse[idx]
        ref_v = (coarse[idx] - coarse[idx - 1]) / dt
        return env.limit_command(vs, 1.0 * (ref_p - ps) + 1.2 * (ref_v - vs), dt)

    pending = None
    # A planning call that runs CEM gets CEM_CYCLES control cycles, a DCA-only call one cycle.
    # lead: expected latency (cycles) of the next call of each kind (fixed when deterministic,
    # last measured latency in realtime).
    lead = {False: 1, True: CEM_CYCLES}
    last_P, last_start = None, 0
    last_cem_call = None                      # step at which the last CEM call started
    min_clear, min_obj, contact = np.inf, None, None
    compute_times, latencies, solve_times, cem_times, cbf_times = [], [], [], [], []
    nominal_lat = []                                  # nominal cycles of each call
    plan_timing = []                                  # per plan: (other s, CEM s, DCA s, DCA iterations)
    iter_counts, budget_hits, plan_fail = [], 0, 0
    cbf_slack_total = 0.0
    steps = 0
    reached = False
    z_band = None if prm.z_ceil is None else (prm.z_floor, prm.z_ceil)
    z_max_flown, z_min_flown = -np.inf, np.inf
    # arrival metrics: first entry into the 2 m ring, speed then, largest overshoot along start -> goal
    ax_goal = (goal - p) / max(float(np.linalg.norm(goal - p)), 1e-9)
    t_goal2, v_goal2, overshoot = None, None, -np.inf
    trace = dict(t=[], p=[], u_nom=[], u=[], obs_c=[], obs_r=[], plan=[], coarse=[]) if log else None
    fc_log = [] if log else None                       # forecasts DCA used, one entry per plan that took effect

    while steps * dt < t_max:
        t_now = steps * dt
        # --- 1. planner result arrived at this cycle boundary?
        if pending is not None and pending["ready"] <= steps:
            if pending.get("U") is not None:
                plans.append((pending["start"], pending["U"]))
                plans[:] = plans[-2:]
            if pending.get("coarse") is not None:
                coarse, coarse_start = pending["coarse"], pending["start"]
            if pending.get("fc") is not None:
                cbf_fc = pending["fc"]
            if fc_log is not None and pending.get("fc_log") is not None:
                fc_log.append(pending["fc_log"])
            pending = None

        # --- 2. perception: obstacle forecasts from measurements up to now
        cem_due = (pending is None and use_cem
                   and (last_cem_call is None or steps - last_cem_call >= cem_period))
        L = lead[cem_due]
        idx, tf_k, vert_k, nv_eff, nv_long = None, truth_fns, vert, None, None
        vis_now = None
        rem, rem_k = None, None
        if sensor is not None:
            c_true = np.array([world.pos(i, t_now) for i in range(len(world.r))])
            vis_now, fov_now = visible_mask(p, v, goal, c_true, world.r, vert, sensor, return_fov=True)
            n_fov_obs += int(fov_now.sum()); n_occ_obs += int((fov_now & ~vis_now).sum())
            ever_seen |= vis_now
            d_seen = np.where(vis_now, np.linalg.norm(c_true - p[None], axis=1), d_seen)
            run_long = np.where(vis_now, np.minimum(run_long + 1, TRACK_CAP), 0)
            run_len = np.minimum(run_long, 8)                # the Kalman filters use at most 8 measurements
            seen_fixed |= vis_now & fixed
            known = vis_now | seen_fixed
            if mem_mode:
                # hidden obstacles (<= memory_s): estimate the current position ONLY from the
                # measurements up to the last sighting + the true UAV motion (never the truth)
                P_hist.append(p.copy()); V_hist.append(v.copy())
                last_seen = np.where(vis_now, steps, last_seen)
                run_at_last = np.where(vis_now, run_len, run_at_last)
                run_at_last_long = np.where(vis_now, run_long, run_at_last_long)
                mem_drop &= ~vis_now
                gap = steps - last_seen
                rem = (~vis_now) & (~fixed) & (last_seen >= 0) & (gap <= mem_steps) & (~mem_drop)
                ri = np.where(rem)[0]
                mem_c = np.full((Mo, 3), np.nan); mem_v = np.zeros((Mo, 3))
                mem_rho = np.zeros(Mo); mem_rad = np.zeros(Mo); mem_kal = {}
                if len(ri):
                    for i in ri:
                        mem_kal[i] = kalman_lagged(truth_fns[i], run_at_last[i], t_now, int(gap[i]),
                                                   K + L + 2, dt, rng_mem)
                        if rm is not None:
                            mem_kal[i]["rho"] = rm.hidden("kalman", cls_all[i], run_at_last[i], d_seen[i],
                                                          gap[i], len(mem_kal[i]["rho"]))
                    if mem_mode == "ideal":
                        # reference: the simulator law rolled from the last sighting with the
                        # true UAV motion reproduces the true state exactly
                        mem_c[ri], mem_v[ri] = c_true[ri], world.S["v"][ri]
                        mem_rho[ri], mem_rad[ri] = RHO_FRESH, world.r[ri]
                    elif mem_mode == "ocwm":
                        # memory rho: the checkpoint's own hidden-object table for the released model
                        # (as in P5), the calibrated tables for a model set
                        mp = make_predictor("ocwm", world, [truth_fns[i] for i in ri], t_now, rng_mem,
                                            checkpoint, None, ri, run_at_last_long[ri],
                                            rho_model=rm if ms is not None else None, lag=gap[ri],
                                            uav_hist=(np.array(P_hist), np.array(V_hist)))
                        mem_c[ri], mem_v[ri] = mp.cur, mp.cur_v
                        mem_rho[ri], mem_rad[ri] = mp.rho(1)[:, 0], mp.rad
                    else:
                        for i in ri:
                            ob = mem_kal[i]
                            mem_c[i] = ob["centers"][0]; mem_v[i] = (ob["centers"][1] - ob["centers"][0]) / dt
                            mem_rho[i] = ob["rho"][0]; mem_rad[i] = ob["radii"][0]
                    # forget: (1) negative evidence, predicted fully inside the field of view
                    # but not seen; (2) current uncertainty tube too wide; (3) older than
                    # memory_s, handled in `rem`.
                    occ = np.where(vis_now | seen_fixed)[0]          # known occluders (measured now / mapped)
                    neg = surely_visible(p, v, goal, mem_c[ri], mem_rad[ri] + mem_rho[ri], vert[ri], sensor,
                                         occluders=(c_true[occ], world.r[occ], vert[occ], occ, ri))
                    big = mem_rho[ri] > MEM_RHO_MAX
                    n_neg += int(neg.sum()); n_rho += int((big & ~neg).sum())
                    gone = ri[neg | big]
                    mem_drop[gone] = True
                    rem[gone] = False
                n_mem.append(int(rem.sum()))
                known = known | rem
            idx = np.where(known)[0]
            tf_k = [truth_fns[i] for i in idx]
            vert_k = vert[idx]
            nv_eff = np.where(fixed[idx], 8, run_len[idx])
            nv_long = np.where(fixed[idx], TRACK_CAP, run_long[idx])     # for the OC-WM predictor
            if mem_mode:
                rem_k = rem[idx]
                nv_eff = np.where(rem_k, run_at_last[idx], nv_eff)
                nv_long = np.where(rem_k, run_at_last_long[idx], nv_long)
            n_known.append(len(idx))
        if rem_k is not None and rem_k.any() and mem_mode != "ideal":
            obs_now = []
            for j, i in enumerate(idx):
                if rem_k[j]:
                    ob = mem_kal[i]
                    obs_now.append({k_: np.asarray(a_)[:K + L + 1] for k_, a_ in ob.items()})
                else:
                    obs_now += kalman_partial([tf_k[j]], [nv_eff[j]], t_now, K + L, dt, rng)
        else:
            obs_now = kalman_partial(tf_k, nv_eff, t_now, K + L, dt, rng)
        if rm is not None:                       # calibrated rho for the Kalman forecasts
            ids = idx if idx is not None else np.arange(len(world.r))
            for j, ob in enumerate(obs_now):
                i = ids[j]
                if rem_k is not None and rem_k[j] and mem_mode != "ideal":
                    continue                         # hidden: already from the hidden-object table
                n_ = len(ob["rho"])
                ob["rho"] = (np.full(n_, FRESH) if fixed[i] else
                             rm.visible("kalman", cls_all[i], 8 if nv_eff is None else nv_eff[j], n_))
        if has_vert:
            obs_now = [dict(ob, vertical=bool(vert_k[i])) for i, ob in enumerate(obs_now)]
        radii_est = np.array([float(np.asarray(ob["radii"])[0]) for ob in obs_now])
        if not use_cbf:
            centers, radii, vels = np.zeros((0, 3)), np.zeros(0), np.zeros((0, 3))
        elif rem_k is not None and rem_k.any():
            # CBF: visible obstacles -> fast estimate; hidden ones -> predicted position and
            # velocity, radius inflated by the uncertainty accumulated while hidden
            nk = len(idx)
            centers, radii, vels = np.zeros((nk, 3)), np.zeros(nk), np.zeros((nk, 3))
            vj = np.where(~rem_k)[0]
            if len(vj):
                c1, r1, v1 = fast_snapshot([tf_k[j] for j in vj], t_now, rng_fast, dt, nv_eff[vj])
                centers[vj], radii[vj], vels[vj] = c1, r1, v1
            rj = np.where(rem_k)[0]
            ii = idx[rj]
            centers[rj], vels[rj] = mem_c[ii], mem_v[ii]
            radii[rj] = mem_rad[ii] + np.maximum(0.0, mem_rho[ii] - RHO_FRESH)
        else:
            centers, radii, vels = fast_snapshot(tf_k, t_now, rng_fast, dt, nv_eff)
        if len(centers) == 0:
            centers, radii, vels = np.zeros((0, 3)), np.zeros(0), np.zeros((0, 3))
        if has_vert and len(centers):             # CBF: pillar -> center at the UAV altitude
            centers = np.array(centers, dtype=float); vels = np.array(vels, dtype=float)
            centers[vert_k, 2] = p[2]; vels[vert_k] = 0.0

        # --- 3. planner idle: start a new computation
        if pending is None:
            if use_dca or cem_due:
                ps, vs = p.copy(), v.copy()
                prefix = [p.copy()]
                for j in range(L):                      # latency compensation: roll to the effective time
                    ps, vs = step(ps, vs, nominal(steps + j, ps, vs), dt)
                    prefix.append(ps.copy())
                prefix = np.array(prefix)
                obs_plan = _shift_obstacles(obs_now, L)
                start = steps + L
                w0 = time.perf_counter()
                new_coarse = None
                t_cem, t_dca, n_it = 0.0, 0.0, 0
                t_rep = 0.0                             # total time of all repeated CEM / DCA solves
                seed_time = None                        # time-consistent initial guess from CEM
                predictor = None
                if fc_mode != "kalman":
                    mkw = {}
                    if rem_k is not None and rem_k.any():
                        mkw = dict(lag=np.where(rem_k, gap[idx], 0),
                                   uav_hist=(np.array(P_hist), np.array(V_hist)))
                        if mem_mode == "cv":
                            mkw["cv"] = {int(j): (mem_kal[idx[j]]["centers"], mem_kal[idx[j]]["rho"])
                                         for j in np.where(rem_k)[0]}
                    predictor = make_predictor(fc_mode, world, tf_k, t_now, rng_fc, checkpoint,
                                               method.ideal_substep, idx,
                                               nv_long if fc_mode == "ocwm" else nv_eff, rho_model=rm, **mkw)
                if cem_due:
                    reps_t = []
                    for _ in range(max(1, retime)):
                        if hasattr(predictor, "_z0_cache"):
                            predictor._z0_cache = {}
                        tc = time.perf_counter()
                        Pb, Vb, _cost = cem_plan(
                            ps, vs, goal, predictor, radii_est, prefix, dt=dt,
                            rng=np.random.default_rng(seed * 1000 + steps), z_floor=prm.z_floor,
                            z_band=z_band, vert=vert_k, **cem_kw)
                        reps_t.append(time.perf_counter() - tc)
                    new_coarse = Pb
                    seed_time, _ = extend_to_goal(Pb, Vb, goal, K - (len(Pb) - 1), dt)
                    t_cem = float(np.median(reps_t))
                    t_rep += float(np.sum(reps_t))
                    cem_times.append(t_cem)
                    last_cem_call = steps
                U_new = None
                fc_new = None
                fc_entry = None
                if use_dca:
                    if seed_time is not None:
                        seed_P = seed_time
                    elif last_P is not None:
                        seed_P = _shift_traj(last_P, start - last_start)
                    else:
                        seed_P = None
                    if predictor is not None:            # learned / ideal forecasts replace Kalman
                        cond = seed_P if seed_P is not None else straight_seed(ps, goal, K, dt)
                        obs_plan = forecast_for_dca(predictor, prefix, cond, radii_est,
                                                    rho_for(fc_mode, predictor, obs_now), K, dt, vert_k)
                        if fc_cbf:
                            gid = idx if idx is not None else np.arange(len(world.r))
                            fc_new = (start, {int(gid[j]): np.asarray(ob["centers"], float)
                                              for j, ob in enumerate(obs_plan)})
                    ids_ = idx if idx is not None else np.arange(len(world.r))
                    moving = [j for j in range(len(obs_plan)) if not fixed[ids_[j]]]
                    hid_ = [bool(rem_k is not None and rem_k[j]) for j in range(len(obs_plan))]
                    if scale is not None:                # closed-loop recalibration of rho
                        obs_plan = list(obs_plan)
                        for j in moving:
                            r_ = np.asarray(obs_plan[j]["rho"], float)
                            f_ = scale.factors(_rho_source(fc_mode, mem_mode, hid_[j]), kind_names[ids_[j]],
                                               hid_[j], L + np.arange(len(r_)))
                            obs_plan[j] = dict(obs_plan[j], rho=r_ * f_)
                    if fc_records is not None:
                        rec_ = [(j, (start, int(ids_[j]), hid_[j], np.asarray(obs_plan[j]["centers"], float),
                                     np.asarray(obs_plan[j]["rho"], float), L,
                                     _rho_source(fc_mode, mem_mode, hid_[j]))) for j in moving]
                    if cap_val is not None:
                        # Cap the uncertainty radius: DCA replans 4 times per second, so only
                        # near forecasts need to be conservative; a wide far tube closes gaps.
                        cap = float(cap_val)
                        caps = np.full(len(obs_plan), cap)
                        if rem_k is not None and rem_k.any():
                            # hidden obstacle: cap plus the uncertainty accumulated while hidden
                            for j in np.where(rem_k)[0]:
                                caps[j] = cap + max(0.0, float(np.asarray(obs_plan[j]["rho"])[0]) - RHO_FRESH)
                        obs_plan = [dict(ob, rho=np.minimum(np.asarray(ob["rho"]), caps[j]))
                                    for j, ob in enumerate(obs_plan)]
                    if fc_records is not None:
                        fc_records += [r_ + (np.asarray(obs_plan[j]["rho"], float),) for j, r_ in rec_]
                    if fc_log is not None:               # display only: what DCA was given
                        fc_entry = dict(start=start, ids=[int(ids_[j]) for j in moving],
                                        centers=[np.asarray(obs_plan[j]["centers"], float) for j in moving],
                                        rho=[np.asarray(obs_plan[j]["rho"], float) for j in moving])
                    if deterministic:
                        reps_t = []
                        for _ in range(max(1, retime)):
                            res = plan(ps, vs, goal, obs_plan, prm, seed_P=seed_P)
                            reps_t.append(res.solve_time)
                        res.solve_time = float(np.median(reps_t))
                        t_rep += float(np.sum(reps_t))
                    else:
                        used = time.perf_counter() - w0
                        budget = max(budget_frac * lead_cycles(cem_due) * dt / compute_scale - used, 0.0)
                        res = plan(ps, vs, goal, obs_plan, replace(prm, time_budget=budget), seed_P=seed_P)
                    t_dca, n_it = res.solve_time, res.iterations
                    solve_times.append(res.solve_time)
                    iter_counts.append(res.iterations)
                    budget_hits += int(res.budget_hit)
                    plan_fail += int(not res.success)
                    U_new = res.U
                    last_P, last_start = res.P, start
                wall = time.perf_counter() - w0
                if retime > 1:                          # other = wall minus every repeated solve
                    wall = wall - t_rep + t_cem + t_dca
                plan_timing.append((wall - t_cem - t_dca, t_cem, t_dca, n_it))
                T = wall if deterministic else wall * compute_scale
                n = lead_cycles(cem_due) if deterministic else max(1, math.ceil(T / dt - 1e-9))
                compute_times.append(T)
                latencies.append(n); nominal_lat.append(lead_cycles(cem_due))
                pending = dict(ready=steps + n, start=start, U=U_new, coarse=new_coarse, fc=fc_new, fc_log=fc_entry)
                if not deterministic:
                    lead[cem_due] = n

        # --- 4. execute: nominal command -> CBF (current true UAV state) -> fly dt
        u = nominal(steps, p, v)
        u_nom_now = np.array(u, dtype=float)
        if use_cbf:
            tb = time.perf_counter()
            fcv = None
            if fc_cbf and cbf_fc is not None and len(centers):
                gid = idx if idx is not None else np.arange(len(world.r))
                fcv = _forecast_velocities(cbf_fc, steps, gid, vert_k if has_vert else None, la_steps + 2, dt)
            u, slack = cbf_filter(p, v, u, centers, radii, vels, dt=dt, d_safe=prm.d_safe, z_floor=prm.z_floor,
                                  z_ceil=prm.z_ceil, barrier=method.cbf_barrier, fc_vel=fcv, **cbf_kw)
            cbf_times.append(time.perf_counter() - tb)
            cbf_slack_total += slack
            du = float(np.linalg.norm(np.asarray(u) - u_nom_now))
            cbf_mod.append(du)
        u = env.limit_command(v, u, dt)                # executor saturation (no-op for DCA / CBF output)
        if log:
            tr = truth_at(t_now)
            trace["t"].append(t_now); trace["p"].append(p.copy())
            trace["u_nom"].append(u_nom_now); trace["u"].append(np.array(u, dtype=float))
            trace["obs_c"].append(np.array([c for c, _ in tr]))
            trace["obs_r"].append(np.array([r for _, r in tr]))
            trace.setdefault("vis", []).append(np.ones(len(tr), dtype=bool) if vis_now is None
                                               else (vis_now | seen_fixed))
            trace.setdefault("clear", []).append(clearance_along(p, p, tr, tr, vert))
            trace.setdefault("cbf", []).append(bool(np.linalg.norm(np.asarray(u) - u_nom_now) > 0.05))
            trace.setdefault("hd", []).append(_heading(p, v, goal))
            if mem_mode:
                trace.setdefault("mem", []).append(rem.copy())
                trace.setdefault("mem_c", []).append(mem_c.copy())
            cur = None
            if use_dca:
                for st, U in reversed(plans):
                    if st <= steps:
                        ps_, vs_ = p.copy(), v.copy(); cur = [ps_]
                        for uu in U[steps - st:]:
                            ps_, vs_ = step(ps_, vs_, uu, dt); cur.append(ps_)
                        break
            elif coarse is not None:
                cur = list(coarse[max(0, steps - coarse_start):])
            trace["plan"].append(np.array(cur) if cur is not None and len(cur) > 1 else np.zeros((0, 3)))
            trace["coarse"].append(np.array(coarse) if (coarse is not None and use_cem) else np.zeros((0, 3)))
            trace.setdefault("coarse_start", []).append(int(coarse_start))
            trace.setdefault("fc_idx", []).append(len(fc_log) - 1)
        p_new, v_new = step(p, v, u, dt)
        world.advance(dt, p, v, p_new, v_new)        # obstacles react to the TRUE UAV motion
        c_step, c_obj = clearance_along(p, p_new, truth_at(t_now + 0.5 * dt), truth_at(t_now + dt), vert,
                                        return_index=True)
        if c_step < min_clear:
            min_clear, min_obj = c_step, c_obj
        if contact is None and c_step < 0:           # first contact: which object, in which situation
            rel = world.pos(c_obj, t_now + dt) - p_new
            if vert[c_obj]:
                rel[2] = 0.0
            vu = v_new if np.linalg.norm(v_new) > 1e-6 else v
            cosb = float(rel @ vu / (np.linalg.norm(rel) * np.linalg.norm(vu) + 1e-9))
            contact = dict(t=round((steps + 1) * dt, 2), obj=int(c_obj), kind=kind_names[c_obj],
                           bearing="front" if cosb > 0.5 else ("behind" if cosb < -0.5 else "side"),
                           visible=None if vis_now is None else bool(vis_now[c_obj]),
                           ever_seen=None if sensor is None else bool(ever_seen[c_obj]),
                           in_memory=None if rem is None else bool(rem[c_obj]),
                           obj_speed=round(float(np.linalg.norm(world.S["v"][c_obj])), 2),
                           uav_speed=round(float(np.linalg.norm(v_new)), 2),
                           cbf_mod=round(cbf_mod[-1], 3) if use_cbf and cbf_mod else None)
        energy += energy_increment(u, v[2], v_new[2], dt)
        zs_flown.append(float(p_new[2])); vz_flown.append(float(v_new[2]))
        vxy_flown.append(float(np.linalg.norm(v_new[:2])))
        env_viol += int(not env.velocity_ok(v_new, 1e-4) or not env.accel_ok(u, 1e-4))
        p, v = p_new, v_new
        z_max_flown = max(z_max_flown, float(p[2])); z_min_flown = min(z_min_flown, float(p[2]))
        steps += 1
        if on_step is not None:
            on_step(steps * dt)
        if t_goal2 is None and np.linalg.norm(p - goal) < 2.0:
            t_goal2, v_goal2 = steps * dt, float(np.linalg.norm(v))
        overshoot = max(overshoot, float((p - goal) @ ax_goal))
        if verbose:
            print(f"  step {steps}: |p-goal|={np.linalg.norm(p - goal):.2f} "
                  f"clearance={min_clear:.3f} latency={lead}", flush=True)
        if np.linalg.norm(p - goal) <= 0.35 and np.linalg.norm(v) <= 0.6:
            reached = True
            break

    def _r(x, nd=3):
        return round(float(x), nd)

    out = {
        "scenario": scene.name, "config": method.key,
        "timing": timing, "compute_scale": None if deterministic else compute_scale,
        "dca_iter_cap": prm.iter_cap if deterministic else None,
        "reached": bool(reached),
        "min_clearance": None if not np.isfinite(min_clear) else _r(min_clear),
        "min_clear_kind": None if min_obj is None else kind_names[min_obj],
        "contact": contact,
        "flight_time_s": round(steps * dt, 2),
        "steps": steps,
        "n_plans": len(compute_times),
        "mean_compute_s": _r(np.mean(compute_times)) if compute_times else None,
        "max_compute_s": _r(np.max(compute_times)) if compute_times else None,
        "mean_latency_cycles": _r(np.mean(latencies), 2) if latencies else None,
        "max_latency_cycles": int(np.max(latencies)) if latencies else None,
        "frac_on_time": _r(np.mean(np.array(latencies) <= np.array(nominal_lat))) if latencies else None,
        "mean_solve_s": _r(np.mean(solve_times)) if solve_times else None,
        "mean_cem_s": _r(np.mean(cem_times)) if cem_times else None,
        "mean_dca_iters": _r(np.mean(iter_counts), 1) if iter_counts else None,
        "budget_hits": budget_hits,
        "plan_not_converged": plan_fail,
        "max_cbf_ms": _r(1000 * np.max(cbf_times), 2) if cbf_times else None,
        "cbf_slack_total": _r(cbf_slack_total, 4),
        "z_max": _r(z_max_flown, 2),
        "z_min": _r(z_min_flown, 2),
        "z_ceil": prm.z_ceil,
    }
    zf = np.array(zs_flown); dz = np.diff(zf)
    vzs = np.array(vz_flown) if vz_flown else np.zeros(1)
    sg = np.sign(dz[np.abs(dz) > 0.05 * dt]) if len(dz) else np.zeros(0)
    out.update({
        "energy_kj": _r(energy / 1000.0),
        "climb_total_m": _r(float(np.sum(np.maximum(dz, 0.0))), 2),
        "descent_max_ms": _r(float(max(0.0, -vzs.min())), 2),
        "vz_reversals": int(np.sum(sg[1:] != sg[:-1])) if len(sg) > 1 else 0,
        "z_dev_mean_m": (_r(float(np.mean(np.abs(zf - prm.z_cruise))), 2) if cruise else None),
        "sensor": None if sensor is None else sensor.name,
        "mean_known_obs": (_r(float(np.mean(n_known)), 2) if sensor is not None and n_known else None),
        "mean_mem_obs": (_r(float(np.mean(n_mem)), 2) if mem_mode and n_mem else None),
        "mem_neg_drops": n_neg if mem_mode else None,
        "mem_rho_drops": n_rho if mem_mode else None,
        "memory": mem_mode,
        "occluded_frac": (_r(n_occ_obs / n_fov_obs, 3) if sensor is not None and n_fov_obs else None),
        "t_goal2_s": None if t_goal2 is None else round(t_goal2, 2),
        "v_goal2_ms": None if v_goal2 is None else _r(v_goal2, 2),
        "overshoot_m": _r(overshoot, 2),
        "K": prm.K, "gamma_v": prm.gamma_v,
        "vxy_max": _r(max(vxy_flown), 3) if vxy_flown else None,
        "vz_max": _r(max(vz_flown), 3) if vz_flown else None,
        "vz_min": _r(min(vz_flown), 3) if vz_flown else None,
        "frac_at_speed_limit": (_r(float(np.mean(np.array(vxy_flown) >= 0.97 * env.V_FACE)), 3)
                                if vxy_flown else None),
        "envelope_violations": env_viol,
        "cbf_active_frac": _r(float(np.mean(np.array(cbf_mod) > 0.05)), 3) if cbf_mod else None,
        "cbf_mean_mod": _r(float(np.mean(cbf_mod)), 3) if cbf_mod else None,
    })
    if fc_records is not None:
        out["forecast"], out["forecast_ratio"] = _forecast_summary(fc_records, world, steps, dt, vert)
    if log_timing:
        out["plan_timing"] = [[round(a, 5), round(b, 5), round(c, 5), int(d)] for a, b, c, d in plan_timing]
        out["cbf_timing"] = [round(x, 6) for x in cbf_times]
    if log:
        trace["t"].append(steps * dt); trace["p"].append(p.copy())
        trace["clear"].append(clearance_along(p, p, truth_at(steps * dt), truth_at(steps * dt), vert))
        trace["fc"] = fc_log
        out["trace"] = trace
    return out
