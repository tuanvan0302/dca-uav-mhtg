"""Why is DCA + MHTG not safer than DCA? Component study with the frozen P10 setting.

  python scripts/diagnose_p10.py [--workers 9] [--arms a,b] [--sets hard,open]

Runs on newly generated development scenes (seeds 200+, validation range), never on a test set, and
selects nothing. Arms change one component at a time: the forecast given to DCA (Kalman / learned /
simulator law) and the plan that starts DCA (previous plan / CEM). For every episode that breaks the
0.5 m margin, the plans flown 0.5, 1 and 2 s before the closest point are examined: did the plan
itself expect enough distance (forecast missed) or did it already contain the violation?
Output: results/P10_DIAG_<set>.jsonl
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uavnav.paths import DATA_DIR, RESULTS_DIR  # noqa: E402

ARMS = {  # name: (forecast given to DCA, CEM start, cycles of a CEM call, options)
    "kalman": ("kalman", False, 2, {}),                 # = DCA
    "kalman_cem": ("kalman", True, 2, {}),
    "learned": ("ocwm", False, 2, {}),
    "learned_cem": ("ocwm", True, 2, {}),               # = DCA + MHTG
    "learned_cem_lat1": ("ocwm", True, 1, {}),          # no extra latency of CEM calls
    "learned_cem_lat3": ("ocwm", True, 3, {}),          # step P11: 0.75 s and 1 s for every CEM call
    "learned_cem_lat4": ("ocwm", True, 4, {}),
    "kalman_cap0.3": ("kalman", False, 2, dict(rho_cap=0.3)),     # step P11: DCA tuned on the new families
    "kalman_cap0.6": ("kalman", False, 2, dict(rho_cap=0.6)),
    "kalman_cap1": ("kalman", False, 2, dict(rho_cap=1.0)),
    "kalman_r3": ("kalman", False, 2, dict(rounds=3)),            # more DCA rounds per call, same latency
    "kalman_r10": ("kalman", False, 2, dict(rounds=10)),
    "kalman_cap0.3_r3": ("kalman", False, 2, dict(rho_cap=0.3, rounds=3)),
    "kalman_cap0.6_r3": ("kalman", False, 2, dict(rho_cap=0.6, rounds=3)),
    "kalman_cap1_r3": ("kalman", False, 2, dict(rho_cap=1.0, rounds=3)),
    "kalman_cap1_r10": ("kalman", False, 2, dict(rho_cap=1.0, rounds=10)),
    "learned_cem_r10": ("ocwm", True, 2, dict(rounds=10)),
    "law": ("ideal", False, 2, {}),
    "law_cem": ("ideal", True, 2, {}),
}
LOOKBACK = (2, 4, 8)          # steps before the closest point


def scene_ids(name):
    from uavnav.scenes import generator, hard
    if name == "hard":
        return [("hard", f, s, k) for k in range(200, 215) for f in hard.FAMILIES for s in hard.SPEEDS]
    if name == "passage":                              # step P11: development seeds of the new families
        from uavnav.scenes import passage
        return [("passage", f, "base", k) for k in range(0, 12) for f in passage.FAMILIES]
    if name == "passage_test2":                        # step P12: test seeds, run once (scripts/run_p12.py)
        from scripts.run_p12 import KEPT, SEEDS
        return [("passage", f, "base", k) for k in SEEDS for f in KEPT]
    return [("open", t, lv, k) for k in range(200, 210) for t in generator.TYPES for lv in generator.LEVELS]


def explain(trace, calls, radii, vert, d_safe):
    """Plans flown LOOKBACK steps before the closest point: planned and forecast geometry there."""
    C = np.array(trace["clear"])
    s = int(C.min(axis=1).argmin()) if C.ndim == 2 else int(C.argmin())
    P = np.array(trace["p"])
    s_obs = min(s, len(trace["obs_c"]) - 1)
    c, axes = trace["obs_c"][s_obs], np.array([1.0, 1.0, 1.0])
    d = P[s_obs] - c
    d[vert, 2] = 0.0
    m = int((np.linalg.norm(d, axis=1) - radii).argmin())
    if vert[m]:
        axes[2] = 0.0
    rows = []
    for lb in LOOKBACK:
        i = trace["fc_idx"][s_obs - lb] if s_obs - lb >= 0 else -1
        if i < 0 or i >= len(calls):
            continue
        fc, (slack, Pl) = trace["fc"][i], calls[i]
        k = s_obs - fc["start"]
        if m not in fc["ids"] or not 0 <= k < len(Pl):
            rows.append(dict(back=lb, known=bool(m in fc["ids"]), fixed=bool(vert[m]), slack=round(slack, 3)))
            continue
        j = fc["ids"].index(m)
        o, rho = fc["centers"][j][k], float(fc["rho"][j][k])
        planned = float(np.linalg.norm((Pl[k] - o) * axes) - radii[m])
        rows.append(dict(back=lb, known=True, planned=round(planned, 3), rho=round(rho, 3), slack=round(slack, 3),
                         err=round(float(np.linalg.norm((o - c[m]) * axes)), 3),
                         moved=round(float(np.linalg.norm(Pl[k] - P[s_obs])), 3)))
    return dict(step=s_obs, obj=m, speed=round(float(np.linalg.norm(P[s_obs] - P[s_obs - 1]) / 0.25), 2) if s_obs else 0,
                rows=rows)


def job(args):
    from uavnav.runtime import set_single_thread
    set_single_thread()
    from uavnav import sim
    from uavnav.configs import MethodConfig, planner_params
    from uavnav.scenes import generator, hard, passage
    from uavnav.sensing import parse_sensor
    (kind, a, b, seed), arm = args
    fz = json.loads((DATA_DIR / "frozen_config_p10.json").read_text(encoding="utf-8"))
    fc, cem, cycles, opt = ARMS[arm]
    scene = passage.make_scene(a, seed) if kind == "passage" else \
        (hard if kind == "hard" else generator).make_scene(a, b, seed)
    if not hasattr(sim, "_orig"):
        sim._orig = dict(plan=sim.plan, rho_for=sim.rho_for, forecast_for_dca=sim.forecast_for_dca,
                         _rho_source=sim._rho_source)
    for k, f in sim._orig.items():
        setattr(sim, k, f)
    sim.CEM_CYCLES = cycles
    calls = []

    def plan(*x, **y):
        res = sim._orig["plan"](*x, **y)
        calls.append((res.total_slack, res.P))
        return res
    sim.plan = plan
    hybrid = fc == "kalman" and cem                    # CEM in the learned model, Kalman forecasts for DCA
    if hybrid:
        box = {}

        def rho_for(mode, predictor, obs_now):
            box["obs"] = obs_now
        sim.rho_for = rho_for
        sim.forecast_for_dca = lambda pred, prefix, *x: sim._shift_obstacles(box["obs"], len(prefix) - 1)
        sim._rho_source = lambda *x: "kalman"
    m = MethodConfig(arm, arm, use_cem=cem, use_dca=True, use_cbf=False, forecaster="ocwm" if hybrid else fc,
                     memory="cv" if hybrid else "auto", ideal_substep=0.125 if fc == "ideal" else None)
    t0 = time.time()
    r = sim.run_episode(scene, m, prm=planner_params(K=fz["K"], gamma_v=fz["gamma_v"]), sensor=parse_sensor("sphere10"),
                        seed=0, dca_iters=opt.get("rounds", fz["N"]), rho_quantile=fz["rho_quantile"], rho_cap=opt.get("rho_cap", fz["rho_cap"]),
                        cem_period=fz["cem_period"], rho_scale=True, model_set=fz["model_set"], log=True,
                        log_forecast=True)
    tr = r.pop("trace")
    r.pop("forecast_ratio", None)
    w = scene.make_world()
    r["explain"] = explain(tr, calls, w.r, w.vert, 0.5)
    r["slack_calls"] = [round(c[0], 3) for c in calls]
    r["mean_speed"] = round(float(np.mean(np.linalg.norm(np.diff(np.array(tr["p"]), axis=0), axis=1))) / 0.25, 3)
    r.update(scene_id=f"{kind}:{a}:{b}:{seed}", arm=arm, wall_s=round(time.time() - t0, 1))
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--arms", default="kalman,kalman_cem,learned,learned_cem,learned_cem_lat1,law,law_cem")
    ap.add_argument("--sets", default="hard,open")
    ap.add_argument("--families", default=None, help="only these scene families")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--tag", default="P10_DIAG")
    a = ap.parse_args()
    for s in a.sets.split(","):
        out = RESULTS_DIR / f"{a.tag}_{s}.jsonl"
        done = {(r["scene_id"], r["arm"]) for r in map(json.loads, out.read_text(encoding="utf-8").splitlines())} \
            if out.exists() else set()
        jobs = [(sid, arm) for sid in scene_ids(s)[:a.limit] for arm in a.arms.split(",")
                if a.families is None or sid[1] in a.families.split(",")
                if (":".join(map(str, sid)), arm) not in done]
        t0 = time.time()
        with Pool(a.workers) as pool, out.open("a", encoding="utf-8") as f:
            for n, r in enumerate(pool.imap_unordered(job, jobs), 1):
                f.write(json.dumps(r) + "\n"); f.flush()
                if n % 40 == 0 or n == len(jobs):
                    print(f"{s}: {n}/{len(jobs)}  {time.time() - t0:.0f} s", flush=True)
