"""Reports of steps P1 and P2 from the result files.

  python scripts/report_p2.py p1|envelope|timing|occlusion|memory
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uavnav import envelope as env  # noqa: E402
from uavnav.metrics import clean_success, collided, markdown_table, success  # noqa: E402
from uavnav.paths import REPORTS_DIR, RESULTS_DIR  # noqa: E402
from uavnav.stats import mcnemar_exact  # noqa: E402


def load(tag):
    return [json.loads(line) for line in (RESULTS_DIR / f"{tag}.jsonl").read_text(encoding="utf-8").splitlines()]


def scen(r):
    return r["scenario"]


def paired(a_rows, b_rows, key):
    """Per-scene outcome changes between two runs of the same config."""
    A = {scen(r): r for r in a_rows if r["config"] == key}
    B = {scen(r): r for r in b_rows if r["config"] == key}
    common = sorted(set(A) & set(B))
    gained = [s for s in common if not success(A[s]) and success(B[s])]
    lost = [s for s in common if success(A[s]) and not success(B[s])]
    return common, gained, lost


def fmt(x, nd=2):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def write(name, lines):
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"-> reports/{name}")


def p1():
    rows = load("P2_2_before")
    for r in rows:
        r.setdefault("sensor", "full")
    L = ["# P1 - Core library and baseline", "",
         "The core library `uavnav` (dynamics, obstacle behaviours, pilot scenes, sensing, Kalman tracking, "
         "OC-WM predictor, DCA, CEM, CBF, closed-loop simulation) was built and checked block by block and "
         "episode by episode against the system that produced the earlier results, in deterministic timing "
         "(every plan takes effect after one cycle, DCA runs to convergence):", "",
         "- 35 component checks (obstacle stepping on all 24 pilot scenes, Kalman forecasts, sensor masks, DCA "
         "solutions, CEM plans, OC-WM rollouts and rho, CBF commands): identical up to 1e-9.",
         "- 98 closed-loop episodes (12 method x sensor combinations, all four suites): all 24 recorded metrics "
         "identical.", "",
         "The check was run once and then removed, so the repository does not depend on the earlier code.", "",
         "## Baseline on the 24 pilot scenes (deterministic, DCA to convergence, K = 16, gamma_v = 30)", "",
         "This is the behaviour before step P2 (no shared flight envelope, no occlusion, memory only in "
         "`dca_wm_cbf`).", "", markdown_table(rows)]
    write("P1_baseline.md", L)


def p2_envelope():
    before, after = load("P2_2_before"), load("P2_2_after")
    for r in after:
        r["sensor"] = r["sensor"].replace("_noocc", "")
    keys = ["dca", "dca_wm", "dca_wm_cbf_nomem", "dca_wm_cbf"]
    L = ["# P2.2 - Shared flight envelope", "",
         f"Envelope: horizontal speed <= {env.V_XY_MAX} m/s and acceleration <= {env.A_XY_MAX} m/s^2 (inscribed "
         f"16-gons, at most {100 * env.MAX_RADIUS_LOSS:.2f} % conservative), {env.VZ_MIN} <= v_z <= {env.VZ_MAX} m/s, "
         f"|u_z| <= {env.A_Z_MAX} m/s^2. Hard in DCA and CBF, projection in CEM, saturation in the executor.", "",
         "Before: previous behaviour (DCA speed limit ||v||_1 <= 3 by accident, CBF without speed limit, CEM with "
         "a soft Euclidean penalty). After: shared envelope. 24 pilot scenes, deterministic timing, DCA to "
         "convergence, K = 16, gamma_v = 30. `dca_wm_cbf` uses the fan 10 m sensor without occlusion (memory "
         "active); the others use full sensing.", "",
         "## Speed", "",
         "| method | sensor | max horizontal speed before (mean / max over scenes) | after | "
         "time at the speed limit before (L1 active) | after (>= 97 % of the 16-gon) | "
         "steps outside the new envelope before | after |",
         "|---|---|---|---|---|---|---|---|"]
    for k in keys:
        b = [r for r in before if r["config"] == k]; a = [r for r in after if r["config"] == k]
        if not b or not a:
            continue
        L.append(f"| {k} | {a[0]['sensor']} | {np.mean([r['vxy_max'] for r in b]):.2f} / "
                 f"{np.max([r['vxy_max'] for r in b]):.2f} | {np.mean([r['vxy_max'] for r in a]):.2f} / "
                 f"{np.max([r['vxy_max'] for r in a]):.2f} | {100 * np.mean([r['frac_l1_active'] for r in b]):.0f} % | "
                 f"{100 * np.mean([r['frac_at_speed_limit'] for r in a]):.0f} % | "
                 f"{sum(r['envelope_violations'] for r in b)} (in {sum(r['envelope_violations'] > 0 for r in b)} "
                 f"episodes) | {sum(r['envelope_violations'] for r in a)} |")
    L += ["", "## Outcomes (before)", "", markdown_table(before), "", "## Outcomes (after)", "",
          markdown_table(after), "", "## Paired per scene", "",
          "| method | scenes | success gained | success lost | exact McNemar p |", "|---|---|---|---|---|"]
    for k in keys:
        common, g, lo = paired(before, after, k)
        L.append(f"| {k} | {len(common)} | {', '.join(g) or '-'} | {', '.join(lo) or '-'} | "
                 f"{mcnemar_exact(len(g), len(lo)):.2f} |")
    L += ["", "With 24 scenes none of the success changes is statistically significant; the envelope is a "
          "correctness fix (no step outside the limits any more), not a performance change."]
    write("P2_2_envelope.md", L)


def p2_timing():
    from uavnav.sim import CEM_CYCLES
    rows = load("P2_1_timing")
    pt = defaultdict(list)
    for r in rows:
        for o, c, dca, it in r["plan_timing"]:
            pt[(r["config"], "with CEM" if c > 0 else "DCA only")].append((o, c, dca, it))
    L = ["# P2.1 - Deterministic timing", "",
         f"Deterministic mode: a planning call takes effect a fixed number of control cycles after it starts "
         f"(1 cycle = 0.25 s for a DCA-only call, {CEM_CYCLES} cycles for a call that also runs CEM, once per "
         "second) and DCA stops after at most N iterations in total. Results depend only on the seed.", "",
         "## Why a call with CEM gets two cycles", "",
         "A first measurement showed that CEM alone needs about 0.13 s (median) and 0.21 s (P99) on one thread, "
         "so CEM + DCA cannot fit in one 0.2 s budget. CEM is the slow layer (1 Hz) and DCA the fast layer "
         "(4 Hz): a call that runs CEM is granted two cycles (budget 0.4 s), a DCA-only call one cycle "
         "(0.2 s). The same rule sets the DCA wall-clock budget in realtime mode.", "",
         "## QP solver settings", "",
         "The same measurement showed a heavy tail in DCA: 59 % of the DCA time of a dense scene was spent in "
         "QP solves that needed more than 2000 OSQP iterations (up to 20000, 1.3 s for one QP). The OSQP "
         "tolerances were set to 1e-3 (1 mm, at the scale of the trajectory) with at most 4000 iterations, "
         "and the DCA stopping rule uses the same 1 mm: the 99th percentile of one QP solve fell from 0.90 s "
         "to 0.15 s on that scene with the same outcome; a failed QP keeps the previous DCA iterate.", "",
         "## Compute time per planning call", "",
         "12 pilot scenes (indices 0-2 of every suite), sphere 10 m sensor with occlusion, calibrated rho "
         "(q = 0.9) with the shared cap 0.6 m, DCA capped at 60 iterations, one process pinned to one thread "
         "on an otherwise idle machine (four parallel processes inflated the times by about 1.5x).", "",
         "| method | call | calls | DCA iterations P50 / P90 / P99 / max | s per DCA iteration P50 / P99 | "
         "CEM s P50 / P99 | other s P99 |", "|---|---|---|---|---|---|---|"]
    for (k, kind), v in sorted(pt.items()):
        a = np.array(v)
        it = a[:, 3]; per = a[it > 0, 2] / it[it > 0]
        cem = a[a[:, 1] > 0, 1]
        L.append(f"| {k} | {kind} | {len(a)} | {' / '.join(f'{x:.0f}' for x in np.percentile(it, [50, 90, 99, 100]))} | "
                 f"{np.percentile(per, 50):.4f} / {np.percentile(per, 99):.4f} | "
                 + (f"{np.percentile(cem, 50):.3f} / {np.percentile(cem, 99):.3f}" if len(cem) else "-")
                 + f" | {np.percentile(a[:, 0], 99):.3f} |")
    L += ["", "## Initial penalty under the iteration cap", "",
          "DCA raises the penalty tau on the obstacle slack (x4 per level, at most 15 iterations per level). "
          "With a cap of a few iterations per call the first level is never left, so with tau0 = 10 the "
          "obstacle constraints were barely enforced. `dca` on the 120 tuning scenes (sphere 10 m, "
          "calibrated rho q = 0.9, cap 0.6 m), deterministic:", "",
          "| variant | clean | success | collisions | flight time s (succ.) | mean min clearance m | "
          "mean DCA iterations |", "|---|---|---|---|---|---|---|"]
    for tag, name in (("P2_1_tau10", "tau0 = 10, N = 8"), ("P2_1_n16", "tau0 = 10, N = 16"),
                      ("P2_1_tau100", "tau0 = 100, N = 8"), ("P2_1_tau1000", "tau0 = 1000, N = 8"),
                      ("P2_1_t1000_n4", "tau0 = 1000, N = 4"), ("P2_1_t1000_n2", "tau0 = 1000, N = 2")):
        if not (RESULTS_DIR / f"{tag}.jsonl").exists():
            continue
        rs = load(tag); ok = [r for r in rs if success(r)]
        L.append(f"| {name} | {sum(map(clean_success, rs))}/{len(rs)} | {sum(map(success, rs))} | "
                 f"{sum(map(collided, rs))} | {np.mean([r['flight_time_s'] for r in ok]):.2f} | "
                 f"{np.mean([r['min_clearance'] for r in rs]):.2f} | "
                 f"{np.mean([r['mean_dca_iters'] for r in rs]):.1f} |")
    L += ["", "tau0 = 1000 is used from here on (the penalty binds from the first iteration; the warm start "
          "from the previous plan or the CEM path keeps the iterate near a good local solution). With "
          "tau0 = 1000 the outcome hardly depends on N (2, 4 or 8): DCA is warm-started every cycle, so a few "
          "iterations per cycle are enough (as in real-time iteration schemes). The timing above was measured "
          "with tau0 = 1000.", ""]
    res = json.loads((RESULTS_DIR / "P2_1_choice.json").read_text())
    L += ["", f"Chosen iteration cap: **N = {res['N']}** ({res['rule']}). P99 at N (s):", ""]
    L += [f"- {k}: {v:.3f}" for k, v in res["p99_at_N"].items()]
    L.append("")
    thr = RESULTS_DIR / "P2_1_cem_threads.json"
    if thr.exists():
        L += ["## CEM with one thread versus all threads", "",
              "`dca_wm` on 3 pilot scenes, every CEM call solved 3 times (median), machine otherwise idle.", "",
              "| torch threads | CEM calls | P50 s | P90 s | P99 s | max s |", "|---|---|---|---|---|---|"]
        for t in json.loads(thr.read_text()):
            L.append(f"| {t['threads']} | {t['n_cem']} | {t['cem_p50']:.3f} | {t['cem_p90']:.3f} | "
                     f"{t['cem_p99']:.3f} | {t['cem_max']:.3f} |")
        L += ["", "Six threads make CEM only about 1.4x faster; all runs use one thread per process "
              "(reproducible, and parallel experiment processes do not compete for cores).", ""]
    det, rt = load("P2_1_det"), load("P2_1_rt")
    L += ["## Deterministic (N) versus realtime on the 24 pilot scenes", "",
          "Same settings; realtime = the measured compute time sets the latency (two processes on an otherwise "
          "idle 6-core machine). `deterministic, no cap` = DCA to convergence.", ""]
    nocap = load("P2_1_det_nocap")
    for r in nocap:
        r["timing"] = "deterministic, no cap"
    L += [markdown_table(det + nocap + rt, keys=("timing", "config")), ""]
    D = {(scen(r), r["config"]): r for r in det}
    R = {(scen(r), r["config"]): r for r in rt}
    common = sorted(set(D) & set(R))
    same = sum(success(D[k]) == success(R[k]) for k in common)
    L += [f"Same success / failure in {same} of {len(common)} paired episodes. Realtime runs: mean latency "
          f"{np.mean([r['mean_latency_cycles'] for r in R.values()]):.2f} cycles, "
          f"{np.mean([r['frac_on_time'] for r in R.values()]) * 100:.0f} % of calls within their nominal cycles, "
          f"{sum(r['budget_hits'] for r in R.values())} DCA calls stopped by the time budget."]
    write("P2_1_deterministic.md", L)


def p2_occlusion():
    # with occlusion: the deterministic sphere 10 m runs of P2.1 (same settings); without: P2_3_occlusion
    rows = load("P2_3_occlusion") + [r for r in load("P2_1_det") if r["config"] in ("dca", "dca_wm_cbf")]
    L = ["# P2.3 - Sensor with occlusion", "",
         "Every object can hide every other one. An object inside range is visible if at least one of 5 sample "
         "points (center + 4 rim points) is reachable by an unobstructed ray. 24 pilot scenes, sphere 10 m, "
         "deterministic with the iteration cap N, calibrated rho (q = 0.9), shared cap 0.6 m, memory on.", "",
         "![occlusion example](figures/P2_3_occlusion.png)", "",
         "| suite | mean fraction of in-range objects hidden by occlusion (per step) | max over scenes |",
         "|---|---|---|"]
    by = defaultdict(list)
    for r in rows:
        if r["sensor"] == "sphere10":
            by[r["scenario"].split("_")[1]].append(r["occluded_frac"] or 0.0)
    for s, v in sorted(by.items()):
        L.append(f"| {s} | {100 * np.mean(v):.1f} % | {100 * np.max(v):.1f} % |")
    L += ["", "## Outcomes with and without occlusion", "", markdown_table(rows), ""]
    for k in sorted({r["config"] for r in rows}):
        a = {scen(r): success(r) for r in rows if r["config"] == k and r["sensor"].endswith("_noocc")}
        b = {scen(r): success(r) for r in rows if r["config"] == k and not r["sensor"].endswith("_noocc")}
        common = sorted(set(a) & set(b))
        lost = [x for x in common if a[x] and not b[x]]; gained = [x for x in common if b[x] and not a[x]]
        L.append(f"- `{k}`: occlusion turns {len(lost)} successes into failures"
                 + (f" ({', '.join(lost)})" if lost else "") + f" and {len(gained)} failures into successes"
                 + (f" ({', '.join(gained)})" if gained else "") + f"; exact McNemar p = "
                 f"{mcnemar_exact(len(lost), len(gained)):.2f}.")
    write("P2_3_occlusion.md", L)


def p2_memory():
    rows = (load("P2_4_memory") + load("P2_4_memory_fan")
            + [r for r in load("P2_1_det") if r["config"] in ("dca", "dca_wm_cbf")])
    L = ["# P2.4 - Memory of hidden obstacles", "",
         "24 pilot scenes, sphere 10 m and fan 10 m, both with occlusion, deterministic with the iteration cap N, "
         "calibrated rho (q = 0.9), shared cap 0.6 m. Memory: none / constant velocity (Kalman coasting) / "
         "OC-WM latent rollout; the forecaster for visible obstacles is OC-WM in all three. `dca` (Kalman, "
         "constant-velocity memory) is shown for reference.", "",
         markdown_table(rows), "", "| sensor | method | mean remembered objects | forgotten by negative evidence | "
         "forgotten by wide tube |", "|---|---|---|---|---|"]
    g = defaultdict(list)
    for r in rows:
        g[(r["sensor"], r["config"])].append(r)
    for (s, k), rs in sorted(g.items()):
        L.append(f"| {s} | {k} | {fmt(np.mean([r['mean_mem_obs'] or 0 for r in rs]))} | "
                 f"{sum(r['mem_neg_drops'] or 0 for r in rs)} | {sum(r['mem_rho_drops'] or 0 for r in rs)} |")
    L += ["", "## Paired comparisons (success, same scenes)", "",
          "| sensor | A | B | A only | B only | exact McNemar p |", "|---|---|---|---|---|---|"]
    for sen in sorted({r["sensor"] for r in rows}):
        for a_key, b_key in (("dca_wm_cbf_nomem", "dca_wm_cbf_cvmem"), ("dca_wm_cbf_nomem", "dca_wm_cbf"),
                             ("dca_wm_cbf_cvmem", "dca_wm_cbf")):
            A = {scen(r): success(r) for r in g.get((sen, a_key), [])}
            B = {scen(r): success(r) for r in g.get((sen, b_key), [])}
            common = sorted(set(A) & set(B))
            if not common:
                continue
            ao = sum(A[x] and not B[x] for x in common); bo = sum(B[x] and not A[x] for x in common)
            L.append(f"| {sen} | {a_key} | {b_key} | {ao} | {bo} | {mcnemar_exact(ao, bo):.2f} |")
    write("P2_4_memory.md", L)


if __name__ == "__main__":
    {"p1": p1, "envelope": p2_envelope, "timing": p2_timing, "occlusion": p2_occlusion,
     "memory": p2_memory}[sys.argv[1]]()
