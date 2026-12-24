"""Report of the goal-term ablation (scripts/run_ablation_goal.py).

  python scripts/report_ablation_goal.py     -> reports/ABL_goal.md

Paired over the 120 tuning scenes: exact McNemar test and 95 % bootstrap interval for clean
success, bootstrap interval for flight time / energy (scenes both arms finish) and for the
smallest clearance per obstacle kind (scenes that contain the kind).
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uavnav.metrics import clean_success, collided, success  # noqa: E402
from uavnav.paths import REPORTS_DIR, RESULTS_DIR  # noqa: E402
from uavnav.scenes.generator import LEVELS, TYPES  # noqa: E402
from uavnav.stats import bootstrap_diff, compare_paired  # noqa: E402

ARMS = {"A": "terminal, gamma 30 (frozen)", "B": "sum, gamma 30", "C": "sum, gamma 0.3 (matched)",
        "D": "sum, gamma 30/K = 1.875"}
METHODS = ["dca", "dca_wm", "dca_wm_cbf"]
KINDS = ["pillar", "static", "constant_velocity", "cooperative", "patrol", "territorial"]
MARGIN = 0.5

# Written after the run (2026-12-20); every number is in the tables below.
FINDINGS = [
    "1. **Same weight (B): the summed pull beats the fixed penalty.** Slack use rises from 12 % to 42 % "
    "(`dca`) and from 7 % to 34 % (`dca_wm`); collisions 11 vs 1 and 6 vs 0; clean success -25 pp and "
    "-31 pp (p < 0.001). Most contacts are pillars (8 of 11 for `dca`): the optimizer cuts through static "
    "obstacles too, as the exact-penalty argument predicts (tau0 = 1000 below the per-step pull 2 gamma d_k). "
    "Flights are 20-29 % shorter. The CBF filter catches all of it (`dca_wm_cbf`: 0 collisions, 98 % clean).",
    "2. **Matched weight (C): no significant difference in clean success.** `dca` +5.8 pp (p = 0.14), "
    "`dca_wm` -4.2 pp (p = 0.18), `dca_wm_cbf` 100 % for both; slack use back to the level of A (7-10 %).",
    "3. **Moving obstacles, matched weight.** With `dca_wm` the summed term keeps 0.15 m less clearance to "
    "moving obstacles ([-0.21, -0.10]) and none less to pillars (+0.03 [-0.02, +0.07]); its 3 collisions are "
    "all territorial birds from behind (A: none). With `dca` (Kalman) the dynamic clearance does not change "
    "(-0.04 [-0.14, +0.07]) and the pillar clearance grows (+0.22 m). The pattern of `dca_wm` agrees with the "
    "design argument (summed pull brings the UAV closer to moving obstacles, not to static ones) but the "
    "effect on outcomes is not significant on 120 scenes.",
    "4. **Naive rescaling (D, gamma / K)** is a different speed trade-off rather than a matched objective: "
    "16-23 % shorter flights, clean success within 3 pp of A (not significant), 0.10-0.15 m less clearance "
    "to moving obstacles.",
    "5. **Caveat.** The tuning scenes were used to tune the other frozen parameters (rho cap, closed-loop rho "
    "factors) with the terminal term, which can favour arm A.",
]


def load(arm):
    f = RESULTS_DIR / f"ABL_goal_{arm}.jsonl"
    if not f.exists():
        return {}
    rows = [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines()]
    return {(r["config"], r["scene_id"]): r for r in rows}


def scene_type(sid):
    name = Path(sid.split(":", 1)[1]).stem
    return name.split("_")[0], name.split("_")[1]


def f1(x, nd=2):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def main():
    data = {a: load(a) for a in ARMS}
    data = {a: d for a, d in data.items() if d}
    scenes = sorted({sid for d in data.values() for (_, sid) in d})
    out = ["# Ablation - goal term of the DCA objective: terminal versus summed", ""]
    out += ["Script `scripts/run_ablation_goal.py`, report `scripts/report_ablation_goal.py`. 120 tuning scenes "
            "(`data/scenes/tune`), sphere 10 m, frozen parameters (N = 1, tau0 = 1000, K = 16, deterministic). "
            "Only the goal term of the DCA objective changes; the CEM cost is unchanged.", ""]
    out += ["| arm | goal term |", "|---|---|"] + [f"| {a} | {ARMS[a]} |" for a in data] + [""]
    out += ["## Findings", ""] + FINDINGS + [""]
    out += ["Arm C: gamma chosen so that an obstacle-free flight takes the same time and energy as arm A "
            "(9.0 s and 1.37 kJ for both; gamma 0.2 gives 9.75 s, 0.5-30 give 7.75-8.5 s). "
            "Slack use = share of DCA calls whose single QP still needed safety slack.", ""]

    # ---- overview
    out += ["## Overview", "",
            "| arm | config | success | clean | collisions | timeouts | time s (succ.) | energy kJ (succ.) "
            "| min clearance m (median) | margin < 0.5 m | slack use |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for a, d in data.items():
        for m in METHODS:
            rs = [d[(m, s)] for s in scenes if (m, s) in d]
            if not rs:
                continue
            n = len(rs)
            succ = [r for r in rs if success(r)]
            npl = sum(r["n_plans"] for r in rs)
            nc = sum(r["plan_not_converged"] for r in rs)
            mc = [r["min_clearance"] for r in rs if r["min_clearance"] is not None]
            out.append(f"| {a} | `{m}` | {len(succ)}/{n} | {sum(clean_success(r) for r in rs)}/{n} | "
                       f"{sum(collided(r) for r in rs)} | {sum(not r['reached'] and not collided(r) for r in rs)} | "
                       f"{f1(np.mean([r['flight_time_s'] for r in succ]))} | {f1(np.mean([r['energy_kj'] for r in succ]))} | "
                       f"{f1(np.median(mc))} | {sum(c < MARGIN for c in mc)} | {100 * nc / max(npl, 1):.1f} % |")
    out.append("")

    # ---- per kind
    out += ["## Smallest clearance per obstacle kind", "",
            "Per scene, the smallest true clearance to any obstacle of that kind; median over the scenes that "
            "contain it, and the number of scenes below the 0.5 m margin / in contact.", "",
            "| config | kind | n | " + " | ".join(f"{a} median | {a} <0.5 / <0" for a in data) + " |",
            "|---|---|---|" + "---|---|" * len(data)]
    for m in METHODS:
        for k in KINDS:
            cells, n = [], 0
            for a, d in data.items():
                v = [d[(m, s)].get("min_clear_by_kind", {}).get(k) for s in scenes if (m, s) in d]
                v = [x for x in v if x is not None]
                n = max(n, len(v))
                cells.append(f"{f1(np.median(v)) if v else '-'} | {sum(x < MARGIN for x in v)} / {sum(x < 0 for x in v)}")
            if n:
                out.append(f"| `{m}` | {k} | {n} | " + " | ".join(cells) + " |")
    out.append("")

    # ---- paired comparisons against A
    if "A" in data:
        out += ["## Paired comparisons against arm A", "",
                "Clean success: rate difference (other - A) with 95 % bootstrap interval, discordant scenes "
                "(A only / other only), exact McNemar p. Time and energy: relative difference on the scenes both "
                "finish. Clearance: paired difference (other - A) of the per-kind smallest clearance.", "",
                "| arm | config | clean A | clean other | A only / other only | diff pp [95 % CI] | p | time % [95 % CI] "
                "| energy % | dyn. clearance m [95 % CI] | pillar clearance m [95 % CI] |",
                "|---|---|---|---|---|---|---|---|---|---|---|"]
        for a in data:
            if a == "A":
                continue
            for m in METHODS:
                common = [s for s in scenes if (m, s) in data["A"] and (m, s) in data[a]]
                if not common:
                    continue
                ra = [data["A"][(m, s)] for s in common]; rb = [data[a][(m, s)] for s in common]
                c = compare_paired([clean_success(r) for r in ra], [clean_success(r) for r in rb])
                both = [(x, y) for x, y in zip(ra, rb) if success(x) and success(y)]
                ta = np.array([x["flight_time_s"] for x, _ in both]); tb = np.array([y["flight_time_s"] for _, y in both])
                ea = np.array([x["energy_kj"] for x, _ in both]); eb = np.array([y["energy_kj"] for _, y in both])
                dt_, lo, hi = bootstrap_diff(ta, tb)
                rel = lambda v, base: 100 * v / base.mean()  # noqa: E731

                def kind_diff(kinds):
                    pa, pb = [], []
                    for x, y in zip(ra, rb):
                        vx = [x.get("min_clear_by_kind", {}).get(k) for k in kinds]
                        vy = [y.get("min_clear_by_kind", {}).get(k) for k in kinds]
                        vx = [v for v in vx if v is not None]; vy = [v for v in vy if v is not None]
                        if vx and vy:
                            pa.append(min(vx)); pb.append(min(vy))
                    if not pa:
                        return "-"
                    dd, l2, h2 = bootstrap_diff(pa, pb)
                    return f"{dd:+.2f} [{l2:+.2f}, {h2:+.2f}]"

                out.append(f"| {a} | `{m}` | {100 * c['rate_a']:.0f} % | {100 * c['rate_b']:.0f} % | "
                           f"{c['a_only']} / {c['b_only']} | {100 * c['diff']:+.1f} [{100 * c['ci_low']:+.1f}, "
                           f"{100 * c['ci_high']:+.1f}] | {c['p_mcnemar']:.3f} | "
                           f"{rel(dt_, ta):+.1f} [{rel(lo, ta):+.1f}, {rel(hi, ta):+.1f}] | "
                           f"{100 * (eb.mean() - ea.mean()) / ea.mean():+.1f} | "
                           f"{kind_diff(['constant_velocity', 'cooperative', 'patrol', 'territorial'])} | {kind_diff(['pillar', 'static'])} |")
        out.append("")

    # ---- clean success by scene type and level
    out += ["## Clean success by scene type and level", "",
            "| config | cell | n | " + " | ".join(data) + " |", "|---|---|---|" + "---|" * len(data)]
    for m in METHODS:
        for cell in list(TYPES) + list(LEVELS):
            idx = [s for s in scenes if cell in scene_type(s)]
            vals = []
            for a, d in data.items():
                rs = [d[(m, s)] for s in idx if (m, s) in d]
                vals.append(f"{sum(clean_success(r) for r in rs)}" if rs else "-")
            out.append(f"| `{m}` | {cell} | {len(idx)} | " + " | ".join(vals) + " |")
    out.append("")

    # ---- collisions
    out += ["## Collisions", "", "| arm | config | scene | kind | bearing | t s |", "|---|---|---|---|---|---|"]
    for a, d in data.items():
        for (m, s), r in sorted(d.items()):
            if collided(r) and r.get("contact"):
                cn = r["contact"]
                out.append(f"| {a} | `{m}` | {r['scenario']} | {cn['kind']} | {cn['bearing']} | {cn['t']} |")
    out.append("")
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "ABL_goal.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
