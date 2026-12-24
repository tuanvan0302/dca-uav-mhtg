"""Step P10: report of the comparison DCA / MHTG / DCA + MHTG with the continuous distance constraint.

  python scripts/report_p10.py [--sel]     -> reports/P10_results.md   (--sel: print the selection sets only)
Paired statistics over scenes (exact McNemar test, 95 % bootstrap interval). Claims are made on the
120 scenes of a test set; the rows by level and type are descriptive.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uavnav.metrics import band_violation, clean_success, collided, success  # noqa: E402
from uavnav.paths import DATA_DIR, REPORTS_DIR, RESULTS_DIR  # noqa: E402
from uavnav.stats import bootstrap_diff, compare_paired  # noqa: E402

NAME = {"dca": "DCA", "wm_cem": "MHTG", "dca_wm": "DCA + MHTG"}
SETS = {"open": "Open scenes (`test2`)", "hard": "Hard scenes (`hard_test3`)"}
FINDINGS = RESULTS_DIR.parent / "reports" / "P10_findings.md"      # written by hand after the test run


def load(tag):
    f = RESULTS_DIR / f"{tag}.jsonl"
    rows = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()] if f.exists() else []
    out = {}
    for r in rows:
        k = (r["config"], r["scenario"])
        if k in out:
            raise SystemExit(f"duplicate run {k} in {tag}")
        out[k] = r
    return out


def of(R, c):
    return {s: r for (k, s), r in R.items() if k == c}


def cell_of(name):
    return name.rsplit("_", 2)[:2]                                  # (type or family, level or speed)


def mean(xs, nd=2):
    xs = [x for x in xs if x is not None]
    return f"{np.mean(xs):.{nd}f}" if xs else "-"


def summary(groups):
    L = ["| method | n | success | clean | collision | timeout | out of band | flight time s | energy kJ | mean of min clearance m |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for label, rows in groups:
        rs = list(rows.values()); ok = [r for r in rs if success(r)]
        L.append(f"| {label} | {len(rs)} | {len(ok)} | {sum(map(clean_success, rs))} | {sum(map(collided, rs))} | "
                 f"{sum(not r['reached'] and not collided(r) for r in rs)} | {sum(map(band_violation, rs))} | "
                 f"{mean([r['flight_time_s'] for r in ok])} | {mean([r['energy_kj'] for r in ok])} | "
                 f"{mean([r['min_clearance'] for r in rs])} |")
    return L


def paired(pairs):
    L = ["| B vs A | outcome | A | B | B - A (points) [95 % CI] | only A / only B | McNemar p |", "|---|---|---|---|---|---|---|"]
    for la, A, lb, B in pairs:
        ids = sorted(set(A) & set(B))
        for what, f in (("clean", clean_success), ("no collision", lambda r: not collided(r)), ("success", success)):
            c = compare_paired([f(A[i]) for i in ids], [f(B[i]) for i in ids])
            L.append(f"| {lb} vs {la} | {what} | {100 * c['rate_a']:.1f} % | {100 * c['rate_b']:.1f} % | "
                     f"{100 * c['diff']:+.1f} [{100 * c['ci_low']:+.1f}, {100 * c['ci_high']:+.1f}] | "
                     f"{c['a_only']} / {c['b_only']} | {c['p_mcnemar']:.2g} |")
    return L


def efficiency(pairs):
    L = ["| B vs A | scenes both succeed | flight time A -> B (s) | difference [95 % CI] | energy A -> B (kJ) | difference [95 % CI] |",
         "|---|---|---|---|---|---|"]
    for la, A, lb, B in pairs:
        ids = [i for i in sorted(set(A) & set(B)) if success(A[i]) and success(B[i])]
        if len(ids) < 5:
            continue
        c = []
        for k in ("flight_time_s", "energy_kj"):
            a, b = [A[i][k] for i in ids], [B[i][k] for i in ids]
            d, lo, hi = bootstrap_diff(a, b)
            c.append(f"{np.mean(a):.2f} -> {np.mean(b):.2f} | {d:+.2f} [{lo:+.2f}, {hi:+.2f}]")
        L.append(f"| {lb} vs {la} | {len(ids)} | {c[0]} | {c[1]} |")
    return L


def breakdown(R, methods):
    names = sorted({s for _, s in R})
    keys = [("level", 1), ("type", 0)]
    L = ["Clean / collisions / scenes.", "", "| scenes | " + " | ".join(NAME[m] for m in methods) + " |", "|---" * (len(methods) + 1) + "|"]
    for _, j in keys:
        for g in sorted({cell_of(s)[j] for s in names}):
            row = []
            for m in methods:
                rs = [r for s, r in of(R, m).items() if cell_of(s)[j] == g]
                row.append(f"{sum(map(clean_success, rs))} / {sum(map(collided, rs))} / {len(rs)}")
            L.append(f"| {g} | " + " | ".join(row) + " |")
    return L


def contacts(R, methods):
    kinds = sorted({r["contact"]["kind"] for r in R.values() if r["contact"]})
    L = ["First contact by kind of object.", "", "| method | " + " | ".join(kinds) + " |", "|---" * (len(kinds) + 1) + "|"]
    for m in methods:
        rs = [r["contact"]["kind"] for r in of(R, m).values() if r["contact"]]
        L.append(f"| {NAME[m]} | " + " | ".join(str(rs.count(k)) for k in kinds) + " |")
    return L


def planner_health(groups):
    L = ["| method | planner calls | calls with slack | solver failures | extra rounds |", "|---|---|---|---|---|"]
    for label, rows in groups:
        rs = list(rows.values()); n = sum(r["n_plans"] for r in rs)
        L.append(f"| {label} | {n} | {100 * sum(r['plan_not_converged'] for r in rs) / n:.1f} % | "
                 f"{sum(r['solver_failures'] for r in rs)} | {sum(r.get('restarts', 0) for r in rs)} |")
    return L


def coverage(R):
    """Share of visible moving obstacles whose true position is inside rho (before and after the cap)."""
    acc = {}
    for (m, _), r in R.items():
        for k, (n, _e, a, b) in (r.get("forecast") or {}).items():
            _kind, case, h = k.split("|")
            x = acc.setdefault((m, case, int(h)), [0, 0, 0]); x[0] += n; x[1] += a; x[2] += b
    L = ["| method | obstacles | horizon s | samples | inside rho | inside capped rho |", "|---|---|---|---|---|---|"]
    for (m, case, h), (n, a, b) in sorted(acc.items()):
        L.append(f"| {NAME[m]} | {case} | {h / 4:g} | {n} | {100 * a / n:.1f} % | {100 * b / n:.1f} % |")
    return L


def timing(tags):
    L = ["| scenes | method | call | calls | median ms | P95 ms | P99 ms | max ms | period allowed ms |", "|---|---|---|---|---|---|---|---|---|"]
    for name, tag in tags:
        R = load(tag)
        for m in ("dca", "wm_cem", "dca_wm"):
            T = [t for r in of(R, m).values() for t in r["plan_timing"]]
            for what, sel, allowed in (("planner only", lambda t: t[1] == 0, 250), ("with CEM", lambda t: t[1] > 0, 500)):
                x = 1e3 * np.array([t[0] + t[1] + t[2] for t in T if sel(t)])
                if len(x):
                    L.append(f"| {name} | {NAME[m]} | {what} | {len(x)} | {np.median(x):.0f} | {np.percentile(x, 95):.0f} | "
                             f"{np.percentile(x, 99):.0f} | {x.max():.0f} | {allowed} |")
    return L


def pairs_of(R):
    g = {m: of(R, m) for m in NAME}
    return [(NAME[a], g[a], NAME[b], g[b]) for a, b in (("dca", "dca_wm"), ("wm_cem", "dca_wm"), ("dca", "wm_cem"))]


def section(R, RR):
    ms = list(NAME)
    rg = [(NAME[m] + ", restart", of(RR, m)) for m in ("dca", "dca_wm")] if RR else []
    G = [(NAME[m], of(R, m)) for m in ms]
    L = summary(G + rg) + ["", "Time and energy are averages over each method's own successful scenes; the paired table below uses the same scenes.", ""]
    L += paired(pairs_of(R)) + [""] + efficiency(pairs_of(R)) + [""] + breakdown(R, ms) + [""] + contacts(R, ms) + [""]
    if RR:
        L += ["**Secondary arm, restart (extra round from a braking start when the plan has slack) vs one round.**", ""]
        L += paired([(NAME[m], of(R, m), NAME[m] + ", restart", of(RR, m)) for m in ("dca", "dca_wm")]) + [""]
        L += paired([(NAME["dca"] + ", restart", of(RR, "dca"), NAME["dca_wm"] + ", restart", of(RR, "dca_wm"))]) + [""]
    L += planner_health([g for g in G if g[0] != NAME["wm_cem"]] + rg) + [""]
    return L


def main():
    if "--sel" in sys.argv:
        for s in ("tune", "hard"):
            for f in sorted(RESULTS_DIR.glob(f"P10_sel_{s}_*.jsonl")):
                R = load(f.stem)
                print("\n".join([f"\n### {f.stem}", *summary([(NAME[m], of(R, m)) for m in NAME if of(R, m)])]))
                if any(r.get("forecast") for r in R.values()):
                    print("\n".join(coverage(R)))
        return
    fz = json.loads((DATA_DIR / "frozen_config_p10.json").read_text(encoding="utf-8"))
    ch = json.loads((RESULTS_DIR / "P10_choice.json").read_text(encoding="utf-8"))
    L = ["# P10. DCA, MHTG and DCA + MHTG with the continuous distance constraint", ""]
    if FINDINGS.exists():
        L += [FINDINGS.read_text(encoding="utf-8").strip(), ""]
    L += ["## Setup", "",
          "- DCA: Kalman constant-velocity forecasts, one DCA round per cycle. MHTG: sampling (CEM) inside the learned model, no DCA. "
          "DCA + MHTG: the MHTG plan starts DCA and the learned model gives the forecasts.",
          "- Sphere sensor 10 m with occlusion, deterministic timing (1 cycle of 0.25 s, 2 cycles when CEM runs), seed 0.",
          f"- Frozen before the test sets were generated (`data/frozen_config_p10.json`): rho cap {fz['rho_cap']:g} m, world model {fz['model_set']}. "
          f"Rule: {ch['rule']}.",
          "- Clean = goal reached, clearance at least 0.5 m at every time of the flight, flight band kept. Clearance is the "
          "minimum over the whole trajectory; reports up to P8 sampled two times per step.", "",
          "| candidate | clean | collisions | runs |", "|---|---|---|---|"]
    L += [f"| {k} | {v['clean']} | {v['collisions']} | {v['n']} |" for k, v in ch["table"].items()] + [""]
    for s, title in SETS.items():
        R = load(f"P10_TEST_{s}")
        if R:
            L += [f"## {title}", ""] + section(R, load(f"P10_TEST_{s}_restart")) + ["Forecast coverage in closed loop:", ""] + coverage(R) + [""]
    L += ["## Compute time", "", "One process, one thread, on the development laptop.", ""]
    L += timing([("open", "P10_timing_open"), ("hard", "P10_timing_hard"), ("open, restart", "P10_timing_open_restart"),
                 ("hard, restart", "P10_timing_hard_restart")]) + [""]
    out = REPORTS_DIR / "P10_results.md"
    out.write_text("\n".join(L), encoding="utf-8")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
