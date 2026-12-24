"""Step P5: report of the main experiments on the test set.

  python scripts/report_p5.py            -> reports/P5_results.md
Reads results/P5_TN1.jsonl, P5_TN2.jsonl, P5_TN3.jsonl, P5_RT_x<scale>.jsonl (missing files
are skipped). Paired statistics over scenes: exact McNemar test and 95 % bootstrap interval
of the rate difference (uavnav.stats). Claims are made only on the 120 scenes, a difficulty
row (40 scenes) or a scenario column (30 scenes).
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uavnav.configs import METHODS  # noqa: E402
from uavnav.metrics import clean_success, collided, success  # noqa: E402
from uavnav.paths import REPORTS_DIR, RESULTS_DIR  # noqa: E402
from uavnav.scenes.generator import LEVELS, TYPES  # noqa: E402
from uavnav.stats import bootstrap_diff, compare_paired  # noqa: E402

HORIZON_S = {4: "1 s", 8: "2 s", 16: "4 s"}

# Written after the single test run; every number is in the tables below (all 120 scenes).
FINDINGS = [
    "1. **Ceiling.** With the tuned parameters (rho cap 2.0 m, closed-loop rho) clean success is near the "
    "ceiling for every DCA configuration on the main sensor (93-99 %), as the difficulty recheck of P4.5 "
    "predicted. Differences show mainly in collisions, flight time and energy.",
    "2. **OC-WM without the filter (TN1).** `dca_wm` vs `dca`: clean 98 % vs 93 % (+5.0 pp [0, +10], McNemar "
    "p = 0.11, not significant), collisions 0 vs 2; flight time -7.3 % (-0.86 s [-1.29, -0.49]) and energy "
    "-8.3 % on the 118 scenes both finish.",
    "3. **CEM seeding.** `dca_wm` vs `dca_wm_pred` (same forecasts, no CEM): clean +6.7 pp [+1.7, +11.7], "
    "p = 0.021; flight time +1.7 % (CI includes 0). CEM alone (`wm_cem`) fails: 52 % success, 46 collisions, "
    "so the DCA refinement is essential.",
    "4. **Ideal forecast (reference).** Same clean rate as `dca_wm` (98 %), 6.4 % faster and 8.3 % less energy, "
    "with 0.13 m less clearance: the remaining gap of OC-WM is efficiency, not safety.",
    "5. **With the CBF filter (TN2).** Clean success saturates (98-99 % for the three configs); `dca_wm_cbf` "
    "flies 6.4 % faster (-0.86 s [-1.58, -0.33]) with 7.1 % less energy than `dca_cbf`. The filter itself "
    "costs 14-15 % flight time and 15-17 % energy, adds about 0.5 m clearance and removes the 2 collisions "
    "of `dca`.",
    "6. **Limited sensors (TN3).** Sphere 5 m and 3 m: no significant difference in clean success (sphere 3 m: "
    "97 % vs 93 % for OC-WM, p = 0.22), OC-WM faster. Fan sensors (no rear view): all 30 collisions are birds, "
    "27 from behind, 28 not visible at contact. Fan 10 m: no memory 13 "
    "collisions, OC-WM memory 5, constant-velocity memory 0 (clean 92 % vs 100 %, p = 0.002). Fan 5 m: "
    "`dca_wm_cbf` 8 collisions vs `dca_cbf` 3 (clean 87 % vs 94 %, p = 0.064). The OC-WM memory of a hidden "
    "dashing bird is the weak point; for this case the constant-velocity memory is better.",
    "7. **Real time.** At the measured speed and with compute slowed x2 and x3, outcomes do not change "
    "significantly (no collision, one timeout, clean 97.5-100 %); the share of plans on time for `dca_wm_cbf` falls to 0.72 at x3 (mean "
    "latency 1.76 cycles) without loss.",
    "8. **Forecasts in closed loop (test).** OC-WM error is 3-9 times smaller than Kalman for patrol drones "
    "and birds (patrol, 4 s: 1.1 m vs 5.9 m) and larger for constant-velocity drones (2.4 m vs 1.1 m at 4 s). "
    "The recalibrated rho covers 0.89-1.00 of the errors in every cell before the cap (target 0.9): the "
    "closed-loop factors fitted on the tuning scenes hold on the test scenes. The cap 2.0 m truncates the "
    "Kalman tubes of patrol drones (coverage after the cap 0.17 at 4 s).",
]


def load(tag):
    f = RESULTS_DIR / f"{tag}.jsonl"
    if not f.exists():
        return []
    return [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines()]


def cell(r):
    t, lv, _ = r["scenario"].rsplit("_", 2)
    return t, lv


def pick(rows, config, sensor="sphere10"):
    return {r["scene_id"]: r for r in rows if r["config"] == config and r["sensor"] == sensor}


def fmt_mean(xs, nd=2):
    xs = [x for x in xs if x is not None]
    return f"{np.mean(xs):.{nd}f}" if xs else "-"


def summary_table(groups):
    """groups: list of (label, rows). One line per group."""
    L = ["| config | n | success | clean | collision | timeout | time s (succ.) | energy kJ (succ.) | "
         "min clearance m (median) | CBF active (frac. of cycles) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for label, rs in groups:
        if not rs:
            continue
        ok = [r for r in rs if success(r)]
        n = len(rs)
        L.append(f"| {label} | {n} | {sum(map(success, rs))} ({100 * len(ok) / n:.0f} %) | "
                 f"{sum(map(clean_success, rs))} ({100 * sum(map(clean_success, rs)) / n:.0f} %) | "
                 f"{sum(map(collided, rs))} | {sum(not r['reached'] and not collided(r) for r in rs)} | "
                 f"{fmt_mean([r['flight_time_s'] for r in ok])} | {fmt_mean([r['energy_kj'] for r in ok])} | "
                 f"{fmt_mean([np.median([r['min_clearance'] for r in rs if r['min_clearance'] is not None])])} | "
                 f"{fmt_mean([r.get('cbf_active_frac') for r in rs], 3)} |")
    return L


def matrix_table(rows, config, sensor="sphere10", metric=clean_success):
    """Rate of `metric` by type (rows) x level (columns) for one config."""
    g = defaultdict(list)
    for r in rows:
        if r["config"] == config and r["sensor"] == sensor:
            g[cell(r)].append(metric(r))
    L = ["| type | " + " | ".join(LEVELS) + " | all |", "|---|" + "---|" * (len(LEVELS) + 1)]
    for t in TYPES + ("all",):
        cells = []
        for lv in LEVELS + ("all",):
            v = [x for (tt, ll), xs in g.items() if (t == "all" or tt == t) and (lv == "all" or ll == lv)
                 for x in xs]
            cells.append(f"{100 * np.mean(v):.0f} % ({len(v)})" if v else "-")
        L.append(f"| {t} | " + " | ".join(cells) + " |")
    return L


def paired_lines(a, b, label_a, label_b, metric, name):
    """Paired comparison B vs A on the scenes both have: total, per level, per type."""
    common = sorted(set(a) & set(b))
    if not common:
        return []
    L = []
    subsets = [("all", common)]
    subsets += [(lv, [k for k in common if cell(a[k])[1] == lv]) for lv in LEVELS]
    subsets += [(t, [k for k in common if cell(a[k])[0] == t]) for t in TYPES]
    for sub, keys in subsets:
        if not keys:
            continue
        c = compare_paired([metric(a[k]) for k in keys], [metric(b[k]) for k in keys])
        L.append(f"| {label_b} vs {label_a} | {name} | {sub} | {c['n']} | {100 * c['rate_a']:.0f} % | "
                 f"{100 * c['rate_b']:.0f} % | {c['a_only']} / {c['b_only']} | "
                 f"{100 * c['diff']:+.1f} [{100 * c['ci_low']:+.1f}, {100 * c['ci_high']:+.1f}] | "
                 f"{c['p_mcnemar']:.3f} |")
    return L


PAIR_HEAD = ["| comparison | metric | scenes | n | rate A | rate B | A only / B only | B - A, pp [95 % CI] | "
             "McNemar p |", "|---|---|---|---|---|---|---|---|---|"]


def comparisons(pairs):
    L = list(PAIR_HEAD)
    for a, b, la, lb in pairs:
        for name, m in (("clean", clean_success), ("success", success)):
            L += paired_lines(a, b, la, lb, m, name)
    return L


def efficiency_lines(a, b, la, lb):
    """Paired differences B - A of flight time, energy and minimum clearance on the scenes
    where both succeed (mean, 95 % bootstrap interval)."""
    ks = sorted(k for k in set(a) & set(b) if success(a[k]) and success(b[k]))
    if not ks:
        return []
    cells = []
    for key, nd in (("flight_time_s", 2), ("energy_kj", 3), ("min_clearance", 2)):
        x = [a[k][key] for k in ks]; y = [b[k][key] for k in ks]
        d, lo, hi = bootstrap_diff(x, y)
        cells.append(f"{np.mean(x):.{nd}f} -> {np.mean(y):.{nd}f} ({d:+.{nd}f} [{lo:+.{nd}f}, {hi:+.{nd}f}]; "
                     f"{100 * d / np.mean(x):+.1f} %)")
    return [f"| {lb} vs {la} | {len(ks)} | " + " | ".join(cells) + " |"]


EFF_HEAD = ["| comparison | scenes (both succeed) | flight time s | energy kJ | min clearance m |",
            "|---|---|---|---|---|"]


def contact_table(groups):
    L = ["| config | collisions | kind of object | bearing | visible at contact | seen before | in memory | "
         "CBF modification (m/s^2, median) |", "|---|---|---|---|---|---|---|---|"]
    for label, rs in groups:
        cs = [r["contact"] for r in rs if collided(r) and r.get("contact")]
        if not cs:
            continue
        f = lambda key: ", ".join(f"{k}: {v}" for k, v in Counter(str(c[key]) for c in cs).most_common())
        L.append(f"| {label} | {len(cs)} | {f('kind')} | {f('bearing')} | {f('visible')} | {f('ever_seen')} | "
                 f"{f('in_memory')} | {fmt_mean([np.median([c['cbf_mod'] for c in cs if c['cbf_mod'] is not None])] if any(c['cbf_mod'] is not None for c in cs) else [])} |")
    return L


def forecast_section(rows, ref):
    fams = (("Kalman", ("dca", "dca_cbf")), ("OC-WM", ("dca_wm", "dca_wm_cbf")))
    curves = ref.get("mean_error_curves", {})
    L = ["| kind | case | forecaster | horizon | n | mean error m | set 3 mean error m | coverage | "
         "coverage after the cap |", "|---|---|---|---|---|---|---|---|---|"]
    acc = {}
    for name, keys in fams:
        a = defaultdict(lambda: [0, 0.0, 0, 0])
        for r in rows:
            if r["config"] in keys:
                for k, v in (r.get("forecast") or {}).items():
                    x = a[k]; x[0] += v[0]; x[1] += v[1]; x[2] += v[2]; x[3] += v[3] if len(v) > 3 else 0
        acc[name] = a
    keys = sorted({k for a in acc.values() for k in a},
                  key=lambda s: (s.split("|")[0], s.split("|")[1], int(s.split("|")[2])))
    for k in keys:
        kind, case, h = k.split("|"); h = int(h)
        for name, _ in fams:
            n, se, c, cc = acc[name].get(k, (0, 0, 0, 0))
            if not n:
                continue
            r3 = curves.get(kind, {}).get("ocwm" if name == "OC-WM" else "kalman")
            e3 = f"{r3[h - 1]:.3f}" if r3 and case == "visible" else "-"
            L.append(f"| {kind} | {case} | {name} | {HORIZON_S[h]} | {n} | {se / n:.3f} | {e3} | {c / n:.3f} | "
                     f"{cc / n:.3f} |")
    return L


def main():
    tn1, tn2, tn3 = load("P5_TN1"), load("P5_TN2"), load("P5_TN3")
    rt = {s: load(f"P5_RT_x{s}") for s in (1, 2, 3)}
    fz = json.loads((Path(RESULTS_DIR).parent / "data" / "frozen_config.json").read_text(encoding="utf-8"))
    label = lambda k: f"`{k}`"
    L = ["# P5 - Main experiments (test set, run once)", "",
         "120 test scenes (10 per type x level cell, seeds 1000-1009, `data/scenes/test/MANIFEST.json`), "
         f"frozen parameters `data/frozen_config.json`: N = {fz['N']}, rho quantile {fz['rho_quantile']}, rho cap "
         f"{fz['rho_cap']} m, K = {fz['K']}, CEM every {fz['cem_period']} cycles, closed-loop rho factors. "
         "Deterministic timing unless stated. Clean = success with clearance >= 0.5 m and the flight band "
         "respected. The ideal forecast is a reference, not a bound.", ""]
    L += ["## Main findings", ""] + FINDINGS + [""]
    # TN1
    c1 = ["dca", "wm_cem", "dca_wm_pred", "dca_wm", "dca_ideal"]
    L += ["## TN1 - without the safety filter (sphere 10 m)", ""]
    L += summary_table([(label(k), [r for r in tn1 if r["config"] == k]) for k in c1]) + [""]
    for k in ("dca", "dca_wm"):
        L += [f"Clean success of `{k}` by type x level:", ""] + matrix_table(tn1, k) + [""]
    L += ["Paired comparisons (A = reference):", ""]
    L += comparisons([(pick(tn1, "dca"), pick(tn1, "dca_wm"), "dca", "dca_wm"),
                      (pick(tn1, "dca_wm_pred"), pick(tn1, "dca_wm"), "dca_wm_pred", "dca_wm"),
                      (pick(tn1, "wm_cem"), pick(tn1, "dca_wm"), "wm_cem", "dca_wm"),
                      (pick(tn1, "dca"), pick(tn1, "dca_wm_pred"), "dca", "dca_wm_pred"),
                      (pick(tn1, "dca_wm"), pick(tn1, "dca_ideal"), "dca_wm", "dca_ideal")]) + [""]
    L += ["Efficiency, paired (A -> B, difference B - A [95 % bootstrap CI], relative to A):", ""] + EFF_HEAD
    for a_, b_ in (("dca", "dca_wm"), ("dca_wm_pred", "dca_wm"), ("dca", "dca_wm_pred"), ("dca_wm", "dca_ideal")):
        L += efficiency_lines(pick(tn1, a_), pick(tn1, b_), a_, b_)
    L.append("")
    # TN2
    c2 = ["dca_cbf", "dca_wm_cbf", "dca_ideal_cbf"]
    L += ["## TN2 - with the safety filter (sphere 10 m)", ""]
    L += summary_table([(label(k), [r for r in tn2 if r["config"] == k]) for k in c2]) + [""]
    for k in ("dca_cbf", "dca_wm_cbf"):
        L += [f"Clean success of `{k}` by type x level:", ""] + matrix_table(tn2, k) + [""]
    L += ["Paired comparisons:", ""]
    L += comparisons([(pick(tn2, "dca_cbf"), pick(tn2, "dca_wm_cbf"), "dca_cbf", "dca_wm_cbf"),
                      (pick(tn2, "dca_wm_cbf"), pick(tn2, "dca_ideal_cbf"), "dca_wm_cbf", "dca_ideal_cbf"),
                      (pick(tn1, "dca"), pick(tn2, "dca_cbf"), "dca", "dca_cbf"),
                      (pick(tn1, "dca_wm"), pick(tn2, "dca_wm_cbf"), "dca_wm", "dca_wm_cbf")]) + [""]
    L += ["Efficiency, paired:", ""] + EFF_HEAD
    for a_, b_, ra, rb in (("dca_cbf", "dca_wm_cbf", tn2, tn2), ("dca_wm_cbf", "dca_ideal_cbf", tn2, tn2),
                           ("dca", "dca_cbf", tn1, tn2), ("dca_wm", "dca_wm_cbf", tn1, tn2)):
        L += efficiency_lines(pick(ra, a_), pick(rb, b_), a_, b_)
    L.append("")
    # TN3
    if tn3:
        all3 = tn3 + [r for r in tn2 if r["config"] in ("dca_cbf", "dca_wm_cbf")]
        L += ["## TN3 - limited sensors", "", "Sphere 10 m rows of `dca_cbf` and `dca_wm_cbf` are those of TN2.", ""]
        groups = []
        for sen in ("sphere10", "fan10", "sphere5", "sphere3", "fan5"):
            for k in ("dca_cbf", "dca_wm_cbf", "dca_wm_cbf_nomem", "dca_wm_cbf_cvmem"):
                rs = [r for r in all3 if r["config"] == k and r["sensor"] == sen]
                if rs:
                    groups.append((f"{sen} / `{k}`", rs))
        L += summary_table(groups) + ["", "Paired comparisons:", ""]
        pairs = []
        for sen in ("sphere10", "fan10"):
            pairs += [(pick(all3, "dca_wm_cbf_nomem", sen), pick(all3, "dca_wm_cbf", sen),
                       f"{sen} nomem", f"{sen} dca_wm_cbf"),
                      (pick(all3, "dca_wm_cbf_cvmem", sen), pick(all3, "dca_wm_cbf", sen),
                       f"{sen} cvmem", f"{sen} dca_wm_cbf")]
        for sen in ("sphere10", "fan10", "sphere5", "sphere3", "fan5"):
            pairs.append((pick(all3, "dca_cbf", sen), pick(all3, "dca_wm_cbf", sen), f"{sen} dca_cbf",
                          f"{sen} dca_wm_cbf"))
        L += comparisons(pairs) + ["", "Efficiency, paired:", ""] + EFF_HEAD
        for a_, b_, la, lb in pairs:
            L += efficiency_lines(a_, b_, la, lb)
        L.append("")
    # real time
    if any(rt.values()):
        L += ["## Real-time check", "",
              "Latency from the measured compute time x scale (one process, nothing else running); a call "
              "that runs CEM has 2 cycles, a DCA-only call 1 cycle; DCA stops at 0.8 of its budget.", "",
              "| scale | config | n | success | clean | collision | on time (frac. of plans) | mean latency (cycles) |",
              "|---|---|---|---|---|---|---|---|"]
        for s, rows in rt.items():
            for k in ("dca_cbf", "dca_wm_cbf"):
                rs = [r for r in rows if r["config"] == k]
                if rs:
                    L.append(f"| x{s} | `{k}` | {len(rs)} | {sum(map(success, rs))} | {sum(map(clean_success, rs))} | "
                             f"{sum(map(collided, rs))} | {fmt_mean([r['frac_on_time'] for r in rs], 3)} | "
                             f"{fmt_mean([r['mean_latency_cycles'] for r in rs])} |")
        pairs = []
        for s, rows in rt.items():
            for k in ("dca_cbf", "dca_wm_cbf"):
                if rows:
                    pairs.append((pick(tn2, k), pick(rows, k), f"{k} deterministic", f"{k} real time x{s}"))
            if rows:
                pairs.append((pick(rows, "dca_cbf"), pick(rows, "dca_wm_cbf"), f"dca_cbf x{s}", f"dca_wm_cbf x{s}"))
        L += ["", "Paired comparisons:", ""] + comparisons(pairs) + [""]
    # forecasts
    ref = json.loads((RESULTS_DIR / "P3_forecast.json").read_text(encoding="utf-8"))
    L += ["## Forecast evaluation", "",
          "Offline (set 3): `reports/P3_forecast.md`. Closed loop on the test scenes (TN1 + TN2 runs, moving "
          "obstacles fed to DCA, rho with the closed-loop factors; target coverage = the quantile):", ""]
    L += forecast_section(tn1 + tn2, ref) + [""]
    # collisions
    L += ["## Collisions: object and situation at the first contact", "",
          "bearing: direction of the object from the UAV relative to its velocity (front / side / behind); "
          "visible: in the sensor at that step; seen before: visible at least once earlier; in memory: hidden "
          "but remembered.", ""]
    groups = [(f"TN1 `{k}`", [r for r in tn1 if r["config"] == k]) for k in c1]
    groups += [(f"TN2 `{k}`", [r for r in tn2 if r["config"] == k]) for k in c2]
    groups += [(f"TN3 {sen} `{k}`", [r for r in tn3 if r["config"] == k and r["sensor"] == sen])
               for sen in ("sphere10", "fan10", "sphere5", "sphere3", "fan5")
               for k in ("dca_cbf", "dca_wm_cbf", "dca_wm_cbf_nomem", "dca_wm_cbf_cvmem")]
    L += contact_table(groups) + [""]
    L += ["Configs: " + "; ".join(f"`{k}` = {METHODS[k].label}" for k in c1 + c2
                                  + ["dca_wm_cbf_nomem", "dca_wm_cbf_cvmem"]), ""]
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "P5_results.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("-> reports/P5_results.md")


if __name__ == "__main__":
    main()
