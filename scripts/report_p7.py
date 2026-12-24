"""Step P7: report of the hard-scene experiments.

  python scripts/report_p7.py            -> reports/P7_4_results.md
Reads results/P7_3_heldout.json, P7_3_calibration.json, P7_cap_choice.json, P7_cbf_choice.json,
P7_TEST_sphere*.jsonl, P7_TEST_fan*.jsonl
(missing files are skipped).
Paired statistics over scenes as in P5 (exact McNemar test, 95 % bootstrap interval of the
rate difference). Claims are made on the 120 test scenes, a speed class (60) or a family (30).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uavnav.configs import METHODS  # noqa: E402
from uavnav.metrics import clean_success, collided, success  # noqa: E402
from uavnav.paths import REPORTS_DIR, RESULTS_DIR  # noqa: E402
from uavnav.scenes.hard import FAMILIES, SPEEDS  # noqa: E402
from uavnav.stats import compare_paired  # noqa: E402

FINDINGS = [         # written after the single test run
    "1. **Where `dca` fails, the learned forecast helps (primary analysis, rho cap 2.0 m, model set v2).** "
    "Sphere: clean 57 -> 70 of 120 (+10.8 pp [+2.5, +19.2], McNemar p = 0.019), flight time -25 %. "
    "Fan: 36 -> 58 (+18.3 pp [+10.0, +26.7], p = 1e-4). The clearest case is the patrol tunnel: "
    "a curtain of drones sweeping wall to wall, which the constant-velocity forecast places wrong at every "
    "reversal: 11 -> 21 of 30 with the sphere (10 scenes only `dca_wm` clean, 0 only `dca`, p = 0.002), "
    "5 -> 21 of 30 with the fan.",
    "2. **At cap 2.0 the gain is in clean runs, not in collisions.** Sphere collisions 28 (`dca`) vs 30 "
    "(`dca_wm`); in mixed tunnels `dca_wm` collides more (13 vs 4 of 30, no-collision p = 0.02), mostly "
    "territorial birds. Fan: 45 vs 37, not significant.",
    "3. **Registered secondary analysis, cap 1.0 m: the learned forecast also prevents collisions.** "
    "Sphere: clean 50 -> 68 (p = 0.0096), collisions 18 -> 6 (no-collision p = 0.0075); fast class clean "
    "12 -> 32 of 60, collisions 17 -> 4. Fan: clean 32 -> 63 (+25.8 pp, p = 1e-7), collisions 53 -> 28 "
    "(no-collision +20.8 pp, p = 1e-4). On `hard_val` the cap rule (most clean runs) preferred 2.0 by two "
    "runs; the test suggests that a rule that also weighs collisions would have chosen 1.0. The primary "
    "analysis stays at 2.0 as registered.",
    "4. **The retrained world model (v2) did not beat the released one (v1) on the test** although they tied "
    "on `hard_val` (37 vs 35 clean of 64). Sphere, `dca_wm`: v1 83 clean / 17 collisions, v2 70 / 30 "
    "(v2 - v1 = -10.8 pp, p = 0.047); the loss is in bird tunnels (16 vs 8 clean of 30). Post-hoc fairness check "
    "(not registered): `dca` with the released rho tables gets 61 / 35, so `dca_wm` v1 vs `dca` on equal "
    "tables is +18.3 pp clean (p = 0.0009) and +15.0 pp no-collision (p = 0.0009). The retraining widened "
    "the behaviour range for patrols (v2 better in fast patrol tunnels, 11 vs 8 of 15) but lost accuracy on "
    "birds, as the held-out error already showed (territorial, 4 s: mean 0.43 m vs 0.34 m).",
    "5. **The ideal forecast leaves a large gap and shows what is not solvable.** Sphere: ideal 94 clean / "
    "24 collisions. Bird tunnels stay hard even with the true future: 15 of 30 clean, 14 collisions; "
    "fast bird tunnels 2 of 15. A territorial bird as fast as the UAV in a tunnel cannot be outrun, so "
    "these scenes measure a limit of the problem, not of the forecast. The ideal reference also has an ideal "
    "memory of hidden obstacles, so the fan barely changes it (94 / 24 with both sensors).",
    "6. **The braking CBF does not improve the unexpected cases.** Sphere: `dca_wm_bcbf` vs `dca_wm` "
    "-1.7 pp clean (p = 0.84), +2.5 pp no-collision (p = 0.66); `dca_bcbf` vs `dca` -9.2 pp clean "
    "(p = 0.043); with the ideal forecast 94 -> 74 clean. Fan: `dca_wm_bcbf` vs `dca_wm` -10.8 pp "
    "no-collision (p = 0.035). The filter assumes each obstacle keeps its current velocity; a bird that "
    "dashes or a patrol that reverses breaks that assumption, and the filter, active in 24-35 % of the "
    "steps, reshuffles outcomes in both directions (on `hard_val` it changed the clean outcome of 11 of 64 "
    "scenes for `dca`, 5 better and 6 worse, and of 16 for `dca_wm`, 8 and 8). "
    "With the fan and the filter, the OC-WM memory beats the constant-velocity memory in patrol tunnels "
    "(`dca_wm_bcbf` 18 vs `dca_wm_bcbf_cvmem` 7 of 30 clean, p = 0.003), the opposite of P5's "
    "bird-from-behind case.",
]


def load(tag):
    f = RESULTS_DIR / f"{tag}.jsonl"
    return [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()] if f.exists() else []


def load_json(name):
    f = RESULTS_DIR / name
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def fam_speed(r):
    fam, speed, _ = r["scenario"].rsplit("_", 2)
    return fam, speed


def pick(rows, config):
    # keyed by scene name: scene_id holds the path as given on the command line (absolute or relative)
    return {r["scenario"]: r for r in rows if r["config"] == config}


def outcome_table(rows, configs, label=lambda c: f"`{c}`"):
    groups = [("all", lambda r: True)] + [(s, lambda r, s=s: fam_speed(r)[1] == s) for s in SPEEDS] + \
             [(f"{f} {s}", lambda r, f=f, s=s: fam_speed(r) == (f, s)) for f in FAMILIES for s in SPEEDS]
    out = ["| scenes | " + " | ".join(label(c) for c in configs) + " |", "|---" * (len(configs) + 1) + "|"]
    for g, sel in groups:
        cells = []
        for c in configs:
            rs = [r for r in pick(rows, c).values() if sel(r)]
            if not rs:
                cells.append("-"); continue
            cells.append(f"{sum(map(clean_success, rs))} / {sum(map(collided, rs))} / {len(rs)}")
        out.append(f"| {g} | " + " | ".join(cells) + " |")
    return out


def paired_lines(ra, rb, a, b, metric=clean_success, what="clean"):
    A, B = pick(ra, a), pick(rb, b)
    ids = sorted(set(A) & set(B))
    out = []
    for g, sel in [("all", lambda i: True)] + [(s, lambda i, s=s: fam_speed(A[i])[1] == s) for s in SPEEDS] + \
                  [(f, lambda i, f=f: fam_speed(A[i])[0] == f) for f in FAMILIES]:
        sub = [i for i in ids if sel(i)]
        if not sub:
            continue
        c = compare_paired([metric(A[i]) for i in sub], [metric(B[i]) for i in sub])
        out.append(f"| {g} | {c['n']} | {100 * c['rate_a']:.0f} % | {100 * c['rate_b']:.0f} % | "
                   f"{100 * c['diff']:+.1f} [{100 * c['ci_low']:+.1f}, {100 * c['ci_high']:+.1f}] | "
                   f"{c['a_only']} / {c['b_only']} | {c['p_mcnemar']:.3g} |")
    return [f"**{what}: `{a}` (A) vs `{b}` (B)**", "",
            "| scenes | n | A | B | B - A (pp) [95 % CI] | A only / B only | McNemar p |",
            "|---|---|---|---|---|---|---|"] + out + [""]


def time_line(ra, rb, a, b):
    A, B = pick(ra, a), pick(rb, b)
    ids = [i for i in sorted(set(A) & set(B)) if success(A[i]) and success(B[i])]
    if not ids:
        return f"- `{b}` vs `{a}`: no scene where both succeed"
    ta = np.array([A[i]["flight_time_s"] for i in ids]); tb = np.array([B[i]["flight_time_s"] for i in ids])
    return (f"- `{b}` vs `{a}` ({len(ids)} scenes both succeed): flight time {tb.mean():.2f} s vs {ta.mean():.2f} s "
            f"({100 * (tb.mean() / ta.mean() - 1):+.1f} %)")


def cbf_line(rows, c):
    rs = list(pick(rows, c).values())
    act = [r["cbf_active_frac"] for r in rs if r.get("cbf_active_frac") is not None]
    mod = [r["cbf_mean_mod"] for r in rs if r.get("cbf_mean_mod") is not None]
    return (f"- `{c}`: filter active {100 * np.mean(act):.0f} % of the steps, mean correction "
            f"{np.mean(mod):.2f} m/s^2" if act else f"- `{c}`: -")


def cap1_section(c1, sensor):
    """Secondary analysis at rho cap 1.0 m, registered before the corresponding test results were seen."""
    if not c1:
        return []
    L = [f"## Sensitivity, {sensor}: rho cap 1.0 m (secondary, registered before the test results were seen)", "",
         "On `hard_val` cap 1.0 had two clean runs fewer than the chosen 2.0 but about half the collisions "
         "(`reports/P7_2_hard_probe.md`). Same test scenes, `dca` and `dca_wm` only.", ""]
    L += outcome_table(c1, ["dca", "dca_wm"]) + [""]
    L += paired_lines(c1, c1, "dca", "dca_wm")
    L += paired_lines(c1, c1, "dca", "dca_wm", metric=lambda r: not collided(r), what="no collision")
    return L + [time_line(c1, c1, "dca", "dca_wm"), ""]


def main():
    L = ["# P7.4 - Hard scenes: test results", "",
         "Test set `data/scenes/hard_test` (120 scenes: 4 families x 2 speed classes x 15 seeds, checked against "
         "`MANIFEST.json`), run once with `scripts/run_p7.py`. Planner frozen as in P4.5 except the rho cap "
         "(re-chosen on `hard_val`). World model and rho tables: model set v2 (P7.3), the same tables and "
         "closed-loop factors for both forecasters. Cells: clean / collisions / runs.", ""]
    if FINDINGS:
        L += ["## Findings", ""] + FINDINGS + [""]
    ho, cal = load_json("P7_3_heldout.json"), load_json("P7_3_calibration.json")
    if ho:
        L += ["## World model v2 (P7.3): held-out forecast error", "",
              "Held-out episodes of the version-2 training set (mean / P90 position error, full history).", "",
              "| kind | model | 1 s | 2 s | 4 s |", "|---|---|---|---|---|"]
        for kind in ho.get("v2", {}):
            for name in ho:
                e = ho[name].get(kind)
                if e:
                    L.append(f"| {kind} | {name} | " + " | ".join(f"{m:.2f} / {p:.2f}" for m, p in e.values()) + " |")
        L.append("")
    if cal:
        L += ["Coverage of the q = 0.9 rho tables of model set v2 on the same held-out episodes "
              "(target 0.9):", "", "| forecaster / kind | 1 s | 2 s | 4 s |", "|---|---|---|---|"]
        for k, v in cal.items():
            L.append(f"| {k} | " + " | ".join(f"{x['coverage']:.2f} (err {x['mean_err']:.2f}, rho {x['mean_rho']:.2f})"
                                               for x in v.values()) + " |")
        L.append("")
    cap, cbf = load_json("P7_cap_choice.json"), load_json("P7_cbf_choice.json")
    if cap or cbf:
        L += ["## Choices on `hard_val` (64 scenes)", ""]
        if cap:
            L.append(f"- rho cap ({cap['rule']}): " + ", ".join(f"{k} m: clean {v['clean']}, coll. {v['collisions']}"
                                                              for k, v in cap["table"].items())
                     + f" -> **{cap['rho_cap']:g} m**")
        if cbf:
            L.append(f"- braking CBF a_b ({cbf['rule']}): " + ", ".join(
                f"{k} m/s^2: coll. {v['collisions']}, clean {v['clean']}" for k, v in cbf["table"].items())
                     + f" -> **{cbf['a_brake']:g} m/s^2**")
        L.append("")
    sp, v1 = load("P7_TEST_sphere"), load("P7_TEST_sphere_v1")
    if sp:
        cfgs = [c for c in ["dca", "dca_wm", "dca_ideal", "dca_bcbf", "dca_wm_bcbf", "dca_ideal_bcbf"] if pick(sp, c)]
        L += ["## Sphere 10 m", ""] + outcome_table(sp, cfgs) + [""]
        L += ["### Paired comparisons (clean success)", ""]
        for a, b in [("dca", "dca_wm"), ("dca_wm", "dca_ideal"), ("dca", "dca_bcbf"), ("dca_wm", "dca_wm_bcbf"),
                     ("dca_bcbf", "dca_wm_bcbf")]:
            if pick(sp, a) and pick(sp, b):
                L += paired_lines(sp, sp, a, b)
        L += ["### Paired comparisons (no collision)", ""]
        for a, b in [("dca", "dca_wm"), ("dca", "dca_bcbf"), ("dca_wm", "dca_wm_bcbf")]:
            if pick(sp, a) and pick(sp, b):
                L += paired_lines(sp, sp, a, b, metric=lambda r: not collided(r), what="no collision")
        if v1:
            L += ["### Released model (v1) vs retrained model (v2)", ""]
            L += outcome_table(v1 + [dict(r, config=r["config"] + " (v2)") for r in sp
                                     if r["config"] in ("dca_wm", "dca_wm_bcbf")],
                               ["dca_wm", "dca_wm (v2)", "dca_wm_bcbf", "dca_wm_bcbf (v2)"]) + [""]
            for c in ("dca_wm", "dca_wm_bcbf"):
                if pick(v1, c):
                    L += paired_lines([dict(r, config=c + "_v1") for r in v1 if r["config"] == c], sp,
                                      c + "_v1", c)
            v1d = load("P7_TEST_sphere_v1_dca")
            if v1d:
                # post-hoc fairness check: dca with the released rho tables, as used by the _v1 runs
                d1 = [dict(r, config="dca_v1") for r in v1d if r["config"] == "dca"]
                w1 = [dict(r, config="dca_wm_v1") for r in v1 if r["config"] == "dca_wm"]
                L += ["**Post-hoc fairness check (not registered).** The `_v1` runs use the released rho tables and "
                      "closed-loop factors; `dca` with the same tables (`dca_v1`, `results/P7_TEST_sphere_v1_dca.jsonl`) "
                      "is the like-for-like baseline. Both `dca` variants are shown.", ""]
                L += outcome_table(d1 + w1 + [r for r in sp if r["config"] == "dca"], ["dca_v1", "dca_wm_v1", "dca"]) + [""]
                L += paired_lines(d1, w1, "dca_v1", "dca_wm_v1")
                L += paired_lines(d1, w1, "dca_v1", "dca_wm_v1", metric=lambda r: not collided(r), what="no collision")
                L += paired_lines(sp, w1, "dca", "dca_wm_v1")
                L += paired_lines(sp, w1, "dca", "dca_wm_v1", metric=lambda r: not collided(r), what="no collision")
        L += ["### Flight time and the filter", ""]
        for a, b in [("dca", "dca_wm"), ("dca_wm", "dca_ideal"), ("dca", "dca_bcbf"), ("dca_wm", "dca_wm_bcbf")]:
            if pick(sp, a) and pick(sp, b):
                L.append(time_line(sp, sp, a, b))
        for c in cfgs:
            if METHODS[c].use_cbf:
                L.append(cbf_line(sp, c))
        L.append("")
    L += cap1_section(load("P7_TEST_sphere_cap1"), "sphere 10 m")
    fan = load("P7_TEST_fan")
    if fan:
        cfgs = [c for c in ["dca", "dca_wm", "dca_ideal", "dca_bcbf", "dca_wm_bcbf", "dca_ideal_bcbf",
                            "dca_wm_bcbf_cvmem"] if pick(fan, c)]
        L += ["## Fan 10 m (no rear view)", ""] + outcome_table(fan, cfgs) + [""]
        for a, b in [("dca", "dca_wm"), ("dca_bcbf", "dca_wm_bcbf"), ("dca_wm", "dca_wm_bcbf"),
                     ("dca_wm_bcbf", "dca_wm_bcbf_cvmem")]:
            if pick(fan, a) and pick(fan, b):
                L += paired_lines(fan, fan, a, b)
        for a, b in [("dca", "dca_wm"), ("dca_wm", "dca_wm_bcbf")]:
            if pick(fan, a) and pick(fan, b):
                L += paired_lines(fan, fan, a, b, metric=lambda r: not collided(r), what="no collision")
        L += [time_line(fan, fan, "dca", "dca_wm"), ""]
    L += cap1_section(load("P7_TEST_fan_cap1"), "fan 10 m")
    out = REPORTS_DIR / "P7_4_results.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
