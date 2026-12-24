"""Reports of step P4 from the result files.

  python scripts/report_p4.py difficulty <tag> [<tag> ...]   -> reports/P4_2_difficulty.md
  python scripts/report_p4.py forecast <tag> [<scaled tag>]  -> reports/P4_1_forecast_check.md
  python scripts/report_p4.py sweep                          -> reports/P4_3_hyperparams.md
  python scripts/report_p4.py timing <tag>                   -> reports/P4_4_timing.md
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

TARGET = {"easy": (0.70, 0.90), "medium": (0.30, 0.60), "hard": (0.0, 0.30)}
HORIZON_S = {4: "1 s", 8: "2 s", 16: "4 s"}
MARGIN = 2              # P4.3: clean successes a value must gain over the default to replace it


def load(tag):
    f = RESULTS_DIR / f"{tag}.jsonl"
    return [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines()]


def cell(r):
    t, lv, _ = r["scenario"].rsplit("_", 2)
    return t, lv


def write(name, lines):
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"-> reports/{name}")


def pct(x):
    return f"{100 * x:.0f} %"


def difficulty_table(rows, key="dca"):
    """Clean-success / success / collision rates by type x level for one config."""
    g = defaultdict(list)
    for r in rows:
        if r["config"] == key:
            g[cell(r)].append(r)
    L = ["| type | " + " | ".join(LEVELS) + " |", "|---|" + "---|" * len(LEVELS)]
    for t in TYPES + ("all",):
        cells = []
        for lv in LEVELS:
            rs = [r for (tt, ll), v in g.items() if ll == lv and (t == "all" or tt == t) for r in v]
            if not rs:
                cells.append("-"); continue
            cells.append(f"{pct(np.mean([clean_success(r) for r in rs]))} clean, "
                         f"{pct(np.mean([success(r) for r in rs]))} succ., "
                         f"{pct(np.mean([collided(r) for r in rs]))} coll. (n={len(rs)})")
        L.append(f"| {'**all**' if t == 'all' else t} | " + " | ".join(cells) + " |")
    return L


def level_rates(rows, key="dca"):
    out = {}
    for lv in LEVELS:
        rs = [r for r in rows if r["config"] == key and cell(r)[1] == lv]
        out[lv] = (float(np.mean([clean_success(r) for r in rs])) if rs else float("nan"), len(rs))
    return out


def difficulty(tags):
    from uavnav.scenes.generator import DIFFICULTY
    L = ["# P4.2 - Difficulty levels", "",
         "Target clean-success rate of `dca` (Kalman forecast, calibrated rho at q = 0.9, shared cap, sphere 10 m "
         "sensor with occlusion, memory on, deterministic timing): easy 70-90 %, medium 30-60 %, hard below 30 %. "
         "Clean success = goal reached, no collision, clearance >= 0.5 m, flight band respected. Tuning scenes: "
         "10 per cell (seeds 100-109), never used for the test set.", ""]
    for i, tag in enumerate(tags):
        rows = load(tag)
        meta = rows[0]
        L += [f"## Round {i + 1}: `{tag}`", "",
              f"DCA iteration cap {meta.get('dca_iter_cap')}, K = {meta['K']}.", ""]
        L += difficulty_table(rows)
        rates = level_rates(rows)
        ok = all(TARGET[lv][0] <= rates[lv][0] <= TARGET[lv][1] for lv in LEVELS)
        L += ["", "Per level: " + ", ".join(f"{lv} {pct(rates[lv][0])}" for lv in LEVELS)
              + (" - **all within target**" if ok else " - outside target"), ""]
    changes = {
        "P4_2_round1": "first generator (anchors abs(y) <= lateral)",
        "P4_2_round2": "anchors abs(y) in [lateral_min, lateral]; crossing drones in platoons",
        "P4_2_round3": "narrower lateral ranges, smaller timing jitter",
        "P4_2_round4": "ambush pillars hide crossing drones",
        "P4_2_round5": "bird detection radius / dash speed per level (inside the training ranges)",
        "P4_2_round6": "share of constant-velocity drones per level",
        "P4_2_round7": "easy: 5 moving objects; hard: anchors abs(y) <= 0.4 m, jitter 0.2 s (final)"}
    L += ["## Summary of the rounds", "", "| round | change | easy | medium | hard |", "|---|---|---|---|---|"]
    for i, tag in enumerate(tags):
        rates = level_rates(load(tag))
        L.append(f"| {i + 1} | {changes.get(tag, '')} | " + " | ".join(pct(rates[lv][0]) for lv in LEVELS) + " |")
    if (RESULTS_DIR / "P4_2_round7_val.jsonl").exists():
        rv = level_rates(load("P4_2_round7_val"))
        L.append("| final, validation scenes (n = 12 per level) | | "
                 + " | ".join(pct(rv[lv][0]) for lv in LEVELS) + " |")
    L += ["", "Each level estimate has a standard error of about 7 points (40 scenes), so differences of a few "
          "points between rounds are noise.", "",
          "Result: easy and medium are within target; hard stays above it (about 35-40 % clean success, but "
          "15 % collisions). The reason is the `traffic` type: constant-velocity drones are exactly what the "
          "Kalman forecast and its constant-velocity memory predict, so `dca` keeps a clean margin even with "
          "platoons and drones coming out from behind pillars (mean minimum clearance 0.8 m on hard traffic). "
          "Making traffic harder would need faster or less regular drones than the world model was trained on, "
          "which the plan rules out. The other types do scale with the level (hard: patrol 20 %, birds 0 %, "
          "mixed 30 % clean).", ""]
    L += ["## Final difficulty parameters", "", "| level | " + " | ".join(next(iter(DIFFICULTY.values()))) + " |",
          "|---|" + "---|" * len(next(iter(DIFFICULTY.values())))]
    for lv, d in DIFFICULTY.items():
        L.append(f"| {lv} | " + " | ".join(f"{x}" for x in d.values()) + " |")
    write("P4_2_difficulty.md", L)


FAMILIES = (("Kalman", ("dca", "dca_cbf")), ("OC-WM", ("dca_wm", "dca_wm_cbf")))


def forecast_rows(rows, keys=None):
    """Sum the closed-loop forecast logs of the configs `keys`: (kind|case|h) -> (n, mean error,
    coverage, coverage after the cap or None for old logs)."""
    acc = defaultdict(lambda: [0, 0.0, 0, 0, True])
    for r in rows:
        if keys is not None and r["config"] not in keys:
            continue
        for k, v in (r.get("forecast") or {}).items():
            a = acc[k]; a[0] += v[0]; a[1] += v[1]; a[2] += v[2]
            if len(v) > 3:
                a[3] += v[3]
            else:
                a[4] = False
    return {k: (n, s / n, c / n, cc / n if full else None) for k, (n, s, c, cc, full) in acc.items() if n}


def _hkey(s):
    kind, case, h = s.split("|")
    return kind, case, int(h)


def forecast(tag, tag_scaled=None):
    """P4.1 check: closed-loop forecast error on the validation scenes versus set 3, and rho
    coverage before / after the closed-loop recalibration."""
    rows = load(tag)
    ref = json.loads((RESULTS_DIR / "P3_forecast.json").read_text(encoding="utf-8"))
    curves = ref.get("mean_error_curves", {})
    L = ["# P4.1 - Forecast error on the validation scenes versus set 3", "",
         f"Closed-loop forecasts fed to DCA (run `{tag}`: 36 validation scenes, sphere 10 m, rho tables of P3 "
         "without closed-loop factors), compared with the true obstacle positions. Set 3 = offline windows of "
         "the held-out training episodes (same sensor, real track lengths). Horizons are counted from the "
         "measurement. The plan: retraining OC-WM is only discussed if the validation error is clearly larger "
         "than on set 3, and only after asking.", "",
         "## Error ratio validation / set 3 (visible obstacles)", "",
         "Both forecasters, pooled over their two configs (with and without CBF).", "",
         "| kind | forecaster | 1 s | 2 s | 4 s |", "|---|---|---|---|---|"]
    fam = {name: forecast_rows(rows, keys) for name, keys in FAMILIES}
    kinds = sorted({_hkey(k)[0] for f in fam.values() for k in f})
    for kind in kinds:
        for name, _ in FAMILIES:
            fc = "ocwm" if name == "OC-WM" else "kalman"
            r3 = curves.get(kind, {}).get(fc)
            cells = []
            for h in (4, 8, 16):
                v = fam[name].get(f"{kind}|visible|{h}")
                cells.append(f"{v[1]:.2f} / {r3[h - 1]:.2f} = {v[1] / r3[h - 1]:.2f}" if v and r3 else "-")
            L.append(f"| {kind} | {name} | " + " | ".join(cells) + " |")
    L += ["", "Cells: validation mean error / set 3 mean error = ratio (m).", ""]
    for key in sorted({r["config"] for r in rows}):
        fr = forecast_rows(rows, [key])
        if not fr:
            continue
        fc = "ocwm" if "wm" in key else "kalman"
        L += [f"## `{key}`", "", "| kind | case | horizon | n | mean error (m) | set 3 mean error (m) | ratio | "
              "coverage (err <= rho) | coverage after the cap |", "|---|---|---|---|---|---|---|---|---|"]
        for k in sorted(fr, key=_hkey):
            kind, case, h = _hkey(k)
            n, e, c, cc = fr[k]
            r3 = curves.get(kind, {}).get(fc)
            e3 = r3[h - 1] if r3 and case == "visible" else None
            L.append(f"| {kind} | {case} | {HORIZON_S[h]} | {n} | {e:.3f} | "
                     + (f"{e3:.3f} | {e / e3:.2f}" if e3 else "- | -") + f" | {c:.3f} | "
                     + ("-" if cc is None else f"{cc:.3f}") + " |")
        L.append("")
    if tag_scaled and (RESULTS_DIR / f"{tag_scaled}.jsonl").exists():
        rs = load(tag_scaled)
        L += ["## Coverage after the closed-loop recalibration", "",
              f"Run `{tag_scaled}`: same scenes, rho multiplied by the closed-loop factors fitted on the tuning "
              "scenes (`data/calibration/rho_closed_loop.json`, `scripts/fit_rho_closed_loop.py`). Target 0.9. "
              "Cells: coverage before -> after recalibration (both before the cap); n at 1 s.", "",
              "| kind | case | forecaster | 1 s | 2 s | 4 s | n |", "|---|---|---|---|---|---|---|"]
        for kind in kinds:
            for case in ("visible", "hidden"):
                for name, keys in FAMILIES:
                    a, b = fam[name], forecast_rows(rs, keys)
                    cells = []
                    for h in (4, 8, 16):
                        k = f"{kind}|{case}|{h}"
                        cells.append(f"{a[k][2]:.2f} -> {b[k][2]:.2f}" if k in a and k in b else "-")
                    n = b.get(f"{kind}|{case}|4", (0,))[0]
                    L.append(f"| {kind} | {case} | {name} | " + " | ".join(cells) + f" | {n} |")
        L.append("")
    write("P4_1_forecast_check.md", L)


def gallery():
    from uavnav.scenes.generator import (BEHAVIOUR_RANGES, DIFFICULTY, GENERATOR_VERSION, MAX_OBJECTS,
                                         MIN_PILLAR_GAP)
    from uavnav.agents import KIND_NAMES
    knobs = list(next(iter(DIFFICULTY.values())))
    L = ["# P4.1 - Scenario generator", "",
         f"`uavnav.scenes.generator.make_scene(type, level, seed)` (version {GENERATOR_VERSION}) builds a scene "
         "from a 4 x 3 matrix: types `patrol` (drones oscillating across the path), `traffic` (constant-velocity "
         "and cooperative drones crossing or coming head-on), `birds` (territorial birds that dart at the UAV), "
         "`mixed` (all of them plus floating static objects). Every scene also has tall pillars (pairwise gap >= "
         f"{MIN_PILLAR_GAP} m). Scenes are saved as JSON (`data/scenes/<set>/<type>_<level>_<seed>.json`); "
         "validation seeds 0-2 (36 scenes), tuning seeds 100-109 (120 scenes), test seeds 1000-1009 (120 scenes, "
         "with MANIFEST.json and SHA-256 per file), demo seeds from 10^6.", "",
         "## Difficulty knobs", "",
         "Difficulty comes from density, placement and timing, never from faster or more aggressive behaviour "
         "than the world model saw in training.", "",
         "| level | " + " | ".join(knobs) + " |", "|---|" + "---|" * len(knobs)]
    for lv, d in DIFFICULTY.items():
        L.append(f"| {lv} | " + " | ".join(str(d[k]) for k in knobs) + " |")
    L += ["", "- n_dyn: moving objects (in `mixed` the floating statics count in it); n_pillar: pillars; "
          "lateral_min / lateral: |y| range of object anchors from the straight path (m); z_spread: altitude "
          "spread around the cruise altitude (m); jitter: std of the crossing time around the UAV's nominal "
          "arrival (s); gap: pillar gap (m); platoon: probability that a crossing drone is followed by a second "
          "one; ambush: probability that a crossing drone comes from behind a pillar; cv_share: share of "
          "constant-velocity drones in the traffic; bird_rdet / bird_vmax: detection radius and dash speed of "
          "birds.", "",
          "## Behaviour ranges (checked for every scene; out of range = error)", "",
          "| parameter | allowed range |", "|---|---|"]
    for k, v in BEHAVIOUR_RANGES.items():
        if k == "radius":
            for kind, (lo, hi) in v.items():
                L.append(f"| radius, {KIND_NAMES[kind]} | {lo}-{hi} m |")
        else:
            L.append(f"| {k} | {v} |")
    L += [f"| objects per scene | <= {MAX_OBJECTS} |", "",
          "## Matrix, seed 0", "", "![scenario matrix](figures/P4_1_gallery.png)", "",
          "Unit tests: same (type, level, seed) gives the same scene; JSON round trip; pillar gaps and object "
          "count; out-of-range behaviour is rejected.", "",
          "The check of the OC-WM forecast error on the validation scenes against set 3 is in "
          "`P4_1_forecast_check.md`."]
    write("P4_1_scene_gallery.md", L)


def sweep():
    from scripts.run_sweeps import DEFAULT, SWEEP_METHODS, SWEEPS, tag_of
    methods = ["dca", "dca_wm", "dca_cbf", "dca_wm_cbf"]
    L = ["# P4.3 - Parameters chosen on the validation scenes", "",
         "36 validation scenes (3 per cell), sphere 10 m with occlusion, deterministic (N from P2.1). Default "
         f"point: {DEFAULT}. One parameter changes at a time; the same value applies to every method. "
         "Cells: clean / success / collisions out of 36.", ""]
    best = {}
    for param, values in SWEEPS.items():
        vals = sorted([DEFAULT[param]] + values, key=lambda x: (x is None, x if x is not None else 0))
        ms = SWEEP_METHODS[param]
        L += [f"## {param}", "", "| value | " + " | ".join(ms) + " | pooled clean | pooled collisions | "
              "flight time s (succ.) |", "|---|" + "---|" * (len(ms) + 3)]
        scores = {}
        for v in vals:
            tag = "P4_3_default" if v == DEFAULT[param] else tag_of(param, v)
            if not (RESULTS_DIR / f"{tag}.jsonl").exists():
                continue
            rows = [r for r in load(tag) if r["config"] in ms]
            cells = []
            for m in ms:
                rs = [r for r in rows if r["config"] == m]
                cells.append(f"{sum(map(clean_success, rs))} / {sum(map(success, rs))} / {sum(map(collided, rs))}")
            ok = [r for r in rows if success(r)]
            c, k = sum(map(clean_success, rows)), sum(map(collided, rows))
            scores[v] = (c, -k)
            L.append(f"| {'none' if v is None else v}{' (default)' if v == DEFAULT[param] else ''} | "
                     + " | ".join(cells) + f" | {c}/{len(rows)} | {k} | "
                     f"{np.mean([r['flight_time_s'] for r in ok]):.2f} |")
        if scores:
            top = max(scores, key=lambda v: (scores[v], v == DEFAULT[param]))
            d = DEFAULT[param]
            # move away from the default only for a margin above noise level
            keep = d in scores and scores[top][0] - scores[d][0] <= MARGIN
            best[param] = d if keep else top
        L.append("")
    L += ["## Closed-loop coverage of rho (default point and quantile sweep)", "",
          "Fraction of forecast errors <= rho for the moving obstacles fed to DCA, pooled over kinds, with the "
          "closed-loop factors; target = the quantile. Cells: before the cap / after the cap.", "",
          "| quantile | forecaster | case | 1 s | 2 s | 4 s | n (1 s) |", "|---|---|---|---|---|---|---|"]
    for q in sorted([DEFAULT["rho_quantile"]] + SWEEPS["rho_quantile"]):
        tag = "P4_3_default" if q == DEFAULT["rho_quantile"] else tag_of("rho_quantile", q)
        if not (RESULTS_DIR / f"{tag}.jsonl").exists():
            continue
        rows = load(tag)
        for fc, keys in FAMILIES:
            acc = defaultdict(lambda: [0, 0, 0])
            for r in rows:
                if r["config"] not in keys:
                    continue
                for k, v in (r.get("forecast") or {}).items():
                    _, case, h = k.split("|")
                    a = acc[(case, int(h))]; a[0] += v[0]; a[1] += v[2]; a[2] += v[3] if len(v) > 3 else 0
            for case in ("visible", "hidden"):
                cov = [f"{acc[(case, h)][1] / acc[(case, h)][0]:.2f} / {acc[(case, h)][2] / acc[(case, h)][0]:.2f}"
                       if acc[(case, h)][0] else "-" for h in (4, 8, 16)]
                L.append(f"| {q} | {fc} | {case} | " + " | ".join(cov) + f" | {acc[(case, 4)][0]} |")
    L += ["", "## Effect of the closed-loop recalibration", "",
          "Same scenes and parameters, rho without (`P4_3u_*`) and with (`P4_3_*`) the closed-loop factors. "
          "Cells: clean / success / collisions out of 36; p = exact McNemar test on clean success (paired by "
          "scene).", "", "| quantile | config | without | with | lost / gained | p |", "|---|---|---|---|---|---|"]
    from uavnav.stats import mcnemar_exact
    for q in sorted([DEFAULT["rho_quantile"]] + SWEEPS["rho_quantile"]):
        tu = "P4_3u_default" if q == DEFAULT["rho_quantile"] else "P4_3u_" + tag_of("rho_quantile", q)[5:]
        ts = "P4_3_default" if q == DEFAULT["rho_quantile"] else tag_of("rho_quantile", q)
        if not ((RESULTS_DIR / f"{tu}.jsonl").exists() and (RESULTS_DIR / f"{ts}.jsonl").exists()):
            continue
        ru, rs = load(tu), load(ts)
        for m in methods:
            a = {r["scene_id"]: r for r in ru if r["config"] == m}
            b = {r["scene_id"]: r for r in rs if r["config"] == m}
            common = sorted(set(a) & set(b))
            if not common:
                continue
            lost = sum(clean_success(a[k]) and not clean_success(b[k]) for k in common)
            gained = sum(clean_success(b[k]) and not clean_success(a[k]) for k in common)
            f = lambda d: (f"{sum(clean_success(d[k]) for k in common)} / {sum(success(d[k]) for k in common)} / "
                           f"{sum(collided(d[k]) for k in common)}")
            L.append(f"| {q} | {m} | {f(a)} | {f(b)} | {lost} / {gained} | {mcnemar_exact(lost, gained):.2f} |")
    conf = {}
    for param in SWEEPS:
        for f in sorted(RESULTS_DIR.glob(f"P4_3t_{param}_*.jsonl")):
            v = f.stem[len(f"P4_3t_{param}_"):]
            conf.setdefault(param, {})[None if v == "none" else float(v)] = load(f.stem)
    for param, runs in conf.items():
        ms = SWEEP_METHODS[param]
        L += ["", f"## Confirmation of {param} on the 120 tuning scenes", "",
              "The values closest to the validation optimum are rerun on the tuning scenes (not used for any other "
              "choice than the closed-loop rho factors); the choice maximizes clean success pooled over validation "
              "and tuning, ties broken by fewer collisions.", "",
              "| value | " + " | ".join(ms) + " | tuning clean | tuning collisions | val + tuning clean | "
              "val + tuning collisions |", "|---|" + "---|" * (len(ms) + 4)]
        score = {}
        for v, rows in sorted(runs.items(), key=lambda kv: (kv[0] is None, kv[0] or 0)):
            vt = "P4_3_default" if v == DEFAULT[param] else tag_of(param, v)
            vrows = [r for r in load(vt) if r["config"] in ms] if (RESULTS_DIR / f"{vt}.jsonl").exists() else []
            rows = [r for r in rows if r["config"] in ms]
            cells = []
            for m in ms:
                rs = [r for r in rows if r["config"] == m]
                cells.append(f"{sum(map(clean_success, rs))} / {sum(map(success, rs))} / {sum(map(collided, rs))}")
            ct, kt = sum(map(clean_success, rows)), sum(map(collided, rows))
            cv, kv = sum(map(clean_success, vrows)), sum(map(collided, vrows))
            if vrows:                                    # eligible only with both scene sets
                score[v] = (ct + cv, -(kt + kv))
            L.append(f"| {'none' if v is None else v} | " + " | ".join(cells) + f" | {ct}/{len(rows)} | {kt} | "
                     + (f"{ct + cv}/{len(rows) + len(vrows)} | {kt + kv} |" if vrows else "- | - |"))
        best[param] = max(score, key=lambda v: score[v])
    L += ["", "## Selection", "", f"Rule: highest pooled clean success, ties broken by fewer collisions; the default "
          f"value is kept unless another value has more than {MARGIN} more clean successes (pooled over the "
          "methods of the sweep).", ""]
    L += [f"- {k}: {'none' if v is None else v}" for k, v in best.items()]
    L += ["", "## Notes", "",
          "- Every run uses rho with the closed-loop factors (`P4_1_forecast_check.md`); the reference sweep "
          "without them (`P4_3u_*`) was stopped after the quantile values. On the validation scenes the factors "
          "change no outcome significantly (table above), but they bring the closed-loop coverage of rho to the "
          "target.",
          "- The rho cap mostly sets how conservative the Kalman configurations are: the OC-WM rho is mostly "
          "below the cap, the Kalman rho of patrol drones and birds is far above it (errors 1-6 m). A larger cap "
          "makes `dca` cleaner at almost no flight-time cost; without a cap the Kalman tubes block the path "
          "(`dca` 10/36 successes). On validation and tuning, clean success is flat from 1.2 to 2.0 m and drops "
          "at 3.0 m (Kalman configurations time out), so 2.0 m sits at the upper end of the plateau.",
          "- The cap was first swept to 0.8 m (the edge of the planned range, best there), then extended to "
          "1.0, 1.2, 1.5, 2.0, 3.0 m and none, with confirmation on the 120 tuning scenes, so that the choice is "
          "not at the edge of the tested range.",
          "- Consequence for the difficulty (P4.5): with these parameters `dca` is clean in about 90 / 92 / 85 % "
          "of the easy / medium / hard tuning scenes, far above the P4.2 targets, which were tuned with the "
          "default cap 0.6 m and the open-loop rho. A probe with the hard level at the object limit (10 moving "
          "objects, 2 pillars, 12 in total) still gives 80 % for `dca`: the targets cannot be restored inside "
          "the training behaviour ranges."]
    write("P4_3_hyperparams.md", L)
    (RESULTS_DIR / "P4_3_choice.json").write_text(json.dumps(best, indent=1))
    return best


def _stats(x):
    x = np.asarray(x, float)
    if not len(x):
        return "- | - | - | - | 0"
    q = np.percentile(x, [50, 95, 99])
    return f"{1000 * q[0]:.1f} | {1000 * q[1]:.1f} | {1000 * q[2]:.1f} | {1000 * x.max():.1f} | {len(x)}"


def timing(tag, N=None, out="P4_4_timing.md"):
    """P4.4: compute times per block on an idle machine (1 process, every problem solved
    `retime` times, median), and the check of the iteration cap N."""
    from scripts.choose_iter_cap import BUDGET, choose, load_calls
    rows = load(tag)
    N = int(N) if N is not None else json.loads((RESULTS_DIR / "P2_1_choice.json").read_text())["N"]
    calls = load_calls(tag)
    capped = all(a[:, 3].max() <= N for a in calls.values())
    n_new = None if capped else choose(tag)[0]
    meta = rows[0]
    L = ["# P4.4 - Compute time", "",
         f"Run `{tag}`: {len({r['scene_id'] for r in rows})} "
         + ("pilot scenes, " if rows[0]["scene_id"].startswith("pilot") else
            "validation scenes (one per type x level cell), ")
         + 
         f"{len({r['config'] for r in rows})} configs, sphere 10 m, chosen parameters (K = {meta.get('K')}), "
         + (f"DCA capped at N = {N} iterations as in the experiments (times measured directly)"
            if capped else "DCA without iteration cap (to measure the time per iteration)")
         + ", one process pinned to one thread on an otherwise idle machine (Ryzen 5 6600H), every CEM / DCA "
         "problem solved 5 times with identical inputs and the median kept. Times in ms; n = number of "
         "calls.", "",
         "Budgets (P2.1 design): a planning call that runs CEM has 2 control cycles, a DCA-only call 1 cycle; "
         f"budget = 0.8 x cycles x 0.25 s = {1000 * BUDGET['dca_only']:.0f} ms (DCA only) and "
         f"{1000 * BUDGET['with_cem']:.0f} ms (with CEM). The CBF filter runs every cycle.", "",
         "## Per block", "", "| config | block | median | P95 | P99 | max | n |", "|---|---|---|---|---|---|---|"]
    for cfg in sorted({k[0] for k in calls}):
        both = np.concatenate([a for k, a in calls.items() if k[0] == cfg])
        cem = calls.get((cfg, "with_cem"))
        it = np.maximum(both[:, 3], 1)
        if cem is not None:
            L.append(f"| {cfg} | CEM (per CEM call) | {_stats(cem[:, 1])} |")
        if capped:
            L.append(f"| {cfg} | DCA, capped at N = {N} (per call) | {_stats(both[:, 2])} |")
        else:
            L.append(f"| {cfg} | DCA, to convergence (per call) | {_stats(both[:, 2])} |")
            L.append(f"| {cfg} | DCA, capped at N = {N}, estimated (per call) | "
                     f"{_stats(np.minimum(N, both[:, 3]) * both[:, 2] / it)} |")
            L.append(f"| {cfg} | DCA, one iteration (call average) | {_stats(both[:, 2] / it)} |")
        L.append(f"| {cfg} | perception and the rest (per call) | {_stats(both[:, 0])} |")
        cbf = [x for r in rows if r["config"] == cfg for x in (r.get("cbf_timing") or [])]
        if cbf:
            L.append(f"| {cfg} | CBF filter (per cycle) | {_stats(cbf)} |")
    L += ["", f"## Whole planning call at N = {N}", "",
          ("T = rest + CEM + DCA, measured." if capped else
           "T = rest + CEM + min(N, iterations) x (time per iteration of that call), estimated."), "",
          "| config | call | median | P95 | P99 | max | n | budget | P99 within budget |",
          "|---|---|---|---|---|---|---|---|---|"]
    ok_all = True
    for (cfg, kind), a in sorted(calls.items()):
        it = np.maximum(a[:, 3], 1)
        T = a[:, 0] + a[:, 1] + np.minimum(N, a[:, 3]) * a[:, 2] / it
        ok = float(np.percentile(T, 99)) <= BUDGET[kind]
        ok_all &= ok
        L.append(f"| {cfg} | {kind.replace('_', ' ')} | {_stats(T)} | {1000 * BUDGET[kind]:.0f} | "
                 f"{'yes' if ok else 'NO'} |")
    L += ["", "## Iteration cap", "",
          f"- N of this run: {N}." + ("" if capped else f" Largest N meeting the budget on this run: {n_new}."),
          f"- Every config and call kind within budget at N = {N}: {'yes' if ok_all else 'NO'}.", ""]
    write(out, L)
    return N, n_new, ok_all


def timing_final(n_final):
    """P4.4 report: the two timing runs (N = 2 from P2.1, N = 1), the quality check of the
    change and the final N (results/P4_4_choice.json)."""
    from uavnav.stats import mcnemar_exact
    n_final = int(n_final)
    L = ["# P4.4 - Compute time and the iteration cap", "",
         "Chosen parameters (P4.3): rho quantile 0.9 with the closed-loop factors, rho cap 2.0 m, K = 16, CEM "
         "every 4 cycles. Rule (P2.1): the largest N such that the P99 of a whole planning call stays within "
         "its budget (0.8 x cycles x 0.25 s: 200 ms DCA only, 400 ms with CEM) for every config and both kinds "
         "of call.", "",
         "## Quality with N = 1 versus N = 2", "",
         "Same scenes, chosen parameters, deterministic. Cells: clean / success / collisions; mean flight time "
         "of the successes; p = exact McNemar test on clean success.", "",
         "| scenes | config | N = 2 | N = 1 | time N = 2 (s) | time N = 1 (s) | lost / gained | p |",
         "|---|---|---|---|---|---|---|---|"]
    for sc, t2, t1 in (("val (36)", "P4_3_rho_cap_2.0", "P4_4_n1_val"), ("tune (120)", "P4_3t_rho_cap_2.0", "P4_4_n1_tune")):
        r2, r1 = load(t2), load(t1)
        for m in ("dca", "dca_wm", "dca_cbf", "dca_wm_cbf"):
            a = {r["scenario"]: r for r in r2 if r["config"] == m}
            b = {r["scenario"]: r for r in r1 if r["config"] == m}
            ks = sorted(set(a) & set(b))
            f = lambda d: (f"{sum(clean_success(d[k]) for k in ks)} / {sum(success(d[k]) for k in ks)} / "
                           f"{sum(collided(d[k]) for k in ks)}")
            ft = lambda d: np.mean([d[k]["flight_time_s"] for k in ks if success(d[k])])
            lost = sum(clean_success(a[k]) and not clean_success(b[k]) for k in ks)
            gained = sum(clean_success(b[k]) and not clean_success(a[k]) for k in ks)
            L.append(f"| {sc} | {m} | {f(a)} | {f(b)} | {ft(a):.2f} | {ft(b):.2f} | {lost} / {gained} | "
                     f"{mcnemar_exact(lost, gained):.2f} |")
    for n, tag, name in ((2, "P4_4_timing", "P4_4_timing_n2.md"), (1, "P4_4_timing_n1", "P4_4_timing_n1.md")):
        timing(tag, n, name)                             # part reports, merged below
        f = REPORTS_DIR / name
        if f.exists():
            body = f.read_text(encoding="utf-8").split("\n", 2)[2]
            f.unlink()
            L += ["", f"## Timing run with N = {n}", ""] + body.replace("\n## ", "\n### ").strip().split("\n")
    L += ["", "## Decision", "", f"- N = {n_final}.",
          "- With N = 2 one cell misses the budget: `dca_wm`, DCA-only calls, P99 218 ms > 200 ms (all others "
          "within). With N = 1 every cell is within budget (DCA-only P99 139-155 ms, with CEM 266-295 ms) and "
          "the outcomes on the validation and tuning scenes do not change significantly (table above).",
          "- One DCA iteration takes most of the time of a call: the first QP is solved cold, the second is warm "
          "started (median per call 16 ms at N = 1, 18 ms at N = 2).",
          "- Measurement fix: with repeated solves (`retime`), the time outside CEM / DCA is now the wall time "
          "minus every repetition; it was the wall time minus (repetitions - 1) x the median, which put the "
          "spread of the repetitions into the rest (P99 up to 74 ms instead of 10 ms). Deterministic results "
          "are unaffected."]
    write("P4_4_timing.md", L)
    (RESULTS_DIR / "P4_4_choice.json").write_text(json.dumps(dict(N=n_final, source="reports/P4_4_timing.md"), indent=1))


def freeze_report():
    """P4.5: frozen parameters, difficulty recheck with them, test-set manifest."""
    from uavnav.metrics import markdown_table
    fz = json.loads((RESULTS_DIR.parent / "data" / "frozen_config.json").read_text(encoding="utf-8"))
    man = json.loads((RESULTS_DIR.parent / "data" / "scenes" / "test" / "MANIFEST.json").read_text(encoding="utf-8"))
    tune, val = load("P4_4_n1_tune"), load("P4_4_n1_val")
    L = ["# P4.5 - Frozen parameters and test set", "",
         "## Frozen parameters (`data/frozen_config.json`)", "",
         "| parameter | value | from |", "|---|---|---|",
         f"| DCA iteration cap N | {fz['N']} | P4.4 |", f"| rho quantile | {fz['rho_quantile']} | P4.3 |",
         f"| closed-loop rho factors | {'yes' if fz['rho_scale'] else 'no'} | P4.3 (`data/calibration/rho_closed_loop.json`) |",
         f"| rho cap | {fz['rho_cap']} m | P4.3 |", f"| horizon K | {fz['K']} | P4.3 |",
         f"| CEM period | {fz['cem_period']} cycles ({fz['cem_cycles']} cycles of latency) | P4.3 / P2.1 |",
         f"| DCA initial penalty tau0 | {fz['planner']['tau0']} | P2.1 |",
         f"| gamma_v | {fz['gamma_v']} | P1 |", f"| main sensor | {fz['main_sensor']} | plan |", "",
         "SHA-256 of the files the runs depend on (OC-WM checkpoint, rho tables, closed-loop factors, test "
         "manifest) are stored in the frozen config.", "",
         "## Difficulty with the frozen parameters", "",
         "`dca` (target of P4.2: easy 70-90 %, medium 30-60 %, hard below 30 % clean success).", "",
         "Tuning scenes (120):", ""] + difficulty_table(tune, "dca") + ["", "Validation scenes (36):", ""]
    L += difficulty_table(val, "dca") + ["", "All four configs (tuning scenes):", "", markdown_table(tune), "",
          "- With the frozen parameters the levels no longer meet the P4.2 targets: `dca` is clean in about 90 % "
          "of the scenes at every level. The targets were tuned with the default rho cap 0.6 m and the open-loop "
          "rho; the tuned cap (2.0 m) and the closed-loop rho make the Kalman baseline much more careful.",
          "- A probe with the hard level at the object limit (10 moving objects, 2 pillars, 12 objects in total) "
          "still gave 80 % for `dca` (`results/superseded/P4_5_probe_hard_n10.jsonl`). Harder scenes would need "
          "faster or more aggressive objects than the OC-WM training data, i.e. retraining, which the plan "
          "rules out without asking.",
          "- The generator stays at version 2. Expect clean-success rates near the ceiling in the main "
          "experiments; differences will show mainly in collisions, flight time, energy and clearance.", "",
          "## Test set", "",
          f"`data/scenes/test/`: {man['n_scenes']} scenes, seeds {man['seeds'][0]}-{man['seeds'][1]} (10 per "
          f"type x level cell), generator version {man['generator_version']}, created {man['created']}; "
          "`MANIFEST.json` holds the SHA-256 of every scene file, checked by `scripts/run_p5.py` before any run."]
    write("P4_5_freeze.md", L)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "sweep":
        print(sweep())
    elif cmd == "gallery":
        gallery()
    elif cmd == "difficulty":
        difficulty(sys.argv[2:])
    elif cmd == "freeze":
        freeze_report()
    elif cmd == "timing_final":
        timing_final(sys.argv[2])
    elif cmd == "timing":
        print(timing(*sys.argv[2:5]))
    elif cmd == "forecast":
        forecast(*sys.argv[2:4])
    else:
        raise SystemExit(f"unknown command {cmd}")
