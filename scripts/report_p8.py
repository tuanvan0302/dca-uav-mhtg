"""Step P8: report of the forecast braking CBF.

  python scripts/report_p8.py            -> reports/P8_forecast_cbf.md
Reads results/P8_cbf_choice.json, P8_TEST_sphere.jsonl, P8_TEST_sphere_v1.jsonl, P8_TEST_fan.jsonl
(missing files are skipped). Registered comparisons (PLAN.md, P8): (a) dca_wm_fcbf vs dca_wm_bcbf,
(b) dca_wm_fcbf vs dca_wm; main metric no collision, secondary clean; reference dca_ideal_fcbf.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.report_p7 import cbf_line, load, load_json, outcome_table, paired_lines, pick, time_line  # noqa: E402
from uavnav.configs import METHODS  # noqa: E402
from uavnav.metrics import collided  # noqa: E402
from uavnav.paths import REPORTS_DIR, RESULTS_DIR  # noqa: E402

FINDINGS = [         # written after the single test run
    "1. **No: feeding the braking CBF with the forecast does not solve dashing birds or turning drones.** "
    "Registered comparison (a), `dca_wm_fcbf` vs `dca_wm_bcbf`: no collision -2.5 pp [-9.2, +4.2] (p = 0.63), "
    "clean -8.3 pp [-14.2, -2.5] (p = 0.013). Comparison (b), vs `dca_wm` without a filter: no collision "
    "+4.2 pp (p = 0.42), clean -7.5 pp (p = 0.11). The forecast CBF flies 6.5 % slower than the "
    "constant-velocity CBF and 10 % slower than no filter. As registered, the fan sensor was not run.",
    "2. **It is not a matter of forecast quality.** With the ideal forecast the same filter is worse than the "
    "constant-velocity CBF (no collision -12.5 pp [-20.0, -5.0], p = 0.003) and costs the ideal planner 29 % "
    "of its clean runs (95 -> 67 of 120, p = 6e-8). Collisions with territorial birds from behind go "
    "from 11 (`dca_ideal`) and 16 (`dca_ideal_bcbf`) to 28 (`dca_ideal_fcbf`). Braking for a dash that the "
    "forecast expects slows the UAV down in the tunnel (+15 % to +26 % flight time), and a slow UAV is caught "
    "from behind: the same mechanism as the P5 filter in P7.2. A one-step safety filter can only brake or push "
    "the UAV aside; it cannot plan to stay out of the bird's reach, which is the planner's job.",
    "3. **The first design was worse still and was dropped on `hard_val`** (section below): with the "
    "forecast replacing the measured velocity, the filter was blind to dashes that had already started, "
    "because the OC-WM forecast missed the dash while the measurement saw it.",
    "4. **Turning patrol drones are already handled by the planner.** In patrol tunnels `dca_wm` has 0 "
    "collisions and 25 of 30 clean runs (`dca` 10, p = 6e-5); a filter adds nothing there (24 and 21 clean).",
    "5. **The P7 result on fresh scenes.** `dca_wm` vs `dca` on `hard_test2`: clean +8.3 pp (p = 0.15) "
    "overall, +50 pp in patrol tunnels (p = 6e-5), and again worse in mixed tunnels (9 vs 16 clean of 30, "
    "p = 0.12). With the released model v1 and its own rho tables for both: clean 57 -> 77 of 120 "
    "(+16.7 pp [+7.5, +25.8], p = 0.0008), collisions 25 -> 18 (p = 0.25).",
    "6. **The constant-velocity CBF re-chosen at a_b = 4 m/s^2** (P7 picked 3 on a grid that stopped at 3) "
    "is the most useful filter tested: on `hard_val` it halves the collisions of `dca_wm` (12 -> 6, clean 37 "
    "-> 37); on the test, collisions 29 -> 21 (no collision +6.7 pp, p = 0.13, not registered) with no loss "
    "of clean runs. Collisions in bird and mixed tunnels: 29 (`dca_wm`), 20 (`dca_wm_bcbf`), 24 "
    "(`dca_wm_fcbf`).",
]

def load_tag_cfg(tag, config):
    return [r for r in load(tag) if r["config"] == config]


NO_COLL = dict(metric=lambda r: not collided(r), what="no collision")


def contact_table(rows, configs):
    """Collisions by obstacle kind and bearing."""
    kinds = sorted({(r["contact"]["kind"], r["contact"]["bearing"]) for r in rows
                    if r["config"] in configs and r.get("contact")})
    out = ["| contact | " + " | ".join(f"`{c}`" for c in configs) + " |", "|---" * (len(configs) + 1) + "|"]
    for k, b in kinds:
        out.append(f"| {k}, {b} | " + " | ".join(
            str(sum(1 for r in pick(rows, c).values() if r.get("contact") and
                    (r["contact"]["kind"], r["contact"]["bearing"]) == (k, b))) for c in configs) + " |")
    return out


def section(rows, title, configs, comparisons):
    cfgs = [c for c in configs if pick(rows, c)]
    L = [f"## {title}", ""] + outcome_table(rows, cfgs) + [""]
    L += ["Collisions by obstacle kind and bearing:", ""] + contact_table(rows, cfgs) + [""]
    for a, b in comparisons:
        if pick(rows, a) and pick(rows, b):
            L += paired_lines(rows, rows, a, b, **NO_COLL)
            L += paired_lines(rows, rows, a, b)
    for a, b in comparisons:
        if pick(rows, a) and pick(rows, b):
            L.append(time_line(rows, rows, a, b))
    for c in cfgs:
        if METHODS[c].use_cbf:
            L.append(cbf_line(rows, c))
    return L + [""]


def main():
    L = ["# P8 - Braking CBF fed with the world-model forecast", "",
         "Question: does the braking CBF of P7.5 handle dashing birds and turning patrol drones when the obstacle "
         "velocity comes from the planner's forecast (`dca_wm_fcbf`, OC-WM; `dca_ideal_fcbf`, ideal forecast) "
         "instead of constant velocity (`*_bcbf`)? Design registered in PLAN.md (P8) before the runs. Test set "
         "`data/scenes/hard_test2` (120 scenes, seeds 2000-2014, checked against `MANIFEST.json`), run once. "
         "Planner: primary configuration of P7 (model set v2, rho cap 2.0 m). Cells: clean / collisions / runs.", ""]
    if FINDINGS:
        L += ["## Findings", ""] + FINDINGS + [""]
    ch = load_json("P8_cbf_choice.json")
    if ch:
        L += ["## Choices on `hard_val` (64 scenes, sphere 10 m)", "", f"Rule: {ch['rule']}.", "",
              "| `dca_wm_fcbf`: a_b (m/s^2) / look-ahead (s) | collisions | clean |", "|---|---|---|"]
        L += [f"| {k} | {v['collisions']} | {v['clean']} |" for k, v in ch["fcbf"]["table"].items()]
        L += ["", "| `dca_wm_bcbf`: a_b (m/s^2) | collisions | clean |", "|---|---|---|"]
        L += [f"| {k} | {v['collisions']} | {v['clean']} |" for k, v in ch["bcbf"]["table"].items()]
        L += ["", f"Chosen: forecast CBF a_b = {ch['fcbf']['a_brake']:g} m/s^2, look-ahead "
                  f"{ch['fcbf']['lookahead']:g} s; constant-velocity CBF a_b = {ch['bcbf']['a_brake']:g} m/s^2.", ""]
    d1 = RESULTS_DIR / "superseded" / "P8_design1" / "P8_cbf_choice_design1.json"
    if d1.exists():
        t1 = json.loads(d1.read_text(encoding="utf-8"))["fcbf"]["table"]
        L += ["## Design 1, dropped on `hard_val`: the forecast replacing the measured velocity", "",
              "First design: the forecast row replaced the constant-velocity row. Same grid and rule:", "",
              "| a_b / look-ahead | collisions | clean |", "|---|---|---|"]
        L += [f"| {k} | {v['collisions']} | {v['clean']} |" for k, v in t1.items()]
        L += ["", "Every setting had more collisions than `dca_wm` without a filter (12 / 37 clean) and than "
                  "`dca_wm_bcbf` at a_b 4 (6 / 37), almost all of them birds from behind. Measured on "
                  "`tunnel_birds_base_0000102`: once the bird dashes (true speed 1.4-2.0 m/s) the measured velocity "
                  "follows it (1.9-2.5 m/s) while the OC-WM forecast stays at 0.5-0.7 m/s, so the filter is blind "
                  "to a dash that has already started. Design 2 (the one tested) keeps the measured row and adds "
                  "the forecast row. Results of design 1: `results/superseded/P8_design1/`.", ""]
    diag = load("P8_val_diag") + load("P8_val_diag_v1")
    if diag:
        ref = {"dca_wm (v2)": load_tag_cfg("P7_cap_2", "dca_wm"), "dca_ideal": load_tag_cfg("P7_val_ideal", "dca_ideal")}
        ref.update({"dca_wm_bcbf a_b 4 (v2)": load_tag_cfg("P8_val_bcbf_a4", "dca_wm_bcbf"),
                    f"dca_wm_fcbf {ch['fcbf']['a_brake']:g}/{ch['fcbf']['lookahead']:g} (v2)":
                        load_tag_cfg(f"P8_val_fcbf_a{ch['fcbf']['a_brake']:g}_l{ch['fcbf']['lookahead']:g}", "dca_wm_fcbf"),
                    "dca_ideal_bcbf": load_tag_cfg("P8_val_diag", "dca_ideal_bcbf"),
                    "dca_ideal_fcbf": load_tag_cfg("P8_val_diag", "dca_ideal_fcbf"),
                    "dca_wm (v1)": load_tag_cfg("P8_val_diag_v1", "dca_wm"),
                    "dca_wm_bcbf (v1)": load_tag_cfg("P8_val_diag_v1", "dca_wm_bcbf"),
                    "dca_wm_fcbf (v1)": load_tag_cfg("P8_val_diag_v1", "dca_wm_fcbf")})
        rows = [dict(r, config=k) for k, rs in ref.items() for r in rs]
        L += ["## Diagnostics on `hard_val` (not used for any choice)", "",
              "Chosen CBF settings; the ideal forecast and the released model v1 show whether the forecast "
              "quality or the idea limits the forecast CBF.", ""]
        L += outcome_table(rows, [k for k in ref if ref[k]]) + [""]
    comps = [("dca_wm_bcbf", "dca_wm_fcbf"), ("dca_wm", "dca_wm_fcbf"), ("dca_ideal_bcbf", "dca_ideal_fcbf"),
             ("dca_ideal", "dca_ideal_fcbf"), ("dca", "dca_wm")]
    order = ["dca", "dca_wm", "dca_wm_bcbf", "dca_wm_fcbf", "dca_ideal", "dca_ideal_bcbf", "dca_ideal_fcbf"]
    sp = load("P8_TEST_sphere")
    if sp:
        L += section(sp, "Sphere 10 m (primary)", order, comps)
    v1 = load("P8_TEST_sphere_v1")
    if v1:
        L += section(v1, "Sphere 10 m, released world model v1 (secondary)", order,
                     [("dca_wm_bcbf", "dca_wm_fcbf"), ("dca_wm", "dca_wm_fcbf"), ("dca", "dca_wm")])
    fan = load("P8_TEST_fan")
    if fan:
        L += section(fan, "Fan 10 m", order, comps)
    out = REPORTS_DIR / "P8_forecast_cbf.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
