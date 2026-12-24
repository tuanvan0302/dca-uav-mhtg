"""Step P6: report of the case studies (traces from scripts/select_cases.py --export).

  python scripts/report_p6.py            # reports/P6_demo.md
  python scripts/report_p6.py --stills   # ... and render one still per case with MATLAB first
The still is taken at the first contact of the first method of the case (else at its smallest
sampled clearance).
Videos: reports/videos/<case>_<scene>.mp4 (render/render_demo.m).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uavnav.configs import METHODS  # noqa: E402
from uavnav.paths import DATA_DIR, REPORTS_DIR, RESULTS_DIR  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MATLAB = r"C:\Program Files\MATLAB\R2026b\bin\matlab.exe"

# What each case shows, checked on the traces (see the analysis lines of each case).
NOTES = {
    "bird_behind": "Sphere 10 m sensor, no filter. `dca` (Kalman forecasts) is hit by a bird coming from "
                   "behind; `dca_wm` keeps 0.66 m. The ideal-forecast reference does not reach the goal in "
                   "time in this scene (its only timeout in TN1).",
    "out_of_view": "Fan 10 m sensor: the bird is out of the field of view at contact. Without memory the UAV "
                   "is hit; with either memory (OC-WM or constant velocity) it keeps more than 1.4 m.",
    "memory_failure": "Fan 10 m sensor, a failure of the learned memory. The bird is hidden behind the UAV and "
                      "dashes at it; the OC-WM memory error of its position grows from 0.05 m to 2.7 m in about "
                      "2 s, so neither DCA nor the CBF filter reacts, and the bird hits the UAV at t = 9.25 s. "
                      "With the constant-velocity memory the UAV takes another route and the bird never comes "
                      "closer than 3.8 m: the case shows how the learned memory fails, not that the "
                      "constant-velocity memory would have tracked the dash. Over the 120 test scenes the "
                      "constant-velocity memory has 0 collisions with this sensor and the OC-WM memory 5.",
    "patrol_dive": "Patrol drones oscillate across the path. There is no patrol collision in the test set; in "
                   "this scene `dca` dodges the drones with Kalman forecasts and ends up 0.07 m from a pillar, "
                   "`dca_wm` keeps the margin.",
    "cbf_fix": "`dca` alone touches a pillar (-0.24 m); with the CBF filter the UAV keeps 1.04 m in the same "
               "scene.",
}


def case_name(c):
    return f"{c['case']}_{Path(c['scene']).stem}"


def p5_rows():
    rows = []
    for tag in ("P5_TN1", "P5_TN2", "P5_TN3"):
        f = RESULTS_DIR / f"{tag}.jsonl"
        rows += [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines()]
    return {(r["scene_id"], r["config"], r["sensor"]): r for r in rows}


def key_time(c, ix):
    """Time of the still: first contact of the first method (end of the contact step, from the P5
    result), else the moment of its smallest sampled clearance (trace)."""
    r = ix.get((c["scene_id"], c["methods"][0], c["sensor"]))
    if r is not None and r.get("contact"):
        return round(float(r["contact"]["t"]), 1)
    S = loadmat(DATA_DIR / "traces" / f"{case_name(c)}.mat", squeeze_me=True, struct_as_record=False)
    run = np.atleast_1d(S["runs"])[0]
    clear = np.asarray(run.clear, float)
    t = np.asarray(run.t, float)[:len(clear)]
    return round(float(t[int(np.argmin(clear))]), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stills", action="store_true")
    a = ap.parse_args()
    cases = json.loads((RESULTS_DIR / "P6_cases.json").read_text(encoding="utf-8"))
    ix = p5_rows()
    if a.stills:
        for c in cases:
            name = case_name(c)
            subprocess.run([MATLAB, "-batch", f"render_demo({{'{name}'}}, {key_time(c, ix)})"],
                           cwd=ROOT / "render", check=True)
    L = ["# P6 - Case studies and videos", "",
         "Scenes from the test set, chosen automatically from the P5 results (`scripts/select_cases.py`, "
         "`results/P6_cases.json`), re-run with the frozen parameters and full logging "
         "(`scripts/export_traces.py`, `data/traces/*.mat`); every re-run reproduces the P5 outcome exactly. "
         "Rendered with MATLAB (`render/render_demo.m`): one 3D tile per method on the same simulation clock, "
         "and the true clearance over time. Still = the first contact of the first method (else its smallest sampled clearance). "
         "The clearance curve and the on-screen value are sampled every 0.25 s; a contact can happen between two "
         "samples (the minimum over the swept segment), so a colliding run can show a small positive sampled "
         "clearance. The tables give the true minimum over the segments (negative = collision).", "",
         "The plan listed four situations: a bird dashing from behind, an object hidden behind a pillar, a "
         "patrol drone diving at the path, the CBF correcting the command. The test set has no collision with "
         "an object hidden behind a pillar and no collision with a patrol drone, so those two are replaced by "
         "an object out of the sensor's view and a patrol scene where the Kalman forecast costs the margin; a "
         "failure case of the learned memory is added.", ""]
    for c in cases:
        name = case_name(c)
        tk = key_time(c, ix)
        tr = json.loads((DATA_DIR / "traces" / f"{name}.json").read_text(encoding="utf-8"))
        L += [f"## {c['title']} (`{c['case']}`)", "",
              f"Scene `{Path(c['scene']).name}`, sensor {c['sensor']}. Question: {c['question']}", "",
              "| config | label | reached | min clearance m | flight time s |", "|---|---|---|---|---|"]
        for m in c["methods"]:
            o = tr["outcomes"][m]
            L.append(f"| `{m}` | {METHODS[m].label} | {o['reached']} | {o['min_clearance']} | {o['flight_time_s']} |")
        still = f"figures/{name}_t{tk:.1f}.png"
        L += ["", NOTES.get(c["case"], c["why"]), "", f"Video: `reports/videos/{name}.mp4`", ""]
        if (REPORTS_DIR / still).exists():
            L += [f"![{c['case']} at t = {tk:.1f} s]({still})", ""]
    (REPORTS_DIR / "P6_demo.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("-> reports/P6_demo.md")


if __name__ == "__main__":
    main()
