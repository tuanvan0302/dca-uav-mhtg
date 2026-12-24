"""Step P6: pick the case studies from the test results and export their traces.

  python scripts/select_cases.py            # write results/P6_cases.json
  python scripts/select_cases.py --export   # ... and export the traces (data/traces/*.mat)
Cases (PLAN P6), each a scene where the forecast / memory / filter makes the difference:
  bird_behind    a bird (territorial) hits the Kalman configuration, preferably from behind or
                 the side; the OC-WM configuration flies clean
  out_of_view    without memory the UAV hits an object that is not visible at contact; with the
                 OC-WM memory it succeeds (TN3, fan 10 m or sphere 10 m)
  memory_failure the OC-WM memory fails where the constant-velocity memory succeeds (TN3, fan)
  patrol_dive    a patrol drone hits the Kalman configuration (or, if none does, `dca` loses its
                 safety margin in a patrol scene); the OC-WM one flies clean
  cbf_fix        `dca` collides, `dca_cbf` flies clean: the filter corrects the command
No test scene has a collision with an object hidden behind a pillar, so that case of the plan
is covered by `out_of_view` (an object hidden from the sensor).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uavnav.metrics import clean_success, collided, success  # noqa: E402
from uavnav.paths import DATA_DIR, RESULTS_DIR  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def load(tag):
    f = RESULTS_DIR / f"{tag}.jsonl"
    return [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines()] if f.exists() else []


def index(rows):
    return {(r["scene_id"], r["config"], r["sensor"]): r for r in rows}


def contact_cases(ix, bad, good, sensor, kind, bearings=("behind", "side", "front")):
    """Scenes where `bad` collides with an object of `kind` and `good` flies clean."""
    out = []
    for (sid, cfg, sen), r in ix.items():
        if cfg != bad or sen != sensor or not collided(r) or not r.get("contact"):
            continue
        c = r["contact"]
        g = ix.get((sid, good, sensor))
        if c["kind"] == kind and c["bearing"] in bearings and g is not None and clean_success(g):
            out.append((bearings.index(c["bearing"]), -g["min_clearance"], sid, c))
    return sorted(out, key=lambda x: (x[0], x[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="store_true")
    a = ap.parse_args()
    tn1, tn2, tn3 = load("P5_TN1"), load("P5_TN2"), load("P5_TN3")
    ix = index(tn1 + tn2 + tn3)
    cases = []

    def add(name, title, question, sid, methods, sensor, why):
        cases.append(dict(case=name, scene=sid.split(":", 1)[1], scene_id=sid, methods=methods, sensor=sensor,
                          title=title, question=question, why=why,
                          outcomes={m: dict(reached=ix[(sid, m, sensor)]["reached"],
                                            min_clearance=ix[(sid, m, sensor)]["min_clearance"])
                                    for m in methods if (sid, m, sensor) in ix}))

    for bad, good, ref in (("dca_cbf", "dca_wm_cbf", "dca_ideal_cbf"), ("dca", "dca_wm", "dca_ideal")):
        c = contact_cases(ix, bad, good, "sphere10", "territorial")
        if c:
            add("bird_behind", "Bird dashing at the UAV", "Does the learned forecast see the dash coming?",
                c[0][2], [bad, good, ref], "sphere10", f"{bad} hit a bird ({c[0][3]['bearing']}); {good} clean")
            break
    for sen in ("fan10", "sphere10"):
        hits = []
        for (sid, cfg, s), r in ix.items():
            if cfg == "dca_wm_cbf_nomem" and s == sen and collided(r) and r.get("contact") \
                    and r["contact"]["visible"] is False:
                g = ix.get((sid, "dca_wm_cbf", sen))
                if g is not None and success(g):
                    hits.append((-(g["min_clearance"] or 0), sid, r["contact"]))
        if hits:
            hits.sort(key=lambda x: x[0])
            add("out_of_view", "Bird out of the sensor's view", "Does the memory of hidden objects help?",
                hits[0][1], ["dca_wm_cbf_nomem", "dca_wm_cbf_cvmem", "dca_wm_cbf"], sen,
                f"without memory: contact with a hidden {hits[0][2]['kind']}; with OC-WM memory: success")
            break
    for sen in ("fan10", "fan5"):
        hits = sorted((r["min_clearance"], sid) for (sid, cfg, s), r in ix.items()
                      if cfg == "dca_wm_cbf" and s == sen and collided(r)
                      and (sid, "dca_wm_cbf_cvmem", sen) in ix and clean_success(ix[(sid, "dca_wm_cbf_cvmem", sen)]))
        if hits:
            add("memory_failure", "Where the learned memory fails", "Which memory keeps track of a bird behind?",
                hits[0][1], ["dca_wm_cbf", "dca_wm_cbf_cvmem", "dca_cbf"], sen,
                "OC-WM memory collides, constant-velocity memory clean")
            break
    found = False
    for bad, good, ref in (("dca_cbf", "dca_wm_cbf", "dca_ideal_cbf"), ("dca", "dca_wm", "dca_ideal")):
        c = contact_cases(ix, bad, good, "sphere10", "patrol")
        if c:
            add("patrol_dive", "Patrol drone crossing the path", "Does the learned forecast anticipate the patrol?",
                c[0][2], [bad, good, ref], "sphere10", f"{bad} hit a patrol drone; {good} clean")
            found = True
            break
    if not found:                                # no collision: the patrol drone takes the margin
        hits = sorted((r["min_clearance"], sid, r["min_clear_kind"]) for (sid, cfg, s), r in ix.items()
                      if cfg == "dca" and s == "sphere10" and not clean_success(r)
                      and r["scenario"].startswith("patrol") and (sid, "dca_wm", "sphere10") in ix
                      and clean_success(ix[(sid, "dca_wm", "sphere10")]))
        if hits:
            add("patrol_dive", "Patrol drones around the path", "Does the learned forecast anticipate the patrol?",
                hits[0][1], ["dca", "dca_wm", "dca_ideal"], "sphere10",
                f"patrol scene: dca loses its margin ({hits[0][0]:.2f} m to a {hits[0][2]}) while avoiding the "
                f"patrol drones (no patrol collision in the test set); dca_wm clean")
    best = None
    for (sid, cfg, sen), r in ix.items():
        if cfg == "dca" and sen == "sphere10" and collided(r):
            g = ix.get((sid, "dca_cbf", "sphere10"))
            if g is not None and clean_success(g) and (best is None or g["cbf_mean_mod"] > best[0]):
                best = (g["cbf_mean_mod"], sid)
    if best:
        add("cbf_fix", "Safety filter correcting the command", "What does the CBF filter change?", best[1],
            ["dca", "dca_cbf"], "sphere10", "dca collides, dca_cbf clean (largest mean CBF modification)")
    out = RESULTS_DIR / "P6_cases.json"
    out.write_text(json.dumps(cases, indent=1), encoding="utf-8")
    print(f"{len(cases)} cases -> {out}")
    for c in cases:
        print(f"  {c['case']:14s} {c['scene_id']}  {c['sensor']}  {c['why']}")
    if a.export:
        py = sys.executable
        for c in cases:
            name = f"{c['case']}_{Path(c['scene']).stem}"
            subprocess.run([py, "-W", "ignore", str(ROOT / "scripts" / "export_traces.py"), "--scene", c["scene"],
                            "--methods", ",".join(c["methods"]), "--sensor", c["sensor"], "--title", c["title"],
                            "--question", c["question"], "--config", str(DATA_DIR / "frozen_config.json"),
                            "--out", str(DATA_DIR / "traces" / f"{name}.mat")], check=True)


if __name__ == "__main__":
    main()
