"""Step P8: braking CBF fed with the planner's obstacle forecast (PLAN.md, P8).

  python scripts/run_p8.py --part val        # hard_val grid, then results/P8_cbf_choice.json
  python scripts/run_p8.py --part test       # hard_test2, sphere 10 m (run once)
  python scripts/run_p8.py --part test_v1    # hard_test2, sphere 10 m, released model (secondary)
  python scripts/run_p8.py --part test_fan   # hard_test2, fan 10 m (only if the sphere result allows it)

Planner as the primary configuration of P7 (model set v2, rho cap 2.0 m, frozen settings).
Grid on hard_val (sphere 10 m): dca_wm_fcbf with a_b in A_BRAKES x look-ahead in LOOKAHEADS,
dca_wm_bcbf with a_b in A_BRAKES (a_b 2 and 3 reuse results/P7_cbf_2/3.jsonl, same settings).
Rule, written before the runs: fewest collisions, then most clean runs, for each method.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_experiment import run  # noqa: E402
from scripts.run_p7 import check_manifest, options  # noqa: E402
from uavnav.metrics import clean_success, collided  # noqa: E402
from uavnav.paths import RESULTS_DIR, SCENES_DIR  # noqa: E402

CAP = 2.0
A_BRAKES = (2.0, 3.0, 4.0)
LOOKAHEADS = (0.0, 0.5, 1.0)
SPHERE = ["dca", "dca_wm", "dca_ideal", "dca_wm_bcbf", "dca_wm_fcbf", "dca_ideal_bcbf", "dca_ideal_fcbf"]
V1 = ["dca", "dca_wm", "dca_wm_bcbf", "dca_wm_fcbf"]
FAN = ["dca", "dca_wm", "dca_ideal", "dca_wm_bcbf", "dca_wm_fcbf", "dca_ideal_bcbf", "dca_ideal_fcbf"]
CHOICE = RESULTS_DIR / "P8_cbf_choice.json"


def load(tag, config):
    f = RESULTS_DIR / f"{tag}.jsonl"
    return [r for r in map(json.loads, f.read_text(encoding="utf-8").splitlines()) if r["config"] == config]


def score(rows):
    return dict(collisions=sum(map(collided, rows)), clean=sum(map(clean_success, rows)), n=len(rows))


def fcbf_tag(ab, la):
    return f"P8_val_fcbf_a{ab:g}_l{la:g}"


def bcbf_tag(ab):
    return f"P7_cbf_{ab:g}" if ab in (2.0, 3.0) else f"P8_val_bcbf_a{ab:g}"


def choose():
    best = lambda tab: min(tab, key=lambda k: (tab[k]["collisions"], -tab[k]["clean"]))
    fc = {f"{ab:g}/{la:g}": score(load(fcbf_tag(ab, la), "dca_wm_fcbf")) for ab in A_BRAKES for la in LOOKAHEADS}
    bc = {f"{ab:g}": score(load(bcbf_tag(ab), "dca_wm_bcbf")) for ab in A_BRAKES}
    kf, kb = best(fc), best(bc)
    out = dict(rule="fewest collisions, then most clean (hard_val, sphere 10 m, model set v2, cap 2.0)",
               fcbf=dict(table=fc, a_brake=float(kf.split("/")[0]), lookahead=float(kf.split("/")[1])),
               bcbf=dict(table=bc, a_brake=float(kb)))
    CHOICE.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return out


def per_method(ch):
    """CBF options of each method (forecast and constant-velocity CBF have their own a_b)."""
    return {"dca_wm_fcbf": dict(cbf_a_brake=ch["fcbf"]["a_brake"], cbf_lookahead=ch["fcbf"]["lookahead"]),
            "dca_ideal_fcbf": dict(cbf_a_brake=ch["fcbf"]["a_brake"], cbf_lookahead=ch["fcbf"]["lookahead"]),
            "dca_wm_bcbf": dict(cbf_a_brake=ch["bcbf"]["a_brake"]),
            "dca_ideal_bcbf": dict(cbf_a_brake=ch["bcbf"]["a_brake"])}


def run_methods(tag, scenes, methods, sensor, workers, ch, **kw):
    """One results file; methods with different CBF options are run in groups."""
    groups = {}
    for m in methods:
        groups.setdefault(json.dumps(per_method(ch).get(m, {}), sort_keys=True), []).append(m)
    for opt, ms in groups.items():
        run(tag, scenes, ms, [sensor], workers=workers, rho_scale=True, **json.loads(opt), **kw, **options(CAP))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["val", "test", "test_v1", "test_fan"])
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    val = str(SCENES_DIR / "hard_val")
    if a.part == "val":
        for ab in A_BRAKES:
            for la in LOOKAHEADS:
                run(fcbf_tag(ab, la), val, ["dca_wm_fcbf"], ["sphere10"], workers=a.workers, rho_scale=True,
                    model_set="v2", cbf_a_brake=ab, cbf_lookahead=la, **options(CAP))
            if bcbf_tag(ab).startswith("P8"):
                run(bcbf_tag(ab), val, ["dca_wm_bcbf"], ["sphere10"], workers=a.workers, rho_scale=True,
                    model_set="v2", cbf_a_brake=ab, **options(CAP))
        choose()
        return
    ch = json.loads(CHOICE.read_text(encoding="utf-8"))
    test = SCENES_DIR / "hard_test2"
    check_manifest(test)
    if a.part == "test":
        run_methods("P8_TEST_sphere", str(test), SPHERE, "sphere10", a.workers, ch, model_set="v2",
                    log_forecast=True)
    elif a.part == "test_v1":
        run_methods("P8_TEST_sphere_v1", str(test), V1, "sphere10", a.workers, ch)
    else:
        run_methods("P8_TEST_fan", str(test), FAN, "fan10", a.workers, ch, model_set="v2")


if __name__ == "__main__":
    main()
