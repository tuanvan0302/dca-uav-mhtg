"""Step P7.4: experiments on the hard scenes (uavnav.scenes.hard) with the second world model.

  python scripts/run_p7.py --part fit        # closed-loop rho factors of model set v2 (hard_tune)
  python scripts/run_p7.py --part cap        # rho cap on hard_val: 1.0 / 2.0 / 3.0, dca and dca_wm
  python scripts/run_p7.py --part cbf        # braking-CBF deceleration on hard_val: 1 / 2 / 3 m/s^2
  python scripts/run_p7.py --part test       # hard_test, sphere 10 m (run once)
  python scripts/run_p7.py --part test_cap1  # hard_test, dca and dca_wm at cap 1.0 (secondary sensitivity)
  python scripts/run_p7.py --part test_v1_dca  # hard_test, dca with the released rho tables (post-hoc)
  python scripts/run_p7.py --part test_fan   # hard_test, fan 10 m (run once)
  python scripts/run_p7.py --part test_fan_cap1  # hard_test, fan, dca and dca_wm at cap 1.0 (secondary)

Planner settings are the frozen ones (data/frozen_config.json: N, K, CEM period, gamma_v,
seed, rho quantile) except the rho cap, re-checked on hard_val with the same rule as P4.3
(results/P7_cap_choice.json), and the deceleration a_b of the braking CBF (step P7.5), chosen
on hard_val with the rule written before the runs: fewest pooled collisions of dca_bcbf and
dca_wm_bcbf, then most clean runs (results/P7_cbf_choice.json). The P5 filter (barrier on
the squared distance) is not run on the test: it fails in tunnels for a reason found on the
probe scenes (reports/P7_2_hard_probe.md). Every method uses model set v2 (world model v2 and the rho
tables of BOTH forecasters calibrated on the version-2 calibration set), except
`dca_wm` / `dca_wm_bcbf` with the released model (tag suffix _v1), to show what the retraining changes.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_experiment import run  # noqa: E402
from uavnav.metrics import clean_success, collided  # noqa: E402
from uavnav.paths import DATA_DIR, RESULTS_DIR, SCENES_DIR  # noqa: E402
from uavnav.scenes.io import scene_hash  # noqa: E402

FROZEN = DATA_DIR / "frozen_config.json"
CAPS = (1.0, 2.0, 3.0)
A_BRAKES = (1.0, 2.0, 3.0)
SPHERE_METHODS = ["dca", "dca_wm", "dca_ideal", "dca_bcbf", "dca_wm_bcbf", "dca_ideal_bcbf"]
FAN_METHODS = ["dca", "dca_wm", "dca_ideal", "dca_bcbf", "dca_wm_bcbf", "dca_ideal_bcbf", "dca_wm_bcbf_cvmem"]


def options(cap=None):
    fz = json.loads(FROZEN.read_text(encoding="utf-8"))
    return dict(dca_iters=fz["N"], rho_quantile=fz["rho_quantile"], rho_cap=fz["rho_cap"] if cap is None else cap,
                K=fz["K"], cem_period=fz["cem_period"], gamma_v=fz["gamma_v"], seed=fz["seed"])


def check_manifest(d):
    man = json.loads((d / "MANIFEST.json").read_text(encoding="utf-8"))
    files = sorted(f.name for f in d.glob("*.json") if f.name != "MANIFEST.json")
    if files != sorted(man["sha256"]) or any(scene_hash(d / f) != man["sha256"][f] for f in files):
        raise SystemExit(f"{d} differs from its MANIFEST.json")
    print(f"{d.name}: {len(files)} scenes match MANIFEST.json", flush=True)


def load(tag):
    f = RESULTS_DIR / f"{tag}.jsonl"
    return [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()] if f.exists() else []


def choose_cap():
    """P4.3 rule: largest pooled clean count over dca and dca_wm, then fewest collisions."""
    rows = []
    for c in CAPS:
        R = load(f"P7_cap_{c:g}")
        rows.append((sum(map(clean_success, R)), -sum(map(collided, R)), c, len(R)))
    best = max(rows)
    out = dict(rule="max pooled clean (dca + dca_wm, hard_val, sphere 10 m), then fewest collisions",
               table={f"{c:g}": dict(clean=cl, collisions=-co, n=n) for cl, co, c, n in rows}, rho_cap=best[2])
    (RESULTS_DIR / "P7_cap_choice.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(out, flush=True)
    return best[2]


def choose_a_brake():
    """Fewest pooled collisions (dca_bcbf + dca_wm_bcbf, hard_val, sphere 10 m), then most clean."""
    rows = []
    for a in A_BRAKES:
        R = load(f"P7_cbf_{a:g}")
        rows.append((-sum(map(collided, R)), sum(map(clean_success, R)), a, len(R)))
    best = max(rows)
    out = dict(rule="fewest pooled collisions (dca_bcbf + dca_wm_bcbf, hard_val, sphere 10 m), then most clean",
               table={f"{a:g}": dict(collisions=-co, clean=cl, n=n) for co, cl, a, n in rows}, a_brake=best[2])
    (RESULTS_DIR / "P7_cbf_choice.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(out, flush=True)
    return best[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["fit", "cap", "cbf", "test", "test_cap1", "test_v1_dca", "test_fan", "test_fan_cap1"])
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    if a.part == "fit":
        import subprocess
        subprocess.run([sys.executable, str(Path(__file__).parent / "fit_rho_closed_loop.py"), "--model-set", "v2",
                        "--scenes", str(SCENES_DIR / "hard_tune"), "--run", "--workers", str(a.workers)], check=True)
        return
    if a.part == "cap":
        for c in CAPS:
            run(f"P7_cap_{c:g}", str(SCENES_DIR / "hard_val"), ["dca", "dca_wm"], ["sphere10"], workers=a.workers,
                rho_scale=True, model_set="v2", **options(c))
        choose_cap()
        return
    cap = json.loads((RESULTS_DIR / "P7_cap_choice.json").read_text(encoding="utf-8"))["rho_cap"]
    if a.part == "cbf":
        for ab in A_BRAKES:
            run(f"P7_cbf_{ab:g}", str(SCENES_DIR / "hard_val"), ["dca_bcbf", "dca_wm_bcbf"], ["sphere10"],
                workers=a.workers, rho_scale=True, model_set="v2", cbf_a_brake=ab, **options(cap))
        choose_a_brake()
        return
    ab = json.loads((RESULTS_DIR / "P7_cbf_choice.json").read_text(encoding="utf-8"))["a_brake"]
    test = SCENES_DIR / "hard_test"
    check_manifest(test)
    if a.part == "test":
        run("P7_TEST_sphere", str(test), SPHERE_METHODS, ["sphere10"], workers=a.workers, rho_scale=True,
            model_set="v2", log_forecast=True, cbf_a_brake=ab, **options(cap))
        run("P7_TEST_sphere_v1", str(test), ["dca_wm", "dca_wm_bcbf"], ["sphere10"], workers=a.workers,
            rho_scale=True, cbf_a_brake=ab, **options(cap))
    elif a.part == "test_v1_dca":
        # post-hoc fairness check (not registered): dca with the released rho tables and closed-loop factors,
        # the same tables the _v1 runs use, so that dca_wm (v1) is compared with dca on equal terms
        run("P7_TEST_sphere_v1_dca", str(test), ["dca"], ["sphere10"], workers=a.workers, rho_scale=True,
            **options(cap))
    elif a.part == "test_cap1":
        # secondary sensitivity analysis registered before the test results were seen (reports/P7_2_hard_probe.md)
        run("P7_TEST_sphere_cap1", str(test), ["dca", "dca_wm"], ["sphere10"], workers=a.workers, rho_scale=True,
            model_set="v2", **options(1.0))
    elif a.part == "test_fan_cap1":
        # secondary, registered before the fan results were seen (reports/P7_2_hard_probe.md)
        run("P7_TEST_fan_cap1", str(test), ["dca", "dca_wm"], ["fan10"], workers=a.workers, rho_scale=True,
            model_set="v2", **options(1.0))
    else:
        run("P7_TEST_fan", str(test), FAN_METHODS, ["fan10"], workers=a.workers, rho_scale=True, model_set="v2",
            cbf_a_brake=ab, **options(cap))


if __name__ == "__main__":
    main()
