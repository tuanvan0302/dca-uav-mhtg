"""Step P5: main experiments on the frozen test set (run once).

  python scripts/run_p5.py --part tn1|tn2|tn3|realtime|all [--workers 10]

Every option comes from data/frozen_config.json (step P4.5). Before running, the scene files
are checked against data/scenes/test/MANIFEST.json (SHA-256); any mismatch stops the run.
Results: results/P5_TN1.jsonl, P5_TN2.jsonl, P5_TN3.jsonl, P5_RT_x<scale>.jsonl.
  TN1  dca, wm_cem, dca_wm_pred, dca_wm, dca_ideal; sphere 10 m; closed-loop forecast logs
  TN2  dca_cbf, dca_wm_cbf, dca_ideal_cbf; sphere 10 m; closed-loop forecast logs
  TN3  sphere 10 m: dca_wm_cbf_nomem, dca_wm_cbf_cvmem (dca_cbf, dca_wm_cbf come from TN2);
       fan 10 m: dca_cbf, dca_wm_cbf, dca_wm_cbf_nomem, dca_wm_cbf_cvmem;
       sphere 5 m, sphere 3 m, fan 5 m: dca_cbf, dca_wm_cbf
  realtime  dca_cbf, dca_wm_cbf, real-time latency, compute x1 / x2 / x3, ONE process, nothing
       else running
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_experiment import run  # noqa: E402
from uavnav.paths import DATA_DIR, SCENES_DIR  # noqa: E402
from uavnav.scenes.io import scene_hash  # noqa: E402

FROZEN = DATA_DIR / "frozen_config.json"
TEST = SCENES_DIR / "test"


def check_manifest():
    man = json.loads((TEST / "MANIFEST.json").read_text(encoding="utf-8"))
    files = sorted(f.name for f in TEST.glob("*.json") if f.name != "MANIFEST.json")
    if files != sorted(man["sha256"]):
        raise SystemExit("test scene files differ from MANIFEST.json")
    bad = [f for f in files if scene_hash(TEST / f) != man["sha256"][f]]
    if bad:
        raise SystemExit(f"hash mismatch: {bad[:5]}")
    print(f"test set OK: {len(files)} scenes match MANIFEST.json", flush=True)


def options(fz):
    return dict(dca_iters=fz["N"], rho_quantile=fz["rho_quantile"], rho_cap=fz["rho_cap"], K=fz["K"],
                cem_period=fz["cem_period"], rho_scale=fz["rho_scale"], gamma_v=fz["gamma_v"], seed=fz["seed"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["tn1", "tn2", "tn3", "realtime", "all"])
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    check_manifest()
    fz = json.loads(FROZEN.read_text(encoding="utf-8"))
    o = options(fz)
    sc = str(TEST)
    parts = ["tn1", "tn2", "tn3", "realtime"] if a.part == "all" else [a.part]
    if "tn1" in parts:
        run("P5_TN1", sc, ["dca", "wm_cem", "dca_wm_pred", "dca_wm", "dca_ideal"], ["sphere10"],
            workers=a.workers, log_forecast=True, **o)
    if "tn2" in parts:
        run("P5_TN2", sc, ["dca_cbf", "dca_wm_cbf", "dca_ideal_cbf"], ["sphere10"], workers=a.workers,
            log_forecast=True, **o)
    if "tn3" in parts:
        run("P5_TN3", sc, ["dca_wm_cbf_nomem", "dca_wm_cbf_cvmem"], ["sphere10"], workers=a.workers, **o)
        run("P5_TN3", sc, ["dca_cbf", "dca_wm_cbf", "dca_wm_cbf_nomem", "dca_wm_cbf_cvmem"], ["fan10"],
            workers=a.workers, **o)
        run("P5_TN3", sc, ["dca_cbf", "dca_wm_cbf"], ["sphere5", "sphere3", "fan5"], workers=a.workers, **o)
    if "realtime" in parts:
        for s in fz["realtime_compute_scales"]:
            run(f"P5_RT_x{s:g}", sc, ["dca_cbf", "dca_wm_cbf"], ["sphere10"], workers=1, timing="realtime",
                compute_scale=float(s), **o)


if __name__ == "__main__":
    main()
