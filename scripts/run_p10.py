"""Step P10: DCA, MHTG and DCA + MHTG with the continuous distance constraint.

  python scripts/run_p10.py --part select   # tune + hard_val: rho cap 1 / 2 m x world model v1 / v2
  python scripts/run_p10.py --part refit    # closed-loop rho factors of v1 with this planner -> model set v1r,
                                            # then the selection runs of v1r
  python scripts/run_p10.py --part choose   # apply the selection rule -> results/P10_choice.json
  python scripts/run_p10.py --part freeze   # data/frozen_config_p10.json (refuses to overwrite)
  python scripts/run_p10.py --part scenes   # fresh test sets: data/scenes/test2, data/scenes/hard_test3
  python scripts/run_p10.py --part test     # both test sets, sphere 10 m (run once)
  python scripts/run_p10.py --part restart  # secondary arm: extra round from a braking start (selection sets)
  python scripts/run_p10.py --part timing   # compute times, ONE process, nothing else running

Selection rule, written before the runs (src/PLAN.md, step P10): the (model, cap) pair with the
most clean runs pooled over dca + dca_wm and over both selection sets, then the fewest
collisions. One setting serves every method and both test sets. The CEM-only method does not use
rho, so it runs once per world model.
"""
import argparse
import json
import subprocess
import sys
from dataclasses import asdict
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.fit_rho_closed_loop import MIN_COUNT, fit_one, load_ratios  # noqa: E402
from scripts.run_experiment import run  # noqa: E402
from uavnav.configs import planner_params  # noqa: E402
from uavnav.metrics import clean_success, collided  # noqa: E402
from uavnav.paths import DATA_DIR, MODEL_SETS, RESULTS_DIR, SCENES_DIR  # noqa: E402
from uavnav.scenes.io import file_hash, scene_hash  # noqa: E402
from uavnav.sim import CEM_CYCLES, CEM_STD_Z, FC_HORIZONS  # noqa: E402

METHODS = ["dca", "wm_cem", "dca_wm"]
SETS = {"tune": "tune", "hard": "hard_val"}
CAPS, MODELS = (2.0, 1.0), ("v1", "v1r", "v2")
FROZEN = DATA_DIR / "frozen_config_p10.json"
CHOICE = RESULTS_DIR / "P10_choice.json"
TESTS = {"open": "test2", "hard": "hard_test3"}
BASE = dict(rho_quantile=0.9, K=16, cem_period=4, gamma_v=30.0, seed=0, rho_scale=True)


def load(tag):
    f = RESULTS_DIR / f"{tag}.jsonl"
    return [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()]


def select(workers, models=("v1", "v2")):
    for cap in CAPS:
        for model in models:
            for s, folder in SETS.items():
                run(f"P10_sel_{s}_{model}_c{cap:g}", str(SCENES_DIR / folder),
                    METHODS if cap == CAPS[0] and model != "v1r" else ["dca", "dca_wm"], ["sphere10"], workers=workers,
                    model_set=model, rho_cap=cap, log_forecast=True, log_timing=True, **BASE)


def refit(workers):
    """Runs without closed-loop factors on tune + hard_tune, factors at quantile 0.9 as in
    scripts/fit_rho_closed_loop.py, then the selection runs of model set v1r."""
    ratios = {}
    for s in ("tune", "hard_tune"):
        run(f"P10_fit_{s}", str(SCENES_DIR / s), ["dca", "dca_wm"], ["sphere10"], workers=workers, model_set="v1",
            rho_cap=2.0, log_forecast=True, **dict(BASE, rho_scale=False))
        for k, v in load_ratios(f"P10_fit_{s}").items():
            ratios.setdefault(k, []).append(v)
    s, n, c = fit_one({k: np.concatenate(v) for k, v in ratios.items()}, 0.9)
    out = dict(horizons=list(FC_HORIZONS), quantiles=[0.9], min_count=MIN_COUNT,
               rule="as rho_closed_loop.json, runs of the P10 planner on tune + hard_tune",
               tags={"0.9": "P10_fit_tune, P10_fit_hard_tune"}, scales={"0.9": s}, counts={"0.9": n},
               coverage_before={"0.9": c})
    MODEL_SETS["v1r"]["closed_loop"].write_text(json.dumps(out, indent=1), encoding="utf-8")
    old = json.loads(MODEL_SETS["v1"]["closed_loop"].read_text(encoding="utf-8"))["scales"]["0.9"]
    for g, row in s.items():
        print(f"{g:40s} old {old.get(g)}  new {row}", flush=True)
    select(workers, models=("v1r",))


def choose():
    rows, table = [], {}
    for model in MODELS:
        for cap in CAPS:
            R = [r for s in SETS for r in load(f"P10_sel_{s}_{model}_c{cap:g}") if r["config"] != "wm_cem"]
            clean, coll = sum(map(clean_success, R)), sum(map(collided, R))
            rows.append((clean, -coll, model, cap))
            table[f"{model}, cap {cap:g} m"] = dict(clean=clean, collisions=coll, n=len(R))
    best = max(rows)
    out = dict(rule="most clean runs (dca + dca_wm, tune + hard_val, sphere 10 m), then fewest collisions",
               table=table, model_set=best[2], rho_cap=best[3])
    CHOICE.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


def freeze():
    if FROZEN.exists():
        raise SystemExit(f"{FROZEN} exists: parameters are frozen")
    ch = json.loads(CHOICE.read_text(encoding="utf-8"))
    ms = MODEL_SETS[ch["model_set"]]
    fz = dict(created=date.today().isoformat(), N=1, **BASE, rho_cap=ch["rho_cap"], model_set=ch["model_set"],
              cem_cycles=CEM_CYCLES, cem_std_z=CEM_STD_Z, timing="deterministic", main_sensor="sphere10",
              planner=asdict(planner_params(K=BASE["K"], gamma_v=BASE["gamma_v"])),
              sha256={p.relative_to(DATA_DIR.parent).as_posix(): file_hash(p) for p in ms.values()},
              sources=["results/P10_choice.json"])
    FROZEN.write_text(json.dumps(fz, indent=1), encoding="utf-8")
    print(f"-> {FROZEN}")


def restart(workers):
    """Secondary arm (prm.restart) on the selection sets, with the frozen setting."""
    for s, folder in SETS.items():
        run(f"P10_sel_{s}_restart", str(SCENES_DIR / folder), ["dca", "dca_wm"], ["sphere10"], workers=workers,
            log_timing=True, prm=dict(restart=True), **options())


def options():
    fz = json.loads(FROZEN.read_text(encoding="utf-8"))
    return dict(dca_iters=fz["N"], rho_cap=fz["rho_cap"], model_set=fz["model_set"], **{k: fz[k] for k in BASE})


def check_manifest(d):
    man = json.loads((d / "MANIFEST.json").read_text(encoding="utf-8"))
    files = sorted(f.name for f in d.glob("*.json") if f.name != "MANIFEST.json")
    if files != sorted(man["sha256"]) or any(scene_hash(d / f) != man["sha256"][f] for f in files):
        raise SystemExit(f"{d} differs from its MANIFEST.json")
    print(f"{d.name}: {len(files)} scenes match MANIFEST.json", flush=True)


def scenes():
    here = Path(__file__).parent
    subprocess.run([sys.executable, str(here / "make_scenes.py"), "--set", "test2"], check=True)
    subprocess.run([sys.executable, str(here / "make_hard_scenes.py"), "--set", "test3", "--seeds", "3000-3014",
                    "--speeds", "base,fast", "--manifest"], check=True)


def test(workers):
    for folder in TESTS.values():
        check_manifest(SCENES_DIR / folder)
    for name, folder in TESTS.items():
        run(f"P10_TEST_{name}", str(SCENES_DIR / folder), METHODS, ["sphere10"], workers=workers,
            log_forecast=True, **options())


def timing():
    """12 open validation scenes and 8 hard validation scenes, one process."""
    run("P10_timing_open", str(SCENES_DIR / "val"), METHODS, ["sphere10"], workers=1, subset=12, log_timing=True,
        **options())
    run("P10_timing_hard", str(SCENES_DIR / "hard_val" / "*_0000100.json"), METHODS, ["sphere10"], workers=1,
        log_timing=True, **options())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["select", "refit", "choose", "freeze", "scenes", "restart", "test", "timing"])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.part in ("select", "refit", "restart", "test"):
        globals()[a.part](a.workers)
    else:
        globals()[a.part]()
