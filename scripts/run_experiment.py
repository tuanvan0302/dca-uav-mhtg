"""Run methods x sensors on a scene set, in parallel processes, resumable.

Usage:
  python scripts/run_experiment.py --tag P2_2_envelope --scenes pilot \
      --methods dca,dca_wm --sensors full,sphere10 [--timing deterministic] [--dca-iters 1] \
      [--K 16] [--gamma-v 30] [--workers 10] [--log-timing] [--log-forecast] [--rho-quantile 0.9]
      [--rho-cap method|none|0.6] [--rho-scale] [--cem-period 4] [--subset N] [--retime 5]
Scene sets: "pilot" (24 pilot scenes), a directory of scene JSON files (from P4 on), or a file
pattern such as data/scenes/val/*_0000000.json.
Output: results/<tag>.jsonl (one line per episode, appended as soon as it finishes).
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uavnav.metrics import markdown_table, outcome  # noqa: E402
from uavnav.paths import RESULTS_DIR  # noqa: E402


def scene_list(spec):
    """Scene identifiers of a scene set."""
    if spec == "pilot":
        from uavnav.scenes.pilot import N_SCENES, SUITES
        return [f"pilot:{s}:{i}" for i in range(N_SCENES) for s in SUITES]
    p = Path(spec)
    if p.is_dir():
        return [f"file:{f}" for f in sorted(p.glob("*.json")) if f.name != "MANIFEST.json"]
    if "*" in p.name and p.parent.is_dir():          # e.g. data/scenes/val/*_0000000.json
        return [f"file:{f}" for f in sorted(p.parent.glob(p.name)) if f.name != "MANIFEST.json"]
    raise ValueError(f"unknown scene set {spec}")


def load_scene(sid):
    kind, rest = sid.split(":", 1)
    if kind == "pilot":
        from uavnav.scenes.pilot import pilot_scene
        suite, i = rest.split(":")
        return pilot_scene(suite, int(i))
    from uavnav.scenes.io import load_scene_file
    return load_scene_file(rest)


def run_job(job):
    from uavnav.runtime import set_single_thread
    set_single_thread()
    from uavnav.configs import get_method, planner_params
    from uavnav.sensing import parse_sensor
    from uavnav.sim import run_episode

    sid, key, sensor_name, o = job
    prm = planner_params(K=o["K"], gamma_v=o["gamma_v"], **o.get("prm", {}))
    t0 = time.time()
    r = run_episode(load_scene(sid), get_method(key), prm=prm, sensor=parse_sensor(sensor_name), seed=o["seed"],
                    timing=o["timing"], dca_iters=o["dca_iters"], compute_scale=o["compute_scale"],
                    log_timing=o["log_timing"], rho_quantile=o["rho_quantile"], rho_cap=o["rho_cap"],
                    retime=o["retime"], cem_period=o["cem_period"], log_forecast=o.get("log_forecast", False),
                    rho_scale=o.get("rho_scale", False), model_set=o.get("model_set"),
                    cbf_a_brake=o.get("cbf_a_brake"), cbf_lookahead=o.get("cbf_lookahead"))
    r.update(scene_id=sid, sensor=sensor_name, seed=o["seed"], wall_s=round(time.time() - t0, 1))
    return r


def job_key(sid, key, sensor, seed):
    return f"{sid}|{key}|{sensor}|{seed}"


def run(tag, scenes, methods, sensors, workers=10, **o):
    o.setdefault("K", 16); o.setdefault("gamma_v", 30.0); o.setdefault("seed", 0)
    o.setdefault("timing", "deterministic"); o.setdefault("dca_iters", None)
    o.setdefault("compute_scale", 1.0); o.setdefault("log_timing", False)
    o.setdefault("rho_quantile", None); o.setdefault("rho_cap", "method"); o.setdefault("retime", 1)
    o.setdefault("cem_period", 4); o.setdefault("log_forecast", False)
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"{tag}.jsonl"
    done = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add(job_key(r["scene_id"], r["config"], r["sensor"], r["seed"]))
    sids = scene_list(scenes)[:o["subset"]] if o.get("subset") else scene_list(scenes)
    jobs = [(sid, m, sen, o) for sid in sids for sen in sensors for m in methods
            if job_key(sid, m, sen, o["seed"]) not in done]
    print(f"{tag}: {len(done)} done, {len(jobs)} to run", flush=True)
    t0 = time.time()
    if jobs:
        with Pool(workers) as pool, out.open("a", encoding="utf-8") as f:
            for n, r in enumerate(pool.imap_unordered(run_job, jobs), 1):
                f.write(json.dumps(r) + "\n"); f.flush()
                print(f"[{n:4d}/{len(jobs)}] {r['config']:18s} {r['sensor']:14s} {r['scenario']:26s} "
                      f"{outcome(r):9s} {r['wall_s']:6.1f} s", flush=True)
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    print(f"\n{markdown_table(rows)}\n\n{len(rows)} episodes, this run {time.time() - t0:.0f} s -> {out}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--scenes", default="pilot")
    ap.add_argument("--methods", required=True)
    ap.add_argument("--sensors", default="full")
    ap.add_argument("--timing", default="deterministic", choices=["deterministic", "realtime"])
    ap.add_argument("--dca-iters", type=int, default=None)
    ap.add_argument("--compute-scale", type=float, default=1.0)
    ap.add_argument("--K", type=int, default=16)
    ap.add_argument("--gamma-v", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--log-timing", action="store_true")
    ap.add_argument("--rho-quantile", type=float, default=None, help="calibrated rho tables at this quantile")
    ap.add_argument("--rho-cap", default="method", help="'method', 'none' or a value in m (applies to all)")
    ap.add_argument("--rho-scale", action="store_true", help="closed-loop rho scale factors (P4.3)")
    ap.add_argument("--retime", type=int, default=1)
    ap.add_argument("--cem-period", type=int, default=4)
    ap.add_argument("--subset", type=int, default=None, help="only the first N scenes of the set")
    ap.add_argument("--log-forecast", action="store_true", help="closed-loop forecast errors and rho coverage")
    ap.add_argument("--prm", default="", help="planner parameter overrides, e.g. tau=300,near_margin=1.5")
    ap.add_argument("--model-set", default=None, help="world model + rho tables (uavnav.paths.MODEL_SETS), e.g. v2")
    ap.add_argument("--cbf-a-brake", type=float, default=None, help="deceleration of the braking CBF barrier")
    ap.add_argument("--cbf-lookahead", type=float, default=None, help="look-ahead (s) of the forecast braking CBF")
    a = ap.parse_args()
    cap = a.rho_cap if a.rho_cap == "method" else (None if a.rho_cap == "none" else float(a.rho_cap))
    prm = {}
    for kv in filter(None, a.prm.split(",")):
        k, v = kv.split("=")
        prm[k] = int(v) if v.lstrip("-").isdigit() else float(v)
    run(a.tag, a.scenes, a.methods.split(","), a.sensors.split(","), workers=a.workers, K=a.K, gamma_v=a.gamma_v,
        seed=a.seed, timing=a.timing, dca_iters=a.dca_iters, compute_scale=a.compute_scale,
        log_timing=a.log_timing, rho_quantile=a.rho_quantile, rho_cap=cap, retime=a.retime,
        cem_period=a.cem_period, subset=a.subset, log_forecast=a.log_forecast, prm=prm, rho_scale=a.rho_scale,
        model_set=a.model_set, cbf_a_brake=a.cbf_a_brake, cbf_lookahead=a.cbf_lookahead)


if __name__ == "__main__":
    main()
