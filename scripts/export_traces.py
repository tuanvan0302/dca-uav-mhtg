"""Run several methods on one scene with full logging and save a MATLAB trace file (step P6).

  python scripts/export_traces.py --scene data/scenes/test/mixed_hard_0001003.json \
      --methods dca_cbf,dca_wm_cbf,dca_ideal_cbf --sensor sphere10 \
      --title "Mixed, hard" --question "Does the forecast help?" [--config data/frozen_config.json]
Output: data/traces/<scene name>.mat, read by render/render_demo.m.
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uavnav.paths import DATA_DIR  # noqa: E402

TRACES_DIR = DATA_DIR / "traces"


def _cell(arrays):
    c = np.empty(len(arrays), dtype=object)
    for i, a in enumerate(arrays):
        c[i] = np.asarray(a, float)
    return c


def run_one(job):
    from uavnav.runtime import set_single_thread
    set_single_thread()
    from uavnav.configs import get_method, planner_params
    from uavnav.sensing import FAN_FOV, parse_sensor
    from uavnav.sim import run_episode
    from scripts.run_experiment import load_scene

    sid, key, sensor_name, o = job
    sensor = parse_sensor(sensor_name)
    r = run_episode(load_scene(sid), get_method(key), prm=planner_params(K=o["K"], gamma_v=o["gamma_v"]),
                    sensor=sensor, seed=o["seed"], dca_iters=o["dca_iters"], rho_quantile=o["rho_quantile"],
                    rho_cap=o["rho_cap"], cem_period=o["cem_period"], rho_scale=o["rho_scale"],
                    model_set=o.get("model_set"), cbf_a_brake=o.get("cbf_a_brake"), log=True)
    tr = r.pop("trace")
    run = dict(cfg=key, label=get_method(key).label, t=np.asarray(tr["t"]), p=np.asarray(tr["p"]),
               obs_c=np.asarray(tr["obs_c"]), obs_r=np.asarray(tr["obs_r"]),
               clear=np.asarray(tr["clear"]), cbf=np.asarray(tr["cbf"], float), hd=np.asarray(tr["hd"]),
               vis=np.asarray(tr["vis"], float), plan=_cell(tr["plan"]), coarse=_cell(tr["coarse"]),
               flight=r["flight_time_s"], reached=float(r["reached"]),
               min_clear=np.nan if r["min_clearance"] is None else r["min_clearance"],
               z_min=r["z_min"], z_max=r["z_max"], sense_R=np.nan, sense_az=np.nan, sense_lbl="")
    if "mem" in tr:
        run.update(mem=np.asarray(tr["mem"], float), mem_c=np.asarray(tr["mem_c"]))
    if sensor is not None:
        run.update(sense_R=sensor.range_m,
                   sense_az=np.nan if sensor.fov_deg is None else FAN_FOV[0],
                   sense_lbl=sensor.name)
    return key, run, r


def export(sid, methods, sensor, title, question, out=None, workers=None, **o):
    from scripts.run_experiment import load_scene
    from scipy.io import savemat
    from uavnav.scenes import Z_CEIL
    sc = load_scene(sid)
    w = sc.make_world()
    jobs = [(sid, m, sensor, o) for m in methods]
    with Pool(workers or len(jobs)) as pool:
        res = {k: (run, r) for k, run, r in pool.map(run_one, jobs)}
    runs = np.empty(len(methods), dtype=object)
    for i, m in enumerate(methods):
        runs[i] = res[m][0]
    z_ceil = float((sc.meta or {}).get("z_ceil", Z_CEIL))      # tunnel scenes carry their own ceiling
    S = dict(title=title, question=question, scene=sc.name, goal=sc.goal, start=sc.start, z_ceil=z_ceil,
             obs_vert=w.vert.astype(float), obs_kind=np.asarray(w.S["kind"], float), runs=runs)
    TRACES_DIR.mkdir(parents=True, exist_ok=True)
    out = Path(out) if out else TRACES_DIR / f"{sc.name}.mat"
    savemat(out, S, do_compression=True)
    summary = {m: {k: res[m][1][k] for k in ("reached", "min_clearance", "flight_time_s", "z_min", "z_max")}
               for m in methods}
    out.with_suffix(".json").write_text(json.dumps(dict(scene=sid, sensor=sensor, options=o, title=title,
                                                        question=question, outcomes=summary), indent=1),
                                        encoding="utf-8")
    print(f"{sc.name}: " + ", ".join(f"{m} reached={s['reached']} clr={s['min_clearance']}"
                                     for m, s in summary.items()) + f" -> {out}")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True, help="scene id (pilot:<suite>:<i>) or a scene JSON file")
    ap.add_argument("--methods", required=True)
    ap.add_argument("--sensor", default="sphere10")
    ap.add_argument("--title", default="")
    ap.add_argument("--question", default="")
    ap.add_argument("--config", default=None, help="frozen config JSON (N, rho_quantile, rho_cap, K, ...)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--model-set", default=None, help="world model and rho tables (uavnav.paths.MODEL_SETS)")
    ap.add_argument("--rho-cap", type=float, default=None, help="override the rho cap of the config")
    ap.add_argument("--cbf-a-brake", type=float, default=None)
    a = ap.parse_args()
    o = dict(K=16, gamma_v=30.0, seed=0, dca_iters=None, rho_quantile=None, rho_cap="method", cem_period=4,
             rho_scale=False)
    if a.config:
        cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
        o.update({k: cfg[k] for k in o if k in cfg})
        if "N" in cfg:
            o["dca_iters"] = cfg["N"]
    o.update(model_set=a.model_set, cbf_a_brake=a.cbf_a_brake)
    if a.rho_cap is not None:
        o["rho_cap"] = a.rho_cap
    sid = a.scene if a.scene.startswith("pilot:") or a.scene.startswith("file:") else f"file:{a.scene}"
    export(sid, a.methods.split(","), a.sensor, a.title, a.question, out=a.out, **o)


if __name__ == "__main__":
    main()
