"""Worker-process side of the runner: run one method on one scene with full logging.

Kept free of Qt so that the worker processes import only the simulation code.
"""
import time

import numpy as np

_PROGRESS = None          # multiprocessing queue, set by init_worker in every worker process


def init_worker(queue):
    global _PROGRESS
    _PROGRESS = queue
    from uavnav.runtime import set_single_thread
    set_single_thread()


def run_job(job):
    """job: dict(run_id, index, method, scene (scene_to_dict), sensor, model_set, options).
    Returns (run_id, index, packed result)."""
    from uavnav.configs import get_method, planner_params
    from uavnav.scenes.io import scene_from_dict
    from uavnav.sensing import parse_sensor
    from uavnav.sim import run_episode

    o = job["options"]
    last = [-1.0]

    def tick(t):
        if _PROGRESS is not None and t - last[0] >= 0.5:
            last[0] = t
            _PROGRESS.put((job["run_id"], job["index"], float(t)))

    t0 = time.time()
    scene = scene_from_dict(job["scene"])
    r = run_episode(scene, get_method(job["method"]),
                    prm=planner_params(K=o["K"], gamma_v=o["gamma_v"]), sensor=parse_sensor(job["sensor"]),
                    seed=o["seed"], dca_iters=o["dca_iters"], rho_quantile=o["rho_quantile"], rho_cap=o["rho_cap"],
                    cem_period=o["cem_period"], rho_scale=o["rho_scale"], model_set=job["model_set"], log=True,
                    on_step=tick)
    r["wall_s"] = round(time.time() - t0, 1)
    return job["run_id"], job["index"], pack(job["method"], r, scene.make_world().vert)


def contact_stop(p, obs_c, radius, vertical, contact, dt):
    """Time of the first touch with the contacted object. The simulation reports the end of the
    control step in which the contact happens, by which time the UAV can be up to a step's travel
    inside the object; the app stops the UAV where it first touches."""
    t_c = float(contact["t"])
    j = int(contact["obj"])
    k1 = int(round(t_c / dt))
    k0 = k1 - 1
    if k0 < 0 or k1 >= len(p) or k0 >= len(obs_c):
        return t_c
    o0, o1 = obs_c[k0][j], obs_c[min(k1, len(obs_c) - 1)][j]
    for s in np.linspace(0.0, 1.0, 41):
        d = (1 - s) * (p[k0] - o0) + s * (p[k1] - o1)
        if vertical:
            d = d[:2]
        if np.linalg.norm(d) <= radius:
            return (k0 + s) * dt
    return (k0 + 0.5) * dt                       # grazed off the straight line only: mid-step


def pack(key, r, vert=None):
    """Episode result with trace -> compact dict of arrays (picklable, see trace.RunResult).
    stop_t: the flight ends at the first contact (the simulation itself flies on)."""
    tr = r.pop("trace")
    coarse_paths = {}
    for s, c in zip(tr["coarse_start"], tr["coarse"]):
        if s not in coarse_paths:
            coarse_paths[int(s)] = np.asarray(c, float)
    m = len(tr["obs_c"][0]) if tr["obs_c"] else 0
    stop_t = None
    c = r.get("contact")
    if c is not None:
        dt = float(tr["t"][1] - tr["t"][0])
        j = int(c["obj"])
        k = min(max(int(round(c["t"] / dt)) - 1, 0), len(tr["obs_r"]) - 1)
        stop_t = contact_stop(np.asarray(tr["p"], float), np.asarray(tr["obs_c"], float).reshape(-1, m, 3),
                              float(tr["obs_r"][k][j]), bool(vert[j]) if vert is not None else False, c, dt)
    return dict(
        key=key,
        t=np.asarray(tr["t"], float), p=np.asarray(tr["p"], float), clear=np.asarray(tr["clear"], float),
        obs_c=np.asarray(tr["obs_c"], float).reshape(-1, m, 3), vis=np.asarray(tr["vis"], bool).reshape(-1, m),
        hd=np.asarray(tr["hd"], float),
        mem=np.asarray(tr["mem"], bool) if "mem" in tr else None,
        mem_c=np.asarray(tr["mem_c"], float) if "mem_c" in tr else None,
        plan=[np.asarray(a, float) for a in tr["plan"]],
        coarse_paths=coarse_paths, coarse_start=np.asarray(tr["coarse_start"], int),
        fc=tr["fc"] or [], fc_idx=np.asarray(tr["fc_idx"], int),
        stop_t=stop_t, summary=r)
