"""Step P7.3: collect the version-2 datasets and train the second world model.

  python scripts/train_ocwm.py --collect                  # data/datasets/agent_trajectories_v2.npz (4000 ep.)
                                                          # + calibration_v2.npz (1000 ep.)
  python scripts/train_ocwm.py --train --hist 16 --epochs 12 [--stride 4] [--threads 6]
  python scripts/train_ocwm.py --eval                     # held-out error by kind, v1 vs v2
  python scripts/train_ocwm.py --calibrate                # rho tables of BOTH forecasters on calibration_v2
                                                          # -> data/calibration/rho_tables_v2.npz

Same architecture and loss as the released model; differences: behaviour ranges
(scenes.training.training_scene_v2) and the history length. Episodes 0-3599 train the
model, 3600-3999 are held out (evaluation), the calibration set is used only for rho.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uavnav.agents import KIND_NAMES  # noqa: E402
from uavnav.ocwm import train as T  # noqa: E402
from uavnav.ocwm.data import collect_v2  # noqa: E402
from uavnav.ocwm.predictor import load_ocwm  # noqa: E402
from uavnav.paths import (AGENT_DATASET_V2, CALIBRATION_DATASET_V2, OCWM_CHECKPOINT, OCWM_CHECKPOINT_V2,  # noqa: E402
                          RESULTS_DIR, RHO_TABLES_V2)


def do_collect(workers):
    for path, n, seed in ((AGENT_DATASET_V2, 4000, 0), (CALIBRATION_DATASET_V2, 1000, 1)):
        if path.exists():
            print(f"{path} exists, kept", flush=True)
            continue
        t0 = time.time()
        d = collect_v2(n, seed, workers)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **d)
        print(f"wrote {path}: {n} episodes ({time.time() - t0:.0f} s)", flush=True)


def do_train(hist, epochs, stride, threads, out):
    torch.set_num_threads(threads)
    d = dict(np.load(AGENT_DATASET_V2))
    model = T.train(d, epochs=epochs, masked=True, hist=hist, stride=stride)
    torch.save(dict(state_dict=model.state_dict(), masked=True, hist=hist, rho=None,
                    info=dict(dataset=AGENT_DATASET_V2.name, episodes="0-3599", epochs=epochs, stride=stride)), out)
    print(f"-> {out}", flush=True)


def held_out_errors(model, d, t_min, horizons=(4, 8, 16)):
    """Mean / P90 position error by kind on the held-out episodes, full history."""
    E = d["P"].shape[0]
    w = T.Windows(d, range(E - E // 10, E), 16, 4, hist=model.hist)
    w.idx = w.idx[w.idx[:, 2] >= t_min]
    g = torch.Generator().manual_seed(1)
    err, kinds = [], []
    for i in range(0, len(w.idx), 4096):
        sel = np.arange(i, min(i + 4096, len(w.idx)))
        b = w.batch(sel, g)
        pred = T.predict_positions(model, b, 16, torch.full((len(sel),), model.hist, dtype=torch.long))
        err.append(np.linalg.norm(pred - b["c_true"][:, model.hist:].numpy(), axis=-1))
        kinds.append(b["kind"].numpy())
    err, kinds = np.concatenate(err), np.concatenate(kinds)
    out = {}
    for k in np.unique(kinds):
        e = err[kinds == k]
        out[KIND_NAMES[int(k)]] = {f"{h / 4:g} s": [round(float(e[:, h - 1].mean()), 3),
                                                   round(float(np.quantile(e[:, h - 1], 0.9)), 3)]
                                   for h in horizons}
    return out


def do_eval():
    d = dict(np.load(AGENT_DATASET_V2))
    res = {}
    for name, path in (("v1", OCWM_CHECKPOINT), ("v2", OCWM_CHECKPOINT_V2)):
        if path.exists():
            res[name] = held_out_errors(load_ocwm(path), d, t_min=15)
    out = RESULTS_DIR / "P7_3_heldout.json"
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    for kind in res.get("v2", res.get("v1", {})):
        for name in res:
            print(kind, name, res[name].get(kind))


def do_calibrate():
    """Same procedure as P3.3 (uavnav.calibration.calibrate) with the second model and the
    version-2 calibration set; then the coverage of the q = 0.9 tables on the held-out
    episodes of the version-2 training set."""
    from uavnav import calibration as cal
    from uavnav.runtime import set_single_thread
    set_single_thread()
    model = load_ocwm(OCWM_CHECKPOINT_V2)
    d2 = dict(np.load(CALIBRATION_DATASET_V2))
    t0 = time.time()
    tables = cal.calibrate(model, d2, range(d2["P"].shape[0]))
    np.savez(RHO_TABLES_V2, **tables)
    print(f"-> {RHO_TABLES_V2} ({tables['n_vis_windows']} visible, {tables['n_loss_windows']} loss windows, "
          f"{time.time() - t0:.0f} s)", flush=True)
    d1 = dict(np.load(AGENT_DATASET_V2))
    E = d1["P"].shape[0]
    vis_w, _ = cal.sample_windows(d1, range(E - E // 10, E), hist=model.hist)
    rng = np.random.default_rng(0)
    vis_w = vis_w[np.sort(rng.choice(len(vis_w), min(len(vis_w), 30000), replace=False))]
    err_wm, err_kf = cal.forecast_errors(model, d1, vis_w)
    cls = d1["CLS"][vis_w[:, 0].astype(int), vis_w[:, 1].astype(int)].astype(int)
    kind = d1["KIND"][vis_w[:, 0].astype(int), vis_w[:, 1].astype(int)].astype(int)
    qi = int(np.where(np.isclose(tables["quantiles"], 0.9))[0][0])
    res = {}
    for fc, err in (("ocwm", err_wm), ("kalman", err_kf)):
        nv = vis_w[:, 3] if fc == "ocwm" else np.minimum(vis_w[:, 3], cal.KALMAN_HIST)
        rho = np.array([cal.lookup(tables, fc, "vis", qi, cls[i], int(nv[i]), np.arange(cal.R_CAL + 1))
                        for i in range(len(vis_w))])
        for k in np.unique(kind):
            m = kind == k
            res[f"{fc}|{KIND_NAMES[int(k)]}"] = {f"{h / 4:g} s": dict(
                mean_err=round(float(err[m, h - 1].mean()), 3), mean_rho=round(float(rho[m, h].mean()), 3),
                coverage=round(float(np.mean(err[m, h - 1] <= rho[m, h])), 3)) for h in (4, 8, 16)}
    out = RESULTS_DIR / "P7_3_calibration.json"
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    for k, v in res.items():
        print(k, v)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--hist", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=str(OCWM_CHECKPOINT_V2))
    a = ap.parse_args()
    if a.collect:
        do_collect(a.workers)
    if a.train:
        do_train(a.hist, a.epochs, a.stride, a.threads, Path(a.out))
    if a.eval:
        do_eval()
    if a.calibrate:
        do_calibrate()
