"""Forecast evaluation and unified rho calibration for both forecasters.

rho_k is a quantile of the TRUE forecast error at step k, measured on episodes never
used for training. The same procedure is applied to the constant-velocity Kalman filter
and to OC-WM, so both get an uncertainty radius with the same meaning.

Windows come from the trajectory datasets. Along each episode a simulated sensor
(sphere 10 m with occlusion) gives, for every obstacle and step, whether it is visible
and the length of the current run of sightings (track length, capped at the model history
length; the Kalman filter always uses at most KALMAN_HIST of them). Two
kinds of windows:
  visible  any step where the obstacle is visible; the forecast uses the last `nv`
           measurements (nv = real track length);
  loss     the last sighting before the obstacle disappears; the forecast error at
           step k is the error of a memory that has been hidden for k steps.
Tables:
  vis[q, class, nv bin, k]             nv bins: 1-3 | 4-8 measurements (history 8),
                                       1-3 | 4-8 | 9-16 (history 16); stored in nv_bins
  hid[q, class, dist bin, nv bin, k]   dist bins: UAV-obstacle distance at loss < 2.5 |
                                       2.5-5 | >= 5 m
Cells with fewer than MIN_COUNT samples fall back to the pooled nv bin, then to the
pooled distance bin. Fixed objects (static, pillars) are excluded: once seen they are
mapped and their rho is the measurement noise only.
"""
import numpy as np
import torch

from uavnav.agents import PILLAR, STATIC
from uavnav.ocwm.model import DT, HIST, MEAS_STD, N_CLASS
from uavnav.ocwm.train import Windows, predict_positions
from uavnav.sensing import Sensor, visible_mask
from uavnav.tracking import Q_POS, kalman_cv_forecast

R_CAL = 40                       # calibrated forecast steps (10 s)
QUANTILES = (0.8, 0.9, 0.95)
NV_BINS = (4,)
NV_BINS_LONG = (4, 9)            # models with a history longer than 8 measurements
KALMAN_HIST = 8                  # the Kalman filter forecasts from at most 8 measurements
DIST_BINS = (2.5, 5.0)
MIN_COUNT = 50
CAL_SENSOR = Sensor(10.0)        # sphere 10 m with occlusion
GOAL = np.array([20.0, 0.0, 5.0])


def episode_visibility(d, e, sensor=CAL_SENSOR):
    """(T+1, N_MAX) visible flags of episode e (False for padding)."""
    T1, NM = d["P"].shape[1], d["C"].shape[2]
    n = int((d["CLS"][e] >= 0).sum())
    vert = d["KIND"][e][:n] == PILLAR
    r = d["RAD"][e][:n].astype(float)
    vis = np.zeros((T1, NM), dtype=bool)
    for t in range(T1):
        vis[t, :n] = visible_mask(d["P"][e, t].astype(float), d["V"][e, t].astype(float), GOAL,
                                  d["C"][e, t, :n].astype(float), r, vert, sensor)
    return vis


def run_lengths(vis, cap=HIST):
    run = np.zeros(vis.shape, dtype=np.int64)
    for t in range(vis.shape[0]):
        run[t] = np.where(vis[t], (run[t - 1] if t else 0) + 1, 0)
    return np.minimum(run, cap)


def sample_windows(d, episodes, R=R_CAL, stride=2, sensor=CAL_SENSOR, hist=HIST):
    """Visible and loss windows with their track length (and distance at loss)."""
    T = d["P"].shape[1] - 1
    vis_w, loss_w = [], []
    for e in episodes:
        vis = episode_visibility(d, e, sensor)
        run = run_lengths(vis, hist)
        dyn = np.where((d["CLS"][e] >= 0) & ~np.isin(d["KIND"][e], [STATIC, PILLAR]))[0]
        for t in range(hist - 1, T - R + 1):
            for j in dyn:
                if not vis[t, j]:
                    continue
                if t % stride == 0:
                    vis_w.append((e, j, t, run[t, j]))
                if not vis[t + 1, j]:
                    dl = float(np.linalg.norm(d["P"][e, t] - d["C"][e, t, j]))
                    loss_w.append((e, j, t, run[t, j], dl))
    return np.array(vis_w, dtype=float).reshape(-1, 4), np.array(loss_w, dtype=float).reshape(-1, 5)


def forecast_errors(model, d, win, R=R_CAL, seed=0, nv=None, batch=4096):
    """Errors (B, R) of OC-WM and of the Kalman filter on the windows win (e, j, t, nv,
    ...), with the same noisy measurements. nv overrides the track length."""
    H = model.hist
    W = Windows(d, None, R, 1, idx=win[:, :3].astype(np.int64), hist=H)
    g = torch.Generator().manual_seed(seed)
    nv_all = (win[:, 3] if nv is None else np.full(len(win), nv)).astype(np.int64)
    err_wm = np.empty((len(win), R)); err_kf = np.empty((len(win), R))
    times = DT * np.arange(H)
    for s in range(0, len(win), batch):
        sel = np.arange(s, min(s + batch, len(win)))
        b = W.batch(sel, g)
        nvt = torch.tensor(nv_all[sel])
        pred = predict_positions(model, b, R, nvt)
        true = b["c_true"][:, H:].numpy()
        err_wm[sel] = np.linalg.norm(pred - true, axis=-1)
        cm = b["c_meas"].numpy()
        for i, n in enumerate(nv_all[sel]):
            n = min(int(n), KALMAN_HIST)
            fc, _ = kalman_cv_forecast(cm[i, H - n:H].astype(float), times[H - n:], R, DT, Q_POS,
                                       MEAS_STD ** 2)
            err_kf[sel[i]] = np.linalg.norm(fc[1:] - true[i], axis=-1)
    return err_wm, err_kf


def _table(err, cls, groups, n_groups, quantiles):
    """Quantile table (Q, N_CLASS, *n_groups, R+1) with fallback pooling; groups is a
    list of per-sample bin arrays, the LAST one is pooled first."""
    Q, R = len(quantiles), err.shape[1]
    tab = np.zeros((Q, N_CLASS) + tuple(n_groups) + (R + 1,))
    count = np.zeros((N_CLASS,) + tuple(n_groups), dtype=int)
    for c in range(N_CLASS):
        for cell in np.ndindex(*n_groups):
            m = cls == c
            for gi, b in enumerate(cell):
                m = m & (groups[gi] == b)
            count[(c,) + cell] = int(m.sum())
            k = len(cell)
            while m.sum() < MIN_COUNT and k > 0:          # pool the last grouping, then the next
                k -= 1
                m = cls == c
                for gi in range(k):
                    m = m & (groups[gi] == cell[gi])
            if m.sum() == 0:
                m = np.ones(len(cls), dtype=bool)
            tab[(slice(None), c) + cell + (slice(1, None),)] = np.quantile(err[m], quantiles, axis=0)
            tab[(slice(None), c) + cell + (0,)] = 2 * MEAS_STD
    return tab, count


def calibrate(model, d, episodes, seed=0, n_max_vis=60000):
    """Rho tables for both forecasters from the given (calibration) episodes."""
    nv_bins = NV_BINS if model.hist <= KALMAN_HIST else NV_BINS_LONG
    vis_w, loss_w = sample_windows(d, episodes, hist=model.hist)
    rng = np.random.default_rng(seed)
    if len(vis_w) > n_max_vis:
        vis_w = vis_w[np.sort(rng.choice(len(vis_w), n_max_vis, replace=False))]
    out = dict(quantiles=np.array(QUANTILES), nv_bins=np.array(nv_bins), dist_bins=np.array(DIST_BINS),
               dt=DT, n_vis_windows=len(vis_w), n_loss_windows=len(loss_w))
    cls_of = d["CLS"].astype(int)
    for name, win in (("vis", vis_w), ("hid", loss_w)):
        err_wm, err_kf = forecast_errors(model, d, win, seed=seed)
        cls = cls_of[win[:, 0].astype(int), win[:, 1].astype(int)]
        nvb = np.digitize(win[:, 3], nv_bins)
        if name == "vis":
            groups, ng = [nvb], (len(nv_bins) + 1,)
        else:
            groups, ng = [np.digitize(win[:, 4], DIST_BINS), nvb], (len(DIST_BINS) + 1, len(nv_bins) + 1)
        for fc, err in (("ocwm", err_wm), ("kalman", err_kf)):
            tab, count = _table(err, cls, groups, ng, list(QUANTILES))
            out[f"{fc}_{name}"] = tab
            out[f"{fc}_{name}_count"] = count
    return out


def lookup(tables, fc, kind, q_index, cls, nv, k, d_loss=None):
    """rho at forecast step k (array) for one obstacle; kind 'vis' or 'hid'."""
    tab = tables[f"{fc}_{kind}"][q_index]
    nb = int(np.digitize(nv, tables["nv_bins"] if "nv_bins" in tables else NV_BINS))
    row = tab[cls, nb] if kind == "vis" else tab[cls, int(np.digitize(d_loss, DIST_BINS)), nb]
    return row[np.minimum(np.asarray(k), row.shape[-1] - 1)]
