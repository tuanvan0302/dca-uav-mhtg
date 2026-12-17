"""Use of a trained OC-WM at planning time: obstacle rollouts conditioned on candidate
UAV trajectories, memory of hidden obstacles, and the calibrated uncertainty radius rho."""
from pathlib import Path

import numpy as np
import torch

from uavnav.ocwm.model import (DT, HIST, MEAS_STD, POS_S, VEL_S, Z, ObjectWorldModel, act_features,
                               enc_features, mask_hist)

_MODELS = {}


def load_ocwm(path):
    """Load (and cache) a checkpoint. Attaches the per-class rho table and, when the
    file `<stem>_rho_hidden.npz` exists next to it, the hidden-object rho table."""
    path = Path(path)
    key = str(path.resolve())
    if key not in _MODELS:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        m = ObjectWorldModel(ck.get("masked", False), hist=ck.get("hist", HIST))
        m.load_state_dict(ck["state_dict"]); m.eval()
        m.rho_table = None if ck.get("rho") is None else np.asarray(ck["rho"])   # None: calibrated tables only
        m.rho_hidden = None
        fh = path.with_name(path.stem + "_rho_hidden.npz")
        if fh.exists():
            z_ = np.load(fh)
            m.rho_hidden, m.rho_hidden_dist_bins, m.rho_hidden_nv_bins = z_["rho"], z_["dist_bins"], z_["nv_bins"]
        _MODELS[key] = m
    return _MODELS[key]


class OCWMPredictor:
    """Predictor interface shared with IdealPredictor, using only the noisy 2 s
    measurement history and the obstacle class. Passive-class obstacles that show no
    motion in their history are held still instead of being rolled out (faster)."""

    def __init__(self, model, truth_fns, t_now, rng, cls, nvalid=None, lag=None, uav_hist=None,
                 cv=None, rho_model=None):
        """nvalid (M,): number of latest real measurements per obstacle (limited sensor);
        None = the model history length H. Needs the masked model when < H.

        Memory of hidden obstacles:
          lag (M,): steps of 0.25 s since the last sighting (0 = visible now). A hidden
            obstacle is encoded from its measurements UP TO the last sighting, then its
            latent is rolled through the gap with the same predictor z' = z + f(z, a)
            driven by the TRUE UAV motion (uav_hist = (P, V) per step, last = now). It is
            the same rollout used for planning, only started from the last observation,
            with no new observation to correct it. rho is read at (lag + k).
          cv {m: (trajectory (T, 3) from now, rho (T,))}: constant-velocity (Kalman)
            control for hidden obstacles, not reacting to the UAV."""
        self.model = model
        self.rho_model = rho_model          # calibrated tables (uavnav.rho.RhoModel) or None = checkpoint tables
        M = len(truth_fns)
        H = model.hist
        self.lag = np.zeros(M, dtype=int) if lag is None else np.asarray(lag, dtype=int)
        if lag is None:
            times = t_now - DT * np.arange(H - 1, -1, -1.0)
            true = np.array([[fn(t)[0] for t in times] for fn in truth_fns])       # (M, H, 3)
        else:                                       # per obstacle: history ending at its last sighting
            true = np.array([[fn(t)[0] for t in (t_now - DT * (self.lag[m] + np.arange(H - 1, -1, -1.0)))]
                             for m, fn in enumerate(truth_fns)]).reshape(M, H, 3)
        meas = true + rng.normal(0.0, MEAS_STD, size=true.shape)
        self.rad = (np.array([fn(t_now - DT * self.lag[m])[1] for m, fn in enumerate(truth_fns)])
                    + rng.normal(0, MEAS_STD / 2, M))
        self.anchor = meas[:, -1]
        self.hist_rel = meas - self.anchor[:, None]
        self.cls = np.asarray(cls)
        self.nvalid = np.full(M, H) if nvalid is None else np.clip(np.asarray(nvalid, int), 1, H)
        self.mask = None
        if model.masked:
            hr, mk = mask_hist(torch.tensor(self.hist_rel, dtype=torch.float32), torch.tensor(self.nvalid))
            self.hist_rel, self.mask = hr.numpy(), mk
        spread = np.linalg.norm(self.hist_rel[:, :H // 2].mean(1) - self.hist_rel[:, H // 2:].mean(1), axis=1)
        self.static = (self.cls == 0) & (spread < 0.15) & (self.nvalid >= 4)
        self.cv = dict(cv or {})
        for m in self.cv:
            self.static[m] = False
        self.dyn = np.array([m for m in range(M) if not self.static[m] and m not in self.cv], dtype=int)
        self.M = M
        self._z0_cache = {}
        # CURRENT estimated position / velocity (visible obstacle: newest measurement)
        self.cur = self.anchor.copy()
        self.cur_v = np.zeros((M, 3))
        self._zlag = {}
        self.d_loss = np.full(M, np.inf)           # UAV-obstacle distance at the last sighting
        if self.lag.any():
            self._roll_gap(uav_hist)
        for m, (tr, _r) in self.cv.items():
            self.cur[m] = tr[0]
            self.cur_v[m] = (tr[1] - tr[0]) / DT

    def _roll_gap(self, uav_hist):
        """Roll the latents of hidden obstacles (in self.dyn, lag > 0) from the last sighting to now."""
        D = np.array([m for m in self.dyn if self.lag[m] > 0], dtype=int)
        if len(D) == 0:
            return
        P, V = (np.asarray(a, dtype=float) for a in uav_hist)
        A = np.zeros_like(V)
        A[:-1] = (V[1:] - V[:-1]) / DT
        S = len(P) - 1
        g = self.lag[D]
        s0 = np.maximum(S - g, 0)                                           # step of the last sighting
        anc = torch.tensor(self.anchor[D], dtype=torch.float32)
        with torch.no_grad():
            x = enc_features(torch.tensor(self.hist_rel[D], dtype=torch.float32),
                             torch.tensor(self.cls[D]), torch.tensor(self.rad[D], dtype=torch.float32),
                             torch.tensor(P[s0], dtype=torch.float32) - anc,
                             torch.tensor(V[s0], dtype=torch.float32),
                             None if self.mask is None else self.mask[D])
            z = self.model.encode(x)
            for i in range(int(g.max())):
                s = np.minimum(s0 + i, S)
                a = act_features(torch.tensor(P[s], dtype=torch.float32) - anc,
                                 torch.tensor(V[s], dtype=torch.float32),
                                 torch.tensor(A[s], dtype=torch.float32))
                act = torch.tensor(i < g)[:, None]
                z = torch.where(act, self.model.predict(z, a), z)
            dec = self.model.decode(z).numpy()
        for j, m in enumerate(D):
            self._zlag[int(m)] = z[j]
        self.d_loss[D] = np.linalg.norm(P[s0] - self.anchor[D], axis=1)
        self.cur[D] = self.anchor[D] + dec[:, :3] * POS_S
        self.cur_v[D] = dec[:, 3:6] * VEL_S

    def _z0(self, p0, v0):
        key = (tuple(np.round(p0, 6)), tuple(np.round(v0, 6)))
        if key not in self._z0_cache:
            D = self.dyn
            fresh = self.lag[D] == 0
            with torch.no_grad():
                z = torch.empty(len(D), Z)
                if fresh.any():
                    F = D[fresh]
                    x = enc_features(torch.tensor(self.hist_rel[F], dtype=torch.float32),
                                     torch.tensor(self.cls[F]), torch.tensor(self.rad[F], dtype=torch.float32),
                                     torch.tensor(p0[None] - self.anchor[F], dtype=torch.float32),
                                     torch.tensor(np.repeat(v0[None], len(F), 0), dtype=torch.float32),
                                     None if self.mask is None else self.mask[F])
                    z[torch.tensor(fresh)] = self.model.encode(x)
                if (~fresh).any():
                    z[torch.tensor(~fresh)] = torch.stack([self._zlag[int(m)] for m in D[~fresh]])
                self._z0_cache[key] = z
        return self._z0_cache[key]

    def rollout(self, uav_P, dt, uav_V=None):
        """uav_P: (R, T+1, 3) UAV trajectories starting now -> (R, M, T+1, 3) obstacle centers."""
        R, T1, _ = uav_P.shape
        out = np.repeat(self.cur[None, :, None, :], R, axis=0).repeat(T1, axis=2)      # (R, M, T1, 3)
        for m, (tr, _r) in self.cv.items():                                          # constant-velocity control
            n = min(T1, len(tr))
            out[:, m, :n] = tr[:n]
            out[:, m, n:] = tr[n - 1]
        D = self.dyn
        if len(D) == 0:
            return out
        if uav_V is None:
            uav_V = np.zeros_like(uav_P)
            uav_V[:, 1:] = (uav_P[:, 1:] - uav_P[:, :-1]) / dt
            uav_V[:, 0] = uav_V[:, 1]
        uav_A = np.zeros_like(uav_P)
        uav_A[:, :-1] = (uav_V[:, 1:] - uav_V[:, :-1]) / dt
        nD = len(D)
        anc = torch.tensor(np.tile(self.anchor[D], (R, 1)), dtype=torch.float32)     # (R*nD, 3)
        P_t = torch.tensor(np.repeat(uav_P, nD, axis=0), dtype=torch.float32)       # (R*nD, T1, 3)
        V_t = torch.tensor(np.repeat(uav_V, nD, axis=0), dtype=torch.float32)
        A_t = torch.tensor(np.repeat(uav_A, nD, axis=0), dtype=torch.float32)
        with torch.no_grad():
            z = self._z0(uav_P[0, 0], uav_V[0, 0]).repeat(R, 1)
            res = torch.empty(R * nD, T1, 3)
            res[:, 0] = torch.tensor(np.tile(self.cur[D], (R, 1)), dtype=torch.float32)
            for k in range(T1 - 1):
                z = self.model.predict(z, act_features(P_t[:, k] - anc, V_t[:, k], A_t[:, k]))
                res[:, k + 1] = anc + self.model.decode(z)[:, :3] * POS_S
        out[:, D] = res.numpy().reshape(R, nD, T1, 3)
        return out

    def rho(self, T=64):
        """Calibrated uncertainty radius per obstacle and forecast step (M, T)."""
        tab = self.model.rho_table
        out = np.empty((self.M, T))
        rm = self.rho_model
        for m in range(self.M):
            if rm is not None:
                if self.lag[m] > 0:
                    out[m] = rm.hidden("ocwm", self.cls[m], self.nvalid[m], self.d_loss[m], self.lag[m], T)
                else:
                    out[m] = rm.visible("ocwm", self.cls[m], self.nvalid[m], T)
                if self.static[m]:
                    out[m] = MEAS_STD * 2
                if m in self.cv:
                    r = np.asarray(self.cv[m][1])
                    out[m] = r[np.minimum(np.arange(T), len(r) - 1)]
                continue
            if tab is None:
                raise ValueError("this checkpoint has no rho table: run with calibrated rho (rho_quantile)")
            row = tab[self.cls[m]]
            if self.lag[m] > 0 and getattr(self.model, "rho_hidden", None) is not None:
                # hidden obstacle: table by distance at loss x track length
                i = int(np.digitize(min(self.d_loss[m], 1e6), self.model.rho_hidden_dist_bins))
                j = int(np.digitize(self.nvalid[m], self.model.rho_hidden_nv_bins))
                row = self.model.rho_hidden[self.cls[m], i, j]
            out[m] = row[np.minimum(np.arange(T) + self.lag[m], len(row) - 1)]   # hidden: from the last sighting
            if self.static[m]:
                out[m] = MEAS_STD * 2
            if m in self.cv:
                r = np.asarray(self.cv[m][1])
                out[m] = r[np.minimum(np.arange(T), len(r) - 1)]
        return out
