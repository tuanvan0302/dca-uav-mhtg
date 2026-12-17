"""OC-WM training: windows of the trajectory dataset, latent rollout and loss.

The released model (data/models/ocwm.pt) was trained with
  train(data=set 1, epochs=20, masked=True)
on episodes 0-3599 of set 1 (history of 8 measurements). Step P7 trains a second model
with a longer history on a wider behaviour distribution (scripts/train_ocwm.py).
"""
import time

import numpy as np
import torch

from uavnav.ocwm.model import (DT, HIST, MEAS_STD, POS_S, ROLL, VEL_S, Z, ObjectWorldModel, act_features,
                               anticollapse_loss, enc_features, mask_hist)

P_SHORT = 0.5       # masked model: fraction of training samples with a truncated history


class Windows:
    """Windows (episode e, obstacle j, time t) taken directly from the dataset arrays.
    A window holds the `hist` measurements up to t and the next `roll` true positions."""

    def __init__(self, d, episodes, roll, stride, idx=None, hist=HIST):
        self.hist = int(hist)
        self.P = torch.tensor(d["P"]); self.V = torch.tensor(d["V"]); self.U = torch.tensor(d["U"])
        self.C = torch.tensor(d["C"]); self.CLS = torch.tensor(d["CLS"].astype(np.int64))
        self.RAD = torch.tensor(d["RAD"]); self.KIND = d["KIND"]
        T = self.P.shape[1] - 1
        if idx is None:
            idx = []
            for e in episodes:
                for j in np.where(d["CLS"][e] >= 0)[0]:
                    for t in range(self.hist - 1, T - roll + 1, stride):
                        idx.append((e, j, t))
        self.idx = np.asarray(idx, dtype=np.int64).reshape(-1, 3)
        self.roll = roll

    def batch(self, sel, rng_t):
        e = torch.tensor(self.idx[sel, 0]); j = torch.tensor(self.idx[sel, 1]); t = torch.tensor(self.idx[sel, 2])
        R = self.roll
        off = torch.arange(-(self.hist - 1), R + 1)                   # obstacle positions t-hist+1 .. t+R
        tt = t[:, None] + off[None, :]
        c_true = self.C[e[:, None], tt, j[:, None]]                   # (B, hist+R, 3)
        c_meas = c_true + MEAS_STD * torch.randn(c_true.shape, generator=rng_t)
        tu = t[:, None] + torch.arange(0, R + 1)[None, :]
        P = self.P[e[:, None], tu]; V = self.V[e[:, None], tu]       # (B, R+1, 3)
        Ua = self.U[e[:, None], torch.clamp(tu, max=self.U.shape[1] - 1)]
        return dict(c_true=c_true, c_meas=c_meas, P=P, V=V, U=Ua,
                    cls=self.CLS[e, j], rad=self.RAD[e, j] + 0.02 * torch.randn(len(sel), generator=rng_t),
                    kind=torch.tensor(self.KIND[self.idx[sel, 0], self.idx[sel, 1]].astype(np.int64)))


def _enc_window(model, rel_meas, s, b, k, nvalid):
    """Encoder features of the history window starting at s (UAV step k)."""
    H = model.hist
    w = rel_meas[:, s:s + H]
    mask = None
    if model.masked:
        w, mask = mask_hist(w, (nvalid + s).clamp(max=H))
    return enc_features(w, b["cls"], b["rad"], b["P"][:, k] - 0, b["V"][:, k], mask)


def rollout_batch(model, b, R, grad_targets=True, nvalid=None):
    """Encode the window, roll the latent R steps with the true UAV motion. Returns
    (anchor, z0, latents (B, R, Z), target encoder inputs or None)."""
    H = model.hist
    anchor = b["c_meas"][:, H - 1]                                     # origin = current measurement
    rel_meas = b["c_meas"] - anchor[:, None]
    if nvalid is None:
        nvalid = torch.full((rel_meas.shape[0],), H, dtype=torch.long)
    bb = dict(b, P=b["P"] - anchor[:, None])                           # UAV relative to the origin
    z = model.encode(_enc_window(model, rel_meas, 0, bb, 0, nvalid))
    z0 = z
    zs, tgts = [], []
    for k in range(R):
        a = act_features(b["P"][:, k] - anchor, b["V"][:, k], b["U"][:, k])
        z = model.predict(z, a)
        zs.append(z)
        if grad_targets is not None:
            tgts.append(_enc_window(model, rel_meas, k + 1, bb, k + 1, nvalid))
    return anchor, z0, torch.stack(zs, 1), (torch.stack(tgts, 1) if tgts else None)


def predict_positions(model, b, R, nvalid):
    """Predicted obstacle centers (B, R, 3) for a window batch (no gradient)."""
    with torch.no_grad():
        anchor, _, zs, _ = rollout_batch(model, b, R, grad_targets=None, nvalid=nvalid)
        return (anchor[:, None] + model.decode(zs)[..., :3] * POS_S).numpy()


def _sample_nvalid(B, g, masked, hist=HIST):
    nv = torch.full((B,), hist, dtype=torch.long)
    if masked:
        short = torch.rand(B, generator=g) < P_SHORT
        nv[short] = torch.randint(1, hist, (int(short.sum()),), generator=g)
    return nv


def train(d, epochs=20, batch=512, lr=1e-3, seed=0, masked=True, verbose=True, hist=HIST, stride=3):
    """Train on the first 90 % of the episodes of dataset d."""
    torch.manual_seed(seed); np.random.seed(seed)
    E = d["P"].shape[0]
    n_val = E // 10
    tr = Windows(d, range(0, E - n_val), ROLL, stride, hist=hist)
    H = int(hist)
    model = ObjectWorldModel(masked, hist=H)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    g = torch.Generator().manual_seed(seed)
    t0 = time.time()
    for ep in range(epochs):
        perm = np.random.permutation(len(tr.idx))
        tot = dict(pred=0.0, dec=0.0, n=0)
        for i in range(0, len(perm), batch):
            b = tr.batch(perm[i:i + batch], g)
            anchor, z0, zs, tg_in = rollout_batch(model, b, ROLL, nvalid=_sample_nvalid(len(b["cls"]), g, masked, H))
            B = z0.shape[0]
            zt = model.encode(tg_in.reshape(B * ROLL, -1)).reshape(B, ROLL, Z)
            loss_pred = ((zs - zt) ** 2).mean()
            var_l, cov_l = anticollapse_loss(torch.cat([z0, zt.reshape(-1, Z)[:B]], 0))
            y = torch.cat([(b["c_true"][:, H:] - anchor[:, None]) / POS_S,
                           ((b["c_true"][:, H:] - b["c_true"][:, H - 1:-1]) / DT) / VEL_S], -1)
            y0 = torch.cat([(b["c_true"][:, H - 1] - anchor) / POS_S,
                            ((b["c_true"][:, H - 1] - b["c_true"][:, H - 2]) / DT) / VEL_S], -1)
            loss_dec = (((model.decode(zs) - y) ** 2).mean() + ((model.decode(z0) - y0) ** 2).mean()
                        + ((model.decode(zt) - y) ** 2).mean())
            loss = loss_pred + 1.0 * var_l + 0.04 * cov_l + 5.0 * loss_dec
            opt.zero_grad(); loss.backward(); opt.step()
            tot["pred"] += float(loss_pred) * B; tot["dec"] += float(loss_dec) * B; tot["n"] += B
        sched.step()
        if verbose:
            print(f"epoch {ep}: latent prediction {tot['pred'] / tot['n']:.4f}  decoding {tot['dec'] / tot['n']:.5f}"
                  f"  ({time.time() - t0:.0f} s)", flush=True)
    model.eval()
    return model
