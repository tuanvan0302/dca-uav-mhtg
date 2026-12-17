"""Obstacle predictors behind one interface: rollout(uav_P, dt, uav_V) and rho(T).

Modes: "ocwm" (learned world model) and "ideal" (true behaviour law, reference).
Constant-velocity Kalman forecasts are not trajectory-conditioned and are produced
directly by uavnav.tracking.
"""
import numpy as np

from uavnav.ideal import IdealPredictor
from uavnav.paths import OCWM_CHECKPOINT


class SubsetPredictor:
    """Exposes only the obstacles the sensor currently knows (indices idx)."""

    def __init__(self, pred, idx):
        self.pred, self.idx = pred, np.asarray(idx, int)
        self.M = len(self.idx)

    def rollout(self, uav_P, dt, uav_V=None):
        if self.M == 0:
            return np.zeros((uav_P.shape[0], 0, uav_P.shape[1], 3))
        return self.pred.rollout(uav_P, dt, uav_V)[:, self.idx]

    def rho(self, T=64):
        return np.zeros((0, T))


def make_predictor(mode, world, truth_fns, t_now, rng, checkpoint=OCWM_CHECKPOINT, ideal_substep=None,
                   idx=None, nvalid=None, rho_model=None, **memory_kw):
    """idx: obstacles the sensor knows (None = all); truth_fns already filtered by idx;
    nvalid: number of latest real measurements per obstacle (limited sensor).
    memory_kw: lag, uav_hist, cv (see OCWMPredictor)."""
    if mode == "ideal":
        pred = IdealPredictor(world) if ideal_substep is None else IdealPredictor(world, ideal_substep)
        return pred if idx is None else SubsetPredictor(pred, idx)
    if mode != "ocwm":
        raise ValueError(f"unknown predictor mode: {mode}")
    from uavnav.ocwm.predictor import OCWMPredictor, load_ocwm
    if len(truth_fns) == 0:
        return SubsetPredictor(None, [])
    cls = world.cls if idx is None else world.cls[idx]
    return OCWMPredictor(load_ocwm(checkpoint), truth_fns, t_now, rng, cls, nvalid=nvalid, rho_model=rho_model,
                         **memory_kw)


def rho_for(mode, predictor, obs_now):
    """Uncertainty radius rho_k for DCA: the ideal predictor uses the Kalman rho of the
    current step only (measurement noise); the learned model uses its calibrated table."""
    if mode == "ideal":
        return [np.full(len(ob["rho"]), float(np.asarray(ob["rho"])[0])) for ob in obs_now]
    return predictor.rho()


def forecast_for_dca(predictor, prefix_P, seed_P, radii, rho, K, dt, vert=None):
    """Obstacle forecasts for DCA over K steps from the moment the plan takes effect,
    conditioned on the prefix (L steps) plus the initial guess seed_P (K+1 points)."""
    L = len(prefix_P) - 1
    full = np.concatenate([prefix_P[:-1], seed_P], axis=0)[None]      # (1, L+K+1, 3)
    C = predictor.rollout(full, dt)[0]                                 # (M, L+K+1, 3)
    out = []
    for m in range(C.shape[0]):
        out.append(dict(centers=C[m, L:L + K + 1], radii=np.full(K + 1, float(radii[m])),
                        rho=np.asarray(rho[m])[L:L + K + 1],
                        vertical=bool(vert[m]) if vert is not None else False))
    return out
