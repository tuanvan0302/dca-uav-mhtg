"""OC-WM network and its input features."""
import torch
import torch.nn as nn

HIST = 8            # past measurements of the released model (2 s); a checkpoint may set its own
ROLL = 16           # rollout steps during training (4 s)
Z = 48
N_CLASS = 3
MEAS_STD = 0.05
DT = 0.25
POS_S, UAV_S, VEL_S, ACC_S = 2.0, 5.0, 3.0, 4.0     # fixed feature scales
def enc_in(hist):
    return hist * 3 + N_CLASS + 1 + 6


ENC_IN = enc_in(HIST)
ACT_IN = 9


def _mlp(dims):
    layers = []
    for a, b in zip(dims[:-1], dims[1:]):
        layers += [nn.Linear(a, b), nn.SiLU()]
    return nn.Sequential(*layers[:-1])


class ObjectWorldModel(nn.Module):
    """Encoder -> latent; residual latent predictor conditioned on the UAV action;
    decoder -> (position relative to the anchor, velocity) of the obstacle.

    masked=True: the encoder also receives a `hist`-element mask telling which
    measurements of the history are real (an obstacle that just entered the sensor range
    has only 1-2 measurements). hist: number of past measurements (8 = 2 s)."""

    def __init__(self, masked=False, hist=HIST):
        super().__init__()
        self.masked = masked
        self.hist = int(hist)
        self.encoder = _mlp([enc_in(self.hist) + (self.hist if masked else 0), 256, 256, Z])
        self.predictor = _mlp([Z + ACT_IN, 160, 160, Z])
        self.decoder = _mlp([Z, 128, 6])

    def encode(self, x):
        return self.encoder(x)

    def predict(self, z, a):
        return z + self.predictor(torch.cat([z, a], dim=-1))

    def decode(self, z):
        return self.decoder(z)


def enc_features(hist_rel, cls, rad, uav_rel, uav_v, mask=None):
    """hist_rel (B, HIST, 3) measured positions relative to the anchor; cls (B,);
    rad (B,); uav_rel (B, 3) UAV position relative to the anchor; uav_v (B, 3);
    mask (B, HIST) for the masked model only."""
    B = hist_rel.shape[0]
    oh = torch.zeros(B, N_CLASS); oh[torch.arange(B), cls.long()] = 1.0
    f = [hist_rel.reshape(B, -1) / POS_S, oh, rad[:, None] / 1.5, uav_rel / UAV_S, uav_v / VEL_S]
    if mask is not None:
        f.append(mask.float())
    return torch.cat(f, dim=-1)


def mask_hist(rel, nvalid):
    """rel (B, H, 3); nvalid (B,) number of latest real measurements (1..H).
    Missing entries are filled with the earliest available measurement.
    Returns (filled rel, mask (B, H))."""
    B, H = rel.shape[0], rel.shape[1]
    first = (H - nvalid).clamp(0, H - 1)                                # index of the earliest real one
    ar = torch.arange(H)[None, :]
    mask = ar >= first[:, None]
    fill = rel[torch.arange(B), first]                                  # (B, 3)
    out = torch.where(mask[..., None], rel, fill[:, None, :])
    return out, mask


def act_features(uav_rel, uav_v, uav_a):
    return torch.cat([uav_rel / UAV_S, uav_v / VEL_S, uav_a / ACC_S], dim=-1)


def anticollapse_loss(z):
    """Variance-covariance regulariser: keep each latent dimension's std near 1 and
    suppress off-diagonal covariance (inspired by SIGReg, not the full SIGReg)."""
    zc = z - z.mean(dim=0, keepdim=True)
    std = zc.std(dim=0)
    var_loss = torch.relu(1.0 - std).pow(2).mean()
    n, d = z.shape
    cov = (zc.T @ zc) / (n - 1)
    off = cov - torch.diag(torch.diag(cov))
    cov_loss = off.pow(2).sum() / d
    return var_loss, cov_loss
