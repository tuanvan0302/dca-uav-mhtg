"""Calibrated uncertainty radius rho_k at run time (tables from uavnav.calibration)."""
import numpy as np

import json

from uavnav.calibration import lookup
from uavnav.paths import RHO_CLOSED_LOOP, RHO_TABLES

FRESH = 2 * 0.05            # rho of a fresh measurement (2 sigma); fixed objects keep it

_CACHE = {}


def load_tables(path=RHO_TABLES):
    key = str(path)
    if key not in _CACHE:
        with np.load(path) as z:
            _CACHE[key] = {k: z[k] for k in z.files}
    return _CACHE[key]


class RhoModel:
    """rho rows for one quantile level of the calibrated tables."""

    def __init__(self, quantile=0.9, path=RHO_TABLES):
        self.tables = load_tables(path)
        q = np.asarray(self.tables["quantiles"])
        hit = np.where(np.isclose(q, quantile))[0]
        if not len(hit):
            raise ValueError(f"quantile {quantile} not calibrated (have {q.tolist()})")
        self.qi = int(hit[0])
        self.quantile = quantile

    def visible(self, fc, cls, nv, n):
        """rho over n forecast steps for a visible obstacle with track length nv."""
        return lookup(self.tables, fc, "vis", self.qi, int(cls), int(nv), np.arange(n))

    def hidden(self, fc, cls, nv, d_loss, lag, n):
        """rho over n steps starting now for an obstacle hidden for `lag` steps."""
        return lookup(self.tables, fc, "hid", self.qi, int(cls), int(nv), int(lag) + np.arange(n), float(d_loss))


class ClosedLoopScale:
    """Closed-loop recalibration of rho (step P4.3).

    The tables are calibrated on open-loop windows. In closed loop the forecast errors are
    larger, so rho fed to DCA is multiplied by a factor s >= 1 per forecaster source
    ("kalman" / "ocwm"), obstacle kind, visible / hidden and horizon h (steps after the
    measurement). s is the quantile-q ratio error / rho measured in closed-loop runs on
    the tuning scenes (scripts/fit_rho_closed_loop.py); linear in h between the logged
    horizons, constant outside them.
    """

    def __init__(self, quantile, path=RHO_CLOSED_LOOP):
        data = json.loads(path.read_text(encoding="utf-8"))
        key = f"{quantile:g}"
        if key not in data["scales"]:
            raise ValueError(f"no closed-loop scale for quantile {quantile} (have {list(data['scales'])})")
        self.h = np.asarray(data["horizons"], float)
        self.table = {k: np.asarray(v, float) for k, v in data["scales"][key].items()}

    def factors(self, source, kind, hidden, h):
        """Scale factors at horizons h (array of steps after the measurement)."""
        s = self.table.get(f"{source}|{kind}|{'hidden' if hidden else 'visible'}")
        if s is None:
            return np.ones(len(h))
        return np.interp(np.asarray(h, float), self.h, s)
