"""True clearance on an executed control step, at every time of the step.

The UAV flies p(s) = p + s v + s^2 u / 2 and the simulator moves every obstacle on straight lines
between records H_SUB apart. The distance is minimized on each of these short pieces by a grid of
N_GRID points refined once around its best point; the error is below 0.01 mm unless the two centers
almost coincide.
"""
import numpy as np

N_GRID = 17


def _grid_min(a, b, c, lo, hi):
    """Minimum over s in [lo, hi] of ||a + b s + c s^2|| per row: (distance, arg s, grid spacing)."""
    s = lo[:, None] + (hi - lo)[:, None] * np.linspace(0.0, 1.0, N_GRID)
    d = np.linalg.norm(a[:, None] + b[:, None] * s[..., None] + c[:, None] * s[..., None] ** 2, axis=-1)
    j = d.argmin(axis=1)
    rows = np.arange(len(s))
    return d[rows, j], s[rows, j], (hi - lo) / (N_GRID - 1)


def step_clearance(p, v, u, dt, centers, radii, vert=None):
    """Smallest clearance to each obstacle (M,) while the UAV flies one step from (p, v) with
    acceleration u. centers: (n + 1, M, 3) true centers at n + 1 equally spaced times of the step
    (AgentWorld.path). Pillars (vert): horizontal distance."""
    n, M = centers.shape[0] - 1, centers.shape[1]
    if M == 0:
        return np.zeros(0)
    h = dt / n
    t = h * np.arange(n)
    P = p + t[:, None] * v + 0.5 * t[:, None] ** 2 * u                           # UAV at the start of each piece
    V = v + t[:, None] * u
    w = np.ones((M, 3))
    if vert is not None:
        w[np.asarray(vert, bool), 2] = 0.0
    a = ((P[:, None] - centers[:-1]) * w).reshape(-1, 3)
    b = ((V[:, None] - np.diff(centers, axis=0) / h) * w).reshape(-1, 3)
    c = (0.5 * np.asarray(u, float) * np.ones((n, M, 3)) * w).reshape(-1, 3)
    lo, hi = np.zeros(n * M), np.full(n * M, h)
    d, s, ds = _grid_min(a, b, c, lo, hi)
    d = np.minimum(d, _grid_min(a, b, c, np.maximum(s - ds, 0.0), np.minimum(s + ds, h))[0])
    return d.reshape(n, M).min(axis=0) - np.asarray(radii, float)


def point_clearance(p, centers, radii, vert=None):
    """Smallest clearance of the point p to obstacles at rest (inf without obstacles)."""
    if len(centers) == 0:
        return np.inf
    d = p - np.asarray(centers, float)
    if vert is not None:
        d[np.asarray(vert, bool), 2] = 0.0
    return float((np.linalg.norm(d, axis=1) - radii).min())
