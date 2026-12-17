"""Sensor model: which obstacles are visible.

A sensor is either a sphere (range only) or a fan (range plus horizontal / vertical
half-angles around the heading). The heading is the velocity direction when the
horizontal speed exceeds 0.3 m/s, otherwise the direction to the goal. Range is measured
to the obstacle SURFACE. Pillars use the horizontal distance (closest point at the same
altitude).

Occlusion (on by default): every object can hide every other one. An object inside the
range / field of view is visible if at least one of 5 sample points (its center and 4
points on its rim, at RIM_FRAC of the radius, perpendicular to the line of sight) can
be reached by a straight ray from the UAV that crosses no other object. Spheres block
a ray when the ray passes closer than their radius to the center; pillars are vertical
cylinders spanning the whole flight band, so they block in the horizontal plane.
"""
from dataclasses import dataclass

import numpy as np

FAN_FOV = (60.0, 30.0)
RIM_FRAC = 0.9


@dataclass(frozen=True)
class Sensor:
    range_m: float
    fov_deg: tuple | None = None       # (horizontal half-angle, vertical half-angle) or None
    occlusion: bool = True

    @property
    def name(self):
        base = f"sphere{self.range_m:g}" if self.fov_deg is None else f"fan{self.range_m:g}"
        return base if self.occlusion else base + "_noocc"


def parse_sensor(name):
    """'full' -> None (every obstacle visible, no occlusion); 'sphere10' / 'fan10' ->
    Sensor with occlusion; suffix '_noocc' turns occlusion off."""
    if name in (None, "full"):
        return None
    occ = True
    if name.endswith("_noocc"):
        occ, name = False, name[:-len("_noocc")]
    if name.startswith("sphere"):
        return Sensor(float(name[len("sphere"):]), None, occ)
    if name.startswith("fan"):
        return Sensor(float(name[len("fan"):]), FAN_FOV, occ)
    raise ValueError(f"unknown sensor: {name}")


def _heading(p, v, goal):
    hd = v[:2] if np.linalg.norm(v[:2]) > 0.3 else (goal - p)[:2]
    return hd / max(np.linalg.norm(hd), 1e-9)


def _rel(p, centers, vert):
    """Vector UAV -> object (pillar: to its closest point at the UAV altitude)."""
    d = centers - p[None, :]
    return np.where(vert[:, None], d * np.array([1.0, 1.0, 0.0]), d)


def in_field_of_view(p, v, goal, centers, radii, vert, sensor):
    """Objects inside the range (and the fan) regardless of occlusion."""
    d = _rel(p, centers, vert)
    dist = np.linalg.norm(d, axis=1)
    vis = dist - radii <= sensor.range_m
    if sensor.fov_deg is not None:
        az_max, el_max = np.radians(sensor.fov_deg[0]), np.radians(sensor.fov_deg[1])
        hd = _heading(p, v, goal)
        dxy = np.linalg.norm(d[:, :2], axis=1)
        ang_r = np.arcsin(np.clip(radii / np.maximum(dist, 1e-6), 0.0, 1.0))   # angular radius
        cosaz = (d[:, 0] * hd[0] + d[:, 1] * hd[1]) / np.maximum(dxy, 1e-9)
        az = np.arccos(np.clip(cosaz, -1.0, 1.0))
        el = np.abs(np.arctan2(d[:, 2], np.maximum(dxy, 1e-9)))
        inside = dist <= radii                                       # UAV inside the object: visible
        vis &= inside | ((az <= az_max + ang_r) & (el <= el_max + ang_r))
    return vis


def sample_points(p, centers, radii, vert):
    """(M, 5, 3): center and 4 rim points of each object, perpendicular to the line of sight."""
    c = np.array(centers, dtype=float, copy=True)
    c[vert, 2] = p[2]                                    # pillar: point at the UAV altitude
    d = c - p[None, :]
    n = np.linalg.norm(d, axis=1, keepdims=True)
    u = d / np.maximum(n, 1e-9)
    e1 = np.stack([-u[:, 1], u[:, 0], np.zeros(len(u))], axis=1)       # horizontal, perpendicular
    ne1 = np.linalg.norm(e1, axis=1, keepdims=True)
    e1 = np.where(ne1 > 1e-6, e1 / np.maximum(ne1, 1e-12), np.array([1.0, 0.0, 0.0]))
    e2 = np.cross(u, e1)
    e2 = np.where(np.linalg.norm(e2, axis=1, keepdims=True) > 1e-6, e2, np.array([0.0, 0.0, 1.0]))
    s = RIM_FRAC * np.asarray(radii, dtype=float)[:, None]
    return np.stack([c, c + s * e1, c - s * e1, c + s * e2, c - s * e2], axis=1)


def rays_blocked(p, Q, owner, occ_c, occ_r, occ_vert, occ_id=None):
    """Q (N, 3) ray targets, owner (N,) id of the object each target belongs to. Returns
    (N,) True where the segment p -> Q crosses an occluder other than its owner. Occluders
    that contain the UAV are ignored."""
    N, M = len(Q), len(occ_c)
    if M == 0 or N == 0:
        return np.zeros(N, dtype=bool)
    occ_id = np.arange(M) if occ_id is None else np.asarray(occ_id)
    occ_c = np.asarray(occ_c, dtype=float); occ_r = np.asarray(occ_r, dtype=float)
    occ_vert = np.asarray(occ_vert, dtype=bool)
    seg = Q - p[None, :]                                                # (N, 3)
    w = occ_c - p[None, :]                                              # (M, 3)
    mask3 = np.where(occ_vert[:, None], np.array([1.0, 1.0, 0.0]), 1.0)   # pillars: horizontal plane
    segm = seg[:, None, :] * mask3[None]                                # (N, M, 3)
    wm = w * mask3                                                      # (M, 3)
    den = np.sum(segm * segm, axis=-1)
    t = np.clip(np.sum(segm * wm[None], axis=-1) / np.maximum(den, 1e-12), 0.0, 1.0)
    dist = np.linalg.norm(wm[None] - t[..., None] * segm, axis=-1)      # (N, M)
    inside_uav = np.linalg.norm(wm, axis=1) <= occ_r                    # UAV inside the occluder
    hit = (dist < occ_r[None]) & ~inside_uav[None] & (occ_id[None, :] != np.asarray(owner)[:, None])
    return hit.any(axis=1)


def visible_mask(p, v, goal, centers, radii, vert, sensor, return_fov=False):
    """Boolean mask of the obstacles the sensor sees now (optionally also the mask before
    occlusion)."""
    fov = in_field_of_view(p, v, goal, centers, radii, vert, sensor)
    vis = fov.copy()
    if sensor.occlusion and fov.any():
        idx = np.where(fov)[0]
        Q = sample_points(p, centers[idx], radii[idx], vert[idx]).reshape(-1, 3)
        owner = np.repeat(idx, 5)
        blocked = rays_blocked(p, Q, owner, centers, radii, vert).reshape(len(idx), 5)
        vis[idx] = ~blocked.all(axis=1)
    return (vis, fov) if return_fov else vis


def surely_visible(p, v, goal, centers, radii, vert, sensor, occluders=None):
    """The sensor MUST see an object located at `centers` (the whole ball of radius
    `radii` lies in the field of view and, with occlusion, no ray to its 5 sample points
    crosses one of the known `occluders` = (centers, radii, vert, ids); the queried objects
    have ids `occluders[4]`). Used as negative evidence: predicted there but not seen ->
    the prediction is wrong. A predicted position hidden behind an occluder is NOT
    negative evidence."""
    d = _rel(p, centers, vert)
    dist = np.linalg.norm(d, axis=1)
    ok = dist + radii <= sensor.range_m
    if sensor.fov_deg is not None:
        az_max, el_max = np.radians(sensor.fov_deg[0]), np.radians(sensor.fov_deg[1])
        hd = _heading(p, v, goal)
        dxy = np.linalg.norm(d[:, :2], axis=1)
        ang_r = np.arcsin(np.clip(radii / np.maximum(dist, 1e-6), 0.0, 1.0))
        az = np.arccos(np.clip((d[:, 0] * hd[0] + d[:, 1] * hd[1]) / np.maximum(dxy, 1e-9), -1.0, 1.0))
        el = np.abs(np.arctan2(d[:, 2], np.maximum(dxy, 1e-9)))
        ok &= (dist > radii) & (az + ang_r <= az_max) & (el + ang_r <= el_max)
    if sensor.occlusion and occluders is not None and ok.any():
        oc, orad, overt, oid, qid = occluders
        if len(oc):
            j = np.where(ok)[0]
            Q = sample_points(p, centers[j], radii[j], vert[j]).reshape(-1, 3)
            blocked = rays_blocked(p, Q, np.repeat(np.asarray(qid)[j], 5), oc, orad, overt, oid)
            ok[j] = ~blocked.reshape(len(j), 5).any(axis=1)
    return ok
