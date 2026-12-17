"""Flight envelope shared by every layer (CEM, DCA, CBF and the executor).

  horizontal speed      ||v_xy|| <= V_XY_MAX        (inscribed regular 16-gon)
  vertical speed        VZ_MIN <= v_z <= VZ_MAX
  horizontal accel.     ||u_xy|| <= A_XY_MAX        (inscribed regular 16-gon)
  vertical accel.       |u_z| <= A_Z_MAX

The circles are replaced by inscribed polygons so that the limits are linear
constraints in the QPs; an inscribed polygon is conservative and loses at most
1 - cos(pi / N_FACES) = 1.92 % of the radius.

DCA and CBF impose the envelope as hard constraints. CEM samples are projected into it.
The executor saturates every command into it (a flight controller would do the same),
so the true state never leaves the envelope.
"""
import numpy as np

V_XY_MAX = 3.0
VZ_MIN = -1.5
VZ_MAX = 2.0
A_XY_MAX = 4.0
A_Z_MAX = 4.0
N_FACES = 16

_ANG = (2 * np.arange(N_FACES) + 1) * np.pi / N_FACES
FACE_NORMALS = np.stack([np.cos(_ANG), np.sin(_ANG)], axis=1)      # (N_FACES, 2) unit normals
COS_HALF = float(np.cos(np.pi / N_FACES))                          # face offset / circumradius
V_FACE = V_XY_MAX * COS_HALF                                       # n . v_xy <= V_FACE
A_FACE = A_XY_MAX * COS_HALF                                       # n . u_xy <= A_FACE
MAX_RADIUS_LOSS = 1.0 - COS_HALF


def _shrink_xy(x, face):
    """Scale the horizontal part of x (..., 3) towards 0 until it lies in the polygon."""
    x = np.array(x, dtype=float, copy=True)
    s = np.max(x[..., :2] @ FACE_NORMALS.T, axis=-1)                # largest face value
    f = np.where(s > face, face / np.maximum(s, 1e-12), 1.0)
    x[..., :2] *= f[..., None]
    return x


def project_velocity(v):
    """Velocity (..., 3) -> nearest-in-direction point of the velocity envelope."""
    v = _shrink_xy(v, V_FACE)
    v[..., 2] = np.clip(v[..., 2], VZ_MIN, VZ_MAX)
    return v


def project_accel(u):
    u = _shrink_xy(u, A_FACE)
    u[..., 2] = np.clip(u[..., 2], -A_Z_MAX, A_Z_MAX)
    return u


def limit_command(v, u, dt):
    """Saturate a command u so that u is in the acceleration envelope and v + dt u is in
    the velocity envelope (v assumed inside). Both sets are convex and contain the
    segment endpoints, so the result satisfies both."""
    v = np.asarray(v, dtype=float)
    v_target = project_velocity(v + dt * np.asarray(u, dtype=float))
    return project_accel((v_target - v) / dt)


def velocity_ok(v, tol=1e-6):
    v = np.asarray(v, dtype=float)
    return bool(np.all(v[..., :2] @ FACE_NORMALS.T <= V_FACE + tol)
                and np.all(v[..., 2] >= VZ_MIN - tol) and np.all(v[..., 2] <= VZ_MAX + tol))


def accel_ok(u, tol=1e-6):
    u = np.asarray(u, dtype=float)
    return bool(np.all(u[..., :2] @ FACE_NORMALS.T <= A_FACE + tol) and np.all(np.abs(u[..., 2]) <= A_Z_MAX + tol))


def brake(v, dt):
    """Command that brakes towards hover as fast as the envelope allows."""
    return limit_command(v, -np.asarray(v, dtype=float) / dt, dt)
