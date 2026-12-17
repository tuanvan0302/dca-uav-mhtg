"""Obstacle estimation from noisy measurements: constant-velocity Kalman forecasts.

Measurement model: the true center plus N(0, MEAS_STD) per axis, the true radius plus
N(0, MEAS_STD / 2). Simplification: at each call the measurement history of the last
n_hist samples is re-drawn from the truth and the filter is re-run from scratch (no
persistent measurement buffer).
"""
import numpy as np

KAPPA = 2.0          # number of standard deviations used for rho_k
MEAS_STD = 0.05      # position measurement noise std (m)
# Kalman process noise intensities, calibrated on constant-velocity scenarios:
# Q_POS = 0.05 tracks the measurement noise and makes the end-of-horizon error too large;
# Q_POS = 0.002 gives 0.32-0.40 m. Q_RAD must be small because the process-noise
# contribution to the forecast variance grows like t^3.
Q_POS = 0.002
Q_RAD = 0.0005

FAST_Q = 20.0        # large process noise: trust the newest measurements, follow sudden turns
FAST_HIST = 4        # use only the last 4 measurements (0.75 s)


def kalman_cv_forecast(meas, times, K, dt, q, meas_var):
    """Constant-velocity Kalman filter over measurements (n, d), then extrapolate K
    steps. Returns (forecast (K+1, d) including the current point, forecast std per step
    (K+1,))."""
    d = meas.shape[1]
    n = len(times)
    # state x = [position (d), velocity (d)]
    x = np.concatenate([meas[0], np.zeros(d)])
    P = np.eye(2 * d) * (meas_var if d == 1 else 1.0)
    H = np.zeros((d, 2 * d)); H[:, :d] = np.eye(d)
    for i in range(1, n):
        h = times[i] - times[i - 1]
        F = np.eye(2 * d); F[:d, d:] = h * np.eye(d)
        Q = q * np.block([[h ** 3 / 3.0 * np.eye(d), h ** 2 / 2.0 * np.eye(d)],
                          [h ** 2 / 2.0 * np.eye(d), h * np.eye(d)]])
        x = F @ x; P = F @ P @ F.T + Q
        S = H @ P @ H.T + meas_var * np.eye(d)
        Kg = P @ H.T @ np.linalg.inv(S)
        x = x + Kg @ (meas[i] - H @ x)
        P = (np.eye(2 * d) - Kg @ H) @ P
    out = np.empty((K + 1, d)); std = np.empty(K + 1)
    xf, Pf = x.copy(), P.copy()
    out[0] = xf[:d]; std[0] = np.sqrt(np.trace(Pf[:d, :d]) / d)
    for k in range(1, K + 1):
        F = np.eye(2 * d); F[:d, d:] = dt * np.eye(d)
        Q = q * np.block([[dt ** 3 / 3.0 * np.eye(d), dt ** 2 / 2.0 * np.eye(d)],
                          [dt ** 2 / 2.0 * np.eye(d), dt * np.eye(d)]])
        xf = F @ xf; Pf = F @ Pf @ F.T + Q
        out[k] = xf[:d]
        std[k] = np.sqrt(np.trace(Pf[:d, :d]) / d)
    return out, std


def kalman_obstacles(truth_fns, t_now, K, dt, rng, n_hist=8, hist_dt=0.25,
                     meas_std=MEAS_STD, kappa=KAPPA):
    """Noisy past measurements -> Kalman -> forecast over the horizon with rho_k.
    rng is supplied by the caller (reproducibility)."""
    times = t_now - hist_dt * np.arange(n_hist - 1, -1, -1.0)
    out = []
    for fn in truth_fns:
        true_c = np.array([fn(t)[0] for t in times])
        true_r = np.array([fn(t)[1] for t in times])
        meas_c = true_c + rng.normal(0.0, meas_std, size=true_c.shape)
        meas_r = true_r + rng.normal(0.0, meas_std / 2.0, size=true_r.shape)
        fc, sc = kalman_cv_forecast(meas_c, times, K, dt, Q_POS, meas_std ** 2)
        fr, sr = kalman_cv_forecast(meas_r.reshape(-1, 1), times, K, dt, Q_RAD, (meas_std / 2.0) ** 2)
        rho = kappa * np.sqrt(sc ** 2 + sr ** 2)
        out.append(dict(centers=fc, radii=fr[:, 0], rho=rho))
    return out


def kalman_partial(truth_fns, nvalid, t_now, K, dt, rng):
    """Like kalman_obstacles, but each obstacle only has its nvalid latest measurements."""
    if nvalid is None:
        return kalman_obstacles(truth_fns, t_now, K, dt, rng)
    out = []
    for fn, nv in zip(truth_fns, nvalid):
        out += kalman_obstacles([fn], t_now, K, dt, rng, n_hist=int(max(nv, 1)))
    return out


def kalman_lagged(fn, nv, t_now, lag, n_out, dt, rng):
    """Constant-velocity Kalman from the measurements up to the LAST SIGHTING
    (t_now - lag * dt), extrapolated through the gap; returns a forecast dict starting at
    t_now with n_out + 1 points."""
    ob = kalman_obstacles([fn], t_now - lag * dt, lag + n_out, dt, rng, n_hist=int(max(nv, 1)))[0]
    return dict(centers=ob["centers"][lag:], radii=ob["radii"][lag:], rho=ob["rho"][lag:])


def fast_snapshot(truth_fns, t_now, rng, dt=0.25, nvalid=None):
    """FAST estimate of the current obstacle state for the safety layer.

    The forecasting estimator is deliberately smooth (small process noise, 8 samples)
    so long forecasts are stable, at the price of ~1-1.5 s lag after a sudden turn.
    The safety layer looks one step ahead and needs the opposite: follow the newest
    measurements closely. Same measurement noise as the forecasting layer."""
    centers, radii, vels = [], [], []
    for i, fn in enumerate(truth_fns):
        nh = FAST_HIST if nvalid is None else int(min(FAST_HIST, max(nvalid[i], 1)))
        times = t_now - dt * np.arange(nh - 1, -1, -1.0)
        true_c = np.array([fn(t)[0] for t in times])
        true_r = np.array([fn(t)[1] for t in times])
        meas_c = true_c + rng.normal(0.0, MEAS_STD, size=true_c.shape)
        meas_r = true_r + rng.normal(0.0, MEAS_STD / 2.0, size=true_r.shape)
        fc, _ = kalman_cv_forecast(meas_c, times, 1, dt, FAST_Q, MEAS_STD ** 2)
        fr, _ = kalman_cv_forecast(meas_r.reshape(-1, 1), times, 1, dt, FAST_Q, (MEAS_STD / 2.0) ** 2)
        centers.append(fc[0]); radii.append(float(fr[0, 0]))
        vels.append((fc[1] - fc[0]) / dt)
    return np.array(centers), np.array(radii), np.array(vels)
