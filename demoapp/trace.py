"""One logged episode, with helpers to read it at any playback time (linear interpolation
between the 0.25 s control steps, so playback at 30 fps is smooth).

A flight ends at its first contact: every reading after that time returns the state at the
contact (the simulation flies on after a contact, which is not physical)."""
import numpy as np

from demoapp.config import KIND_LABEL


class RunResult:
    def __init__(self, d):
        self.key = d["key"]
        self.t, self.p, self.clear = d["t"], d["p"], d["clear"]          # (N+1,), last = end of the episode
        self.obs_c, self.vis, self.hd = d["obs_c"], d["vis"], d["hd"]    # per step (N, ...)
        self.mem, self.mem_c = d["mem"], d["mem_c"]
        self.plan, self.coarse_paths, self.coarse_start = d["plan"], d["coarse_paths"], d["coarse_start"]
        self.fc, self.fc_idx = d["fc"], d["fc_idx"]
        self.summary = d["summary"]
        self.stop_t = d.get("stop_t")
        self.dt = float(self.t[1] - self.t[0]) if len(self.t) > 1 else 0.25
        self.ever = np.logical_or.accumulate(self.vis, axis=0) if len(self.vis) else self.vis
        end = self.end
        keep = self.t < end - 1e-9                      # clearance over the flight, closed at its end
        c_end = 0.0 if self.stop_t is not None else float(self.clear[-1])
        self._ts = np.r_[self.t[keep], end]
        self._cs = np.r_[self.clear[keep], c_end]
        path = self.path_until(end)
        self.length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())

    # ---- whole-episode facts
    @property
    def n(self):
        return len(self.obs_c)

    @property
    def end(self):
        """End of the flight: first contact, goal or time-out."""
        return float(self.stop_t) if self.stop_t is not None else float(self.t[-1])

    @property
    def reached(self):
        return bool(self.summary["reached"])

    @property
    def contact(self):
        return self.summary.get("contact")

    @property
    def contact_t(self):
        """Time of the first touch (the simulation reports the end of that control step)."""
        return None if self.contact is None else self.end

    @property
    def min_clearance(self):
        """Smallest clearance of the flight (0 when it ends on a contact)."""
        return float(self._cs.min())

    @property
    def mean_speed(self):
        return self.length / max(self.end, 1e-9)

    def series(self):
        """(times, clearance) of the flight, for the clearance strip."""
        return self._ts, self._cs

    # ---- state at a playback time (clamped to the end of the flight)
    def step(self, t):
        """Control step in effect at time t (index into the per-step arrays)."""
        t = min(t, self.end)
        return int(np.clip(np.floor(t / self.dt + 1e-9), 0, self.n - 1))

    def _ia(self, t, rows):
        x = np.clip(min(t, self.end), 0.0, self.dt * (rows - 1)) / self.dt
        i = int(min(np.floor(x), rows - 2)) if rows > 1 else 0
        return i, float(x - i)

    def uav_at(self, t):
        i, a = self._ia(t, len(self.p))
        return self.p[i] if len(self.p) < 2 else (1 - a) * self.p[i] + a * self.p[i + 1]

    def obs_at(self, t):
        i, a = self._ia(t, self.n)
        return self.obs_c[i] if self.n < 2 else (1 - a) * self.obs_c[i] + a * self.obs_c[i + 1]

    def clear_at(self, t):
        return float(np.interp(min(t, self.end), self._ts, self._cs))

    def min_clear_until(self, t):
        t = min(t, self.end)
        return float(min(self._cs[self._ts <= t].min(), self.clear_at(t)))

    def path_until(self, t):
        i, _ = self._ia(t, len(self.p))
        return np.vstack([self.p[:i + 1], self.uav_at(t)[None]])

    def heading_at(self, t, window=0.5):
        """Unit horizontal heading (smoothed over +-window s of the flown path)."""
        t = min(t, self.end)
        a, b = self.uav_at(max(0.0, t - window)), self.uav_at(t + window)
        h = (b - a)[:2]
        n = np.linalg.norm(h)
        if n < 0.05:
            return self.hd[self.step(t)][:2]
        return h / n

    def hit_by(self, t):
        return self.contact_t is not None and t >= self.contact_t - 1e-9

    def status(self, t):
        """(state, text): state in flying | hit | goal | timeout."""
        if self.hit_by(t):
            kind = KIND_LABEL.get(self.contact["kind"], self.contact["kind"])
            return "hit", f"Hit {kind} · {self.contact_t:.2f} s"
        if t >= self.end - 1e-9:
            return ("goal", f"Reached goal · {self.end:.1f} s") if self.reached else \
                   ("timeout", f"Timed out · {self.end:.0f} s")
        return "flying", "Flying"

    def outcome(self):
        """Final outcome text for the results."""
        return self.status(self.end)[1]

    def forecast(self, t):
        """Forecasts DCA used at time t: (ids, centers (M, K+1, 3) aligned so index 0 = now, rho), or None."""
        s = self.step(t)
        j = int(self.fc_idx[s]) if len(self.fc_idx) else -1
        if j < 0:
            return None
        e = self.fc[j]
        off = s - int(e["start"])
        return e["ids"], [np.asarray(c)[max(0, off):] for c in e["centers"]], [np.asarray(r)[max(0, off):] for r in e["rho"]]

    def plan_at(self, t):
        return self.plan[self.step(t)]

    def coarse_at(self, t):
        s = self.step(t)
        c = self.coarse_paths.get(int(self.coarse_start[s]))
        if c is None or len(c) == 0:
            return None
        return c[max(0, s - int(self.coarse_start[s])):]

    def memory_at(self, t):
        """(mask, centers) of hidden obstacles kept in memory at time t, or None."""
        if self.mem is None:
            return None
        s = self.step(t)
        return self.mem[s], self.mem_c[s]
