"""Obstacles with behaviour.

Each obstacle has a kind; kinds map to three observable classes:
  class 0 "passive":      static | constant velocity | patrol (oscillation) | pillar
  class 1 "cooperative":  flies at a preferred velocity, yields when the UAV approaches
  class 2 "territorial":  circles its nest, darts at the UAV when the UAV enters its
                          territory (hidden radius around the nest), returns afterwards

The class is assumed observable (output of a recognition module or Remote ID);
behaviour parameters (amplitude, period, detection radius, top speed, ...) are hidden.

Dynamics are vectorised over N obstacles so the same code drives the simulated
world (AgentWorld) and the ideal predictor that replays the true behaviour law.
"""

# Mô phỏng thế giới vật cản với các quy luật của nó
# Có 3 loại vật cản: không phản ứng khi gặp uav, phản ứng khi gặp uav - né hoặc tấn công
# Pillar là cột thẳng đứng chọc trời, uav không bay qua được khi bay cao vút lên, khoảng cách tính theo phương ngang
import numpy as np

STATIC, CONST_VEL, PATROL, YIELD, PURSUE, PILLAR = 0, 1, 2, 3, 4, 5
KIND_NAMES = {STATIC: "static", CONST_VEL: "constant_velocity", PATROL: "patrol",
              YIELD: "cooperative", PURSUE: "territorial", PILLAR: "pillar"}

CLASS_OF_KIND = np.array([0, 0, 0, 1, 2, 0])
N_CLASS = 3
# Largest acceleration (m/s^2) of each observable class: it bounds how far an obstacle bends away from the
# straight line between two forecast nodes. Passive objects cannot be told apart, so the class takes the value
# of its fastest member, the patrol drone: v_max * 2 pi / period_min = 3.6 * 2 pi / 2.8. Pillars do not move.
ACCEL_OF_CLASS = np.array([8.1, 3.5, 4.0])
H_SUB = 0.05          # obstacle integration step (s)
Z_LO, Z_HI = 0.8, 5.0

# Trả về (vecto đơn vị, độ dài) của x; nếu ||x|| = 0 thì trả về (0, 0)
def _unit(x, eps=1e-9):
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, eps), n[..., 0]

# Co vector x lại sao cho ||X|| <= m
def _clip_norm(x, m):
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    m = np.asarray(m, dtype=float)
    if m.ndim:
        m = m[..., None]
    return x * np.minimum(1.0, m / np.maximum(n, 1e-9))

# Cập nhật tất cả cùng một lúc
# Hàm nhận một list các dict mô tả các vật cản và trả về một dict chứa các mảng numpy đại diện cho trạng thái của tất cả các vật cản
def new_state(specs):
    """specs: list of per-obstacle dicts (see make_* below) -> array state."""
    N = len(specs)

    """
    kind, r: loại, bán kính
    c, v: tâm, vận tốc hiện tại
    vpref: vận tốc cho uav hợp tác
    c0: tâm gốc của vật cản tuần tra và hợp tác
    amp, w, phi, u: biên độ, tần số góc, pha, trục dao động của uav tuần tra
    vmax, rdet, lph, home: tốc độ tối đa, bán kính lãnh thổ, pha lượn, vị trí tổ của chim lãnh thổ
    ry: bán kính bắt đầu né của uav hợp tác
    zlo, zhi: biên độ cao của chim
    chase: trạng thái ẩn, đang truy đuổi hay không
    """
    S = dict(kind=np.array([s["kind"] for s in specs], dtype=int),
             r=np.array([s["r"] for s in specs], dtype=float),
             c=np.array([s["c"] for s in specs], dtype=float).reshape(N, 3),
             v=np.array([s.get("v", np.zeros(3)) for s in specs], dtype=float).reshape(N, 3),
             vpref=np.array([s.get("vpref", np.zeros(3)) for s in specs], dtype=float).reshape(N, 3),
             c0=np.array([s.get("c0", s["c"]) for s in specs], dtype=float).reshape(N, 3),
             amp=np.array([s.get("amp", 0.0) for s in specs], dtype=float),
             w=np.array([s.get("w", 0.0) for s in specs], dtype=float),
             phi=np.array([s.get("phi", 0.0) for s in specs], dtype=float),
             u=np.array([s.get("u", np.zeros(3)) for s in specs], dtype=float).reshape(N, 3),
             vmax=np.array([s.get("vmax", 2.0) for s in specs], dtype=float),
             rdet=np.array([s.get("rdet", 3.5) for s in specs], dtype=float),
             ry=np.array([s.get("ry", 3.0) for s in specs], dtype=float),
             home=np.array([s.get("c", np.zeros(3)) for s in specs], dtype=float).reshape(N, 3),
             lph=np.array([s.get("lph", 0.0) for s in specs], dtype=float),
             zlo=np.array([s.get("zlo", Z_LO) for s in specs], dtype=float),
             zhi=np.array([s.get("zhi", Z_HI) for s in specs], dtype=float),
             chase=np.zeros(N, dtype=bool))
    # patrol: initial position/velocity from the closed-form solution at t = 0
    m = S["kind"] == PATROL
    if m.any():
        S["c"][m], S["v"][m] = _patrol_at(S, m, 0.0)
    return S

# Sao chép trạng thái của vật
def copy_state(S, reps=1):
    """Copy the state (optionally tiled reps times along the obstacle axis)."""
    return {k: (np.tile(v, (reps,) + (1,) * (v.ndim - 1)) if reps > 1 else v.copy())
            for k, v in S.items()}


def _patrol_at(S, m, t):
    ph = S["w"][m] * t + S["phi"][m]
    c = S["c0"][m] + (S["amp"][m] * np.sin(ph))[:, None] * S["u"][m]
    v = (S["amp"][m] * S["w"][m] * np.cos(ph))[:, None] * S["u"][m]
    return c, v


################### Luật hành vi của vật cản ###################
"""
Miêu tả hành vi của vật cản
1. Uav hợp tác (YIELD)
- Vật cản bay theo tốc độ ưu tiên (vpref), và né ngang nếu uav đang tiến lại gần, cụ thể là né sang trái
2. Chim bảo vệ lãnh thổ
- Khi uav tiến vào lãnh thổ (bán kính rdet), chim sẽ bay về phía uav, nhưng không ra khỏi lãnh thổ quá rdet + 0.3 m, ra ngoài lãnh thổ thì vận tốc giảm dần
- Lượn quanh tổ khi không có uav trong lãnh thổ, lượng theo đường tròn
"""

"""
Với mỗi vật cản, UAV được biết những gì, và những thành phần nào là ẩn và cần được dự đoán?


"""
def agent_step(S, t, h, p_uav, v_uav):
    """Integrate every obstacle by h seconds. p_uav, v_uav: (N, 3) or (3,)."""
    kind, c, v = S["kind"], S["c"], S["v"]
    N = len(kind)
    p_uav = np.broadcast_to(p_uav, (N, 3)); v_uav = np.broadcast_to(v_uav, (N, 3))
    a = np.zeros((N, 3))
    d = c - p_uav
    dhat, dist = _unit(d)

    # --- cooperative: track the preferred velocity, sidestep while the UAV is closing in
    m = kind == YIELD
    if m.any():
        # Phát hiện đang lại gần
        vrel = v[m] - v_uav[m]
        closing = -np.sum(dhat[m] * vrel, axis=1)
        e, _ = _unit(vrel)
        e[:, 2] = 0.0
        e, _ = _unit(e)
        n = d[m] - np.sum(d[m] * e, axis=1, keepdims=True) * e     # side of the UAV path the obstacle is on
        n[:, 2] = 0.0
        nn = np.linalg.norm(n, axis=1)
        perp = np.stack([-e[:, 1], e[:, 0], np.zeros(len(e))], axis=1)
        n = np.where(nn[:, None] > 0.05, n / np.maximum(nn, 1e-9)[:, None], perp)
        gain = np.clip((S["ry"][m] - dist[m]) / np.maximum(S["ry"][m] - S["r"][m] - 0.5, 0.3), 0.0, 1.0)
        gain = gain * (closing > -0.2)
        am = 1.5 * (S["vpref"][m] - v[m]) + 4.0 * gain[:, None] * n
        am[:, 2] += 2.0 * (S["c0"][m, 2] - c[m, 2]) - 1.5 * v[m, 2]
        a[m] = _clip_norm(am, 3.5)

    # --- territorial: circle the nest; when the UAV is within rdet of the NEST, dart at it
    #     without leaving the nest by more than rdet + 0.3 m; return once the UAV is
    #     farther than rdet + 0.8 m from the nest.
    m = kind == PURSUE
    if m.any():
        idx = np.where(m)[0]
        dh = np.linalg.norm(p_uav[idx] - S["home"][idx], axis=1)
        ch = np.where(S["chase"][idx], dh < S["rdet"][idx] + 0.8, dh < S["rdet"][idx])
        S["chase"][idx] = ch
        tgt = p_uav[idx] + 0.3 * v_uav[idx]
        off = _clip_norm(tgt - S["home"][idx], S["rdet"][idx] + 0.3)
        tgt = S["home"][idx] + off
        u_t, dt_ = _unit(tgt - c[idx])
        a_ch = 3.0 * (S["vmax"][idx, None] * np.minimum(1.0, dt_ / 0.5)[:, None] * u_t - v[idx])
        om = 2.5
        ph = om * t + S["lph"][idx]
        lo = S["home"][idx] + 0.2 * np.stack([np.cos(ph), np.sin(ph), np.zeros(len(idx))], axis=1)
        dlo = 0.2 * om * np.stack([-np.sin(ph), np.cos(ph), np.zeros(len(idx))], axis=1)
        a_lo = 6.0 * (lo - c[idx]) + 4.0 * (dlo - v[idx])
        a[idx] = _clip_norm(np.where(ch[:, None], a_ch, a_lo), 4.0)

    v_new = v + h * a
    vm = np.where(kind == PURSUE, S["vmax"], 2.5)
    v_new = _clip_norm(v_new, vm)
    v_new[(kind == STATIC) | (kind == PILLAR)] = 0.0
    c_new = c + h * v_new
    # constant velocity: exact integration
    m = kind == CONST_VEL
    c_new[m] = c[m] + h * v[m]; v_new[m] = v[m]
    # patrol: closed-form solution in time
    m = kind == PATROL
    if m.any():
        c_new[m], v_new[m] = _patrol_at(S, m, t + h)
    lim = (kind == PURSUE)
    c_new[lim, 2] = np.clip(c_new[lim, 2], S["zlo"][lim], S["zhi"][lim])
    S["c"], S["v"] = c_new, v_new
    return S

"""
Tạo thế giới mô phỏng 
+ với các vật cản, cập nhật trạng thái của chúng theo thời gian, và lưu lại lịch sử vị trí để có thể truy vấn vị trí thực tại bất kỳ thời điểm nào trong quá khứ
+ với uav
"""
class AgentWorld:
    """The simulated world: steps together with the UAV and records a fine history
    so the true position at any past time can be queried (noisy measurements,
    estimators, clearance)."""

    def __init__(self, specs):
        self.S = new_state(specs)
        self.t = 0.0
        self.c_init = self.S["c"].copy()
        self.v_init = self.S["v"].copy()
        self.rec = [self.S["c"].copy()]
        self.cls = CLASS_OF_KIND[self.S["kind"]]
        self.r = self.S["r"].copy()
        self.vert = self.S["kind"] == PILLAR      # pillar: horizontal distance

    # Lấy ra vị trí trung bình của uav trong 1 khoảng thời gian dt, và cập nhật trạng thái của vật cản theo thời gian dt
    def advance(self, dt, p, v, p_new, v_new):
        n = int(round(dt / H_SUB))
        for j in range(n):
            al = (j + 0.5) / n
            agent_step(self.S, self.t, H_SUB, p + al * (p_new - p), v + al * (v_new - v))
            self.t += H_SUB
            self.rec.append(self.S["c"].copy())

    # Tra vị trí của vật i tại thời điểm t
    def pos(self, i, t):
        if t <= 0.0:
            if self.S["kind"][i] == PATROL:
                m = np.zeros(len(self.r), dtype=bool); m[i] = True
                return _patrol_at(self.S, m, t)[0][0]
            return self.c_init[i] + t * self.v_init[i]
        x = t / H_SUB
        k = int(np.floor(x))
        if k >= len(self.rec) - 1:
            return self.rec[-1][i] + (t - (len(self.rec) - 1) * H_SUB) * self.S["v"][i]
        f = x - k
        return (1 - f) * self.rec[k][i] + f * self.rec[k + 1][i]

    def path(self, t0, dt):
        """Recorded centers at t0, t0 + H_SUB, .., t0 + dt: (n + 1, M, 3); straight lines in between."""
        k, n = int(round(t0 / H_SUB)), int(round(dt / H_SUB))
        return np.array(self.rec[k:k + n + 1])

    def accel_bounds(self):
        """Acceleration bound of every obstacle, from its observable class (pillars: 0)."""
        return np.where(self.vert, 0.0, ACCEL_OF_CLASS[self.cls])

    def truth_fns(self):
        """Per obstacle: t -> (true center, true radius)."""
        return [(lambda i: (lambda t: (self.pos(i, t), float(self.r[i]))))(i)
                for i in range(len(self.r))]


# ---------------------------------------------------------------- obstacle factories
def make_patrol(rng, x, y0=None, z=None, u=None):
    period = rng.uniform(4.5, 8.0); w = 2 * np.pi / period
    amp = min(rng.uniform(1.6, 2.8), 2.2 / w)
    ang = rng.uniform(-0.35, 0.35)
    if u is None:
        u = np.array([np.sin(ang), np.cos(ang), 0.0])
    else:                                        # given oscillation axis (may have a vertical part)
        u = np.asarray(u, float) / np.linalg.norm(u)
    c0 = np.array([x, rng.uniform(-0.6, 0.6) if y0 is None else y0,
                   rng.uniform(1.3, 1.7) if z is None else z])
    return dict(kind=PATROL, r=rng.uniform(0.4, 0.6), c=c0, c0=c0, amp=amp, w=w,
                phi=rng.uniform(0, 2 * np.pi), u=u)


def make_yield(rng, c, vpref):
    c = np.asarray(c, dtype=float)
    return dict(kind=YIELD, r=rng.uniform(0.4, 0.55), c=c, c0=c.copy(), v=np.asarray(vpref, float),
                vpref=np.asarray(vpref, float), ry=rng.uniform(2.6, 3.4))


def make_bird(rng, c, zhi=None):
    c = np.asarray(c, dtype=float)
    d = dict(kind=PURSUE, r=rng.uniform(0.35, 0.5), c=c, vmax=rng.uniform(1.6, 2.2),
             rdet=rng.uniform(2.0, 2.8), lph=rng.uniform(0, 2 * np.pi))
    if zhi is not None:
        d["zhi"] = zhi
    return d


def make_pillar(rng, x, y, r=None):
    """Pillar at (x, y); the stored z of its 'center' is not used."""
    return dict(kind=PILLAR, r=rng.uniform(0.4, 0.7) if r is None else r, c=np.array([x, y, 5.0]))


def make_static(rng, c, r=None):
    return dict(kind=STATIC, r=rng.uniform(0.45, 0.65) if r is None else r, c=np.asarray(c, float))


def make_const_vel(rng, c, v):
    return dict(kind=CONST_VEL, r=rng.uniform(0.4, 0.6), c=np.asarray(c, float), v=np.asarray(v, float))
