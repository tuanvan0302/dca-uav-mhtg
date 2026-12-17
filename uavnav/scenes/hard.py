"""Hard scenario families: forced passages (generator version 3).

In the scenario matrix (uavnav.scenes.generator) the UAV can always keep a wide berth around
the moving objects, so a planner with honest (large) uncertainty tubes around constant-velocity
forecasts flies safely by being conservative. Here the UAV cannot: it flies through a tunnel
(two walls of pillars and a low ceiling) and the moving objects act inside the tunnel, so
it has to pass through the region they sweep. Passing cleanly needs to know where they will
be, not only a safe envelope around where they might be.

Families
  tunnel_patrol  patrol "curtains": at 3-4 stations along the tunnel, 1-2 patrol drones sweep
                 the tunnel from wall to wall at different heights
  tunnel_birds   territorial birds nesting close to the walls, alternating sides; their
                 detection radius leaves only a narrow lane along the opposite wall
  tunnel_mixed   2 curtains, 2 birds and a cooperative drone flying head-on
  gauntlet_patrol  no tunnel: 7-9 patrol drones every ~2 m along the path around cruise
                 altitude, crossing / vertical / diagonal axes (the pilot "patrol" suite
                 made random); with honest tubes there is no wide berth around all of them

Speed classes
  base   every behaviour parameter inside the ranges of the current world-model training
         scenes (patrol speed <= 2.2 m/s, period 4.5-8 s, bird dash <= 2.4 m/s)
  fast   faster patrols (period 2.8-4.5 s, up to 3.6 m/s) and birds (dash 2.6-3.2 m/s):
         outside the training ranges of the current model

Seeds: validation 0-999, test 1000-1999, demos >= 1_000_000 (as in the matrix).
"""
import numpy as np

from uavnav.agents import make_bird, make_patrol, make_pillar, make_yield
from uavnav.scenes import GOAL, START, T_MAX, Z_CRUISE, Scene

FAMILIES = ("tunnel_patrol", "tunnel_birds", "tunnel_mixed", "gauntlet_patrol")
SPEEDS = ("base", "fast")
GENERATOR_VERSION = 3

Z_FLOOR = 0.8
WALL_R = 0.65                 # wall pillar radius (inside the pillar radius range of the model)
WALL_STEP = 1.45              # wall pillar spacing: 0.15 m surface gap, not passable with a margin
TUNNEL_X = (2.5, 17.5)        # tunnel entrance / exit along x
LANE = (0.4, 0.8)             # width of the lane outside a bird's detection radius (m)

SPEED = {
    "base": dict(period=(4.5, 8.0), vmax_patrol=2.2, bird_vmax=(2.0, 2.4), bird_rdet=(2.0, 3.6)),
    "fast": dict(period=(2.8, 4.5), vmax_patrol=3.6, bird_vmax=(2.6, 3.2), bird_rdet=(2.0, 4.0)),
}


def _rng(family, speed, seed):
    return np.random.default_rng(np.random.SeedSequence([7, FAMILIES.index(family), SPEEDS.index(speed),
                                                         int(seed)]))


def _tunnel(rng):
    """Half width (wall axis), ceiling and mid height of a random tunnel."""
    w = rng.uniform(2.6, 3.1)
    h = rng.uniform(3.8, 4.6)
    return w, h, 0.5 * (Z_FLOOR + h)


def _walls(rng, w):
    out = []
    for x in np.arange(TUNNEL_X[0], TUNNEL_X[1] + 1e-9, WALL_STEP):
        for y in (-w, w):
            out.append(make_pillar(rng, float(x), y, r=WALL_R))
    return out


def _sweeper(rng, x, z, w, sp):
    """Patrol drone sweeping the tunnel from wall to wall at height z."""
    free = w - WALL_R
    tilt = rng.uniform(-0.15, 0.15)
    u = np.array([rng.uniform(-0.15, 0.15), 1.0, tilt])
    s = make_patrol(rng, x, 0.0, z, u=u)
    period = rng.uniform(*sp["period"])
    s["w"] = 2 * np.pi / period
    s["amp"] = float(min(free - 0.15, sp["vmax_patrol"] / s["w"]))
    s["phi"] = float(rng.uniform(0, 2 * np.pi))
    return s


def _curtains(rng, xs, w, h, zm, sp):
    out = []
    for x in xs:
        if rng.random() < 0.5:
            out.append(_sweeper(rng, x, zm + rng.uniform(-0.3, 0.3), w, sp))
        else:
            dz = rng.uniform(0.7, 0.9)
            out.append(_sweeper(rng, x, zm - dz, w, sp))
            out.append(_sweeper(rng, x + rng.uniform(-0.3, 0.3), zm + dz, w, sp))
    return out


def _birds(rng, xs, w, h, zm, sp, side=None):
    """Birds nesting close to a wall, alternating sides. The detection radius leaves a narrow
    lane along the opposite wall (lane width LANE m at the nest height, more by changing
    altitude): a UAV that knows the bird will dash keeps to the lane and is never chased; a
    UAV that sees a hovering bird flies down the middle and triggers the dash."""
    out = []
    side = rng.choice([-1.0, 1.0]) if side is None else side
    free = w - WALL_R
    lo, hi = sp["bird_rdet"]
    for x in xs:
        delta = rng.uniform(0.3, 0.6)                           # nest distance to the free wall edge
        y = side * (free - delta)
        far = 2 * free - delta - 0.5                            # nest -> lane edge 0.5 m from the far wall
        rdet = float(np.clip(far - rng.uniform(*LANE), lo, hi))
        b = make_bird(rng, [x, y, zm + rng.uniform(-0.3, 0.3)], zhi=h)
        b["vmax"] = float(rng.uniform(*sp["bird_vmax"])); b["rdet"] = rdet
        out.append(b)
        side = -side
    return out


def _axis3(rng):
    """Patrol oscillation axis: crossing / vertical / diagonal."""
    k = rng.integers(3)
    if k == 0:
        a = rng.uniform(-0.35, 0.35); return np.array([np.sin(a), np.cos(a), 0.0])
    if k == 1:
        a = rng.uniform(-0.3, 0.3); return np.array([np.sin(a), 0.0, np.cos(a)])
    b = rng.uniform(0.5, 1.05); s = rng.choice([-1.0, 1.0])
    return np.array([0.0, np.cos(b), s * np.sin(b)])


def _gauntlet(rng, sp):
    out = []
    n = int(rng.integers(7, 10))
    for x in np.linspace(2.8, 17.2, n) + rng.uniform(-0.3, 0.3, n):
        s = make_patrol(rng, float(x), rng.uniform(-0.8, 0.8), Z_CRUISE + rng.uniform(-1.2, 1.2), u=_axis3(rng))
        s["w"] = 2 * np.pi / rng.uniform(*sp["period"])
        s["amp"] = float(min(rng.uniform(1.6, 2.8), sp["vmax_patrol"] / s["w"]))
        s["phi"] = float(rng.uniform(0, 2 * np.pi))
        out.append(s)
    return out


def _stations(rng, n, lo=5.0, hi=15.0):
    edges = np.linspace(lo, hi, n + 1)
    return np.sort(rng.uniform(edges[:-1] + 0.4, edges[1:] - 0.4))


def make_scene(family, speed, seed):
    if family not in FAMILIES or speed not in SPEEDS:
        raise ValueError(f"unknown hard scene {family}/{speed}")
    rng = _rng(family, speed, seed)
    sp = SPEED[speed]
    if family == "gauntlet_patrol":
        meta = dict(type=family, level=speed, seed=int(seed), generator_version=GENERATOR_VERSION)
        return Scene(f"{family}_{speed}_{int(seed):07d}", _gauntlet(rng, sp), START.copy(), GOAL.copy(), T_MAX,
                     meta=meta)
    w, h, zm = _tunnel(rng)
    specs = _walls(rng, w)
    if family == "tunnel_patrol":
        specs += _curtains(rng, _stations(rng, int(rng.integers(3, 5))), w, h, zm, sp)
    elif family == "tunnel_birds":
        specs += _birds(rng, _stations(rng, int(rng.integers(4, 6)), 4.5, 16.0), w, h, zm, sp)
    else:
        xs = _stations(rng, 4)
        specs += _curtains(rng, xs[[0, 2]], w, h, zm, sp)
        specs += _birds(rng, xs[[1, 3]], w, h, zm, sp)
        v = rng.uniform(0.8, 1.4)
        specs.append(make_yield(rng, [rng.uniform(18.0, 22.0), rng.uniform(-0.5, 0.5), zm], [-v, 0.0, 0.0]))
    start = np.array([START[0], START[1], zm]); goal = np.array([GOAL[0], GOAL[1], zm])
    meta = dict(type=family, level=speed, seed=int(seed), generator_version=GENERATOR_VERSION,
                z_ceil=float(h), z_cruise=float(zm), tunnel_half_width=float(w))
    return Scene(f"{family}_{speed}_{int(seed):07d}", specs, start, goal, T_MAX, meta=meta)
