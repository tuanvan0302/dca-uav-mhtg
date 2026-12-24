"""Forced-passage scenario families with varied geometry (generator version 4, step P11).

Question of this generator: in which scenes does forecasting the obstacles matter? Every family
except the control makes the UAV cross a region swept by objects that change direction within the
4 s horizon. Behaviour parameters stay inside the training ranges of the released world model
(generator.BEHAVIOUR_RANGES), so difficulty comes from geometry and number of encounters only.

Families
  dense_tunnel     tunnel with 5-6 patrol curtains (hard.py has 3-4)
  long_tunnel      40 m tunnel with 7-9 curtains
  lift_tunnel      tunnel, patrol drones moving up and down (2 side by side per station)
  weave_tunnel     tunnel, patrol drones on crossing / vertical / diagonal axes
  gates            4 walls of pillars across the path, each with one opening swept by a patrol drone
  slalom           half walls from alternating sides, a patrol drone in every free half
  canopy           pillar forest under a low ceiling, 8-10 patrol drones, no side walls
  swarm            open sides, low ceiling, 12-14 patrol drones in three lanes
  busy_tunnel      tunnel with 3 curtains, 1 bird, 1 head-on cooperative drone
  crossing_tunnel  CONTROL: drones flying straight at constant velocity across a pillar avenue;
                   the Kalman forecast is already right, so no benefit is expected

The same (family, seed) always gives the same scene. Seeds: development 0-999, test 1000-1999.
"""
import numpy as np

from uavnav.agents import make_const_vel, make_patrol, make_pillar, make_yield
from uavnav.scenes import START, Scene
from uavnav.scenes.hard import SPEED, WALL_R, WALL_STEP, Z_FLOOR, _axis3, _birds, _curtains, _stations, _tunnel

FAMILIES = ("dense_tunnel", "long_tunnel", "lift_tunnel", "weave_tunnel", "gates", "slalom", "canopy", "swarm",
            "busy_tunnel", "crossing_tunnel")
CONTROL = ("crossing_tunnel",)
GENERATOR_VERSION = 4
BASE = SPEED["base"]


def _rng(family, seed):
    return np.random.default_rng(np.random.SeedSequence([11, FAMILIES.index(family), int(seed)]))


def _walls(rng, w, x0, x1):
    return [make_pillar(rng, float(x), y, r=WALL_R) for x in np.arange(x0, x1 + 1e-9, WALL_STEP) for y in (-w, w)]


def _patrol(rng, x, y, z, u, amp_max):
    """Patrol drone with period and speed inside the training ranges and amplitude <= amp_max."""
    s = make_patrol(rng, float(x), float(y), float(z), u=u)
    s["w"] = 2 * np.pi / rng.uniform(*BASE["period"])
    s["amp"] = float(min(rng.uniform(1.6, 2.8), amp_max, BASE["vmax_patrol"] / s["w"]))
    return s


def _lifts(rng, xs, w, h, zm):
    out = []
    for x in xs:
        side = rng.choice([-1.0, 1.0])
        for y in (side * rng.uniform(0.5, 0.9), -side * rng.uniform(0.5, 0.9)):
            out.append(_patrol(rng, x + rng.uniform(-0.3, 0.3), y, zm, [0.0, 0.0, 1.0], 0.5 * (h - Z_FLOOR) - 0.4))
    return out


def _row(rng, x, y0, y1):
    """Pillars closing the segment y0..y1 (surface to surface) at x."""
    n = max(1, int(np.ceil((y1 - y0) / (2 * WALL_R + 0.15))))
    ys = np.linspace(y0 + WALL_R, y1 - WALL_R, n) if n > 1 else [0.5 * (y0 + y1)]
    return [make_pillar(rng, float(x), float(y), r=WALL_R) for y in ys]


def _gates(rng, zm):
    out = []
    for x in _stations(rng, 4, 3.5, 17.0):
        yo, half = rng.uniform(-1.5, 1.5), rng.uniform(1.5, 1.9)
        out += _row(rng, x, -7.0, yo - half) + _row(rng, x, yo + half, 7.0)
        out.append(_patrol(rng, x + rng.choice([-1.0, 1.0]) * rng.uniform(1.2, 1.5), yo, zm + rng.uniform(-0.3, 0.3),
                           [0.0, 1.0, 0.0], 2.4))
    return out


def _slalom(rng, zm):
    out, side = [], rng.choice([-1.0, 1.0])
    for x in _stations(rng, 5, 3.5, 17.0):
        edge = rng.uniform(-0.2, 0.4)                       # the half wall reaches past the axis by `edge`
        y0, y1 = (-4.0, edge) if side < 0 else (-edge, 4.0)
        out += _row(rng, x, y0, y1)
        out.append(_patrol(rng, x + rng.uniform(-0.3, 0.3), -side * 2.2, zm + rng.uniform(-0.3, 0.3),
                           [0.0, 1.0, 0.0], 1.2))
        side = -side
    return out + _walls(rng, 4.6, 2.5, 17.5)


def _forest(rng, n, gap=2.2):
    out = []
    for _ in range(2000):
        if len(out) >= n:
            break
        x, y, r = rng.uniform(3.0, 17.0), rng.uniform(-5.0, 5.0), rng.uniform(0.45, 0.7)
        if all(np.hypot(x - q["c"][0], y - q["c"][1]) - r - q["r"] >= gap for q in out):
            out.append(make_pillar(rng, x, y, r=r))
    return out


def make_scene(family, seed):
    if family not in FAMILIES:
        raise ValueError(f"unknown passage scene {family}")
    rng = _rng(family, seed)
    w, h, zm = _tunnel(rng)
    length, t_max = 20.0, 60.0
    if family == "dense_tunnel":
        specs = _walls(rng, w, 2.5, 17.5) + _curtains(rng, _stations(rng, int(rng.integers(5, 7)), 4.0, 16.5), w, h,
                                                      zm, BASE)
    elif family == "long_tunnel":
        length, t_max = 40.0, 100.0
        specs = _walls(rng, w, 2.5, 37.5) + _curtains(rng, _stations(rng, int(rng.integers(7, 10)), 5.0, 36.0), w, h,
                                                      zm, BASE)
    elif family == "lift_tunnel":
        specs = _walls(rng, w, 2.5, 17.5) + _lifts(rng, _stations(rng, int(rng.integers(4, 6)), 4.0, 16.5), w, h, zm)
    elif family == "weave_tunnel":
        specs = _walls(rng, w, 2.5, 17.5)
        for x in np.linspace(4.0, 16.0, int(rng.integers(6, 8))) + rng.uniform(-0.3, 0.3):
            u = _axis3(rng)
            amp = min((w - WALL_R - 0.15) / max(abs(u[1]), 1e-6), (0.5 * (h - Z_FLOOR) - 0.3) / max(abs(u[2]), 1e-6))
            specs.append(_patrol(rng, x, rng.uniform(-0.3, 0.3) * (abs(u[1]) < 0.3), zm, u, amp))
    elif family == "gates":
        specs = _gates(rng, zm)
    elif family == "slalom":
        specs = _slalom(rng, zm)
    elif family in ("canopy", "swarm"):
        specs = _forest(rng, 8) if family == "canopy" else []
        n = int(rng.integers(8, 11)) if family == "canopy" else int(rng.integers(12, 15))
        lanes = rng.permutation(np.arange(n) % 3) - 1
        for x, lane in zip(np.linspace(3.0, 17.0, n) + rng.uniform(-0.3, 0.3, n), lanes):
            a = rng.uniform(-0.6, 0.6)
            specs.append(_patrol(rng, x, 2.2 * lane + rng.uniform(-0.4, 0.4), zm + rng.uniform(-0.8, 0.8),
                                 [np.sin(a), np.cos(a), rng.uniform(-0.15, 0.15)], 2.8))
    elif family == "busy_tunnel":
        xs = _stations(rng, 4)
        specs = _walls(rng, w, 2.5, 17.5) + _curtains(rng, xs[[0, 1, 3]], w, h, zm, BASE)
        specs += _birds(rng, xs[[2]], w, h, zm, BASE)
        specs.append(make_yield(rng, [rng.uniform(18.0, 22.0), rng.uniform(-0.5, 0.5), zm],
                                [-rng.uniform(0.8, 1.4), 0.0, 0.0]))
    else:                                                   # crossing_tunnel: gaps in the walls let drones through
        specs = [make_pillar(rng, float(x), y, r=WALL_R) for x in np.arange(2.5, 17.6, 3.0) for y in (-w, w)]
        for x in np.arange(4.0, 17.0, 3.0):
            for _ in range(2):
                sp, side = rng.uniform(0.8, 1.8), rng.choice([-1.0, 1.0])
                t_cross = x / 2.0 + rng.normal(0.0, 1.0)     # near the arrival of a UAV flying at 2 m/s
                specs.append(make_const_vel(rng, [x + rng.uniform(-0.3, 0.3), side * sp * t_cross,
                                                  zm + rng.uniform(-0.8, 0.8)], [0.0, -side * sp, 0.0]))
    meta = dict(type=family, level="base", seed=int(seed), generator_version=GENERATOR_VERSION, z_ceil=float(h),
                z_cruise=float(zm))
    return Scene(f"{family}_{int(seed):07d}", specs, np.array([START[0], START[1], zm]),
                 np.array([length, 0.0, zm]), t_max, meta=meta)
