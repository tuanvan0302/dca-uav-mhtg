"""Pilot scenes: the four early test suites (6 scenes each) used before the scenario
matrix existed. They were used to tune parameters, so they are NOT a test set; they
serve as regression and development scenes.

Suites:
  patrol       8 patrol drones along the path around cruise altitude, horizontal /
               vertical / diagonal oscillation axes
  cooperative  8 cooperative drones at various altitudes: 4 head-on, 4 crossing
  territorial  5 territorial birds with nests above or below cruise altitude, inside a
               corridor of two pillar rows (y = +-4.5)
  mixed        3 patrols (3D axes), 3 cooperative drones, 2 birds, 4 pillars near the
               path, 2 floating static objects at different altitudes
"""
import numpy as np

from uavnav.agents import make_bird, make_patrol, make_pillar, make_static, make_yield
from uavnav.scenes import Z_CEIL, Scene

SUITES = ("patrol", "cooperative", "territorial", "mixed")
N_SCENES = 6
# Fixed per-suite seed offsets: scene i of a suite uses seed offset + i.
_SEED_OFFSET = {"patrol": 17000, "cooperative": 18000, "territorial": 19000, "mixed": 19500}


def _axis3(rng):
    """Patrol oscillation axis: crossing / vertical / diagonal."""
    k = rng.integers(3)
    if k == 0:
        a = rng.uniform(-0.35, 0.35); return np.array([np.sin(a), np.cos(a), 0.0])
    if k == 1:
        a = rng.uniform(-0.3, 0.3); return np.array([np.sin(a), 0.0, np.cos(a)])
    b = rng.uniform(0.5, 1.05); s = rng.choice([-1.0, 1.0])
    return np.array([0.0, np.cos(b), s * np.sin(b)])


def patrol_specs(seed):
    rng = np.random.default_rng(_SEED_OFFSET["patrol"] + seed)
    specs = []
    for x in 2.5 + 2.2 * np.arange(8) + rng.uniform(-0.3, 0.3, 8):
        specs.append(make_patrol(rng, x, rng.uniform(-0.8, 0.8), rng.uniform(3.8, 6.2), u=_axis3(rng)))
    return specs


def cooperative_specs(seed):
    rng = np.random.default_rng(_SEED_OFFSET["cooperative"] + seed)
    specs = []
    for _ in range(4):
        sp = rng.uniform(0.9, 1.4)
        specs.append(make_yield(rng, [rng.uniform(16.0, 26.0), rng.uniform(-0.8, 0.8),
                                      rng.uniform(3.6, 6.4)], [-sp, 0.0, 0.0]))
    for x in (4.0, 8.0, 12.0, 16.0):
        x += rng.uniform(-0.5, 0.5)
        sgn = rng.choice([-1.0, 1.0]); sp = rng.uniform(0.8, 1.3)
        tc = x / 1.3 + rng.uniform(-0.8, 0.8)
        specs.append(make_yield(rng, [x, sgn * sp * tc, rng.uniform(3.6, 6.4)], [0.0, -sgn * sp, 0.0]))
    return specs


def territorial_specs(seed):
    rng = np.random.default_rng(_SEED_OFFSET["territorial"] + seed)
    specs = []
    side = rng.choice([-1.0, 1.0])
    for x in (3.5, 7.0, 10.5, 14.0, 17.0):
        specs.append(make_bird(rng, [x + rng.uniform(-0.4, 0.4), side * rng.uniform(0.3, 1.0),
                                     rng.uniform(3.5, 7.0)], zhi=Z_CEIL))
        side = -side
    for x in np.arange(1.5, 19.01, 2.5):
        for y in (-4.5, 4.5):
            specs.append(make_pillar(rng, x, y, r=0.5))
    return specs


def mixed_specs(seed):
    rng = np.random.default_rng(_SEED_OFFSET["mixed"] + seed)
    specs = [make_patrol(rng, x + rng.uniform(-0.4, 0.4), rng.uniform(-0.8, 0.8), rng.uniform(3.8, 6.2),
                         u=_axis3(rng)) for x in (3.0, 10.0, 16.5)]
    for _ in range(2):
        sp = rng.uniform(0.9, 1.3)
        specs.append(make_yield(rng, [rng.uniform(17.0, 24.0), rng.uniform(-0.8, 0.8),
                                      rng.uniform(3.6, 6.4)], [-sp, 0.0, 0.0]))
    x = 12.0 + rng.uniform(-0.5, 0.5); sgn = rng.choice([-1.0, 1.0]); sp = rng.uniform(0.8, 1.2)
    specs.append(make_yield(rng, [x, sgn * sp * (x / 1.3), rng.uniform(3.6, 6.4)], [0.0, -sgn * sp, 0.0]))
    for x in (6.5, 13.5):
        specs.append(make_bird(rng, [x + rng.uniform(-0.4, 0.4), rng.uniform(-1.0, 1.0),
                                     rng.uniform(3.5, 7.0)], zhi=Z_CEIL))
    for x in (5.0, 8.5, 12.0, 18.0):
        specs.append(make_pillar(rng, x + rng.uniform(-0.4, 0.4), rng.choice([-1, 1]) * rng.uniform(1.2, 2.2)))
    for z in (2.5, 7.5):
        specs.append(make_static(rng, [rng.uniform(4.0, 16.0), rng.uniform(-1.5, 1.5), z]))
    return specs


_BUILDERS = {"patrol": patrol_specs, "cooperative": cooperative_specs,
             "territorial": territorial_specs, "mixed": mixed_specs}


def pilot_scene(suite, index):
    """Pilot scene `pilot_<suite>_<index>`."""
    return Scene(name=f"pilot_{suite}_{index}", specs=_BUILDERS[suite](int(index)))


def all_pilot_scenes():
    return [pilot_scene(s, i) for s in SUITES for i in range(N_SCENES)]
