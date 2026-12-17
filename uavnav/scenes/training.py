"""Random scene distribution used to generate world-model training and calibration data.

It is a different generator from any evaluation scene: random layout, random number of
obstacles and mix of kinds, behaviour parameters drawn from wider ranges.
"""
import numpy as np

from uavnav.agents import (make_bird, make_const_vel, make_patrol, make_pillar, make_static,
                           make_yield)
from uavnav.scenes import Z_CEIL


def training_scene(rng):
    """5-12 obstacles of every kind in a 20 x 10 x 9 m block, 3D patrol axes,
    bird nests at any altitude."""
    n = rng.integers(5, 13)
    specs = []
    for _ in range(n):
        k = rng.choice(6, p=[0.08, 0.12, 0.25, 0.22, 0.25, 0.08])
        c = np.array([rng.uniform(1.5, 19.5), rng.uniform(-5.0, 5.0), rng.uniform(1.5, 8.5)])
        if k == 0:
            specs.append(make_static(rng, c))
        elif k == 1:
            d = rng.normal(size=3); d[2] *= 0.5; d /= np.linalg.norm(d)
            specs.append(make_const_vel(rng, c, rng.uniform(0.3, 1.8) * d))
        elif k == 2:
            d = rng.normal(size=3); d /= np.linalg.norm(d)
            specs.append(make_patrol(rng, c[0], c[1], np.clip(c[2], 3.0, 7.0), u=d))
        elif k == 3:
            ang = rng.uniform(0, 2 * np.pi); sp = rng.uniform(0.5, 1.6)
            s = make_yield(rng, c, [sp * np.cos(ang), sp * np.sin(ang), 0.0])
            s["ry"] = rng.uniform(2.2, 3.8)
            specs.append(s)
        elif k == 4:
            s = make_bird(rng, c, zhi=Z_CEIL)
            s["vmax"] = rng.uniform(1.4, 2.4); s["rdet"] = rng.uniform(2.0, 3.6)
            specs.append(s)
        else:
            specs.append(make_pillar(rng, c[0], c[1]))
    return specs


# ---------------------------------------------------------------- version 2 (step P7.3)
# Wider behaviour ranges for the second world model (faster patrol drones and birds,
# faster constant-velocity drones, birds under a low ceiling), more patrol drones and
# birds, and obstacles at every altitude of the flight band.
BEHAVIOUR_RANGES_V2 = dict(patrol_period=(2.8, 8.0), patrol_amp=(1.2, 2.8), patrol_speed_max=3.6,
                           const_vel_speed=(0.3, 2.5), yield_speed=(0.5, 1.6), yield_ry=(2.2, 3.8),
                           bird_vmax=(1.4, 3.2), bird_rdet=(2.0, 4.0), bird_zhi=(3.5, 10.0))


def training_scene_v2(rng):
    """5-12 obstacles in a 20 x 10 x 9 m block, behaviour parameters from BEHAVIOUR_RANGES_V2."""
    B = BEHAVIOUR_RANGES_V2
    n = rng.integers(5, 13)
    specs = []
    for _ in range(n):
        k = rng.choice(6, p=[0.06, 0.12, 0.30, 0.18, 0.28, 0.06])
        c = np.array([rng.uniform(1.5, 19.5), rng.uniform(-5.0, 5.0), rng.uniform(1.5, 8.5)])
        if k == 0:
            specs.append(make_static(rng, c))
        elif k == 1:
            d = rng.normal(size=3); d[2] *= 0.5; d /= np.linalg.norm(d)
            specs.append(make_const_vel(rng, c, rng.uniform(*B["const_vel_speed"]) * d))
        elif k == 2:
            d = rng.normal(size=3); d /= np.linalg.norm(d)
            s = make_patrol(rng, c[0], c[1], c[2], u=d)
            s["w"] = 2 * np.pi / rng.uniform(*B["patrol_period"])
            s["amp"] = float(min(rng.uniform(*B["patrol_amp"]), B["patrol_speed_max"] / s["w"]))
            specs.append(s)
        elif k == 3:
            ang = rng.uniform(0, 2 * np.pi); sp = rng.uniform(*B["yield_speed"])
            s = make_yield(rng, c, [sp * np.cos(ang), sp * np.sin(ang), 0.0])
            s["ry"] = rng.uniform(*B["yield_ry"])
            specs.append(s)
        elif k == 4:
            zhi = Z_CEIL if rng.random() < 0.5 else rng.uniform(*B["bird_zhi"])
            c[2] = min(c[2], zhi - 0.3)
            s = make_bird(rng, c, zhi=zhi)
            s["vmax"] = rng.uniform(*B["bird_vmax"]); s["rdet"] = rng.uniform(*B["bird_rdet"])
            specs.append(s)
        else:
            specs.append(make_pillar(rng, c[0], c[1]))
    return specs
