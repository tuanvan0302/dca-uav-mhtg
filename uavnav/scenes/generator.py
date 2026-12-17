"""Scenario generator: 4 scene types x 3 difficulty levels.

Types
  patrol    patrol drones oscillating across / along / diagonally to the path
  traffic   objects moving through the space: constant-velocity drones crossing the
            path and cooperative drones (head-on or crossing) that sidestep the UAV
  birds     territorial birds whose nests are near the path
  mixed     a mix of the three, plus floating static objects
Every type also has tall pillars near the path.

Difficulty never comes from faster or more aggressive behaviour: every behaviour
parameter stays inside the ranges of the world-model training scenes (BEHAVIOUR_RANGES),
so the learned model is never asked to extrapolate. Levels change only the number of
objects, how close to the path they are placed, how well their crossing is timed with
the UAV arrival, and the gap between pillars. Pillar gaps are always >= MIN_PILLAR_GAP
(surface to surface), by construction.

The same (type, level, seed) always gives the same scene. Seed ranges: validation
0-999, test 1000-1999, demos >= 1_000_000.
"""
import numpy as np

from uavnav.agents import (CONST_VEL, KIND_NAMES, PATROL, PILLAR, PURSUE, STATIC, YIELD, make_bird, make_const_vel,
                           make_patrol, make_pillar, make_static, make_yield)
from uavnav.scenes import GOAL, START, T_MAX, Z_CEIL, Z_CRUISE, Scene

TYPES = ("patrol", "traffic", "birds", "mixed")
LEVELS = ("easy", "medium", "hard")
VALIDATION_SEEDS = range(0, 1000)
TEST_SEEDS = range(1000, 2000)
DEMO_SEED_MIN = 1_000_000
GENERATOR_VERSION = 2

MIN_PILLAR_GAP = 2.0          # m, surface to surface, between any two pillars
V_NOMINAL = 2.0               # UAV speed assumed when timing crossings (m/s)
MAX_OBJECTS = 12              # the training scenes have 5-12 objects

# Difficulty knobs per level (tuned on validation scenes at step P4.2).
#   n_dyn      moving objects        n_pillar  pillars          n_static  floating static objects (mixed)
#   lateral_min, lateral   |y| offset of object anchors from the straight path, uniform in this range (m)
#   z_spread   max |z - cruise| of object anchors (m)
#   jitter     std of the crossing-time error w.r.t. the UAV nominal arrival (s)
#   gap        pillar gap (m), >= MIN_PILLAR_GAP
#   platoon    probability that a crossing constant-velocity drone is followed by a second one
#              on the same line (a moving wall); the follower counts in n_dyn
#   cv_share   share of constant-velocity drones among the traffic (the rest are cooperative drones)
#   bird_rdet, bird_vmax   detection radius (m) and dash speed (m/s) of birds, inside the training ranges
#   ambush     probability that a crossing constant-velocity drone comes from behind a pillar
#              (the pillar stands beside its track, between it and the approaching UAV; ambush
#              pillars replace random pillars)
DIFFICULTY = {
    "easy": dict(n_dyn=5, n_pillar=2, n_static=1, lateral_min=0.6, lateral=3.0, z_spread=2.0, jitter=1.2,
                 gap=3.5, platoon=0.0, ambush=0.0, cv_share=0.5, bird_rdet=(2.0, 2.6), bird_vmax=(1.4, 1.9)),
    "medium": dict(n_dyn=6, n_pillar=3, n_static=1, lateral_min=0.3, lateral=1.8, z_spread=1.2, jitter=0.6,
                   gap=2.6, platoon=0.5, ambush=0.7, cv_share=0.6, bird_rdet=(2.4, 3.2), bird_vmax=(1.7, 2.2)),
    "hard": dict(n_dyn=8, n_pillar=4, n_static=2, lateral_min=0.0, lateral=0.4, z_spread=0.4, jitter=0.2,
                 gap=2.0, platoon=0.8, ambush=1.0, cv_share=0.8, bird_rdet=(2.8, 3.6), bird_vmax=(2.0, 2.4)),
}

# Behaviour parameter ranges seen during world-model training (scenes.training + agents).
BEHAVIOUR_RANGES = {
    "radius": {PATROL: (0.4, 0.6), CONST_VEL: (0.4, 0.6), YIELD: (0.4, 0.55), PURSUE: (0.35, 0.5),
               PILLAR: (0.4, 0.7), STATIC: (0.45, 0.65)},
    "patrol_period": (4.5, 8.0),
    "patrol_speed_max": 2.2,
    "const_vel_speed": (0.3, 1.8),
    "yield_speed": (0.5, 1.6),
    "yield_ry": (2.2, 3.8),
    "bird_vmax": (1.4, 2.4),
    "bird_rdet": (2.0, 3.6),
    "anchor_box": ((1.5, 19.5), (-5.0, 5.0), (1.5, 8.5)),
}


def _rng(type_, level, seed):
    return np.random.default_rng(np.random.SeedSequence([TYPES.index(type_), LEVELS.index(level), int(seed)]))


def _arrival(x):
    return x / V_NOMINAL


def _path_x(rng, n, lo=3.0, hi=17.0):
    """n x positions spread along the path (stratified)."""
    edges = np.linspace(lo, hi, n + 1)
    return np.sort(rng.uniform(edges[:-1], edges[1:]))


def _anchor(rng, x, lv):
    y = rng.choice([-1.0, 1.0]) * rng.uniform(lv["lateral_min"], lv["lateral"])
    return np.array([x, y, Z_CRUISE + rng.uniform(-lv["z_spread"], lv["z_spread"])])


def _pillar_ok(x, y, r, others, gap):
    ok = all(np.hypot(x - q["c"][0], y - q["c"][1]) - r - q["r"] >= gap for q in others)
    return ok and np.hypot(x - START[0], y - START[1]) >= 3.0 and np.hypot(x - GOAL[0], y - GOAL[1]) >= 3.0


def _pillars(rng, lv, existing=()):
    """Pillars near the path, pairwise surface gap >= lv['gap'] >= MIN_PILLAR_GAP, away
    from start and goal, added to `existing` up to lv['n_pillar'] in total."""
    gap = max(lv["gap"], MIN_PILLAR_GAP)
    out = list(existing)
    for _ in range(200):
        if len(out) >= lv["n_pillar"]:
            break
        r = rng.uniform(0.45, 0.7)
        x = rng.uniform(4.0, 16.0); y = rng.uniform(-1.8, 1.8)
        if _pillar_ok(x, y, r, out, gap):
            out.append(make_pillar(rng, x, y, r=r))
    return out[len(existing):]


def _ambush_pillars(rng, lv, crossings):
    """Pillars that hide crossing drones: beside the drone track, 2-3 m before the crossing
    point, on the side facing the approaching UAV (-x). crossings: (point, velocity, radius)."""
    gap = max(lv["gap"], MIN_PILLAR_GAP)
    out = []
    for c, vel, rd in crossings:
        if len(out) >= lv["n_pillar"] or rng.random() >= lv["ambush"]:
            continue
        u = vel[:2] / np.linalg.norm(vel[:2])
        nrm = np.array([-u[1], u[0]])
        if nrm[0] > 0:
            nrm = -nrm                                 # the side facing the UAV
        r = rng.uniform(0.45, 0.7)
        q = c[:2] - u * rng.uniform(2.0, 3.0) + nrm * (r + rd + 0.3)
        if 2.5 <= q[0] <= 17.5 and abs(q[1]) <= 4.5 and _pillar_ok(q[0], q[1], r, out, gap):
            out.append(make_pillar(rng, q[0], q[1], r=r))
    return out


def _patrols(rng, n, lv):
    out = []
    for x in _path_x(rng, n):
        k = rng.integers(3)                     # crossing / vertical / diagonal axis
        if k == 0:
            a = rng.uniform(-0.35, 0.35); u = np.array([np.sin(a), np.cos(a), 0.0])
        elif k == 1:
            u = np.array([0.0, 0.0, 1.0])
        else:
            u = np.array([0.0, rng.choice([-1, 1]) * rng.uniform(0.5, 1.0), rng.uniform(0.5, 1.0)])
        c = _anchor(rng, x, lv)
        s = make_patrol(rng, c[0], c[1], np.clip(c[2], 3.0, 7.0), u=u)
        # time the crossing: the drone passes its anchor when the UAV is expected there
        t_arr = _arrival(x) + rng.normal(0.0, lv["jitter"])
        s["phi"] = float(-s["w"] * t_arr + rng.choice([0.0, np.pi]))
        out.append(s)
    return out


def _traffic(rng, n, lv, crossings=None):
    """Constant-velocity and cooperative drones; the crossing points of the leading
    constant-velocity drones are appended to `crossings` (for ambush pillars)."""
    out = []
    for x in _path_x(rng, n):
        if len(out) >= n:                        # budget used by platoon followers
            break
        c = _anchor(rng, x, lv)
        t_cross = max(_arrival(x) + rng.normal(0.0, lv["jitter"]), 0.5)
        if rng.random() < lv["cv_share"]:        # constant-velocity drone crossing the path at c
            ang = rng.choice([-1, 1]) * rng.uniform(np.radians(50), np.radians(130))
            sp = rng.uniform(0.6, 1.8)
            dirn = np.array([np.cos(ang), np.sin(ang), rng.uniform(-0.15, 0.15)])
            vel = sp * dirn / np.linalg.norm(dirn)
            out.append(make_const_vel(rng, c - vel * t_cross, vel))
            if crossings is not None:
                crossings.append((c, vel, out[-1]["r"]))
            if len(out) < n and rng.random() < lv["platoon"]:   # follower on the same line
                gap = rng.uniform(1.4, 2.0)
                out.append(make_const_vel(rng, c - vel * t_cross - gap * vel / sp, vel))
        else:                                    # cooperative drone: head-on or crossing
            sp = rng.uniform(0.6, 1.6)
            if rng.random() < 0.5:
                vel = np.array([-sp, 0.0, 0.0])
            else:
                vel = sp * np.array([0.0, rng.choice([-1.0, 1.0]), 0.0])
            start = c - vel * t_cross
            start[0] = np.clip(start[0], 1.5, 24.0)
            out.append(make_yield(rng, start, vel))
    return out


def _birds(rng, n, lv):
    out = []
    for x in _path_x(rng, n):
        c = _anchor(rng, x, lv)
        b = make_bird(rng, c, zhi=Z_CEIL)
        b["rdet"] = float(rng.uniform(*lv["bird_rdet"])); b["vmax"] = float(rng.uniform(*lv["bird_vmax"]))
        out.append(b)
    return out


def _statics(rng, n, lv):
    return [make_static(rng, _anchor(rng, x, lv)) for x in _path_x(rng, n, 4.0, 16.0)]


def make_specs(type_, level, seed):
    if type_ not in TYPES or level not in LEVELS:
        raise ValueError(f"unknown cell {type_}/{level}")
    rng = _rng(type_, level, seed)
    lv = DIFFICULTY[level]
    n = lv["n_dyn"]
    crossings = []
    if type_ == "patrol":
        dyn = _patrols(rng, n, lv)
    elif type_ == "traffic":
        dyn = _traffic(rng, n, lv, crossings)
    elif type_ == "birds":
        dyn = _birds(rng, n, lv)
    else:
        k = rng.multinomial(n - lv["n_static"], [1 / 3, 1 / 3, 1 / 3])       # statics count in the budget
        dyn = _patrols(rng, k[0], lv) + _traffic(rng, k[1], lv, crossings) + _birds(rng, k[2], lv)
        dyn += _statics(rng, lv["n_static"], lv)
    amb = _ambush_pillars(rng, lv, crossings)
    specs = amb + _pillars(rng, lv, amb) + dyn
    check_specs(specs)
    return specs


def make_scene(type_, level, seed):
    specs = make_specs(type_, level, seed)
    return Scene(scene_name(type_, level, seed), specs, START.copy(), GOAL.copy(), T_MAX,
                 meta=dict(type=type_, level=level, seed=int(seed), generator_version=GENERATOR_VERSION))


def scene_name(type_, level, seed):
    return f"{type_}_{level}_{int(seed):07d}"


def check_specs(specs):
    """Raise ValueError when a behaviour parameter leaves the training ranges or the
    pillar gap rule is broken."""
    B = BEHAVIOUR_RANGES
    if len(specs) > MAX_OBJECTS:
        raise ValueError(f"{len(specs)} objects > {MAX_OBJECTS}")
    for s in specs:
        k = s["kind"]
        name = KIND_NAMES[k]
        lo, hi = B["radius"][k]
        if not lo - 1e-9 <= s["r"] <= hi + 1e-9:
            raise ValueError(f"{name}: radius {s['r']:.3f} outside {lo}-{hi}")
        if k == PATROL:
            period = 2 * np.pi / s["w"]
            if not B["patrol_period"][0] - 1e-9 <= period <= B["patrol_period"][1] + 1e-9:
                raise ValueError(f"patrol period {period:.2f} s")
            if s["amp"] * s["w"] > B["patrol_speed_max"] + 1e-9:
                raise ValueError(f"patrol speed {s['amp'] * s['w']:.2f} m/s")
        elif k == CONST_VEL:
            sp = float(np.linalg.norm(s["v"]))
            if not B["const_vel_speed"][0] - 1e-9 <= sp <= B["const_vel_speed"][1] + 1e-9:
                raise ValueError(f"constant-velocity speed {sp:.2f} m/s")
        elif k == YIELD:
            sp = float(np.linalg.norm(s["vpref"]))
            if not B["yield_speed"][0] - 1e-9 <= sp <= B["yield_speed"][1] + 1e-9:
                raise ValueError(f"cooperative speed {sp:.2f} m/s")
            if not B["yield_ry"][0] - 1e-9 <= s["ry"] <= B["yield_ry"][1] + 1e-9:
                raise ValueError(f"cooperative avoidance radius {s['ry']:.2f} m")
        elif k == PURSUE:
            if not B["bird_vmax"][0] - 1e-9 <= s["vmax"] <= B["bird_vmax"][1] + 1e-9:
                raise ValueError(f"bird speed {s['vmax']:.2f} m/s")
            if not B["bird_rdet"][0] - 1e-9 <= s["rdet"] <= B["bird_rdet"][1] + 1e-9:
                raise ValueError(f"bird detection radius {s['rdet']:.2f} m")
        if k in (PATROL, PURSUE, STATIC, PILLAR):
            box = B["anchor_box"]
            c = np.asarray(s.get("c0", s["c"]), float)
            dims = (0, 1) if k == PILLAR else (0, 1, 2)
            for i in dims:
                if not box[i][0] - 1e-9 <= c[i] <= box[i][1] + 1e-9:
                    raise ValueError(f"{name}: anchor {c.round(2).tolist()} outside the training block")
    pil = [s for s in specs if s["kind"] == PILLAR]
    for i in range(len(pil)):
        for j in range(i + 1, len(pil)):
            g = np.hypot(*(pil[i]["c"][:2] - pil[j]["c"][:2])) - pil[i]["r"] - pil[j]["r"]
            if g < MIN_PILLAR_GAP - 1e-9:
                raise ValueError(f"pillar gap {g:.2f} m < {MIN_PILLAR_GAP}")
