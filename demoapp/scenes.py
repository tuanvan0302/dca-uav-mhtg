"""Scenes of the demo app: a scene type and a difficulty, nothing else to set.

Types
  patrol, traffic, birds, mixed   open-space scenes of the P4 matrix (uavnav.scenes.generator);
                                  difficulty easy / medium / hard changes the number of objects,
                                  how close to the path they are, how well their crossing is
                                  timed and the pillar gaps; behaviours stay inside the world
                                  model's training ranges
  tunnel                          forced passages of P7 (uavnav.scenes.hard): a random family
                                  among tunnel_patrol / tunnel_birds / tunnel_mixed; difficulty
                                  base (behaviours inside the v1 training ranges) or fast
                                  (faster patrols and birds, outside the v1 ranges: use WM v2)

Seeds come from the demo range (>= 1_000_000), never from the validation or test seeds.
"""
import numpy as np

from uavnav.scenes import generator, hard
from uavnav.scenes.io import load_scene_file

SCENE_TYPES = (("patrol", "Patrol"), ("traffic", "Traffic"), ("birds", "Birds"), ("mixed", "Mixed"),
               ("tunnel", "Tunnel"))
LEVELS = {"open": (("easy", "Easy"), ("medium", "Medium"), ("hard", "Hard")),
          "tunnel": (("base", "Base"), ("fast", "Fast"))}
LEVEL_TIPS = {"easy": "Few objects, placed away from the path",
              "medium": "More objects, closer to the path, better timed crossings",
              "hard": "Most objects, closest to the path, narrow pillar gaps",
              "base": "Obstacle speeds inside the training range of WM model v1",
              "fast": "Faster patrols (up to 3.6 m/s) and bird dashes (2.6-3.2 m/s): outside the "
                      "training range of WM model v1, use WM model v2"}
TUNNEL_FAMILIES = ("tunnel_patrol", "tunnel_birds", "tunnel_mixed")
DEFAULT_TYPE, DEFAULT_LEVEL = "mixed", "medium"
SEED_SPAN = 9_000_000


def levels_for(type_):
    return LEVELS["tunnel" if type_ == "tunnel" else "open"]


def new_scene(type_=DEFAULT_TYPE, level=DEFAULT_LEVEL, rng=None, seed=None, family=None):
    """Random demo scene of a type and difficulty. family: a uavnav.scenes.hard family
    (tunnel_* or gauntlet_patrol) instead of a random tunnel family."""
    rng = rng or np.random.default_rng()
    if seed is None:
        seed = generator.DEMO_SEED_MIN + int(rng.integers(SEED_SPAN))
    if family is not None or type_ == "tunnel":
        family = family or TUNNEL_FAMILIES[int(rng.integers(len(TUNNEL_FAMILIES)))]
        return hard.make_scene(family, level if level in hard.SPEEDS else "base", int(seed))
    return generator.make_scene(type_, level, int(seed))


def type_and_level(scene):
    """(type, level) of a generated scene for the selectors, or None (e.g. a hand-made file)."""
    m = scene.meta or {}
    t, lv = m.get("type"), m.get("level")
    if t in hard.FAMILIES and t != "gauntlet_patrol" and lv in hard.SPEEDS:
        return "tunnel", lv
    if t in generator.TYPES and lv in generator.LEVELS:
        return t, lv
    return None


def load_scene(path):
    return load_scene_file(path)


def scene_title(scene):
    """Short human-readable name, e.g. 'tunnel patrol · base · seed 1000042'."""
    m = scene.meta or {}
    if "type" in m and "seed" in m:
        return f"{str(m['type']).replace('_', ' ')} · {m.get('level', '')} · seed {m['seed']}"
    return scene.name


def flight_ceiling(scene, default=10.0):
    """Ceiling of the scene (tunnel scenes carry their own)."""
    return float((scene.meta or {}).get("z_ceil", default))
