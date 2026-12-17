"""Scene JSON files: the scene spec is stored, not the generator call, so a saved scene
replays identically even if the generator changes later."""
import hashlib
import json
from pathlib import Path

import numpy as np

from uavnav.agents import KIND_NAMES
from uavnav.scenes import Scene

_KIND_OF_NAME = {v: k for k, v in KIND_NAMES.items()}


def _plain(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


def scene_to_dict(scene):
    objects = []
    for s in scene.specs:
        o = {k: _plain(v) for k, v in s.items()}
        o["kind"] = KIND_NAMES[s["kind"]]
        objects.append(o)
    return dict(name=scene.name, meta=scene.meta, start=_plain(scene.start), goal=_plain(scene.goal),
                t_max=scene.t_max, objects=objects)


def scene_from_dict(d):
    specs = []
    for o in d["objects"]:
        s = {k: (np.array(v, dtype=float) if isinstance(v, list) else v) for k, v in o.items()}
        s["kind"] = _KIND_OF_NAME[o["kind"]]
        specs.append(s)
    return Scene(d["name"], specs, np.array(d["start"], float), np.array(d["goal"], float), float(d["t_max"]),
                 meta=d.get("meta", {}))


def save_scene(scene, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(scene_to_dict(scene), indent=1)
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_scene_file(path):
    return scene_from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def scene_hash(path):
    """SHA-256 of a scene file as save_scene computes it (text with \n line ends, so the
    value does not depend on the platform's line-end translation)."""
    return hashlib.sha256(Path(path).read_text(encoding="utf-8").encode("utf-8")).hexdigest()
