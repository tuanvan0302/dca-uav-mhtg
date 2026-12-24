"""Forced-passage scenes: reproducible, and behaviour inside the training ranges of the released model."""
import numpy as np
import pytest

from uavnav.agents import PATROL, PILLAR, PURSUE
from uavnav.scenes.generator import BEHAVIOUR_RANGES as B
from uavnav.scenes.io import scene_to_dict
from uavnav.scenes.passage import FAMILIES, make_scene


@pytest.mark.parametrize("family", FAMILIES)
def test_scene(family):
    assert scene_to_dict(make_scene(family, 3)) == scene_to_dict(make_scene(family, 3))
    for seed in range(20):
        sc = make_scene(family, seed)
        for s in sc.specs:
            if s["kind"] == PATROL:
                assert B["patrol_period"][0] <= 2 * np.pi / s["w"] <= B["patrol_period"][1]
                assert s["amp"] * s["w"] <= B["patrol_speed_max"] + 1e-9
            elif s["kind"] == PURSUE:
                assert B["bird_vmax"][0] <= s["vmax"] <= B["bird_vmax"][1]
                assert B["bird_rdet"][0] <= s["rdet"] <= B["bird_rdet"][1]
            elif s["kind"] == PILLAR:
                for q in (sc.start, sc.goal):
                    assert np.hypot(*(s["c"][:2] - q[:2])) - s["r"] > 0.5
