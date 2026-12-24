"""Scenario generator: reproducible, JSON round trip, pillar gaps, training ranges."""
import numpy as np
import pytest

from uavnav.agents import PILLAR, make_bird
from uavnav.scenes.generator import LEVELS, MIN_PILLAR_GAP, TYPES, check_specs, make_scene
from uavnav.scenes.io import load_scene_file, save_scene


@pytest.mark.parametrize("type_", TYPES)
@pytest.mark.parametrize("level", LEVELS)
def test_same_seed_same_scene(type_, level):
    for seed in (0, 7, 1003):
        a, b = make_scene(type_, level, seed), make_scene(type_, level, seed)
        wa, wb = a.make_world(), b.make_world()
        for k in wa.S:
            np.testing.assert_array_equal(wa.S[k], wb.S[k])
    assert make_scene(type_, level, 1).name != make_scene(type_, level, 2).name


def test_json_round_trip(tmp_path):
    for type_ in TYPES:
        sc = make_scene(type_, "hard", 5)
        save_scene(sc, tmp_path / f"{sc.name}.json")
        sc2 = load_scene_file(tmp_path / f"{sc.name}.json")
        assert sc2.name == sc.name and sc2.meta == sc.meta
        w1, w2 = sc.make_world(), sc2.make_world()
        for k in w1.S:
            np.testing.assert_array_equal(w1.S[k], w2.S[k])


def test_pillar_gaps_and_object_count():
    for type_ in TYPES:
        for level in LEVELS:
            for seed in range(40):
                specs = make_scene(type_, level, seed).specs
                assert 1 <= len(specs) <= 12
                pil = [s for s in specs if s["kind"] == PILLAR]
                for i in range(len(pil)):
                    for j in range(i + 1, len(pil)):
                        g = np.hypot(*(pil[i]["c"][:2] - pil[j]["c"][:2])) - pil[i]["r"] - pil[j]["r"]
                        assert g >= MIN_PILLAR_GAP - 1e-9


def test_out_of_range_behaviour_is_rejected():
    rng = np.random.default_rng(0)
    fast_bird = make_bird(rng, np.array([10.0, 0.0, 5.0]))
    fast_bird["vmax"] = 3.0
    with pytest.raises(ValueError):
        check_specs([fast_bird])
