"""Scene definitions: a scene is a start, a goal, a time limit and a list of obstacle specs."""
from dataclasses import dataclass, field

import numpy as np

# Shared airspace of the paper: 20 m long, hard ceiling at 10 m, cruise altitude 5 m.
START = np.array([0.0, 0.0, 5.0])
GOAL = np.array([20.0, 0.0, 5.0])
Z_CEIL, Z_CRUISE = 10.0, 5.0
T_MAX = 60.0


@dataclass
class Scene:
    name: str
    specs: list
    start: np.ndarray = field(default_factory=lambda: START.copy())
    goal: np.ndarray = field(default_factory=lambda: GOAL.copy())
    t_max: float = T_MAX
    meta: dict = field(default_factory=dict)     # generator info: type, level, seed, version

    def make_world(self):
        from uavnav.agents import AgentWorld
        return AgentWorld(self.specs)
