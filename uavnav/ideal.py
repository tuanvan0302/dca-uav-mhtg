"""Ideal predictor (reference only): replays the simulator's true behaviour law from the
true state, including hidden parameters (patrol phase, nest position, chase mode).
No real system has this information; it is used to separate forecasting errors from
planning errors. It is NOT an upper bound on performance."""
import numpy as np

from uavnav.agents import H_SUB, agent_step, copy_state


def vel_from_pos(P, dt):
    V = np.zeros_like(P)
    V[..., 1:, :] = (P[..., 1:, :] - P[..., :-1, :]) / dt
    V[..., 0, :] = V[..., 1, :]
    return V


class IdealPredictor:
    def __init__(self, world, h=H_SUB):
        """h: integration step of the rollout (the world itself uses H_SUB; 0.125 s is
        used for speed with many obstacles x candidates)."""
        self.S0 = copy_state(world.S)
        self.t0 = world.t
        self.M = len(world.r)
        self.h = h

    def rollout(self, uav_P, dt, uav_V=None):
        """uav_P: (R, T+1, 3) UAV trajectories starting now -> (R, M, T+1, 3) obstacle centers."""
        R, T1, _ = uav_P.shape
        M = self.M
        if uav_V is None:
            uav_V = vel_from_pos(uav_P, dt)
        S = copy_state(self.S0, R)
        out = np.empty((R, M, T1, 3))
        out[:, :, 0] = S["c"].reshape(R, M, 3)
        n = int(round(dt / self.h)); t = self.t0
        for k in range(T1 - 1):
            for j in range(n):
                al = (j + 0.5) / n
                pu = np.repeat(uav_P[:, k] + al * (uav_P[:, k + 1] - uav_P[:, k]), M, axis=0)
                vu = np.repeat(uav_V[:, k] + al * (uav_V[:, k + 1] - uav_V[:, k]), M, axis=0)
                agent_step(S, t, self.h, pu, vu)
                t += self.h
            out[:, :, k + 1] = S["c"].reshape(R, M, 3)
        return out
