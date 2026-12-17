"""World-model data: random training scenes flown by an exploratory UAV policy.

Each episode: a random scene from scenes.training.training_scene; the UAV flies 30 s
(120 steps of 0.25 s) with one of three policies, so that there are enough interactions:
  (a) to a random goal through a random waypoint at a random cruise speed  (50 %)
  (b) smooth random accelerations                                           (20 %)
  (c) "probing": approach the obstacles one after the other, then leave    (30 %)
Obstacles react to the true UAV motion (AgentWorld). Stored every 0.25 s: UAV state and
acceleration, true obstacle centers, class, radius and kind. Measurement noise is added
later, when windows are drawn.

Version 2 (step P7.3): scenes from scenes.training.training_scene_v2 (wider behaviour
ranges) and UAV altitudes over the whole flight band; collected in chunks of 250 episodes,
chunk i seeded with SEED_BASE_V2 + 1000 * seed + i (parallel and reproducible).

Datasets (episode-level splits, never mixed):
  set 1  data/datasets/agent_trajectories.npz: 4000 episodes, seed 0 (rng 20000 + 0);
         episodes 0-3599 train the model, 3600-3999 are held out (set 3).
  set 2  data/datasets/calibration.npz: 1000 episodes, seed 1 (rng 20001), used only
         to calibrate rho.
"""
import numpy as np

from uavnav.agents import AgentWorld
from uavnav.scenes.training import training_scene, training_scene_v2

DT = 0.25
T_STEPS = 120
N_MAX = 12
SEED_BASE = 20_000
SEED_BASE_V2 = 40_000
CHUNK = 250


def _policy(rng, world, z_range=None):
    mode = rng.choice(3, p=[0.5, 0.2, 0.3])
    zg = (3.0, 7.0) if z_range is None else z_range
    zw = (2.5, 7.5) if z_range is None else z_range
    goal = np.array([rng.uniform(17, 21), rng.uniform(-3, 3), rng.uniform(*zg)])
    wp = np.array([rng.uniform(6, 14), rng.uniform(-3, 3), rng.uniform(*zw)])
    vc = rng.uniform(0.8, 2.6)
    st = dict(noise=np.zeros(3), wp_done=False, target=None, t_switch=0.0)

    def u(t, p, v):
        st["noise"] = 0.8 * st["noise"] + rng.normal(0, 0.6, 3)
        if mode == 1:
            st["noise"] = np.clip(st["noise"] + rng.normal(0, 0.8, 3), -3.5, 3.5)
            return st["noise"]
        if mode == 0:
            tgt = goal if st["wp_done"] else wp
            if not st["wp_done"] and np.linalg.norm(p - wp) < 1.0:
                st["wp_done"] = True
        else:
            if st["target"] is None or t >= st["t_switch"]:
                j = rng.integers(len(world.r))
                st["target"] = (j, rng.normal(0, 0.8, 3))
                st["t_switch"] = t + rng.uniform(2.5, 5.0)
            j, off = st["target"]
            tgt = world.S["c"][j] + off
        e = tgt - p
        dist = np.linalg.norm(e)
        v_ref = e / max(dist, 1e-6) * min(vc, 1.2 * dist)
        return np.clip(2.0 * (v_ref - v) + st["noise"], -4.0, 4.0)
    return u


def collect(n_episodes, seed=0, verbose=True, version=1, rng=None):
    """Return a dict of arrays P, V (E, T+1, 3), U (E, T, 3), C (E, T+1, N_MAX, 3),
    CLS, RAD, KIND (E, N_MAX) (-1 / 0 padding)."""
    rng = np.random.default_rng(SEED_BASE + seed) if rng is None else rng
    scene_fn = training_scene if version == 1 else training_scene_v2
    z_range = None if version == 1 else (1.2, 8.5)
    E = n_episodes
    P = np.zeros((E, T_STEPS + 1, 3), np.float32); V = np.zeros_like(P)
    U = np.zeros((E, T_STEPS, 3), np.float32)
    C = np.zeros((E, T_STEPS + 1, N_MAX, 3), np.float32)
    CLS = np.full((E, N_MAX), -1, np.int8); RAD = np.zeros((E, N_MAX), np.float32)
    KIND = np.full((E, N_MAX), -1, np.int8)
    for e in range(E):
        world = AgentWorld(scene_fn(rng))
        n = len(world.r)
        CLS[e, :n] = world.cls; RAD[e, :n] = world.r; KIND[e, :n] = world.S["kind"]
        p = np.array([0.0, rng.uniform(-1, 1), rng.uniform(4.0, 6.0) if version == 1 else rng.uniform(1.2, 7.0)])
        v = np.zeros(3)
        pol = _policy(rng, world, z_range)
        P[e, 0] = p; V[e, 0] = v; C[e, 0, :n] = world.S["c"]
        for k in range(T_STEPS):
            u = pol(k * DT, p, v)
            p2 = p + DT * v + 0.5 * DT * DT * u; v2 = v + DT * u
            sp = np.linalg.norm(v2)
            if sp > 3.2:
                v2 *= 3.2 / sp
            if p2[2] < 0.5:
                p2[2] = 0.5; v2[2] = max(v2[2], 0.0)
            if p2[2] > 10.0:
                p2[2] = 10.0; v2[2] = min(v2[2], 0.0)
            u = (v2 - v) / DT
            world.advance(DT, p, v, p2, v2)
            p, v = p2, v2
            P[e, k + 1] = p; V[e, k + 1] = v; U[e, k] = u; C[e, k + 1, :n] = world.S["c"]
        if verbose and (e + 1) % 250 == 0:
            print(f"  {e + 1}/{E} episodes", flush=True)
    return dict(P=P, V=V, U=U, C=C, CLS=CLS, RAD=RAD, KIND=KIND)


def _chunk_v2(args):
    seed, i, n = args
    return collect(n, verbose=False, version=2, rng=np.random.default_rng(SEED_BASE_V2 + 1000 * seed + i))


def collect_v2(n_episodes, seed=0, workers=6):
    """Version-2 dataset, collected in chunks of CHUNK episodes in parallel processes."""
    from multiprocessing import Pool
    jobs = [(seed, i, min(CHUNK, n_episodes - i * CHUNK)) for i in range((n_episodes + CHUNK - 1) // CHUNK)]
    with Pool(workers) as pool:
        parts = pool.map(_chunk_v2, jobs)
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
