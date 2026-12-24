"""CEM compute time with 1 thread versus all threads (step P2.1, idle machine only).

  python scripts/time_cem_threads.py 1      # pinned to one thread
  python scripts/time_cem_threads.py 0      # torch / BLAS default thread count
Runs `dca_wm` on 3 pilot scenes (sphere 10 m), every CEM call solved 3 times (median).
Appends to results/P2_1_cem_threads.json.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

single = sys.argv[1] == "1"
if single:
    from uavnav.runtime import set_single_thread
    set_single_thread()

import numpy as np  # noqa: E402
import torch  # noqa: E402

from uavnav.configs import get_method, planner_params  # noqa: E402
from uavnav.paths import RESULTS_DIR  # noqa: E402
from uavnav.scenes.pilot import pilot_scene  # noqa: E402
from uavnav.sensing import parse_sensor  # noqa: E402
from uavnav.sim import run_episode  # noqa: E402

SCENES = [("patrol", 0), ("territorial", 1), ("mixed", 2)]


def main():
    cem, other = [], []
    t0 = time.time()
    for suite, i in SCENES:
        r = run_episode(pilot_scene(suite, i), get_method("dca_wm"), prm=planner_params(),
                        sensor=parse_sensor("sphere10"), dca_iters=None, log_timing=True, retime=3,
                        rho_quantile=0.9)
        cem += [c for _, c, _, _ in r["plan_timing"] if c > 0]
        other += [o for o, _, _, _ in r["plan_timing"]]
    res = dict(threads=torch.get_num_threads(), n_cem=len(cem),
               cem_p50=float(np.percentile(cem, 50)), cem_p90=float(np.percentile(cem, 90)),
               cem_p99=float(np.percentile(cem, 99)), cem_max=float(np.max(cem)),
               other_p99=float(np.percentile(other, 99)), wall_s=round(time.time() - t0, 1))
    out = RESULTS_DIR / "P2_1_cem_threads.json"
    data = json.loads(out.read_text()) if out.exists() else []
    data.append(res)
    out.write_text(json.dumps(data, indent=1))
    print(res)


if __name__ == "__main__":
    main()
