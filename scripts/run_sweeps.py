"""Step P4.3: one-at-a-time parameter sweeps on the validation scenes.

  python scripts/run_sweeps.py [--workers 10]
Default point: rho quantile 0.9, rho cap 0.6 m, K = 16, CEM period 4, N from P2.1, rho with
the closed-loop scale factors (scripts/fit_rho_closed_loop.py) at the run's quantile.
Each sweep changes one parameter; results go to results/P4_3_<param>_<value>.jsonl
(the default point: results/P4_3_default.jsonl, with closed-loop forecast logs).
The same sweep without the closed-loop factors (reference) was stopped after the quantile
values: results/P4_3u_*.jsonl.
  python scripts/run_sweeps.py --confirm rho_cap=0.8,1.0,1.2   # check on the 120 tuning scenes
-> results/P4_3t_<param>_<value>.jsonl
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_experiment import run  # noqa: E402
from uavnav.paths import RESULTS_DIR, SCENES_DIR  # noqa: E402

METHODS = ["dca", "dca_wm", "dca_cbf", "dca_wm_cbf"]
DEFAULT = dict(rho_quantile=0.9, rho_cap=0.6, K=16, cem_period=4)
SWEEPS = {"rho_quantile": [0.8, 0.95], "rho_cap": [0.4, 0.8, 1.0, 1.2, 1.5, 2.0, 3.0, None], "K": [12, 20, 28], "cem_period": [1, 2, 8]}
# methods per sweep: rho settings act on every forecaster; K and the CEM period on two representatives
SWEEP_METHODS = {"rho_quantile": METHODS, "rho_cap": METHODS, "K": ["dca", "dca_wm_cbf"],
                 "cem_period": ["dca_wm", "dca_wm_cbf"]}


def tag_of(param, value):
    return f"P4_3_{param}_{'none' if value is None else value}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--only", default=None, help="run only this parameter (or 'default')")
    ap.add_argument("--confirm", default=None, help="param=v1,v2,...: rerun these values on the tuning scenes")
    a = ap.parse_args()
    N = json.loads((RESULTS_DIR / "P2_1_choice.json").read_text())["N"]
    if a.confirm:
        param, vals = a.confirm.split("=")
        for v in vals.split(","):
            v = None if v == "none" else float(v)
            o = dict(DEFAULT, **{param: v})
            run("P4_3t_" + tag_of(param, v)[5:], str(SCENES_DIR / "tune"), SWEEP_METHODS[param], ["sphere10"],
                workers=a.workers, dca_iters=N, rho_scale=True, **o)
        return
    scenes = str(SCENES_DIR / "val")
    if a.only in (None, "default"):
        run("P4_3_default", scenes, METHODS, ["sphere10"], workers=a.workers, dca_iters=N, log_forecast=True,
            rho_scale=True, **DEFAULT)
    for param, values in SWEEPS.items():
        if a.only not in (None, param):
            continue
        for v in values:
            o = dict(DEFAULT, **{param: v})
            run(tag_of(param, v), scenes, SWEEP_METHODS[param], ["sphere10"],
                workers=a.workers, dca_iters=N, log_forecast=(param == "rho_quantile"), rho_scale=True, **o)


if __name__ == "__main__":
    main()
