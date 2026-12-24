"""Ablation: goal term of the DCA objective, terminal only versus summed over the horizon.

  python scripts/run_ablation_goal.py [--workers 10] [--arms A,B,C,D]

Arms (everything else from data/frozen_config.json, N = 1, tau0 = 1000, deterministic):
  A  gamma ||p_K - goal||^2, gamma = 30            (frozen design)
  B  gamma sum_k ||p_k - goal||^2, gamma = 30      (same weight: does the pull beat tau0?)
  C  gamma sum_k ||p_k - goal||^2, gamma = 0.3     (matched: same flight time and energy as A
                                                    in an obstacle-free scene, 9.0 s, 1.37 kJ)
  D  gamma sum_k ||p_k - goal||^2, gamma = 30 / K  (naive rescaling, K = 16)
Only the DCA objective changes; the CEM cost is untouched. Tuning scenes (120), sphere 10 m,
configs dca, dca_wm, dca_wm_cbf. Results: results/ABL_goal_<arm>.jsonl.

Finished study of the planner used before step P10 (sampled distance checks). The current planner has
no summed goal term, so the script stops at once; the results and the report stay valid.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_experiment import run  # noqa: E402
from uavnav.paths import DATA_DIR, SCENES_DIR  # noqa: E402

ARMS = {
    "A": {},
    "B": dict(goal_sum=True, gamma=30.0),
    "C": dict(goal_sum=True, gamma=0.3),
    "D": dict(goal_sum=True, gamma=30.0 / 16),
}
METHODS = ["dca", "dca_wm", "dca_wm_cbf"]


def main():
    raise SystemExit("finished study of the planner before step P10; it cannot run on the current planner")
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--arms", default="A,B,C,D")
    a = ap.parse_args()
    fz = json.loads((DATA_DIR / "frozen_config.json").read_text(encoding="utf-8"))
    o = dict(dca_iters=fz["N"], rho_quantile=fz["rho_quantile"], rho_cap=fz["rho_cap"], K=fz["K"],
             cem_period=fz["cem_period"], rho_scale=fz["rho_scale"], gamma_v=fz["gamma_v"], seed=fz["seed"])
    for arm in a.arms.split(","):
        run(f"ABL_goal_{arm}", str(SCENES_DIR / "tune"), METHODS, ["sphere10"], workers=a.workers,
            prm=ARMS[arm], **o)


if __name__ == "__main__":
    main()
