"""Filesystem locations used by the library and scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = DATA_DIR / "models"
DATASET_DIR = DATA_DIR / "datasets"
RESULTS_DIR = ROOT / "results"
REPORTS_DIR = ROOT / "reports"

OCWM_CHECKPOINT = MODEL_DIR / "ocwm.pt"
OCWM_HIDDEN_RHO = MODEL_DIR / "ocwm_rho_hidden.npz"
AGENT_DATASET = DATASET_DIR / "agent_trajectories.npz"        # set 1 (train) + set 3 (held out)
CALIBRATION_DATASET = DATASET_DIR / "calibration.npz"          # set 2
CALIBRATION_DIR = DATA_DIR / "calibration"
RHO_TABLES = CALIBRATION_DIR / "rho_tables.npz"
RHO_CLOSED_LOOP = CALIBRATION_DIR / "rho_closed_loop.json"      # closed-loop scale factors (P4.3)
SCENES_DIR = DATA_DIR / "scenes"

# Second world model (step P7.3): wider behaviour ranges, 4 s history.
AGENT_DATASET_V2 = DATASET_DIR / "agent_trajectories_v2.npz"  # train + held out (last 10 %)
CALIBRATION_DATASET_V2 = DATASET_DIR / "calibration_v2.npz"
OCWM_CHECKPOINT_V2 = MODEL_DIR / "ocwm_v2.pt"
RHO_TABLES_V2 = CALIBRATION_DIR / "rho_tables_v2.npz"
# Closed-loop factors of the first world model, refitted with the planner of step P10.
RHO_CLOSED_LOOP_V1R = CALIBRATION_DIR / "rho_closed_loop_v1r.json"
RHO_CLOSED_LOOP_V2 = CALIBRATION_DIR / "rho_closed_loop_v2.json"

# A model set = world model + rho tables (both forecasters) + closed-loop factors.
MODEL_SETS = {
    "v1": dict(checkpoint=OCWM_CHECKPOINT, rho_tables=RHO_TABLES, closed_loop=RHO_CLOSED_LOOP),
    "v1r": dict(checkpoint=OCWM_CHECKPOINT, rho_tables=RHO_TABLES, closed_loop=RHO_CLOSED_LOOP_V1R),
    "v2": dict(checkpoint=OCWM_CHECKPOINT_V2, rho_tables=RHO_TABLES_V2, closed_loop=RHO_CLOSED_LOOP_V2),
}
