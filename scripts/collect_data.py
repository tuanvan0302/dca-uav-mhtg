"""Collect a world-model dataset (see uavnav.ocwm.data).

  python scripts/collect_data.py --set calibration     # set 2: 1000 episodes, seed 1
  python scripts/collect_data.py --set training        # set 1: 4000 episodes, seed 0 (already shipped)
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uavnav.ocwm.data import collect  # noqa: E402
from uavnav.paths import AGENT_DATASET, CALIBRATION_DATASET  # noqa: E402

SETS = {"training": (4000, 0, AGENT_DATASET), "calibration": (1000, 1, CALIBRATION_DATASET)}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=list(SETS), required=True)
    a = ap.parse_args()
    n, seed, out = SETS[a.set]
    d = collect(n, seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **d)
    print(f"wrote {out}: {n} episodes", flush=True)
