"""Step P4.5: freeze every parameter of the main experiments.

  python scripts/freeze.py
Reads the choices of P4.4 (iteration cap N) and P4.3 (rho quantile, rho cap, K, CEM period),
adds the fixed planner settings and the SHA-256 of every file the runs depend on, and writes
data/frozen_config.json. Refuses to overwrite an existing frozen config.
"""
import json
import sys
from dataclasses import asdict
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uavnav.configs import planner_params  # noqa: E402
from uavnav.paths import (DATA_DIR, OCWM_CHECKPOINT, OCWM_HIDDEN_RHO, RESULTS_DIR, RHO_CLOSED_LOOP,  # noqa: E402
                          RHO_TABLES, SCENES_DIR)
from uavnav.scenes.generator import GENERATOR_VERSION  # noqa: E402
from uavnav.scenes.io import file_hash  # noqa: E402
from uavnav.sim import CEM_CYCLES  # noqa: E402

OUT = DATA_DIR / "frozen_config.json"


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT} exists: parameters are frozen")
    n_file = RESULTS_DIR / "P4_4_choice.json"           # P4.4 confirms or lowers the N of P2.1
    n = json.loads((n_file if n_file.exists() else RESULTS_DIR / "P2_1_choice.json").read_text())["N"]
    ch = json.loads((RESULTS_DIR / "P4_3_choice.json").read_text())
    prm = planner_params(K=ch["K"])
    files = {p.relative_to(DATA_DIR.parent).as_posix(): file_hash(p)
             for p in (OCWM_CHECKPOINT, OCWM_HIDDEN_RHO, RHO_TABLES, RHO_CLOSED_LOOP,
                       SCENES_DIR / "test" / "MANIFEST.json") if p.exists()}
    fz = dict(created=date.today().isoformat(),
              N=n, rho_quantile=ch["rho_quantile"], rho_cap=ch["rho_cap"], K=ch["K"],
              cem_period=ch["cem_period"], cem_cycles=CEM_CYCLES, rho_scale=True, gamma_v=prm.gamma_v, seed=0,
              timing="deterministic", main_sensor="sphere10", realtime_compute_scales=[1, 2, 3],
              planner=asdict(prm), generator_version=GENERATOR_VERSION, sha256=files,
              sources=["results/P4_4_choice.json", "results/P4_3_choice.json"])
    OUT.write_text(json.dumps(fz, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: fz[k] for k in ("N", "rho_quantile", "rho_cap", "K", "cem_period", "rho_scale")}))
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
