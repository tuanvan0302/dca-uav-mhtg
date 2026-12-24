"""Step P4.3: closed-loop recalibration of rho.

  python scripts/fit_rho_closed_loop.py --run [--workers 10]   # fitting runs, then fit
  python scripts/fit_rho_closed_loop.py                        # fit from existing runs
  python scripts/fit_rho_closed_loop.py --model-set v2 --scenes data/scenes/hard_tune --run
                                       # second world model (P7): tag P7_fit_v2_q<q>, quantile 0.9 only,
                                       # methods dca, dca_bcbf, dca_wm, dca_wm_bcbf (braking CBF, a_b 2)

The rho tables of P3 are calibrated on open-loop windows; in closed loop (validation
scenes, P4_1_forecast_check.md) their coverage is below the 85% threshold of the plan.
For each quantile q, runs on the TUNING scenes with the uncorrected tables (tag
P4_3_fit_q<q>: dca, dca_cbf, dca_wm, dca_wm_cbf, sphere 10 m, default sweep point) give the
ratios error / rho per forecaster source x kind x visible / hidden x horizon. The scale
factor is s = max(1, quantile_q(ratios)): rho is only widened, never narrowed. A cell with
fewer than MIN_COUNT ratios uses the ratios of all horizons of its (source, kind, case),
then of both cases; still fewer -> s = 1.
Output: data/calibration/rho_closed_loop.json (read by uavnav.rho.ClosedLoopScale).
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uavnav.paths import MODEL_SETS, RESULTS_DIR, RHO_CLOSED_LOOP, SCENES_DIR  # noqa: E402
from uavnav.sim import FC_HORIZONS  # noqa: E402

QUANTILES = (0.8, 0.9, 0.95)
METHODS = ["dca", "dca_cbf", "dca_wm", "dca_wm_cbf"]
METHODS_P7 = ["dca", "dca_bcbf", "dca_wm", "dca_wm_bcbf"]    # P7: the P5 filter fails in tunnels (P7_2 report)
MIN_COUNT = 50


def fit_tag(q, model_set=None):
    return f"P4_3_fit_q{q:g}" if model_set is None else f"P7_fit_{model_set}_q{q:g}"


def run_fits(workers, model_set=None, scenes=None, quantiles=QUANTILES):
    from scripts.run_experiment import run
    from scripts.run_sweeps import DEFAULT
    if model_set is None:
        N = json.loads((RESULTS_DIR / "P2_1_choice.json").read_text())["N"]
        for q in quantiles:
            run(fit_tag(q), str(SCENES_DIR / "tune"), METHODS, ["sphere10"], workers=workers, dca_iters=N,
                log_forecast=True, **dict(DEFAULT, rho_quantile=q))
        return
    fz = json.loads((SCENES_DIR.parent / "frozen_config.json").read_text())       # P4.5 planner settings
    for q in quantiles:
        run(fit_tag(q, model_set), scenes, METHODS_P7, ["sphere10"], workers=workers, dca_iters=fz["N"],
            log_forecast=True, rho_quantile=q, rho_cap=fz["rho_cap"], K=fz["K"], cem_period=fz["cem_period"],
            gamma_v=fz["gamma_v"], model_set=model_set)


def load_ratios(tag):
    ratios = defaultdict(list)
    for line in (RESULTS_DIR / f"{tag}.jsonl").read_text(encoding="utf-8").splitlines():
        for k, v in (json.loads(line).get("forecast_ratio") or {}).items():
            ratios[k] += v
    return {k: np.asarray(v) for k, v in ratios.items()}


def fit_one(ratios, q):
    """Scale factors {source|kind|case: [s at each horizon]} and their sample counts."""
    groups = sorted({k.rsplit("|", 1)[0] for k in ratios})
    scales, counts, cover = {}, {}, {}
    for g in groups:
        src, kind, case = g.split("|")
        pooled_g = np.concatenate([ratios.get(f"{g}|{h}", np.zeros(0)) for h in FC_HORIZONS])
        pooled_k = np.concatenate([ratios.get(f"{src}|{kind}|{c}|{h}", np.zeros(0))
                                   for c in ("visible", "hidden") for h in FC_HORIZONS])
        row, nrow, crow = [], [], []
        for h in FC_HORIZONS:
            r = ratios.get(f"{g}|{h}", np.zeros(0))
            use = r if len(r) >= MIN_COUNT else pooled_g if len(pooled_g) >= MIN_COUNT else pooled_k
            s = max(1.0, float(np.quantile(use, q))) if len(use) >= MIN_COUNT else 1.0
            row.append(round(s, 3)); nrow.append(int(len(r)))
            crow.append(round(float(np.mean(r <= 1.0)), 3) if len(r) else None)
        scales[g], counts[g], cover[g] = row, nrow, crow
    return scales, counts, cover


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--model-set", default=None)
    ap.add_argument("--scenes", default=None, help="scene set of the fitting runs (with --model-set)")
    a = ap.parse_args()
    quantiles = QUANTILES if a.model_set is None else (0.9,)
    target = RHO_CLOSED_LOOP if a.model_set is None else MODEL_SETS[a.model_set]["closed_loop"]
    if a.run:
        run_fits(a.workers, a.model_set, a.scenes, quantiles)
    out = dict(horizons=list(FC_HORIZONS), quantiles=list(quantiles), min_count=MIN_COUNT,
               rule="s = max(1, quantile_q(error / rho)) per source x kind x case x horizon, closed-loop runs on "
                    "the tuning scenes with the open-loop tables; linear in the horizon between the logged ones",
               tags={}, scales={}, counts={}, coverage_before={})
    for q in quantiles:
        tag = fit_tag(q, a.model_set)
        if not (RESULTS_DIR / f"{tag}.jsonl").exists():
            raise SystemExit(f"missing results/{tag}.jsonl (run with --run)")
        s, n, c = fit_one(load_ratios(tag), q)
        key = f"{q:g}"
        out["tags"][key], out["scales"][key], out["counts"][key], out["coverage_before"][key] = tag, s, n, c
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, indent=1), encoding="utf-8")
    for key, s in out["scales"].items():
        print(f"q = {key}")
        for g, row in s.items():
            print(f"  {g:38s} s = {row}  n = {out['counts'][key][g]}  coverage before = {out['coverage_before'][key][g]}")
    print(f"-> {target}")


if __name__ == "__main__":
    main()
