"""Steps P3.2-P3.3: forecast evaluation on set 3 and unified rho calibration on set 2.

  python scripts/calibrate_rho.py               # calibrate on set 2, then evaluate on set 3
  python scripts/calibrate_rho.py --eval-only   # evaluate the saved tables only
  python scripts/calibrate_rho.py --report-only # rewrite report and figure from results/P3_forecast.json
Outputs: data/calibration/rho_tables.npz, results/P3_forecast.json, reports/P3_forecast.md,
         reports/figures/P3_*.png
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uavnav.runtime import set_single_thread  # noqa: E402

set_single_thread()

from uavnav import calibration as cal  # noqa: E402
from uavnav.agents import KIND_NAMES  # noqa: E402
from uavnav.ocwm.model import DT, HIST, MEAS_STD  # noqa: E402
from uavnav.ocwm.predictor import load_ocwm  # noqa: E402
from uavnav.paths import (AGENT_DATASET, CALIBRATION_DATASET, OCWM_CHECKPOINT, REPORTS_DIR, RESULTS_DIR,  # noqa: E402
                          RHO_TABLES)
from uavnav.tracking import KAPPA, Q_POS, kalman_cv_forecast  # noqa: E402

HORIZONS = (1.0, 2.0, 4.0)
KH = [int(h / DT) for h in HORIZONS]          # forecast step k for each horizon


def old_kalman_rho(R):
    """Previous Kalman rho: KAPPA x filter std, for 8 and for 2 measurements."""
    out = {}
    for n in (2, 8):
        times = DT * np.arange(n)
        _, std = kalman_cv_forecast(np.zeros((n, 3)), times, R, DT, Q_POS, MEAS_STD ** 2)
        out[n] = KAPPA * std
    return out


def coverage_rows(err, rho, mask=None):
    m = np.ones(len(err), bool) if mask is None else mask
    return {f"{h:g} s": dict(coverage=round(float(np.mean(err[m, k - 1] <= rho[m, k])), 3),
                             mean_rho=round(float(np.mean(rho[m, k])), 3),
                             mean_err=round(float(np.mean(err[m, k - 1])), 3))
            for h, k in zip(HORIZONS, KH)}


def rho_rows(tables, fc, kind, qi, win, cls):
    out = np.empty((len(win), cal.R_CAL + 1))
    for i, w in enumerate(win):
        if kind == "vis":
            out[i] = cal.lookup(tables, fc, "vis", qi, cls[i], int(w[3]), np.arange(cal.R_CAL + 1))
        else:
            out[i] = cal.lookup(tables, fc, "hid", qi, cls[i], int(w[3]), np.arange(cal.R_CAL + 1), w[4])
    return out


def main(eval_only=False):
    model = load_ocwm(OCWM_CHECKPOINT)
    d2 = dict(np.load(CALIBRATION_DATASET))
    d1 = dict(np.load(AGENT_DATASET))
    E1 = d1["P"].shape[0]
    held_out = range(E1 - E1 // 10, E1)                       # set 3

    if eval_only:
        from uavnav.rho import load_tables
        tables = dict(load_tables(RHO_TABLES))
    else:
        print("calibrating on set 2 ...", flush=True)
        tables = cal.calibrate(model, d2, range(d2["P"].shape[0]))
        RHO_TABLES.parent.mkdir(parents=True, exist_ok=True)
        np.savez(RHO_TABLES, **tables)
        print(f"  {tables['n_vis_windows']} visible windows, {tables['n_loss_windows']} loss windows -> "
              f"{RHO_TABLES}")

    print("evaluating on set 3 ...", flush=True)
    vis_w, loss_w = cal.sample_windows(d1, held_out)
    rng = np.random.default_rng(1)
    if len(vis_w) > 40000:
        vis_w = vis_w[np.sort(rng.choice(len(vis_w), 40000, replace=False))]
    cls_v = d1["CLS"][vis_w[:, 0].astype(int), vis_w[:, 1].astype(int)].astype(int)
    kind_v = d1["KIND"][vis_w[:, 0].astype(int), vis_w[:, 1].astype(int)].astype(int)
    cls_l = d1["CLS"][loss_w[:, 0].astype(int), loss_w[:, 1].astype(int)].astype(int)

    # 1. forecast error by kind x horizon x track length (same windows, nv forced)
    err_by_nv = {}
    for nv in (2, HIST):
        err_by_nv[nv] = cal.forecast_errors(model, d1, vis_w, seed=3, nv=nv)
    error_table = {}
    for kd in sorted(set(kind_v.tolist())):
        m = kind_v == kd
        error_table[KIND_NAMES[kd]] = {
            f"{nv} meas.": {f"{h:g} s": dict(kalman=round(float(err_by_nv[nv][1][m, k - 1].mean()), 3),
                                              ocwm=round(float(err_by_nv[nv][0][m, k - 1].mean()), 3))
                            for h, k in zip(HORIZONS, KH)} for nv in (2, HIST)}
        error_table[KIND_NAMES[kd]]["n"] = int(m.sum())

    # 2. coverage of the calibrated tables (real track lengths) and of the previous rho
    err_v_wm, err_v_kf = cal.forecast_errors(model, d1, vis_w, seed=4)
    err_l_wm, err_l_kf = cal.forecast_errors(model, d1, loss_w, seed=5)
    cov = {}
    for qi, q in enumerate(tables["quantiles"]):
        for fc, ev, el in (("ocwm", err_v_wm, err_l_wm), ("kalman", err_v_kf, err_l_kf)):
            cov[f"{fc} q{q:g}"] = dict(visible=coverage_rows(ev, rho_rows(tables, fc, "vis", qi, vis_w, cls_v)),
                                       hidden=coverage_rows(el, rho_rows(tables, fc, "hid", qi, loss_w, cls_l)))
    old_kf = old_kalman_rho(cal.R_CAL)
    rho_old_kf = np.stack([old_kf[8] if n >= 4 else old_kf[2] for n in vis_w[:, 3]])
    rho_old_wm = np.stack([np.r_[model.rho_table[c], np.full(cal.R_CAL + 1 - model.rho_table.shape[1],
                                                               model.rho_table[c, -1])] for c in cls_v])
    cov["kalman previous (2 sigma of the filter)"] = dict(visible=coverage_rows(err_v_kf, rho_old_kf))
    cov["ocwm previous (checkpoint table)"] = dict(visible=coverage_rows(err_v_wm, rho_old_wm))

    nv_hist = np.bincount(vis_w[:, 3].astype(int), minlength=HIST + 1)[1:].tolist()
    res = dict(error_table=error_table, coverage=cov, n_vis_windows=len(vis_w), n_loss_windows=len(loss_w),
               track_length_hist=nv_hist,
               loss_distance_quartiles=np.percentile(loss_w[:, 4], [25, 50, 75]).round(2).tolist(),
               calibration_counts={k: tables[k].tolist() for k in tables if k.endswith("_count")},
               mean_error_curves={KIND_NAMES[kd]: dict(kalman=err_v_kf[kind_v == kd].mean(0).round(4).tolist(),
                                                      ocwm=err_v_wm[kind_v == kd].mean(0).round(4).tolist())
                                  for kd in sorted(set(kind_v.tolist()))})
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "P3_forecast.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    write_report(res, tables)


def write_report(res, tables):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figdir = REPORTS_DIR / "figures"; figdir.mkdir(parents=True, exist_ok=True)
    L = ["# P3 - Forecast evaluation and unified rho calibration", "",
         "Set 2 (1000 new episodes) calibrates rho; set 3 (400 held-out episodes of set 1) evaluates. "
         "Sensor along the recorded UAV path: sphere 10 m with occlusion. Fixed objects are excluded.", "",
         f"Set 3: {res['n_vis_windows']} visible windows, {res['n_loss_windows']} loss windows "
         f"(last sighting before the object disappears). Track length histogram (1..8 measurements): "
         f"{res['track_length_hist']}. UAV-object distance at loss, quartiles (m): "
         f"{res['loss_distance_quartiles']}.", "",
         "## Mean position error (m), same windows, track length forced", "",
         "| kind | n | track | 1 s Kalman | 1 s OC-WM | 2 s Kalman | 2 s OC-WM | 4 s Kalman | 4 s OC-WM |",
         "|---|---|---|---|---|---|---|---|---|"]
    for kd, row in res["error_table"].items():
        for tr in ("2 meas.", f"{HIST} meas."):
            r = row[tr]
            L.append(f"| {kd} | {row['n']} | {tr} | " + " | ".join(
                f"{r[h]['kalman']:.3f} | {r[h]['ocwm']:.3f}" for h in ("1 s", "2 s", "4 s")) + " |")
    L += ["", "## Coverage of rho on set 3 (fraction of true errors <= rho; target = quantile)", "",
          "| rho | case | 1 s cov. | 1 s mean rho | 2 s cov. | 2 s mean rho | 4 s cov. | 4 s mean rho |",
          "|---|---|---|---|---|---|---|---|"]
    for name, c in res["coverage"].items():
        for case, rows in c.items():
            L.append(f"| {name} | {case} | " + " | ".join(
                f"{rows[h]['coverage']:.3f} | {rows[h]['mean_rho']:.2f}" for h in ("1 s", "2 s", "4 s")) + " |")
    cv = res["coverage"]

    def cov_range(name):
        x = [cv[name]["visible"][h]["coverage"] for h in ("1 s", "2 s", "4 s")]
        return f"{min(x):.3f}-{max(x):.3f}"

    L += ["", "![forecast error and rho](figures/P3_forecast.png)", "", "## Notes", "",
          f"- The calibrated tables reach the target coverage on held-out data (q = 0.9, visible objects: "
          f"{cov_range('ocwm q0.9')} for OC-WM, {cov_range('kalman q0.9')} for Kalman). The previous Kalman rho "
          f"(2 sigma of the filter) covered only "
          f"{cv['kalman previous (2 sigma of the filter)']['visible']['1 s']['coverage']:.0%} of the errors: "
          "it assumes constant velocity, which most obstacles do not follow.",
          "- A tube that covers 90 % of the Kalman errors is wide (several metres after 2 s for patrol and "
          "territorial objects), so a shared cap on rho is needed in the planner; it is chosen on the "
          "validation scenes (P4.3).",
          "- OC-WM is more accurate than Kalman for every kind except constant-velocity objects with a full "
          "track, where the Kalman filter is the right model. Beyond 4 s (the 16-step rollout used in "
          "training) the OC-WM error of constant-velocity and cooperative objects grows quickly; the planner "
          "only uses 4 s.",
          f"- Most loss windows end because the object leaves the sensor range (median UAV-object distance at "
          f"loss {res['loss_distance_quartiles'][1]:.1f} m for a 10 m sensor); short occlusions behind pillars "
          "are a minority, so the hidden-object table mainly reflects range exits."]
    (REPORTS_DIR / "P3_forecast.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    from matplotlib.lines import Line2D
    # colour = object kind / class (fixed order), line style = forecaster
    pal = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    curves = res["mean_error_curves"]
    for i, (kd, c) in enumerate(curves.items()):
        t = DT * np.arange(1, len(c["ocwm"]) + 1)
        ax[0].plot(t, c["kalman"], "--", color=pal[i], lw=1.6)
        ax[0].plot(t, c["ocwm"], "-", color=pal[i], lw=2)
    ax[0].axvline(4.0, color="#666666", lw=0.8, ls=":")
    ax[0].text(4.05, ax[0].get_ylim()[1] * 0.95, "planning horizon K = 16 (4 s)", fontsize=8, color="#666666",
               va="top")
    ax[0].set_xlabel("forecast horizon (s)"); ax[0].set_ylabel("mean position error (m)")
    ax[0].set_title("Set 3: mean error by object kind", fontsize=10)
    ax[0].legend(handles=[Line2D([], [], color=pal[i], lw=2, label=kd.replace("_", " "))
                          for i, kd in enumerate(curves)]
                 + [Line2D([], [], color="#191919", ls="--", label="Kalman (constant velocity)"),
                    Line2D([], [], color="#191919", ls="-", label="OC-WM")], fontsize=8, loc="upper left")
    qi = int(np.where(np.isclose(tables["quantiles"], 0.9))[0][0])
    cls_names = ["passive", "cooperative", "territorial"]
    for fc, st in (("kalman", "--"), ("ocwm", "-")):
        for c in range(3):
            ax[1].plot(DT * np.arange(tables[f"{fc}_vis"].shape[-1]), tables[f"{fc}_vis"][qi, c, 1], st,
                       color=pal[c], lw=1.6 if st == "--" else 2)
    ax[1].set_xlabel("forecast step (s)"); ax[1].set_ylabel("rho (m)")
    ax[1].set_title("Calibrated rho, quantile 0.9, track of 4-8 measurements", fontsize=10)
    ax[1].legend(handles=[Line2D([], [], color=pal[c], lw=2, label=f"class: {cls_names[c]}") for c in range(3)]
                 + [Line2D([], [], color="#191919", ls="--", label="Kalman"),
                    Line2D([], [], color="#191919", ls="-", label="OC-WM")], fontsize=8, loc="upper left")
    for a in ax:
        a.grid(alpha=0.2)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    fig.tight_layout(); fig.savefig(figdir / "P3_forecast.png", dpi=130)
    print("report -> reports/P3_forecast.md", flush=True)


if __name__ == "__main__":
    if "--report-only" in sys.argv:
        from uavnav.rho import load_tables
        write_report(json.loads((RESULTS_DIR / "P3_forecast.json").read_text(encoding="utf-8")),
                     dict(load_tables(RHO_TABLES)))
    else:
        main(eval_only="--eval-only" in sys.argv)
