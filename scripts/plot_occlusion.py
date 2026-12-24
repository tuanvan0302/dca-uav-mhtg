"""Figure for step P2.3: what the occlusion sensor sees.

  python scripts/plot_occlusion.py   -> reports/figures/P2_3_occlusion.png
A dummy UAV flies straight from start to goal at 2 m/s through every pilot scene; the
snapshot with the most in-range objects hidden by occlusion is drawn from the top, next to
the number of visible and hidden objects over time for that scene.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uavnav.agents import PILLAR  # noqa: E402
from uavnav.paths import REPORTS_DIR  # noqa: E402
from uavnav.scenes.pilot import all_pilot_scenes  # noqa: E402
from uavnav.sensing import Sensor, sample_points, visible_mask  # noqa: E402

DT, SPEED = 0.25, 2.0
BLUE, ORANGE, GREY, TEXT, TEXT2 = "#257de0", "#f47230", "#b0b0b0", "#191919", "#666666"


def fly(scene, sensor):
    w = scene.make_world()
    p = scene.start.astype(float).copy(); v = np.array([SPEED, 0.0, 0.0])
    out = []
    while p[0] < scene.goal[0] - 0.5:
        c = w.S["c"].copy()
        vis, fov = visible_mask(p, v, scene.goal, c, w.r, w.vert, sensor, return_fov=True)
        out.append(dict(t=len(out) * DT, p=p.copy(), c=c, vis=vis, fov=fov))
        p2 = p + DT * v
        w.advance(DT, p, v, p2, v)
        p = p2
    return w, out


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Patch
    from matplotlib.lines import Line2D

    sensor = Sensor(10.0)
    best = None
    for sc in all_pilot_scenes():
        w, run = fly(sc, sensor)
        for k, s in enumerate(run):
            n_hid = int(np.sum(s["fov"] & ~s["vis"] & ~w.vert))          # hidden objects that move
            d = s["c"] - s["p"]; d[w.vert, 2] = 0.0
            if np.min(np.linalg.norm(d, axis=1) - w.r) < 1.0:           # not right next to an object
                continue
            if best is None or n_hid > best[0]:
                best = (n_hid, sc, w, run, k)
    _, sc, w, run, k = best
    s = run[k]
    p, c = s["p"], s["c"]

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw=dict(width_ratios=[1.35, 1]))
    ax.add_patch(Circle(p[:2], sensor.range_m, fill=False, ls="--", lw=1, color=TEXT2))
    for i in range(len(w.r)):
        if s["vis"][i]:
            ax.add_patch(Circle(c[i, :2], w.r[i], color=BLUE, alpha=0.85, lw=0))
        elif s["fov"][i]:
            ax.add_patch(Circle(c[i, :2], w.r[i], facecolor="white", edgecolor=ORANGE, hatch="////", lw=1.5))
            Q = sample_points(p, c[i:i + 1], w.r[i:i + 1], w.vert[i:i + 1])[0]
            for q in Q:
                ax.plot([p[0], q[0]], [p[1], q[1]], color=ORANGE, lw=0.6, alpha=0.6)
        else:
            ax.add_patch(Circle(c[i, :2], w.r[i], facecolor="none", edgecolor=GREY, lw=1))
        if w.S["kind"][i] == PILLAR:
            ax.plot(*c[i, :2], "+", color=TEXT, ms=5, mew=0.8)
    ax.plot(*p[:2], marker=(4, 0, 45), color=TEXT, ms=11, mew=2)
    ax.plot(*sc.goal[:2], "*", color=TEXT, ms=12)
    ax.plot([sc.start[0], sc.goal[0]], [sc.start[1], sc.goal[1]], ":", color=TEXT2, lw=0.8)
    ax.set_aspect("equal"); ax.set_xlim(-1, 22); ax.set_ylim(-7.5, 7.5)
    ax.set_xlabel("x (m)", color=TEXT2); ax.set_ylabel("y (m)", color=TEXT2)
    ax.grid(alpha=0.15)
    ax.set_title(f"{sc.name}, t = {s['t']:.1f} s (top view, UAV at altitude {p[2]:.1f} m)", fontsize=10,
                 color=TEXT)
    ax.legend(handles=[Patch(color=BLUE, label="visible"),
                       Patch(facecolor="white", edgecolor=ORANGE, hatch="////",
                             label="in range, hidden by occlusion (rays to its 5 sample points)"),
                       Patch(facecolor="none", edgecolor=GREY, label="out of range"),
                       Line2D([], [], color=TEXT, marker="+", ls="", label="pillar (vertical column)"),
                       Line2D([], [], color=TEXT2, ls="--", label="sensor range 10 m")],
              loc="lower left", fontsize=8, frameon=True)

    t = np.array([r["t"] for r in run])
    nv = np.array([int(np.sum(r["vis"])) for r in run])
    nh = np.array([int(np.sum(r["fov"] & ~r["vis"])) for r in run])
    bx.plot(t, nv, color=BLUE, lw=2, label="visible")
    bx.plot(t, nh, color=ORANGE, lw=2, label="hidden by occlusion")
    bx.axvline(s["t"], color=TEXT2, lw=0.8, ls=":")
    bx.text(t[-1], nv[-1], "  visible", color=TEXT, va="center", fontsize=9)
    bx.text(t[-1], nh[-1], "  hidden", color=TEXT, va="center", fontsize=9)
    bx.set_xlim(0, t[-1] * 1.18)
    bx.set_xlabel("time (s)", color=TEXT2); bx.set_ylabel("objects in range", color=TEXT2)
    bx.set_title("Same scene, straight flight at 2 m/s", fontsize=10, color=TEXT)
    bx.legend(fontsize=8, loc="upper left"); bx.grid(alpha=0.2)
    for a in (ax, bx):
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    fig.tight_layout()
    out = REPORTS_DIR / "figures" / "P2_3_occlusion.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    print(f"{sc.name} t={s['t']:.2f} hidden={best[0]} -> {out}")


if __name__ == "__main__":
    main()
