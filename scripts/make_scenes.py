"""Generate scene sets from the 4 x 3 scenario matrix (step P4).

  python scripts/make_scenes.py --set val        # 3 scenes per cell, seeds 0-2       -> data/scenes/val
  python scripts/make_scenes.py --set tune       # 10 scenes per cell, seeds 100-109  -> data/scenes/tune
  python scripts/make_scenes.py --set test       # 10 scenes per cell, seeds 1000-1009 -> data/scenes/test + MANIFEST
  python scripts/make_scenes.py --set test2      # 10 scenes per cell, seeds 1100-1109 -> data/scenes/test2 + MANIFEST (P10)
  python scripts/make_scenes.py --gallery        # reports/figures/P4_1_gallery.png
Validation and tuning seeds are in the validation range (0-999); test seeds in 1000-1999.
"""
import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uavnav.paths import REPORTS_DIR, SCENES_DIR  # noqa: E402
from uavnav.scenes.generator import DIFFICULTY, GENERATOR_VERSION, LEVELS, TYPES, V_NOMINAL, make_scene  # noqa: E402
from uavnav.scenes.io import save_scene  # noqa: E402

SETS = {"val": range(0, 3), "tune": range(100, 110), "test": range(1000, 1010), "test2": range(1100, 1110)}
FROZEN_SETS = ("test", "test2")


def make_set(name, overwrite=False):
    out = SCENES_DIR / name
    if name in FROZEN_SETS and (out / "MANIFEST.json").exists() and not overwrite:
        raise SystemExit(f"{name} set is frozen (MANIFEST.json exists)")
    out.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for t in TYPES:
        for lv in LEVELS:
            for seed in SETS[name]:
                sc = make_scene(t, lv, seed)
                hashes[f"{sc.name}.json"] = save_scene(sc, out / f"{sc.name}.json")
    if name in FROZEN_SETS:
        manifest = dict(created=date.today().isoformat(), generator_version=GENERATOR_VERSION,
                        difficulty=DIFFICULTY, seeds=[SETS[name].start, SETS[name].stop - 1],
                        n_scenes=len(hashes), sha256=hashes)
        (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"{len(hashes)} scenes -> {out}")


def gallery(seed=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from uavnav.agents import PILLAR, STATIC
    fig, axes = plt.subplots(len(TYPES), len(LEVELS), figsize=(13, 11), sharex=True, sharey=True)
    for i, t in enumerate(TYPES):
        for j, lv in enumerate(LEVELS):
            ax = axes[i, j]
            sc = make_scene(t, lv, seed)
            w = sc.make_world()
            dt, n = 0.25, 48                      # 12 s with a dummy UAV flying straight at V_NOMINAL
            path = [w.S["c"].copy()]
            p = sc.start.copy(); v = np.array([V_NOMINAL, 0, 0])
            for _ in range(n):
                p2 = p + dt * v
                w.advance(dt, p, v, p2, v)
                p = p2
                path.append(w.S["c"].copy())
            path = np.array(path)
            for k, s in enumerate(sc.specs):
                if s["kind"] == PILLAR:
                    ax.add_patch(plt.Circle(s["c"][:2], s["r"], color="0.35"))
                elif s["kind"] == STATIC:
                    ax.add_patch(plt.Circle(s["c"][:2], s["r"], color="0.65"))
                else:
                    ax.plot(path[:, k, 0], path[:, k, 1], lw=1.2)
                    ax.plot(path[0, k, 0], path[0, k, 1], "o", ms=3, color=ax.lines[-1].get_color())
            ax.plot([sc.start[0], sc.goal[0]], [sc.start[1], sc.goal[1]], "k--", lw=0.8)
            ax.plot(*sc.start[:2], "ks", ms=5); ax.plot(*sc.goal[:2], "k*", ms=9)
            ax.set_title(f"{t} / {lv} ({len(sc.specs)} objects)", fontsize=9)
            ax.set_aspect("equal"); ax.set_xlim(-1, 22); ax.set_ylim(-7, 7); ax.grid(alpha=0.2)
    fig.suptitle(f"Scenario matrix, seed {seed}: top view, object paths over 12 s (UAV flying straight "
                 f"at {V_NOMINAL} m/s); dark discs = pillars, light discs = static objects", fontsize=10)
    fig.tight_layout()
    out = REPORTS_DIR / "figures" / "P4_1_gallery.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"gallery -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=list(SETS))
    ap.add_argument("--gallery", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    if a.set:
        make_set(a.set, a.overwrite)
    if a.gallery:
        gallery()
