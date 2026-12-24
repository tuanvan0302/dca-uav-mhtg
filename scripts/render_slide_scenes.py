"""Two 3D scene pictures for the slide deck, drawn by the demo app's renderer (off-screen).

  python scripts/render_slide_scenes.py                 # both pictures
  python scripts/render_slide_scenes.py --only tunnel   # one of them

Each picture: one scene, DCA + WM (model v1, sphere 10 m, frozen planner settings) flown up to
a chosen time; flown path, DCA plan and ground shadows, no forecast tubes and no text labels
(the slide sets its own); white background, cropped to the drawing.
Output: slide/figures/scene3d_<name>.png
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pyvista as pv  # noqa: E402
from PIL import Image  # noqa: E402

from demoapp.config import METHODS, planner_options  # noqa: E402
from demoapp.scene3d import DEFAULT_LAYERS, SceneView, set_camera  # noqa: E402
from demoapp.trace import RunResult  # noqa: E402
from demoapp.worker import run_job  # noqa: E402
from uavnav.scenes import generator, hard  # noqa: E402
from uavnav.scenes.io import scene_to_dict  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "slide" / "figures"
METHOD = next(m for m in METHODS if m.key == "dca_wm")

# name -> (scene, playback time of the picture in s)
PICTURES = {
    "open": (lambda: generator.make_scene("mixed", "medium", 1000), 4.0),
    "tunnel": (lambda: hard.make_scene("tunnel_mixed", "base", 2000), 4.0),
}


def simulate(scene):
    job = dict(run_id=0, index=0, method=METHOD.key, scene=scene_to_dict(scene), sensor="sphere10", model_set=None,
               options=planner_options())
    _rid, _i, packed = run_job(job)
    return RunResult(packed)


def render(name, size=(1250, 740)):
    make, t = PICTURES[name]
    scene = make()
    run = simulate(scene)
    s = run.summary
    print(f"{name}: {scene.name}  reached={s['reached']}  contact={s.get('contact')}  t_end={run.end:.2f}")
    pl = pv.Plotter(off_screen=True, window_size=size)
    pl.enable_anti_aliasing("msaa", multi_samples=8)
    view = SceneView(pl, scene, METHOD.color, ui_scale=1.5)
    pl.set_background("white")
    view.set_run(run)
    layers = dict(DEFAULT_LAYERS, cem=False, sensor=False, label=False, ring=False, tube=False)
    view.update(t, layers, "sphere10")
    cam = view.fit_camera("iso")
    set_camera(pl, cam)
    view.update(t, layers, "sphere10")
    pl.render()
    img = pl.screenshot(return_img=True)[:, :, :3]
    pl.close()
    out = OUT / f"scene3d_{name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    crop(img).save(out)
    print(f"-> {out}")


def crop(img, margin=12):
    """Trim the white border around the drawing."""
    ink = np.where((img < 245).any(axis=2))
    y0, y1 = max(ink[0].min() - margin, 0), min(ink[0].max() + margin, img.shape[0])
    x0, x1 = max(ink[1].min() - margin, 0), min(ink[1].max() + margin, img.shape[1])
    return Image.fromarray(np.ascontiguousarray(img[y0:y1, x0:x1]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=list(PICTURES))
    a = ap.parse_args()
    for n in ([a.only] if a.only else PICTURES):
        render(n)
