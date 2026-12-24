"""Start the demo app: python -m demoapp [--type T --level L | --family NAME | --scene FILE] [--seed N]
[--sensor S] [--model v1|v2]"""
import argparse
import multiprocessing as mp
import sys


def main(argv=None):
    from uavnav.scenes.hard import FAMILIES
    from demoapp.config import SENSORS, WORLD_MODELS
    from demoapp.scenes import DEFAULT_LEVEL, DEFAULT_TYPE, SCENE_TYPES, levels_for

    ap = argparse.ArgumentParser(prog="demoapp", description=__doc__)
    ap.add_argument("--scene", help="scene JSON file (e.g. data/scenes/hard_test/...json)")
    ap.add_argument("--type", default=DEFAULT_TYPE, choices=[k for k, _ in SCENE_TYPES], help="scene type")
    ap.add_argument("--level", help="difficulty: easy / medium / hard (open space), base / fast (tunnel)")
    ap.add_argument("--family", choices=FAMILIES, help="one hard family (tunnel_* or gauntlet_patrol)")
    ap.add_argument("--seed", type=int, help="scene seed (demo seeds are >= 1000000)")
    ap.add_argument("--sensor", default="sphere10", choices=[k for k, _ in SENSORS])
    ap.add_argument("--model", default="v1", choices=[n for n, _ in WORLD_MODELS], help="world model of WM methods")
    a = ap.parse_args(argv)
    kind = "tunnel" if a.family else a.type
    valid = [k for k, _ in levels_for(kind)]
    level = a.level or (DEFAULT_LEVEL if kind != "tunnel" else "base")
    if level not in valid:
        ap.error(f"--level for {kind} scenes must be one of {', '.join(valid)}")

    import numpy as np
    from PySide6.QtWidgets import QApplication
    from demoapp.scenes import load_scene, new_scene
    from demoapp.window import MainWindow

    app = QApplication(sys.argv[:1])
    app.setApplicationName("UAV avoidance demo")
    if a.scene:
        scene = load_scene(a.scene)
    else:
        scene = new_scene(a.type, level, np.random.default_rng(), seed=a.seed, family=a.family)
    w = MainWindow(scene, sensor=a.sensor, model=a.model, scene_type="tunnel" if a.family else a.type, level=level)
    w.show()
    return app.exec()


if __name__ == "__main__":
    mp.freeze_support()
    sys.exit(main())
