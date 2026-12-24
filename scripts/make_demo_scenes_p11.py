"""Copy the P11 test scenes where DCA + MHTG beats DCA into demo_scenes_p11/, ready for the demo app.

A scene is kept when DCA + MHTG is clean (goal reached, clearance >= 0.5 m at every time, flight band
kept) and DCA is not. Recorded runs: results/P11_TEST.jsonl, i.e. the default settings of the app
(Sphere 10 m, world model v1, data/frozen_config_p10.json).

  python scripts/make_demo_scenes_p11.py            # build the folder from the recorded results
  python scripts/make_demo_scenes_p11.py --verify   # also replay every scene with the app's worker

Layout: demo_scenes_p11/<family>/<verdict>/<scene>.json, plus INDEX.csv. README.md is hand-written and kept.
"""
import argparse
import csv
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.make_demo_scenes import describe, load, rank  # noqa: E402

OUT = ROOT / "demo_scenes_p11"
SCENES = ROOT / "data" / "scenes" / "passage_test"
FAMILIES = ("canopy", "dense_tunnel", "gates", "lift_tunnel", "long_tunnel", "swarm", "weave_tunnel")
VERDICTS = ("A_dca_hits", "B_dca_not_clean")     # DCA collides / DCA passes closer than 0.5 m or times out
CLEAN = 3


def build():
    dca, both = load("P11_TEST", "dca"), load("P11_TEST", "dca_wm")
    index = []
    for fam in FAMILIES:
        shutil.rmtree(OUT / fam, ignore_errors=True)
        for name in sorted(n for n in dca if n.rsplit("_", 1)[0] == fam):
            a, b = dca[name], both[name]
            if rank(b) != CLEAN or rank(a) == CLEAN:
                continue
            v = VERDICTS[0] if rank(a) == 0 else VERDICTS[1]
            dst = OUT / fam / v / f"{name}.json"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(SCENES / f"{name}.json", dst)
            index.append(dict(family=fam, scene=name, verdict=v, dca=describe(a), dca_mhtg=describe(b),
                              dca_time_s=a["flight_time_s"], dca_mhtg_time_s=b["flight_time_s"],
                              dca_min_clear_m=a["min_clearance"], dca_mhtg_min_clear_m=b["min_clearance"],
                              file=dst.relative_to(OUT).as_posix()))
    index.sort(key=lambda r: (r["family"], r["verdict"], r["scene"]))
    with open(OUT / "INDEX.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(index[0]))
        w.writeheader()
        w.writerows(index)
    return index


def verify(index, workers):
    """Replay with the worker and options of the app; clearance and flight time must match the record."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    from demoapp import worker
    from demoapp.config import planner_options
    from uavnav.scenes.io import load_scene_file, scene_to_dict

    jobs = [dict(run_id=i, index=j, method=m, scene=scene_to_dict(load_scene_file(OUT / r["file"])),
                 sensor="sphere10", model_set="v1", options=planner_options())
            for i, r in enumerate(index) for j, m in enumerate(("dca", "dca_wm"))]
    bad = []
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"),
                             initializer=worker.init_worker, initargs=(None,)) as ex:
        for i, j, packed in ex.map(worker.run_job, jobs):
            r, s, key = index[i], packed["summary"], ("dca", "dca_mhtg")[j]
            if (s["flight_time_s"], s["min_clearance"]) != (r[f"{key}_time_s"], r[f"{key}_min_clear_m"]):
                bad.append((r["scene"], key, s["flight_time_s"], s["min_clearance"]))
    print(f"replayed {len(jobs)} flights with the app's worker: {len(jobs) - len(bad)} match", bad or "")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    index = build()
    for k, n in sorted(Counter((r["family"], r["verdict"]) for r in index).items()):
        print(*k, n)
    print(len(index), "scenes ->", OUT)
    if a.verify:
        sys.exit(1 if verify(index, a.workers) else 0)


if __name__ == "__main__":
    main()
