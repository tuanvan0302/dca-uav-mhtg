"""Copy every scene of the three test sets into demo_scenes/, sorted by which method did better.

Comparison: `dca` vs `dca_wm` with the released world model (v1 = "MHTG"), sphere 10 m, frozen
options. These are exactly the runs the demo app reproduces with its default settings
(Sensor: Sphere 10 m, WM model: v1).

  python scripts/make_demo_scenes.py            # build demo_scenes/ from the recorded results
  python scripts/make_demo_scenes.py --verify   # also replay the A/B/D scenes with the app's worker

Layout: demo_scenes/<suite>/<verdict>/<scene>.json, plus demo_scenes/INDEX.csv and SUMMARY.json.
Verdicts (outcome rank: collision < time-out < reached with < 0.5 m clearance < clean):
  A_mhtg_wins_dca_hits   DCA collides, DCA + MHTG is clean        (best demo material)
  B_mhtg_better          DCA + MHTG ranks higher otherwise
  C_same                 same rank
  D_dca_better           DCA ranks higher
"""
import argparse
import csv
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from uavnav.metrics import band_violation, clean_success, collided  # noqa: E402
from uavnav.paths import RESULTS_DIR  # noqa: E402
from uavnav.stats import compare_paired  # noqa: E402

SCENES = ROOT / "data" / "scenes"
OUT = ROOT / "demo_scenes"

# suite folder, scene set, result file of dca, result file of dca_wm (v1), paper step
SUITES = (
    ("1_tunnel_P7", "hard_test", "P7_TEST_sphere_v1_dca", "P7_TEST_sphere_v1", "P7.4"),
    ("2_tunnel_P8", "hard_test2", "P8_TEST_sphere_v1", "P8_TEST_sphere_v1", "P8"),
    ("3_open_P5", "test", "P5_TN1", "P5_TN1", "P5 TN1"),
)
VERDICTS = ("A_mhtg_wins_dca_hits", "B_mhtg_better", "C_same", "D_dca_better")
RANK_TEXT = {0: "collision", 1: "timeout", 2: "reached_low_clearance", 3: "clean"}


def load(name, config):
    rows = {}
    with open(RESULTS_DIR / f"{name}.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["config"] == config and r["sensor"] == "sphere10":
                rows[r["scenario"]] = r
    return rows


def rank(r):
    if collided(r):
        return 0
    if not r["reached"]:
        return 1
    return 3 if clean_success(r) else 2


def describe(r):
    """Short English outcome, e.g. 'collision patrol 4.25 s' or 'clean 10.0 s, min 0.62 m'."""
    k = rank(r)
    if k == 0:
        c = r.get("contact") or {}
        return f"collision {c.get('kind', '?')} {c.get('t', float('nan')):.2f} s"
    if k == 1:
        return f"timeout {r['flight_time_s']:.0f} s"
    extra = " band" if band_violation(r) else ""
    return f"{RANK_TEXT[k]} {r['flight_time_s']:.2f} s, min {r['min_clearance']:.2f} m{extra}"


def verdict(a, b):
    ra, rb = rank(a), rank(b)
    if ra == 0 and rb == 3:
        return VERDICTS[0]
    if rb > ra:
        return VERDICTS[1]
    if rb == ra:
        return VERDICTS[2]
    return VERDICTS[3]


def family_of(name):
    """'tunnel_patrol_fast_0001003' -> ('tunnel_patrol', 'fast'); 'birds_easy_0001001' -> ('birds', 'easy')."""
    parts = name.split("_")
    return "_".join(parts[:-2]), parts[-2]


def build():
    for folder, *_ in SUITES:                     # README.md (hand-written notes) is kept
        if (OUT / folder).exists():
            shutil.rmtree(OUT / folder)
    OUT.mkdir(exist_ok=True)
    index, summary = [], {}
    for folder, scene_set, f_dca, f_wm, step in SUITES:
        dca, wm = load(f_dca, "dca"), load(f_wm, "dca_wm")
        names = sorted(p.stem for p in (SCENES / scene_set).glob("*.json") if p.stem != "MANIFEST")
        assert set(names) == set(dca) == set(wm), (folder, len(names), len(dca), len(wm))
        groups = defaultdict(Counter)
        for n in names:
            a, b = dca[n], wm[n]
            v = verdict(a, b)
            fam, level = family_of(n)
            dst = OUT / folder / v / f"{n}.json"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(SCENES / scene_set / f"{n}.json", dst)
            index.append(dict(suite=folder, step=step, scene=n, family=fam, level=level, verdict=v,
                              dca=describe(a), dca_mhtg=describe(b),
                              dca_time_s=a["flight_time_s"], dca_mhtg_time_s=b["flight_time_s"],
                              dca_min_clear_m=a["min_clearance"], dca_mhtg_min_clear_m=b["min_clearance"],
                              file=str(dst.relative_to(OUT)).replace("\\", "/")))
            for key in ("all", fam, f"{fam} {level}"):
                groups[key][v] += 1
        stats = {}
        for key, sel in (("clean", clean_success), ("no_collision", lambda r: not collided(r))):
            c = compare_paired([sel(dca[n]) for n in names], [sel(wm[n]) for n in names])
            stats[key] = {k: (round(x, 4) if isinstance(x, float) else x) for k, x in c.items()}
        fam_stats = {}
        for fam in sorted({family_of(n)[0] for n in names}):
            ns = [n for n in names if family_of(n)[0] == fam]
            fam_stats[fam] = dict(
                n=len(ns),
                clean=[sum(clean_success(dca[n]) for n in ns), sum(clean_success(wm[n]) for n in ns)],
                collisions=[sum(collided(dca[n]) for n in ns), sum(collided(wm[n]) for n in ns)])
        summary[folder] = dict(scene_set=scene_set, step=step, verdicts={k: dict(c) for k, c in groups.items()},
                               paired=stats, families=fam_stats)
    order = {v: i for i, v in enumerate(VERDICTS)}
    index.sort(key=lambda r: (r["suite"], order[r["verdict"]], r["family"], r["level"], r["scene"]))
    with open(OUT / "INDEX.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(index[0]))
        w.writeheader(); w.writerows(index)
    (OUT / "SUMMARY.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return index, summary


def verify(index, workers=10):
    """Replay the scenes whose verdict is not C_same with the demo app's worker (same code path
    and options as the app) and check that the outcome rank matches the recorded result."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    from demoapp import worker
    from demoapp.config import planner_options
    from uavnav.scenes.io import load_scene_file, scene_to_dict

    todo = [r for r in index if r["verdict"] != "C_same"]
    jobs = []
    for i, r in enumerate(todo):
        sc = scene_to_dict(load_scene_file(OUT / r["file"]))
        for m in ("dca", "dca_wm"):
            jobs.append(dict(run_id=i, index=0 if m == "dca" else 1, method=m, scene=sc, sensor="sphere10",
                             model_set=None, options=planner_options()))
    got = defaultdict(dict)
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"),
                             initializer=worker.init_worker, initargs=(None,)) as ex:
        for k, (i, j, packed) in enumerate(ex.map(worker.run_job, jobs, chunksize=1)):
            got[i][j] = packed["summary"]
            if k % 20 == 0:
                print(f"  {k + 1}/{len(jobs)}", flush=True)
    bad = []
    for i, r in enumerate(todo):
        v = verdict(got[i][0], got[i][1])
        if v != r["verdict"]:
            bad.append((r["scene"], r["verdict"], v))
    print(f"verified {len(todo)} scenes: {len(todo) - len(bad)} match" + (f", mismatches {bad}" if bad else ""))
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    index, summary = build()
    for folder, s in summary.items():
        print(folder, s["verdicts"]["all"], "clean p", s["paired"]["clean"]["p_mcnemar"],
              "no-collision p", s["paired"]["no_collision"]["p_mcnemar"])
    if a.verify:
        sys.exit(1 if verify(index, a.workers) else 0)


if __name__ == "__main__":
    main()
