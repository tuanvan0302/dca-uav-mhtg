"""Step P12: the strongest DCA and the component study on fresh forced-passage scenes, every arm run once.

  python scripts/run_p12.py --part scenes   # data/scenes/passage_test2 + MANIFEST.json, once
  python scripts/run_p12.py --part test     # every method on the test scenes, once
  python scripts/run_p12.py --part report   # reports/P12_results.md

Same 7 families as P11, new seeds. The DCA rivals were tuned on the 84 development scenes of P11 (rho cap with 3
DCA rounds); DCA + MHTG keeps the frozen P10 setting. Rules written in PLAN.md (P12) before the scenes existed.
"""
import argparse
import json
import subprocess
import sys
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_experiment import run  # noqa: E402
from scripts.run_p10 import check_manifest, options  # noqa: E402
from uavnav.metrics import clean_success, collided  # noqa: E402
from uavnav.paths import REPORTS_DIR, RESULTS_DIR, SCENES_DIR  # noqa: E402
from uavnav.scenes import passage  # noqa: E402
from uavnav.scenes.io import save_scene  # noqa: E402
from uavnav.stats import compare_paired  # noqa: E402

KEPT = ("canopy", "dense_tunnel", "gates", "lift_tunnel", "long_tunnel", "swarm", "weave_tunnel")
SEEDS = range(1020, 1040)
FOLDER = SCENES_DIR / "passage_test2"
# result tag -> (label, method, options changed from the frozen setting)
MAIN = {
    "P12_dca": ("DCA, cap 2 m, 1 round", "dca", {}),
    "P12_dca_c1": ("DCA, cap 1 m, 1 round", "dca", dict(rho_cap=1.0)),
    "P12_dca_c1_r3": ("DCA, cap 1 m, 3 rounds", "dca", dict(rho_cap=1.0, dca_iters=3)),
    "P12_dca_c06_r3": ("DCA, cap 0.6 m, 3 rounds", "dca", dict(rho_cap=0.6, dca_iters=3)),
    "P12_mhtg": ("MHTG", "wm_cem", {}),
    "P12_dca_mhtg": ("DCA + MHTG", "dca_wm", {}),
}
COMPONENTS = {"kalman_cem": "Kalman forecast + CEM start", "learned": "MHTG forecast, no CEM start"}
OURS = "DCA + MHTG"


def scenes():
    if (FOLDER / "MANIFEST.json").exists():
        raise SystemExit(f"{FOLDER} is frozen (MANIFEST.json exists)")
    hashes = {}
    for f in KEPT:
        for s in SEEDS:
            sc = passage.make_scene(f, s)
            hashes[f"{sc.name}.json"] = save_scene(sc, FOLDER / f"{sc.name}.json")
    man = dict(created=date.today().isoformat(), generator=f"uavnav.scenes.passage (version {passage.GENERATOR_VERSION})",
               families=list(KEPT), seeds=[SEEDS.start, SEEDS.stop - 1], n_scenes=len(hashes), sha256=hashes)
    (FOLDER / "MANIFEST.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(f"{len(hashes)} scenes -> {FOLDER}")


def test(workers):
    check_manifest(FOLDER)
    for tag, (_, method, opt) in MAIN.items():
        run(tag, str(FOLDER), [method], ["sphere10"], workers=workers, **dict(options(), **opt))
    subprocess.run([sys.executable, "-u", str(Path(__file__).parent / "diagnose_p10.py"), "--sets", "passage_test2",
                    "--arms", ",".join(COMPONENTS), "--tag", "P12", "--workers", str(workers)], check=True)


def load():
    """label -> {scene name: episode}"""
    G = {}
    for tag, (label, _, _) in MAIN.items():
        rows = [json.loads(x) for x in (RESULTS_DIR / f"{tag}.jsonl").read_text(encoding="utf-8").splitlines()]
        G[label] = {r["scenario"]: r for r in rows}
    rows = [json.loads(x) for x in (RESULTS_DIR / "P12_passage_test2.jsonl").read_text(encoding="utf-8").splitlines()]
    for arm, label in COMPONENTS.items():
        G[label] = {r["scenario"]: r for r in rows if r["arm"] == arm}
    names = set(G[OURS])
    assert len(names) == len(KEPT) * len(SEEDS) and all(set(g) == names for g in G.values()), \
        {k: len(g) for k, g in G.items()}
    return G


def paired_time(a, b):
    """Mean difference b - a of the flight time (s) with a 95 % bootstrap interval, scenes both complete."""
    x = np.array([[a[n]["flight_time_s"], b[n]["flight_time_s"]] for n in sorted(a) if a[n]["reached"] and b[n]["reached"]])
    d = x[:, 1] - x[:, 0]
    rng = np.random.default_rng(0)
    bs = [rng.choice(d, len(d)).mean() for _ in range(10000)]
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), 100 * d.mean() / x[:, 0].mean(), len(d)


def report():
    G = load()
    L = ["# P12. The strongest DCA and the component study on fresh scenes", "",
         f"{len(G[OURS])} new scenes (7 families, seeds {SEEDS.start}-{SEEDS.stop - 1}), every arm run once.", "",
         "| method | clean | collisions (pillar / drone) | goal reached | flight time s | energy kJ |", "|---|---|---|---|---|---|"]
    for k, g in G.items():
        R = list(g.values())
        c = Counter(r["contact"]["kind"] for r in R if r["contact"])
        ok = [r for r in R if r["reached"]]
        L.append(f"| {k} | {sum(map(clean_success, R))} | {sum(map(collided, R))} ({c['pillar']} / {c['patrol']}) | {len(ok)} | "
                 f"{np.mean([r['flight_time_s'] for r in ok]):.2f} | {np.mean([r['energy_kj'] for r in ok]):.2f} |")
    L += ["", f"## {OURS} against each method (paired)", "",
          "| against | clean, points [95 %] | p | no collision, points [95 %] | p | flight time s [95 %] | time % | n time |",
          "|---|---|---|---|---|---|---|---|"]
    names = sorted(G[OURS])
    for k in G:
        if k == OURS:
            continue
        cell = []
        for f in (clean_success, lambda r: not collided(r)):
            c = compare_paired([f(G[k][n]) for n in names], [f(G[OURS][n]) for n in names])
            cell.append(f"{100 * c['diff']:+.1f} [{100 * c['ci_low']:+.1f}, {100 * c['ci_high']:+.1f}] | {c['p_mcnemar']:.2g}")
        m, lo, hi, pc, nt = paired_time(G[k], G[OURS])
        L.append(f"| {k} | {cell[0]} | {cell[1]} | {m:+.2f} [{lo:+.2f}, {hi:+.2f}] | {pc:+.0f} | {nt} |")
    L += ["", "## Clean runs per family (20 scenes each, descriptive)", "", "| method | " + " | ".join(KEPT) + " |",
          "|---|" + "---|" * len(KEPT)]
    for k, g in G.items():
        L.append(f"| {k} | " + " | ".join(str(sum(clean_success(r) for n, r in g.items() if n.rsplit("_", 1)[0] == f))
                                          for f in KEPT) + " |")
    (REPORTS_DIR / "P12_results.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["scenes", "test", "report"])
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    test(a.workers) if a.part == "test" else globals()[a.part]()
