"""Step P11: DCA, MHTG and DCA + MHTG where the UAV must cross regions swept by moving objects.

  python scripts/run_p11.py --part scenes   # data/scenes/passage_test + MANIFEST (refuses to overwrite)
  python scripts/run_p11.py --part test     # run once, after the families and the DCA cap are fixed
  python scripts/run_p11.py --part timing   # compute times, ONE process, nothing else running
  python scripts/run_p11.py --part report   # reports/P11_results.md

Families were kept by the rule written in PLAN.md (P11) before any run: the simulator-law forecast
must beat DCA by 25 points of clean runs and be clean in 60 % of 12 development scenes. The result of
DCA + MHTG was not part of the rule. Every method uses data/frozen_config_p10.json; "DCA, own cap" is
DCA with the rho cap that suits these families best (tuned on development scenes, for DCA only).
"""
import argparse
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import report_p10 as rep  # noqa: E402
from scripts.run_experiment import run  # noqa: E402
from scripts.run_p10 import check_manifest, options  # noqa: E402
from uavnav.metrics import clean_success, collided  # noqa: E402
from uavnav.paths import REPORTS_DIR, RESULTS_DIR, SCENES_DIR  # noqa: E402
from uavnav.scenes import passage  # noqa: E402
from uavnav.scenes.io import save_scene  # noqa: E402

KEPT = ("canopy", "dense_tunnel", "gates", "lift_tunnel", "long_tunnel", "swarm", "weave_tunnel")
SEEDS = range(1000, 1020)
DCA_OWN_CAP = 1.0
FOLDER = SCENES_DIR / "passage_test"
LABEL = {"dca": "DCA", "dca_own": "DCA, own cap", "wm_cem": "MHTG", "dca_wm": "DCA + MHTG"}
FINDINGS = REPORTS_DIR / "P11_findings.md"


def scenes():
    if (FOLDER / "MANIFEST.json").exists():
        raise SystemExit(f"{FOLDER} is frozen (MANIFEST.json exists)")
    hashes = {}
    for f in KEPT + passage.CONTROL:
        for s in SEEDS:
            sc = passage.make_scene(f, s)
            hashes[f"{sc.name}.json"] = save_scene(sc, FOLDER / f"{sc.name}.json")
    man = dict(created=date.today().isoformat(), generator=f"uavnav.scenes.passage (version {passage.GENERATOR_VERSION})",
               families=list(KEPT), control=list(passage.CONTROL), seeds=[SEEDS.start, SEEDS.stop - 1],
               n_scenes=len(hashes), sha256=hashes)
    (FOLDER / "MANIFEST.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(f"{len(hashes)} scenes -> {FOLDER}")


def test(workers):
    check_manifest(FOLDER)
    run("P11_TEST", str(FOLDER), ["dca", "dca_wm", "wm_cem"], ["sphere10"], workers=workers, log_forecast=True, **options())
    run("P11_TEST_dca_own", str(FOLDER), ["dca"], ["sphere10"], workers=workers, log_forecast=True,
        **dict(options(), rho_cap=DCA_OWN_CAP))


def timing():
    """One development scene of each family (seed 0)."""
    d = RESULTS_DIR.parent / "data" / "scenes" / "passage_dev"
    for f in KEPT + passage.CONTROL:
        sc = passage.make_scene(f, 0)
        save_scene(sc, d / f"{sc.name}.json")
    run("P11_timing", str(d), ["dca", "wm_cem", "dca_wm"], ["sphere10"], workers=1, log_timing=True, **options())


def groups():
    R, own = rep.load("P11_TEST"), rep.load("P11_TEST_dca_own")
    G = {m: rep.of(R, m) for m in ("dca", "wm_cem", "dca_wm")}
    G["dca_own"] = rep.of(own, "dca")
    return {m: G[m] for m in LABEL}


def family(name):
    return name.rsplit("_", 1)[0]


def screening():
    from collections import defaultdict
    rows = [json.loads(x) for x in (RESULTS_DIR / "P10_DIAG_passage.jsonl").read_text(encoding="utf-8").splitlines()]
    T = defaultdict(dict)
    for r in rows:
        T[r["scene_id"].split(":")[1]].setdefault(r["arm"], []).append(clean_success(r))
    L = ["| family | DCA | law forecast + CEM + DCA | kept | DCA + MHTG (not used by the rule) |", "|---|---|---|---|---|"]
    for f in passage.FAMILIES:
        c = {a: sum(T[f][a]) for a in ("kalman", "law_cem", "learned_cem")}
        kept = "control" if f in passage.CONTROL else ("yes" if f in KEPT else "no")
        L.append(f"| {f} | {c['kalman']} / 12 | {c['law_cem']} / 12 | {kept} | {c['learned_cem']} / 12 |")
    return L


def report():
    G = groups()
    main = {m: {s: r for s, r in g.items() if family(s) in KEPT} for m, g in G.items()}
    ctrl = {m: {s: r for s, r in g.items() if family(s) in passage.CONTROL} for m, g in G.items()}
    pairs = [("dca", "dca_wm"), ("dca_own", "dca_wm"), ("wm_cem", "dca_wm")]
    named = lambda D: [(LABEL[a], D[a], LABEL[b], D[b]) for a, b in pairs]          # noqa: E731
    L = ["# P11. Where forecasting matters: forced passages through swept regions", ""]
    if FINDINGS.exists():
        L += [FINDINGS.read_text(encoding="utf-8").strip(), ""]
    L += ["## Screening on development scenes (seeds 0-11)", "",
          "Clean runs. A family is kept when the simulator-law forecast beats DCA by at least 25 points and is clean in",
          "at least 60 %; the rule was written before the runs and does not look at DCA + MHTG.", ""] + screening()
    L += ["", f"## Test: {len(main['dca'])} scenes of the kept families (seeds 1000-1019, run once)", ""]
    L += rep.summary([(LABEL[m], main[m]) for m in LABEL]) + [""] + rep.paired(named(main)) + [""] + rep.efficiency(named(main))
    L += ["", "Clean / collisions, 20 scenes per family (descriptive).", "",
          "| family | " + " | ".join(LABEL.values()) + " |", "|---" * (len(LABEL) + 1) + "|"]
    for f in KEPT + passage.CONTROL:
        c = []
        for m in LABEL:
            rs = [r for s, r in G[m].items() if family(s) == f]
            c.append(f"{sum(map(clean_success, rs))} / {sum(map(collided, rs))}")
        L.append(f"| {f}{' (control)' if f in passage.CONTROL else ''} | " + " | ".join(c) + " |")
    L += ["", f"## Control family ({len(ctrl['dca'])} scenes)", ""] + rep.summary([(LABEL[m], ctrl[m]) for m in LABEL])
    if (RESULTS_DIR / "P11_timing.jsonl").exists():
        L += ["", "## Compute time", "", "One process, one development scene per family.", ""] + rep.timing([("passage", "P11_timing")])
    (REPORTS_DIR / "P11_results.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["scenes", "test", "timing", "report"])
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    test(a.workers) if a.part == "test" else globals()[a.part]()
