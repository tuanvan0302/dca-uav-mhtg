"""Write hard scenes (uavnav.scenes.hard) as JSON files.

  python scripts/make_hard_scenes.py --set probe --seeds 0-11            # data/scenes/hard_probe/
  python scripts/make_hard_scenes.py --set val --seeds 0-9 --speeds base,fast
  python scripts/make_hard_scenes.py --set test2 --seeds 2000-2014 --speeds base,fast --manifest
--manifest freezes a test set: MANIFEST.json with the SHA-256 of every scene; refuses to overwrite.
"""
import argparse
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uavnav.paths import SCENES_DIR  # noqa: E402
from uavnav.scenes.hard import FAMILIES, SPEEDS, make_scene  # noqa: E402
from uavnav.scenes.io import save_scene  # noqa: E402


def seed_range(spec):
    lo, hi = (int(x) for x in spec.split("-"))
    return range(lo, hi + 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, help="output folder data/scenes/hard_<set>")
    ap.add_argument("--seeds", required=True, help="e.g. 0-11")
    ap.add_argument("--families", default=",".join(FAMILIES))
    ap.add_argument("--speeds", default="base")
    ap.add_argument("--manifest", action="store_true")
    a = ap.parse_args()
    out = SCENES_DIR / f"hard_{a.set}"
    if a.manifest and (out / "MANIFEST.json").exists():
        raise SystemExit(f"{out} is frozen (MANIFEST.json exists)")
    n, hashes = 0, {}
    for fam in a.families.split(","):
        for sp in a.speeds.split(","):
            if sp not in SPEEDS:
                raise SystemExit(f"unknown speed class {sp}")
            for s in seed_range(a.seeds):
                sc = make_scene(fam, sp, s)
                hashes[f"{sc.name}.json"] = save_scene(sc, out / f"{sc.name}.json")
                n += 1
    if a.manifest:
        man = dict(created=date.today().isoformat(), generator="uavnav.scenes.hard (version 3)", seeds=a.seeds,
                   families=a.families.split(","), speeds=a.speeds.split(","), n_scenes=n, sha256=hashes)
        (out / "MANIFEST.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(f"{n} scenes -> {out}")
