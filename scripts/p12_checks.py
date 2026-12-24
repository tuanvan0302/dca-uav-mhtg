"""Extra tables of step P12 (no new flights): flight time with the P10/P11 definition and pairs between rivals.

  python scripts/p12_checks.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_p12 import OURS, load  # noqa: E402
from uavnav.metrics import clean_success, collided  # noqa: E402
from uavnav.stats import compare_paired  # noqa: E402


def success(r):
    return r["reached"] and not collided(r)


def time_row(a, b, ok, key="flight_time_s"):
    x = np.array([[a[n][key], b[n][key]] for n in sorted(a) if ok(a[n]) and ok(b[n])])
    d = x[:, 1] - x[:, 0]
    rng = np.random.default_rng(0)
    bs = [rng.choice(d, len(d)).mean() for _ in range(10000)]
    return (f"n {len(d):3d}  {x[:, 0].mean():6.2f} -> {x[:, 1].mean():6.2f}  {d.mean():+.2f} "
            f"[{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}]  {100 * d.mean() / x[:, 0].mean():+.0f} %")


def main():
    G = load()
    names = sorted(G[OURS])
    for k, g in G.items():
        print(f"{k:30s} success {sum(map(success, g.values()))}  clean {sum(map(clean_success, g.values()))}  "
              f"collisions {sum(map(collided, g.values()))}  solver failures {sum(r['solver_failures'] for r in g.values())}  "
              f"band {sum(r['envelope_violations'] > 0 for r in g.values())}")
    for k in G:
        if k != OURS:
            print(f"\n{k} -> {OURS}")
            for label, ok, key in (("time, both succeed", success, "flight_time_s"), ("time, both clean", clean_success, "flight_time_s"),
                                   ("energy, both succeed", success, "energy_kj")):
                print(f"  {label:22s}", time_row(G[k], G[OURS], ok, key))
    print("\nOther pairs")
    d2, d1, d13, d06 = list(G)[:4]
    kc, nc = list(G)[-2:]
    for a, b in ((d13, d06), (d1, d13), (d2, nc), (kc, OURS), (d2, kc), (nc, OURS)):
        print(f"{a} -> {b}")
        for label, f in (("clean", clean_success), ("no collision", lambda r: not collided(r))):
            c = compare_paired([f(G[a][n]) for n in names], [f(G[b][n]) for n in names])
            print(f"  {label:22s} {100 * c['diff']:+.1f} [{100 * c['ci_low']:+.1f}, {100 * c['ci_high']:+.1f}]  p {c['p_mcnemar']:.2g}")
        print("  time, both succeed    ", time_row(G[a], G[b], success))


if __name__ == "__main__":
    main()
