"""Choose the DCA iteration cap N from measured planning times (steps P2.1 / P4.4).

A planning call that runs CEM has CEM_CYCLES control cycles, a DCA-only call one cycle;
the budget of a call is 0.8 x its cycles x 0.25 s. For every logged call:
T(N) = other + CEM + min(N, iterations) x (its own seconds per DCA iteration).
N is the largest value whose 99th percentile of T(N) / budget stays <= 1, for every method
and both kinds of call.

  python scripts/choose_iter_cap.py <timing tag> <output json>
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uavnav.paths import RESULTS_DIR  # noqa: E402
from uavnav.sim import CEM_CYCLES  # noqa: E402

DT, FRAC = 0.25, 0.8
BUDGET = {"dca_only": FRAC * DT, "with_cem": FRAC * CEM_CYCLES * DT}


def load_calls(tag):
    rows = [json.loads(line) for line in (RESULTS_DIR / f"{tag}.jsonl").read_text().splitlines()]
    calls = defaultdict(list)
    for r in rows:
        for o, c, d, it in r["plan_timing"]:
            calls[(r["config"], "with_cem" if c > 0 else "dca_only")].append((o, c, d, it))
    return {k: np.array(v) for k, v in calls.items()}


def p99_time(a, N):
    it = np.maximum(a[:, 3], 1)
    T = a[:, 0] + a[:, 1] + np.minimum(N, a[:, 3]) * a[:, 2] / it
    return float(np.percentile(T, 99))


def choose(tag, n_max=60):
    calls = load_calls(tag)
    table, best = {}, None
    for N in range(1, n_max + 1):
        table[N] = {f"{k[0]} / {k[1]}": p99_time(a, N) for k, a in calls.items()}
        if all(p99_time(a, N) <= BUDGET[k[1]] for k, a in calls.items()):
            best = N
    return best, table


if __name__ == "__main__":
    tag, out = sys.argv[1], sys.argv[2]
    N, table = choose(tag)
    if N is None:
        raise SystemExit("no N meets the budget: " + json.dumps({k: round(v, 4) for k, v in table[1].items()}))
    res = dict(N=N, budget_s=BUDGET,
               rule=f"largest N with P99 of (other + CEM + N x s/iteration) <= 0.8 x cycles x 0.25 s for every "
                    f"method and both kinds of call (DCA only: 1 cycle; with CEM: {CEM_CYCLES} cycles)",
               p99_at_N={k: round(v, 4) for k, v in table[N].items()},
               p99_curve={n: {k: round(v, 4) for k, v in t.items()} for n, t in table.items() if n % 5 == 0})
    (RESULTS_DIR / out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("N", "p99_at_N")}, indent=1))
