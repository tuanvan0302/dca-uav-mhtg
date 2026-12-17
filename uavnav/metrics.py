"""Episode outcome classes and summary tables."""
from collections import defaultdict

import numpy as np

Z_FLOOR, BAND_TOL = 0.8, 0.05
CLEAN_CLEARANCE = 0.5     # = d_safe


def collided(r):
    return r["min_clearance"] is not None and r["min_clearance"] < 0


def band_violation(r):
    zc = r.get("z_ceil")
    return r["z_min"] < Z_FLOOR - BAND_TOL or (zc is not None and r["z_max"] > zc + BAND_TOL)


def success(r):
    """Reached the goal without touching any obstacle."""
    return bool(r["reached"]) and not collided(r)


def clean_success(r):
    """Success with the full safety margin kept and the flight band respected."""
    return success(r) and r["min_clearance"] >= CLEAN_CLEARANCE and not band_violation(r)


def outcome(r):
    if collided(r):
        return "collision"
    return "reached" if r["reached"] else "timeout"


def _mean(xs, nd=2):
    xs = [x for x in xs if x is not None]
    return f"{np.mean(xs):.{nd}f}" if xs else "-"


def summary_rows(rows, keys=("sensor", "config")):
    """Aggregate per group: counts and means (time / energy over successful runs)."""
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r.get(k) for k in keys)].append(r)
    out = []
    for g, rs in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        ok = [r for r in rs if success(r)]
        out.append(dict(zip(keys, g), n=len(rs), success=len(ok), clean=sum(clean_success(r) for r in rs),
                        collision=sum(collided(r) for r in rs),
                        timeout=sum(not r["reached"] and not collided(r) for r in rs),
                        time=_mean([r["flight_time_s"] for r in ok]),
                        energy=_mean([r["energy_kj"] for r in ok]),
                        clearance=_mean([r["min_clearance"] for r in rs])))
    return out


def markdown_table(rows, keys=("sensor", "config")):
    srows = summary_rows(rows, keys)
    head = list(keys) + ["n", "success", "clean", "collision", "timeout", "time s (succ.)",
                         "energy kJ (succ.)", "mean min clearance m"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for s in srows:
        vals = [str(s[k]) for k in keys] + [str(s[k]) for k in ("n", "success", "clean", "collision", "timeout",
                                                                 "time", "energy", "clearance")]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)
