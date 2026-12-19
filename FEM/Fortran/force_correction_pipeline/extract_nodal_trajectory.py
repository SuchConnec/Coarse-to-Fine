#!/usr/bin/env python3
"""Convert nodal_trajectory.txt to a compact npz trajectory file.

Input columns:
  cycle time node_id x y dx dy vx vy ax ay

Output arrays:
  cycles, times, node_ids, x, d, v, a
where x/d/v/a have shape (nt, nnodes, 2).
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np


def fnum(text: str) -> float:
    return float(text.replace("D", "E").replace("d", "e"))


def iter_rows(path: Path):
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for lineno, line in enumerate(f, 1):
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            p = s.split()
            if len(p) < 11:
                raise ValueError(f"{path}:{lineno}: expected 11 columns, got {len(p)}")
            yield (
                int(p[0]), fnum(p[1]), int(p[2]),
                fnum(p[3]), fnum(p[4]), fnum(p[5]), fnum(p[6]),
                fnum(p[7]), fnum(p[8]), fnum(p[9]), fnum(p[10]),
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trajectory", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    cycles = {}
    node_ids = set()
    for row in iter_rows(args.trajectory):
        cycle, time, nid = row[:3]
        cycles.setdefault(cycle, time)
        node_ids.add(nid)

    cycle_items = sorted(cycles.items())
    cycle_values = np.array([c for c, _ in cycle_items], dtype=np.int64)
    time_values = np.array([t for _, t in cycle_items], dtype=np.float64)
    node_values = np.array(sorted(node_ids), dtype=np.int64)

    c_index = {int(c): i for i, c in enumerate(cycle_values)}
    n_index = {int(n): i for i, n in enumerate(node_values)}
    shape = (len(cycle_values), len(node_values), 2)
    x = np.full(shape, np.nan, dtype=np.float64)
    d = np.full(shape, np.nan, dtype=np.float64)
    v = np.full(shape, np.nan, dtype=np.float64)
    a = np.full(shape, np.nan, dtype=np.float64)

    for row in iter_rows(args.trajectory):
        cycle, time, nid, xx, yy, dx, dy, vx, vy, ax, ay = row
        i = c_index[cycle]
        j = n_index[nid]
        x[i, j] = (xx, yy)
        d[i, j] = (dx, dy)
        v[i, j] = (vx, vy)
        a[i, j] = (ax, ay)

    if np.isnan(x).any() or np.isnan(d).any() or np.isnan(v).any() or np.isnan(a).any():
        raise ValueError("trajectory is incomplete: at least one cycle/node record is missing")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        cycles=cycle_values,
        times=time_values,
        node_ids=node_values,
        x=x,
        d=d,
        v=v,
        a=a,
    )


if __name__ == "__main__":
    main()
