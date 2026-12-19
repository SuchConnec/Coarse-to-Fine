#!/usr/bin/env python3
"""Compute correction_force.txt from target kinematics and coarse forces.

The correction is matched by physical time, not by NCYCLE.  For every
coarse force row at time t, the target acceleration is linearly
interpolated from target_kinematics.txt for the same node:

    F_corr(t) = m_coarse * a_target(t) - F_total_coarse(t)

The output keeps the coarse-force cycle column as metadata because the
Fortran hook is now driven by the time column.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left
import math
import sys
from collections import defaultdict
from pathlib import Path


def fnum(text: str) -> float:
    return float(text.replace("D", "E").replace("d", "e"))


def read_target_series(path: Path) -> dict[int, list[tuple[float, float, float]]]:
    series: dict[int, list[tuple[float, float, float]]] = defaultdict(list)
    for lineno, line in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        p = s.split()
        if len(p) < 11:
            raise ValueError(f"{path}:{lineno}: expected 11 columns")
        nid = int(p[2])
        time = fnum(p[1])
        ax = fnum(p[9])
        ay = fnum(p[10])
        series[nid].append((time, ax, ay))

    if not series:
        raise ValueError(f"empty target file: {path}")

    cleaned: dict[int, list[tuple[float, float, float]]] = {}
    for nid, rows in series.items():
        rows.sort(key=lambda r: r[0])
        merged: list[tuple[float, float, float]] = []
        for row in rows:
            if merged and row[0] == merged[-1][0]:
                raise ValueError(f"duplicate target time for node {nid}: {row[0]}")
            else:
                merged.append(row)
        cleaned[nid] = merged
    return cleaned


def interp_accel(
    rows: list[tuple[float, float, float]],
    time: float,
    tol: float,
    allow_extrapolate: bool,
) -> tuple[float, float] | None:
    if not rows:
        return None

    first_t, first_ax, first_ay = rows[0]
    last_t, last_ax, last_ay = rows[-1]
    endpoint_tol = max(tol, 64 * sys.float_info.epsilon *
                       max(abs(time), abs(first_t), abs(last_t), sys.float_info.min))
    if time < first_t - endpoint_tol or time > last_t + endpoint_tol:
        if not allow_extrapolate:
            return None
    if time <= first_t:
        return first_ax, first_ay
    if time >= last_t:
        return last_ax, last_ay
    hi = bisect_left(rows, (time, -math.inf, -math.inf))
    t0, ax0, ay0 = rows[hi - 1]
    t1, ax1, ay1 = rows[hi]
    if t1 <= t0:
        raise ValueError("nonpositive target interval")
    alpha = (time-t0)/(t1-t0)
    return ax0+alpha*(ax1-ax0), ay0+alpha*(ay1-ay0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True, type=Path)
    ap.add_argument("--coarse-force", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--time-tol", type=float, default=0.0)
    ap.add_argument("--allow-extrapolate", action="store_true")
    args = ap.parse_args()

    target = read_target_series(args.target)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    missing_nodes: set[int] = set()
    outside_range = 0
    written = 0

    with args.coarse_force.open("r", encoding="utf-8", errors="ignore") as fin, args.out.open("w", encoding="utf-8") as fout:
        fout.write("# cycle time node_id fx_corr fy_corr\n")
        for lineno, line in enumerate(fin, 1):
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            p = s.split()
            if len(p) < 6:
                raise ValueError(f"{args.coarse_force}:{lineno}: expected 6 columns")

            cycle = int(p[0])
            time = fnum(p[1])
            nid = int(p[2])
            mass = fnum(p[3])
            fx_total = fnum(p[4])
            fy_total = fnum(p[5])

            rows = target.get(nid)
            if rows is None:
                missing_nodes.add(nid)
                continue

            accel = interp_accel(rows, time, args.time_tol, args.allow_extrapolate)
            if accel is None:
                raise ValueError(f"force time {time} outside target range for node {nid}")

            ax, ay = accel
            fx_corr = mass * ax - fx_total
            fy_corr = mass * ay - fy_total
            fout.write(
                f"{cycle:d} {time:.16E} {nid:d} "
                f"{fx_corr:.16E} {fy_corr:.16E}\n"
            )
            written += 1

    if missing_nodes:
        sample = sorted(missing_nodes)[:20]
        raise ValueError(
            f"coarse force contains node ids absent from target: {sample}"
        )
    if written == 0:
        raise ValueError("no correction rows were written")
    if outside_range:
        print(
            f"skipped {outside_range} coarse force rows outside target time range; "
            "use --allow-extrapolate only if this is intentional"
        )


if __name__ == "__main__":
    main()
