#!/usr/bin/env python3
"""Create target_kinematics.txt on the coarse-model time grid.

The master time axis is coarse_time_grid.txt. Fine results are first linearly
interpolated in physical time TT to each coarse TT, then spatially interpolated
from fine Q4 nodes to each coarse node using fine_to_coarse_map.txt.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np


def fnum(text: str) -> float:
    return float(text.replace("D", "E").replace("d", "e"))


def load_time_grid(path: Path):
    rows = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        p = s.split()
        rows.append((int(p[0]), fnum(p[1])))
    if not rows:
        raise ValueError(f"empty coarse time grid: {path}")
    return rows


def load_map(path: Path):
    rows = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        p = s.split()
        if len(p) < 10:
            raise ValueError(f"map row needs at least 10 columns: {line}")
        rows.append((
            int(p[0]),
            [int(p[2]), int(p[3]), int(p[4]), int(p[5])],
            np.array([fnum(p[6]), fnum(p[7]), fnum(p[8]), fnum(p[9])], dtype=np.float64),
        ))
    if not rows:
        raise ValueError(f"empty fine-to-coarse map: {path}")
    return rows


def interp_subset(times_f: np.ndarray, values: np.ndarray, target_times: np.ndarray, used_indices: list[int]) -> np.ndarray:
    out = np.empty((len(target_times), len(used_indices), 2), dtype=np.float64)
    for local_j, idx in enumerate(used_indices):
        out[:, local_j, 0] = np.interp(target_times, times_f, values[:, idx, 0])
        out[:, local_j, 1] = np.interp(target_times, times_f, values[:, idx, 1])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--coarse-time-grid", required=True, type=Path)
    ap.add_argument("--fine-trajectory-npz", required=True, type=Path)
    ap.add_argument("--fine-to-coarse-map", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--allow-extrapolate", action="store_true")
    args = ap.parse_args()

    coarse_grid = load_time_grid(args.coarse_time_grid)
    target_cycles = np.array([c for c, _ in coarse_grid], dtype=np.int64)
    target_times = np.array([t for _, t in coarse_grid], dtype=np.float64)

    fine = np.load(args.fine_trajectory_npz)
    times_f = np.asarray(fine["times"], dtype=np.float64)
    fine_node_ids = np.asarray(fine["node_ids"], dtype=np.int64)
    id_to_idx = {int(nid): i for i, nid in enumerate(fine_node_ids)}

    if not args.allow_extrapolate:
        if target_times[0] < times_f[0] - 1e-14 or target_times[-1] > times_f[-1] + 1e-14:
            raise ValueError(
                f"coarse time range [{target_times[0]}, {target_times[-1]}] is outside "
                f"fine range [{times_f[0]}, {times_f[-1]}]"
            )

    fmap = load_map(args.fine_to_coarse_map)
    used_ids = sorted({nid for _, fine_ids, _ in fmap for nid in fine_ids})
    missing = [nid for nid in used_ids if nid not in id_to_idx]
    if missing:
        raise ValueError(f"fine trajectory is missing mapped node ids: {missing[:20]}")
    used_indices = [id_to_idx[nid] for nid in used_ids]
    used_local = {nid: i for i, nid in enumerate(used_ids)}

    if "x" in fine.files:
        x_src = fine["x"]
    elif "x0" in fine.files and "d" in fine.files:
        x_src = fine["x0"][None, :, :] + fine["d"]
    else:
        raise ValueError("fine npz must contain x, or contain x0 and d")

    x_tc = interp_subset(times_f, np.asarray(x_src, dtype=np.float64), target_times, used_indices)
    d_tc = interp_subset(times_f, np.asarray(fine["d"], dtype=np.float64), target_times, used_indices)
    v_tc = interp_subset(times_f, np.asarray(fine["v"], dtype=np.float64), target_times, used_indices)
    a_tc = interp_subset(times_f, np.asarray(fine["a"], dtype=np.float64), target_times, used_indices)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        f.write("# cycle time node_id x y dx dy vx vy ax ay\n")
        for it, (cycle, time) in enumerate(zip(target_cycles, target_times)):
            for coarse_id, fine_ids, weights in fmap:
                loc = [used_local[nid] for nid in fine_ids]
                w = weights.reshape(4, 1)
                xt = (w * x_tc[it, loc, :]).sum(axis=0)
                dt = (w * d_tc[it, loc, :]).sum(axis=0)
                vt = (w * v_tc[it, loc, :]).sum(axis=0)
                at = (w * a_tc[it, loc, :]).sum(axis=0)
                f.write(
                    f"{int(cycle):d} {float(time):.16E} {coarse_id:d} "
                    f"{xt[0]:.16E} {xt[1]:.16E} {dt[0]:.16E} {dt[1]:.16E} "
                    f"{vt[0]:.16E} {vt[1]:.16E} {at[0]:.16E} {at[1]:.16E}\n"
                )


if __name__ == "__main__":
    main()
