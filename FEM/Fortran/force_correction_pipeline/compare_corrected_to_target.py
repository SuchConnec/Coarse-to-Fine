#!/usr/bin/env python3
"""Compare corrected coarse nodal trajectory against target_kinematics.txt."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import math


def fnum(text: str) -> float:
    return float(text.replace("D", "E").replace("d", "e"))


def read_state(path: Path):
    data = {}
    for lineno, line in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        p = s.split()
        if len(p) < 11:
            raise ValueError(f"{path}:{lineno}: expected 11 columns")
        cycle = int(p[0]); time = fnum(p[1]); nid = int(p[2])
        data[(cycle, nid)] = {
            "time": time,
            "x": fnum(p[3]), "y": fnum(p[4]),
            "dx": fnum(p[5]), "dy": fnum(p[6]),
            "vx": fnum(p[7]), "vy": fnum(p[8]),
            "ax": fnum(p[9]), "ay": fnum(p[10]),
        }
    return data


def norm2(a: float, b: float) -> float:
    return math.sqrt(a * a + b * b)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corrected", required=True, type=Path)
    ap.add_argument("--target", required=True, type=Path)
    ap.add_argument("--summary", required=True, type=Path)
    ap.add_argument("--csv", type=Path)
    ap.add_argument("--time-tol", type=float, default=1e-10)
    args = ap.parse_args()

    corrected = read_state(args.corrected)
    target = read_state(args.target)
    common = sorted(set(corrected) & set(target))
    if not common:
        raise ValueError("no common (cycle,node_id) records between corrected and target")

    sums = {"pos_l2": 0.0, "disp_l2": 0.0, "vel_l2": 0.0, "acc_l2": 0.0}
    maxs = {k: 0.0 for k in sums}
    rows = []
    for key in common:
        c = corrected[key]; t = target[key]
        if abs(c["time"] - t["time"]) > args.time_tol:
            raise ValueError(f"time mismatch at {key}: {c['time']} vs {t['time']}")
        errs = {
            "pos_l2": norm2(c["x"] - t["x"], c["y"] - t["y"]),
            "disp_l2": norm2(c["dx"] - t["dx"], c["dy"] - t["dy"]),
            "vel_l2": norm2(c["vx"] - t["vx"], c["vy"] - t["vy"]),
            "acc_l2": norm2(c["ax"] - t["ax"], c["ay"] - t["ay"]),
        }
        for name, value in errs.items():
            sums[name] += value * value
            maxs[name] = max(maxs[name], value)
        rows.append((key[0], t["time"], key[1], errs))

    n = len(common)
    summary = {
        "num_common_records": n,
        "num_corrected_records": len(corrected),
        "num_target_records": len(target),
        "rms": {name: math.sqrt(value / n) for name, value in sums.items()},
        "max": maxs,
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", encoding="utf-8") as f:
            f.write("cycle,time,node_id,pos_l2,disp_l2,vel_l2,acc_l2\n")
            for cycle, time, nid, errs in rows:
                f.write(
                    f"{cycle:d},{time:.16E},{nid:d},{errs['pos_l2']:.16E},"
                    f"{errs['disp_l2']:.16E},{errs['vel_l2']:.16E},{errs['acc_l2']:.16E}\n"
                )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
