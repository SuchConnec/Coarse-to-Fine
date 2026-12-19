#!/usr/bin/env python3
"""Extract the master coarse time grid from nodal_trajectory.txt."""
from __future__ import annotations
import argparse
from pathlib import Path


def parse_float(text: str) -> float:
    return float(text.replace("D", "E").replace("d", "e"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trajectory", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    seen = set()
    rows = []
    with args.trajectory.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            cycle = int(parts[0])
            time = parse_float(parts[1])
            if cycle not in seen:
                seen.add(cycle)
                rows.append((cycle, time))

    rows.sort(key=lambda row: row[0])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        f.write("# cycle time\n")
        for cycle, time in rows:
            f.write(f"{cycle:d} {time:.16E}\n")


if __name__ == "__main__":
    main()
