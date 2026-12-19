"""Score native W01 oracle and GP trajectories at the same outer material nodes."""

from argparse import ArgumentParser
import json
from pathlib import Path
import struct

import numpy as np

from score_w01_radial_grid import (
    CORRECTED_STEP_S, OBSERVER_S, RAW_STEP_S, WINDOWS, lane_score, observer_slots,
    outer_ids, read_metadata, read_observer, summarize,
)


def reference(path, source_coarse, native_dt):
    with path.open("rb") as stream:
        magic, total, moving, frames, captures = struct.unpack("<8siiqq", stream.read(32))
        if magic != b"W01NAT2\0" or frames != captures + 1:
            raise ValueError(f"Unexpected W01 native scoring stream: {path}")
        node_type = np.dtype([("id", "<i4"), ("role", "<i4"), ("rest", "<f8", 2)])
        nodes = np.fromfile(stream, dtype=node_type, count=total)
        offset = stream.tell()
    nodes = nodes[nodes["role"] != 0]
    slots = observer_slots(nodes["id"], outer_ids(read_metadata(source_coarse)))
    if len(nodes) != moving or np.any(nodes["role"][slots] != 1):
        raise ValueError(f"Target does not contain the 64 common free outer material nodes: {path}")
    records = np.dtype([("cycle", "<i4"), ("t", "<f8"), ("other", "<f8", 7),
                        ("state", "<f8", (moving, 6))])
    if path.stat().st_size != offset + frames * records.itemsize:
        raise ValueError(f"Unexpected native scoring bytes: {path}")
    values = np.memmap(path, mode="r", dtype=records, offset=offset, shape=(frames,))
    stride = round(OBSERVER_S / native_dt)
    if values[0]["t"] != 0 or abs(values[stride]["t"] - OBSERVER_S) > 1e-12:
        raise ValueError(f"Native target clock does not match the measurement: {path}")

    def read_selected(start, stop):
        samples = values[stride * start:stride * stop:stride]
        np.testing.assert_array_equal(samples["cycle"], stride * np.arange(start, stop))
        return samples["t"], samples["state"][:, slots, :4]

    return (frames - 1) // stride, read_selected


def score(grid, source, target_root, target, output, lanes, *, oracle=False):
    dt = RAW_STEP_S if oracle else CORRECTED_STEP_S
    reference_count, read_selected = reference(target, target_root, dt)
    score_root = {"grid": grid, "target": str(target), "position_units": "µm", "velocity_units": "m/s",
                  "velocity": "native old half-step", "native_step_s": dt,
                  "scope": "64 common outer free wheel material nodes and inertial XY vector RMS"}
    details, squared = {}, {}
    for lane in lanes:
        folder = output / lane
        folder_status = json.loads((folder / "status.json").read_text(encoding="utf-8"))
        if folder_status.get("fine_target_staged") is not False:
            raise ValueError(f"Unexpected native replay provenance: {folder}")
        series = read_observer(folder, grid, dt)
        squared[lane], details[lane] = lane_score(series, reference_count, read_selected)
        details[lane]["completed_90ms"] = (series.metadata["normal_termination"] and
                                          series.metadata["covers_90ms"] and
                                          folder_status["completed_planned_force_cells"])
    if oracle:
        series = read_observer(source, grid, dt)
        squared["raw"], details["raw"] = lane_score(series, reference_count, read_selected)
    common = min(map(len, squared.values()))
    score_root.update(lanes=details, common_frames=common, common_windows={
        window: {lane: summarize(values[:common], *bounds) for lane, values in squared.items()}
        for window, bounds in WINDOWS.items()
    })
    if oracle:
        improves = all(details["oracle_force"]["windows"][name][field] < details["raw"]["windows"][name][field]
                       for name in WINDOWS for field in ("position_rms_um", "velocity_rms_m_s")
                       if field in details["oracle_force"]["windows"][name] and
                       field in details["raw"]["windows"][name])
        score_root["mesh_viability_passed"] = (details["oracle_force"]["completed_90ms"] and
                                               details["raw"]["native"]["covers_90ms"] and improves)
    return score_root


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--grid", choices=("C64R1", "C64R2"), required=True)
    parser.add_argument("--source", type=Path, required=True, help="Raw coarse case selected for native replay")
    parser.add_argument("--target-root", type=Path, required=True, help="Raw coarse topology of the target file")
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--rollouts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--oracle", action="store_true")
    args = parser.parse_args()
    lanes = ("oracle_force",) if args.oracle else ("nominal_gp", "direct_intercept", "explicit_reference")
    result = score(args.grid, args.source, args.target_root, args.target, args.rollouts, lanes, oracle=args.oracle)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
