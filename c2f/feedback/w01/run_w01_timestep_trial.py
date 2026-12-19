"""Run W01 with a larger fixed step and the same physical 6 µs nominal force bins."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

import run_reference_feedback as replay
import run_average6_feedback as average
from run_w01_followup import linux


OUTPUT = average.W01_OUTPUT / "feedback_timestep_avg6us_trials_01"
DEFAULT_STEPS_US = (0.5, 1.0)


def prepare(original_target, original_force, bins, output, step, end, *, interval=6e-6):
    import numpy as np

    ratio = round(step / replay.STEP)
    if ratio < 2 or abs(step - ratio * replay.STEP) > 1e-17 or not 0 < end <= 0.130:
        raise ValueError("Require an integer multiple of 0.25 µs and an end time within (0,130] ms")
    with original_target.open("rb") as stream:
        magic, nodes, moving, records, captures = struct.unpack("<8siiqq", stream.read(32))
        if (magic, nodes, moving) != (b"W01NAT2\0", 403, 193) or records != captures + 1:
            raise ValueError("Invalid quarter-step W01 target")
        node_header = stream.read(nodes * 24)
    with original_force.open("rb") as stream:
        magic, nodes, active, captures = struct.unpack("<8siiq", stream.read(24))
        if (magic, nodes, active) != (b"W01NCF2\0", 403, 257) or records != captures + 1:
            raise ValueError("Invalid quarter-step W01 force header")
        dof_header = stream.read(active * 24)

    clock = [(0, 0., 0., step)]
    while clock[-1][1] <= end:
        n, t, _, _ = clock[-1]
        clock.append((n + 1, t + step, step, step))
    count = len(clock) - 1
    if count * ratio >= records:
        raise ValueError("Missing terminal quarter-step target frame")
    clock_dtype = [("cycle", "<i4"), ("time", "<f8"), ("dt1", "<f8"), ("dt2", "<f8")]
    q_dtype = np.dtype(clock_dtype + [("angles", "<f8", (5,)), ("data", "<f8", (moving, 6))])
    f_dtype = np.dtype(clock_dtype + [("force", "<f8", (active,))])
    quarter = np.memmap(original_target, mode="r", dtype=q_dtype, offset=32 + len(node_header), shape=(records,))
    clock = np.asarray(clock, dtype=clock_dtype)
    with np.load(bins, allow_pickle=False) as table:
        edges, means = table["edges_s"], table["force_n"]
    if (means.shape != (len(edges) - 1, active) or edges[0] != 0. or not np.isfinite(means).all()
            or not np.allclose(np.diff(edges)[:-1], interval, rtol=0, atol=2e-16)):
        raise ValueError(f"Invalid physical {interval * 1e6:g} µs bins")

    output.mkdir(parents=True, exist_ok=False)
    target_path, force_path = output / "target.bin", output / "correction_native.bin"
    max_source_drift = 0.
    with target_path.open("xb") as qfile, force_path.open("xb") as ffile:
        qfile.write(struct.pack("<8siiqq", b"W01NAT2\0", nodes, moving, count+1, count) + node_header)
        ffile.write(struct.pack("<8siiq", b"W01NCF2\0", nodes, active, count) + dof_header)
        for first in range(0, count + 1, 2048):
            stop = min(count + 1, first + 2048)
            windows = clock[first:stop]
            source_first, source_stop = max(0, first - 1), min(count + 1, stop + 1)
            source = quarter[source_first * ratio:source_stop * ratio:ratio].copy()
            index = np.arange(first, stop)
            current = index - source_first
            q = source["data"][:, :, :2]
            target = source[current].copy()
            drift = np.max(np.abs(target["time"] - windows["time"]))
            max_source_drift = max(max_source_drift, float(drift))
            if drift > 4e-12:
                raise ValueError("Quarter-step trajectory does not align to the coarser clock")
            for col in clock.dtype.names:
                target[col] = windows[col]
            target["data"][:, :, 2:4] = (q[current] - q[np.maximum(0, index-1)-source_first]) / step
            target["data"][:, :, 4:6] = (q[np.minimum(count, index+1)-source_first] - q[current]) / step
            qfile.write(target.tobytes())

            cell = clock[first:min(count, stop)]
            left = cell["time"] - cell["dt1"] / 2
            width = (cell["dt1"] + cell["dt2"]) / 2
            right = left + width
            before = np.searchsorted(edges, left, side="right") - 1
            after = np.searchsorted(edges, right, side="left") - 1
            if np.any((after - before > 1) | (before < 0) | (after >= len(means))):
                raise ValueError(f"Invalid overlap of candidate native cells and {interval * 1e6:g} µs bins")
            fraction = np.clip((edges[before + 1] - left) / width, 0., 1.)
            force = np.empty(len(cell), dtype=f_dtype)
            for col in clock.dtype.names:
                force[col] = cell[col]
            force["force"] = fraction[:, None] * means[before] + (1. - fraction[:, None]) * means[after]
            ffile.write(force.tobytes())
    receipt = {
        "step_s": step, "end_s": end, "averaging_interval_s": interval, "native_cells": count,
        "last_cell_s": float(clock[-2]["time"]), "max_reference_clock_drift_s": max_source_drift,
        "target_sha256": replay.sha256(target_path), "force_sha256": replay.sha256(force_path),
        "target_scope": "Feedback and scoring positions restricted from the verified quarter-step F2 reference; velocities restaggered for the candidate step. The target is not used for a force probe.",
        "nominal_force_scope": f"The existing {interval * 1e6:g} µs physical impulse means, integrated on the candidate velocity cells.",
    }
    replay.write_status(output / "inputs.json", receipt)
    return receipt


def solve(directory, repo, cpu):
    prep = directory / "inputs"
    receipt = json.loads((prep / "inputs.json").read_text(encoding="utf-8"))
    target, force = prep / "target.bin", prep / "correction_native.bin"
    for key, path in (("target_sha256", target), ("force_sha256", force)):
        if replay.sha256(path) != receipt[key]:
            raise ValueError(f"Prepared input checksum mismatch: {path}")
    native, source, _, _ = replay.inputs(repo, hashes=False, settings=replay.FULL_SETTINGS)
    replay.verify_reused_engine(repo, native, average.ENGINE)
    available = os.sched_getaffinity(0)
    cpu = cpu if cpu is not None else 14 if 14 in available else min(available)
    if cpu not in available:
        raise ValueError(f"CPU {cpu} unavailable")
    settings = replay.ReplaySettings(end_s=receipt["end_s"], step=receipt["step_s"], start_cycle=0,
                                     stop_cycle=receipt["native_cells"], pulse_cycle=0, pulse_dv=0.)
    name = "reference_feedback"
    result = replay.run_case(repo, directory, name, average.ENGINE, cpu, source, force, target,
                             replay.FEEDBACK, settings=settings,
                             nominal_force_sha256=receipt["force_sha256"], target_sha256=receipt["target_sha256"])
    trace = directory / name / "w01_feedback_history.csv"
    if trace.exists():
        result["trajectory"] = replay.summarize_trace(trace, settings=settings)
    replay.write_status(directory / "result.json", result)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=replay.SOURCE_REPO)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--steps-us", type=float, nargs="+", default=DEFAULT_STEPS_US)
    parser.add_argument("--end-ms", type=float, default=130.)
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--solve", action="store_true", help="WSL worker for a prepared experiment")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    repo, output = args.repo.resolve(), args.output.resolve()
    if args.solve:
        solve(output, repo, args.cpu)
        return
    native, _, original, target = replay.inputs(repo, hashes=False, settings=replay.FULL_SETTINGS)
    average.verified_force(original)
    replay.verify_reused_engine(repo, native, average.ENGINE)
    bins = average.AVERAGING / "labels/avg6us/interval_table.npz"
    output.mkdir(parents=True, exist_ok=False)
    state = {"phase": "preparing", "requested_end_ms": args.end_ms, "trials": {}}
    for number in args.steps_us:
        tag = f"h{number:g}us".replace(".", "p")
        directory = output / tag
        directory.mkdir()
        state["phase"] = tag
        replay.write_status(output / "status.json", state)
        state["trials"][tag] = prepare(target, original, bins, directory / "inputs", number * 1e-6, args.end_ms * 1e-3)
        if not args.prepare_only:
            worker = Path(__file__).resolve()
            cpu = ["--cpu", str(args.cpu)] if args.cpu is not None else []
            command = (["wsl.exe", "-d", "Ubuntu", "--exec", "python3", "-B", "-u", linux(worker), "--solve",
                        "--repo", linux(repo), "--output", linux(directory), *cpu] if os.name == "nt"
                       else [sys.executable, "-B", "-u", str(worker), "--solve", "--repo", str(repo),
                             "--output", str(directory), *cpu])
            state["trials"][tag]["worker_exit_code"] = replay.run_logged(command, directory / "launcher.log", timeout=7200)
    state["phase"] = "prepared" if args.prepare_only else "workers_exited"
    replay.write_status(output / "status.json", state)


if __name__ == "__main__":
    main()
