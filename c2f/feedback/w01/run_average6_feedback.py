"""Whole W01 with prior 6 µs impulse means, at 0.25 µs solver and feedback steps."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import struct

import run_reference_feedback as replay


DRIVE_F = Path("F:/" if os.name == "nt" else "/mnt/f")
W01_OUTPUT = DRIVE_F / "Coarse-to-Fine/W01-C2F"
AVERAGING = W01_OUTPUT / "averaging_diagnostic_20261119_01"
ENGINE = W01_OUTPUT / "feedback_reference_pulse_01/build/engine_w01_feedback"
OUTPUT = W01_OUTPUT / "feedback_reference_avg6us_full_01"
EXPECTED_AVG_SHA = "176088802ddca9c866f2d5c89323fe37828b6b228f95a0ae5d9b235f6237045f"
FORCE_PREFIX = struct.Struct("<8siiq")
CLOCK_SIZE = struct.calcsize("<iddd")
DOF_SIZE = struct.calcsize("<iiiid")


def verified_force(baseline, averaging=AVERAGING, *, verify_hash=False):
    folder = averaging / "labels/avg6us"
    converted = folder / "correction_native.bin"
    audit = json.loads((folder / "label_audit.json").read_text(encoding="utf-8"))
    if (audit["source_sha256"] != replay.FORCE_SHA
            or audit["sha256"] != EXPECTED_AVG_SHA
            or audit["averaging_interval_s"] != 6e-6
            or audit["native_force_clock_header_preserved"] is not True
            or audit["target_changed"] is not False):
        raise ValueError("Unrecognized W01 6 µs impulse-averaged table")

    with baseline.open("rb") as original, converted.open("rb") as averaged:
        prefix = original.read(FORCE_PREFIX.size)
        magic, node_count, active, frames = FORCE_PREFIX.unpack(prefix)
        if ((magic, node_count, active, frames) != (b"W01NCF2\0", 403, 257, 520005)
                or averaged.read(FORCE_PREFIX.size) != prefix
                or averaged.read(active * DOF_SIZE) != original.read(active * DOF_SIZE)):
            raise ValueError("Averaged and original W01 force maps differ")
        offset = original.tell()
        width = CLOCK_SIZE + struct.calcsize(f"<{active}d")
        if converted.stat().st_size != offset + frames * width:
            raise ValueError("Unexpected size for W01 6 µs force labels")
        for cycle in (0, 1, 23, 24, 25, 311496, 312000, 316000, 520000, frames - 1):
            for stream in (original, averaged):
                stream.seek(offset + width * cycle)
            if original.read(CLOCK_SIZE) != averaged.read(CLOCK_SIZE):
                raise ValueError(f"Averaged table changes the native clock at cycle {cycle}")

    if verify_hash and replay.sha256(converted) != EXPECTED_AVG_SHA:
        raise ValueError("The W01 6 µs force table changed after validation")
    return converted


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=replay.SOURCE_REPO)
    parser.add_argument("--averaging", type=Path, default=AVERAGING)
    parser.add_argument("--engine", type=Path, default=ENGINE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--case", choices=("both", "fixed_force", "reference_feedback"), default="both")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()

    settings = replay.FULL_SETTINGS
    repo = args.repo.resolve()
    native, source, original, target = replay.inputs(repo, hashes=False, settings=settings)
    force = verified_force(original, args.averaging.resolve())
    engine = args.engine.resolve()
    engine_audit = replay.verify_reused_engine(repo, native, engine)
    state = {
        "phase": "preflight_passed", "engine": str(engine), "engine_audit": engine_audit,
        "target": str(target), "target_sha256": replay.TARGET_SHA,
        "nominal_force": str(force), "nominal_force_sha256": EXPECTED_AVG_SHA,
        "originating_native_force_sha256": replay.FORCE_SHA,
        "integration_step_s": settings.step, "feedback_update_s": settings.step,
        "force_averaging_interval_s": 6e-6, "requested_end_s": settings.end_s,
        "feedback_from_s": settings.start_cycle * settings.step, "pulse_enabled": False,
    }
    if args.preflight:
        print(json.dumps(state, indent=2), flush=True)
        return
    if os.name == "nt":
        raise RuntimeError("Run the W01 native engine from WSL Ubuntu")

    allowed = os.sched_getaffinity(0)
    cpu = args.cpu if args.cpu is not None else (14 if 14 in allowed else min(allowed))
    if cpu not in allowed:
        raise ValueError(f"Requested CPU {cpu} is outside the current affinity")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    status_path = output / "status.json"
    cases = {"fixed_force": (0.0, 0.0), "reference_feedback": replay.FEEDBACK}
    names = tuple(cases) if args.case == "both" else (args.case,)
    state.update(phase="verifying_inputs", cpu=cpu, cases=names, runs={})
    replay.write_status(status_path, state)
    try:
        replay.inputs(repo, hashes=True, settings=settings)
        verified_force(original, args.averaging.resolve(), verify_hash=True)
        for name in names:
            state["phase"] = name
            replay.write_status(status_path, state)
            state["runs"][name] = replay.run_case(
                repo, output, name, engine, cpu, source, force, target, cases[name],
                settings=settings, nominal_force_sha256=EXPECTED_AVG_SHA,
            )
        state["phase"] = "processes_exited"
        if args.case == "both":
            replay.compare_traces(output, settings=settings)
        else:
            trace_path = output / args.case / "w01_feedback_history.csv"
            score = replay.summarize_trace(trace_path, settings=settings)
            replay.write_status(output / "summary.json", score)
        replay.write_status(status_path, state)
    except Exception as error:
        state.update(phase="launcher_failed", error=repr(error))
        replay.write_status(status_path, state)
        raise


if __name__ == "__main__":
    main()
