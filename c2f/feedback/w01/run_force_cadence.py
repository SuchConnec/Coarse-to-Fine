"""Try slower correction updates while keeping W01's certified 0.25-us integrator."""
from argparse import ArgumentParser, ArgumentTypeError
from dataclasses import replace
import json
import math
import os
from pathlib import Path

import run_average6_feedback as averaged
import run_reference_feedback as replay
from native_cadence_source import generate_cadence_source


SUITE = (("hold", 2), ("hold", 4), ("hold", 8), ("pulse", 2), ("pulse", 4))
OUTPUT = averaged.W01_OUTPUT / "feedback_cadence_pilot_01"
BASELINE = averaged.OUTPUT / "reference_feedback"


def parse_case(value):
    mode, sep, interval = value.partition(":")
    if not sep or mode not in {"hold", "pulse"} or not interval.isascii() or not interval.isdecimal():
        raise ArgumentTypeError("Use hold:K or pulse:K with a positive integer K")
    steps = int(interval)
    if not 1 <= steps <= replay.FULL_SETTINGS.stop_cycle:
        raise ArgumentTypeError("K must fit in the W01 force table")
    return mode, steps


def stage_cadence(scratch, mode, steps, cells):
    name = "w01_force_cadence.cfg"
    (scratch / name).write_text(f"{mode} {steps} {cells}\n", encoding="ascii")
    return (name,)


def matched_summary(baseline, changed, settings):
    base = replay.TraceSummary()
    trial = replay.TraceSummary()
    traces = (replay.read_trace(baseline / "w01_feedback_history.csv", replay.FULL_SETTINGS),
              replay.read_trace(changed / "w01_feedback_history.csv", settings))
    for reference_row, changed_row in zip(*traces):
        if reference_row[:2] != changed_row[:2]:
            raise ValueError("The cadence trial clock differs from the per-step baseline")
        base.add(reference_row)
        trial.add(changed_row)
    if not base.count:
        raise ValueError("The cadence trial stopped before writing comparable motion data")
    return {
        "baseline": base.recorded(settings),
        "cadence_trial": trial.recorded(settings),
        "baseline_path": str(baseline),
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=replay.SOURCE_REPO)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--end-ms", type=float, default=80.0, help="Pilot horizon; 130 to include the full simulation")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--suite", action="store_true", help="Default suite: hold K=2,4,8 and pulse K=2,4")
    selection.add_argument("--case", action="append", type=parse_case, help="Individual case such as hold:4")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()

    end_s = args.end_ms * 1e-3
    if not math.isfinite(end_s) or not replay.STEP <= end_s <= replay.FULL_SETTINGS.end_s:
        parser.error("--end-ms must select a positive number of native steps through 130 ms")
    last_cycle = round(end_s / replay.STEP)
    if not math.isclose(end_s, last_cycle * replay.STEP, rel_tol=0.0, abs_tol=1e-13):
        parser.error("--end-ms must align with the 0.25-us grid")
    cases = args.case or SUITE
    if len(cases) != len(set(cases)):
        parser.error("Duplicate cadence cases")
    cells = last_cycle + 1
    settings = replace(replay.FULL_SETTINGS, end_s=end_s, stop_cycle=cells,
                       pulse_cycle=min(replay.FULL_SETTINGS.pulse_cycle, last_cycle))
    repo = args.repo.resolve()
    output = args.output.resolve()
    native, source, original, target = replay.inputs(repo, hashes=False, settings=settings)
    force = averaged.verified_force(original)
    baseline = BASELINE.resolve()
    baseline_audit = json.loads((baseline / "status.json").read_text(encoding="utf-8"))
    if (baseline_audit.get("normal_termination") is not True
            or baseline_audit.get("target_sha256") != replay.TARGET_SHA
            or baseline_audit.get("nominal_force_sha256") != averaged.EXPECTED_AVG_SHA
            or baseline_audit.get("gains") != list(replay.FEEDBACK)
            or not (baseline / "w01_feedback_history.csv").is_file()):
        raise ValueError("The 6-us averaged per-step feedback baseline is unavailable")
    details = {
        "phase": "preflight_passed", "integration_step_s": settings.step,
        "nominal_force_averaging_s": 6e-6, "nominal_force": str(force),
        "nominal_force_sha256": averaged.EXPECTED_AVG_SHA,
        "target": str(target), "target_sha256": replay.TARGET_SHA,
        "reference_feedback_gains": replay.FEEDBACK, "requested_end_s": settings.end_s,
        "planned_native_cells": cells, "baseline": str(baseline), "output": str(output),
        "cases": [dict(mode=mode, every_native_steps=steps, cadence_s=steps * settings.step)
                  for mode, steps in cases],
        "modes": {
            "hold": "Original per-cell nominal force; begin each block by reevaluating PD, then hold it",
            "pulse": "Apply exact nominal block impulse plus held PD impulse at the first native cell; zero correction at all other cells",
        },
    }
    if args.preflight:
        print(json.dumps(details, indent=2), flush=True)
        return
    if os.name == "nt":
        raise RuntimeError("This project engine uses WSL Ubuntu. Run the launcher inside Ubuntu.")

    allowed = os.sched_getaffinity(0)
    cpu = args.cpu if args.cpu is not None else (14 if 14 in allowed else min(allowed))
    if cpu not in allowed:
        raise ValueError(f"Requested CPU {cpu} is outside the current affinity")
    output.mkdir(parents=True, exist_ok=False)
    status = output / "status.json"
    details.update(phase="verifying_inputs", cpu=cpu, runs={})
    replay.write_status(status, details)
    try:
        replay.inputs(repo, hashes=True, settings=settings)
        averaged.verified_force(original, verify_hash=True)
        details["phase"] = "building"
        replay.write_status(status, details)
        engine = replay.build_engine(repo, native, output / "build", source_generator=generate_cadence_source)
        for mode, steps in cases:
            name = f"{mode}_{steps:02d}"
            trial = output / name
            details["phase"] = name
            replay.write_status(status, details)
            result = replay.run_case(
                repo, output, name, engine, cpu, source, force, target, replay.FEEDBACK,
                settings=settings, nominal_force_sha256=averaged.EXPECTED_AVG_SHA,
                stage_extra=lambda scratch: stage_cadence(scratch, mode, steps, cells),
            )
            details["runs"][name] = result
            if result["observed_feedback_history"]:
                comparison = matched_summary(baseline, trial, settings)
                replay.write_status(trial / "comparison_vs_per_step.json", comparison)
            replay.write_status(status, details)
        details["phase"] = "all_processes_exited"
        replay.write_status(status, details)
    except Exception as error:
        details.update(phase="launcher_failed", error=repr(error))
        replay.write_status(status, details)
        raise


if __name__ == "__main__":
    main()
