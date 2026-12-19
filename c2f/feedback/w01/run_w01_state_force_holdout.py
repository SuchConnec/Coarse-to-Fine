"""Validate a frozen coarse-velocity pulse on two held-out W01 disturbances."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import subprocess

import run_reference_feedback as replay
import run_w01_autonomous_gp as autonomous
import run_w01_recovery_window as pilot
from run_w01_recovery_gp_ab import stage_model
from run_w01_state_force_grid import OUTPUT as GRID


OUTPUT = pilot.ROOT / "recovery_state_force_holdout_01"
HOLDS = {
    "amplitude": {"offset_s": 0.0, "pulse_abs_dv_m_s": 0.0006},
    "timing": {"offset_s": 50e-6, "pulse_abs_dv_m_s": 0.001},
}
SIGNS = {"plus": 1, "minus": -1}
MODES = ("common", "adaptive")
METRICS = ("position_rms_um", "velocity_rms_m_s")
SELECTOR_CONFIG = "w01_recovery_selector.cfg"
SELECTOR_TRACE = "w01_recovery_selector.csv"
LIMIT_M_S = 0.002
DEADBAND_M_S = 1e-10
PULSE_UPDATES = 24


def case_name(test, sign, mode):
    return f"{test}_{sign}_{mode}"


def prepare(output, repo):
    import numpy as np
    from w01_recovery_gp_fit import MODEL_HEADER
    from w01_recovery_scoring import STEP, STRIDE, _native_metadata, _observers

    _, source, nominal = pilot.checked_inputs(repo, check_target=False)
    trained = autonomous.read_json(GRID / "status.json")
    spec = pilot.plan("pilot")
    starter_sha = replay.sha256(source / replay.CORE[2])
    if (trained["phase"] != "scored" or trained["plan"] != spec
            or trained["nominal_sha256"] != nominal["sha256"]
            or trained["starter_sha256"] != starter_sha
            or trained["selection"]["best_per_state"] != {
                "zero": "common", "plus": "kick_minus", "minus": "kick_plus"}):
        raise ValueError("The scored W01 training grid does not match this experiment")
    common = GRID / "models" / "common.bin"
    model_sha = replay.sha256(common)
    with common.open("rb") as stream:
        header = MODEL_HEADER.unpack(stream.read(MODEL_HEADER.size))
    if model_sha != trained["models"]["common"]["sha256"] or header != (
            b"W01RGP1\0", 403, 256, spec["active_start"], spec["active_stop"], 0.0, 0.0):
        raise ValueError("Expected the archived phase-only common force")

    v_plus = trained["states"]["plus"]["probe_half_velocity_m_s"]
    v_minus = trained["states"]["minus"]["probe_half_velocity_m_s"]
    span = v_plus - v_minus
    if not span > 0 or not np.isfinite(span):
        raise ValueError("The original signed training velocities cannot identify a pulse gain")
    # The original best signed pulses have equal and opposite impulses.
    gain = 2.0 * spec["pulse_abs_dv_m_s"] / span
    _, metadata, _ = _native_metadata(pilot.NOMINAL, b"W01NGP1\0")
    coordinates = [(node, axis) for node, _, axis, role, _ in metadata if role == 1]
    coordinate = coordinates.index((spec["pulse_node"], spec["pulse_axis"]))
    zero, _, cols = _observers(GRID / "zero_common", coordinates)
    cases = {}
    for name, settings in HOLDS.items():
        pulse_cycle = spec["pulse_cycle"] + round(settings["offset_s"] / STEP)
        trigger = pulse_cycle + STRIDE
        if (pulse_cycle % STRIDE or trigger < spec["active_start"]
                or trigger + PULSE_UPDATES * STRIDE > spec["active_stop"]):
            raise ValueError(f"{name}: pulse and correction do not fit the common-force window")
        baseline = float(zero[trigger // STRIDE, cols[coordinate] + 2])
        if not np.isfinite(baseline):
            raise ValueError("The archived coarse baseline is not finite")
        cases[name] = dict(settings, pulse_cycle=pulse_cycle, trigger=trigger, baseline_m_s=baseline)
    state = {
        "phase": "prepared", "plan": spec, "cases": cases, "gain": gain, "limit_m_s": LIMIT_M_S,
        "pulse_updates": PULSE_UPDATES, "nominal_sha256": nominal["sha256"],
        "starter_sha256": starter_sha, "common_sha256": model_sha,
        "training_grid_score_sha256": replay.sha256(GRID / "state_force_grid_score.json"),
        "scope": "Known 2.00 m/s and preannounced trigger; F2 used only for scoring this experiment",
    }
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(common, output / "common.bin")
    replay.write_status(output / "status.json", state)
    return state


def solve(output, repo, jobs):
    from native_recovery_selector_source import generate_recovery_selector_source

    state = autonomous.read_json(output / "status.json")
    spec = state["plan"]
    native, source, nominal = pilot.checked_inputs(repo, check_target=False)
    common = output / "common.bin"
    if (spec != pilot.plan("pilot") or nominal["sha256"] != state["nominal_sha256"]
            or replay.sha256(source / replay.CORE[2]) != state["starter_sha256"]
            or replay.sha256(common) != state["common_sha256"]):
        raise ValueError("Native inputs differ from the frozen plan")
    engine = replay.build_engine(repo, native, output / "build",
                                 source_generator=generate_recovery_selector_source)
    settings = replay.ReplaySettings(
        end_s=spec["end_cycle"] * spec["native_step_s"], start_cycle=0, stop_cycle=spec["end_cycle"],
        step=spec["native_step_s"], pulse_cycle=spec["pulse_cycle"], pulse_node=spec["pulse_node"],
        pulse_axis=spec["pulse_axis"],
    )

    def run_lane(test, sign, mode, cpu):
        case = state["cases"][test]
        name = case_name(test, sign, mode)
        pulse = replace(settings, pulse_cycle=case["pulse_cycle"],
                        pulse_dv=SIGNS[sign] * case["pulse_abs_dv_m_s"])

        def stage(scratch):
            configs = stage_model(scratch, common, spec)
            if mode == "common":
                return configs
            text = f"{case['trigger']} {case['baseline_m_s']:.17g} {state['gain']:.17g} {state['limit_m_s']:.17g}\n"
            (scratch / SELECTOR_CONFIG).write_text(text, encoding="ascii")
            return (*configs, SELECTOR_CONFIG)

        result = replay.run_case(repo, output, name, engine, cpu, source, None, None, autonomous.ZERO_PD,
                                 settings=pulse, nominal_force_sha256=None, target_sha256=None,
                                 stage_extra=stage)
        if result["returncode"] not in (0, 88):
            raise RuntimeError(f"Unexpected native exit for {name}; see its engine log")
        return name, result

    def run_group(cpu, lanes):
        return dict(run_lane(test, sign, mode, cpu) for test, sign, mode in lanes)

    allowed = sorted(os.sched_getaffinity(0))
    preferred = [cpu for cpu in (14, 12, 10) if cpu in allowed]
    cpus = (preferred + [cpu for cpu in allowed if cpu not in preferred])[:jobs]
    lanes = [(test, sign, mode) for test in HOLDS for sign in SIGNS for mode in MODES]
    results = {}
    with ThreadPoolExecutor(max_workers=len(cpus)) as pool:
        futures = [pool.submit(run_group, cpu, lanes[i::len(cpus)]) for i, cpu in enumerate(cpus)]
        for future in as_completed(futures):
            results.update(future.result())
            replay.write_status(output / "native_runs.json", results)


def pulse_dv(residual, gain, limit):
    return 0.0 if abs(residual) <= DEADBAND_M_S else min(limit, max(-limit, -gain * residual))


def audit_selector(folder, state, case, observed_v):
    import csv
    import math

    with (folder / SELECTOR_TRACE).open(newline="", encoding="ascii") as stream:
        row, = csv.DictReader(stream)
    spec = state["plan"]
    check = {
        "cycle": case["trigger"], "time_s": case["trigger"] * spec["native_step_s"],
        "node": spec["pulse_node"], "axis": spec["pulse_axis"], "coarse_half_velocity_m_s": observed_v,
        "coarse_baseline_m_s": case["baseline_m_s"], "residual_m_s": observed_v - case["baseline_m_s"],
        "gain": state["gain"], "amplitude_limit_m_s": state["limit_m_s"],
    }
    selected = pulse_dv(check["residual_m_s"], state["gain"], state["limit_m_s"])
    if any(not math.isclose(float(row[k]), value, rel_tol=0.0, abs_tol=2e-12)
           for k, value in dict(check, dv_m_s=selected).items()):
        raise ValueError(f"{folder.name}: selector trace does not match its coarse-state input")
    return dict(check, dv_m_s=selected)


def score(output):
    import numpy as np
    from w01_recovery_gp_fit import MODEL_HEADER, MODEL_ROW
    from w01_recovery_scoring import (
        STRIDE, _fine_states, _map_applied, _motion, _native_metadata, _observers,
        _recovery_trace, _verify_pair_force,
    )

    state = autonomous.read_json(output / "status.json")
    spec = state["plan"]
    runs = autonomous.read_json(output / "native_runs.json")
    start, stop, end = (spec[k] for k in ("active_start", "active_stop", "end_cycle"))
    nominal_bytes, metadata, _ = _native_metadata(pilot.NOMINAL, b"W01NGP1\0")
    free = np.array([i for i, row in enumerate(metadata) if row[3] == 1])
    coordinates = [(metadata[i][0], metadata[i][2]) for i in free]
    masses = np.array([metadata[i][4] for i in free])
    coordinate = coordinates.index((spec["pulse_node"], spec["pulse_axis"]))
    zero_folder = GRID / "zero_common"
    common_control = _map_applied(zero_folder / "w01_native_applied.bin", nominal_bytes)
    zero, zero_nodes, cols = _observers(zero_folder, coordinates)
    zero_audit = autonomous.read_json(zero_folder / "w01_native_force_audit.json")
    if len(common_control) != end or len(zero) < end // STRIDE:
        raise ValueError("The archived unperturbed common-force control is incomplete")
    common_model = output / "common.bin"
    if (replay.sha256(common_model) != state["common_sha256"]
            or replay.sha256(pilot.TARGET) != autonomous.TARGET_SHA):
        raise ValueError("The frozen common force or F2 scoring target has changed")
    with common_model.open("rb") as stream:
        stream.seek(MODEL_HEADER.size)
        model = np.fromfile(stream, dtype=MODEL_ROW)
    common_force = model["bias"] * masses
    phase = np.pi * (np.arange(PULSE_UPDATES) + 0.5) / PULSE_UPDATES
    weights = np.sin(phase) ** 2
    weights /= weights.sum()
    zero_q, zero_v = zero[stop // STRIDE:end // STRIDE, cols], zero[stop // STRIDE:end // STRIDE, cols + 2]
    _, truth_q, truth_v = _fine_states(pilot.TARGET, coordinates, np.arange(stop, end, STRIDE))

    def read_lane(test, sign, mode, case):
        name = case_name(test, sign, mode)
        folder = output / name
        applied = _map_applied(folder / "w01_native_applied.bin", nominal_bytes)
        audit = autonomous.read_json(folder / "w01_native_force_audit.json")
        if (audit.get("applied_cells") != len(applied) or audit.get("mapping_and_mass_checked") is not True
                or audit.get("all_native_components_checked") is not True
                or audit.get("nominal_source") != "gp_prediction" or audit.get("coarse_state_recovery_gp") is not True
                or audit.get("coarse_state_recovery_selector") is not (mode == "adaptive")):
            raise ValueError(f"{name}: invalid native force or controller audit")
        observed, nodes, columns = _observers(folder, coordinates)
        trigger_row = case["trigger"] // STRIDE
        if nodes != zero_nodes or len(observed) <= trigger_row:
            raise ValueError(f"{name}: missing or incompatible measured trigger state")
        kick = case["pulse_cycle"]
        for first in range(0, kick // STRIDE + 1, 1024):
            rows = slice(first, min(first + 1024, kick // STRIDE + 1))
            if not np.array_equal(observed[rows], zero[rows]):
                raise ValueError(f"{name}: coarse state diverged before the injected disturbance")
        if not np.array_equal(columns, cols):
            raise ValueError(f"{name}: observer coordinate order changed")
        clock = common_control["clock"][kick]
        injected_force = masses[coordinate] * SIGNS[sign] * case["pulse_abs_dv_m_s"] / (0.5 * sum(clock[1:]))
        held = _recovery_trace(folder / "w01_recovery_applied.bin", start, stop, len(applied))
        incremental = held.copy()
        incremental["force"] -= common_force[:len(held)]
        expected = np.zeros_like(incremental["force"])
        selected = None
        if mode == "adaptive":
            measured_v = float(observed[trigger_row, cols[coordinate] + 2])
            selected = audit_selector(folder, state, case, measured_v)
            first = (case["trigger"] - start) // STRIDE
            count = min(PULSE_UPDATES, max(0, len(incremental) - first))
            expected[first:first + count, coordinate] = (
                masses[coordinate] * selected["dv_m_s"] * weights[:count] / spec["feedback_update_s"])
        elif (folder / SELECTOR_TRACE).exists():
            raise ValueError(f"{name}: the common control enabled the selector")
        if np.max(np.abs(incremental["force"] - expected), initial=0.0) > 1e-9:
            raise ValueError(f"{name}: held trace differs from the expected common force and selected pulse")
        tolerance = max(1e-9, 2 * (audit["max_active_addition_roundoff_n"] +
                                   zero_audit["max_active_addition_roundoff_n"]))
        receipt = _verify_pair_force(name, applied, common_control, incremental, free, kick,
                                     free[coordinate], injected_force, start, stop, tolerance)
        guard = folder / "contact_failure.csv"
        guard_fired = guard.is_file() and len(guard.read_text(encoding="ascii").splitlines()) > 1
        complete = (runs[name]["normal_termination"] and len(applied) == end
                    and len(observed) >= end // STRIDE and not guard_fired)
        summary = {"complete": complete, "guard_fired": guard_fired, "force_audit": receipt,
                   "selector": selected, "absolute_to_f2": None, "separation_from_unperturbed": None}
        if complete:
            q = observed[stop // STRIDE:end // STRIDE, cols]
            v = observed[stop // STRIDE:end // STRIDE, cols + 2]
            if not np.isfinite(q).all() or not np.isfinite(v).all():
                raise ValueError(f"{name}: observed motion is not finite")
            summary.update(absolute_to_f2=_motion(q - truth_q, v - truth_v),
                           separation_from_unperturbed=_motion(q - zero_q, v - zero_v))
        return observed[trigger_row].copy(), summary

    comparisons = {}
    for test, case in state["cases"].items():
        cases = comparisons[test] = {}
        for sign in SIGNS:
            common_state, baseline = read_lane(test, sign, "common", case)
            adaptive_state, adaptive = read_lane(test, sign, "adaptive", case)
            if not np.array_equal(common_state, adaptive_state):
                raise ValueError(f"{test}/{sign}: common and adaptive do not start from the same state")
            ratios = {}
            if baseline["complete"] and adaptive["complete"]:
                for quantity in ("absolute_to_f2", "separation_from_unperturbed"):
                    ratios[quantity] = {key: adaptive[quantity][key] / baseline[quantity][key]
                                        for key in METRICS}
            cases[sign] = {"common": baseline, "adaptive": adaptive, "ratios": ratios,
                           "reduces_all_release_errors": bool(ratios) and
                           all(0 <= x < 1 for r in ratios.values() for x in r.values())}
    result = {
        "protocol": state, "release_window_s": [stop * spec["native_step_s"], end * spec["native_step_s"]],
        "comparisons": comparisons,
        "passed_all_four": all(row["reduces_all_release_errors"]
                               for cases in comparisons.values() for row in cases.values()),
    }
    replay.write_status(output / "state_force_holdout_score.json", result)
    return result


def launch(output, repo, jobs):
    probe = subprocess.run(["wsl.exe", "-d", "Ubuntu", "--exec", "/bin/true"],
                           capture_output=True, timeout=15)
    if probe.returncode:
        message = probe.stderr + probe.stdout
        encoding = "utf-16-le" if b"\0" in message else "utf-8"
        raise RuntimeError(f"Ubuntu preflight failed: {message.decode(encoding, errors='replace').strip()}")
    status = output / "status.json"
    state = autonomous.read_json(status) if output.exists() else prepare(output, repo)
    if state["phase"] != "prepared":
        raise ValueError("Use an unused output directory or one prepared for this run")
    state["phase"] = "solving"
    replay.write_status(status, state)
    command = [
        "wsl.exe", "-d", "Ubuntu", "--exec", "python3", "-B", "-u",
        autonomous.wsl_path(Path(__file__).resolve()), "solve", "--output", autonomous.wsl_path(output),
        "--repo", autonomous.wsl_path(repo), "--jobs", str(jobs),
    ]
    try:
        with (output / "launcher.log").open("xb", buffering=0) as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        result = score(output)
        state.update(phase="scored", passed_all_four=result["passed_all_four"])
    except Exception as exc:
        state.update(phase="failed", error=repr(exc))
        raise
    finally:
        replay.write_status(status, state)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "launch", "solve", "score"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--repo", type=Path, default=replay.SOURCE_REPO)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    output, repo = args.output.resolve(), args.repo.resolve()
    if args.stage == "prepare":
        print(json.dumps(prepare(output, repo), indent=2))
    elif args.stage == "launch":
        launch(output, repo, args.jobs)
    elif args.stage == "solve":
        solve(output, repo, args.jobs)
    else:
        print(json.dumps(score(output), indent=2))


if __name__ == "__main__":
    main()
