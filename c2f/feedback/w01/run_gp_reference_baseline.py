"""Run matched W01 fixed-force, reference-PD and optional GP-feedback cases."""
from argparse import ArgumentParser
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

from native_cadence_source import generate_cadence_source
from run_average6_feedback import AVERAGING, W01_OUTPUT
from run_force_cadence import stage_cadence
import run_reference_feedback as replay
from run_w01_timestep_trial import prepare


STEP = 0.5e-6
NOMINAL_INTERVAL = 2e-6
FEEDBACK_STEPS = 2
DEFAULT_OUTPUT = W01_OUTPUT / "feedback_gp_reference_baseline_01"
DEFAULT_ENGINE = W01_OUTPUT / "feedback_cadence_pilot_01/build/engine_w01_feedback"
BIN_FORCE_SHA = "f14cccc07645fec64ff46496bc28475b1d8afcddd28cdbfe1c23e057b2949b60"
BIN_TABLE_SHA = "a81ee9f18693b2b2fc26e1b14d93934fe41225d89963bc3912f36dc13e07aee7"
CASES = {"fixed_force": (0.0, 0.0), "reference_feedback": replay.FEEDBACK}
GP_CASE = "gp_feedback"
MODEL_HEADER = struct.Struct("<8siiqddd")


def selected_cases(case):
    if case == "all":
        return (*CASES, GP_CASE)
    return tuple(CASES) if case == "both" else (case,)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_bins(averaging):
    folder = averaging / "labels/avg2us"
    audit = read_json(folder / "label_audit.json")
    if (audit["source_sha256"] != replay.FORCE_SHA or audit["sha256"] != BIN_FORCE_SHA
            or audit["averaging_interval_s"] != NOMINAL_INTERVAL
            or audit["native_force_clock_header_preserved"] is not True or audit["target_changed"] is not False):
        raise ValueError("The 2-us force means do not match the archived quarter-step labels")
    table = folder / "interval_table.npz"
    if replay.sha256(table) != BIN_TABLE_SHA:
        raise ValueError("The archive's physical 2-us bin table checksum changed")
    return table


def verify_engine(native, engine):
    receipt_path = engine.parent / "build_receipt.json"
    receipt = read_json(receipt_path)
    engine_sha = replay.sha256(engine)
    if engine_sha != receipt["engine_sha256"] or replay.sha256(replay.HERE / "feedback.hpp") != receipt["feedback_header_sha256"]:
        raise ValueError("The cadence engine and reference feedback source do not match the build receipt")
    with TemporaryDirectory(prefix="w01_verify_gp_baseline_") as folder:
        generated = Path(folder) / "native_force_feedback.cpp"
        dependencies = generate_cadence_source(native / "native_force.cpp", generated)
        if (replay.sha256(generated) != receipt["generated_source_sha256"]
                or {path.name: replay.sha256(path) for path in dependencies} != receipt["additional_source_sha256"]):
            raise ValueError("The generated feedback-hold source does not match the cadence engine receipt")
    return {"path": str(engine), "sha256": engine_sha, "build_receipt": str(receipt_path)}


def verify_model(model, cells):
    if model is None:
        raise ValueError("--model is required for a GP-feedback case")
    with model.open("rb") as stream:
        prefix = stream.read(MODEL_HEADER.size)
    if len(prefix) != MODEL_HEADER.size:
        raise ValueError("Truncated W01 feedback model")
    magic, nodes, dofs, records, update_s, beta_q, beta_v = MODEL_HEADER.unpack(prefix)
    expected_size = MODEL_HEADER.size + records * (1 + 3 * dofs) * 8
    if ((magic, nodes, dofs, update_s) != (b"W01GPA1\0", 403, 256, FEEDBACK_STEPS * STEP)
            or not all(map(math.isfinite, (beta_q, beta_v))) or not 1 <= records <= 130001
            or model.stat().st_size != expected_size):
        raise ValueError("Invalid W01GPA1 model or feedback-update clock")
    if records < (cells + FEEDBACK_STEPS - 1) // FEEDBACK_STEPS:
        raise ValueError(f"The GP model only covers {records * update_s * 1e3:g} ms of feedback update cells")
    return {"path": str(model), "sha256": replay.sha256(model), "frames": records, "update_s": update_s,
            "beta_position_s_inv2": beta_q, "beta_velocity_s_inv": beta_v}


def score_observers(output, names, *, target_path=None, folders=None, observer_stride=FEEDBACK_STEPS,
                    common_velocity_s=None, time_atol_s=1e-14, save=True):
    """Align saved pre-step x/v to the native target after all selected engines exit."""
    if target_path is None:
        target_path = output / "inputs/target.bin"
    with ExitStack() as resources:
        target = resources.enter_context(target_path.open("rb"))
        magic, total, moving, frames, captures = struct.unpack("<8siiqq", target.read(32))
        if (magic, total, moving, frames) != (b"W01NAT2\0", 403, 193, captures + 1):
            raise ValueError("Invalid prepared target for offline scoring")
        node = struct.Struct("<iidd")
        ids = [node.unpack(target.read(node.size))[:2] for _ in range(total)]
        free = {external_id: 9 + 6 * slot for slot, (external_id, role) in
                enumerate((i, r) for i, r in ids if r != 0) if role == 1}
        if len(free) != 128:
            raise ValueError("Wrong number of free wheel nodes for offline scoring")
        layout = struct.Struct(f"<i{8 + 6 * moving}d")
        offset = target.tell()

        observers = {}
        counts = dict.fromkeys(names, 0)
        for name in names:
            folder = output / name if folders is None else folders[name]
            path = folder / "selected_states.bin"
            if not path.is_file():
                continue
            ids = read_json(folder / "geometry.json")["selected_nodes"]
            columns = {node_id: 1 + 4 * slot for slot, node_id in enumerate(ids)}
            raw = struct.Struct(f"<{1 + 4 * len(ids)}d")
            count, remainder = divmod(path.stat().st_size, raw.size)
            if remainder or (count and (count - 1) * observer_stride >= frames):
                raise ValueError(f"Observed motion exceeds the available target clock in {name}")
            observers[name] = (resources.enter_context(path.open("rb")), raw,
                               [(columns[node_id], col) for node_id, col in free.items()])
            counts[name] = count

        matched = min(counts.values())
        gp_pair = ("reference_feedback", GP_CASE)
        gp_matched = min(counts.get(name, 0) for name in gp_pair)
        totals = {name: replay.TraceSummary() for name in names}
        prefixes = {name: replay.TraceSummary() for name in names}
        impact = {name: replay.TraceSummary() for name in names}
        gp_prefix = {name: replay.TraceSummary() for name in gp_pair}
        gp_impact = {name: replay.TraceSummary() for name in gp_pair}
        previous_errors = {}
        for row in range(max(counts.values())):
            cycle = row * observer_stride
            target.seek(offset + layout.size * cycle)
            expected = layout.unpack(target.read(layout.size))
            if cycle != expected[0]:
                raise ValueError("Invalid target cycle in offline score")
            time_s = expected[1]
            for name, (stream, raw, columns) in observers.items():
                if row >= counts[name]:
                    continue
                actual = raw.unpack(stream.read(raw.size))
                if not math.isclose(actual[0], time_s, rel_tol=0.0, abs_tol=time_atol_s):
                    raise ValueError(f"Offline observer clock differs from the target in {name} at row {row}")
                q2 = v2 = 0.0
                if common_velocity_s is None:
                    for a, b in columns:
                        q2 += (actual[a] - expected[b])**2 + (actual[a+1] - expected[b+1])**2
                        v2 += (actual[a+2] - expected[b+2])**2 + (actual[a+3] - expected[b+3])**2
                else:
                    errors = [actual[a + axis] - expected[b + axis] for a, b in columns for axis in (0, 1)]
                    q2 = sum(error ** 2 for error in errors)
                    if row:
                        v2 = sum(((error - prev) / common_velocity_s) ** 2
                                 for error, prev in zip(errors, previous_errors[name]))
                    else:
                        v2 = sum((actual[a + axis] - expected[b + axis]) ** 2
                                 for a, b in columns for axis in (2, 3))
                    previous_errors[name] = errors
                sample = (cycle, time_s, math.sqrt(q2 / len(free)), math.sqrt(v2 / len(free)), 0., 0., 0.)
                totals[name].add(sample)
                if row < matched:
                    prefixes[name].add(sample)
                    if 0.076 <= time_s <= 0.088:
                        impact[name].add(sample)
                if row < gp_matched and name in gp_prefix:
                    gp_prefix[name].add(sample)
                    if 0.076 <= time_s <= 0.088:
                        gp_impact[name].add(sample)

    def motion(summary):
        if not summary.count:
            return None
        return {"frames": summary.count, "first_s": summary.start_s, "last_s": summary.end_s,
                "metrics": {key: value for key, value in summary.metrics().items() if not key.startswith("feedback_")}}

    score = {"scope": "Offline 1-us observer samples on the 128 free shared wheel nodes, using the same staggered velocities for all lanes.",
             "matched_frames": matched, "runs": {name: {"observed": motion(totals[name]),
                      "matched_prefix": motion(prefixes[name]), "matched_76_to_88_ms": motion(impact[name])} for name in names}}
    if common_velocity_s is not None:
        score["scope"] = ("Offline 1-us samples on the 128 free shared wheel nodes; mean velocities are differenced "
                          "over the common observer intervals, with the saved initial velocity at t=0.")
    if gp_matched:
        score["gp_vs_reference"] = {name: {"matched_prefix": motion(gp_prefix[name]),
                                    "matched_76_to_88_ms": motion(gp_impact[name])} for name in gp_pair}
    if save:
        replay.write_status(output / "offline_motion_score.json", score)
    return score


def grid_cycle(time_s, name):
    if not math.isfinite(time_s) or time_s < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    cycle = round(time_s / STEP)
    if not math.isclose(time_s, cycle * STEP, rel_tol=0.0, abs_tol=1e-13):
        raise ValueError(f"{name} must align with the 0.5-us grid")
    return cycle


def prepare_case(args, end_s):
    _, _, original, target = replay.inputs(args.repo, hashes=True, settings=replay.FULL_SETTINGS)
    bins = verify_bins(args.averaging)
    directory = args.output / "inputs"
    receipt = prepare(target, original, bins, directory, STEP, end_s, interval=NOMINAL_INTERVAL)
    receipt.update(original_target_sha256=replay.TARGET_SHA, original_force_sha256=replay.FORCE_SHA,
                   interval_table_sha256=BIN_TABLE_SHA)
    replay.write_status(directory / "inputs.json", receipt)
    print(json.dumps(receipt, indent=2), flush=True)


def solve_case(args):
    directory = args.output / "inputs"
    receipt = read_json(directory / "inputs.json")
    if (receipt["step_s"] != STEP or receipt["averaging_interval_s"] != NOMINAL_INTERVAL
            or receipt["interval_table_sha256"] != BIN_TABLE_SHA
            or receipt["original_target_sha256"] != replay.TARGET_SHA
            or receipt["original_force_sha256"] != replay.FORCE_SHA):
        raise ValueError("Prepared inputs are not for the 0.5-us/2-us W01 baseline")
    force, target = directory / "correction_native.bin", directory / "target.bin"
    for path, key in ((force, "force_sha256"), (target, "target_sha256")):
        if replay.sha256(path) != receipt[key]:
            raise ValueError(f"Prepared input checksum mismatch: {path}")
    native, source, _, _ = replay.inputs(args.repo, hashes=False, settings=replay.FULL_SETTINGS)
    cpus = os.sched_getaffinity(0)
    cpu = args.cpu if args.cpu is not None else (14 if 14 in cpus else min(cpus))
    if cpu not in cpus:
        raise ValueError(f"CPU {cpu} is outside the allowed affinity")

    cells = receipt["native_cells"]
    end_s = receipt["end_s"]
    pulse = grid_cycle(args.pulse_ms * 1e-3, "Pulse time") if args.pulse_dv else 0
    if args.pulse_dv and (pulse + 1 >= cells or not math.isfinite(args.pulse_dv)):
        raise ValueError("Require a finite velocity pulse with at least one subsequent native force cell")
    settings = replay.ReplaySettings(end_s=end_s, start_cycle=0, stop_cycle=cells, step=STEP,
                                     pulse_cycle=pulse, pulse_dv=args.pulse_dv)
    names = selected_cases(args.case)
    if any((args.output / name).exists() for name in names):
        raise FileExistsError("A selected case directory already exists. Use a fresh output directory.")
    engine = verify_engine(native, args.engine) if any(name in CASES for name in names) else None
    model = verify_model(args.model, cells) if GP_CASE in names else None
    status = {"phase": "ready", "reference_engine": engine, "model": model, "cpu": cpu, "inputs": receipt,
              "feedback_every_native_steps": FEEDBACK_STEPS, "feedback_update_s": STEP * FEEDBACK_STEPS,
              "gp_reference_access": "The GP solver receives the offline-trained model and true nominal force table. The launcher uses F2 states to prepare and score the offline target.",
              "pulse": {"cycle": pulse, "dv_m_s": args.pulse_dv, "node": settings.pulse_node, "axis": settings.pulse_axis},
              "runs": {}}
    status_path = args.output / "status.json"
    replay.write_status(status_path, status)

    try:
        if model is not None:
            from native_gp_feedback_source import generate_gp_feedback_source
            status["phase"] = "building_gp_engine"
            replay.write_status(status_path, status)
            gp_engine = replay.build_engine(args.repo, native, args.output / "build_gp",
                                            source_generator=generate_gp_feedback_source)
            status["gp_engine"] = {"path": str(gp_engine), "sha256": replay.sha256(gp_engine)}

        for name in names:
            use_gp = name == GP_CASE

            def stage_extra(scratch):
                if use_gp:
                    (scratch / "w01_target_native.bin").unlink()
                    (scratch / "w01_gp_model.bin").symlink_to(args.model)
                return stage_cadence(scratch, "hold", FEEDBACK_STEPS, cells)

            status["phase"] = f"running_{name}"
            replay.write_status(status_path, status)
            result = replay.run_case(args.repo, args.output, name, gp_engine if use_gp else args.engine, cpu, source,
                                     force, target, CASES.get(name, (0.0, 0.0)),
                                     settings=settings, nominal_force_sha256=receipt["force_sha256"],
                                     target_sha256=receipt["target_sha256"], stage_extra=stage_extra)
            if result["observed_feedback_history"] and not use_gp:
                trace = args.output / name / "w01_feedback_history.csv"
                result["trajectory"] = replay.summarize_trace(trace, settings=settings)
            audit = args.output / name / "w01_native_force_audit.json"
            applied = read_json(audit)["applied_cells"] if audit.is_file() else 0
            result.update(applied_force_cells=applied,
                          completed_planned_force_cells=result["normal_termination"] and applied == cells,
                          target_link_staged_for_engine=not use_gp)
            if use_gp:
                result["model_sha256"] = model["sha256"]
            replay.write_status(args.output / name / "status.json", result)
            status["runs"][name] = result
            replay.write_status(status_path, status)

        if all(status["runs"].get(name, {}).get("trajectory", {}).get("recorded_cycles", 0) > pulse + bool(args.pulse_dv)
               for name in CASES):
            replay.compare_traces(args.output, settings=settings)
        if GP_CASE in names:
            status["phase"] = "scoring_observers_offline"
            replay.write_status(status_path, status)
            score_observers(args.output, names)
        status["phase"] = "processes_exited"
        replay.write_status(status_path, status)
    except Exception as error:
        status.update(phase="launcher_failed", error=repr(error))
        replay.write_status(status_path, status)
        raise


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "prepare", "solve", "run", "score"),
                        help="Check inputs, prepare, solve, prepare and solve, or score existing observer traces offline")
    parser.add_argument("--repo", default=replay.SOURCE_REPO, type=Path)
    parser.add_argument("--output", default=DEFAULT_OUTPUT, type=Path)
    parser.add_argument("--averaging", default=AVERAGING, type=Path)
    parser.add_argument("--engine", default=DEFAULT_ENGINE, type=Path)
    parser.add_argument("--end-ms", default=130.0, type=float, help="Preparation horizon through 130 ms, on the 0.5-us grid")
    parser.add_argument("--case", choices=("both", "all", *CASES, GP_CASE), default="both")
    parser.add_argument("--model", type=Path, help="Archived W01GPA1 model binary for 'gp_feedback' or 'all'")
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--pulse-ms", type=float, default=78.35)
    parser.add_argument("--pulse-dv", type=float, default=0.0, help="Optional shared velocity pulse in m/s at node 189, x component")
    args = parser.parse_args()
    args.repo, args.output, args.engine = args.repo.resolve(), args.output.resolve(), args.engine.resolve()
    args.averaging = args.averaging.resolve()
    args.model = args.model.resolve() if args.model else None
    end_s = args.end_ms * 1e-3
    if args.stage in ("preflight", "prepare", "run"):
        if not STEP <= end_s <= replay.FULL_SETTINGS.end_s:
            parser.error("--end-ms must be between 0.0005 and 130 ms")
        grid_cycle(end_s, "End time")
    if args.stage in ("run", "solve") and os.name == "nt":
        parser.error("Use the native 'run' or 'solve' stage in WSL Ubuntu. 'preflight' and 'prepare' also run on Windows.")

    if args.stage == "preflight":
        native, _, _, _ = replay.inputs(args.repo, hashes=False, settings=replay.FULL_SETTINGS)
        bins = verify_bins(args.averaging)
        model_status = None
        if GP_CASE in selected_cases(args.case):
            cells, time_s = 0, 0.
            while time_s <= end_s:
                cells += 1
                time_s += STEP
            model_status = verify_model(args.model, cells)
        print(json.dumps({"phase": "preflight_passed", "integration_step_s": STEP, "nominal_interval_s": NOMINAL_INTERVAL,
                          "nominal_bins": str(bins), "nominal_bins_sha256": BIN_TABLE_SHA,
                          "feedback_update_s": STEP * FEEDBACK_STEPS, "feedback_every_native_steps": FEEDBACK_STEPS,
                          "requested_end_s": end_s, "engine": verify_engine(native, args.engine), "model": model_status}, indent=2))
    if args.stage in ("prepare", "run"):
        prepare_case(args, end_s)
    if args.stage in ("solve", "run"):
        solve_case(args)
    if args.stage == "score":
        print(json.dumps(score_observers(args.output, selected_cases(args.case)), indent=2), flush=True)


if __name__ == "__main__":
    main()
