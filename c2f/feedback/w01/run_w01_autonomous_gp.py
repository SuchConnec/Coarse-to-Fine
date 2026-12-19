"""Compare learned nominal force alone with the same force plus GP feedback."""
from argparse import ArgumentParser
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys

from run_average6_feedback import W01_OUTPUT
from run_force_cadence import stage_cadence
from run_gp_reference_baseline import BIN_TABLE_SHA, FEEDBACK_STEPS, NOMINAL_INTERVAL, STEP, read_json, score_observers, verify_model
import run_reference_feedback as replay


ARCHIVE = W01_OUTPUT / "feedback_gp_90ms_01"
DEFAULT_OUTPUT = W01_OUTPUT / "autonomous_gp_90ms_01"
FEEDBACK_MODEL = W01_OUTPUT / "feedback_gp_90ms_01_model.bin"
FEEDBACK_SHA = "efbe413b5b2d14d6fcc47de7f31cc6e3ae6f207453f2ad413301a4806d685e21"
TARGET_SHA = "b90b23e320bc844ad0eac193b4fba9242a288c7a74df73fc4bc10d7d92e0556a"
END_S = 0.09
CELLS = 180000
LANES = ("nominal_gp", "nominal_gp_feedback")
ZERO_PD = (0.0, 0.0)


def nominal_model_info(path):
    header = struct.Struct("<8siiq")
    dof = struct.Struct("<iiiid")
    metadata = struct.Struct("<dq")
    span = struct.Struct("<qqqqq")
    size = path.stat().st_size
    with path.open("rb") as stream:
        raw = stream.read(header.size)
        if len(raw) != header.size:
            raise ValueError("Truncated nominal GP header")
        magic, nodes, dofs, bins = header.unpack(raw)
        if (magic, nodes, dofs, bins) != (b"W01NGP1\0", 403, 257, CELLS // 4):
            raise ValueError("Expected the 90 ms W01 nominal GP model")
        stream.seek(dofs * dof.size, os.SEEK_CUR)
        raw = stream.read(metadata.size)
        if len(raw) != metadata.size:
            raise ValueError("Truncated nominal GP metadata")
        interval, sections = metadata.unpack(raw)
        if interval != NOMINAL_INTERVAL or not 0 < sections <= bins:
            raise ValueError("Invalid nominal GP bin width or span count")
        count = stop = 0
        for _ in range(sections):
            raw = stream.read(span.size)
            if len(raw) != span.size:
                raise ValueError("Truncated nominal GP span")
            first, last, start_center, stride, centers = span.unpack(raw)
            if not (first == stop < last <= bins and 0 <= start_center < bins
                    and 0 < stride <= bins and 0 < centers <= bins):
                raise ValueError("Invalid nominal GP span coordinates")
            end_center = start_center + (centers - 1) * stride
            count += centers
            if not (end_center < bins and start_center - 4 * stride < first
                    and end_center + 4 * stride >= last and count <= 10 * bins):
                raise ValueError("Nominal GP support centers do not cover their declared span")
            stream.seek(8 * dofs * centers, os.SEEK_CUR)
            stop = last
        if stop != bins or stream.tell() != size:
            raise ValueError("Nominal model does not cover the declared clock or file size")
    return {"path": str(path), "sha256": replay.sha256(path), "bins": bins, "span_count": sections,
            "support_count_with_overlaps": count, "size_bytes": size}


def replay_sources(repo):
    native = repo / replay.REL / "replay_native_v02"
    source = native / "matched_diag_01/r1_replay"
    for path in (native / "native_force.cpp", *(source / name for name in replay.CORE)):
        if not path.is_file():
            raise FileNotFoundError(path)
    return native, source


def preflight(args):
    if not math.isfinite(args.pulse_dv) or not math.isfinite(args.pulse_ms):
        raise ValueError("Pulse time and increment must be finite")
    pulse_cycle = 0
    if args.pulse_dv:
        pulse_s = args.pulse_ms * 1e-3
        pulse_cycle = round(pulse_s / STEP)
        if not 0 <= pulse_cycle < CELLS - 1 or not math.isclose(pulse_cycle * STEP, pulse_s, rel_tol=0.0, abs_tol=1e-13):
            raise ValueError("Pulse must align to the native clock and leave at least one step")
    _, source = replay_sources(args.repo)
    nominal = nominal_model_info(args.nominal_model)
    if args.nominal_model == args.output / "w01_nominal_gp.bin":
        report = args.output / "nominal_training.json"
        receipt = read_json(report)
        if (receipt["model_sha256"] != nominal["sha256"] or receipt["source_bins_sha256"] != BIN_TABLE_SHA
                or receipt["native_cells"] != CELLS):
            raise ValueError("Default nominal GP model does not match its W01 training receipt")
        nominal["training_receipt"] = str(report)
    feedback = verify_model(args.feedback_model, CELLS)
    if args.feedback_model == FEEDBACK_MODEL.resolve() and feedback["sha256"] != FEEDBACK_SHA:
        raise ValueError("The feedback GP changed since the successful 90 ms replay")
    feedback["matches_previous_closed_loop"] = feedback["sha256"] == FEEDBACK_SHA
    return {"phase": "preflight_passed", "coarse_source": str(source),
            "native_step_s": STEP, "nominal_bin_s": NOMINAL_INTERVAL,
            "feedback_update_s": STEP * FEEDBACK_STEPS, "planned_cycles": CELLS,
            "nominal_model": nominal, "feedback_model": feedback,
            "pulse": {"cycle": pulse_cycle, "time_ms": args.pulse_ms if args.pulse_dv else None,
                      "dv_m_s": args.pulse_dv}}


def offline_score(args):
    target = args.scoring_archive / "inputs/target.bin"
    if replay.sha256(target) != TARGET_SHA:
        raise ValueError("Offline F2 target changed since the matched 90 ms reference run")
    return score_observers(args.output, LANES, target_path=target)


def solve(args):
    state = preflight(args)
    native, source = replay_sources(args.repo)
    solve_pair(args, state, native, source, lambda: offline_score(args))


def solve_pair(args, state, native, source, score, *, engine=None, step=STEP,
               source_generator=None, reference_lanes=None):
    from native_autonomous_gp_source import generate_autonomous_gp_source

    cells = round(END_S / step)
    feedback_steps = round(STEP * FEEDBACK_STEPS / step)
    if step not in (STEP, STEP * FEEDBACK_STEPS):
        raise ValueError("Autonomous GP requires either 0.5 or 1 µs stepping")
    cpus = os.sched_getaffinity(0)
    cpu = args.cpu if args.cpu is not None else (14 if 14 in cpus else min(cpus))
    if cpu not in cpus:
        raise ValueError("Requested CPU is not in the current affinity mask")
    settings = replay.ReplaySettings(end_s=END_S, start_cycle=0, stop_cycle=cells, step=step,
                                     pulse_cycle=state["pulse"]["cycle"], pulse_dv=args.pulse_dv)
    if reference_lanes is None:
        reference_lanes = {LANES[0]: None, LANES[1]: state["feedback_model"]}
    args.output.mkdir(parents=True, exist_ok=True)
    for name in (*reference_lanes, "build"):
        if (args.output / name).exists():
            raise FileExistsError(f"Existing native trial output {name}; select a fresh --output")
    status = args.output / "status.json"
    state.update(phase="building_autonomous_engine" if engine is None else "engine_verified", cpu=cpu, runs={})
    replay.write_status(status, state)
    try:
        if engine is None:
            engine = replay.build_engine(args.repo, native, args.output / "build",
                                         source_generator=source_generator or generate_autonomous_gp_source)
        state["engine"] = {"path": str(engine), "sha256": replay.sha256(engine)}
        for name, reference in reference_lanes.items():
            feedback = reference is not None

            def stage_models(scratch):
                (scratch / "w01_autonomous_gp.on").touch()
                (scratch / "w01_nominal_gp.bin").symlink_to(args.nominal_model)
                if feedback:
                    (scratch / "w01_gp_model.bin").symlink_to(Path(reference["path"]))
                return stage_cadence(scratch, "hold", feedback_steps, cells)

            state["phase"] = f"running_{name}"
            replay.write_status(status, state)
            result = replay.run_case(args.repo, args.output, name, engine, cpu, source, None, None,
                                     ZERO_PD, settings=settings, nominal_force_sha256=None,
                                     target_sha256=None, stage_extra=stage_models)
            folder = args.output / name
            audit_path = folder / "w01_native_force_audit.json"
            audit = read_json(audit_path) if audit_path.is_file() else {}
            applied = audit.get("applied_cells", 0)
            model_only = audit.get("nominal_source") == "gp_prediction" and audit.get("state_feedback_model") is feedback
            audited = (model_only and audit.get("mapping_and_mass_checked") is True
                       and audit.get("all_native_components_checked") is True)
            result.update(applied_force_cells=applied,
                          completed_planned_force_cells=result["normal_termination"] and applied == cells and audited,
                          nominal_model_sha256=state["nominal_model"]["sha256"],
                          feedback_model_sha256=reference["sha256"] if feedback else None,
                          native_model_mode_audited=model_only,
                          true_force_or_f2_target_staged=False)
            replay.write_status(folder / "status.json", result)
            state["runs"][name] = result
            replay.write_status(status, state)
        state["phase"] = "scoring_observers_offline"
        replay.write_status(status, state)
        result = score()
        state["scored_frames"] = {name: (value["observed"] or {}).get("frames", 0)
                                  for name, value in result["runs"].items()}
        state["matched_scored_frames"] = result["matched_frames"]
        state["phase"] = "processes_exited"
        replay.write_status(status, state)
    except Exception as error:
        state.update(phase="launcher_failed", error=repr(error))
        replay.write_status(status, state)
        raise


def wsl_path(path):
    if len(path.drive) != 2 or path.drive[1] != ":":
        raise ValueError(f"Expected a Windows drive path, got {path}")
    return f"/mnt/{path.drive[0].lower()}/" + "/".join(path.parts[1:])


def launch(args):
    args.output.mkdir(parents=True, exist_ok=True)
    report = args.output / "nominal_training.json"
    command = ["wsl.exe", "-d", "Ubuntu", "--exec", "python3", "-B", "-u", wsl_path(Path(__file__).resolve()),
               "solve", "--repo", wsl_path(args.repo), "--output", wsl_path(args.output),
               "--nominal-model", wsl_path(args.nominal_model), "--feedback-model", wsl_path(args.feedback_model),
               "--scoring-archive", wsl_path(args.scoring_archive), "--pulse-ms", str(args.pulse_ms),
               "--pulse-dv", str(args.pulse_dv)]
    if args.cpu is not None:
        command.extend(("--cpu", str(args.cpu)))
    with (args.output / "launcher.log").open("ab", buffering=0) as log:
        if not args.nominal_model.exists():
            training = Path(__file__).with_name("train_w01_autonomous_gp.py")
            subprocess.run([sys.executable, "-B", "-u", str(training), "--model", str(args.nominal_model),
                            "--report", str(report)], stdout=log, stderr=subprocess.STDOUT, check=True)
        log.write((json.dumps(preflight(args), indent=2) + "\n").encode("utf-8"))
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "launch", "solve", "score"))
    parser.add_argument("--repo", type=Path, default=replay.SOURCE_REPO)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--nominal-model", type=Path)
    parser.add_argument("--feedback-model", type=Path, default=FEEDBACK_MODEL)
    parser.add_argument("--scoring-archive", type=Path, default=ARCHIVE)
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--pulse-ms", type=float, default=78.35)
    parser.add_argument("--pulse-dv", type=float, default=0.0)
    args = parser.parse_args()
    args.repo = args.repo.resolve()
    args.output = args.output.resolve()
    args.nominal_model = (args.nominal_model or args.output / "w01_nominal_gp.bin").resolve()
    args.feedback_model = args.feedback_model.resolve()
    args.scoring_archive = args.scoring_archive.resolve()

    if args.stage == "launch" and os.name != "nt":
        parser.error("Use 'launch' in Windows PowerShell or 'solve' within WSL Ubuntu")
    if args.stage == "solve" and os.name == "nt":
        parser.error("Use 'launch' on Windows to run training and call Ubuntu")
    if args.stage in ("preflight", "score"):
        result = preflight(args) if args.stage == "preflight" else offline_score(args)
        print(json.dumps(result, indent=2), flush=True)
    elif args.stage == "launch":
        launch(args)
    else:
        solve(args)


if __name__ == "__main__":
    main()
