"""Build and run the paired W01 native current-state and memory-force lanes in WSL."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import struct
import tempfile

from native_memory_force_source import generate_memory_force_source
from run_force_cadence import stage_cadence
import run_reference_feedback as replay
import run_w01_autonomous_gp as native
import run_w01_speed_holdouts as holdouts


CASES = {"speed_1p95": 1.95, **holdouts.CASES}
LANES = ("current_state", "memory")
MODEL_NAME = "w01_memory_force.bin"
HEADER = struct.Struct("<8siiii")


def inputs(args):
    default = holdouts.TRAINING if args.case == "speed_1p95" else holdouts.KERNEL_OUTPUT
    archive = (args.archive or default).resolve()
    source = archive / args.case / "coarse_raw"
    nominal_folder = archive / f"{args.case}_models"
    for name in replay.CORE:
        if not (source / name).is_file():
            raise FileNotFoundError(source / name)
    nominal = native.nominal_model_info(nominal_folder / "w01_nominal_gp.bin")
    nominal_receipt = native.read_json(nominal_folder / "fit_receipt.json")
    if (nominal_receipt["prediction_speed_m_s"] != CASES[args.case]
            or nominal_receipt["models"]["nominal"]["sha256"] != nominal["sha256"]):
        raise ValueError("Frozen nominal-force model does not match the requested W01 case")
    fit = native.read_json(args.models / "fit_receipt.json")
    if (fit["integration_s"], fit["update_s"], fit["force_bin_s"]) != (
            native.STEP, native.STEP * native.FEEDBACK_STEPS, native.NOMINAL_INTERVAL):
        raise ValueError("The correction fit uses a different native clock")
    details = {}
    for lane in LANES:
        path = args.models / f"{lane}.bin"
        with path.open("rb") as stream:
            raw = stream.read(HEADER.size)
        if len(raw) != HEADER.size:
            raise ValueError(f"Short W01 memory-force header: {path}")
        magic, count, features, histories, mode = HEADER.unpack(raw)
        if (magic != b"W01MEM1\0" or count != 256 or not 0 < features <= 512
                or not 0 <= histories <= 64 or mode not in (0, 1)
                or bool(histories) != (lane == "memory")):
            raise ValueError(f"Bad native memory-force shape or mode: {path}")
        entries = 2 * count + histories + features * (2 * count) + count * features * (1 + histories)
        if path.stat().st_size != HEADER.size + 8 * entries:
            raise ValueError(f"Bad native memory-force file length: {path}")
        digest = replay.sha256(path)
        if digest != fit["models"][lane]["sha256"]:
            raise ValueError(f"Correction force changed after fitting: {path}")
        details[lane] = {"path": str(path), "sha256": digest,
                         "features": features, "histories": histories, "mode": mode}
    left, right = (details[lane] for lane in LANES)
    if (left["features"], left["mode"]) != (right["features"], right["mode"]):
        raise ValueError("Paired comparisons must use the same feature count and update mode")
    return source, nominal, details


def prepare_engine(args):
    build = args.output / "build"
    if build.exists():
        engine = build / "engine_w01_feedback"
        receipt = native.read_json(build / "build_receipt.json")
        if (replay.sha256(engine) != receipt["engine_sha256"]
                or replay.sha256(Path(__file__).with_name("w01_memory_force.hpp"))
                != receipt["additional_source_sha256"]["w01_memory_force.hpp"]):
            raise ValueError("Existing memory-force engine changed; select a fresh output directory")
        return engine
    native_source, _ = native.replay_sources(args.repo)
    return replay.build_engine(args.repo, native_source, build, source_generator=generate_memory_force_source)


def verify_audit(result, audit, model):
    cells = audit["applied_cells"]
    if (audit["nominal_source"] != "gp_prediction" or audit["state_feedback_model"]
            or not audit["memory_force_enabled"] or not audit["mapping_and_mass_checked"]
            or not audit["all_native_components_checked"]
            or audit["memory_force_applied_cycles"] != cells
            or audit["memory_force_updates"] != (cells + 1) // 2
            or audit["memory_force_feature_count"] != model["features"]
            or audit["memory_force_time_constant_count"] != model["histories"]
            or audit["memory_force_mode"] != model["mode"]):
        raise ValueError("The native memory-force audit differs from the requested lane")
    evaluation_stride = 4 if model["mode"] == 1 else 2
    if audit["memory_force_evaluations"] != (cells + evaluation_stride - 1) // evaluation_stride:
        raise ValueError("Unexpected number of W01 memory-force evaluations")
    if (model["mode"] == 1
            and audit["memory_force_max_completed_2us_bin_abs_impulse_ns"] > 1e-12):
        raise ValueError("Parity correction changed the impulse of a completed nominal bin")
    return result["normal_termination"] and cells == native.CELLS


def solve(args, engine):
    source, nominal, models = inputs(args)
    available = sorted(os.sched_getaffinity(0))
    preferred = [cpu for cpu in (12, 14) if cpu in available]
    cpus = args.cpus or (preferred + [cpu for cpu in available if cpu not in preferred])[:2]
    if len(cpus) != 2 or len(set(cpus)) != 2 or any(cpu not in available for cpu in cpus):
        raise ValueError("Supply two distinct CPUs within the WSL affinity mask")
    for lane in LANES:
        if (args.output / lane).exists():
            raise FileExistsError(args.output / lane)
    settings = replay.ReplaySettings(end_s=native.END_S, start_cycle=0, stop_cycle=native.CELLS,
                                     step=native.STEP, pulse_cycle=0, pulse_dv=0.0)
    status_path = args.output / "status.json"
    summary = {"phase": "running", "case": args.case, "speed_m_s": CASES[args.case],
               "coarse_source": str(source),
               "coarse_input_sha256": {name: replay.sha256(source / name) for name in replay.CORE},
               "nominal_model": nominal, "correction_models": models,
               "engine_sha256": replay.sha256(engine), "native_step_s": native.STEP,
               "planned_cycles": native.CELLS, "cpus": dict(zip(LANES, cpus)), "runs": {}}
    replay.write_status(status_path, summary)

    def run_lane(lane, cpu):
        model = models[lane]

        def stage(scratch):
            (scratch / "w01_autonomous_gp.on").touch()
            (scratch / "w01_nominal_gp.bin").symlink_to(Path(nominal["path"]))
            (scratch / MODEL_NAME).symlink_to(Path(model["path"]))
            return stage_cadence(scratch, "hold", native.FEEDBACK_STEPS, native.CELLS)

        result = replay.run_case(args.repo, args.output, lane, engine, cpu, source, None, None,
                                 native.ZERO_PD, settings=settings, nominal_force_sha256=None,
                                 target_sha256=None, stage_extra=stage)
        folder = args.output / lane
        if result["returncode"] not in (0, 88):
            raise RuntimeError(f"Unexpected native exit in {lane}; see {folder / 'engine.log'}")
        audit = native.read_json(folder / "w01_native_force_audit.json")
        complete = verify_audit(result, audit, model)
        result.update(completed_planned_force_cells=complete, applied_force_cells=audit["applied_cells"],
                      nominal_model_sha256=nominal["sha256"], correction_model_sha256=model["sha256"],
                      native_model_mode_audited=True, true_force_or_f2_target_staged=False)
        replay.write_status(folder / "status.json", result)
        return lane, result

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(run_lane, lane, cpu) for lane, cpu in zip(LANES, cpus)]
            for future in as_completed(futures):
                lane, result = future.result()
                summary["runs"][lane] = result
                replay.write_status(status_path, summary)
        summary["phase"] = "processes_exited"
    except Exception as error:
        summary.update(phase="launcher_failed", error=repr(error))
        raise
    finally:
        replay.write_status(status_path, summary)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("build", "solve"))
    parser.add_argument("--repo", type=Path, default=replay.SOURCE_REPO)
    parser.add_argument("--case", choices=CASES, default="speed_1p95")
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpus", type=int, nargs=2)
    args = parser.parse_args()
    if os.name == "nt":
        parser.error("Use Ubuntu WSL with the D: workspace mounted at /mnt/d")
    args.repo = args.repo.resolve()
    args.output = args.output.resolve()
    args.models = (args.models or args.output.parent / "models").resolve()
    for path in (args.repo, args.output, args.models):
        if args.repo not in (path, *path.parents) or not path.is_relative_to(Path("/mnt/d")):
            parser.error("The repository, output and fitted models must be in the D: workspace")
    args.output.mkdir(parents=True, exist_ok=True)
    scratch = args.output / "scratch"
    scratch.mkdir(exist_ok=True)
    os.environ.update(TMPDIR=str(scratch), TEMP=str(scratch), TMP=str(scratch))
    tempfile.tempdir = str(scratch)
    engine = prepare_engine(args)
    print(engine, flush=True)
    if args.stage == "solve":
        solve(args, engine)


if __name__ == "__main__":
    main()
