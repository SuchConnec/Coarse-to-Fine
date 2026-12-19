"""Validate two additional W01 held-out speeds against independently solved F2."""

from argparse import ArgumentParser, Namespace
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys

import run_reference_feedback as replay
from run_gp_reference_baseline import score_observers, verify_model
import run_w01_autonomous_gp as autonomous
from run_w01_speed_timestep import contact_summary
import run_w01_speed_transfer as transfer


CASES = {"speed_1p925": 1.925, "speed_1p975": 1.975}
TRAINING = transfer.CAMPAIGN.with_name("multicase_speed_01_retry01")
OUTPUT = TRAINING.with_name("multicase_speed_holdouts_01")
KERNEL_OUTPUT = TRAINING.with_name("multicase_speed_kernel_holdouts_01")
KERNEL_VARIANTS = ("partition_linear", "quadratic", "anchored_gpr")
SELF = Path(__file__).resolve()


def plan(args):
    prior = transfer.plan(Namespace(repo=args.repo, engine=args.engine, output=args.training_root))
    split = ("Freeze the two-endpoint nominal models and all reference predictions before running any new F2. "
             "Only the three new reference variants also use the 1.95 m/s development F2. "
             "Both held-out F2 trajectories are offline scoring only.") if args.reference_kernel else (
                 "Prepare both predictions from 1.90 and 2.00 before running any new F2. "
                 "Run predicted nominal-only and predicted reference feedback. "
                 "Use new F2 only to score each pair offline.")
    return {
        "training_root": str(args.training_root),
        "training_speeds_m_s": prior["training_speeds_m_s"],
        "heldout_speeds_m_s": CASES,
        "output": str(args.output),
        "engine_sha256": prior["prior_engine_sha256"],
        "integration_step_s": autonomous.STEP,
        "planned_end_s": autonomous.END_S,
        "nominal_interval_s": autonomous.NOMINAL_INTERVAL,
        "feedback_update_s": autonomous.STEP * autonomous.FEEDBACK_STEPS,
        "split": split,
        "reference_training_speeds_m_s": [1.90, 1.95, 2.00] if args.reference_kernel else prior["training_speeds_m_s"],
        "lanes": [*autonomous.LANES, *(KERNEL_VARIANTS if args.reference_kernel else ())],
    }


def models_for(args, case):
    folder = args.output / f"{case}_models"
    old = autonomous.read_json(args.training_root / transfer.MODEL_DIR / "fit_receipt.json")
    new = autonomous.read_json(folder / "fit_receipt.json")
    if (new["schema"] != old["schema"] or new["prediction_speed_m_s"] != CASES[case]
            or tuple(row["speed_m_s"] for row in new["training"]) != transfer.TRAIN_SPEEDS
            or new["native_cells"] != autonomous.CELLS or new["end_s"] != autonomous.END_S
            or any(new[key] != old[key] for key in ("native_step_s", "nominal_bin_s", "feedback_update_s",
                                                  "beta_position_s_inv2", "beta_velocity_s_inv"))):
        raise ValueError(f"Invalid frozen prediction protocol for {case}")
    for actual, original in zip(new["training"], old["training"]):
        for key in ("target", "nominal_bins"):
            if actual[key]["sha256"] != original[key]["sha256"]:
                raise ValueError(f"Training input changed: {actual['speed_m_s']} {key}")
    nominal = autonomous.nominal_model_info(folder / "w01_nominal_gp.bin")
    feedback = verify_model(folder / "w01_gp_model.bin", autonomous.CELLS)
    for name, data in (("nominal", nominal), ("feedback", feedback)):
        if data["sha256"] != new["models"][name]["sha256"]:
            raise ValueError(f"Archived {name} prediction changed for {case}")
    return nominal, feedback


def reference_lanes(args, case, baseline):
    lanes = dict(zip(autonomous.LANES, (None, baseline)))
    if args.reference_kernel:
        folder = args.output / f"{case}_reference_kernel"
        receipt = autonomous.read_json(folder / "reference_kernel_receipt.json")
        if (receipt["schema"] != "w01_speed_reference_kernel_v1"
                or (receipt["prediction_speed_m_s"], receipt["native_cells"], receipt["end_s"])
                != (CASES[case], autonomous.CELLS, autonomous.END_S)
                or tuple(entry["speed_m_s"] for entry in receipt["training"]) != (1.90, 1.95, 2.00)
                or set(receipt["models"]) != set(KERNEL_VARIANTS)):
            raise ValueError(f"Invalid frozen reference variants for {case}")
        for name in KERNEL_VARIANTS:
            variant = verify_model(folder / f"{name}.bin", autonomous.CELLS)
            if (variant["sha256"] != receipt["models"][name]["sha256"]
                    or any(variant[key] != baseline[key] for key in
                           ("frames", "update_s", "beta_position_s_inv2", "beta_velocity_s_inv"))):
                raise ValueError(f"Archived {name} changes the prediction hash, clock or gains for {case}")
            lanes[name] = variant
    return lanes


def prepare_models(args):
    from run_w01_speed_holdout_models import fit_holdout_models

    args.output.mkdir(parents=True, exist_ok=True)
    for case, speed in CASES.items():
        folder = args.output / f"{case}_models"
        if not folder.exists():
            print(f"{case}: generating predictions from the two frozen endpoints", flush=True)
            fit_holdout_models(args.training_root, folder, speed)
        _, baseline = models_for(args, case)
        if args.reference_kernel:
            from fit_w01_reference_kernel import fit_reference_variants

            variants = args.output / f"{case}_reference_kernel"
            if not variants.exists():
                print(f"{case}: generating three-reference predictions using the development F2", flush=True)
                fit_reference_variants(args.training_root, variants, speed)
            reference_lanes(args, case, baseline)


def score(args, case, nominal, lanes):
    folder = args.output / case / "scoring_halfstep_90ms"
    target = folder / "target.bin"
    receipt = autonomous.read_json(folder / "receipt.json")
    if (receipt["purpose"] != "heldout_offline_scoring_only" or not receipt["independent_audit"]["passed"]
            or (receipt["dt_s"], receipt["end_s"], receipt["native_cells"])
            != (autonomous.STEP, autonomous.END_S, autonomous.CELLS)
            or replay.sha256(target) != receipt["target_sha256"]):
        raise ValueError(f"Held-out F2 scoring target changed for {case}")
    rollout = args.output / f"{case}_rollout"
    result = score_observers(rollout, tuple(lanes), target_path=target, time_atol_s=1e-12, save=False)
    models = args.output / f"{case}_models"
    if args.reference_kernel:
        pd_names = tuple(name for name, model in lanes.items() if model is not None)
        pd_matched = score_observers(rollout, pd_names, target_path=target, time_atol_s=1e-12, save=False)
        result["reference_only_matched_frames"] = pd_matched["matched_frames"]
        result["predicted_references_vs_heldout_f2"] = {}
        for name in pd_names:
            for window in ("matched_prefix", "matched_76_to_88_ms"):
                result["runs"][name][f"reference_only_{window}"] = pd_matched["runs"][name][window]
            result["predicted_references_vs_heldout_f2"][name] = transfer.score_predicted_target(
                models, target, feedback_path=Path(lanes[name]["path"]), score_pd_force=True)
        result["predicted_target_vs_heldout_f2"] = result["predicted_references_vs_heldout_f2"][autonomous.LANES[1]]
    else:
        result["predicted_target_vs_heldout_f2"] = transfer.score_predicted_target(models, target)
    result["speed_m_s"] = CASES[case]
    result["scoring_target_sha256"] = receipt["target_sha256"]
    for lane, value in result["runs"].items():
        value["contact"] = contact_summary(rollout / lane)
        lane_status = autonomous.read_json(rollout / lane / "status.json")
        reference = lanes[lane]
        if (lane_status["nominal_model_sha256"] != nominal["sha256"]
                or lane_status["feedback_model_sha256"] != (reference["sha256"] if reference else None)
                or lane_status["true_force_or_f2_target_staged"] is not False):
            raise ValueError(f"Unexpected native model inputs for {case} {lane}")
        for key in ("completed_planned_force_cells", "applied_force_cells", "returncode", "engine_wall_s",
                    "native_model_mode_audited", "true_force_or_f2_target_staged"):
            value[key] = lane_status[key]
        value["completed_90ms"] = (lane_status["completed_planned_force_cells"]
                                  and (value["observed"] or {}).get("frames") == autonomous.CELLS // autonomous.FEEDBACK_STEPS
                                  and value["contact"].get("guard_event") is None)
    replay.write_status(rollout / "offline_motion_score.json", result)
    return result


def solve(args, case):
    nominal, feedback = models_for(args, case)
    lanes = reference_lanes(args, case, feedback)
    native, _ = autonomous.replay_sources(args.repo)
    transfer.verify_engine(native, args.engine)
    source = args.output / case / "coarse_raw"
    for name in replay.CORE:
        if not (source / name).is_file():
            raise FileNotFoundError(source / name)
    state = {"training_speeds_m_s": list(transfer.TRAIN_SPEEDS), "heldout_speed_m_s": CASES[case],
             "coarse_source": str(source), "native_step_s": autonomous.STEP,
             "planned_cycles": autonomous.CELLS, "nominal_model": nominal, "feedback_model": feedback,
             "reference_lanes": lanes,
             "pulse": {"cycle": 0, "time_ms": None, "dv_m_s": 0.0}}
    pair = Namespace(repo=args.repo, cpu=args.cpu, output=args.output / f"{case}_rollout", pulse_dv=0.0,
                     nominal_model=Path(nominal["path"]), feedback_model=Path(feedback["path"]))
    autonomous.solve_pair(pair, state, native, source, lambda: score(args, case, nominal, lanes),
                          engine=args.engine, reference_lanes=lanes)


def command_args(args):
    return ["--repo", str(args.repo), "--training-root", str(args.training_root), "--output", str(args.output),
            "--engine", str(args.engine), *(["--reference-kernel"] if args.reference_kernel else [])]


def worker(args, case):
    from run_w01_speed_holdout_references import prepare_holdout_reference

    status = args.output / f"{case}_launcher_status.json"
    state = {"speed_m_s": CASES[case], "cpu": args.cpu}
    try:
        replay.write_status(status, dict(state, phase="generating_independent_f2_and_coarse_restart"))
        prepare_holdout_reference(args.repo, args.output, CASES[case], cpu=args.cpu, resume=args.resume)
        rollout = args.output / f"{case}_rollout"
        if rollout.exists() and args.resume:
            receipt_path = rollout / "status.json"
            receipt = autonomous.read_json(receipt_path) if receipt_path.exists() else {}
            if receipt.get("phase") != "processes_exited":
                archived = rollout.with_name(f"{rollout.name}_interrupted_{rollout.stat().st_mtime_ns}")
                if rollout.resolve().parent != args.output or archived.resolve().parent != args.output:
                    raise ValueError("Interrupted rollout path escaped the campaign directory")
                rollout.rename(archived)
        if not rollout.exists():
            replay.write_status(status, dict(state, phase="running_paired_prediction_rollouts"))
            options = ["--repo", autonomous.wsl_path(args.repo), "--training-root", autonomous.wsl_path(args.training_root),
                       "--output", autonomous.wsl_path(args.output), "--engine", autonomous.wsl_path(args.engine),
                       "--case", case, "--cpu", str(args.cpu)]
            if args.reference_kernel:
                options.append("--reference-kernel")
            subprocess.run(["wsl.exe", "-d", "Ubuntu", "--exec", "python3", "-B", "-u",
                            autonomous.wsl_path(SELF), "solve", *options], check=True)
        elif not args.resume:
            raise FileExistsError(rollout)
        metrics = autonomous.read_json(rollout / "offline_motion_score.json")
        replay.write_status(status, dict(state, phase="scored", result=str(rollout / "offline_motion_score.json"),
                                         paired_common_frames=metrics["matched_frames"]))
    except Exception as error:
        replay.write_status(status, dict(state, phase="failed", error=repr(error)))
        raise


def summarize(args, manifest, exit_codes):
    cases = {}
    for case, code in exit_codes.items():
        entry = {"launcher_exit_code": code}
        if code == 0:
            path = args.output / f"{case}_rollout" / "offline_motion_score.json"
            result = autonomous.read_json(path)
            entry.update({"score": str(path), "matched_frames": result["matched_frames"],
                          "runs": result["runs"], "predicted_target_vs_heldout_f2": result["predicted_target_vs_heldout_f2"]})
            if args.reference_kernel:
                entry["reference_only_matched_frames"] = result["reference_only_matched_frames"]
                entry["predicted_references_vs_heldout_f2"] = result["predicted_references_vs_heldout_f2"]
        cases[case] = entry
    return dict(manifest, phase="scored" if all(code == 0 for code in exit_codes.values()) else "failed", cases=cases)


def launch(args, manifest):
    query = subprocess.run(["wsl.exe", "-d", "Ubuntu", "--exec", "python3", "-c",
                            "import json, os; print(json.dumps(sorted(os.sched_getaffinity(0))))"],
                           check=True, capture_output=True)
    available = json.loads(query.stdout)
    if not available:
        raise RuntimeError("Ubuntu reported no available CPU")
    preferred = [cpu for cpu in (14, 12) if cpu in available]
    cpus = preferred + [cpu for cpu in available if cpu not in preferred]
    if len(cpus) == 1:
        cpus *= len(CASES)

    args.output.mkdir(parents=True, exist_ok=True)
    status = args.output / "launcher_status.json"
    lock = args.output / "launch.lock"
    with lock.open("x") as handle:
        handle.write(str(os.getpid()))
    try:
        replay.write_status(status, dict(manifest, phase="preparing_training_only_predictions"))
        prepare_models(args)
        jobs = {}
        allocation = dict(zip(CASES, cpus))
        replay.write_status(status, dict(manifest, phase="running_independent_holdouts", cpu_allocation=allocation))
        with ExitStack() as logs:
            for case, cpu in allocation.items():
                log = logs.enter_context((args.output / f"{case}_launcher.log").open("ab", buffering=0))
                command = [sys.executable, "-B", "-u", str(SELF), "worker", *command_args(args),
                           "--case", case, "--cpu", str(cpu)]
                if args.resume:
                    command.append("--resume")
                jobs[case] = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                if len(set(allocation.values())) == 1:
                    jobs[case].wait()
            exit_codes = {case: job.wait() for case, job in jobs.items()}
        report = summarize(args, manifest, exit_codes)
        replay.write_status(args.output / "holdout_summary.json", report)
        replay.write_status(status, dict(manifest, phase=report["phase"], cpu_allocation=allocation,
                                         exit_codes=exit_codes))
        return 1 if report["phase"] == "failed" else 0
    except Exception as error:
        replay.write_status(status, dict(manifest, phase="failed", error=repr(error)))
        raise
    finally:
        lock.unlink()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "prepare", "launch", "worker", "solve"))
    parser.add_argument("--repo", type=Path, default=replay.SOURCE_REPO)
    parser.add_argument("--training-root", type=Path, default=TRAINING)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--engine", type=Path, default=transfer.ENGINE)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--reference-kernel", action="store_true",
                        help="Add three-reference partition linear, quadratic and anchored GPR lanes")
    args = parser.parse_args()
    args.output = args.output or (KERNEL_OUTPUT if args.reference_kernel else OUTPUT)
    for name in ("repo", "training_root", "output", "engine"):
        setattr(args, name, getattr(args, name).resolve())
    if args.output.is_relative_to(args.training_root) or args.training_root.is_relative_to(args.output):
        parser.error("Choose a separate output directory for the new held-out cases")
    if args.reference_kernel and args.output == OUTPUT.resolve():
        parser.error("The kernel comparison requires an output directory separate from the two-reference campaign")
    if args.stage in ("worker", "solve") and (args.case is None or args.cpu is None):
        parser.error("Specify a case and CPU for an individual worker/solve")
    if args.stage in ("launch", "worker") and os.name != "nt":
        parser.error("Launch the campaign from Windows PowerShell")
    if args.stage == "solve" and os.name == "nt":
        parser.error("Native predicted rollouts run inside Ubuntu")

    if args.stage == "plan":
        print(json.dumps(plan(args), indent=2))
    elif args.stage == "prepare":
        prepare_models(args)
    elif args.stage == "launch":
        sys.exit(launch(args, plan(args)))
    elif args.stage == "worker":
        worker(args, args.case)
    else:
        solve(args, args.case)


if __name__ == "__main__":
    main()
