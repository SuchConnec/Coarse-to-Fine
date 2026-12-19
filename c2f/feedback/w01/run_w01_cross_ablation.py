"""Compare predicted and held-out W01 force and feedback targets at 1.95 m/s."""

from argparse import ArgumentParser, Namespace
from itertools import count
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from run_force_cadence import stage_cadence
from run_gp_reference_baseline import FEEDBACK_STEPS, verify_model
import run_reference_feedback as replay
import run_w01_autonomous_gp as autonomous
import run_w01_speed_transfer as transfer


CAMPAIGN = transfer.CAMPAIGN.with_name("multicase_speed_01_retry01")
BASELINE = "predicted_force_predicted_target"
TRIALS = {
    "oracle_force_predicted_target": (True, False),
    "predicted_force_oracle_target": (False, True),
    "oracle_force_oracle_target": (True, True),
}
SETTINGS = replay.ReplaySettings(end_s=autonomous.END_S, start_cycle=0, stop_cycle=autonomous.CELLS,
                                 step=autonomous.STEP, pulse_cycle=0, pulse_dv=0.0)


def checked_inputs(args):
    archived = args.campaign / transfer.SOLVE_DIR
    saved = autonomous.read_json(archived / "status.json")
    baseline = archived / autonomous.LANES[1]
    observed = autonomous.read_json(baseline / "status.json")
    nominal, feedback = transfer.fit_models(Namespace(output=args.campaign))
    native, _ = autonomous.replay_sources(args.repo)
    source = args.campaign / transfer.TEST_CASE / "coarse_raw"
    engine_hash = transfer.verify_engine(native, args.engine)
    if (saved["phase"] != "processes_exited" or saved["native_step_s"] != SETTINGS.step
            or saved["planned_cycles"] != SETTINGS.stop_cycle or saved["pulse"]["dv_m_s"] != 0
            or saved["engine"]["sha256"] != engine_hash or observed != saved["runs"][autonomous.LANES[1]]
            or observed["completed_planned_force_cells"] is not True
            or observed["true_force_or_f2_target_staged"] is not False
            or observed["nominal_model_sha256"] != nominal["sha256"]
            or observed["feedback_model_sha256"] != feedback["sha256"]):
        raise ValueError("Archived prediction-only inputs differ from the frozen cross-ablation baseline")

    # Compare the immutable inputs after the same deck staging used by the trials.
    with TemporaryDirectory(prefix="w01_cross_check_") as folder:
        scratch = Path(folder)
        replay.stage_case(scratch, source, None, None, autonomous.ZERO_PD, SETTINGS)
        configs = stage_cadence(scratch, "hold", FEEDBACK_STEPS, SETTINGS.stop_cycle)
        generated = {"CONTACT_0001.rad", "geometry.json", "w01_feedback.cfg", *configs}
        for name in (*replay.CORE, *configs, "w01_feedback.cfg"):
            observed = (baseline / name).read_bytes()
            expected = (scratch / name).read_bytes()
            if name in generated:
                observed = observed.replace(b"\r\n", b"\n")
                expected = expected.replace(b"\r\n", b"\n")
            if expected != observed:
                raise ValueError(f"Coarse baseline input differs: {name}")

    archive = args.campaign / transfer.TEST_CASE / "scoring_halfstep_90ms"
    scoring = autonomous.read_json(archive / "receipt.json")
    if scoring["purpose"] != "heldout_offline_scoring_only" or scoring["native_cells"] != SETTINGS.stop_cycle:
        raise ValueError("Expected audited F2 positions and half-step velocities at 0.5 us")
    return {"step_s": SETTINGS.step, "end_s": SETTINGS.end_s, "cycles": SETTINGS.stop_cycle,
            "nominal_bin_s": autonomous.NOMINAL_INTERVAL,
            "feedback_update_s": SETTINGS.step * FEEDBACK_STEPS,
            "heldout_speed_m_s": transfer.TEST_SPEED, "coarse_source": str(source),
            "baseline": str(baseline), "baseline_cpu": saved["cpu"],
            "engine_sha256": engine_hash, "nominal_model": nominal, "feedback_model": feedback,
            "scoring_archive": str(archive), "scoring_sha256": scoring["target_sha256"],
            "trials": {name: {"oracle_force": force, "oracle_target": target}
                       for name, (force, target) in TRIALS.items()}}


def prepare_target(args, plan):
    from w01_cross_target import build_oracle_target

    folder = args.output / "inputs"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "oracle_feedback_model.bin"
    receipt_path = folder / "oracle_feedback_receipt.json"
    if not receipt_path.is_file():
        model = build_oracle_target(Path(plan["scoring_archive"]), args.campaign / transfer.MODEL_DIR, target)
        replay.write_status(receipt_path, dict(model, scoring_sha256=plan["scoring_sha256"],
                                              forecast_sha256=plan["feedback_model"]["sha256"]))
    return checked_target(args, plan)


def checked_target(args, plan):
    folder = args.output / "inputs"
    receipt = autonomous.read_json(folder / "oracle_feedback_receipt.json")
    model = verify_model(folder / "oracle_feedback_model.bin", SETTINGS.stop_cycle)
    if (receipt["sha256"] != model["sha256"] or receipt["scoring_sha256"] != plan["scoring_sha256"]
            or receipt["forecast_sha256"] != plan["feedback_model"]["sha256"]
            or any(model[key] != plan["feedback_model"][key] for key in
                   ("frames", "update_s", "beta_position_s_inv2", "beta_velocity_s_inv"))):
        raise ValueError("Oracle feedback target differs from the audited F2 or fixed controller gains")
    return model


def checked_nominal(args, plan):
    folder = args.output / "inputs"
    receipt = autonomous.read_json(folder / "oracle_nominal_receipt.json")
    if receipt["forecast_sha256"] != plan["nominal_model"]["sha256"]:
        raise ValueError("Oracle nominal force input was not prepared for the frozen baseline")
    model = autonomous.nominal_model_info(folder / "oracle_nominal" / receipt["file"])
    if receipt["sha256"] != model["sha256"]:
        raise ValueError("Oracle nominal force differs from its force-probe receipt")
    with Path(plan["nominal_model"]["path"]).open("rb") as forecast, Path(model["path"]).open("rb") as truth:
        prefix_bytes = 24 + 257 * 24
        if forecast.read(prefix_bytes) != truth.read(prefix_bytes):
            raise ValueError("Oracle nominal force uses different native DOFs or masses")
    return model


def trial_folder(output, name, expected):
    for index in count():
        path = output / (name if index == 0 else f"{name}_{index:02d}")
        if not path.exists():
            return path, None
        receipt = path / "status.json"
        if receipt.is_file():
            result = autonomous.read_json(receipt)
            if result.get("phase") == "exited" and "native_model_mode_audited" in result:
                if any(result.get(key) != value for key, value in expected.items()):
                    raise ValueError(f"Prior trial inputs differ in {path}")
                return path, result


def rollouts(args, plan):
    oracle_nominal = checked_nominal(args, plan)
    oracle_feedback = checked_target(args, plan)
    cpu = args.cpu if args.cpu is not None else plan["baseline_cpu"]
    if cpu not in os.sched_getaffinity(0):
        raise ValueError(f"CPU {cpu} is outside the Ubuntu affinity mask")
    state = dict(plan, cpu=cpu, oracle_nominal=oracle_nominal, oracle_feedback=oracle_feedback,
                 runs={}, folders={BASELINE: plan["baseline"]})
    status = args.output / "status.json"
    try:
        for name, (has_force, has_target) in TRIALS.items():
            nominal = oracle_nominal if has_force else plan["nominal_model"]
            feedback = oracle_feedback if has_target else plan["feedback_model"]
            provenance = {"nominal_model_sha256": nominal["sha256"], "feedback_model_sha256": feedback["sha256"],
                          "engine_sha256": plan["engine_sha256"], "heldout_force": has_force,
                          "heldout_feedback_target": has_target}
            folder, result = trial_folder(args.output, name, provenance)
            state["folders"][name] = str(folder)
            state["phase"] = f"running_{name}"
            replay.write_status(status, state)
            if result is None:
                def stage(scratch):
                    (scratch / "w01_autonomous_gp.on").touch()
                    (scratch / "w01_nominal_gp.bin").symlink_to(nominal["path"])
                    (scratch / "w01_gp_model.bin").symlink_to(feedback["path"])
                    return stage_cadence(scratch, "hold", FEEDBACK_STEPS, SETTINGS.stop_cycle)

                result = replay.run_case(args.repo, args.output, folder.name, args.engine, cpu,
                                         Path(plan["coarse_source"]), None, None, autonomous.ZERO_PD,
                                         settings=SETTINGS, nominal_force_sha256=None, target_sha256=None,
                                         stage_extra=stage)
                audit_file = folder / "w01_native_force_audit.json"
                audit = autonomous.read_json(audit_file) if audit_file.is_file() else {}
                applied = audit.get("applied_cells", 0)
                runtime_verified = (audit.get("nominal_source") == "gp_prediction"
                                    and audit.get("state_feedback_model") is True
                                    and audit.get("mapping_and_mass_checked") is True
                                    and audit.get("all_native_components_checked") is True)
                result.update(provenance, applied_force_cells=applied, native_model_mode_audited=runtime_verified,
                              true_force_or_f2_target_staged=True, completed_planned_force_cells=(
                                  result["normal_termination"] and runtime_verified and applied == SETTINGS.stop_cycle))
                replay.write_status(folder / "status.json", result)
            state["runs"][name] = result
        state["phase"] = "rollouts_exited"
        replay.write_status(status, state)
    except Exception as error:
        state.update(phase="rollouts_failed", error=repr(error))
        replay.write_status(status, state)
        raise


def score(args, plan):
    from w01_cross_score import score_cross

    state = autonomous.read_json(args.output / "status.json")
    if state["phase"] != "rollouts_exited" or set(state["runs"]) != set(TRIALS):
        raise ValueError("All three new cross-ablation solver processes must exit before scoring")
    folders = {BASELINE: Path(plan["baseline"]),
               **{name: args.output / Path(state["folders"][name]).name for name in TRIALS}}
    target = Path(plan["scoring_archive"]) / "target.bin"
    return score_cross(args.output, folders, target)


def launch(args):
    from w01_cross_oracle import prepare_oracle_nominal

    subprocess.run(["wsl.exe", "-d", "Ubuntu", "--exec", "/bin/true"], check=True)
    plan = checked_inputs(args)
    args.output.mkdir(parents=True, exist_ok=True)
    status = args.output / "launcher_status.json"
    marker = args.output / "launch.lock"
    command = ["wsl.exe", "-d", "Ubuntu", "--exec", "python3", "-B", "-u",
               autonomous.wsl_path(Path(__file__).resolve()), "solve"]
    for key in ("repo", "campaign", "output", "engine"):
        command.extend((f"--{key}", autonomous.wsl_path(getattr(args, key))))
    cpu = args.cpu if args.cpu is not None else plan["baseline_cpu"]
    command.extend(("--cpu", str(cpu)))
    with marker.open("x", encoding="ascii") as lock:
        lock.write(f"{os.getpid()}\n")
    try:
        with (args.output / "launcher.log").open("ab", buffering=0) as log:
            replay.write_status(status, dict(plan, phase="preparing_oracle_feedback", cpu=cpu))
            prepare_target(args, plan)
            replay.write_status(status, dict(plan, phase="probing_oracle_nominal", cpu=cpu))
            folder = args.output / "inputs"
            path, details = prepare_oracle_nominal(args.repo, args.campaign, folder / "oracle_nominal", cpu)
            replay.write_status(folder / "oracle_nominal_receipt.json", {
                "file": path.relative_to(folder / "oracle_nominal").as_posix(),
                "sha256": replay.sha256(path), "forecast_sha256": plan["nominal_model"]["sha256"],
                "provenance": details,
            })
            replay.write_status(status, dict(plan, phase="running_cross_ablation", cpu=cpu))
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
            replay.write_status(status, dict(plan, phase="scoring_cross_ablation", cpu=cpu))
            result = score(args, plan)
            replay.write_status(status, dict(plan, phase="complete", cpu=cpu))
            return result
    except Exception as error:
        replay.write_status(status, dict(plan, phase="launcher_failed", cpu=cpu, error=repr(error)))
        raise
    finally:
        marker.unlink()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "prepare-target", "launch", "solve", "score"))
    parser.add_argument("--repo", type=Path, default=replay.SOURCE_REPO)
    parser.add_argument("--campaign", type=Path, default=CAMPAIGN)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--engine", type=Path, default=transfer.ENGINE)
    parser.add_argument("--cpu", type=int)
    args = parser.parse_args()
    args.repo, args.campaign, args.engine = args.repo.resolve(), args.campaign.resolve(), args.engine.resolve()
    args.output = (args.output or args.campaign / "speed_1p95_cross_ablation_01").resolve()
    protected = ("speed_1p90", transfer.TEST_CASE, transfer.MODEL_DIR, transfer.SOLVE_DIR,
                 "speed_1p95_rollout_1us")
    if args.output == args.campaign or any(args.output.is_relative_to(args.campaign / folder) for folder in protected):
        parser.error("Choose a new trial output directory outside the archived inputs and rollouts")
    if args.stage == "launch":
        if os.name != "nt":
            parser.error("Use launch from Windows PowerShell")
        result = launch(args)
    else:
        plan = checked_inputs(args)
        if args.stage == "solve":
            if os.name == "nt":
                parser.error("Use launch to call the native engine from Windows")
            rollouts(args, plan)
            return
        if args.stage == "prepare-target":
            result = prepare_target(args, plan)
        elif args.stage == "score":
            result = score(args, plan)
        else:
            result = dict(plan, output=str(args.output))
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
