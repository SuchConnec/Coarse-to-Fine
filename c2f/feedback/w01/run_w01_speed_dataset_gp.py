"""Verify frozen W01 cross-speed predictions in the shared native reference-PD solver."""
from argparse import ArgumentParser
import csv
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import time

from run_force_cadence import stage_cadence
from run_gp_reference_baseline import score_observers, verify_model
import run_reference_feedback as replay
import run_w01_autonomous_gp as native
from run_w01_speed_timestep import contact_summary
from run_w01_speed_transfer import ENGINE, score_predicted_target, verify_engine


REF_ARMS = ("two_point", "linear", "gp")
ALL_ARMS = (*REF_ARMS, "gp_both")
CLOCK = (native.STEP, native.NOMINAL_INTERVAL, native.STEP * native.FEEDBACK_STEPS,
         native.END_S, native.CELLS)


def read_packages(args):
    root = args.root / "models" / args.case
    arms = ALL_ARMS if (root / "gp_both").exists() else REF_ARMS
    info = {}
    speed = args.speed
    gains = None
    nominal_metadata = None
    for arm in arms:
        folder = root / arm
        receipt_path = folder / "fit_receipt.json"
        receipt = native.read_json(receipt_path)
        test_speed = float(receipt["prediction_speed_m_s"])
        if speed is None:
            speed = test_speed
        train = receipt["training"]
        training_speeds = [float(row["speed_m_s"]) for row in train]
        if (receipt["schema"] != "w01_speed_surrogates_v1"
                or receipt.get("package_arm", arm) != arm
                or not math.isfinite(speed) or not math.isclose(speed, test_speed, rel_tol=0.0, abs_tol=1e-12)
                or len(training_speeds) < 2 or not all(math.isfinite(value) for value in training_speeds)
                or not min(training_speeds) < speed < max(training_speeds)
                or len(set(training_speeds)) != len(training_speeds)
                or any(math.isclose(speed, candidate, rel_tol=0.0, abs_tol=1e-12) for candidate in training_speeds)
                or any(row.get("id") == args.case for row in train)
                or (receipt["native_step_s"], receipt["nominal_bin_s"], receipt["feedback_update_s"],
                    receipt["end_s"], receipt["native_cells"]) != CLOCK):
            raise ValueError(f"{arm}: unexpected or leaking training split, speed, or native clock")
        nominal_path = folder / "w01_nominal_gp.bin"
        nominal = native.nominal_model_info(nominal_path)
        feedback = verify_model(folder / "w01_gp_model.bin", native.CELLS)
        for name, model in (("nominal", nominal), ("feedback", feedback)):
            if model["sha256"] != receipt["models"][name]["sha256"]:
                raise ValueError(f"{arm}: {name} binary differs from the frozen fit receipt")
        clocked_gains = (feedback["beta_position_s_inv2"], feedback["beta_velocity_s_inv"])
        if gains is None:
            gains = clocked_gains
        if clocked_gains != gains or clocked_gains != (
                receipt["beta_position_s_inv2"], receipt["beta_velocity_s_inv"]):
            raise ValueError(f"{arm}: different native reference-PD gains")
        with nominal_path.open("rb") as stream:
            metadata = stream.read(24 + 257 * 24)
        if nominal_metadata is None:
            nominal_metadata = metadata
        if metadata != nominal_metadata:
            raise ValueError(f"{arm}: nominal-force native coordinate/mass mapping changed")
        info[arm] = {"nominal": nominal, "feedback": feedback, "training_speeds_m_s": training_speeds,
                     "fit_receipt_sha256": replay.sha256(receipt_path)}
    baseline_sha = info["two_point"]["nominal"]["sha256"]
    if len(info["two_point"]["training_speeds_m_s"]) != 2 or any(
            info[arm]["nominal"]["sha256"] != baseline_sha for arm in REF_ARMS):
        raise ValueError("Two-point, partition-linear and reference-GP arms must share the nominal carrier")
    expanded = set(info["linear"]["training_speeds_m_s"])
    if not set(info["two_point"]["training_speeds_m_s"]).issubset(expanded) or any(
            set(info[arm]["training_speeds_m_s"]) != expanded for arm in arms if arm != "two_point"):
        raise ValueError("Expanded-data arms do not describe the same frozen training cases")
    return speed, gains, info


def case_source(args, speed):
    source = args.coarse or args.root / "cases" / args.case / "coarse_raw"
    for name in replay.CORE:
        if not (source / name).is_file():
            raise FileNotFoundError(source / name)
    geometry = native.read_json(source / "geometry.json")
    if not math.isclose(float(geometry["drive_speed_mps"]), speed, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("The coarse restart speed does not match the model prediction")
    return source


def runtime_audit(audit, result):
    cells = audit["applied_cells"]
    if (audit["nominal_source"] != "gp_prediction" or audit["state_feedback_model"] is not True
            or audit["mapping_and_mass_checked"] is not True
            or audit["all_native_components_checked"] is not True
            or audit["table_cells"] != native.CELLS or not 0 < cells <= native.CELLS
            or result["returncode"] not in (0, 88)
            or (result["returncode"] == 0 and not result["normal_termination"])):
        raise ValueError("Unexpected native exit, clock or model activation")
    return cells


def contact_window(folder, first_s, last_s):
    """Summarize native contact at each lane's own sampling on a shared physical window."""
    path = folder / "otto_gpts_history.csv"
    if not path.is_file():
        return None
    peak_penetration = peak_force = 0.0
    impulse_x = impulse_y = 0.0
    samples = 0
    previous = None
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            time_s = float(row["time_s"])
            penetration = float(row["penetration_m"])
            horizontal_force = float(row["fx_slave_n"])
            vertical_force = float(row["fy_slave_n"])
            if not all(map(math.isfinite, (time_s, penetration, horizontal_force, vertical_force))):
                raise ValueError(f"Nonfinite native contact history at {path}")
            if previous is not None:
                before, old_fx, old_fy = previous
                delta = time_s - before
                if delta <= 0.:
                    raise ValueError(f"Contact time is not increasing at {path}")
                left, right = max(0., first_s-before), min(delta, last_s-before)
                if right > left:
                    mid = (left+right)/(2.*delta)
                    impulse_x += (right-left)*(old_fx+mid*(horizontal_force-old_fx))
                    impulse_y += (right-left)*(old_fy+mid*(vertical_force-old_fy))
            before_end = time_s <= last_s+1e-12
            if first_s-1e-12 <= time_s and before_end:
                peak_penetration = max(peak_penetration, penetration)
                peak_force = max(peak_force, abs(vertical_force))
                samples += 1
            if not before_end:
                break
            previous = (time_s, horizontal_force, vertical_force)
    return {"samples": samples, "first_s": first_s, "last_s": last_s,
            "peak_penetration_m": peak_penetration if samples else None,
            "peak_abs_vertical_slave_force_n": peak_force if samples else None,
            "signed_contact_impulse_xy_ns": [impulse_x, impulse_y] if samples else None}


def solve(args):
    speed, gains, packages = read_packages(args)
    source = case_source(args, speed)
    scratch = args.scratch
    scratch.mkdir(parents=True, exist_ok=True)
    os.environ.update(TMPDIR=str(scratch), TEMP=str(scratch), TMP=str(scratch))
    tempfile.tempdir = str(scratch)
    if args.cpu not in os.sched_getaffinity(0):
        raise ValueError("Requested CPU is outside the current WSL affinity mask")
    code, _ = native.replay_sources(args.repo)
    engine_sha = verify_engine(code, args.engine)
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    status = output / "status.json"
    summary = {"phase": "solving", "case": args.case, "speed_m_s": speed, "cpu": args.cpu,
               "native_step_s": CLOCK[0], "nominal_bin_s": CLOCK[1], "feedback_update_s": CLOCK[2],
               "coarse_source": str(source), "coarse_restart_sha256": replay.sha256(source / replay.CORE[2]),
               "coarse_input_sha256": {name: replay.sha256(source / name) for name in replay.CORE},
               "engine_sha256": engine_sha, "reference_PD_gains": list(gains),
               "verified_packages": packages, "runs": {}}
    replay.write_status(status, summary)
    settings = replay.ReplaySettings(end_s=native.END_S, stop_cycle=native.CELLS, start_cycle=0,
                                     step=native.STEP, pulse_cycle=0, pulse_dv=0.0)
    try:
        for arm, package in packages.items():
            summary["current_arm"] = arm
            replay.write_status(status, summary)

            def stage(folder):
                (folder / "w01_autonomous_gp.on").touch()
                for key, filename in (("nominal", "w01_nominal_gp.bin"), ("feedback", "w01_gp_model.bin")):
                    original, staged = Path(package[key]["path"]), folder / filename
                    try:
                        staged.symlink_to(original)
                    except OSError:
                        shutil.copyfile(original, staged)
                return stage_cadence(folder, "hold", native.FEEDBACK_STEPS, native.CELLS)

            began = time.perf_counter()
            result = replay.run_case(args.repo, output, arm, args.engine, args.cpu, source, None, None,
                                     native.ZERO_PD, settings=settings, nominal_force_sha256=None,
                                     target_sha256=None, stage_extra=stage)
            result["native_deployment_wall_s"] = time.perf_counter()-began
            folder = output / arm
            audit = native.read_json(folder / "w01_native_force_audit.json")
            cells = runtime_audit(audit, result)
            result.update(applied_force_cells=cells, completed_planned_force_cells=(
                              result["normal_termination"] and cells == native.CELLS),
                          nominal_model_sha256=package["nominal"]["sha256"],
                          feedback_model_sha256=package["feedback"]["sha256"],
                          native_model_mode_audited=True, true_force_or_f2_target_staged=False)
            replay.write_status(folder / "status.json", result)
            summary["runs"][arm] = result
            replay.write_status(status, summary)
        summary.update(phase="processes_exited", current_arm=None)
    except Exception as error:
        summary.update(phase="launcher_failed", error=repr(error))
        raise
    finally:
        replay.write_status(status, summary)


def score(args):
    output = args.output
    state = native.read_json(output / "status.json")
    if state["phase"] != "processes_exited" or state["case"] != args.case:
        raise ValueError("Score after the expected native arms have all exited")
    speed, _, packages = read_packages(args)
    if (not math.isclose(speed, state["speed_m_s"], rel_tol=0.0, abs_tol=1e-12)
            or set(packages) != set(state["runs"])):
        raise ValueError("The native rollout arms and the current frozen fits differ")
    for arm, package in packages.items():
        run = state["runs"][arm]
        audited = native.read_json(output / arm / "status.json")
        if (run != audited or audited["nominal_model_sha256"] != package["nominal"]["sha256"]
                or audited["feedback_model_sha256"] != package["feedback"]["sha256"]
                or package["fit_receipt_sha256"] != state["verified_packages"][arm]["fit_receipt_sha256"]
                or audited["true_force_or_f2_target_staged"] is not False
                or audited["native_model_mode_audited"] is not True):
            raise ValueError(f"{arm}: native input provenance changed")
    target = args.target or args.root / "cases" / args.case / "scoring_halfstep_90ms" / "target.bin"
    receipt = native.read_json(target.with_name("receipt.json"))
    if (receipt["purpose"] != "heldout_offline_scoring_only"
            or receipt["independent_audit"]["passed"] is not True
            or (receipt["dt_s"], receipt["end_s"], receipt["native_cells"])
            != (native.STEP, native.END_S, native.CELLS)
            or replay.sha256(target) != receipt["target_sha256"]):
        raise ValueError("The held-out F2 motion scoring clock or independent audit changed")
    result = score_observers(output, tuple(packages), target_path=target, time_atol_s=1e-12, save=False)
    result["two_point_vs_gp"] = score_observers(output, ("two_point", "gp"), target_path=target,
                                               time_atol_s=1e-12, save=False)
    result["reference_prediction"] = {arm: score_predicted_target(args.root / "models" / args.case / arm,
                                       target, score_pd_force=True) for arm in REF_ARMS}
    result.update(case=args.case, speed_m_s=speed, scoring_target_sha256=receipt["target_sha256"],
                  engine_sha256=state["engine_sha256"], reference_PD_gains=state["reference_PD_gains"],
                  expected_observer_frames=native.CELLS // native.FEEDBACK_STEPS)
    matched = result["runs"]["two_point"]["matched_prefix"]
    if matched:
        common_window = (matched["first_s"], matched["last_s"])
        result["matched_f2_contact"] = contact_window(target.parent.parent / "fine_f2", *common_window)
        obstacle_window = (max(.076, common_window[0]), min(.088, common_window[1]))
        if obstacle_window[1] > obstacle_window[0]:
            result["matched_obstacle_f2_contact"] = contact_window(target.parent.parent / "fine_f2", *obstacle_window)
    for arm, value in result["runs"].items():
        run = state["runs"][arm]
        value["contact"] = contact_summary(output / arm)
        if matched:
            value["matched_contact"] = contact_window(output / arm, *common_window)
            if obstacle_window[1] > obstacle_window[0]:
                value["matched_obstacle_contact"] = contact_window(output / arm, *obstacle_window)
        for key in ("returncode", "engine_wall_s", "applied_force_cells", "completed_planned_force_cells",
                    "nominal_model_sha256", "feedback_model_sha256", "true_force_or_f2_target_staged"):
            value[key] = run[key]
        value["native_deployment_wall_s"] = run.get("native_deployment_wall_s")
        value["completed_90ms"] = (run["completed_planned_force_cells"]
                                  and (value["observed"] or {}).get("frames") == result["expected_observer_frames"]
                                  and value["contact"].get("guard_event") is None)
    replay.write_status(output / "offline_motion_score.json", result)
    return result


def permitted_drive(path):
    if os.name == "nt":
        return path.drive.upper() in ("D:", "F:")
    return any(path.is_relative_to(Path(drive)) for drive in ("/mnt/d", "/mnt/f"))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "solve", "score"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--speed", type=float)
    parser.add_argument("--coarse", type=Path)
    parser.add_argument("--target", type=Path)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--repo", type=Path, default=replay.SOURCE_REPO)
    parser.add_argument("--engine", type=Path, default=ENGINE)
    args = parser.parse_args()
    if re.fullmatch(r"[A-Za-z0-9_-]+", args.case) is None:
        parser.error("Use a simple case ID")
    inherited_scratch = os.environ.get("TMPDIR")
    if args.scratch is None:
        candidate = Path(inherited_scratch).resolve() if inherited_scratch else None
        args.scratch = candidate if candidate is not None and permitted_drive(candidate) else args.repo / "tmp"
    for key in ("repo", "root", "engine", "coarse", "target", "scratch"):
        path = getattr(args, key)
        if path is not None:
            path = path.resolve()
            if not permitted_drive(path):
                parser.error(f"{key} must be under the D: or F: drive")
            setattr(args, key, path)
    args.output = args.root / "rollouts" / args.case
    if args.stage == "solve":
        if os.name == "nt" or args.cpu is None:
            parser.error("Native solve requires Ubuntu WSL and an explicit --cpu")
        solve(args)
    elif args.stage == "score":
        print(json.dumps(score(args), indent=2, allow_nan=False), flush=True)
    else:
        speed, gains, models = read_packages(args)
        source = case_source(args, speed)
        print(json.dumps({"case": args.case, "speed_m_s": speed, "reference_PD_gains": gains,
                          "coarse_source": str(source), "models": models}, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
