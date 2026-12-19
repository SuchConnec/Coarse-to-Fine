"""Try 1-us integration on the held-out W01 speed with feedback still at 1 us."""
from argparse import ArgumentParser, Namespace
import csv
import json
import os
from pathlib import Path
import subprocess

from run_average6_feedback import W01_OUTPUT
from run_gp_reference_baseline import score_observers, verify_model
import run_reference_feedback as replay
import run_w01_autonomous_gp as autonomous
import run_w01_speed_transfer as transfer


CAMPAIGN = W01_OUTPUT / "multicase_speed_01_retry01"
STEP = 1e-6
CELLS = round(autonomous.END_S / STEP)
MODEL_NAME = "w01_gp_model_1us.bin"
TARGET_NAME = "target_1us.bin"


def inputs(args):
    archived = args.campaign / transfer.SOLVE_DIR
    baseline = autonomous.read_json(archived / "status.json")
    reference = baseline["runs"][autonomous.LANES[1]]
    nominal, feedback = transfer.fit_models(Namespace(output=args.campaign))
    if (baseline["phase"] != "processes_exited" or baseline["native_step_s"] != autonomous.STEP
            or not reference["completed_planned_force_cells"]
            or reference["nominal_model_sha256"] != nominal["sha256"]
            or reference["feedback_model_sha256"] != feedback["sha256"]):
        raise ValueError("The completed 0.5-us baseline does not match the training-only models")
    source = args.campaign / transfer.TEST_CASE / "coarse_raw"
    for name in replay.CORE:
        if not (source / name).is_file():
            raise FileNotFoundError(source / name)
    return archived, baseline, nominal, feedback, source


def prepare(args):
    from w01_speed_step_artifacts import prepare as prepare_clocks

    inputs(args)
    args.output.mkdir(parents=True, exist_ok=True)
    return prepare_clocks(args.campaign, args.output / "inputs")


def contact_summary(folder):
    result = {}
    history = folder / "otto_gpts_history.csv"
    if history.is_file() and history.stat().st_size:
        with history.open(newline="") as stream:
            peak = max(csv.DictReader(stream), key=lambda record: float(record["penetration_m"]), default=None)
        if peak is not None:
            result.update(peak_penetration_m=float(peak["penetration_m"]), peak_time_s=float(peak["time_s"]))
    failure = folder / "contact_failure.csv"
    if failure.is_file():
        with failure.open(newline="") as stream:
            result["guard_event"] = next(csv.DictReader(stream), None)
    return result


def compare(args, archived, baseline):
    directories = args.output / "inputs"
    receipt = autonomous.read_json(directories / "receipt.json")
    target = directories / TARGET_NAME
    if replay.sha256(target) != receipt["scoring_target"]["sha256"]:
        raise ValueError("Held-out 1-us F2 scoring target differs from the prepared clock")
    current = autonomous.read_json(args.output / "status.json")
    pairs = {}
    for lane in autonomous.LANES:
        folders = {"0.5us": archived / lane, "1us": args.output / lane}
        pair = score_observers(args.output, tuple(folders), target_path=target, folders=folders,
                               observer_stride=1, common_velocity_s=STEP, time_atol_s=1e-12, save=False)
        for key, state in (("0.5us", baseline), ("1us", current)):
            run = state["runs"][lane]
            pair["runs"][key].update(
                {name: run[name] for name in ("returncode", "completed_planned_force_cells", "engine_wall_s")},
                contact=contact_summary(folders[key]),
            )
        pairs[lane] = pair
    result = {"step_s": STEP, "feedback_update_s": STEP, "nominal_bin_s": autonomous.NOMINAL_INTERVAL,
              "cases": pairs, "runs": {lane: pair["runs"]["1us"] for lane, pair in pairs.items()},
              "matched_frames": min((pair["runs"]["1us"]["observed"] or {}).get("frames", 0)
                                    for pair in pairs.values())}
    replay.write_status(args.output / "offline_motion_score.json", result)
    return result


def solve(args):
    from native_autonomous_gp_source import generate_autonomous_gp_timestep_source

    archived, baseline, nominal, original_feedback, source = inputs(args)
    directories = args.output / "inputs"
    receipt = autonomous.read_json(directories / "receipt.json")
    feedback = verify_model(directories / MODEL_NAME, autonomous.CELLS)
    if (receipt["native_cells"] != CELLS or receipt["dt_s"] != STEP
            or receipt["nominal_model_sha256"] != nominal["sha256"]
            or receipt["feedback"]["sha256"] != feedback["sha256"]
            or receipt["feedback"]["source_sha256"] != original_feedback["sha256"]):
        raise ValueError("The 1-us feedback model does not match its training-only source")
    native, _ = autonomous.replay_sources(args.repo)
    state = {"heldout_speed_m_s": transfer.TEST_SPEED, "baseline": str(archived),
             "coarse_source": str(source), "native_step_s": STEP, "planned_cycles": CELLS,
             "nominal_model": nominal, "feedback_model": feedback,
             "feedback_update_s": STEP, "nominal_bin_s": autonomous.NOMINAL_INTERVAL,
             "pulse": {"cycle": 0, "time_ms": None, "dv_m_s": 0.0}}
    pair = Namespace(repo=args.repo, cpu=args.cpu, output=args.output, pulse_dv=0.0,
                     nominal_model=Path(nominal["path"]), feedback_model=Path(feedback["path"]))
    autonomous.solve_pair(pair, state, native, source, lambda: compare(args, archived, baseline),
                          step=STEP, source_generator=generate_autonomous_gp_timestep_source)


def launch(args):
    subprocess.run(["wsl.exe", "-d", "Ubuntu", "--exec", "/bin/true"], check=True)
    args.output.mkdir(parents=True, exist_ok=True)
    status = args.output / "launcher_status.json"
    command = ["wsl.exe", "-d", "Ubuntu", "--exec", "python3", "-B", "-u",
               autonomous.wsl_path(Path(__file__).resolve()), "solve", "--repo", autonomous.wsl_path(args.repo),
               "--campaign", autonomous.wsl_path(args.campaign), "--output", autonomous.wsl_path(args.output)]
    if args.cpu is not None:
        command.extend(("--cpu", str(args.cpu)))
    with (args.output / "launcher.log").open("ab", buffering=0) as log:
        state = {"campaign": str(args.campaign), "native_step_s": STEP, "feedback_update_s": STEP}
        try:
            replay.write_status(status, dict(state, phase="preparing_1us_clocks"))
            if not (args.output / "inputs/receipt.json").is_file():
                log.write((json.dumps(prepare(args), indent=2) + "\n").encode("utf-8"))
            replay.write_status(status, dict(state, phase="building_and_running_1us"))
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
            replay.write_status(status, dict(state, phase="rollout_and_scoring_exited"))
        except Exception as error:
            replay.write_status(status, dict(state, phase="launcher_failed", error=repr(error)))
            raise


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "launch", "solve", "score"))
    parser.add_argument("--campaign", type=Path, default=CAMPAIGN)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--repo", type=Path, default=replay.SOURCE_REPO)
    parser.add_argument("--cpu", type=int)
    args = parser.parse_args()
    args.campaign, args.repo = args.campaign.resolve(), args.repo.resolve()
    args.output = (args.output or args.campaign / "speed_1p95_rollout_1us").resolve()
    protected = tuple(args.campaign / folder for folder in ("speed_1p90", transfer.TEST_CASE, transfer.MODEL_DIR,
                                                            transfer.SOLVE_DIR))
    if args.output == args.campaign or any(args.output.is_relative_to(folder) for folder in protected):
        parser.error("Use a separate output directory for the new run")
    if args.stage == "prepare":
        print(json.dumps(prepare(args), indent=2), flush=True)
    elif args.stage == "launch":
        if os.name != "nt":
            parser.error("Use launch on Windows, or prepare and solve in Ubuntu")
        launch(args)
    elif args.stage == "solve":
        if os.name == "nt":
            parser.error("Run the native solve in Ubuntu, or use launch on Windows")
        solve(args)
    else:
        archived, baseline, *_ = inputs(args)
        print(json.dumps(compare(args, archived, baseline), indent=2), flush=True)


if __name__ == "__main__":
    main()
