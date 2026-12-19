"""Run a paired W01 short-window recovery pilot on archived training data."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys

import run_reference_feedback as replay
import run_w01_autonomous_gp as autonomous
from run_force_cadence import stage_cadence


ROOT = autonomous.W01_OUTPUT
NOMINAL = ROOT / "autonomous_gp_90ms_01/w01_nominal_gp.bin"
TARGET = ROOT / "feedback_gp_90ms_01/inputs/target.bin"
OUTPUT = ROOT / "recovery_window_pilot_01"
NOMINAL_SHA = "8ebcde207b0a8df658acf645e1b03ac3f85a8fbda623e09e3b96282206a708a7"
NODE, AXIS, DV = 189, 0, 0.001
SIGNS = {"zero": 0, "plus": 1, "minus": -1}
TIMES_MS = {"pilot": (77.0, 77.001, 77.45, 77.8), "smoke": (0.20, 0.201, 0.22, 0.26)}
SELF = Path(__file__).resolve()


def plan(preset):
    pulse, start, stop, end = TIMES_MS[preset]
    cycles = [round(value * 1e-3 / autonomous.STEP) for value in (pulse, start, stop, end)]
    if not all(c % autonomous.FEEDBACK_STEPS == 0 for c in cycles):
        raise ValueError("Event, activation, release and horizon must align to 1 us")
    return dict(preset=preset, speed_m_s=2.0, pulse_cycle=cycles[0], active_start=cycles[1],
                active_stop=cycles[2], end_cycle=cycles[3], pulse_node=NODE, pulse_axis=AXIS,
                pulse_abs_dv_m_s=DV, requested_clock_ms=dict(zip(
                    ("pulse", "active_start", "active_stop", "end"), (pulse, start, stop, end))),
                native_step_s=autonomous.STEP, nominal_interval_s=autonomous.NOMINAL_INTERVAL,
                feedback_update_s=autonomous.STEP * autonomous.FEEDBACK_STEPS,
                recovery_gains=list(replay.FEEDBACK),
                policy="Fixed archived nominal GP in every lane. Replay one identical prefix from the original Starter state. "
                       "Exact training F2 enters only the short offline teacher window and offline scoring. "
                       "No F2 solve, no holdout inputs and no feedback-GP training.",
                lanes=[f"{sign}_{mode}" for sign in SIGNS for mode in ("fixed", "recovery")])


def checked_inputs(repo, *, check_target):
    native, source = autonomous.replay_sources(repo)
    nominal = autonomous.nominal_model_info(NOMINAL)
    if nominal["sha256"] != NOMINAL_SHA:
        raise ValueError("Archived 2.00 m/s nominal model changed")
    if check_target and replay.sha256(TARGET) != autonomous.TARGET_SHA:
        raise ValueError("Archived 2.00 m/s half-step F2 target changed")
    return native, source, nominal


def prepare(args, spec):
    from w01_recovery_scoring import prepare_recovery_target

    _, source, nominal = checked_inputs(args.repo, check_target=True)
    args.output.mkdir(parents=True, exist_ok=False)
    state = dict(spec, phase="preparing", nominal_model=nominal,
                 fine_source={"path": str(TARGET), "sha256": autonomous.TARGET_SHA},
                 coarse_starter={"path": str(source), "sha256": replay.sha256(source / replay.CORE[2])})
    status = args.output / "status.json"
    replay.write_status(status, state)
    try:
        state["target_window"] = prepare_recovery_target(
            TARGET, NOMINAL, args.output / "w01_recovery_target.bin",
            spec["active_start"], spec["active_stop"],
        )
        state["phase"] = "prepared"
        replay.write_status(status, state)
    except Exception as exc:
        replay.write_status(status, dict(state, phase="prepare_failed", error=repr(exc)))
        raise
    return state


def stage_inputs(scratch, window, spec, recovery):
    (scratch / "w01_autonomous_gp.on").touch()
    (scratch / "w01_nominal_gp.bin").symlink_to(NOMINAL)
    configs = stage_cadence(scratch, "hold", autonomous.FEEDBACK_STEPS, spec["end_cycle"])
    if recovery:
        first, stop = spec["active_start"], spec["active_stop"]
        kp, kd = spec["recovery_gains"]
        (scratch / "w01_recovery.cfg").write_text(f"{first} {stop} {kp} {kd}\n", encoding="ascii")
        (scratch / "w01_recovery_target.bin").symlink_to(window)
        configs += ("w01_recovery.cfg",)
    return configs


def solve(args, spec):
    from native_recovery_source import generate_recovery_source

    native, source, nominal = checked_inputs(args.repo, check_target=False)
    prepared = autonomous.read_json(args.output / "status.json")
    window = args.output / "w01_recovery_target.bin"
    if (prepared["phase"] != "prepared" or any(prepared[k] != v for k, v in spec.items())
            or prepared["nominal_model"]["sha256"] != nominal["sha256"]
            or prepared["coarse_starter"]["sha256"] != replay.sha256(source / replay.CORE[2])
            or prepared["target_window"]["sha256"] != replay.sha256(window)):
        raise ValueError("Solver inputs do not match the prepared recovery plan")

    status = args.output / "native_status.json"
    with (args.output / "native.launch").open("x") as lock:
        lock.write(f"{os.getpid()}\n")
    available = sorted(os.sched_getaffinity(0))
    preferred = [cpu for cpu in (14, 12, 10) if cpu in available]
    cpus = preferred + [cpu for cpu in available if cpu not in preferred]
    groups = list(zip(SIGNS, (cpus[i % min(args.jobs, len(cpus))] for i in range(len(SIGNS)))))
    workers = len(set(cpu for _, cpu in groups))
    state = dict(spec, phase="building_engine", cpu_assignment=dict(groups), runs={})
    replay.write_status(status, state)
    try:
        engine = replay.build_engine(args.repo, native, args.output / "build",
                                     source_generator=generate_recovery_source)
        state.update(phase="running_native_pairs", engine_sha256=replay.sha256(engine))
        replay.write_status(status, state)
        settings = replay.ReplaySettings(
            end_s=spec["end_cycle"] * autonomous.STEP, start_cycle=0, stop_cycle=spec["end_cycle"],
            step=autonomous.STEP, pulse_cycle=spec["pulse_cycle"], pulse_node=NODE, pulse_axis=AXIS,
        )

        def run_pair(sign, cpu):
            results = {}
            pulse = replace(settings, pulse_dv=DV * SIGNS[sign])
            for mode in ("fixed", "recovery"):
                name = f"{sign}_{mode}"
                trial = replay.run_case(
                    args.repo, args.output, name, engine, cpu, source, None, None, autonomous.ZERO_PD,
                    settings=pulse, nominal_force_sha256=None, target_sha256=None,
                    stage_extra=lambda scratch: stage_inputs(scratch, window, spec, mode == "recovery"),
                )
                audit_path = args.output / name / "w01_native_force_audit.json"
                audit = autonomous.read_json(audit_path) if audit_path.is_file() else {}
                trial.update(applied_cells=audit.get("applied_cells", 0),
                             unexpected_native_exit=trial["returncode"] not in (0, 88))
                results[name] = trial
            return results

        # Keep both members of each pair on the same core and never assign it twice concurrently.
        def run_group(cpu):
            result = {}
            for sign, assigned in groups:
                if assigned == cpu:
                    result.update(run_pair(sign, cpu))
            return result

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(run_group, cpu) for cpu in dict.fromkeys(cpu for _, cpu in groups)]
            for future in futures:
                state["runs"].update(future.result())
                replay.write_status(status, state)
        state["phase"] = "processes_exited"
    except Exception as exc:
        state.update(phase="native_failed", error=repr(exc))
        raise
    finally:
        replay.write_status(status, state)


def score(args, spec, *, save=True):
    from w01_recovery_scoring import score_recovery

    _, _, nominal = checked_inputs(args.repo, check_target=True)
    prepared = autonomous.read_json(args.output / "status.json")
    native = autonomous.read_json(args.output / "native_status.json")
    if (any(prepared[k] != v or native[k] != v for k, v in spec.items())
            or native["phase"] != "processes_exited"
            or any(run["unexpected_native_exit"] for run in native["runs"].values())
            or prepared["nominal_model"]["sha256"] != nominal["sha256"]):
        raise ValueError("The native recovery pairs did not exit with the prepared protocol. Check native logs.")
    result = score_recovery(
        args.output, {name: args.output / name for name in spec["lanes"]}, target_path=TARGET,
        pulse_cycle=spec["pulse_cycle"], active_start=spec["active_start"], active_stop=spec["active_stop"],
        nominal_path=NOMINAL, pulse_node=NODE, pulse_axis=AXIS, pulse_dv=DV,
        score_end_cycle=spec["end_cycle"], save=False,
    )
    result["native_runs"] = native["runs"]
    result["recovery_label_check"] = assess_recovery(result)
    if save:
        replay.write_status(args.output / "recovery_score.json", result)
    return result


def assess_recovery(result):
    checks = {}
    keys = ("position_rms_um", "velocity_rms_m_s")
    for sign in ("plus", "minus"):
        windows = result["pairs"][sign]
        compared = ("active", "released")
        lanes = [f"{kind}_{mode}" for kind in ("zero", sign) for mode in ("fixed", "recovery")]
        complete = (result["branch_points"][sign]["observed_first_candidate_state"]
                    and all(v["complete"] for window in windows.values() for v in window.values())
                    and all(result["native_runs"][name]["normal_termination"]
                            and not result["lanes"][name]["guard_fired"] for name in lanes))
        outcomes = {}
        for window in compared:
            pair = windows[window]
            outcomes[window] = {
                metric: {key: pair["recovery"][metric][key] < pair["fixed"][metric][key] for key in keys}
                for metric in ("absolute_to_f2", "perturbation_vs_same_policy_zero")
                if complete
            }
        checks[sign] = {
            "complete_paired_windows": complete,
            "rms_improved": outcomes,
            "candidate_for_review": (complete
                                     and all(all(outcomes[window]["absolute_to_f2"].values()) for window in compared)
                                     and all(outcomes["released"]["perturbation_vs_same_policy_zero"].values())),
        }
    return {
        "scope": "Local diagnostic: both absolute position/velocity errors improve during and after force, "
                 "and the same-policy perturbation errors improve after release. No training samples promoted automatically.",
        "signs": checks,
        "both_signs_candidate_for_review": all(row["candidate_for_review"] for row in checks.values()),
    }


def launch(args, spec):
    probe = subprocess.run(["wsl.exe", "-d", "Ubuntu", "--exec", "/bin/true"], capture_output=True)
    if probe.returncode:
        raw = probe.stdout + probe.stderr
        encoding = "utf-16-le" if b"\0" in raw else "utf-8"
        raise RuntimeError(f"Ubuntu preflight failed ({probe.returncode}): {raw.decode(encoding, errors='replace').strip()}")
    state = prepare(args, spec)
    receipt = args.output / "status.json"
    try:
        command = [
            "wsl.exe", "-d", "Ubuntu", "--exec", "python3", "-B", "-u", autonomous.wsl_path(SELF),
            "solve", "--preset", args.preset, "--output", autonomous.wsl_path(args.output),
            "--repo", autonomous.wsl_path(args.repo), "--jobs", str(args.jobs),
        ]
        with (args.output / "launcher.log").open("ab", buffering=0) as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        score(args, spec)
        replay.write_status(receipt, dict(state, phase="scored"))
    except Exception as exc:
        replay.write_status(receipt, dict(state, phase="launcher_failed", error=repr(exc)))
        raise


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "prepare", "launch", "solve", "score"))
    parser.add_argument("--repo", type=Path, default=replay.SOURCE_REPO)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--preset", choices=TIMES_MS, default="pilot")
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    args.repo = args.repo.resolve()
    args.output = (args.output or (OUTPUT if args.preset == "pilot" else OUTPUT.with_name(
        "recovery_window_smoke_01"))).resolve()
    spec = plan(args.preset)
    if args.stage == "plan":
        print(json.dumps(dict(spec, output=str(args.output), nominal_model=str(NOMINAL),
                              fine_score_source=str(TARGET)), indent=2), flush=True)
    elif args.stage == "prepare":
        print(json.dumps(prepare(args, spec), indent=2), flush=True)
    elif args.stage == "launch":
        if os.name != "nt":
            parser.error("Launch from Windows PowerShell")
        launch(args, spec)
    elif args.stage == "solve":
        if os.name == "nt":
            parser.error("Native solve requires Ubuntu; use launch from PowerShell")
        solve(args, spec)
    else:
        print(json.dumps(score(args, spec), indent=2), flush=True)


if __name__ == "__main__":
    main()
