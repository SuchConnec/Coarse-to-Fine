"""Validate along-track and recovery-trained W01 GPs on fresh pulse amplitudes."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import struct
import subprocess

import run_w01_recovery_window as pilot


replay = pilot.replay
autonomous = pilot.autonomous
ARCHIVE = pilot.OUTPUT
OUTPUT = pilot.ROOT / "recovery_gp_ab_local_01"
PULSE_DV = 0.0006
ARMS = {"A": "along", "B": "recovery"}
MODEL_HEADER = struct.Struct("<8siiqqdd")
MODEL_ROW_BYTES = struct.calcsize("<i257d")


def plan():
    spec = pilot.plan("pilot")
    return {
        **{key: value for key, value in spec.items() if key not in ("lanes", "policy", "recovery_gains")},
        "pulse_abs_dv_m_s": PULSE_DV,
        "training_pulse_abs_dv_m_s": pilot.DV,
        "arms": ARMS,
        "lanes": [f"{sign}_{mode}" for sign in pilot.SIGNS for mode in ("fixed", *ARMS)],
        "reused_lane": "zero_fixed",
        "scope": "Known 2.00 m/s case; fresh pulse amplitude at the same node, axis and time. "
                 "The solver receives nominal force and causal recovery GP models only. "
                 "The archived 2.00 m/s F2 path is opened only during scoring.",
    }


def archived_control(spec, starter_sha):
    prepared = autonomous.read_json(ARCHIVE / "status.json")
    native = autonomous.read_json(ARCHIVE / "native_status.json")
    folder = ARCHIVE / "zero_fixed"
    trial = native["runs"]["zero_fixed"]
    audit = autonomous.read_json(folder / "w01_native_force_audit.json")
    config = list(map(float, (folder / "w01_feedback.cfg").read_text(encoding="ascii").split()))
    cadence = (folder / "w01_force_cadence.cfg").read_text(encoding="ascii").split()
    common = ("speed_m_s", "pulse_cycle", "pulse_node", "pulse_axis", "end_cycle", "native_step_s",
              "nominal_interval_s", "feedback_update_s")
    if (prepared["phase"] != "scored" or native["phase"] != "processes_exited"
            or any(spec[key] != prepared[key] or spec[key] != native[key] for key in common)
            or prepared["nominal_model"]["sha256"] != pilot.NOMINAL_SHA
            or prepared["coarse_starter"]["sha256"] != starter_sha
            or trial["returncode"] != 0 or not trial["normal_termination"]
            or trial["target_sha256"] is not None or trial["nominal_force_sha256"] is not None
            or audit["nominal_source"] != "gp_prediction" or audit["state_feedback_model"] is not False
            or trial["applied_cells"] != spec["end_cycle"] or audit["applied_cells"] != spec["end_cycle"]
            or config != [0, spec["end_cycle"], 0, 0, spec["pulse_cycle"], spec["pulse_node"], spec["pulse_axis"], 0]
            or cadence != ["hold", str(autonomous.FEEDBACK_STEPS), str(spec["end_cycle"])]):
        raise ValueError("The archived zero-pulse nominal control does not match the A/B protocol")
    # The scoring code independently checks the actual force and observed state prefix against every new branch.
    return dict(trial, coarse_state_recovery_gp=False, reused_from=str(folder))


def checked_models(output, receipt, spec):
    result = {}
    fit = receipt["models"]
    if set(fit) != set(ARMS.values()):
        raise ValueError("The fit receipt must describe both A/B model files")
    start, stop = spec["active_start"], spec["active_stop"]
    for arm, name in ARMS.items():
        record = fit[name]
        filename = f"{name}.bin"
        path = output / "models" / filename
        with path.open("rb") as stream:
            magic, nodes, dofs, first, last, beta_q, beta_v = MODEL_HEADER.unpack(stream.read(MODEL_HEADER.size))
        extent = MODEL_HEADER.size + (stop - start) // autonomous.FEEDBACK_STEPS * MODEL_ROW_BYTES
        if ((magic, nodes, dofs, first, last) != (b"W01RGP1\0", 403, 256, start, stop)
                or record["filename"] != filename or record["first_cycle"] != start or record["stop_cycle"] != stop
                or not all(map(math.isfinite, (beta_q, beta_v))) or path.stat().st_size != extent
                or replay.sha256(path) != record["sha256"]):
            raise ValueError(f"Arm {arm} differs from its fitted model receipt or the frozen window")
        result[arm] = path
    return result


def prepare(args, spec):
    from w01_recovery_gp_fit import fit_models

    _, source, nominal = pilot.checked_inputs(args.repo, check_target=False)
    starter_sha = replay.sha256(source / replay.CORE[2])
    archived_control(spec, starter_sha)
    args.output.mkdir(parents=True, exist_ok=False)
    status = args.output / "status.json"
    state = dict(spec, phase="fitting", nominal_sha256=nominal["sha256"], starter_sha256=starter_sha)
    replay.write_status(status, state)
    try:
        state["fit"] = fit_models(ARCHIVE, pilot.NOMINAL, args.output / "models")
        checked_models(args.output, state["fit"], spec)
        state["phase"] = "prepared"
    except Exception as exc:
        state.update(phase="prepare_failed", error=repr(exc))
        raise
    finally:
        replay.write_status(status, state)
    return state


def stage_model(scratch, path, spec):
    configs = pilot.stage_inputs(scratch, None, spec, recovery=False)
    if path is not None:
        (scratch / "w01_recovery_gp.bin").symlink_to(path)
    return configs


def solve(args, spec):
    from native_recovery_gp_source import generate_recovery_gp_source

    native, source, nominal = pilot.checked_inputs(args.repo, check_target=False)
    prepared = autonomous.read_json(args.output / "status.json")
    if (prepared["phase"] != "prepared" or any(prepared[k] != v for k, v in spec.items())
            or prepared["nominal_sha256"] != nominal["sha256"]
            or prepared["starter_sha256"] != replay.sha256(source / replay.CORE[2])):
        raise ValueError("The native inputs do not match the frozen A/B plan")
    models = checked_models(args.output, prepared["fit"], spec)
    reused = archived_control(spec, prepared["starter_sha256"])
    with (args.output / "native.launch").open("x", encoding="ascii") as lock:
        lock.write(f"{os.getpid()}\n")

    available = sorted(os.sched_getaffinity(0))
    preferred = [cpu for cpu in (14, 12, 10) if cpu in available]
    cpus = (preferred + [cpu for cpu in available if cpu not in preferred])[:args.jobs]
    if not cpus:
        raise ValueError("No available native solver CPU")
    assignment = {sign: cpus[i % len(cpus)] for i, sign in enumerate(pilot.SIGNS)}
    status = args.output / "native_status.json"
    state = dict(spec, phase="building_engine", cpu_assignment=assignment, runs={"zero_fixed": reused})
    replay.write_status(status, state)
    try:
        engine = replay.build_engine(args.repo, native, args.output / "build",
                                     source_generator=generate_recovery_gp_source)
        state.update(phase="running_native_pairs", engine_sha256=replay.sha256(engine))
        replay.write_status(status, state)
        settings = replay.ReplaySettings(
            end_s=spec["end_cycle"] * autonomous.STEP, start_cycle=0, stop_cycle=spec["end_cycle"],
            step=autonomous.STEP, pulse_cycle=spec["pulse_cycle"], pulse_node=spec["pulse_node"],
            pulse_axis=spec["pulse_axis"],
        )

        def run_group(cpu):
            runs = {}
            for sign, assigned_cpu in assignment.items():
                if assigned_cpu != cpu:
                    continue
                pulse = replace(settings, pulse_dv=spec["pulse_abs_dv_m_s"] * pilot.SIGNS[sign])
                for mode in (tuple(ARMS) if sign == "zero" else ("fixed", *ARMS)):
                    name = f"{sign}_{mode}"
                    model = models.get(mode)
                    trial = replay.run_case(
                        args.repo, args.output, name, engine, cpu, source, None, None, autonomous.ZERO_PD,
                        settings=pulse, nominal_force_sha256=None, target_sha256=None,
                        stage_extra=lambda scratch: stage_model(scratch, model, spec),
                    )
                    audit_file = args.output / name / "w01_native_force_audit.json"
                    audit = autonomous.read_json(audit_file) if audit_file.is_file() else {}
                    has_gp = audit.get("coarse_state_recovery_gp")
                    if trial["returncode"] not in (0, 88) or has_gp is not (mode in ARMS):
                        raise RuntimeError(f"Unexpected native exit or recovery mode for {name}; see its engine log")
                    runs[name] = dict(trial, applied_cells=audit["applied_cells"], coarse_state_recovery_gp=has_gp)
            return runs

        with ThreadPoolExecutor(max_workers=len(set(assignment.values()))) as pool:
            futures = [pool.submit(run_group, cpu) for cpu in dict.fromkeys(assignment.values())]
            for future in as_completed(futures):
                state["runs"].update(future.result())
                replay.write_status(status, state)
        state["phase"] = "processes_exited"
    except Exception as exc:
        state.update(phase="native_failed", error=repr(exc))
        raise
    finally:
        replay.write_status(status, state)


def compare_arms(arms):
    compared = {}
    for sign in ("plus", "minus"):
        eligible = all(
            metrics["relative_to_nominal_check"]["signs"][sign]["complete_paired_windows"]
            and all(metrics["native_runs"][f"{pulse}_{mode}"]["applied_cells"]
                    == metrics["score_end_cycle_exclusive"]
                    for pulse in ("zero", sign) for mode in ("fixed", "recovery"))
            for metrics in arms.values()
        )
        compared[sign] = {"eligible_for_comparison": eligible}
        if not eligible:
            continue
        for window in ("active", "released"):
            a, b = (arms[arm]["pairs"][sign][window]["recovery"] for arm in ARMS)
            compared[sign][window] = {
                metric: {
                    key: {"A": a[metric][key], "B": b[metric][key], "B_smaller": b[metric][key] < a[metric][key]}
                    for key in ("position_rms_um", "velocity_rms_m_s")
                }
                for metric in ("absolute_to_f2", "perturbation_vs_same_policy_zero")
            }
    return compared


def score(args, spec):
    from w01_recovery_scoring import score_recovery

    _, _, nominal = pilot.checked_inputs(args.repo, check_target=True)
    native = autonomous.read_json(args.output / "native_status.json")
    prepared = autonomous.read_json(args.output / "status.json")
    if (native["phase"] != "processes_exited" or set(native["runs"]) != set(spec["lanes"])
            or any(native[k] != v or prepared[k] != v for k, v in spec.items())
            or prepared["nominal_sha256"] != nominal["sha256"]):
        raise ValueError("The completed runs do not match the frozen A/B trial")
    result = {"arms": {}, "scope": spec["scope"], "plan": spec}
    for arm in ARMS:
        maps = {f"{sign}_fixed": f"{sign}_fixed" for sign in pilot.SIGNS}
        maps.update({f"{sign}_recovery": f"{sign}_{arm}" for sign in pilot.SIGNS})
        folders = {key: (ARCHIVE if name == "zero_fixed" else args.output) / name for key, name in maps.items()}
        metrics = score_recovery(
            args.output, folders, target_path=pilot.TARGET, nominal_path=pilot.NOMINAL,
            pulse_cycle=spec["pulse_cycle"], active_start=spec["active_start"], active_stop=spec["active_stop"],
            pulse_node=spec["pulse_node"], pulse_axis=spec["pulse_axis"], pulse_dv=spec["pulse_abs_dv_m_s"],
            score_end_cycle=spec["end_cycle"], save=False,
        )
        metrics["native_runs"] = {key: native["runs"][name] for key, name in maps.items()}
        metrics["relative_to_nominal_check"] = pilot.assess_recovery(metrics)
        result["arms"][arm] = metrics
    result["comparison"] = compare_arms(result["arms"])
    with (args.output / "recovery_gp_ab_score.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return result


def launch(args, spec):
    probe = subprocess.run(["wsl.exe", "-d", "Ubuntu", "--exec", "/bin/true"], capture_output=True)
    if probe.returncode:
        raw = probe.stdout + probe.stderr
        encoding = "utf-16-le" if b"\0" in raw else "utf-8"
        raise RuntimeError(f"Ubuntu preflight failed ({probe.returncode}): {raw.decode(encoding, errors='replace').strip()}")
    status = args.output / "status.json"
    prepared = autonomous.read_json(status) if status.is_file() else prepare(args, spec)
    if (prepared["phase"] != "prepared" or any(prepared[k] != v for k, v in spec.items())
            or (args.output / "native.launch").exists()):
        raise ValueError("Native launch requires a fresh experiment or a prepared but unlaunched directory")
    command = [
        "wsl.exe", "-d", "Ubuntu", "--exec", "python3", "-B", "-u", autonomous.wsl_path(Path(__file__).resolve()),
        "solve", "--output", autonomous.wsl_path(args.output), "--repo", autonomous.wsl_path(args.repo),
        "--jobs", str(args.jobs),
    ]
    with (args.output / "launcher.log").open("xb", buffering=0) as log:
        try:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
            score(args, spec)
            replay.write_status(status, dict(prepared, phase="scored"))
        except Exception as exc:
            replay.write_status(status, dict(prepared, phase="launch_failed", error=repr(exc)))
            raise


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "prepare", "launch", "solve", "score"))
    parser.add_argument("--repo", type=Path, default=replay.SOURCE_REPO)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    args.repo, args.output = args.repo.resolve(), args.output.resolve()
    spec = plan()
    if args.stage == "plan":
        print(json.dumps(dict(spec, output=str(args.output), recovery_archive=str(ARCHIVE)), indent=2), flush=True)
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
