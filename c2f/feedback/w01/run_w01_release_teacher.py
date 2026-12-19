"""Compare bounded end-of-window force pulses using archived W01 native controls."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
import json
import os
import subprocess
import sys

import run_reference_feedback as replay
import run_w01_autonomous_gp as autonomous
import run_w01_recovery_window as pilot
from run_w01_recovery_gp_ab import stage_model


OUTPUT = pilot.ROOT / "recovery_release_teacher_01"
ENGINE = pilot.ROOT / "recovery_gp_ab_local_01/build/engine_w01_feedback"
ENGINE_SHA = "da78aaee93ebcdd389ad56ad6546fd2afe104a32df83867b7e2adc709beafe34"
DIRECTIONS = {"toward": 1, "reverse": -1}
METRICS = ("position_rms_um", "velocity_rms_m_s")


def prepare(output, repo):
    import numpy as np
    from w01_recovery_gp_fit import export_model
    from w01_recovery_labels import load_training_window
    from w01_recovery_scoring import STEP, STRIDE, _fine_states, _observers

    _, source, nominal = pilot.checked_inputs(repo, check_target=True)
    if replay.sha256(ENGINE) != ENGINE_SHA:
        raise ValueError("Archived candidate replay engine has changed")
    spec = pilot.plan("pilot")
    data = load_training_window(pilot.OUTPUT, pilot.NOMINAL)
    cycles, q, v, force, mass = (data[key] for key in ("cycles", "q", "v", "force", "mass"))
    beta_q, beta_v = beta = -np.asarray(spec["recovery_gains"])
    bias = force[0] / mass - beta_q * q[0] - beta_v * v[0]
    reconstructed = mass * (bias + beta_q * q + beta_v * v)
    baseline_residual = float(np.max(np.abs(reconstructed - force)))
    if baseline_residual > 1e-7:
        raise ValueError("Recovered affine law does not reproduce the three archived PD force histories")

    # The release row is pre-step, including the last held force and its effect on v^-.
    coordinates = list(zip(data["node"], data["axis"]))
    coarse, _, columns = _observers(pilot.OUTPUT / "zero_recovery", coordinates)
    release = spec["active_stop"]
    _, _, fine_v = _fine_states(pilot.TARGET, coordinates, np.array([release]))
    delta_v = fine_v[0] - coarse[release // STRIDE, columns + 2]
    count = 24
    window = STEP * STRIDE
    phase = (np.arange(count) + 0.5) / count
    weights = np.sin(np.pi * phase) ** 2
    acceleration = weights[:, None] * delta_v / (weights.sum() * window)
    raw_peak = float(np.max(np.abs(mass * acceleration)))
    pd_peak = float(np.max(np.abs(force[0])))
    if not (raw_peak > 0 and pd_peak > 0):
        raise ValueError("The archived release velocity or PD force supplied no pulse direction")
    scale = min(1.0, pd_peak / raw_peak)
    acceleration *= scale

    output.mkdir(parents=True, exist_ok=False)
    models = output / "models"
    models.mkdir()
    status = {
        "phase": "preparing", "plan": spec, "engine_sha256": ENGINE_SHA,
        "nominal_sha256": nominal["sha256"], "starter_sha256": replay.sha256(source / replay.CORE[2]),
        "archive_score_sha256": data["score_sha256"],
        "baseline_affine_reconstruction_max_n": baseline_residual,
        "pulse": {
            "start_ms": round((release - STRIDE * count) * STEP * 1e3, 6),
            "stop_ms": round(release * STEP * 1e3, 6),
            "shape": "squared sine, same controller and pulse for all disturbance signs",
            "target_velocity_change_rms_m_s": float(np.sqrt(np.mean(delta_v ** 2))),
            "additional_force_peak_n": raw_peak * scale,
            "archived_pd_force_peak_n": pd_peak, "scale_due_to_force_cap": scale,
        },
        "models": {},
    }
    for name, direction in DIRECTIONS.items():
        candidate = bias.copy()
        candidate[-count:] += direction * acceleration
        status["models"][name] = export_model(models / f"{name}.bin", cycles, candidate, beta)
    status["phase"] = "prepared"
    replay.write_status(output / "status.json", status)
    return status


def solve(output, repo, batch, jobs):
    status = autonomous.read_json(output / "status.json")
    spec = status["plan"]
    _, source, nominal = pilot.checked_inputs(repo, check_target=False)
    if (spec != pilot.plan("pilot") or nominal["sha256"] != status["nominal_sha256"]
            or replay.sha256(source / replay.CORE[2]) != status["starter_sha256"]
            or replay.sha256(ENGINE) != status["engine_sha256"] or status["engine_sha256"] != ENGINE_SHA):
        raise ValueError("Native inputs differ from the prepared plan")
    runs = [("zero", name) for name in DIRECTIONS] if batch == "screen" else [
        (sign, batch) for sign in ("plus", "minus")
    ]
    paths = {name: output / "models" / record["filename"] for name, record in status["models"].items()}
    if any(replay.sha256(path) != status["models"][name]["sha256"] for name, path in paths.items()):
        raise ValueError("Candidate model differs from the prepared force")

    settings = replay.ReplaySettings(
        end_s=spec["end_cycle"] * spec["native_step_s"], start_cycle=0, stop_cycle=spec["end_cycle"],
        step=spec["native_step_s"], pulse_cycle=spec["pulse_cycle"], pulse_node=spec["pulse_node"],
        pulse_axis=spec["pulse_axis"],
    )

    def run(sign, variant, cpu):
        name = f"{sign}_{variant}"
        result = replay.run_case(
            repo, output, name, ENGINE, cpu, source, None, None, autonomous.ZERO_PD,
            settings=replace(settings, pulse_dv=pilot.SIGNS[sign] * spec["pulse_abs_dv_m_s"]),
            nominal_force_sha256=None, target_sha256=None,
            stage_extra=lambda scratch: stage_model(scratch, paths[variant], spec),
        )
        audit = autonomous.read_json(output / name / "w01_native_force_audit.json")
        if result["returncode"] not in (0, 88) or audit.get("coarse_state_recovery_gp") is not True:
            raise RuntimeError(f"Unexpected native exit or extra-force mode for {name}")
        return name, result

    cpus = sorted(os.sched_getaffinity(0))
    if jobs == 1 or len(cpus) == 1:
        results = dict(run(sign, variant, cpus[0]) for sign, variant in runs)
    else:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(run, sign, variant, cpu) for (sign, variant), cpu in zip(runs, cpus)]
            results = dict(future.result() for future in as_completed(futures))
    replay.write_status(output / f"native_{batch}.json", results)


def score(output, name, signs):
    from w01_recovery_scoring import score_recovery

    status = autonomous.read_json(output / "status.json")
    spec = status["plan"]
    baseline = autonomous.read_json(pilot.OUTPUT / "recovery_score.json")
    if replay.sha256(pilot.OUTPUT / "recovery_score.json") != status["archive_score_sha256"]:
        raise ValueError("Archived control score has changed")
    lanes = {f"{sign}_{mode}": pilot.OUTPUT / f"{sign}_{mode}"
             for sign in pilot.SIGNS for mode in ("fixed", "recovery")}
    for sign in signs:
        lanes[f"{sign}_recovery"] = output / f"{sign}_{name}"
    result = score_recovery(
        output, lanes, target_path=pilot.TARGET, nominal_path=pilot.NOMINAL,
        pulse_cycle=spec["pulse_cycle"], active_start=spec["active_start"],
        active_stop=spec["active_stop"], pulse_node=spec["pulse_node"], pulse_axis=spec["pulse_axis"],
        pulse_dv=spec["pulse_abs_dv_m_s"], score_end_cycle=spec["end_cycle"], save=False,
    )
    comparison = {}
    for sign in signs:
        key = f"{sign}_recovery"
        current = result["pairs"][sign]["released"]["recovery"]
        reference = baseline["pairs"][sign]["released"]["recovery"]
        complete = (current["complete"] and result["lanes"][key]["applied_cells"] == spec["end_cycle"]
                    and not result["lanes"][key]["guard_fired"]
                    and autonomous.read_json(lanes[key] / "status.json")["normal_termination"])
        ratios = {metric: current["absolute_to_f2"][metric] / reference["absolute_to_f2"][metric]
                  for metric in METRICS} if complete else {}
        comparison[sign] = {
            "complete": complete, "released_baseline": reference, "released_candidate": current,
            "active_baseline": baseline["pairs"][sign]["active"]["recovery"],
            "active_candidate": result["pairs"][sign]["active"]["recovery"],
            "absolute_error_ratio": ratios, "improves_both": bool(ratios) and max(ratios.values()) < 1.0,
            "force_audit": result["force_audit"][key],
        }
    return comparison


def launch(output, repo, jobs):
    probe = subprocess.run(["wsl.exe", "-d", "Ubuntu", "--exec", "/bin/true"], capture_output=True)
    if probe.returncode:
        raw = probe.stdout + probe.stderr
        codec = "utf-16-le" if b"\0" in raw else "utf-8"
        raise RuntimeError(f"Ubuntu preflight failed: {raw.decode(codec, errors='replace').strip()}")
    if output.exists():
        state = autonomous.read_json(output / "status.json")
        if state["phase"] != "prepared":
            raise ValueError("Use an unused output directory or one prepared for this run")
    else:
        state = prepare(output, repo)

    def run_batch(batch):
        command = ["wsl.exe", "-d", "Ubuntu", "--exec", "python3", "-B", "-u",
                   autonomous.wsl_path(Path(__file__).resolve()), "solve",
                   "--repo", autonomous.wsl_path(repo), "--output", autonomous.wsl_path(output),
                   "--batch", batch, "--jobs", str(jobs)]
        with (output / f"{batch}.log").open("xb", buffering=0) as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)

    result = {"scope": "2.00 m/s archived local window; native candidate replay, no GP fit or holdout",
              "protocol": state}
    try:
        state["phase"] = "screening_zero_branches"
        replay.write_status(output / "status.json", state)
        run_batch("screen")
        screen = result["screen"] = {name: score(output, name, ("zero",))["zero"]
                                     for name in DIRECTIONS}
        winners = [name for name, row in screen.items() if row["improves_both"]]
        result["selected_candidate"] = None
        replay.write_status(output / "release_teacher_score.json", result)
        if winners:
            winner = min(winners, key=lambda name: sum(ratio ** 2 for ratio in
                                                       screen[name]["absolute_error_ratio"].values()))
            result["selected_candidate"] = winner
            state["phase"] = "checking_signed_perturbations"
            replay.write_status(output / "status.json", state)
            run_batch(winner)
            result["paired_confirmation"] = score(output, winner, ("zero", "plus", "minus"))
        state["phase"] = "scored"
        replay.write_status(output / "release_teacher_score.json", result)
    except Exception as exc:
        state.update(phase="failed", error=repr(exc))
        raise
    finally:
        replay.write_status(output / "status.json", state)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "launch", "solve"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--repo", type=Path, default=replay.SOURCE_REPO)
    parser.add_argument("--batch", choices=("screen", *DIRECTIONS), default="screen")
    parser.add_argument("--jobs", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    output, repo = args.output.resolve(), args.repo.resolve()
    if args.stage == "prepare":
        print(json.dumps(prepare(output, repo), indent=2), flush=True)
    elif args.stage == "launch":
        if sys.platform != "win32":
            parser.error("Launch from Windows PowerShell")
        launch(output, repo, args.jobs)
    else:
        solve(output, repo, args.batch, args.jobs)


if __name__ == "__main__":
    main()
