"""Test fixed short-window force candidates across matched W01 coarse states."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess

import run_reference_feedback as replay
import run_w01_autonomous_gp as autonomous
import run_w01_recovery_window as pilot
from run_w01_recovery_gp_ab import stage_model
from run_w01_release_teacher import ENGINE, ENGINE_SHA


OUTPUT = pilot.ROOT / "recovery_state_force_grid_01"
SIGNS = tuple(pilot.SIGNS)
VARIANTS = {"common": 0, "kick_plus": 1, "kick_minus": -1}
METRICS = ("position_rms_um", "velocity_rms_m_s")
PULSE_UPDATES = 24


def prepare(output, repo):
    import numpy as np
    from w01_recovery_gp_fit import export_model
    from w01_recovery_labels import load_training_window
    from w01_recovery_scoring import STEP, STRIDE, _observers

    _, source, nominal = pilot.checked_inputs(repo, check_target=True)
    spec = pilot.plan("pilot")
    data = load_training_window(pilot.OUTPUT, pilot.NOMINAL)
    if replay.sha256(ENGINE) != ENGINE_SHA:
        raise ValueError("The archived W01 engine has changed")
    force_axis, = np.flatnonzero((data["node"] == spec["pulse_node"]) &
                                (data["axis"] == spec["pulse_axis"]))
    coords = list(zip(data["node"], data["axis"]))
    start_row = spec["active_start"] // STRIDE
    states = {}
    for sign in SIGNS:
        table, _, cols = _observers(pilot.OUTPUT / f"{sign}_fixed", coords)
        states[sign] = {
            "time_s": float(table[start_row, 0]),
            "probe_position_m": float(table[start_row, cols[force_axis]]),
            "probe_half_velocity_m_s": float(table[start_row, cols[force_axis] + 2]),
        }
    if not states["minus"]["probe_half_velocity_m_s"] < states["zero"]["probe_half_velocity_m_s"] < states["plus"]["probe_half_velocity_m_s"]:
        raise ValueError("The archived initial states do not resolve the signed perturbations")

    # Reuse the unperturbed teacher's force as one common open-loop candidate.
    # The two alternatives add equal and opposite impulses, spread over the
    # first 24 held updates. Every candidate is tested on every coarse state.
    common = data["force"][0] / data["mass"]
    shape = np.sin(np.pi * (np.arange(PULSE_UPDATES) + 0.5) / PULSE_UPDATES) ** 2
    accel = (spec["pulse_abs_dv_m_s"] / (STEP * STRIDE)) * shape / shape.sum()
    output.mkdir(parents=True, exist_ok=False)
    models = output / "models"
    models.mkdir()
    receipts = {}
    for name, direction in VARIANTS.items():
        bias = common.copy()
        bias[:PULSE_UPDATES, force_axis] += direction * accel
        receipts[name] = export_model(models / f"{name}.bin", data["cycles"], bias, np.zeros(2))
    state = {
        "phase": "prepared", "plan": spec, "engine_sha256": ENGINE_SHA, "models": receipts,
        "nominal_sha256": nominal["sha256"], "starter_sha256": replay.sha256(source / replay.CORE[2]),
        "control_score_sha256": data["score_sha256"], "states": states,
        "candidate_basis": {
            "common": "Archived unperturbed PD action, replayed as a fixed force history",
            "kick_plus_or_minus": "Common history plus or minus a smooth local force pulse",
            "pulse_length_s": PULSE_UPDATES * STEP * STRIDE,
            "pulse_impulse_abs_n_s": float(data["mass"][force_axis] * spec["pulse_abs_dv_m_s"]),
            "pulse_component_peak_abs_n": float(data["mass"][force_axis] * accel.max()),
            "native_uses_reference": False,
        },
    }
    replay.write_status(output / "status.json", state)
    return state


def solve(output, repo, jobs):
    state = autonomous.read_json(output / "status.json")
    spec = state["plan"]
    _, source, nominal = pilot.checked_inputs(repo, check_target=False)
    if (spec != pilot.plan("pilot") or state["engine_sha256"] != ENGINE_SHA
            or replay.sha256(ENGINE) != ENGINE_SHA or nominal["sha256"] != state["nominal_sha256"]
            or replay.sha256(source / replay.CORE[2]) != state["starter_sha256"]):
        raise ValueError("Replay inputs differ from the prepared protocol")
    paths = {name: output / "models" / f"{name}.bin" for name in VARIANTS}
    if any(replay.sha256(path) != state["models"][name]["sha256"] for name, path in paths.items()):
        raise ValueError("A prepared force candidate has changed")

    settings = replay.ReplaySettings(
        end_s=spec["end_cycle"] * spec["native_step_s"], start_cycle=0, stop_cycle=spec["end_cycle"],
        step=spec["native_step_s"], pulse_cycle=spec["pulse_cycle"], pulse_node=spec["pulse_node"],
        pulse_axis=spec["pulse_axis"],
    )

    def run_group(cpu, signs):
        results = {}
        for sign in signs:
            pulse = replace(settings, pulse_dv=pilot.SIGNS[sign] * spec["pulse_abs_dv_m_s"])
            for variant, model in paths.items():
                name = f"{sign}_{variant}"
                result = replay.run_case(
                    repo, output, name, ENGINE, cpu, source, None, None, autonomous.ZERO_PD,
                    settings=pulse, nominal_force_sha256=None, target_sha256=None,
                    stage_extra=lambda scratch: stage_model(scratch, model, spec),
                )
                audit = autonomous.read_json(output / name / "w01_native_force_audit.json")
                if result["returncode"] not in (0, 88) or audit.get("coarse_state_recovery_gp") is not True:
                    raise RuntimeError(f"Unexpected native exit or force mode for {name}")
                results[name] = result
        return results

    allowed = sorted(os.sched_getaffinity(0))
    preferred = [cpu for cpu in (14, 12, 10) if cpu in allowed]
    cpus = (preferred + [cpu for cpu in allowed if cpu not in preferred])[:jobs]
    runs = {}
    with ThreadPoolExecutor(max_workers=len(cpus)) as pool:
        futures = [pool.submit(run_group, cpu, SIGNS[i::len(cpus)]) for i, cpu in enumerate(cpus)]
        for future in as_completed(futures):
            runs.update(future.result())
            replay.write_status(output / "native_runs.json", runs)


def summarize(rows):
    """Compare a phase-only force selection with one conditional on coarse state."""
    eligible = [name for name in rows["zero"]
                if all(rows[sign][name]["loss"] is not None for sign in SIGNS)]
    # A single force must be eligible on every state. An adaptive selection
    # may use any candidate that completed on the specific state.
    shared = min(eligible, key=lambda name: sum(rows[sign][name]["loss"] for sign in SIGNS))
    winners = {sign: min((name for name in rows[sign] if rows[sign][name]["loss"] is not None),
                         key=lambda name: rows[sign][name]["loss"]) for sign in SIGNS}
    shared_loss = sum(rows[sign][shared]["loss"] for sign in SIGNS) / len(SIGNS)
    state_loss = sum(rows[sign][winners[sign]]["loss"] for sign in SIGNS) / len(SIGNS)
    return {"best_common": shared, "best_per_state": winners, "shared_mean_loss": shared_loss,
            "per_state_mean_loss": state_loss,
            "relative_loss_gain": None if shared_loss == 0 else 1 - state_loss / shared_loss}


def score(output):
    from w01_recovery_scoring import score_recovery

    state = autonomous.read_json(output / "status.json")
    spec = state["plan"]
    archive_score = pilot.OUTPUT / "recovery_score.json"
    if replay.sha256(archive_score) != state["control_score_sha256"]:
        raise ValueError("The archived nominal-only controls have changed")
    archived = autonomous.read_json(archive_score)
    runs = autonomous.read_json(output / "native_runs.json")
    scales = archived["pairs"]["zero"]["released"]["fixed"]["absolute_to_f2"]
    applied = {}
    rows = {sign: {} for sign in SIGNS}
    for name in ("nominal_only", *VARIANTS):
        if name == "nominal_only":
            scored, mode = archived, "fixed"
        else:
            lanes = {f"{sign}_fixed": pilot.OUTPUT / f"{sign}_fixed" for sign in SIGNS}
            lanes.update({f"{sign}_recovery": output / f"{sign}_{name}" for sign in SIGNS})
            scored = score_recovery(
                output, lanes, target_path=pilot.TARGET, nominal_path=pilot.NOMINAL,
                pulse_cycle=spec["pulse_cycle"], active_start=spec["active_start"],
                active_stop=spec["active_stop"], pulse_node=spec["pulse_node"],
                pulse_axis=spec["pulse_axis"], pulse_dv=spec["pulse_abs_dv_m_s"],
                score_end_cycle=spec["end_cycle"], save=False,
            )
            applied[name] = scored["force_audit"]
            mode = "recovery"
        for sign in SIGNS:
            active = scored["pairs"][sign]["active"][mode]
            release = scored["pairs"][sign]["released"][mode]
            lane = scored["lanes"][f"{sign}_{mode}"]
            native = archived["native_runs"][f"{sign}_fixed"] if mode == "fixed" else runs[f"{sign}_{name}"]
            complete = (active["complete"] and release["complete"] and native["normal_termination"]
                        and not lane["guard_fired"] and lane["applied_cells"] == spec["end_cycle"])
            loss = (sum((release["absolute_to_f2"][metric] / scales[metric]) ** 2
                        for metric in METRICS) if complete else None)
            rows[sign][name] = {"active": active, "released": release, "loss": loss, "complete": complete}
    result = {
        "scope": "Known 2.00 m/s, one onset window and one perturbation direction. F2 used only offline.",
        "score": "Sum of squared release RMS position and velocity relative to unperturbed nominal-only scales",
        "rms_scales": {metric: scales[metric] for metric in METRICS},
        "results": rows, "selection": summarize(rows), "force_audit": applied,
    }
    replay.write_status(output / "state_force_grid_score.json", result)
    return result


def launch(output, repo, jobs):
    preflight = subprocess.run(["wsl.exe", "-d", "Ubuntu", "--exec", "/bin/true"],
                               capture_output=True, timeout=15)
    if preflight.returncode:
        raw = preflight.stderr + preflight.stdout
        codec = "utf-16-le" if b"\0" in raw else "utf-8"
        raise RuntimeError(f"Ubuntu preflight failed: {raw.decode(codec, errors='replace').strip()}")
    state = autonomous.read_json(output / "status.json") if output.exists() else prepare(output, repo)
    if state["phase"] != "prepared":
        raise ValueError("Use an unused output directory or one prepared for this run")
    status = output / "status.json"
    state["phase"] = "solving"
    replay.write_status(status, state)
    try:
        command = [
            "wsl.exe", "-d", "Ubuntu", "--exec", "python3", "-B", "-u",
            autonomous.wsl_path(Path(__file__).resolve()), "solve", "--output", autonomous.wsl_path(output),
            "--repo", autonomous.wsl_path(repo), "--jobs", str(jobs),
        ]
        with (output / "launcher.log").open("xb", buffering=0) as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        result = score(output)
        state.update(phase="scored", selection=result["selection"])
    except Exception as exc:
        state.update(phase="failed", error=repr(exc))
        raise
    finally:
        replay.write_status(status, state)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "launch", "solve", "score"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--repo", type=Path, default=replay.SOURCE_REPO)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    output, repo = args.output.resolve(), args.repo.resolve()
    if args.stage == "prepare":
        print(json.dumps(prepare(output, repo), indent=2))
    elif args.stage == "launch":
        launch(output, repo, args.jobs)
    elif args.stage == "solve":
        solve(output, repo, args.jobs)
    else:
        print(json.dumps(score(output)["selection"], indent=2))


if __name__ == "__main__":
    main()
