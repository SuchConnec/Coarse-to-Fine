"""Measure training-only closed-loop error by phase for W01 speed acquisition."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

import run_w01_speed_references as native
from fit_w01_speed_surrogates import ProgressClock, read_drive_curve
from prepare_w01_speed_target import export_scoring_target
from run_w01_intercept_cohort import R1_ENGINE, raw_attempts
from run_w01_intercept_stage1 import fit, read_json, replay_one
from score_w01_intercept_stage1 import reference
from score_w01_radial_grid import compare_samples, read_observer
from stage_w01_intercept_cohort import DATA
from stage_w01_intercept_speed import DATA as PILOT, case_id


SPEED = 1.95
GROUPS = {"preload": (0, .055), "approach": (.055, .076),
          "obstacle": (.076, .088), "late": (.088, float("inf"))}


def calibration(dataset, output, cpu, *, fold=SPEED, speeds=(1.9, 2.0)):
    manifest = read_json(dataset / "manifest.json")
    if (any(speed not in manifest["training_speeds_m_s"] for speed in (*speeds, fold))
            or fold in speeds or not min(speeds) < fold < max(speeds)):
        raise ValueError("Motion calibration requires a bracketed, strictly training-only fold")
    case = case_id(fold)
    logs = output / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    models = output / "models"
    frozen = models / "shared_fit.json"
    if frozen.is_file():
        prior = read_json(frozen)
        case_receipt = models / case / "models/fit_receipt.json"
        if (prior.get("schema") != "w01_grid_shared_conditional_gp_v1" or prior.get("grid") != "C64R1"
                or tuple(prior.get("training_speeds_m_s", ())) != tuple(sorted(speeds))
                or prior.get("heldout_speeds_m_s") != [fold] or prior.get("heldout_data_opened") is not False
                or prior["cases"][case]["fit_receipt_sha256"] != native.sha256(case_receipt)):
            raise ValueError(f"Existing fit does not match the requested training fold: {frozen}")
    else:
        fit(logs, dataset, models, "C64R1", speeds, (fold,))
    rollouts = output / "rollouts"
    lane = "direct_intercept"
    if fold == SPEED:
        source = PILOT / "cases" / case / "coarse_r1"
        donor = PILOT.parent / "multicase_speed_01_retry01" / case
        topology = donor / "coarse_raw"
        target = donor / "scoring_halfstep_90ms/target.bin"
    else:
        attempts = raw_attempts(dataset, manifest, case)
        if attempts is None:
            raise ValueError(f"Training fold is missing accepted native attempts: {case}")
        source, topology = attempts["coarse_r1"], attempts["coarse_r2"]
        exact = dataset / "cases" / case / "target_r2_025/w01_target.bin"
        target = output / "training_fold_scoring/target.bin"
        exact_receipt = read_json(exact.with_name("target_audit.json"))
        receipt_path = target.with_name("receipt.json")
        if receipt_path.is_file():
            receipt = read_json(receipt_path)
            if (receipt.get("source_target_sha256") != exact_receipt["sha256"]
                    or receipt.get("target_sha256") != native.sha256(target)):
                raise ValueError(f"Existing scoring target does not match the audited training fold: {target}")
        else:
            receipt = export_scoring_target(exact, topology, target, exact_receipt["sha256"])
            native.write_status(receipt_path, receipt)
    replay_status = rollouts / lane / "status.json"
    if replay_status.is_file():
        previous = read_json(replay_status)
        fit_receipt = models / case / "models/fit_receipt.json"
        if (previous.get("schema") != "w01-c64r1-replay-v1" or previous.get("phase") != "exited"
                or previous.get("fine_target_staged") is not False
                or previous.get("origin") != native.linux(source)
                or previous.get("model_fit_receipt", {}).get("sha256") != native.sha256(fit_receipt)):
            raise ValueError(f"Existing replay does not match the requested training fold: {replay_status}")
    else:
        replay_one(logs, rollouts, "C64R1", R1_ENGINE, source, lane, cpu, models / case / "models")
    size, read_expected = reference(target, topology, .5e-6)
    observed = read_observer(rollouts / lane, "C64R1", .5e-6)
    state = read_json(replay_status)
    squared, clock_error = compare_samples(observed, size, read_expected)

    completed = bool(state["completed_planned_force_cells"]) and len(squared) == 90000
    raw = read_observer(source, "C64R1", .25e-6)
    windows = {}
    phase = ProgressClock(*read_drive_curve(source / "CONTACT_0000.rad")).map(
        np.arange(90000)*1e-6, fold, SPEED)
    groups = {name: (phase >= start) & (phase < stop) for name, (start, stop) in GROUPS.items()}
    base = {name: .5*take.mean() + (.5 if name == "obstacle" else 0.) for name, take in groups.items()}
    empirical = {}
    if completed:
        scale = np.maximum(squared.mean(axis=0), np.finfo(np.float64).tiny)
        for name, take in groups.items():
            section = squared[take]
            if not len(section):
                empirical[name] = 0.
                continue
            windows[name] = dict(position_rms_um=float(np.sqrt(section[:, 0].mean())*1e6),
                                 velocity_rms_m_s=float(np.sqrt(section[:, 1].mean())))
            empirical[name] = float(np.sum(section/scale))
        total = sum(empirical.values())
        weights = {name: .5*(base[name]+empirical[name]/total) for name in GROUPS} if total else base
    else:
        weights = base
    receipt = {
        "schema": "w01-active-motion-training-loo-v1", "training_speeds_m_s": speeds,
        "training_fold_left_out_m_s": fold, "completed_90ms": completed,
        "fold_policy": "One interior training-only fold; published test data excluded.",
        "observer_rows": len(squared), "max_clock_delta_s": clock_error,
        "raw_completed_90ms": raw.metadata["normal_termination"] and raw.metadata["covers_90ms"],
        "group_weights": weights, "prior_group_weights": base, "phase_scores": windows,
        "source_fit_sha256": native.sha256(models / "shared_fit.json"),
        "scoring_target_sha256": native.sha256(target),
        "rollout_receipt": str(rollouts / lane / "status.json"),
    }
    native.write_status(output / "motion_calibration.json", receipt)
    print(json.dumps(receipt, indent=2), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=13)
    args = parser.parse_args()
    calibration(args.dataset_root.resolve(), args.output.resolve(), args.cpu)


if __name__ == "__main__":
    main()
