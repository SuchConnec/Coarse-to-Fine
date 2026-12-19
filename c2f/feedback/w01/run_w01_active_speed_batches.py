"""Release audited W01 training data acquisition in adaptive whole-speed batches."""

from argparse import ArgumentParser
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from stage_w01_intercept_cohort import DATA, DEVELOPMENT, PILOT_TRAIN, TEST, TRAIN
from stage_w01_intercept_speed import case_id


POLL_S = 30
BATCH_SIZE = 4
GROUPS = ("preload", "approach", "obstacle", "late")
SCHEMA = "w01-raw-dispatch-policy-v1"
STARTED = {"dispatching", "starting", "starter", "engine", "archiving", "complete", "legacy_active",
           "interrupted", "failed"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_write(path, data):
    partial = path.with_name(f"{path.name}.{time.time_ns()}.partial")
    partial.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for attempt in range(12):
        try:
            partial.replace(path)
            return
        except PermissionError:
            if attempt == 11:
                raise
            time.sleep(.25)


def policy_path(dataset):
    return dataset / "dispatch_policy.json"


def frozen_manifest(dataset):
    path = dataset / "manifest.json"
    manifest = read(path)
    if (tuple(manifest["training_speeds_m_s"]) != TRAIN
            or tuple(manifest["development_speeds_m_s"]) != DEVELOPMENT
            or tuple(manifest["test_speeds_m_s"]) != TEST):
        raise ValueError("Unexpected W01 speed-acquisition split")
    return manifest, hashlib.sha256(path.read_bytes()).hexdigest()


def initialize(dataset, out):
    out.mkdir(parents=True, exist_ok=True)
    manifest, digest = frozen_manifest(dataset)
    policy = policy_path(dataset)
    if policy.exists():
        raise FileExistsError(policy)
    raw = read(dataset / "raw_campaign_status.json")
    queue = [name for name in manifest["raw_case_order"] if manifest["cases"][name]["role"] == "train"]
    already = {key.split("/")[0] for key, job in raw["jobs"].items()
               if key.endswith("/fine_f2") and job["state"] in STARTED}
    started_test = sorted(already.difference(queue))
    if started_test:
        raise ValueError(f"New final F2 has already been dispatched: {started_test}")
    selected = [name for name in queue if name in already.union(queue[:BATCH_SIZE])]
    config = {
        "schema": SCHEMA, "revision": 1, "manifest_sha256": digest,
        "train_cases": {name: {"allow": True, "priority": rank} for rank, name in enumerate(selected)},
        "release_tests": False, "finished": False,
    }
    evidence = {"stage": "initial_batch", "first_approved_cases": selected,
                "source_raw_launch_id": raw.get("launch_id"), "manifest_sha256": digest}
    atomic_write(out / "revision_001.json", evidence)
    atomic_write(policy, config)
    print(json.dumps(evidence), flush=True)


def matern(left, right, length):
    d = np.sqrt(3.) * np.abs(left[:, None] - right[None, :]) / length
    return (1. + d) * np.exp(-d)


def select_batch(observed, candidates, group_model, count=BATCH_SIZE):
    """Rank-reduce each phase-specific speed covariance after each selected speed."""
    observed, candidates = np.asarray(observed), np.asarray(candidates)
    if (not len(observed) or not len(candidates) or not 1 <= count <= len(candidates)
            or len(set(observed)) != len(observed) or len(set(candidates)) != len(candidates)
            or bool(set(observed) & set(candidates))):
        raise ValueError("Acquisition requires distinct observed and unobserved speed rosters")
    covariances = []
    nugget = 1e-10
    for name in GROUPS:
        length, weight = (float(group_model[name][key]) for key in ("length", "weight"))
        if not math.isfinite(length) or not math.isfinite(weight) or length <= 0 or weight < 0:
            raise ValueError("Invalid phase-specific acquisition calibration")
        base = matern(observed, observed, length) + nugget*np.eye(len(observed))
        cross = matern(observed, candidates, length)
        cov = matern(candidates, candidates, length) - cross.T @ np.linalg.solve(base, cross)
        covariances.append((weight, (cov + cov.T)*.5))
    remaining = list(range(len(candidates)))
    selected = []
    for _ in range(count):
        scores = np.zeros(len(remaining))
        for weight, cov in covariances:
            current = cov[np.ix_(remaining, remaining)]
            scores += weight * np.sum(current**2, axis=0) / (np.maximum(np.diag(current), 0.) + nugget)
        index = remaining.pop(int(np.argmax(scores)))
        selected.append({"speed_m_s": float(candidates[index]), "variance_reduction": float(scores.max())})
        for _, cov in covariances:
            v = cov[:, index].copy()
            cov -= np.outer(v, v) / (max(cov[index, index], 0.) + nugget)
    return selected


def wait_training(data_status, motion_path, required, status_path, revision):
    previous_missing = None
    while True:
        try:
            current = read(data_status)
        except (OSError, ValueError):
            time.sleep(POLL_S)
            continue
        ready = set(current["ready"])
        failed = set(current["failed"]).intersection(required)
        if failed:
            details = {name: current["failed"][name] for name in sorted(failed)}
            raise RuntimeError(f"Authorized training acquisition failed: {details}")
        missing = sorted(set(required).difference(ready))
        try:
            motion = read(motion_path)
        except (OSError, ValueError):
            motion = None
        if not missing and motion is not None:
            return motion
        waiting = (missing, motion is None)
        if waiting != previous_missing:
            atomic_write(status_path, {"phase": "awaiting_batch_evidence", "revision": revision,
                                       "waiting_for_labels": missing, "waiting_for_motion_calibration": motion is None})
            previous_missing = waiting
        time.sleep(POLL_S)


def run(dataset, out, data_status, motion_path):
    from calibrate_w01_speed_kernel import calibrate_dataset
    from run_w01_active_motion_calibration import calibration as measure_motion

    manifest, digest = frozen_manifest(dataset)
    policy = policy_path(dataset)
    status_path = out / "status.json"
    queue = [name for name in manifest["raw_case_order"] if manifest["cases"][name]["role"] == "train"]
    config = read(policy)
    if config["schema"] != SCHEMA or config["manifest_sha256"] != digest or config["finished"]:
        raise ValueError("The active policy does not match the frozen open campaign")
    try:
        while True:
            allowed = config["train_cases"]
            required = set(allowed).union(case_id(speed) for speed in PILOT_TRAIN)
            candidates = sorted(manifest["cases"][name]["speed_m_s"] for name in queue if name not in allowed)
            if not candidates:
                atomic_write(status_path, {"phase": "training_acquisition_released",
                                           "revision": config["revision"], "train_speed_count": len(required),
                                           "final_raw_released": config["release_tests"]})
                return
            motion = wait_training(data_status, motion_path, required, status_path, config["revision"])
            if (motion["schema"] != "w01-active-motion-training-loo-v1"
                    or motion["training_fold_left_out_m_s"] not in TRAIN):
                raise ValueError("The motion calibration is outside the training split")
            observed = tuple(sorted(manifest["cases"][name]["speed_m_s"] for name in required))
            calibration = calibrate_dataset(dataset, observed, excluded_speeds=(*DEVELOPMENT, *TEST))
            revision = config["revision"] + 1
            latest = sorted(allowed, key=lambda name: allowed[name]["priority"])[-BATCH_SIZE:]
            obstacle_errors = dict(zip(observed, calibration["groups"]["obstacle"]["fold_normalized_rms"]))
            fold = max((manifest["cases"][name]["speed_m_s"] for name in latest),
                       key=lambda speed: obstacle_errors[speed])
            fold_root = out / f"motion_revision_{revision:03d}"
            fold_path = fold_root / "motion_calibration.json"
            atomic_write(status_path, {"phase": "checking_training_fold", "revision": revision,
                                       "held_training_speed_m_s": fold, "observable_training_speeds_m_s": observed})
            if not fold_path.is_file():
                measure_motion(dataset, fold_root, 13, fold=fold,
                               speeds=tuple(speed for speed in observed if speed != fold))
            fold_receipts = [motion_path, *sorted(out.glob("motion_revision_*/motion_calibration.json"))]
            valid_motion = [row for row in map(read, fold_receipts) if row["completed_90ms"]]
            motion_weights = ({name: float(np.mean([row["group_weights"][name] for row in valid_motion]))
                              for name in GROUPS} if valid_motion else motion["prior_group_weights"])
            group_model = {name: {
                "length": calibration["groups"][name]["speed_length_m_s"],
                "weight": motion_weights[name]*calibration["groups"][name]["normalized_variance_scale"],
            } for name in GROUPS}
            batch = select_batch(observed, candidates, group_model, min(BATCH_SIZE, len(candidates)))
            changed = dict(allowed)
            for item in batch:
                name = case_id(item["speed_m_s"])
                changed[name] = {"allow": True, "priority": len(changed)}
            complete = all(name in changed for name in queue)
            evidence = {"revision": revision, "observed_training_speeds_m_s": observed,
                        "candidate_training_speeds_m_s": candidates, "selected": batch, "phase_model": group_model,
                        "motion_receipts": [str(path) for path in fold_receipts],
                        "motion_group_weights": motion_weights, "speed_calibration": calibration,
                        "final_raw_released": complete}
            atomic_write(out / f"revision_{revision:03d}.json", evidence)
            config = config | {"train_cases": changed, "revision": revision, "release_tests": complete}
            atomic_write(policy, config)
            print(json.dumps({key: evidence[key] for key in ("revision", "selected", "final_raw_released")}), flush=True)
    except Exception as error:
        atomic_write(status_path, {"phase": "failed", "revision": config["revision"], "error": str(error)})
        raise


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("initialize", "run"))
    parser.add_argument("--dataset-root", type=Path, default=DATA)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--label-status", type=Path)
    parser.add_argument("--motion-receipt", type=Path)
    args = parser.parse_args()
    if args.action == "initialize":
        initialize(args.dataset_root.resolve(), args.output.resolve())
    elif args.label_status is None or args.motion_receipt is None:
        parser.error("run requires the label status and motion calibration receipt")
    else:
        run(args.dataset_root.resolve(), args.output.resolve(), args.label_status.resolve(), args.motion_receipt.resolve())


if __name__ == "__main__":
    main()
