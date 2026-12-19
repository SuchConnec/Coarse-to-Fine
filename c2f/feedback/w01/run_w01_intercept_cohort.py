"""Assemble audited C64R1 training cases as native F2 trajectories arrive."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import time

from compact_w01_donor import is_compact_case, read_compact_donor
from prepare_w01_intercept_targets import build
from prepare_w01_speed_target import export_scoring_target
import run_w01_speed_references as native
from run_w01_intercept_stage1 import (
    HERE, LANES, await_file, fit, read_json, replay_one, run, validate_case,
)
from stage_w01_intercept_cohort import DATA, DEVELOPMENT, TEST, TRAIN
from stage_w01_intercept_speed import DATA as PILOT_DATA, case_id


OUTPUT = HERE / "runs/direct_intercept_speed_cohort_20261125_r02"
R1_ENGINE = HERE / "runs/direct_intercept_speed_stage1_20261125_r01/build_c64r1/engine_w01_feedback"
TRAIN_FILES = ("target_r1_025/w01_target.bin", "target_r1_025/target_audit.json",
               "labels_r1/correction_native.bin", "labels_r1/independent_audit.json",
               "force_bins_r1/avg2us/interval_table.npz", "force_bins_r1/labels.json",
               "coarse_r1/CONTACT_0000.rad", "coarse_r1/geometry.json", "coarse_r1/node_mapping.csv")
LONG_WAIT = 7 * 24 * 3600


def absolute_path(text, base):
    if text.startswith("/mnt/") and len(text) > 6 and text[6] == "/":
        text = text[5].upper() + ":" + text[6:]
    path = Path(text)
    return (path if path.is_absolute() else base / path).resolve()


def raw_attempts(data, manifest, name, meshes=None):
    reused = manifest["reused_sources"].get(name)
    if reused:
        source = Path(reused["source"])
        assets = ("coarse_r1", "coarse_r2", "fine_f2") if meshes is None else meshes
        return {key: source / key for key in assets}
    resolved = {}
    for key, member in manifest["cases"][name]["decks"].items():
        if meshes is not None and key not in meshes:
            continue
        deck = absolute_path(member["path"], data)
        receipt = deck / "raw_status.json"
        try:
            status = read_json(receipt)
        except (OSError, ValueError):
            return None
        if status.get("state") == "failed":
            raise RuntimeError(f"Native data stage failed for {name}/{key}: {status.get('error', receipt)}")
        name_of_attempt = status.get("accepted_path")
        if not name_of_attempt:
            return None
        attempt = absolute_path(name_of_attempt, deck)
        if not attempt.is_relative_to(deck):
            raise ValueError(f"Unexpected accepted raw directory: {attempt}")
        if (attempt / "exit_code.txt").read_text(encoding="ascii").strip() != "0":
            raise ValueError(f"Accepted W01 attempt has an unsuccessful exit: {attempt}")
        resolved[key] = attempt
    return resolved


def link_artifact(source, target):
    if target.exists():
        if not os.path.samefile(source, target) and native.sha256(source) != native.sha256(target):
            raise ValueError(f"A staged artifact differs from its source: {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        partial = target.with_name(target.name + ".partial")
        with source.open("rb") as incoming, partial.open("xb") as outgoing:
            shutil.copyfileobj(incoming, outgoing, length=8 << 20)
        if native.sha256(source) != native.sha256(partial):
            raise ValueError(f"Copy did not match archived source: {target}")
        partial.rename(target)


def make_training_case(data, manifest, name, speed, raw_paths, logs, cpu):
    case = data / "cases" / name
    if is_compact_case(case):
        donor = read_compact_donor(case, speed)
        if donor.provenance["native_label_cells"] < round(manifest["label_end_s"] / native.DT):
            raise ValueError(f"Compact training case has insufficient native coverage: {case}")
        return case / "compact_r1/manifest.json"
    reused = manifest["reused_sources"].get(name)
    if reused:
        source = Path(reused["source"])
        for asset in TRAIN_FILES:
            link_artifact(source / asset, case / asset)
        return case / "force_bins_r1/labels.json"

    fine, r2, r1 = (raw_paths[key] for key in ("fine_f2", "coarse_r2", "coarse_r1"))
    link_artifact(r1 / "node_mapping.csv", case / "coarse_r1/node_mapping.csv")
    r2_target, _ = build(case, speed, label_end=manifest["label_end_s"], coarse=r2, fine=fine)
    r1_target = case / "target_r1_025"
    probe, labels, bins = (case / folder for folder in ("probe_r1", "labels_r1", "force_bins_r1"))
    run(logs, f"{name}-project", "w01_radial_inverse.py", "project",
        "--source-target", r2_target, "--source-coarse", r2, "--coarse", r1,
        "--out", r1_target, "--end-s", manifest["label_end_s"])
    run(logs, f"{name}-probe", "run_w01_intercept_probe.py", "--source", r1,
        "--target", r1_target / "w01_target.bin", "--output", probe, "--cpu", cpu, wsl=True)
    run(logs, f"{name}-labels", "w01_radial_inverse.py", "labels", "--probe", probe,
        "--target", r1_target / "w01_target.bin", "--out", labels)
    run(logs, f"{name}-bins", "w01_radial_inverse.py", "bins",
        "--coarse", r1, "--labels", labels / "correction_native.bin", "--out", bins)
    return bins / "labels.json"


def new_test_score(data, manifest, models, stage, logs, speed, cpu):
    name = case_id(speed)
    raw_paths = await_file(data / "manifest.json", lambda _: raw_attempts(data, manifest, name), bool,
                           timeout_s=LONG_WAIT)
    fine, r2, r1 = (raw_paths[key] for key in ("fine_f2", "coarse_r2", "coarse_r1"))
    case = data / "cases" / name
    exact, digest = build(case, speed, label_end=manifest["label_end_s"], coarse=r2, fine=fine)
    target = case / "scoring_halfstep_90ms/target.bin"
    receipt = export_scoring_target(exact, r2, target, digest)
    receipt["frozen_fit_sha256"] = native.sha256(models / "shared_fit.json")
    native.write_status(target.with_name("receipt.json"), receipt)
    output = stage / name
    for lane in LANES:
        replay_one(logs, output, "C64R1", R1_ENGINE, r1, lane, cpu, models / name / "models")
    run(logs, f"{name}-score", "score_w01_intercept_stage1.py", "--grid", "C64R1", "--source", r1,
        "--target-root", r2, "--target", target, "--rollouts", output, "--output", output / "score.json")


def run_cohort(data, output, cpu_slots):
    manifest = read_json(data / "manifest.json")
    if (manifest["schema"] != "w01-intercept-speed-cohort-v2"
            or tuple(manifest["training_speeds_m_s"]) != TRAIN
            or tuple(manifest["test_speeds_m_s"]) != TEST):
        raise ValueError("The frozen W01 cohort differs from the staged evaluation split")
    logs = output / "logs"
    logs.mkdir(parents=True, exist_ok=False)
    stages = {"schema": "w01-intercept-cohort-status-v1", "data": str(data),
              "phase": "waiting_for_raw", "ready": {}, "failed": {}}
    status = output / "status.json"

    def publish():
        partial = status.with_suffix(".partial")
        partial.write_text(json.dumps(stages, indent=2) + "\n", encoding="utf-8")
        partial.replace(status)

    ordered = [case_id(speed) for speed in (1.90, 1.95, 2.00, 1.85, 2.05)]
    ordered.extend(name for name in manifest["raw_case_order"] if manifest["cases"][name]["role"] == "train")
    idle_cpus = list(cpu_slots)
    completed = stages["ready"]
    failed = stages["failed"]
    active = {}
    deadline = time.monotonic() + LONG_WAIT
    publish()
    try:
        with ThreadPoolExecutor(max_workers=len(cpu_slots)) as executor:
            while len(completed) + len(failed) < len(TRAIN):
                changed = False
                for name, (future, cpu) in list(active.items()):
                    if future.done():
                        idle_cpus.append(cpu)
                        del active[name]
                        try:
                            completed[name] = str(future.result())
                        except Exception as error:
                            failed[name] = str(error)
                        changed = True
                for name in ordered:
                    if not idle_cpus:
                        break
                    if name in completed or name in failed or name in active:
                        continue
                    reused = manifest["reused_sources"].get(name)
                    if reused and not (Path(reused["source"]) / "force_bins_r1/labels.json").is_file():
                        continue
                    try:
                        paths = raw_attempts(data, manifest, name)
                    except RuntimeError as error:
                        failed[name] = str(error)
                        changed = True
                        continue
                    if paths is None:
                        continue
                    cpu = idle_cpus.pop(0)
                    job = executor.submit(make_training_case, data, manifest, name,
                                          manifest["cases"][name]["speed_m_s"], paths, logs, cpu)
                    active[name] = job, cpu
                    changed = True
                if changed:
                    stages["active"] = sorted(active)
                    publish()
                if time.monotonic() > deadline:
                    raise TimeoutError("Cohort raw data waiting window expired")
                if len(completed) + len(failed) < len(TRAIN):
                    time.sleep(15)
        if failed:
            raise RuntimeError(f"Training cases require intervention: {sorted(failed)}")
        stages.update(phase="fitting")
        publish()
        models = output / "models"
        fit(logs, data, models, "C64R1", TRAIN, (*DEVELOPMENT, *TEST))
        stages.update(phase="validating", frozen_fit=str(models / "shared_fit.json"))
        publish()
        stage = output / "rollouts"
        validate_cpu = cpu_slots[0]
        for speed in DEVELOPMENT:
            validate_case(logs, data, stage, models, "C64R1", R1_ENGINE, speed, validate_cpu)
        for speed in TEST:
            new_test_score(data, manifest, models, stage, logs, speed, validate_cpu)
        stages.update(phase="complete")
    except Exception as error:
        stages.update(phase="failed", error=str(error))
        raise
    finally:
        publish()


def repair_pilot_scoring(output):
    bridge = HERE / "runs/direct_intercept_speed_stage1_20261125_r01/r1_method_bridge"
    frozen = bridge / "expanded_models/shared_fit.json"
    await_file(frozen, read_json, timeout_s=LONG_WAIT)
    logs = output / "pilot_scoring_repair"
    logs.mkdir(parents=True, exist_ok=False)
    with ThreadPoolExecutor(max_workers=2) as executor:
        jobs = []
        for speed in (1.875, 2.025):
            name = case_id(speed)
            if (PILOT_DATA / "cases" / name / "scoring_halfstep_90ms/receipt.json").is_file():
                continue
            jobs.append(executor.submit(run, logs, name, "prepare_w01_intercept_targets.py",
                                        "--data", PILOT_DATA, "--case", name, "--frozen-fit", frozen))
        for job in jobs:
            job.result()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--probe-cpus", nargs="+", type=int, default=[9, 11])
    parser.add_argument("--repair-pilot-scoring", action="store_true",
                        help="Provide the stopped pilot queue with its frozen test scoring targets")
    args = parser.parse_args()
    if not args.probe_cpus or len(set(args.probe_cpus)) != len(args.probe_cpus):
        parser.error("Specify distinct probe CPU IDs")
    if args.repair_pilot_scoring:
        repair_pilot_scoring(args.output.resolve())
    else:
        run_cohort(args.data.resolve(), args.output.resolve(), tuple(args.probe_cpus))


if __name__ == "__main__":
    main()
