"""Fill the frozen W01 wide-speed split with penetration recorded for diagnosis."""

from argparse import ArgumentParser
from importlib import reload
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time
import traceback

from compact_w01_donor import compact_case_dir, export_donor
from fit_w01_grid_conditional_force_gp import speed_case
from prepare_w01_intercept_targets import audit_fine_window
from run_reference_feedback import sha256
from run_w01_active_speed_batches import atomic_write
from run_w01_extended_speed import read, run_raw, timestamp
from run_w01_intercept_cohort import absolute_path, link_artifact, raw_attempts
from run_w01_intercept_stage1 import run
from run_w01_low_speed_recovery import (
    DATA as LOW_RECOVERY, HIGH_SPEEDS, HERE, SOURCE, SPEEDS as LOW_SPEEDS,
    WIDE_DATA, WIDE_PROBE_BUILD, accepted_source,
)
from run_w01_raw_campaign import R1_RAW_MESHES
from run_w01_speed_holdout_references import exclusive_case
from stage_w01_extended_speed import refresh_compact_catalog
from w01_gp_training_common import open_common, refresh_common
from w01_radial_inverse import bin_labels, generate_labels


RAW_BUILD = HERE / "runs/w01_raw_no_depth_cutoff_20261204_r01"
PROBE = WIDE_PROBE_BUILD / "engine_w01_probe_native_v02"
COMPACT = WIDE_DATA.with_name(WIDE_DATA.name + "_compact")
GIB = 1 << 30
FIRST = (2.20, 2.40, 2.60)
SCHEMA = "w01-wide-no-depth-cutoff-followup-v1"


def reuse_pilot(origin, speed, *, copy):
    name = speed_case(speed)
    old = read(origin / "recovery_status.json")["outcomes"][name]
    replay = read(Path(old["replay"]) / "receipt.json")
    source = Path(old["compact_manifest"]).parent
    dest = compact_case_dir(COMPACT, speed)
    ready_sha = old["compact_manifest_sha256"]
    if (old["state"] != "closed_loop_checked" or replay["speed_m_s"] != speed
            or not replay["completed_planned_force_cells"] or sha256(source / "manifest.json") != ready_sha):
        raise ValueError(f"Pilot closure and labels do not match at {speed:g} m/s")
    if source.resolve() != dest.resolve() and not copy:
        raise ValueError(f"Pilot is not in the combined library: {source}")
    if not dest.exists():
        open_common(source.parent.parent.parent, speed, role="train")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".pilot-donor-", dir=dest.parent) as directory:
            staging = Path(directory) / "compact_r1"
            shutil.copytree(source, staging, copy_function=os.link)
            staging.rename(dest)
    if sha256(dest / "manifest.json") != ready_sha:
        raise ValueError(f"Reused pilot content in the combined catalog differs: {dest}")
    common = refresh_common(COMPACT, speed) if copy else open_common(COMPACT, speed, role="train").manifest_path
    return dict(state="accepted_training", speed_m_s=speed, compact_manifest=str(dest / "manifest.json"),
                compact_manifest_sha256=ready_sha, common_manifest=str(common), reused_pilot=True,
                closure_required=True, closure_receipt=str(Path(old["replay"]) / "receipt.json"))


def raw_order(training, seeds):
    pending = set(training) - set(seeds)
    return [*FIRST, *sorted(s for s in pending if s > 2.16 and s not in FIRST),
            *sorted((s for s in pending if s <= 2.16), reverse=True)]


def verified_build(build, key):
    path = build / "build_receipt.json"
    if not path.is_file():
        return False
    receipt = read(path)
    if (receipt.get("schema") != key or receipt.get("contact_depth_cutoff_enabled") is not False
            or receipt.get("contact_guard_m") is not None):
        raise ValueError(f"Expected the isolated penetration-measurement build: {path}")
    return True


def train(speed, args, data, publish, launch):
    name = speed_case(speed)
    case = data / "cases" / name
    source, _ = accepted_source(speed)
    target = case / "target_r1_025/w01_target.bin"
    labels = case / "labels_r1/correction_native.bin"
    bins = case / "force_bins_r1"
    prepared = case / "prepared_target.json"
    if not prepared.is_file():
        if case.exists():
            case.rename(case.with_name(f"{name}_interrupted_{time.time_ns()}"))
        publish("preparing_target", speed_m_s=speed)
        launch(name, "target", "prepare_w01_archived_projection_recovery.py",
               "--speed", speed, "--output", case, "--fresh")
    target_receipt = read(prepared)
    if (not target_receipt["passed"] or target_receipt["speed_m_s"] != speed
            or target_receipt["depth_magnitude_enforced"] is not False):
        raise ValueError(f"Prepared target does not belong to this follow-up: {prepared}")
    if not (labels.parent / "independent_audit.json").is_file():
        attempts = case / "probe_r1_attempts"
        attempts.mkdir(exist_ok=True)
        verified = read(PROBE.parent / "build_receipt.json")
        probe = None
        for folder in sorted(attempts.iterdir(), reverse=True):
            if (folder / "status.json").is_file():
                receipt = read(folder / "status.json")
                if (receipt["phase"] == "complete"
                        and receipt["input_sha256"]["w01_target_native.bin"] == target_receipt["target_sha256"]
                        and receipt["experimental_engine"]["sha256"] == verified["engine_sha256"]):
                    probe = folder
                    break
        if probe is None:
            probe = attempts / str(time.time_ns())
            publish("capturing_inverse_probe", speed_m_s=speed, probe_attempt=str(probe))
            launch(name, "probe", "run_w01_intercept_probe.py", "--source", source, "--target", target,
                   "--output", probe, "--cpu", args.probe_cpu, "--engine", PROBE, wsl=True)
        publish("auditing_force_labels", speed_m_s=speed)
        if labels.parent.exists():
            labels.parent.rename(labels.parent.with_name(f"labels_interrupted_{time.time_ns()}"))
        generate_labels(probe, target, labels.parent, source_coarse=source)
    audit = read(labels.parent / "independent_audit.json")
    if not audit["passed"] or not all(audit["checks"].values()):
        raise ValueError(f"Independent inverse audit failed for {speed:g} m/s")
    if not (bins / "labels.json").is_file():
        if bins.exists():
            bins.rename(bins.with_name(f"bins_interrupted_{time.time_ns()}"))
        bin_labels(source, labels, bins)
    for member in ("CONTACT_0000.rad", "geometry.json", "node_mapping.csv"):
        link_artifact(source / member, case / "coarse_r1" / member)
    publish("publishing_compact_training", speed_m_s=speed)
    compact = export_donor(data, COMPACT, speed)
    common = refresh_common(COMPACT, speed)
    refresh_compact_catalog(COMPACT)
    return dict(state="accepted_training", speed_m_s=speed, compact_manifest=str(compact),
                compact_manifest_sha256=sha256(compact), native_raw_root=str(SOURCE),
                common_manifest=str(common), closure_required=False, reused_pilot=False,
                projected_depth_bound_m=target_receipt["projected_depth_bound_m"])


def followup(args):
    data = WIDE_DATA.resolve()
    status = data / "wide_followup_status.json"
    logs = data / "logs"
    manifest_path = SOURCE / "manifest.json"
    manifest = read(manifest_path)
    training = manifest["candidate_training_speeds_m_s"]
    holdout = manifest["test_speeds_m_s"]
    order = raw_order(training, (*LOW_SPEEDS, *HIGH_SPEEDS))
    if sorted((*order, *LOW_SPEEDS, *HIGH_SPEEDS)) != training or set(training) & set(holdout):
        raise ValueError("The follow-up split differs from the frozen 27-speed manifest")
    manifest_sha = sha256(manifest_path)
    prior = read(status) if status.is_file() else {}
    if prior and (prior["schema"] != SCHEMA or prior["manifest_sha256"] != manifest_sha):
        raise ValueError(f"Existing follow-up does not match its staged manifest: {status}")
    outcomes = prior.get("outcomes", {})

    def publish(phase, **fields):
        accepted = sorted(row["speed_m_s"] for row in outcomes.values() if row["state"] == "accepted_training")
        atomic_write(status, dict(schema=SCHEMA, phase=phase, updated_utc=timestamp(), pid=os.getpid(),
                                   dataset=str(data), native_raw_root=str(SOURCE),
                                   compact_training_root=str(COMPACT), manifest_sha256=manifest_sha,
                                   contact_depth_cutoff_enabled=False, training_order_m_s=order,
                                   holdout_speeds_m_s=holdout, accepted_training_speeds_m_s=accepted,
                                   outcomes=outcomes, **fields))
        print(f"{timestamp()} {phase} {json.dumps(fields)}", flush=True)

    def launch(key, phase, script, *values, wsl=False):
        run(logs, f"followup-{key}-{phase}-{time.time_ns()}", script, *values, wsl=wsl)

    def start_raw(speed):
        name = speed_case(speed)
        horizon = manifest["cases"][name]["native_end_s"]
        free = shutil.disk_usage(data).free
        needed = (30 + 245 * horizon) * GIB
        if free < needed:
            raise OSError(f"F: has {free/GIB:.1f} GiB free. The next case needs approximately {needed/GIB:.1f} GiB headroom.")
        def raw_status(phase, **fields):
            publish(phase, speed_m_s=speed, **fields)
        raw_skips = run_raw(SOURCE, manifest, [speed], f"followup-{name}", raw_status, raw_cpus=args.raw_cpus,
                            max_f2=1, max_coarse=1, engine_build=args.raw_engine_build)
        if raw_skips:
            raise ValueError(f"An unexpected contact cutoff was reported by the isolated raw Engine: {raw_skips}")

    try:
        publish("reusing_pilot_labels")
        for origin, speeds, copy in ((LOW_RECOVERY, LOW_SPEEDS, True), (WIDE_DATA, HIGH_SPEEDS, False)):
            for speed in speeds:
                outcomes[speed_case(speed)] = reuse_pilot(origin, speed, copy=copy)
        refresh_compact_catalog(COMPACT)
        publish("waiting_for_raw_engine", speed_m_s=order[0])
        deadline = time.monotonic() + 3600
        while not verified_build(args.raw_engine_build, "w01-isolated-raw-depth-measurement-build-v1"):
            if time.monotonic() >= deadline:
                raise FileNotFoundError(f"No isolated raw Engine build receipt in {args.raw_engine_build}")
            time.sleep(15)
        if not verified_build(PROBE.parent, "w01-isolated-probe-depth-measurement-build-v1"):
            raise FileNotFoundError(f"Measurement-only inverse probe build not published: {PROBE}")

        from retain_w01_wide_followup import retain_completed_training_case

        for speed in order:
            name = speed_case(speed)
            if outcomes.get(name, {}).get("state") != "accepted_training":
                start_raw(speed)
                outcomes[name] = train(speed, args, data, publish, launch)
                publish("training_case_accepted", speed_m_s=speed)
            if "retention" not in outcomes[name]:
                outcome = retain_completed_training_case(SOURCE, data, COMPACT, name)
                outcomes[name]["retention"] = outcome
                publish("training_case_archived", speed_m_s=speed)

        for speed in holdout:
            name = speed_case(speed)
            if outcomes.get(name, {}).get("state") == "holdout_evidence_ready":
                continue
            start_raw(speed)
            publish("auditing_holdout_raw_sources", speed_m_s=speed)
            paths = raw_attempts(SOURCE, manifest, name, meshes=R1_RAW_MESHES)
            label_end = manifest["cases"][name]["label_end_s"]
            receipt = data / "holdout_audits" / f"{name}.json"
            receipt.parent.mkdir(exist_ok=True)
            audit_fine_window(paths["fine_f2"], speed, 0.050, label_end, receipt)
            outcomes[name] = dict(state="holdout_evidence_ready", speed_m_s=speed,
                                  paths={key: str(path) for key, path in paths.items()},
                                  audit=str(receipt), audit_sha256=sha256(receipt))
            publish("holdout_case_archived", speed_m_s=speed)
        publish("complete")
    except Exception:
        publish("failed", error=traceback.format_exc())
        raise
    try:
        import retain_w01_wide_followup

        retention = reload(retain_w01_wide_followup).retain_finished_training_evaluation(SOURCE, data, COMPACT)
        publish("complete", final_evaluation_retention=retention)
    except Exception:
        publish("complete", final_evaluation_retention_error=traceback.format_exc())
        raise


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--raw-engine-build", type=Path, default=RAW_BUILD)
    parser.add_argument("--raw-cpus", default="0,6,8")
    parser.add_argument("--probe-cpu", type=int, default=2)
    args = parser.parse_args()
    if os.name != "nt":
        parser.error("Run this supervisor with Windows Python")
    with exclusive_case(WIDE_DATA / ".recovery_supervisor.lock"), exclusive_case(WIDE_DATA / ".wide_followup.lock"):
        followup(args)


if __name__ == "__main__":
    main()
