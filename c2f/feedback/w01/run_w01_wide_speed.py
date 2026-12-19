"""Supervise spatially matched W01 raw runs and compact label publication."""

from argparse import ArgumentParser
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

from run_w01_active_speed_batches import atomic_write
from run_w01_extended_speed import read, run_raw, timestamp
from run_reference_feedback import sha256
from fit_w01_grid_conditional_force_gp import speed_case
from stage_w01_wide_speed import DATA, stage


REPRESENTATIVES = (0.5, 1.0, 1.7, 2.16, 2.5, 3.0)
TERMINAL = {"complete", "complete_with_skips", "stopped_after_pilot"}
GIB = 1 << 30


@contextmanager
def campaign_lock(data):
    import msvcrt

    with (data / ".wide_supervisor.lock").open("a+b") as stream:
        if not stream.tell():
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def accepted(outcomes, speed):
    return outcomes.get(speed_case(speed), {}).get("state") == "accepted_training"


def selected_range(outcomes):
    lower = 1.7
    if accepted(outcomes, 1.0):
        lower = 0.5 if accepted(outcomes, 0.5) else 1.0
    upper = 2.16
    if accepted(outcomes, 2.2) and accepted(outcomes, 2.3):
        upper = 2.3
        if accepted(outcomes, 2.5):
            upper = 3.0 if accepted(outcomes, 3.0) else 2.5
    return lower, upper


def split_receipt(data, manifest, compact):
    holdout = manifest["test_speeds_m_s"]
    roles = {"training_candidates_m_s": manifest["candidate_training_speeds_m_s"],
             "holdout_speeds_m_s": holdout, "pilot_speeds_m_s": manifest["pilot_speeds_m_s"],
             "manifest": str(data / "manifest.json"), "manifest_sha256": sha256(data / "manifest.json")}
    path = compact / "splits.json"
    value = {"schema": "w01-c64r1-experiment-splits-v1", "cohorts": {data.name: roles}}
    if path.is_file():
        if read(path) != value:
            raise ValueError(f"The saved wide-speed split differs from the manifest: {path}")
    else:
        atomic_write(path, value)


def run_campaign(data, args):
    from extended_speed_pipeline import ProjectionSkip, exact_target, label_case, source_paths
    from w01_raw_native_state import publish_policy

    status_path = data / "wide_status.json"
    previous = read(status_path) if status_path.is_file() else {}
    if previous.get("phase") in TERMINAL:
        return previous
    outcomes = previous.get("outcomes", {})
    manifest_file = data / "manifest.json"
    manifest = read(manifest_file)
    compact = data / "compact_training"
    (data / "logs").mkdir(exist_ok=True)

    def publish(phase, **fields):
        result = dict(schema="w01-wide-speed-supervisor-v1", phase=phase, pid=os.getpid(),
                      updated_utc=timestamp(), dataset=str(data), compact_training_root=str(compact),
                      manifest_sha256=sha256(manifest_file),
                      evaluation_retention="holdout, pilot, and representative evaluation trajectories",
                      native_retention="representative accepted training speeds",
                      representative_speeds_m_s=REPRESENTATIVES, outcomes=outcomes, **fields)
        atomic_write(status_path, result)
        print(f"{result['updated_utc']} {phase} {json.dumps(fields)}", flush=True)
        return result

    try:
        publish("staged")
        if manifest["schema"] != "w01-wide-speed-cohort-v1" or Path(manifest["data_root"]).resolve() != data:
            raise ValueError("The staged manifest belongs to a different campaign")
        if tuple(manifest["representative_native_speeds_m_s"]) != REPRESENTATIVES or publish_policy(data) is None:
            raise ValueError("The staged campaign does not have the declared representative native state policy")
        compact.mkdir(exist_ok=True)
        split_receipt(data, manifest, compact)
        train = manifest["candidate_training_speeds_m_s"]
        holdout = manifest["test_speeds_m_s"]
        shared = dict(manifest, compact_training_root=str(compact),
                      inherited_reserved_speeds_m_s=[], expansion_test_speeds_m_s=holdout)

        def batch(name, speeds):
            pending = [s for s in speeds if speed_case(s) not in outcomes]
            if not pending:
                return
            free = shutil.disk_usage(data).free
            horizon = sum(manifest["cases"][speed_case(s)]["label_end_s"] for s in pending)
            need = int((60 + 235 * horizon) * GIB)
            if free < need:
                raise OSError(f"F: has {free / GIB:.1f} GiB free; batch {name} needs {need / GIB:.1f} GiB "
                              "including room for projection, native probes, and output archives")
            publish("dispatching", batch=name, speeds_m_s=pending)
            raw_skips = run_raw(data, manifest, pending, name, publish, raw_cpus=args.raw_cpus,
                                max_f2=args.max_f2, max_coarse=args.max_coarse)
            for speed in pending:
                key = speed_case(speed)
                entry = manifest["cases"][key]
                horizon = entry["label_end_s"]
                role = entry["role"]
                evidence = raw_skips.get(key)
                if evidence:
                    outcome = dict(state="raw_guard_rejected", evidence=evidence)
                else:
                    publish("publishing_labels" if role == "train" else "audit_holdout",
                            batch=name, speed_m_s=speed, label_end_s=horizon)
                    try:
                        if role == "train":
                            receipt = label_case(data, dict(shared, label_end_s=horizon),
                                                 key, data / "logs", args.probe_cpu)
                            outcome = dict(state="accepted_training", compact_alias=str(receipt),
                                           compact_manifest_sha256=sha256(receipt))
                        else:
                            target, audit = exact_target(data / "cases" / key, speed, horizon,
                                                         source_paths(data, shared, key))
                            outcome = dict(state="holdout_evidence_ready", target=str(target),
                                           target_sha256=audit["sha256"])
                    except ProjectionSkip as rejected:
                        outcome = dict(state="projection_rejected", evidence=rejected.evidence)
                outcomes[key] = dict(speed_m_s=speed, role=role, label_end_s=horizon, **outcome)
                publish("case_finished", batch=name, speed_m_s=speed, result=outcome["state"])

        batch("pilot_low", (0.5, 1.0))
        batch("pilot_high", (2.3, 2.5, 3.0))
        if accepted(outcomes, 2.3):
            batch("high_bridge", (2.2,))
        lower, upper = selected_range(outcomes)
        if (lower, upper) == (1.7, 2.16):
            return publish("stopped_after_pilot", prospective_range_m_s=[lower, upper],
                           reason="pilot_labels_did_not_support_contiguous_extension")

        chosen = [speed for speed in train if lower <= speed <= upper]
        for start in range(0, len(chosen), 3):
            batch(f"training_{start // 3 + 1:02d}", chosen[start:start+3])
        for speed in holdout:
            # Block a held-out replay interval when an intervening training
            # point could not produce a compatible target.
            bracket = [s for s in chosen if s < speed], [s for s in chosen if s > speed]
            if all(bracket) and accepted(outcomes, max(bracket[0])) and accepted(outcomes, min(bracket[1])):
                batch(f"holdout_{speed_case(speed)}", (speed,))
        missing = [speed for speed in chosen if not accepted(outcomes, speed)]
        actual = sorted(row["speed_m_s"] for row in outcomes.values() if row["state"] == "accepted_training")
        return publish("complete_with_skips" if missing or (lower, upper) != (0.5, 3.0) else "complete",
                       prospective_range_m_s=[lower, upper], accepted_training_speeds_m_s=actual,
                       missing_training_speeds_m_s=missing)
    except Exception:
        publish("failed", error=traceback.format_exc())
        raise


def apply_retention(data):
    helper = Path(__file__).with_name("retain_w01_wide_speed.py")
    reports = data / "retention"
    reports.mkdir(exist_ok=True)
    plan = reports / "retention_plan.json"
    receipt = reports / "retention_receipt.json"
    if receipt.is_file():
        if read(receipt)["phase"] != "complete":
            raise RuntimeError(f"Review the interrupted retention receipt before retrying: {receipt}")
        return
    common = [sys.executable, "-B", "-u", str(helper), "--campaign", str(data),
              "--compact-root", str(data / "compact_training")]
    if not plan.is_file():
        subprocess.run(common + ["--report", str(plan), *(
            part for speed in REPRESENTATIVES for part in ("--representative-speed", str(speed)))], check=True)
    subprocess.run(common + ["--apply-plan", str(plan), "--report", str(receipt)], check=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--raw-cpus", default="0,6,8")
    parser.add_argument("--max-f2", type=int, default=1)
    parser.add_argument("--max-coarse", type=int, default=1)
    parser.add_argument("--probe-cpu", type=int, default=2)
    parser.add_argument("--retain", action="store_true", help="Apply the declared partial retention after a terminal run")
    args = parser.parse_args()
    data = args.data.resolve()
    if os.name != "nt" or data != DATA.resolve():
        parser.error("Launch on Windows in the dedicated W01 wide-speed F: campaign")
    data.mkdir(parents=True, exist_ok=True)
    if not (data / "manifest.json").is_file():
        stage(data)
    with campaign_lock(data):
        state = run_campaign(data, args)
    if args.retain and state["phase"] in TERMINAL:
        apply_retention(data)


if __name__ == "__main__":
    main()
