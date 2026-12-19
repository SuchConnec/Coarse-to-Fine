"""Recover archived W01 labels and run isolated same-condition closure checks."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import time
import traceback

from run_reference_feedback import sha256
from run_w01_active_speed_batches import atomic_write
from run_w01_extended_speed import read, timestamp
from run_w01_intercept_cohort import absolute_path, link_artifact
from run_w01_intercept_stage1 import run
from run_w01_speed_holdout_references import exclusive_case
from fit_w01_grid_conditional_force_gp import speed_case
from w01_radial_inverse import bin_labels, generate_labels


HERE = Path(__file__).resolve().parent
W01 = Path("F:/Coarse-to-Fine/W01-C2F")
SOURCE = W01 / "c64r1_wide_speed_20261202_r01"
DATA = W01 / "c64r1_wide_low_depth165_20261203_r01"
COMPACT = DATA.with_name(DATA.name + "_compact")
PROBE_BUILD = HERE / "runs/w01_probe_cap_165_20261203_r01"
CLOSURE_BUILD = HERE / "runs/w01_long_oracle_pd_cap165_20261203_r01"
SPEEDS = (1.0, 0.5)
WIDE_DATA = W01 / "c64r1_wide_no_depth_cutoff_20261204_r01"
WIDE_PROBE_BUILD = HERE / "runs/w01_probe_no_depth_cutoff_20261204_r01"
WIDE_CLOSURE_BUILD = HERE / "runs/w01_long_oracle_pd_no_depth_cutoff_20261204_r01"
HIGH_SPEEDS = (2.3, 2.5, 3.0)


def accepted_source(speed):
    case = SOURCE / "cases" / speed_case(speed)
    coarse = case / "coarse_r1"
    state = read(coarse / "raw_status.json")
    source = absolute_path(state["accepted_path"], coarse)
    if (state["state"] != "complete" or state["speed_m_s"] != speed
            or not state["clock"]["normal_termination"] or not source.is_relative_to(coarse.resolve())):
        raise ValueError(f"Raw C64R1 is not an accepted source for {speed:g} m/s")
    return source, read(SOURCE / "manifest.json")["cases"][case.name]


def recovery(data, probe, closure, cpu, *, no_depth_cutoff=False):
    from compact_w01_donor import export_donor
    from stage_w01_extended_speed import refresh_compact_catalog
    from w01_gp_training_common import refresh_common

    speeds = HIGH_SPEEDS if no_depth_cutoff else SPEEDS
    target_script = ("prepare_w01_archived_projection_recovery.py" if no_depth_cutoff
                     else "prepare_w01_low_speed_recovery.py")
    scheme = "w01-wide-no-depth-cutoff-recovery-v1" if no_depth_cutoff else "w01-low-speed-165-recovery-v1"
    compact = data.with_name(data.name + "_compact")
    logs = data / "logs"
    logs.mkdir(exist_ok=True)
    status_path = data / "recovery_status.json"
    previous = read(status_path) if status_path.is_file() else {}
    if previous and previous["schema"] != scheme:
        raise ValueError(f"Different experiment owns the recovery receipt: {status_path}")
    outcomes = previous.get("outcomes", {})

    def publish(phase, **fields):
        status = dict(schema=scheme, phase=phase, pid=os.getpid(), updated_utc=timestamp(),
                      contact_depth_cutoff_enabled=not no_depth_cutoff,
                      experimental_guard_um=None if no_depth_cutoff else 165.0, standard_guard_um=160.0,
                      speeds_m_s=speeds, origin=str(SOURCE), root=str(data), compact_root=str(compact),
                      probe_engine=str(probe), closure_engine=str(closure), outcomes=outcomes, **fields)
        atomic_write(status_path, status)
        print(f"{status['updated_utc']} {phase} {json.dumps(fields)}", flush=True)

    def launch(key, phase, script, *arguments, wsl=False):
        run(logs, f"{key}-{phase}-{time.time_ns()}", script, *arguments, wsl=wsl)

    def await_engine(engine, phase, speed):
        receipt = engine.parent / "build_receipt.json"
        if not (engine.is_file() and receipt.is_file()):
            publish(phase, speed_m_s=speed)
            deadline = time.monotonic() + 3600
            while not (engine.is_file() and receipt.is_file()):
                if time.monotonic() >= deadline:
                    raise FileNotFoundError(f"Isolated Engine or build receipt did not arrive: {engine}")
                time.sleep(20)
        if no_depth_cutoff:
            contract = read(receipt)
            if contract.get("contact_depth_cutoff_enabled") is not False or contract.get("contact_guard_m") is not None:
                raise ValueError(f"Expected a verified measurement-only contact Engine: {receipt}")

    for speed in speeds:
        key = speed_case(speed)
        case = data / "cases" / key
        outcome = outcomes.setdefault(key, {"speed_m_s": speed})
        if outcome.get("state") == "closed_loop_checked":
            continue
        source, plan = accepted_source(speed)
        target = case / "target_r1_025/w01_target.bin"
        labels = case / "labels_r1/correction_native.bin"
        bins = case / "force_bins_r1"
        try:
            if not (case / "prepared_target.json").is_file():
                if case.exists():
                    case.rename(case.with_name(f"{key}_interrupted_{time.time_ns()}"))
                publish("preparing_from_archived_trajectory", speed_m_s=speed)
                launch(key, "target", target_script, "--speed", speed, "--output", case)
            if not (labels.parent / "independent_audit.json").is_file():
                attempts = case / "probe_r1_attempts"
                attempts.mkdir(exist_ok=True)
                finished = [p for p in sorted(attempts.iterdir(), reverse=True)
                            if (p / "status.json").is_file()
                            and read(p / "status.json")["phase"] == "complete"]
                if finished:
                    probe_output = finished[0]
                else:
                    await_engine(probe, "waiting_for_isolated_probe_engine", speed)
                    probe_output = attempts / str(time.time_ns())
                    publish("capturing_native_inverse_probe", speed_m_s=speed, probe_attempt=str(probe_output))
                    launch(key, "probe", "run_w01_intercept_probe.py", "--source", source,
                           "--target", target, "--output", probe_output, "--cpu", cpu, "--engine", probe, wsl=True)
                publish("auditing_inverse_labels", speed_m_s=speed)
                if labels.parent.exists():
                    labels.parent.rename(labels.parent.with_name(f"labels_interrupted_{time.time_ns()}"))
                generate_labels(probe_output, target, labels.parent, source_coarse=source)
            label_audit = read(labels.parent / "independent_audit.json")
            if not label_audit["passed"] or not all(label_audit["checks"].values()):
                raise ValueError(f"Independent force audit did not pass for {key}")
            if not (bins / "labels.json").is_file():
                if bins.exists():
                    bins.rename(bins.with_name(f"bins_interrupted_{time.time_ns()}"))
                bin_labels(source, labels, bins)
            for name in ("geometry.json", "CONTACT_0000.rad", "node_mapping.csv"):
                link_artifact(source / name, case / "coarse_r1" / name)
            if not outcome.get("compact_manifest"):
                publish("publishing_experimental_labels", speed_m_s=speed)
                compact_manifest = export_donor(data, compact, speed)
                refresh_common(compact, speed)
                refresh_compact_catalog(compact)
                outcome.update(state="labels_accepted", compact_manifest=str(compact_manifest),
                               compact_manifest_sha256=sha256(compact_manifest),
                               force_sha256=label_audit["labels"]["sha256"])
            await_engine(closure, "waiting_for_isolated_closure_engine", speed)
            replay = case / "closed_loop" / str(time.time_ns())
            replay.parent.mkdir(exist_ok=True)
            outcome.update(replay=str(replay), planned_end_s=plan["score_end_s"])
            publish("starting_same_condition_closure", speed_m_s=speed)
            launch(key, "closure", "run_w01_long_oracle_pd.py", "run",
                   "--source", source, "--target", target, "--oracle-force", labels, "--engine", closure,
                   "--cpu", cpu, "--end-s", plan["score_end_s"], "--output", replay, wsl=True)
            receipt = replay / "receipt.json"
            result = read(receipt)
            if not result["completed_planned_force_cells"]:
                raise ValueError(f"Native closure did not reach the prescribed end: {receipt}")
            outcome.update(state="closed_loop_checked", closure_receipt=str(receipt),
                           native_penetration=result["native_penetration"])
            publish("case_finished", speed_m_s=speed)
        except Exception:
            outcome.update(state="failed", error=traceback.format_exc())
            publish("case_failed", speed_m_s=speed)
    publish("complete_with_failures" if any(v["state"] == "failed" for v in outcomes.values()) else "complete")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--no-depth-cutoff", action="store_true", help="Recover the archived high-speed pilots")
    parser.add_argument("--probe-engine", type=Path)
    parser.add_argument("--closure-engine", type=Path)
    parser.add_argument("--cpu", type=int, default=2)
    args = parser.parse_args()
    if os.name != "nt":
        parser.error("The supervisor runs under native Windows Python")
    root = (WIDE_DATA if args.no_depth_cutoff else DATA).resolve()
    probe_build = WIDE_PROBE_BUILD if args.no_depth_cutoff else PROBE_BUILD
    closure_build = WIDE_CLOSURE_BUILD if args.no_depth_cutoff else CLOSURE_BUILD
    probe = args.probe_engine or probe_build / "engine_w01_probe_native_v02"
    closure = args.closure_engine or closure_build / "engine_w01_feedback"
    root.mkdir(parents=True, exist_ok=True)
    with exclusive_case(root / ".recovery_supervisor.lock"):
        recovery(root, probe.resolve(), closure.resolve(), args.cpu, no_depth_cutoff=args.no_depth_cutoff)


if __name__ == "__main__":
    main()
