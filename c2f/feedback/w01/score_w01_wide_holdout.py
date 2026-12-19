"""Score the frozen W01 wide-speed holdouts on the showcase material points."""

from argparse import ArgumentParser
import csv
import json
import math
import os
from pathlib import Path
import re

import numpy as np
from scipy.interpolate import PchipInterpolator

from extended_speed_validation import WINDOW_S
from fit_w01_speed_surrogates import ProgressClock, read_drive_curve
from run_reference_feedback import sha256
from score_w01_radial_grid import (
    BLOCK, CORRECTED_STEP_S, OBSERVER_S, OUTER_NODES, RAW_STEP_S, read_metadata, read_observer, summarize,
)


RAW = "uncorrected_c64r1"
FINE = "fine_f2"
CORRECTED = ("nominal_exact", "explicit_reference")
METRICS = ("position_rms_um", "velocity_rms_m_s", "peak_frame_position_rms_um", "peak_frame_velocity_rms_m_s")
TIME_ATOL_S = 4e-12
PROGRESS = re.compile(r"^\s*NC=\s*(\d+)\s+T=\s*(\S+).*\n\s*ELAPSED TIME=\s*([\d.]+) s", re.M)
FINAL_ELAPSED = re.compile(r"^\s*ELAPSED TIME\s+=\s*([\d.]+) s", re.M)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def recorded_path(text, base):
    if text.startswith("/mnt/") and len(text) > 6 and text[6] == "/" and os.name == "nt":
        text = text[5].upper() + ":" + text[6:]
    return (base / text).resolve()


def accepted_raw(manifest_path, manifest, case, mesh, given):
    configuration = manifest["cases"][case]["decks"][mesh]
    deck = recorded_path(configuration["path"], manifest_path.parent)
    status = read(deck / "raw_status.json")
    attempt = (deck / status["attempt_relative"]).resolve()
    if (not attempt.is_relative_to(deck) or attempt != given or status["state"] != "complete"
            or status["case"] != f"{case}/{mesh}" or status["returncode"] != 0
            or status["input_sha256"] != configuration["sha256"]
            or not status["clock"]["normal_termination"] or status["clock"]["native_step_s"] != RAW_STEP_S):
        raise ValueError(f"Expected the accepted raw W01 attempt for {case}/{mesh}: {given}")
    for name in ("CONTACT_0000.rad", "geometry.json"):
        if sha256(attempt / name) != configuration["sha256"][name]:
            raise ValueError(f"Archived W01 scoring input differs from the frozen deck: {attempt / name}")
    for name, expected_size in status["clock"]["output_sizes"].items():
        if (attempt / name).stat().st_size != expected_size:
            raise ValueError(f"Accepted raw artifact changed size: {attempt / name}")
    return status


def validate_provenance(manifest_path, plan, case, predictions_root):
    path = predictions_root / "shared_fit.json"
    shared = read(path)
    frozen_path = predictions_root / "frozen_gp/manifest.json"
    frozen = read(frozen_path)
    pair_path = predictions_root / case / "paired_predictions.json"
    pair = read(pair_path)
    train, heldout = plan["training_speeds_m_s"], plan["test_speeds_m_s"]
    row = plan["cases"][case]
    plan_sha, frozen_sha = sha256(manifest_path), sha256(frozen_path)
    if (plan["schema"] != "w01-wide-speed-cohort-v1" or plan["grid"] != "C64R1"
            or plan["canonical_phase_speed_m_s"] != 1.95 or len(train) != 27 or len(set(train)) != 27
            or len(heldout) != 4 or len(set(heldout)) != 4 or set(train) & set(heldout)
            or row["role"] != "test" or row["speed_m_s"] not in heldout
            or shared["schema"] != "w01-wide-full-travel-paired-gp-v1" or shared["grid"] != "C64R1"
            or shared["training_speeds_m_s"] != train or frozen["training_speeds_m_s"] != train
            or shared["wide_manifest"]["sha256"] != plan_sha or frozen["wide_manifest"]["sha256"] != plan_sha
            or shared["frozen_gp"]["sha256"] != frozen_sha or shared["cases"][case] != pair
            or shared["heldout_data_opened"] is not False or frozen["input_heldout_data_opened"] is not False
            or pair["heldout_data_opened"] is not False or pair["speed_m_s"] != row["speed_m_s"]
            or pair["score_end_s"] != row["score_end_s"] or set(pair["lanes"]) != set(CORRECTED)):
        raise ValueError(f"The model and exports do not bind the frozen training-only W01 holdout plan: {case}")

    receipts = {}
    for lane in CORRECTED:
        receipt_path = predictions_root / case / lane / "models/fit_receipt.json"
        receipt, export = read(receipt_path), pair["lanes"][lane]
        beta = [receipt["beta_position_s_inv2"], receipt["beta_velocity_s_inv"]]
        expected_beta = [0., 0.] if lane == CORRECTED[0] else frozen["beta"]
        if (receipt["resident_benchmark_lane"] != lane or receipt["grid"] != "C64R1"
                or receipt["frozen_manifest_sha256"] != frozen_sha or receipt["training_speeds_m_s"] != train
                or receipt["heldout_speed_m_s"] != row["speed_m_s"] or beta != expected_beta
                or not receipt["exact_nominal_offset_preserved"]
                or receipt["nominal_model"]["sha256"] != export["nominal_sha256"]
                or receipt["members"]["explicit_reference"]["sha256"] != export["affine_sha256"]):
            raise ValueError(f"Frozen W01 lane export differs from its prediction receipt: {receipt_path}")
        receipts[lane] = dict(path=str(receipt_path), sha256=sha256(receipt_path), beta=beta,
                              feedback_step_s=receipt["feedback_step_s"], nominal_bin_s=receipt["nominal_bin_s"])

    for field in ("nominal_sha256", "nominal_offset_accel_sha256"):
        if pair["lanes"][CORRECTED[0]][field] != pair["lanes"][CORRECTED[1]][field]:
            raise ValueError(f"The two W01 methods differ in their nominal force: {field}")
    return pair, dict(wide_manifest_sha256=plan_sha, frozen_manifest_sha256=frozen_sha,
                      paired_predictions_sha256=sha256(pair_path), model_fit_receipts=receipts,
                      training_speeds_m_s=train, holdout_speeds_m_s=heldout,
                      heldout_data_used_only_for_offline_scoring=True)


def scoring_windows(plan, case, deck):
    row = plan["cases"][case]
    clock = ProgressClock(*read_drive_curve(deck))
    canonical_speed = plan["canonical_phase_speed_m_s"]
    obstacle = clock.map(WINDOW_S, canonical_speed, row["speed_m_s"])
    if not 0 < obstacle[0] < obstacle[1] <= row["score_end_s"]:
        raise ValueError(f"Frozen obstacle window exceeds full travel for {case}")
    return {"full": [0., row["score_end_s"]], "obstacle": obstacle.tolist()}


def observer_bounds(windows):
    return {name: tuple(math.ceil(bound / OBSERVER_S - 1e-8) for bound in window) for name, window in windows.items()}


def corrected_receipt(folder, expected, pair, raw_coarse, lane):
    receipt = read(folder / "status.json")
    export = pair["lanes"][lane]
    beta = expected["beta"]
    affine = receipt["affine_model"]
    if (receipt["schema"] != "w01-c64r1-replay-v1" or receipt["speed_m_s"] != pair["speed_m_s"]
            or receipt["native_step_s"] != CORRECTED_STEP_S or receipt["planned_end_s"] < pair["score_end_s"]
            or recorded_path(receipt["origin"], folder) != raw_coarse
            or receipt["fine_target_staged"] is not False or receipt["target_sha256"] is not None
            or receipt["quiet_timing"] is not False or receipt["model_fit_receipt"]["sha256"] != expected["sha256"]
            or receipt["oracle_force"] is not None or receipt["nominal_model"]["sha256"] != export["nominal_sha256"]
            or affine["sha256"] != export["affine_sha256"]
            or [affine["beta_q_s_inv2"], affine["beta_v_s_inv"]] != beta):
        raise ValueError(f"Dense native replay does not use the matching frozen W01 inputs: {folder}")
    return receipt


def raw_half_step(observer, start, stop):
    # Reconstruct the interval [t - 0.5 us, t], as in the archived W01 score.
    lo, hi = max(0, start - 3), min(stop + 2, len(observer.values))
    times = observer.values[lo:hi, 0]
    q = observer.values[lo:hi, observer.columns[:, :2]]
    current_t = times[start-lo:stop-lo]
    current_q = q[start-lo:stop-lo]
    earlier_t = np.maximum(0., current_t - CORRECTED_STEP_S)
    earlier_q = PchipInterpolator(times, q, axis=0, extrapolate=False)(earlier_t)
    return current_t, np.concatenate((current_q, (current_q - earlier_q) / CORRECTED_STEP_S), axis=2)


def compare_motion(fine, observers, limit):
    counts = {lane: min(limit, len(fine.values), len(obs.values)) for lane, obs in observers.items()}
    errors = {lane: np.empty((count, 2)) for lane, count in counts.items()}
    deltas = dict.fromkeys(observers, 0.)
    for observer in observers.values():
        if len(observer.values):
            np.testing.assert_allclose(observer.initial_xy, fine.initial_xy, rtol=0., atol=1e-12)
    for start in range(0, max(counts.values()), BLOCK):
        stop = min(start + BLOCK, max(counts.values()))
        fine_t, fine_xy = raw_half_step(fine, start, stop)
        ordinal_t = np.arange(start, stop) * OBSERVER_S
        np.testing.assert_allclose(fine_t, ordinal_t, rtol=0., atol=TIME_ATOL_S)
        for lane, observer in observers.items():
            end = min(stop, counts[lane])
            if start >= end:
                continue
            portion = end - start
            if lane == RAW:
                times, values = raw_half_step(observer, start, end)
            else:
                times = observer.values[start:end, 0]
                values = observer.values[start:end, observer.columns]
            np.testing.assert_allclose(times, ordinal_t[:portion], rtol=0., atol=TIME_ATOL_S)
            clock_error = float(np.max(np.abs(times - fine_t[:portion])))
            if clock_error > TIME_ATOL_S:
                raise ValueError(f"Observer clock mismatch at {observer.folder}: {clock_error:g} s")
            deltas[lane] = max(deltas[lane], clock_error)
            delta = values - fine_xy[:portion]
            if not np.isfinite(delta).all():
                raise ValueError(f"Nonfinite scored trajectory: {observer.folder}")
            errors[lane][start:end] = np.mean(np.sum(delta.reshape(-1, OUTER_NODES, 2, 2) ** 2, axis=3), axis=1)
    return errors, deltas


def last_saved_time(path):
    if not path.is_file():
        return None
    with path.open("rb") as stream:
        start = max(0, stream.seek(0, 2) - 16384)
        stream.seek(start)
        lines = stream.read().splitlines()
    for line in reversed(lines if start == 0 else lines[1:]):
        fields = next(csv.reader([line.decode("ascii")]))
        if len(fields) >= 4 and fields[0].isdigit():
            return float(fields[1])
    return None


def native_exit_reason(folder, returncode):
    log = folder / "engine.log"
    if log.is_file():
        for line in reversed(log.read_text(errors="replace").splitlines()):
            if re.search(r"abnormal|error stop|error:|guard|cutoff|protection|aborted|killed|W01 native force:",
                         line, re.I):
                return line.strip()
    return f"Engine exit {returncode}"


def run_details(observer, receipt, score_end):
    details = dict(observer.metadata)
    details.pop("covers_90ms")
    if details["returncode"] != receipt["returncode"]:
        raise ValueError(f"Native exit receipt disagrees with exit_code.txt: {observer.folder}")
    if "clock" in receipt:
        end_s = receipt["clock"]["last_native_time_s"]
        end_source = "accepted native clock"
    elif details["normal_termination"]:
        end_s = receipt["native_force_audit"]["last_time_s"] + details["native_step_s"]
        end_source = "last fully completed native force cell"
    else:
        summary = observer.folder / "w01_history_summary.json"
        end_s = read(summary)["last_time_s"] if summary.is_file() else last_saved_time(observer.folder / "panel_history.csv")
        end_source = "last recorded native state"
    covered = len(observer.values) >= observer_bounds({"full": [0., score_end]})["full"][1]
    reason = None if details["normal_termination"] else native_exit_reason(observer.folder, details["returncode"])
    details.update(actual_end_s=end_s, actual_end_source=end_source, score_window_covered=covered,
                   last_observer_time_s=float(observer.values[-1, 0]) if len(observer.values) else None,
                   completed_score_horizon=(details["normal_termination"] and covered and end_s is not None
                                            and end_s + TIME_ATOL_S >= score_end), exit_reason=reason)
    return details


def archived_fine_timing(fine, receipt, end_s):
    log = fine / "engine.log"
    content = log.read_text(errors="replace")
    step = receipt["clock"]["native_step_s"]
    goal = round(end_s / step)
    marks = [(int(cycle), float(elapsed)) for cycle, _, elapsed in PROGRESS.findall(content) if int(cycle) <= goal]
    progress = None
    if marks:
        cycle, elapsed = max(marks)
        progress = dict(physical_time_s=cycle * step, cycle=cycle, engine_internal_elapsed_s=elapsed,
                        relation="exact" if cycle == goal else "at_or_before")
    elapsed = FINAL_ELAPSED.findall(content)
    return dict(source=str(log), acceptance_receipt=str(fine / "raw_attempt_status.json"),
                working_directory=receipt["scratch_path"], selected_cpu=receipt["selected_cpu"],
                engine_sha256=receipt["engine_sha256"], native_step_s=step,
                actual_end_s=receipt["clock"]["last_native_time_s"], native_cycles=receipt["clock"]["native_cycles"],
                engine_process_wall_s=receipt["engine_seconds"], starter_wall_s=receipt["starter"]["seconds"],
                engine_internal_elapsed_s=float(elapsed[-1]) if elapsed else None, score_end_s=end_s,
                score_horizon_progress=progress, pure_native_wall_s=None,
                scope="Archived dense F2 run including observer output. Engine progress is an internal timestamp, "
                      "with cycle converted on the audited fixed native step. Full wall times refer to the raw endpoint.")


def score_case(manifest_path, case, raw_coarse, fine_f2, native_root, predictions_root):
    manifest_path, raw_coarse, fine_f2, native_root, predictions_root = (
        Path(path).resolve() for path in (manifest_path, raw_coarse, fine_f2, native_root, predictions_root)
    )
    plan = read(manifest_path)
    pair, provenance = validate_provenance(manifest_path, plan, case, predictions_root)
    speed, score_end = pair["speed_m_s"], pair["score_end_s"]
    raw_receipt = accepted_raw(manifest_path, plan, case, "coarse_r1", raw_coarse)
    fine_receipt = accepted_raw(manifest_path, plan, case, FINE, fine_f2)
    windows = scoring_windows(plan, case, raw_coarse / "CONTACT_0000.rad")
    bounds = observer_bounds(windows)

    raw_deck = raw_coarse / "CONTACT_0000.rad"
    fine_deck = fine_f2 / "CONTACT_0000.rad"
    if (not np.array_equal(read_drive_curve(raw_deck), read_drive_curve(fine_deck))
            or any(read_metadata(folder)["drive_speed_mps"] != speed for folder in (raw_coarse, fine_f2))):
        raise ValueError(f"Raw C64R1 and F2 prescribed-drive definitions differ for {case}")
    fine = read_observer(fine_f2, "F2", RAW_STEP_S)
    observers = {RAW: read_observer(raw_coarse, "C64R1", RAW_STEP_S)}
    native = {RAW: run_details(observers[RAW], raw_receipt, score_end), FINE: run_details(fine, fine_receipt, score_end)}
    if not native[RAW]["completed_score_horizon"] or not native[FINE]["completed_score_horizon"]:
        raise ValueError(f"Raw C64R1 and F2 must cover the complete frozen scoring horizon for {case}")
    for lane in CORRECTED:
        folder = native_root / "scored" / lane
        receipt = corrected_receipt(folder, provenance["model_fit_receipts"][lane], pair, raw_coarse, lane)
        observers[lane] = read_observer(folder, "C64R1", CORRECTED_STEP_S)
        if observers[lane].metadata["outer_node_ids"] != observers[RAW].metadata["outer_node_ids"]:
            raise ValueError(f"Corrected C64R1 observer IDs differ from the raw mesh at {folder}")
        native[lane] = run_details(observers[lane], receipt, score_end)

    errors, deltas = compare_motion(fine, observers, bounds["full"][1])
    lanes = {lane: dict(native=native[lane], matched_frames=len(values), max_clock_delta_s=deltas[lane],
                        windows={name: summarize(values, *window) for name, window in bounds.items()})
             for lane, values in errors.items()}
    lanes[FINE] = dict(native=native[FINE], matched_frames=bounds["full"][1], max_clock_delta_s=0., windows={})
    common, changes = {}, {}
    for lane in CORRECTED:
        count = min(len(errors[RAW]), len(errors[lane]))
        common[lane], changes[lane] = {}, {}
        for name, window in bounds.items():
            baseline = summarize(errors[RAW][:count], *window)
            scored = summarize(errors[lane][:count], *window)
            common[lane][name] = {RAW: baseline, lane: scored}
            changes[lane][name] = {key: 100 * (1 - scored[key] / baseline[key]) if baseline.get(key) else None
                                   for key in METRICS}
    return dict(schema="w01-wide-holdout-showcase-score-v1", case=case, speed_m_s=speed, windows_s=windows,
                observer_step_s=OBSERVER_S, outer_node_count=OUTER_NODES, velocity_time_offset_s=-CORRECTED_STEP_S / 2,
                velocity_alignment="Corrected native old-half-step velocity. Raw C64R1 and F2 use a 0.5-us backward "
                                   "position difference with shape-preserving interpolation of 1-us observations.",
                window_definition=dict(boundary="half-open on the uniform 1-us observer clock", canonical_speed_m_s=1.95,
                                       canonical_obstacle_window_s=list(WINDOW_S),
                                       obstacle_mapping="equal prescribed hub travel on the frozen drive curve"),
                lanes=lanes, common_windows=common, reductions_vs_uncorrected=changes,
                fine_timing_archive=archived_fine_timing(fine_f2, fine_receipt, score_end), provenance=provenance)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--raw-coarse", type=Path, required=True)
    parser.add_argument("--fine-f2", type=Path, required=True)
    parser.add_argument("--native-root", type=Path, required=True)
    parser.add_argument("--predictions-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = score_case(args.manifest, args.case, args.raw_coarse, args.fine_f2, args.native_root, args.predictions_root)
    payload = json.dumps(data, indent=2, allow_nan=False) + "\n"
    if args.output is None:
        print(payload, end="")
    else:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(payload)
        print(args.output)


if __name__ == "__main__":
    main()
