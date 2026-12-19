"""Fit a wheel force bias from frozen endpoint labels for native affine deployment."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
from tempfile import TemporaryDirectory
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

import fit_w01_speed_surrogates as speed_fit
from fit_w01_speed_surrogates import nominal
from prepare_w01_speed_target import native_times
from run_reference_feedback import write_status


TRAINING_ROOT = speed_fit.W01_OUTPUT / "multicase_speed_01_retry01"
HOLDOUT_ROOT = speed_fit.W01_OUTPUT / "multicase_speed_kernel_holdouts_01"
HOLDOUT_SPEEDS = (1.925, 1.975)
UPDATE_S = speed_fit.OBSERVED_STEP_S
NATIVE_S = speed_fit.NATIVE_S
END_S = speed_fit.END_S
BIN_S = speed_fit.BIN_S
CASE_BINS = round(END_S / BIN_S)
FRAMES = round(END_S / UPDATE_S)
CELLS = round(END_S / NATIVE_S)
CHUNK = 1024


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def frozen_inputs(training_root, holdout_root, frozen_nominal, speed):
    frozen_path = training_root / "speed_1p95_models/fit_receipt.json"
    archived_path = holdout_root / f"speed_{speed:.3f}_rollout".replace(".", "p") / "status.json"
    prior_path = frozen_nominal / "fit_receipt.json"
    carrier = frozen_nominal / "w01_nominal_gp.bin"
    frozen, archived, prior = read_json(frozen_path), read_json(archived_path), read_json(prior_path)
    if (frozen["schema"] != "w01_speed_surrogates_v1"
            or prior["schema"] != frozen["schema"] or prior["prediction_speed_m_s"] != speed
            or tuple(row["speed_m_s"] for row in frozen["training"]) != speed_fit.TRAINING_SPEEDS
            or tuple(row["speed_m_s"] for row in prior["training"]) != speed_fit.TRAINING_SPEEDS
            or tuple(archived["training_speeds_m_s"]) != speed_fit.TRAINING_SPEEDS
            or archived["heldout_speed_m_s"] != speed or archived["native_step_s"] != NATIVE_S
            or archived["planned_cycles"] != CELLS
            or archived["feedback_model"]["update_s"] != UPDATE_S or prior["nominal_bin_s"] != BIN_S):
        raise ValueError("The W01 archives do not match the frozen speeds and cadence")
    gains = read_json(speed_fit.BETA_RECEIPT)
    beta = (gains["linear_gp_beta_q_s2"], gains["linear_gp_beta_v_s1"])
    if (beta != (frozen["beta_position_s_inv2"], frozen["beta_velocity_s_inv"])
            or beta != (archived["feedback_model"]["beta_position_s_inv2"],
                        archived["feedback_model"]["beta_velocity_s_inv"])):
        raise ValueError("The W01 feedback coefficients differ from the frozen comparison")
    sources = {"drive_deck": speed_fit.model_receipt(speed_fit.SOURCE_DECK),
               "feedback_beta_training": speed_fit.model_receipt(speed_fit.BETA_RECEIPT)}
    if any(value["sha256"] != frozen[key]["sha256"] for key, value in sources.items()):
        raise ValueError("The frozen drive deck or feedback coefficient receipt changed")
    sources["frozen_split_receipt"] = speed_fit.model_receipt(frozen_path)
    sources["archived_rollout_receipt"] = speed_fit.model_receipt(archived_path)
    sources["frozen_nominal_receipt"] = speed_fit.model_receipt(prior_path)
    sources["frozen_nominal_model"] = speed_fit.model_receipt(carrier)
    if (sources["frozen_nominal_model"]["sha256"] != archived["nominal_model"]["sha256"]
            or sources["frozen_nominal_model"]["sha256"] != prior["models"]["nominal"]["sha256"]):
        raise ValueError("The staged nominal carrier does not match the archived prediction")
    for first, second in zip(frozen["training"], prior["training"]):
        if any(first[key]["sha256"] != second[key]["sha256"] for key in ("target", "nominal_bins")):
            raise ValueError("The archived nominal carrier used different training endpoints")
    return frozen, carrier, beta, sources


def endpoint_data(training_root, speed, frozen):
    clock = speed_fit.ProgressClock(*speed_fit.read_drive_curve(speed_fit.SOURCE_DECK))
    low, high = speed_fit.TRAINING_SPEEDS
    upper = (speed - low) / (high - low)
    weights = (1.0 - upper, upper)
    edges = BIN_S * np.arange(CASE_BINS + 1)
    oracle = np.zeros((CASE_BINS, nominal.FORCE_DOF))
    common_mapping, common_nodes = None, None
    references, receipts = [], []
    for case, weight, prior in zip(speed_fit.training_cases(training_root), weights, frozen["training"]):
        warped_edges = clock.map(edges, speed, case.speed)
        end = warped_edges[-1]
        mapping, rows = nominal.load_dofs(case.native_force, round(end / speed_fit.QUARTER_STEP_S))
        if common_mapping is not None and mapping != common_mapping:
            raise ValueError("The endpoint force coordinate or mass lists disagree")
        common_mapping = mapping
        dofs = np.frombuffer(mapping, dtype=speed_fit.DOF)
        wheel = dofs["role"] == 1
        if np.count_nonzero(wheel) != 256 or dofs[~wheel][0]["axis"] != 1:
            raise ValueError("Expected 256 free wheel coordinates and one hub Y coordinate")
        reference = speed_fit.selected_reference(case.target, dofs[wheel], rows, end)
        if common_nodes is not None and not np.array_equal(common_nodes, reference[-1]):
            raise ValueError("The endpoint fine projections use different node lists")
        common_nodes = reference[-1]
        references.append((case.speed, weight, reference))
        target, force_bins = speed_fit.model_receipt(case.target), speed_fit.model_receipt(case.bins)
        if (target["sha256"] != prior["target"]["sha256"]
                or force_bins["sha256"] != prior["nominal_bins"]["sha256"]):
            raise ValueError(f"Frozen training artifacts changed at {case.speed:.2f} m/s")
        force_edges, force = speed_fit.read_force_bins(case.bins)
        oracle += weight * speed_fit.remap_force_means(force_edges, force, warped_edges)
        receipts.append({"speed_m_s": case.speed, "weight": float(weight),
                         "fine_projection": target, "nominal_force_bins": force_bins,
                         "force_metadata_source": str(case.native_force), "source_native_cells": rows,
                         "last_query_s": float(end)})
    return common_mapping, clock, references, oracle, receipts


def carrier_bins(path, mapping):
    prediction = np.empty((CASE_BINS, nominal.FORCE_DOF))
    with path.open("rb") as stream:
        header = nominal.HEADER.unpack(stream.read(nominal.HEADER.size))
        if header != (nominal.MODEL_MAGIC, nominal.NODES, nominal.FORCE_DOF, CASE_BINS):
            raise ValueError("Unexpected W01 nominal carrier header")
        if stream.read(len(mapping)) != mapping:
            raise ValueError("The nominal carrier coordinate order or masses disagree with the labels")
        interval, segment_count = struct.unpack("<dq", stream.read(16))
        if interval != BIN_S or not 1 <= segment_count <= CASE_BINS:
            raise ValueError("Unexpected nominal carrier interval or section count")
        stop = 0
        for _ in range(segment_count):
            start, end, first, stride, count = nominal.SEGMENT_HEADER.unpack(stream.read(nominal.SEGMENT_HEADER.size))
            if start != stop or not start < end <= CASE_BINS or stride < 1 or not 1 <= count <= CASE_BINS:
                raise ValueError("Invalid archived nominal carrier section")
            centers = first + stride * np.arange(count)
            alpha = np.fromfile(stream, dtype="<f8", count=count * nominal.FORCE_DOF).reshape(count, nominal.FORCE_DOF)
            section = nominal.Segment(start, end, stride, centers, alpha)
            prediction[start:end] = nominal.predict(section, np.arange(start, end))
            stop = end
        if stop != CASE_BINS or stream.read(1) or not np.isfinite(prediction).all():
            raise ValueError("Invalid extent or values in the nominal carrier")
    return prediction


def held_force_means(bins):
    # The native force has a mixed interval value at an exact 2-us boundary.
    # Project its two native cells onto one held force with the same impulse.
    means = np.repeat(bins, 2, axis=0)
    boundary = native_times(CELLS, NATIVE_S)[4::4]
    previous_fraction = (BIN_S * np.arange(1, CASE_BINS) - (boundary - NATIVE_S / 2)) / NATIVE_S
    if not np.all((previous_fraction > 0) & (previous_fraction < 1)):
        raise ValueError("Invalid 0.5-us native force cell and 2-us bin overlap")
    means[2::2] += (0.5 * previous_fraction[:, None]) * (bins[:-1] - bins[1:])
    return means


def composite_force(oracle_mean, dofs, clock, references, speed, beta):
    wheel = dofs["role"] == 1
    mass = dofs["mass"][wheel]
    _, slots, axes, nodes = references[0][2]
    anchor = nodes["q0"][slots, axes]
    times = UPDATE_S * np.arange(FRAMES)

    labels = np.zeros((FRAMES, nominal.FORCE_DOF))
    for start in range(0, FRAMES, CHUNK):
        stop = min(start + CHUNK, FRAMES)
        t = times[start:stop]
        query = np.column_stack((np.maximum(0.0, t - NATIVE_S), t)).ravel()
        q = sum(weight * speed_fit.sample_positions(reference, clock.map(query, speed, case_speed))
                for case_speed, weight, reference in references)
        current, old = q[1::2], q[::2]
        velocity = (current - old) / NATIVE_S
        labels[start:stop, wheel] = oracle_mean[start:stop] + mass * (
            -beta[0] * (current - anchor) - beta[1] * velocity)
    if not np.isfinite(labels).all():
        raise ValueError("Nonfinite composite force labels")
    return times, anchor, labels


def export_affine(path, times, anchor, force, mass, beta):
    width = len(anchor)
    with path.open("xb") as stream:
        stream.write(speed_fit.GP_HEADER.pack(b"W01GPA1\0", nominal.NODES, width, len(times), UPDATE_S, *beta))
        for start in range(0, len(times), CHUNK):
            end = min(start + CHUNK, len(times))
            rows = np.zeros((end - start, 1 + 3 * width), dtype="<f8")
            rows[:, 0] = times[start:end]
            rows[:, 1:1 + width] = anchor
            rows[:, 1 + 2 * width:] = force[start:end] / mass
            rows.tofile(stream)


def audit_native_reconstruction(path, times, anchor, predicted, carrier, means, mass):
    width = len(anchor)
    rows = np.memmap(path, dtype="<f8", mode="r", offset=speed_fit.GP_HEADER.size,
                     shape=(FRAMES, 1 + 3 * width))
    native = native_times(CELLS, NATIVE_S)
    maximum, phase_error, ripple_mean_error = 0.0, 0.0, 0.0
    for start in range(0, FRAMES, CHUNK):
        end = min(start + CHUNK, FRAMES)
        block = rows[start:end]
        sample = np.arange(2 * start, 2 * end)
        bin_index = sample // 4
        native_force = carrier[bin_index].copy()
        boundary = (sample > 0) & (sample % 4 == 0)
        edge = bin_index[boundary]
        old_fraction = (BIN_S * edge - (native[sample[boundary]] - NATIVE_S / 2)) / NATIVE_S
        native_force[boundary] = (old_fraction[:, None] * carrier[edge - 1]
                                  + (1 - old_fraction[:, None]) * carrier[edge])
        actual = native_force + np.repeat(mass * block[:, 1 + 2 * width:], 2, axis=0)
        ripple = native_force - np.repeat(means[start:end], 2, axis=0)
        expected = np.repeat(predicted[start:end], 2, axis=0) + ripple
        maximum = max(maximum, float(np.max(np.abs(actual - expected))))
        ripple_mean_error = max(ripple_mean_error, float(np.max(np.abs((ripple[::2] + ripple[1::2]) / 2))))
        phase_error = max(phase_error, float(np.max(np.abs(block[:, 0] - native[sample[::2]]))))
        if np.any(block[:, 1:1 + width] != anchor) or np.any(block[:, 1 + width:1 + 2 * width]):
            raise ValueError("Nonconstant coordinate anchor or nonzero velocity anchor in the exported model")
        if not np.array_equal(block[:, 0], times[start:end]):
            raise ValueError("Exported composite bias does not match the 1-us clock")
    if maximum > 1e-6 or phase_error > 1e-12 or ripple_mean_error > 1e-8:
        raise ValueError("The affine model does not reproduce the composite bias and native ripple")
    return {"maximum_force_reconstruction_error_n": maximum, "maximum_engine_phase_error_s": phase_error,
            "maximum_carrier_ripple_mean_n": ripple_mean_error,
            "native_cells": CELLS, "constant_initial_q_anchor": True, "zero_v_anchor": True}


def fit_model(output, training_root, holdout_root, frozen_nominal, prediction_speed):
    if output.exists():
        raise FileExistsError(f"Choose a new per-case output directory: {output}")
    started = time.perf_counter()
    frozen, carrier, beta, sources = frozen_inputs(training_root, holdout_root, frozen_nominal, prediction_speed)
    mapping, clock, references, oracle_bins, training = endpoint_data(training_root, prediction_speed, frozen)
    dofs = np.frombuffer(mapping, dtype=speed_fit.DOF)
    wheel = dofs["role"] == 1
    nominal_predictions = carrier_bins(carrier, mapping)[:, wheel]
    oracle_mean = held_force_means(oracle_bins[:, wheel])
    carrier_mean = held_force_means(nominal_predictions)
    carrier_difference = nominal.metrics(oracle_mean, carrier_mean, np.ones(FRAMES, dtype=bool))
    times, anchor, labels = composite_force(oracle_mean, dofs, clock, references, prediction_speed, beta)
    known = np.ones(FRAMES, dtype=bool)
    fit_start = time.perf_counter()
    segments, predicted = nominal.fit(labels, known, speed_fit.MAX_RMS_N * np.sqrt(256 / 257),
                                      speed_fit.MAX_PEAK_N)
    fit_seconds = time.perf_counter() - fit_start
    metrics = nominal.metrics(labels[:, wheel], predicted[:, wheel], known)
    if metrics["rmse_n"] > speed_fit.MAX_RMS_N or metrics["peak_component_error_n"] > speed_fit.MAX_PEAK_N:
        raise ValueError(f"The composite force GP does not reproduce its training-derived labels: {metrics}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="w01_composite_force_", dir=output.parent) as temp:
        temporary = Path(temp)
        staging = temporary / "model"
        staging.mkdir()
        carrier_path = staging / "w01_nominal_gp.bin"
        affine_path = staging / "w01_gp_model.bin"
        shutil.copyfile(carrier, carrier_path)
        mass = dofs["mass"][wheel]
        wheel_force = predicted[:, wheel]
        export_affine(affine_path, times, anchor, wheel_force - carrier_mean, mass, beta)
        reconstruction = audit_native_reconstruction(affine_path, times, anchor, wheel_force,
                                                     nominal_predictions, carrier_mean, mass)
        models = {"nominal": speed_fit.model_receipt(carrier_path), "feedback": speed_fit.model_receipt(affine_path)}
        original_sha = sources["frozen_nominal_model"]["sha256"]
        if models["nominal"]["sha256"] != original_sha:
            raise ValueError("Copied nominal carrier does not match its frozen input")
        for model in models.values():
            model["path"] = str(output / Path(model["path"]).name)
        receipt = {
            "schema": "w01_composite_force_gp_v1", "prediction_speed_m_s": prediction_speed,
            "training": training, "sources": sources, "models": models,
            "nominal_source_sha256": original_sha, "coordinate_metadata_sha256": hashlib.sha256(mapping).hexdigest(),
            "native_step_s": NATIVE_S, "native_cells": CELLS, "nominal_bin_s": BIN_S,
            "feedback_update_s": UPDATE_S, "end_s": END_S,
            "beta_position_s_inv2": beta[0], "beta_velocity_s_inv": beta[1],
            "alignment": "Physical time during preload and known prescribed longitudinal progress during drive.",
            "training_scope": "Fine trajectories and raw force-bin labels at 1.90 and 2.00 m/s only. The held-out native receipt is used for provenance and matching the nominal carrier hash.",
            "teacher_source": "raw_training_endpoint_impulse_bins_and_projected_fine_kinematics",
            "force_teacher": "Use the archived 2-us impulse-mean oracle force bins at each training endpoint directly. Remap each piecewise-constant force by overlap over the prescribed-progress clock, interpolate between endpoint speeds, and compute the held 1-us impulse mean at the native 0.5-us cadence. Add the frozen PD affine bias derived from the endpoint fine positions and native old-half-step velocities.",
            "carrier_mean_against_direct_teacher": carrier_difference,
            "wheel_force": "GP composite bias plus the frozen affine response to actual native position relative to its initial coordinate and to actual native old-half-step velocity. Native substep ripple is retained using the archived nominal carrier minus its 1-us impulse mean.",
            "hub_force": "Unmodified frozen nominal carrier hub-Y component.",
            "native_force_reconstruction": reconstruction,
            "gp": {"kernel": "Wendland C2", "nugget": nominal.NUGGET, "radius_in_support_strides": nominal.KERNEL_RADIUS,
                   "phase_block_samples": nominal.SEGMENT_BINS, "max_support_stride_samples": nominal.MAX_STRIDE,
                   "segments": len(segments), "support_points_with_overlaps": sum(len(part.centers) for part in segments),
                   "support_stride_counts": {str(stride): sum(part.stride == stride for part in segments)
                                             for stride in sorted({part.stride for part in segments})},
                   "fit_rmse_limit_n": speed_fit.MAX_RMS_N, "fit_peak_limit_n": speed_fit.MAX_PEAK_N,
                   "fit_metrics": metrics, "fit_and_evaluate_s": fit_seconds,
                   "deployment": "Posterior mean evaluated offline and exported in the stock 1-us affine callback format."},
            "training_and_export_s": time.perf_counter() - started,
        }
        write_status(staging / "fit_receipt.json", receipt)
        staging.rename(output)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--speed", type=float, required=True, choices=HOLDOUT_SPEEDS)
    parser.add_argument("--training-root", type=Path, default=TRAINING_ROOT)
    parser.add_argument("--holdout-root", type=Path, default=HOLDOUT_ROOT)
    parser.add_argument("--frozen-nominal", type=Path, required=True)
    args = parser.parse_args()
    receipt = fit_model(args.output.resolve(), args.training_root.resolve(), args.holdout_root.resolve(),
                        args.frozen_nominal.resolve(), args.speed)
    print(json.dumps(receipt, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
