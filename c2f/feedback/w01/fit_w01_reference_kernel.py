"""Export three-speed W01 reference variants without reading a held-out F2 case."""

from argparse import ArgumentParser
from contextlib import ExitStack
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import fit_w01_speed_surrogates as fit
import numpy as np
from scipy.linalg import solveh_banded

from run_reference_feedback import write_status
from run_w01_speed_holdout_models import DEFAULT_TRAINING_ROOT


MID_SPEED = 1.95
SPEEDS = (fit.TRAINING_SPEEDS[0], MID_SPEED, fit.TRAINING_SPEEDS[1])
VARIANTS = ("partition_linear", "quadratic", "anchored_gpr")
TRAIN_STEP_S = 2e-6
KERNEL_SUPPORT_S = 16e-6
NORMALIZED_NUGGET = 1e-8
BLOCK = 2048


def reference_weights(speed):
    """Return the endpoint weights and the two ways to give weight to the midpoint."""
    u = (speed - SPEEDS[0]) / (SPEEDS[2] - SPEEDS[0])
    return 1. - u, u, 2. * min(u, 1. - u), 4. * u * (1. - u)


class ResidualGP:
    """Exact banded Wendland GP on uniformly subsampled midpoint residuals."""

    def __init__(self, residuals):
        radius = round(KERNEL_SUPPORT_S / TRAIN_STEP_S)
        lags = np.arange(radius)
        correlation = np.zeros((radius, len(residuals)))
        for lag, value in zip(lags, fit.nominal.wendland(lags / radius)):
            correlation[lag, :len(residuals) - lag] = value
        correlation[0] += NORMALIZED_NUGGET
        self.alpha = solveh_banded(correlation, residuals, lower=True)
        self.radius = radius

    def predict(self, times):
        coordinate = times / TRAIN_STEP_S
        if coordinate.min() < 0 or coordinate.max() > len(self.alpha) - 1:
            raise ValueError("Reference query exceeds midpoint GP training support")
        left = np.floor(coordinate).astype(np.int64)
        result = np.zeros((len(times), self.alpha.shape[1]))
        for offset in range(1 - self.radius, self.radius + 1):
            index = left + offset
            valid = (index >= 0) & (index < len(self.alpha))
            weights = fit.nominal.wendland(np.abs(coordinate[valid] - index[valid]) / self.radius)
            result[valid] += weights[:, None] * self.alpha[index[valid]]
        return result


def fit_midpoint_gp(references, clock, end_s):
    # Equivalent physical time at the midpoint speed is a common coordinate
    # for all three archived trajectories, including the stationary preload.
    last_query = clock.map(np.array([end_s]), SPEEDS[2], MID_SPEED)[0]
    rows = math.ceil((last_query + KERNEL_SUPPORT_S) / TRAIN_STEP_S) + 1
    residuals = np.empty((rows, len(references[0][1])))
    for start in range(0, rows, BLOCK):
        stop = min(start + BLOCK, rows)
        times = TRAIN_STEP_S * np.arange(start, stop)
        slow, midpoint, fast = aligned_positions(references, clock, times, MID_SPEED)
        slow_weight, fast_weight, _, _ = reference_weights(MID_SPEED)
        residuals[start:stop] = midpoint - (slow_weight * slow + fast_weight * fast)
    return ResidualGP(residuals), rows


def aligned_positions(references, clock, times, speed):
    return tuple(fit.sample_positions(reference, clock.map(times, speed, train_speed))
                 for reference, train_speed in zip(references, SPEEDS))


def verified_training(training_root, clock, end_s):
    baseline_path = training_root / "speed_1p95_models/fit_receipt.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    if (baseline["schema"] != "w01_speed_surrogates_v1"
            or baseline["prediction_speed_m_s"] != MID_SPEED
            or tuple(row["speed_m_s"] for row in baseline["training"]) != fit.TRAINING_SPEEDS
            or (baseline["native_step_s"], baseline["feedback_update_s"])
            != (fit.NATIVE_S, fit.OBSERVED_STEP_S)):
        raise ValueError("Expected the original W01 speed split and solver clock")
    current_gains = json.loads(fit.BETA_RECEIPT.read_text(encoding="utf-8"))
    beta = (current_gains["linear_gp_beta_q_s2"], current_gains["linear_gp_beta_v_s1"])
    deck, gains = map(fit.model_receipt, (fit.SOURCE_DECK, fit.BETA_RECEIPT))
    if (beta != (baseline["beta_position_s_inv2"], baseline["beta_velocity_s_inv"])
            or not np.isfinite(beta).all()
            or deck["sha256"] != baseline["drive_deck"]["sha256"]
            or gains["sha256"] != baseline["feedback_beta_training"]["sha256"]):
        raise ValueError("Archived W01 phase clock or fixed controller gains changed")

    endpoints = fit.training_cases(training_root)
    endpoint_receipts = baseline["training"]
    mapping, rows = fit.nominal.load_dofs(endpoints[0].native_force, 1)
    other_mapping, other_rows = fit.nominal.load_dofs(endpoints[1].native_force, 1)
    if mapping != other_mapping or rows != other_rows:
        raise ValueError("W01 training coordinates or native clock differ")
    dofs = np.frombuffer(mapping, dtype=fit.DOF)
    free = dofs[dofs["role"] == 1]
    if len(free) != 256:
        raise ValueError("Expected 256 free coordinates in W01 feedback order")

    midpoint = training_root / "speed_1p95/target_native_025/w01_target.bin"
    midpoint_audit = midpoint.with_name("target_audit.json")
    audited = json.loads(midpoint_audit.read_text(encoding="utf-8"))
    if (audited["schema"] != "w01-native-target-independent-v2" or not audited["passed"]
            or audited["capture_cells"] != rows):
        raise ValueError("The development F2 target must pass the native audit")

    paths = (endpoints[0].target, midpoint, endpoints[1].target)
    targets = tuple(map(fit.model_receipt, paths))
    expected_hashes = (endpoint_receipts[0]["target"]["sha256"], audited["sha256"],
                       endpoint_receipts[1]["target"]["sha256"])
    if tuple(target["sha256"] for target in targets) != expected_hashes:
        raise ValueError("A frozen W01 training target changed")
    longest_query = clock.map(np.array([end_s]), SPEEDS[2], MID_SPEED)[0]
    padded_end = longest_query + KERNEL_SUPPORT_S + TRAIN_STEP_S
    references = tuple(fit.selected_reference(path, free, rows, clock.map(
        np.array([padded_end]), MID_SPEED, speed)[0]) for speed, path in zip(SPEEDS, paths))
    if any(not np.array_equal(reference[-1], references[0][-1]) for reference in references[1:]):
        raise ValueError("Training reference node mapping differs across W01 speeds")
    provenance = {
        "training": [{"speed_m_s": speed, "target": target} for speed, target in zip(SPEEDS, targets)],
        "development_f2_audit": fit.model_receipt(midpoint_audit),
        "frozen_endpoint_model_receipt": fit.model_receipt(baseline_path),
        "drive_deck": deck,
        "feedback_beta_training": gains,
    }
    return references, beta, provenance


def export_references(folder, frames, speed, clock, references, residual_gp, beta):
    slow_weight, fast_weight, linear_weight, anchor = reference_weights(speed)
    with ExitStack() as files:
        streams = {name: files.enter_context((folder / f"{name}.bin").open("xb")) for name in VARIANTS}
        for stream in streams.values():
            stream.write(fit.GP_HEADER.pack(b"W01GPA1\0", fit.nominal.NODES, 256, frames,
                                            fit.OBSERVED_STEP_S, *beta))
        for start in range(0, frames, BLOCK):
            time = fit.OBSERVED_STEP_S * np.arange(start, min(start + BLOCK, frames))
            previous_and_current = np.column_stack((np.maximum(0., time - fit.NATIVE_S), time)).ravel()
            slow, midpoint, fast = aligned_positions(references, clock, previous_and_current, speed)
            endpoints = slow_weight * slow + fast_weight * fast
            at_midpoint = reference_weights(MID_SPEED)
            residual = midpoint - (at_midpoint[0] * slow + at_midpoint[1] * fast)
            midpoint_time = clock.map(previous_and_current, speed, MID_SPEED)
            corrections = (linear_weight * residual, anchor * residual,
                           anchor * residual_gp.predict(midpoint_time))
            for stream, correction in zip(streams.values(), corrections):
                position = endpoints + correction
                current = position[1::2]
                vminus = (current - position[::2]) / fit.NATIVE_S
                if not np.isfinite(position).all() or not np.isfinite(vminus).all():
                    raise ValueError("Predicted W01 reference must be finite")
                np.column_stack((time, current, vminus, np.zeros_like(current))).astype(
                    "<f8", copy=False).tofile(stream)


def fit_reference_variants(training_root, output, speed_m_s, end_ms=90.0):
    """Create the three reference binaries using only already archived speeds."""
    training_root, output = Path(training_root).resolve(), Path(output).resolve()
    if not SPEEDS[0] < speed_m_s < SPEEDS[2] or speed_m_s == MID_SPEED:
        raise ValueError("Prediction speed must be inside the bracket and distinct from the development speed")
    end_s = end_ms * 1e-3
    bins = round(end_s / fit.BIN_S)
    if not (20 <= bins and end_s <= fit.END_S and
            math.isclose(bins * fit.BIN_S, end_s, rel_tol=0., abs_tol=1e-15)):
        raise ValueError("Prediction horizon must align to 2 us in the supported range through 90 ms")
    if output.exists():
        raise FileExistsError(output)

    clock = fit.ProgressClock(*fit.read_drive_curve(fit.SOURCE_DECK))
    references, beta, provenance = verified_training(training_root, clock, end_s)
    residual_gp, rows = fit_midpoint_gp(references, clock, end_s)
    frames = bins * round(fit.BIN_S / fit.OBSERVED_STEP_S)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="w01_reference_kernel_", dir=output.parent) as temporary:
        staging = Path(temporary) / "references"
        staging.mkdir()
        export_references(staging, frames, speed_m_s, clock, references, residual_gp, beta)
        models = {name: fit.model_receipt(staging / f"{name}.bin") for name in VARIANTS}
        for record in models.values():
            record["path"] = str(output / Path(record["path"]).name)
        receipt = {
            "schema": "w01_speed_reference_kernel_v1",
            "prediction_speed_m_s": speed_m_s,
            "end_s": end_s,
            "native_cells": bins * round(fit.BIN_S / fit.NATIVE_S),
            "native_step_s": fit.NATIVE_S,
            "feedback_update_s": fit.OBSERVED_STEP_S,
            "frames": frames,
            "beta_position_s_inv2": beta[0],
            "beta_velocity_s_inv": beta[1],
            **provenance,
            "models": models,
            "forced_endpoints_m_s": [SPEEDS[0], SPEEDS[2]],
            "phase": "Match prescribed longitudinal travel after launch and physical time in preload.",
            "velocity": "Difference each variant's own positions over the old native half step.",
            "gp": {
                "phase_kernel": "C2 Wendland correlation in equivalent midpoint physical time",
                "speed_multiplier": "4*u*(1-u) with u normalized between the two endpoints",
                "training_step_s": TRAIN_STEP_S,
                "training_rows": rows,
                "support_radius_s": KERNEL_SUPPORT_S,
                "normalized_observation_nugget": NORMALIZED_NUGGET,
                "scope": "Fixed 2 us training stride and eight-stride support. One midpoint residual function."
            },
        }
        write_status(staging / "reference_kernel_receipt.json", receipt)
        if output.exists():
            raise FileExistsError(output)
        staging.rename(output)
    return receipt


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--training-root", type=Path, default=DEFAULT_TRAINING_ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--speed-m-s", type=float, required=True)
    parser.add_argument("--end-ms", type=float, default=90.0)
    args = parser.parse_args()
    receipt = fit_reference_variants(args.training_root, args.output, args.speed_m_s, args.end_ms)
    print(json.dumps(receipt, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
