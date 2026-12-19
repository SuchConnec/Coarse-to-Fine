"""Fit the W01 1.95 m/s trial using only the 1.90 and 2.00 m/s training cases."""

from argparse import ArgumentParser
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import struct

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from run_contact_stability_bound import DOF
from run_gp_feedback_pilot import AVG2, NATIVE, OBSERVED_STEP_S, QUARTER_STEP_S, TARGET, reference_file
from run_reference_feedback import REL, SOURCE_REPO, write_status
import train_w01_autonomous_gp as nominal


W01_OUTPUT = nominal.W01
DEFAULT_ROOT = W01_OUTPUT / "multicase_speed_01"
PREDICTION_SPEED = 1.95
TRAINING_SPEEDS = (1.90, 2.00)
SOURCE_DECK = SOURCE_REPO / REL / "replay_native_v02/matched_diag_01/r1_replay/CONTACT_0000.rad"
BETA_RECEIPT = Path(__file__).with_name("gp_feedback_pilot_result.json")
END_S = .09
MAX_RMS_N = .003
MAX_PEAK_N = .08
BIN_S, NATIVE_S = nominal.BIN_S, nominal.NATIVE_S
GP_HEADER = struct.Struct("<8siiqddd")


@dataclass(frozen=True)
class Case:
    speed: float
    target: Path
    native_force: Path
    bins: Path


def training_cases(data_root):
    slow = data_root / "speed_1p90"
    return (
        Case(TRAINING_SPEEDS[0], slow / "target_native_025/w01_target.bin",
             slow / "labels_native/correction_native.bin", slow / "force_bins/avg2us/interval_table.npz"),
        Case(TRAINING_SPEEDS[1], TARGET, NATIVE, AVG2.with_name("interval_table.npz")),
    )


def read_drive_curve(deck):
    lines = deck.read_text().splitlines()
    first = lines.index("/FUNCT/2") + 2
    stop = next(i for i in range(first, len(lines)) if lines[i].startswith("/"))
    curve = np.array([[float(row[:20]), float(row[20:40])] for row in lines[first:stop]])
    times, scale = curve.T
    if (len(times) < 3 or times[0] != 0 or scale[0] != 0 or scale[-1] != 1
            or not np.isfinite(curve).all() or np.any(np.diff(times) <= 0) or np.any(np.diff(scale) < 0)):
        raise ValueError("Invalid monotone W01 prescribed drive scaling table")
    return times, scale


class ProgressClock:
    def __init__(self, times, scale):
        self.times = times
        self.scale = scale
        dt = np.diff(times)
        self.slope = np.diff(scale) / dt
        self.progress = np.r_[0., np.cumsum(.5 * (scale[1:] + scale[:-1]) * dt)]
        self.start = times[np.searchsorted(self.progress, 0., side="right") - 1]

    def map(self, times, test_speed, training_speed):
        """Match the prescribed travel after launch and physical time before launch."""
        times = np.asarray(times, dtype=np.float64)
        if times.min() < self.times[0] or times.max() > self.times[-1]:
            raise ValueError("Prediction clock exceeds the prescribed drive definition")
        result = times.copy()
        moving = times > self.start
        if np.any(moving) and test_speed != training_speed:
            t = times[moving]
            i = np.minimum(np.searchsorted(self.times, t, side="right") - 1, len(self.slope) - 1)
            u = t - self.times[i]
            s = (self.progress[i] + u * (self.scale[i] + .5 * self.slope[i] * u))
            s *= test_speed / training_speed
            if s.max() > self.progress[-1]:
                raise ValueError("Training speed travel exceeds the prescribed drive definition")
            j = np.minimum(np.searchsorted(self.progress, s, side="right") - 1, len(self.slope) - 1)
            ds = s - self.progress[j]
            # Invert the integral of the piecewise-linear speed, using a form
            # that also works for constant speed and small positive ds.
            denom = self.scale[j] + np.sqrt(self.scale[j]**2 + 2 * self.slope[j] * ds)
            offset = np.divide(2 * ds, denom, out=np.zeros_like(ds), where=denom != 0)
            result[moving] = self.times[j] + offset
        return result


def read_force_bins(path):
    with np.load(path, allow_pickle=False) as table:
        edges = table["edges_s"]
        values = table["force_n"]
    if (edges.ndim != 1 or len(edges) < 2 or values.shape != (len(edges) - 1, nominal.FORCE_DOF)
            or edges[0] != 0 or np.any(np.diff(edges) <= 0) or not np.isfinite(edges).all()
            or not np.allclose(np.diff(edges)[:-1], BIN_S, rtol=0., atol=2e-15)
            or not np.isfinite(values).all()):
        raise ValueError(f"Invalid W01 training force bin table: {path}")
    return edges, values


def remap_force_means(edges, force, query):
    """Average each training piecewise-constant force over a warped bin window."""
    if query[0] < edges[0] or query[-1] > edges[-1] or np.any(np.diff(query) <= 0):
        raise ValueError("Predicted nominal-force windows exceed the training clock")
    widths = np.diff(query)
    first = np.searchsorted(edges, query[:-1], side="right") - 1
    last = np.searchsorted(edges, query[1:], side="left") - 1
    means = np.zeros((len(widths), force.shape[1]))
    for offset in range(int(np.max(last - first)) + 1):
        indices = first + offset
        active = indices <= last
        bins = indices[active]
        overlap = np.minimum(edges[bins + 1], query[1:][active]) - np.maximum(edges[bins], query[:-1][active])
        means[active] += (overlap / widths[active])[:, None] * force[bins]
    return means


def selected_reference(path, dofs, native_rows, end_s):
    nodes, states = reference_file(path)
    if len(states) != native_rows + 1 or end_s > states["tt"][-1]:
        raise ValueError(f"Reference and force clocks are inconsistent or too short: {path}")
    sample = np.linspace(0, len(states) - 1, 129, dtype=np.int64)
    clock = states[sample]
    if (not np.array_equal(clock["cycle"], sample)
            or not np.allclose(clock["tt"], sample * QUARTER_STEP_S, rtol=0., atol=3e-12)
            or not np.allclose(clock["dt2"], QUARTER_STEP_S, rtol=0., atol=1e-17)):
        raise ValueError(f"Expected a native quarter-microsecond clock: {path}")
    slots = {node_id: index for index, node_id in enumerate(nodes["id"])}
    selected = np.array([slots[node_id] for node_id in dofs["id"]])
    if not np.array_equal(nodes["role"][selected], dofs["role"]):
        raise ValueError(f"Reference and force degree-of-freedom roles disagree: {path}")
    return states["state"], selected, dofs["axis"], nodes


def sample_positions(reference, times):
    state, slots, axes, _ = reference
    index = times / QUARTER_STEP_S
    first = np.floor(index).astype(np.int64)
    if first.min() < 0 or index.max() > len(state) - 1:
        raise ValueError("Prediction query exceeds the training reference clock")
    last = np.minimum(first + 1, len(state) - 1)
    fraction = (index - first)[:, None]
    left = state[first[:, None], slots, axes]
    right = state[last[:, None], slots, axes]
    return left + fraction * (right - left)


def export_feedback(path, frames, beta, references, map_times, weights):
    with path.open("xb") as stream:
        stream.write(GP_HEADER.pack(b"W01GPA1\0", nominal.NODES, 256, frames, OBSERVED_STEP_S, *beta))
        for start in range(0, frames, 2048):
            time = OBSERVED_STEP_S * np.arange(start, min(start + 2048, frames))
            times = np.column_stack((np.maximum(0., time - NATIVE_S), time)).ravel()
            q = sum(weight * sample_positions(reference, mapper(times))
                    for reference, mapper, weight in zip(references, map_times, weights))
            current = q[1::2]
            vminus = (current - q[::2]) / NATIVE_S
            if not np.isfinite(q).all() or not np.isfinite(vminus).all():
                raise ValueError("Predicted feedback reference is not finite")
            # A predicted reference can serve as the controller's anchor with zero bias.
            np.column_stack((time, current, vminus, np.zeros_like(current))).astype("<f8", copy=False).tofile(stream)


def model_receipt(path):
    return {"path": str(path), "sha256": nominal.sha256(path), "size_bytes": path.stat().st_size}


def fit_speed_surrogates(cases, prediction_speed, output, curve, beta, end_s=END_S):
    if len(cases) != 2 or not 0 < cases[0].speed < prediction_speed < cases[1].speed:
        raise ValueError("The held-out prediction speed must fall strictly inside the two training speeds")
    count = round(end_s / BIN_S)
    native_cells = count * round(BIN_S / NATIVE_S)
    if count < 20 or end_s > END_S or not math.isclose(count * BIN_S, end_s, rel_tol=0, abs_tol=1e-15):
        raise ValueError("Prediction horizon must span at least 20 bins and align to 2 µs through 90 ms")
    if output.exists():
        raise FileExistsError(f"Select a new model output directory: {output}")
    if len(beta) != 2 or not np.isfinite(beta).all():
        raise ValueError("Missing frozen W01 feedback slopes")

    upper_weight = (prediction_speed - cases[0].speed) / (cases[1].speed - cases[0].speed)
    weights = (1. - upper_weight, upper_weight)
    clock = ProgressClock(*curve)
    map_times = [lambda times, speed=case.speed: clock.map(times, prediction_speed, speed) for case in cases]
    test_edges = BIN_S * np.arange(count + 1)
    predicted_force = np.zeros((count, nominal.FORCE_DOF))
    training = []
    references = []
    common_mapping = common_nodes = None
    for case, mapper, weight in zip(cases, map_times, weights):
        query = mapper(test_edges)
        mapping, rows = nominal.load_dofs(case.native_force, round(query[-1] / QUARTER_STEP_S))
        if common_mapping is not None and mapping != common_mapping:
            raise ValueError("Training force metadata differ under the fixed-mesh speed sweep")
        common_mapping = mapping
        dofs = np.frombuffer(mapping, dtype=DOF)
        free = dofs[dofs["role"] == 1]
        if len(free) != 256:
            raise ValueError("Expected 256 free wheel coordinates for GP feedback")
        reference = selected_reference(case.target, free, rows, query[-1])
        nodes = reference[-1]
        if common_nodes is not None and not np.array_equal(common_nodes, nodes):
            raise ValueError("Training reference node mapping differs across the fixed-mesh sweep")
        common_nodes = nodes
        references.append(reference)
        edges, force = read_force_bins(case.bins)
        predicted_force += weight * remap_force_means(edges, force, query)
        # The force table is read only for DOF metadata and native clock extent.
        training.append({"speed_m_s": case.speed, "weight": weight, "max_query_time_s": float(query[-1]),
                         "target": model_receipt(case.target), "nominal_bins": model_receipt(case.bins),
                         "force_metadata_source": str(case.native_force), "source_native_cells": rows})

    known = np.ones(count, dtype=bool)
    segments, approximated_force = nominal.fit(predicted_force, known, MAX_RMS_N, MAX_PEAK_N)
    export_fit = nominal.metrics(predicted_force, approximated_force, known)
    if export_fit["rmse_n"] > MAX_RMS_N or export_fit["peak_component_error_n"] > MAX_PEAK_N:
        raise ValueError("Nominal GP export is not sufficiently faithful to the predicted bins")

    output.mkdir(parents=True, exist_ok=False)
    nominal_path = output / "w01_nominal_gp.bin"
    feedback_path = output / "w01_gp_model.bin"
    nominal.export_model(nominal_path, common_mapping, segments, count)
    frames = native_cells // round(OBSERVED_STEP_S / NATIVE_S)
    export_feedback(feedback_path, frames, beta, references, map_times, weights)
    result = {
        "schema": "w01_speed_surrogates_v1", "prediction_speed_m_s": prediction_speed,
        "training": training, "native_cells": native_cells, "end_s": end_s,
        "nominal_bin_s": BIN_S, "native_step_s": NATIVE_S, "feedback_update_s": OBSERVED_STEP_S,
        "models": {"nominal": model_receipt(nominal_path), "feedback": model_receipt(feedback_path)},
        "alignment": "Same physical time in preload. Afterwards, match prescribed longitudinal travel by integrating /FUNCT/2.",
        "cross_speed_method": "Linear interpolation between two training speeds at common prescribed progress.",
        "nominal_resampling": "Average training piecewise-constant 2-us forces over each progress-mapped query window.",
        "nominal_export_fit_against_predicted_bins": export_fit,
        "feedback_target": "Interpolate training F2 positions at common progress and restagger velocities by differencing on the 0.5-us prediction clock.",
        "beta_position_s_inv2": beta[0], "beta_velocity_s_inv": beta[1],
        "feedback_bias": "Zero. Feedback uses the predicted F2 target as the stored reference.",
    }
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.data_root.resolve()
    output = args.output.resolve() if args.output is not None else root / "speed_1p95_models"
    training = json.loads(BETA_RECEIPT.read_text(encoding="utf-8"))
    beta = (training["linear_gp_beta_q_s2"], training["linear_gp_beta_v_s1"])
    receipt = fit_speed_surrogates(training_cases(root), PREDICTION_SPEED, output, read_drive_curve(SOURCE_DECK), beta)
    receipt.update(drive_deck=model_receipt(SOURCE_DECK), feedback_beta_training=model_receipt(BETA_RECEIPT))
    write_status(output / "fit_receipt.json", receipt)
    print(json.dumps(receipt, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
