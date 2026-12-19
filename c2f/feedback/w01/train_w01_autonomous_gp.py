"""Fit a local compact-kernel GP to the W01 physical 2-us force means."""

from argparse import ArgumentParser
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import struct

import numpy as np


W01 = Path("F:/Coarse-to-Fine/W01-C2F" if os.name == "nt" else "/mnt/f/Coarse-to-Fine/W01-C2F")
NOMINAL = W01 / "feedback_gp_90ms_01/inputs/correction_native.bin"
BINS = W01 / "averaging_diagnostic_20261119_01/labels/avg2us/interval_table.npz"
BIN_S = 2e-6
NATIVE_S = 0.5e-6
FORCE_DOF = 257
NODES = 403
SEGMENT_BINS = 256
MAX_STRIDE = 64
KERNEL_RADIUS = 4
NUGGET = 1e-12
MODEL_MAGIC = b"W01NGP1\0"
SOURCE_MAGIC = b"W01NCF2\0"
HEADER = struct.Struct("<8siiq")
DOF = struct.Struct("<iiiid")
SEGMENT_HEADER = struct.Struct("<qqqqq")


@dataclass
class Segment:
    start: int
    stop: int
    stride: int
    centers: np.ndarray
    alpha: np.ndarray


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_dofs(path, cells_required):
    with path.open("rb") as source:
        magic, nodes, dofs, cells = HEADER.unpack(source.read(HEADER.size))
        mapping = source.read(dofs * DOF.size)
    if (magic, nodes, dofs) != (SOURCE_MAGIC, NODES, FORCE_DOF) or cells < cells_required:
        raise ValueError("Unexpected W01 nominal correction header or horizon")
    if len(mapping) != dofs * DOF.size or path.stat().st_size != HEADER.size + len(mapping) + cells * (28 + 8 * dofs):
        raise ValueError("Invalid W01 nominal correction file size")
    slots = list(DOF.iter_unpack(mapping))
    if len({(node, axis) for node, _, axis, _, _ in slots}) != dofs or any(
        node <= 0 or native <= 0 or axis not in (0, 1) or role not in (1, 3)
        or not np.isfinite(mass) or mass <= 0
        for node, native, axis, role, mass in slots
    ):
        raise ValueError("Invalid W01 nominal correction DOF metadata")
    return mapping, cells


def load_means(path, count):
    with np.load(path, allow_pickle=False) as table:
        edges = table["edges_s"]
        values = table["force_n"]
    if (edges.ndim != 1 or values.shape != (len(edges) - 1, FORCE_DOF) or len(values) < count
            or not np.allclose(edges[:count+1], BIN_S * np.arange(count+1), rtol=0, atol=2e-15)
            or not np.isfinite(values[:count]).all()):
        raise ValueError("Invalid W01 2-us mean forces or clock")
    return values[:count].copy()


def wendland(r):
    taper = np.maximum(1. - r, 0.)
    return taper**4 * (1. + 4. * r)


def fit_segment(means, known, start, stop, stride):
    radius = KERNEL_RADIUS * stride
    halo_start = max(0, start - radius)
    halo_stop = min(len(means), stop + radius)
    knots = np.arange(halo_start, halo_stop, stride)
    centers = knots[known[knots]]
    if not len(centers):
        return None
    distances = np.abs(centers[:, None] - centers[None, :]) / radius
    covariance = wendland(distances)
    covariance.flat[::len(centers)+1] += NUGGET
    alpha = np.linalg.solve(covariance, means[centers])
    return Segment(start, stop, stride, centers, alpha)


def predict(segment, bins):
    centers = segment.centers
    nearest = np.searchsorted(centers, bins, side="right")
    result = np.zeros((len(bins), FORCE_DOF), dtype=np.float64)
    for shift in range(-KERNEL_RADIUS, KERNEL_RADIUS):
        indexes = nearest + shift
        inside = (0 <= indexes) & (indexes < len(centers))
        bins_inside = bins[inside]
        selected = indexes[inside]
        radius = KERNEL_RADIUS * segment.stride
        k = wendland(np.abs(bins_inside - centers[selected]) / radius)
        result[inside] += k[:, None] * segment.alpha[selected]
    return result


def fit(means, known, max_rms, max_peak):
    segments = []
    prediction = np.empty_like(means)
    for start in range(0, len(means), SEGMENT_BINS):
        stop = min(start+SEGMENT_BINS, len(means))
        bins = np.arange(start, stop)
        stride = MAX_STRIDE
        while stride:
            segment = fit_segment(means, known, start, stop, stride)
            if segment is not None:
                values = predict(segment, bins)
                residual = (values - means[bins])[known[bins]]
                if stride == 1 or not residual.size or (np.sqrt(np.mean(residual**2)) <= max_rms
                                   and np.max(np.abs(residual)) <= max_peak):
                    segments.append(segment)
                    prediction[bins] = values
                    break
            stride //= 2
        if not stride:
            raise ValueError(f"Insufficient GP centers near bin {start}")
    return segments, prediction


def metrics(reference, prediction, rows):
    expected = reference[rows]
    error = prediction[rows] - expected
    absolute = np.abs(error)
    rms = float(np.sqrt(np.mean(error**2)))
    truth_rms = float(np.sqrt(np.mean(expected**2)))
    return dict(bins=int(np.count_nonzero(rows)), rmse_n=rms,
                peak_component_error_n=float(np.max(absolute)), truth_rms_n=truth_rms,
                relative_rms=float(rms/truth_rms) if truth_rms else None)


def score(reference, prediction, rows):
    times = BIN_S * np.arange(len(reference))
    domains = {"all": rows, "76_to_90_ms": rows & (times >= .076) & (times < .09)}
    return {name: metrics(reference, prediction, mask) for name, mask in domains.items() if np.any(mask)}


def export_model(path, dof_data, segments, count):
    with path.open("xb") as stream:
        stream.write(HEADER.pack(MODEL_MAGIC, NODES, FORCE_DOF, count))
        stream.write(dof_data)
        stream.write(struct.pack("<dq", BIN_S, len(segments)))
        for segment in segments:
            centers = segment.centers
            if np.any(np.diff(centers) != segment.stride):
                raise ValueError("Only regularly spaced production GP centers can be exported")
            stream.write(SEGMENT_HEADER.pack(segment.start, segment.stop, int(centers[0]),
                                             segment.stride, len(centers)))
            segment.alpha.astype("<f8", copy=False).tofile(stream)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--nominal", type=Path, default=NOMINAL, help="Archived native force file for DOF metadata only")
    parser.add_argument("--bins", type=Path, default=BINS)
    parser.add_argument("--end-ms", default=90., type=float)
    parser.add_argument("--max-rms-n", default=.003, type=float)
    parser.add_argument("--max-peak-n", default=.08, type=float)
    args = parser.parse_args()
    if not (0 < args.end_ms <= 90 and np.isfinite(args.max_rms_n) and args.max_rms_n > 0
            and np.isfinite(args.max_peak_n) and args.max_peak_n > 0):
        parser.error("Require a positive horizon through 90 ms and positive finite tolerances")
    count = round(args.end_ms * 1e-3 / BIN_S)
    if count < 20 or abs(count * BIN_S - args.end_ms*1e-3) > 1e-15:
        parser.error("End time must align with a 2-us physical bin and span at least 20 bins")
    if args.model.resolve() == args.report.resolve() or any(p.exists() for p in (args.model, args.report)):
        parser.error("Use distinct new paths for the model and report")

    native_cells = count * round(BIN_S / NATIVE_S)
    mapping, source_cells = load_dofs(args.nominal, native_cells)
    means = load_means(args.bins, count)
    bins = np.arange(count)
    known = np.ones(count, dtype=bool)
    limits = (args.max_rms_n, args.max_peak_n)
    segments, prediction = fit(means, known, *limits)
    training = score(means, prediction, known)
    for name, values in training.items():
        if values["rmse_n"] > args.max_rms_n or values["peak_component_error_n"] > args.max_peak_n:
            raise ValueError(f"The exported nominal GP does not meet the force-fit limits in {name}")
    print(f"Production GP: {len(segments)} segments, {sum(len(s.centers) for s in segments)} coefficients per DOF", flush=True)

    held_out = {}
    folds = {"isolated_2us_bins": bins % 11 == 5, "contiguous_8us_gaps": (bins % 67 >= 13) & (bins % 67 < 17)}
    for name, omitted in folds.items():
        _, held_prediction = fit(means, ~omitted, *limits)
        held_out[name] = score(means, held_prediction, omitted)
        print(f"{name}: {held_out[name]['all']['rmse_n']:.6g} N RMSE", flush=True)

    export_model(args.model, mapping, segments, count)
    counts = {str(stride): sum(s.stride == stride for s in segments)
              for stride in sorted({s.stride for s in segments})}
    model_bytes = args.model.stat().st_size
    result = {"model": str(args.model), "model_sha256": sha256(args.model), "model_bytes": model_bytes,
              "dense_truth_bytes": means.nbytes,
              "dense_truth_to_model_byte_ratio": means.nbytes / model_bytes,
              "definition": "Independent phase segments with a Wendland-C2 Gaussian-process posterior mean using a sparse regular set of inducing force labels and shared covariance across DOFs. The model stores posterior weights.",
              "source_bins": str(args.bins), "source_bins_sha256": sha256(args.bins), "mapping_source": str(args.nominal),
              "mapping_header_sha256": hashlib.sha256(mapping).hexdigest(), "source_native_cells": source_cells,
              "nominal_bin_s": BIN_S, "end_ms": args.end_ms, "nominal_bins": count, "native_cells": native_cells,
              "force_dofs": FORCE_DOF, "segment_bins": SEGMENT_BINS, "segment_counts_by_stride": counts,
              "max_interval_rms_n": args.max_rms_n, "max_interval_peak_n": args.max_peak_n,
              "same_W01_force_fit": training, "known_phase_holdouts": held_out,
              "validation_scope": "Holdout predictions and stride selection both exclude the listed isolated bins or contiguous gaps. All runs use the same known W01 phase horizon; no new trajectory or online dynamics were validated."}
    with args.report.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Wrote {args.model} and {args.report}", flush=True)


if __name__ == "__main__":
    main()
