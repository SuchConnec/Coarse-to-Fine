"""Calibrate the W01 speed covariance by leaving out archived training speeds."""

from argparse import ArgumentParser
from functools import partial
from pathlib import Path

import numpy as np

from conditional_phase_gp import _Kriging, _matern
from fit_w01_grid_conditional_force_gp import (
    BETA_RECEIPT, COARSE_FOLDERS, PHASE_SPEED, UPDATE, ProgressClock, artifact, read_donor,
    read_json, streamed_training, write_status,
)


DEFAULT_GROUPS = {
    "preload": (0., .055),
    "approach": (.055, .076),
    "obstacle": (.076, .088),
    "late": (.088, .090),
}
DEFAULT_SAMPLES = {"preload": 64, "approach": 96, "obstacle": 192, "late": 48}
FROZEN_LENGTH = .05
NUGGET = 1e-10
PHASE_ATOL = 1e-13


def default_lengths(speeds):
    step = float(np.median(np.diff(speeds)))
    span = float(speeds[-1]-speeds[0])
    return np.unique(np.r_[FROZEN_LENGTH, step*np.array([.25, .5, 1., 1.5, 2., 3., 4., 6.]),
                           span*np.array([.5, 1., 2.])].round(9))


def speed_loo_operator(speeds, length, nugget=NUGGET):
    """Return universal-kriging LOO residual weights and observation variances."""
    model = _Kriging(speeds, partial(_matern, length=length), nugget)
    regression = model.precision_trend
    precision = model.solve(np.eye(len(speeds))) - regression@model.solve_trend(regression.T)
    precision = .5*(precision+precision.T)
    diagonal = np.diag(precision)
    if not np.isfinite(precision).all() or np.any(diagonal <= 0.):
        raise ValueError("Leave-one-speed-out precision is not positive on its diagonal")
    return precision/diagonal[:, None], 1./diagonal


def feature_moments(values, weights, trend, scale_floor):
    """Reduce a weighted field to a speed Gram matrix without storing LOO predictions."""
    width = values.shape[-1]
    weighted = (values*np.sqrt(weights)[None, :, None]).reshape(len(values), -1)
    divisor = width*weights.sum()
    amplitude2 = np.sum(weighted**2, axis=1)/divisor
    centered = weighted-weighted.mean(axis=0)
    gram = centered@centered.T/divisor
    train_count = len(gram)-1
    diagonal = np.diag(gram)
    # Trace and mean of the training-only speed submatrix of each fold.
    train_trace = gram.trace()-diagonal
    train_mean2 = (gram.sum()-2.*gram.sum(axis=1)+diagonal)/train_count**2
    train_variance = train_trace/train_count-train_mean2
    train_amplitude2 = np.maximum((amplitude2.sum()-amplitude2)/train_count, 0.)
    scale2 = np.maximum(np.maximum(train_variance, scale_floor**2*train_amplitude2), 1e-28)

    # Affine-trend kriging exactly annihilates the two trend columns. Removing
    # them before forming residual products avoids subtracting a large affine signal.
    trend_basis, _ = np.linalg.qr(trend, mode="reduced")
    detrended = centered-trend_basis@(trend_basis.T@centered)
    return detrended@detrended.T/divisor, scale2


def rms_by_field(operator, moments):
    raw2 = np.stack([np.maximum(np.einsum("ij,jk,ik->i", operator, gram, operator), 0.)
                     for gram, _ in moments])
    scale2 = np.stack([scale for _, scale in moments])
    return raw2, raw2/scale2


def select_length(speeds, candidates, operators, moments, feature_names, folds, tail_weight):
    records = []
    for length, (operator, variance) in zip(candidates, operators):
        raw2, scaled2 = rms_by_field(operator, moments)
        errors = np.sqrt(scaled2.mean(axis=0))
        median, upper = np.quantile(errors[folds], [.50, .90])
        robust = float(median+tail_weight*(upper-median))
        records.append((robust, float(length), raw2, scaled2, variance, errors))
    best = min(item[0] for item in records)
    tolerance = max(1e-12, best*1e-9)
    selected = min((item for item in records if item[0] <= best+tolerance),
                   key=lambda item: (abs(np.log(item[1]/FROZEN_LENGTH)), item[1]))
    objective, length, raw2, scaled2, variance, errors = selected
    field_reports = {key: dict(fold_rms=np.sqrt(raw).tolist(), fold_normalized_rms=np.sqrt(scaled).tolist(),
                               native_variance_scale=float(np.median(raw[folds]/variance[folds])))
                     for key, raw, scaled in zip(feature_names, raw2, scaled2)}
    return dict(speed_length_m_s=length, objective=objective,
                normalized_variance_scale=float(np.median(scaled2[:, folds].mean(axis=0)/variance[folds])),
                selection_curve=[dict(speed_length_m_s=row[1], objective=row[0]) for row in records],
                fold_normalized_rms=errors.tolist(), fold_unit_observation_variance=variance.tolist(),
                fields=field_reports,
                endpoint_normalized_rms={f"{speeds[i]:g}": float(errors[i]) for i in (0, len(speeds)-1)})


def calibrate_speed_kernel(speeds, phase_s, labels, *, groups=DEFAULT_GROUPS, feature_groups=None,
                           candidate_lengths=None, phase_weights=None, scale_floor=.05, tail_weight=.25,
                           score_endpoints=False, nugget=NUGGET):
    """Calibrate a speed kernel for each sampled phase interval without validation tracks.

    ``labels`` has shape ``[training_speed, physical_phase, output]``. ``feature_groups``
    may name disjoint column slices whose separately normalized errors get equal weight.
    The returned variance scale multiplies the unit speed posterior variance.
    """
    speeds, phase_s, labels = (np.asarray(value, dtype=float) for value in (speeds, phase_s, labels))
    if (speeds.ndim != 1 or len(speeds) < 5 or not np.isfinite(speeds).all() or np.any(speeds <= 0.)
            or np.any(np.diff(speeds) <= 0.) or phase_s.ndim != 1 or not len(phase_s)
            or not np.isfinite(phase_s).all() or np.any(np.diff(phase_s) <= 0.) or phase_s[0] < 0.
            or labels.ndim != 3 or labels.shape[:2] != (len(speeds), len(phase_s))
            or not labels.shape[2] or not np.isfinite(labels).all()):
        raise ValueError("Expected at least five ordered training speeds and finite [speed, phase, output] labels")
    if (not np.isfinite(scale_floor) or not 0. < scale_floor <= 1. or not np.isfinite(tail_weight)
            or not 0. <= tail_weight <= 1. or not np.isfinite(nugget) or nugget <= 0.):
        raise ValueError("Invalid LOO scoring weights, normalization floor or nugget")
    weights = np.ones(len(phase_s)) if phase_weights is None else np.asarray(phase_weights, dtype=float)
    if weights.shape != phase_s.shape or not np.isfinite(weights).all() or np.any(weights < 0.):
        raise ValueError("Physical-phase weights must be finite and nonnegative")
    candidates = default_lengths(speeds) if candidate_lengths is None else np.unique(candidate_lengths)
    if not len(candidates) or not np.isfinite(candidates).all() or np.any(candidates <= 0.):
        raise ValueError("Expected positive finite speed length-scale candidates")
    features = {"all": slice(None)} if feature_groups is None else dict(feature_groups)
    if not features or any(not isinstance(col, slice) or not len(range(*col.indices(labels.shape[2])))
                           for col in features.values()):
        raise ValueError("Each named physical field needs at least one output column")
    operators = [speed_loo_operator(speeds, length, nugget) for length in candidates]
    trend = np.column_stack((np.ones(len(speeds)), (speeds-speeds.mean())/np.ptp(speeds)))
    folds = slice(None) if score_endpoints else slice(1, -1)
    results = {}
    for name, (start, stop) in groups.items():
        if not np.isfinite(start) or not np.isfinite(stop) or not 0. <= start < stop:
            raise ValueError(f"Invalid phase group {name}")
        take = (phase_s >= start-PHASE_ATOL) & (phase_s < stop-PHASE_ATOL) & (weights > 0.)
        if not np.any(take):
            raise ValueError(f"No positively weighted training snapshots in {name}")
        moments = [feature_moments(labels[:, take, columns], weights[take], trend, scale_floor)
                   for columns in features.values()]
        results[name] = dict(phase_interval_s=[float(start), float(stop)], samples=int(take.sum()),
                             **select_length(speeds, candidates, operators, moments, features, folds, tail_weight))
    if not results:
        raise ValueError("At least one physical phase group is required")
    return dict(schema="w01_active_speed_kernel_calibration_v1", training_speeds_m_s=speeds.tolist(),
                heldout_data_opened=False, kernel="Matern 3/2", affine_speed_trend=True, nugget=nugget,
                candidate_lengths_m_s=candidates.tolist(), feature_groups={name: [col.start, col.stop, col.step]
                                                                          for name, col in features.items()},
                objective="Median normalized leave-one-speed-out RMS plus tail_weight times the 90th percentile spread",
                tail_weight=tail_weight, scale_floor_relative_to_train_amplitude=scale_floor,
                scale_fitted_per_fold_from_remaining_speeds=True, endpoints_scored_in_objective=bool(score_endpoints),
                groups=results)


def snapshot_phases(groups, samples):
    indices = []
    for name, (start, stop) in groups.items():
        count = int(samples[name] if isinstance(samples, dict) else samples)
        begin, end = (int(np.ceil(t/UPDATE-1e-9)) for t in (start, stop))
        if count < 2 or end <= begin:
            raise ValueError(f"Invalid snapshot count or physical coverage in {name}")
        indices.append(np.rint(np.linspace(begin, end-1, min(count, end-begin))).astype(np.int64))
    return np.unique(np.concatenate(indices))*UPDATE


def calibrate_dataset(data: Path, speeds: tuple[float, ...], *, grid="C64R1", artifact_dir=Path("."),
                      excluded_speeds=(), groups=DEFAULT_GROUPS, samples=DEFAULT_SAMPLES,
                      candidate_lengths=None, phase_speed=PHASE_SPEED, snapshot=None, gains=BETA_RECEIPT,
                      case_roots=None, **scoring_options):
    """Read only declared training cases from an audited W01 dataset and return a calibration receipt.

    ``case_roots`` optionally maps a training speed to an alternate dataset root with
    the same ``cases/speed_*`` layout. With ``snapshot=None`` this writes nothing.
    """
    speeds = tuple(sorted(float(value) for value in speeds))
    excluded_speeds = tuple(sorted(float(value) for value in excluded_speeds))
    case_roots = {} if case_roots is None else dict(case_roots)
    if (len(speeds) < 5 or len(set(speeds)) != len(speeds) or any(not np.isfinite(s) or s <= 0. for s in speeds)
            or set(speeds) & set(excluded_speeds) or not set(case_roots) <= set(speeds)
            or grid not in COARSE_FOLDERS or not np.isfinite(phase_speed) or phase_speed <= 0.):
        raise ValueError("Expected at least five distinct training speeds, disjoint from all excluded speeds")
    phase = snapshot_phases(groups, samples)
    gains = Path(gains).resolve()
    metadata = read_json(gains)
    beta = (metadata["linear_gp_beta_q_s2"], metadata["linear_gp_beta_v_s1"])
    if not all(np.isfinite(x) and x < 0. for x in beta):
        raise ValueError(f"Invalid frozen W01 affine gain receipt: {gains}")
    root = Path(data).resolve()
    relative = Path(artifact_dir)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Training artifact folder must be relative to each declared case")
    labels, provenance = [], []
    for speed in speeds:
        donor = read_donor(Path(case_roots.get(speed, root)).resolve(), grid, relative, speed)
        if not labels:
            first = donor
            clock = ProgressClock(*first.curve.T)
        elif (not np.array_equal(donor.dofs, first.dofs) or not np.array_equal(donor.target_nodes, first.target_nodes)
              or not np.array_equal(donor.curve, first.curve)
              or not np.isclose(donor.scales[1]/speed, first.scales[1]/first.speed, rtol=1e-12, atol=0.)):
            raise ValueError(f"Training case {speed:g} does not match the shared raw grid, mass ordering and drive law")
        loader, _, wheel, mass, _ = streamed_training([donor], phase, clock, phase_speed, beta)
        labels.append(loader(np.arange(len(phase)))[0])
        provenance.append(donor.provenance)
        del loader
    labels = np.stack(labels)
    dofs, axes = len(wheel), len(mass)
    features = {"nominal_force_n": slice(0, dofs), "reference_displacement_m": slice(dofs, dofs+axes),
                "direct_intercept_n": slice(dofs+axes, dofs+2*axes)}
    result = calibrate_speed_kernel(speeds, phase, labels, groups=groups, feature_groups=features,
                                    candidate_lengths=candidate_lengths, **scoring_options)
    result.update(grid=grid, excluded_speeds_m_s=list(excluded_speeds), canonical_phase_speed_m_s=phase_speed,
                  phase_coordinate="Physical time before drive, equal prescribed travel on the canonical speed clock thereafter",
                  phase_s=phase.tolist(), donor_receipts=provenance, gain_receipt=artifact(gains),
                  calibration_source=artifact(Path(__file__)))
    if snapshot is not None:
        path = Path(snapshot).resolve()
        with path.open("xb") as stream:
            np.savez_compressed(stream, speeds_m_s=speeds, phase_s=phase, labels=labels)
        result["snapshot"] = artifact(path)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New calibration receipt JSON")
    parser.add_argument("--grid", choices=tuple(COARSE_FOLDERS), default="C64R1")
    parser.add_argument("--artifact-dir", type=Path, default=Path("."))
    parser.add_argument("--train-speed", type=float, action="append", required=True)
    parser.add_argument("--exclude-speed", type=float, action="append", default=[])
    parser.add_argument("--length", type=float, action="append", help="Override automatic speed-length grid")
    parser.add_argument("--samples-per-group", type=int)
    parser.add_argument("--snapshot", type=Path, help="Optional new auditable training-snapshot NPZ")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    if args.snapshot is not None and args.snapshot.resolve() == output:
        raise ValueError("Calibration receipt and optional snapshot require different paths")
    if args.snapshot is not None and args.snapshot.exists():
        raise FileExistsError(args.snapshot)
    output.parent.mkdir(parents=True, exist_ok=True)
    result = calibrate_dataset(args.data, tuple(args.train_speed), grid=args.grid, artifact_dir=args.artifact_dir,
                               excluded_speeds=args.exclude_speed, candidate_lengths=args.length,
                               samples=DEFAULT_SAMPLES if args.samples_per_group is None else args.samples_per_group,
                               snapshot=args.snapshot)
    write_status(output, result)
    print(output, flush=True)


if __name__ == "__main__":
    main()
