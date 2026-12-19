"""Select W01 speeds from training-only uncertainty in the explicit reference."""

from functools import lru_cache, partial
from pathlib import Path

import numpy as np

from calibrate_w01_speed_kernel import (
    DEFAULT_GROUPS, DEFAULT_SAMPLES, NUGGET, calibrate_speed_kernel, snapshot_phases,
)
from conditional_phase_gp import _Kriging, _matern
from fit_w01_grid_conditional_force_gp import (
    PHASE_SPEED, STEP, native_layout, read_dofs, read_json, read_target, speed_case,
)
from fit_w01_speed_surrogates import ProgressClock, read_drive_curve, sample_positions
from run_reference_feedback import sha256


DOMAIN = (1.70, 2.20)
PRIORITY_INTERVALS = ((1.73, 1.85), (2.05, 2.17))
FIRST_BATCH = frozenset((1.70, 1.73, 2.17, 2.20))
WING_SPACING = 0.030
DEFAULT_MOTION = (Path(__file__).resolve().parent / "runs/direct_intercept_speed_cohort_20261125_r02"
                  / "active_sampling/motion_revision_007/motion_calibration.json")


def aligned_snapshot(reference, rest, curve, speed, phase_points, receipt):
    phase = np.asarray(phase_points)
    clock = ProgressClock(*curve.T)
    times = clock.map(phase, PHASE_SPEED, speed)
    old = clock.map(np.maximum(phase - STEP, 0.), PHASE_SPEED, speed)
    if times[-1] > receipt["last_audited_s"] + 1e-13:
        raise ValueError(f"Training target at {speed:g} m/s ends before its last calibration query")
    q = sample_positions(reference, times)
    canonical_v = (q - sample_positions(reference, old)) / STEP
    return np.column_stack((q - rest, canonical_v)), curve, dict(receipt, last_required_s=float(times[-1]))


@lru_cache(maxsize=64)
def read_snapshot(case, speed, phase_points, file_versions):
    """Read the audited target at sparse canonical phases, in outer-node XY order."""
    # file_versions invalidates the process-local snapshot if a source gets reissued.
    coarse = case / "coarse_r1"
    target = case / "target_r1_025/w01_target.bin"
    audit = read_json(target.with_name("target_audit.json"))
    force = read_json(case / "labels_r1/independent_audit.json")
    bins = read_json(case / "force_bins_r1/labels.json")["avg2us"]
    geometry = read_json(coarse / "geometry.json")
    if (geometry["level"] != "C64R1" or geometry["drive_speed_mps"] != speed
            or not audit["passed"] or audit["speed_m_s"] != speed or not force["passed"]
            or force["speed_m_s"] != speed or audit["bytes"] != target.stat().st_size
            or not audit["sha256"] == force["target"]["sha256"] == bins["target_sha256"]
            or force["labels"]["sha256"] != bins["source_sha256"]):
        raise ValueError(f"Reference acquisition requires an accepted C64R1 label and target for {case}")
    curve = np.column_stack(read_drive_curve(coarse / "CONTACT_0000.rad"))
    dofs, cells = read_dofs(case / "labels_r1/correction_native.bin", 129, geometry["nodes"])
    nodes, states = read_target(target, geometry["nodes"], len(geometry["wheel_nodes"]) + 1, cells)
    moving, slots, axes = native_layout(dofs, nodes, geometry, coarse / "node_mapping.csv")
    order = np.lexsort((axes, moving["id"][slots]))
    slots, axes = slots[order], axes[order]
    reference = (states["state"], slots, axes, moving)
    rest = moving["q0"][slots, axes]
    receipt = dict(speed_m_s=speed, target_audit=str(target.with_name("target_audit.json")),
                   audited_target_sha256=audit["sha256"],
                   last_audited_s=audit["last_capture_tt_s"])
    return aligned_snapshot(reference, rest, curve, speed, phase_points, receipt)


@lru_cache(maxsize=64)
def read_compact_snapshot(case, speed, phase_points, file_versions):
    from compact_w01_donor import compact_reference

    # Use the same ID/axis order as the full-source acquisition snapshot.
    reference, rest, curve, source = compact_reference(case, speed, order="id")
    receipt = dict(source, audited_target_sha256=source["sha256"], last_audited_s=source["last_capture_s"])
    return aligned_snapshot(reference, rest, curve, speed, phase_points, receipt)


def reference_snapshot(case, speed, phase, expected_curve):
    from compact_w01_donor import compact_file_versions, is_compact_case

    # Only the sparse training snapshots stay in memory between adaptive batches.
    if is_compact_case(case):
        versions = compact_file_versions(case)
        values, curve, receipt = read_compact_snapshot(case, speed, tuple(phase), versions)
        if compact_file_versions(case) != versions:
            raise RuntimeError(f"Compact training data changed while sampling {case}")
    else:
        files = ("target_r1_025/w01_target.bin", "target_r1_025/target_audit.json",
                 "labels_r1/correction_native.bin", "labels_r1/independent_audit.json",
                 "force_bins_r1/labels.json", "coarse_r1/geometry.json",
                 "coarse_r1/CONTACT_0000.rad", "coarse_r1/node_mapping.csv")
        stats = [(case / name).stat() for name in files]
        versions = tuple((st.st_size, st.st_mtime_ns, st.st_ino) for st in stats)
        values, curve, receipt = read_snapshot(case, speed, tuple(phase), versions)
    if expected_curve is not None and not np.array_equal(curve, expected_curve):
        raise ValueError(f"The prescribed drive law differs for {case}")
    return values, curve, receipt


def motion_weights(manifest, allowed):
    path = Path(manifest.get("acquisition_motion_receipt", DEFAULT_MOTION))
    receipt = read_json(path)
    speeds = {*receipt["training_speeds_m_s"], receipt["training_fold_left_out_m_s"]}
    weights = receipt["group_weights"]
    if (receipt["schema"] != "w01-active-motion-training-loo-v1" or not receipt["completed_90ms"]
            or not speeds <= allowed or set(weights) != set(DEFAULT_GROUPS)
            or not all(np.isfinite(w) and w >= 0 for w in weights.values())
            or not np.isclose(sum(weights.values()), 1.)):
        raise ValueError(f"Invalid training-only motion phase weights: {path}")
    return weights, dict(path=str(path), sha256=sha256(path), prior_lane="direct_intercept",
                         training_fold_left_out_m_s=receipt["training_fold_left_out_m_s"],
                         phase_weights=weights)


def widest_priority_subgaps(known, eligible):
    """Return eligible indices in the widest bracket above the target spacing, with its actual bounds."""
    known = np.sort(known)
    # A failed attempt consumes budget but does not bracket an interval. Within
    # a batch, each provisionally selected point conditions the next decision.
    right = np.searchsorted(known, eligible)
    interior = np.zeros(len(eligible), dtype=bool)
    for lo, hi in PRIORITY_INTERVALS:
        interior |= (eligible > lo) & (eligible < hi)
    indices = np.flatnonzero(interior & (right > 0) & (right < len(known)))
    if not len(indices):
        return {}
    lower = known[right[indices] - 1]
    upper = known[right[indices]]
    widths = upper - lower
    widest = widths.max()
    if widest <= WING_SPACING + 1e-12:
        return {}
    return {int(index): [float(lo), float(hi)] for index, lo, hi, width in zip(indices, lower, upper, widths)
            if abs(width - widest) <= 1e-12}


def propose(data, manifest, observed, candidates, count, *, attempted=None, reserved_development=()):
    """Select up to count unused speeds from the remaining expansion budget.

    Attempted training cases include physical skips. Prospective development
    cases consume a speed slot and are excluded from training and selection.
    """
    observed, candidates = sorted(observed), sorted(candidates)
    initial = set(manifest["inherited_training_speeds_m_s"])
    pool = set(manifest["candidate_training_speeds_m_s"])
    queries = sorted(manifest["expansion_test_speeds_m_s"])
    development = set(reserved_development) | set(manifest.get("prospective_development_speeds_m_s", ()))
    training_pool = pool - development
    frozen_holdouts = set(manifest["inherited_reserved_speeds_m_s"]) | set(queries)
    excluded = frozen_holdouts | development
    eligible = set(candidates)
    spent = training_pool - eligible if attempted is None else set(attempted)
    budget = min(24, manifest["new_training_budget"])
    training_budget = budget - len(development)
    left, right = min(initial), max(initial)
    if (not initial <= set(observed) <= initial | spent
            or spent & eligible or spent | eligible != training_pool
            or (initial | training_pool) & excluded or development & frozen_holdouts
            or any(left <= s <= right for s in training_pool | development)
            or len(set(observed)) != len(observed)
            or len(set(candidates)) != len(candidates) or set(observed) & set(candidates)
            or not all(DOMAIN[0] <= s <= DOMAIN[1] for s in (*observed, *candidates))
            or not set(DOMAIN) <= training_pool or count < 1 or not candidates or not queries):
        raise ValueError("Expected distinct observed and candidate training speeds inside the frozen W01 domain")
    if len(spent) >= training_budget:
        raise ValueError("The W01 expansion attempt budget is exhausted")
    anchors, coverage_unavailable = [], []
    for side, boundary, bound, bracketed, eligible in (
            ("lower", DOMAIN[0], queries[0], observed[0] < queries[0], candidates[0] < queries[0]),
            ("upper", DOMAIN[1], queries[-1], observed[-1] > queries[-1], candidates[-1] > queries[-1])):
        if boundary in candidates:
            anchors.append((boundary, "boundary_anchor"))
        elif not bracketed and eligible:
            candidate = candidates[0] if side == "lower" else candidates[-1]
            anchors.append((candidate, "restore_interpolation_coverage"))
        elif not bracketed:
            coverage_unavailable.append(dict(side=side, requested_query_m_s=bound,
                                             reason="No unattempted candidate beyond this query speed"))
    count = min(count, len(candidates), training_budget - len(spent))
    if count < len(anchors):
        if not spent:
            raise ValueError("The first batch needs capacity for both unobserved domain boundaries")
        for speed, _ in anchors[count:]:
            side = "lower" if speed < queries[0] else "upper"
            query = queries[0] if side == "lower" else queries[-1]
            coverage_unavailable.append(dict(side=side, requested_query_m_s=query,
                                             reason="Insufficient remaining attempt budget for a coverage anchor"))

    phase = snapshot_phases(DEFAULT_GROUPS, DEFAULT_SAMPLES)
    rows, sources = [], []
    curve = None
    for speed in observed:
        values, curve, source = reference_snapshot(Path(data) / "cases" / speed_case(speed), speed, phase, curve)
        rows.append(values)
        sources.append(source)
    fields = {"reference_displacement_m": slice(0, 128), "canonical_reference_velocity_m_s": slice(128, 256)}
    calibration = calibrate_speed_kernel(observed, phase, np.stack(rows), feature_groups=fields)
    weights, prior = motion_weights(manifest, set(observed))

    # Keep the deployment measure fixed when a candidate is added or removed.
    # The 101-point trapezoidal rule integrates a uniform density on [1.70, 2.20].
    deployment = np.arange(1700, 2201, 5) / 1000.
    integration = np.ones(len(deployment))
    integration[[0, -1]] = .5
    integration /= integration.sum()
    points = np.union1d(deployment, candidates)
    quad = np.searchsorted(points, deployment)
    available = np.searchsorted(points, candidates)
    phase_models, covariances = {}, {}
    for group, values in calibration["groups"].items():
        length, scale = values["speed_length_m_s"], values["normalized_variance_scale"]
        gp = _Kriging(np.asarray(observed), partial(_matern, length=length), NUGGET)
        covariances[group] = gp.posterior(points)
        phase_models[group] = dict(speed_length_m_s=length, reference_variance_scale=scale,
                                   phase_weight=weights[group], combined_weight=weights[group] * scale)

    def integrated_variance():
        return float(sum(phase_models[g]["combined_weight"] * (integration @ np.maximum(c[quad, quad], 0.))
                         for g, c in covariances.items()))

    initial_variance = integrated_variance()
    selected = []
    known = list(observed)
    prioritize_gaps = FIRST_BATCH <= spent
    for rank in range(count):
        scores = np.zeros(len(available))
        for group, cov in covariances.items():
            columns = cov[np.ix_(quad, available)]
            denominator = np.maximum(cov[available, available], 0.) + NUGGET
            scores += phase_models[group]["combined_weight"] * (integration @ columns**2) / denominator
        gap = None
        if rank < len(anchors):
            target, reason = anchors[rank]
            i = int(np.flatnonzero(points[available] == target)[0])
        else:
            choices = widest_priority_subgaps(known, points[available]) if prioritize_gaps else {}
            if choices:
                indices = list(choices)
                i = indices[int(np.argmax(scores[indices]))]
                gap = choices[i]
                reason = "maximum_variance_reduction_in_widest_priority_subgap"
            else:
                i = int(np.argmax(scores))
                reason = "maximum_integrated_variance_reduction"
        chosen = available[i]
        before = integrated_variance()
        for cov in covariances.values():
            column = cov[:, chosen].copy()
            cov -= np.outer(column, column) / (max(cov[chosen, chosen], 0.) + NUGGET)
        after = integrated_variance()
        if not np.isclose(before - after, scores[i], rtol=1e-7, atol=max(1e-11, abs(before)*1e-11)):
            raise ArithmeticError("Integrated speed variance decrease disagrees with the posterior update")
        speed = float(points[chosen])
        known.append(speed)
        selected.append(dict(speed_m_s=speed, variance_reduction=float(scores[i]),
                             reason=reason, priority_subgap_m_s=gap,
                             integrated_variance_before=before, integrated_variance_after=after))
        available = np.delete(available, i)

    return dict(schema="w01-extended-reference-acquisition-v1", selected=selected,
                observed_training_speeds_m_s=observed, candidate_training_speeds_m_s=candidates,
                heldout_data_opened=False, excluded_speeds_m_s=sorted(excluded),
                attempted_before_batch_m_s=sorted(spent), expansion_budget=budget, new_training_budget=training_budget,
                reserved_development_speeds_m_s=sorted(development),
                priority_intervals_m_s=PRIORITY_INTERVALS, priority_spacing_threshold_m_s=WING_SPACING,
                priority_after_first_batch=prioritize_gaps,
                unavailable_interpolation_coverage=coverage_unavailable,
                deployment_speeds_m_s=deployment.tolist(), integration_weights=integration.tolist(),
                integrated_variance_before=initial_variance, integrated_variance_after=integrated_variance(),
                covariance="Affine-mean Matern 3/2 universal kriging, rank-one batch conditioning",
                variance_source="Interior leave-one-training-speed-out reference displacements and canonical-clock "
                                "0.5 us differences, equally normalized. Closed-loop phase weights from prior "
                                "training-only direct-intercept motion calibration.",
                canonical_phase_speed_m_s=PHASE_SPEED, snapshot_phase_s=phase.tolist(),
                phase_model=phase_models, motion_prior=prior, reference_calibration=calibration,
                audited_reference_sources=sources)
