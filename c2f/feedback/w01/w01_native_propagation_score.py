"""Score signed finite-horizon W01 C64R1 propagation on a held-out speed."""

import json
from pathlib import Path

import numpy as np

from run_w01_intercept_cohort import absolute_path
from score_w01_intercept_stage1 import reference
from score_w01_radial_grid import (
    BLOCK, CORRECTED_STEP_S, OBSERVER_S, TIME_ATOL_S, WINDOWS, lane_score, read_observer, summarize,
)


SPEED_M_S = 1.865
END_S = 0.09
CELLS = 180_000
FRAMES = 90_000
ORIGINAL = "archived_gp_pd"
ORACLE = "oracle_reference"
NO_PD = "gp_only"
PD_QUARTER = ("plus_quarter", "minus_quarter")
PD_EIGHTH = ("plus_eighth", "minus_eighth")
NO_PD_EIGHTH = ("gp_only_plus_eighth", "gp_only_minus_eighth")
LANES = (ORACLE, NO_PD, *PD_QUARTER, *PD_EIGHTH, *NO_PD_EIGHTH)
ARCHIVE = Path("F:/Coarse-to-Fine/W01-C2F")
ALPHA1 = ARCHIVE / "c64r1_wide_gp_pilot20_20261206_r01/rollouts/speed_1p865/explicit_reference"
F2 = ARCHIVE / "direct_intercept_speed_cohort_20261125_r02/cases/speed_1p865/scoring_halfstep_90ms/target.bin"
METRICS = ("position_rms_um", "velocity_rms_m_s",
           "peak_frame_position_rms_um", "peak_frame_velocity_rms_m_s")


def _json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _validate_lane(folder, state, original, inputs, name):
    if (state["phase"], state["mesh"], state["speed_m_s"], state["native_step_s"],
            state["planned_end_s"], state["planned_cells"], state["fine_target_staged"]) != (
            "exited", "C64R1", SPEED_M_S, CORRECTED_STEP_S, END_S, CELLS, False):
        raise ValueError(f"Unexpected W01 native setup or rollout still active: {folder}")
    if (state["origin"] != original["origin"] or state["engine"]["sha256"] != original["engine"]["sha256"]
            or state["nominal_model"]["sha256"] != original["nominal_model"]["sha256"]
            or (folder / "w01_force_cadence.cfg").read_text(encoding="ascii").split()
            != ["hold", "2", str(CELLS)]):
        raise ValueError(f"Restart, Engine, nominal GP or held-force cadence differs in {folder}")
    nominal_sha = inputs.get("nominal_model_sha256")
    affine_sha = inputs.get("model_sha256", {}).get(name)
    if name == ORIGINAL:
        affine_sha = inputs.get("archived_alpha1_sha256")
    if ((nominal_sha and state["nominal_model"]["sha256"] != nominal_sha)
            or (affine_sha and (state.get("affine_model") or {}).get("sha256") != affine_sha)):
        raise ValueError(f"The model recorded by the rollout differs from the preparation receipt: {folder}")
    if name == ORIGINAL or name == ORACLE or name in PD_QUARTER or name in PD_EIGHTH:
        model = state["affine_model"]
        gains = original["affine_model"]
        if any(model[key] != gains[key] for key in ("beta_q_s_inv2", "beta_v_s_inv", "update_s")):
            raise ValueError(f"The feedback gains or update interval differ in {folder}")
    elif name in NO_PD_EIGHTH or state.get("affine_model") is not None:
        model = state["affine_model"]
        if (model["beta_q_s_inv2"], model["beta_v_s_inv"], model["update_s"]) != (0.0, 0.0, OBSERVER_S):
            raise ValueError(f"The open-loop lane requires zero feedback gains: {folder}")


def _energy(values):
    return np.mean(np.sum(values.reshape(len(values), -1, 2, 2) ** 2, axis=-1), axis=1)


def _dot(left, right):
    return np.mean(np.sum((left * right).reshape(len(left), -1, 2, 2), axis=-1), axis=1)


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator > 0 else None


def _window_metrics(squared):
    return {window: summarize(squared, *bounds) for window, bounds in WINDOWS.items()}


def _source(observers, name):
    observer = observers[name]
    return len(observer.values), lambda a, z: observer.values[a:z, observer.columns]


def _linear_combination(observers, coefficients):
    # Combine signed inertial XY components at the same native material node and time.
    terms = [(weight, _source(observers, name)) for name, weight in coefficients.items()]

    def read(start, stop):
        return sum(weight * read_lane(start, stop) for weight, (_, read_lane) in terms)

    return min(count for _, (count, _) in terms), read


def _motion(source):
    count, read = source
    squared = np.empty((count, 2))
    for start in range(0, count, BLOCK):
        stop = min(count, start + BLOCK)
        squared[start:stop] = _energy(read(start, stop))
    return {"compared_frames": count, "windows": _window_metrics(squared)}


def _compare(candidate, reference_value, candidate_label, reference_label):
    count = min(candidate[0], reference_value[0])
    candidate_squared, reference_squared, error_squared, product = np.empty((4, count, 2))
    for start in range(0, count, BLOCK):
        stop = min(count, start + BLOCK)
        measured = candidate[1](start, stop)
        comparator = reference_value[1](start, stop)
        candidate_squared[start:stop] = _energy(measured)
        reference_squared[start:stop] = _energy(comparator)
        error_squared[start:stop] = _energy(measured - comparator)
        product[start:stop] = _dot(measured, comparator)

    results = {}
    for window, (start, end) in WINDOWS.items():
        actual = summarize(candidate_squared, start, end)
        expected = summarize(reference_squared, start, end)
        discrepancy = summarize(error_squared, start, end)
        comparison = {candidate_label: actual, reference_label: expected, "difference": discrepancy}
        if actual["frames"]:
            rows = slice(start, min(end, count))
            norms = np.sqrt(np.sum(candidate_squared[rows], axis=0) * np.sum(reference_squared[rows], axis=0))
            comparison.update(
                candidate_to_reference_ratio={key: _ratio(actual[key], expected[key]) for key in METRICS},
                difference_to_reference_ratio={key: _ratio(discrepancy[key], expected[key]) for key in METRICS},
                signed_cosine_similarity={
                    field: _ratio(np.sum(product[rows, index]), norms[index])
                    for index, field in enumerate(("position", "velocity"))
                },
            )
        results[window] = comparison
    return {"compared_frames": count, "windows": results}


def _central_response(observers, pair, amplitude):
    plus, minus = pair
    return _linear_combination(observers, {plus: 1 / (2 * amplitude), minus: -1 / (2 * amplitude)})


def _even_defect(observers, pair, base):
    plus, minus = pair
    return _motion(_linear_combination(observers, {plus: 0.5, minus: 0.5, base: -1}))


def _contact_history(folder):
    path = folder / "otto_gpts_history.csv"
    try:
        rows = np.loadtxt(path, delimiter=",", skiprows=1, usecols=(0, 1, 3, 5), ndmin=2)
        if (not len(rows) or not np.isfinite(rows).all()
                or not np.array_equal(rows[:, 0], np.arange(len(rows)))
                or np.any(abs(rows[:, 1] - rows[:, 0] * CORRECTED_STEP_S) > TIME_ATOL_S)):
            raise ValueError("Contact records do not follow the complete native prefix clock")
    except (OSError, ValueError) as exc:
        return None, {"available": False, "reason": str(exc)}
    peak = int(np.argmax(rows[:, 3]))
    return rows, {"available": True, "native_rows": len(rows),
                  "peak_penetration_um": float(rows[peak, 3] * 1e6), "peak_time_ms": float(rows[peak, 1] * 1e3)}


def _contact_counts(left, right):
    if left is None or right is None:
        return None
    count = min(len(left), len(right))
    mismatch = np.flatnonzero(left[:count, 2] != right[:count, 2])
    return {
        "common_native_rows": count, "active_count_differs_rows": len(mismatch),
        "first_difference_ms": float(left[mismatch[0], 1] * 1e3) if len(mismatch) else None,
    }


def score(output: Path) -> dict:
    """Read exited rollouts and compare signed response on matching observer prefixes."""
    output = Path(output)
    inputs = _json(output / "propagation_inputs.json")
    archived = absolute_path(str(inputs.get("archived_alpha1_lane", ALPHA1)), output)
    target = absolute_path(str(inputs.get("f2_scoring_target", F2)), output)
    layout = target.parent.with_name("coarse_r2")
    receipt = _json(target.with_name("receipt.json"))
    audit = receipt["independent_audit"]
    target_sha = inputs.get("f2_scoring_target_sha256", receipt["target_sha256"])
    if ((receipt["purpose"], receipt["dt_s"], receipt["end_s"], receipt["native_cells"]) != (
            "heldout_offline_scoring_only", CORRECTED_STEP_S, END_S, CELLS
    ) or not audit["passed"] or not (target_sha == receipt["target_sha256"] == audit["sha256"])):
        raise ValueError(f"Expected the audited held-out 0.5 µs W01 F2 target: {target}")
    available, read_f2 = reference(target, layout, CORRECTED_STEP_S)
    if available != FRAMES:
        raise ValueError("The held-out F2 scoring target does not cover the frozen 90 ms window")

    folders = {ORIGINAL: archived, **{lane: output / "rollouts" / lane / "explicit_reference" for lane in LANES}}
    original = _json(archived / "status.json")
    observers, lanes, contact_rows, contact_summary, to_f2 = {}, {}, {}, {}, {}
    for lane, folder in folders.items():
        state = _json(folder / "status.json")
        _validate_lane(folder, state, original, inputs, lane)
        observer = read_observer(folder, "C64R1", CORRECTED_STEP_S)
        anchor = observers.get(ORIGINAL, observer)
        count = min(len(observer.values), len(anchor.values))
        if (observer.metadata["outer_node_ids"] != anchor.metadata["outer_node_ids"]
                or not np.array_equal(observer.values[:count, 0], anchor.values[:count, 0])
                or (count and not np.array_equal(
                    observer.values[0, observer.columns], anchor.values[0, anchor.columns]))):
            raise ValueError(f"Observer node order, initial state or exact native clock differs: {folder}")
        if len(observer.values) > FRAMES:
            raise ValueError(f"Unexpected samples beyond the 90 ms experiment: {folder}")
        observed, details = lane_score(observer, available, read_f2)
        complete = (observer.metadata["normal_termination"] and state["normal_termination"]
                    and state["completed_planned_force_cells"] and state["applied_force_cells"] == CELLS
                    and len(observed) == FRAMES)
        if state["normal_termination"] and not complete:
            raise ValueError(f"Normal termination without the full planned state and force clocks: {folder}")
        if lane == ORIGINAL and not complete:
            raise ValueError("The archived α=1 reference for the signed comparison must cover 90 ms")
        observers[lane] = observer
        lanes[lane] = dict(details, completed_90ms=complete, applied_force_cells=state["applied_force_cells"])
        to_f2[lane] = observed
        contact_rows[lane], contact_summary[lane] = _contact_history(folder)

    quarter = _central_response(observers, PD_QUARTER, 0.25)
    eighth = _central_response(observers, PD_EIGHTH, 0.125)
    no_pd_eighth = _central_response(observers, NO_PD_EIGHTH, 0.125)
    actual_alpha1 = _linear_combination(observers, {ORIGINAL: 1.0, ORACLE: -1.0})
    common_f2 = min(len(to_f2[lane]) for lane in (ORACLE, NO_PD, ORIGINAL))
    return {
        "schema": "w01-native-propagation-score-v1",
        "speed_m_s": SPEED_M_S, "planned_end_s": END_S, "native_step_s": CORRECTED_STEP_S,
        "observer_interval_s": OBSERVER_S, "pd_hold_native_steps": 2,
        "f2_target": str(target), "f2_target_sha256_in_archive_receipt": receipt["target_sha256"],
        "outer_node_ids": observers[ORIGINAL].metadata["outer_node_ids"],
        "scope": ("Held-out 1.865 m/s, same 64 free outer wheel material nodes, inertial XY vector RMS. "
                  "Positions and native old-half-step velocities are compared at the pre-step 1 µs observations. "
                  "A partial window only uses the observed common prefix."),
        "signed_response_definition": "(y_plus - y_minus)/(2*amplitude) on the aligned native XY histories",
        "alpha1_measured_delta_definition": "archived GP+PD trajectory minus oracle-reference PD trajectory",
        "lanes_to_f2": lanes,
        "common_f2_windows": {lane: _window_metrics(to_f2[lane][:common_f2]) for lane in (ORACLE, NO_PD, ORIGINAL)},
        "pd_derivative_convergence": _compare(quarter, eighth, "pd_quarter_slope", "pd_eighth_slope"),
        "pd_vs_no_pd_same_disturbance": _compare(eighth, no_pd_eighth, "pd_eighth_slope", "no_pd_eighth_slope"),
        "alpha1_prediction": _compare(eighth, actual_alpha1, "predicted_delta", "measured_delta"),
        "even_defect": {
            "definition": "(y_plus + y_minus)/2 - y_zero within the same feedback policy",
            "pd_quarter": _even_defect(observers, PD_QUARTER, ORACLE),
            "pd_eighth": _even_defect(observers, PD_EIGHTH, ORACLE),
            "no_pd_eighth": _even_defect(observers, NO_PD_EIGHTH, NO_PD),
        },
        "contact": {
            "scope": ("Native GPTS history exposes only the count of active contact quadrature points. "
                      "Matching counts do not certify matching active sets or a differentiable response."),
            "lanes": contact_summary,
            "pair_active_counts": {plus: _contact_counts(contact_rows[plus], contact_rows[minus])
                                   for plus, minus in (PD_QUARTER, PD_EIGHTH, NO_PD_EIGHTH)},
            "against_policy_base": {
                lane: _contact_counts(contact_rows[lane], contact_rows[base])
                for pair, base in ((PD_QUARTER, ORACLE), (PD_EIGHTH, ORACLE), (NO_PD_EIGHTH, NO_PD))
                for lane in pair
            },
        },
    }
