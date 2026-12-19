"""Load only audited W01 short-window recovery labels from native ledgers."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from run_reference_feedback import sha256
from w01_recovery_scoring import (
    CLOCK_ATOL, STEP, STRIDE, _map_applied, _native_metadata, _observers, _recovery_trace,
)


SIGNS = ("zero", "plus", "minus")


def _audited_window(archive, nominal_path):
    status = json.loads((archive / "status.json").read_text(encoding="utf-8"))
    score_path = archive / "recovery_score.json"
    score = json.loads(score_path.read_text(encoding="utf-8"))
    label_check = score["recovery_label_check"]
    pulse = status["pulse_cycle"]
    start = status["active_start"]
    stop = status["active_stop"]
    end = status["end_cycle"]
    if (status["phase"] != "scored" or status["speed_m_s"] != 2.0
            or status["native_step_s"] != STEP or status["feedback_update_s"] != STEP * STRIDE
            or status["nominal_model"]["sha256"] != sha256(nominal_path)
            or not 0 <= pulse < start < stop < end or start % STRIDE or stop % STRIDE
            or (pulse, start, stop, end) != tuple(score[k] for k in (
                "pulse_cycle", "active_start", "active_stop", "score_end_cycle_exclusive"))
            or score["identical_observed_prefix_through_pulse"] is not True
            or label_check["both_signs_candidate_for_review"] is not True
            or any(label_check["signs"][sign]["candidate_for_review"] is not True
                   for sign in ("plus", "minus"))):
        raise ValueError("Expected a completed, matched and accepted 2.00 m/s recovery pilot")

    for sign in SIGNS:
        if score["branch_points"][sign]["observed_first_candidate_state"] is not True:
            raise ValueError(f"{sign}: missing matched coarse state at the first recovery update")
        for mode in ("fixed", "recovery"):
            name = f"{sign}_{mode}"
            lane = score["lanes"][name]
            audit = score["force_audit"][name]
            run = score["native_runs"][name]
            tolerance = audit["tolerance_n"]
            if (run["normal_termination"] is not True or run["returncode"] != 0
                    or lane["guard_fired"] is not False or lane["applied_cells"] != end
                    or audit["compared_cells"] != end
                    or not 0.0 < tolerance <= 1e-7
                    or any(not 0.0 <= audit[key] <= tolerance for key in (
                        "outside_window_difference_n", "pre_pulse_difference_n",
                        "active_reconstruction_error_n"))
                    or abs(audit["verified_pulse_force_n"] - audit["expected_pulse_force_n"]) > tolerance):
                raise ValueError(f"{name}: archive did not pass the force and completion checks")
    return start, stop, end, score, sha256(score_path), status["speed_m_s"]


def load_training_window(archive, nominal_path):
    """Return q, v and actual extra force [N] ordered as zero, plus, minus × update × DOF.

    q is the coarse pre-step position and v is its native old half-step velocity.
    Force is recovery-lane native applied force minus same-sign fixed-lane force.
    Both lanes share nominal GP and the signed pulse. The pulse predates every row.
    Only the even update cells are returned after auditing their two-cell hold.
    This function does not access a fine trajectory or extrapolation cases.
    """
    archive, nominal_path = Path(archive), Path(nominal_path)
    start, stop, end, score, score_sha, speed = _audited_window(archive, nominal_path)
    nominal_bytes, metadata, _ = _native_metadata(nominal_path, b"W01NGP1\0")
    free = np.array([i for i, row in enumerate(metadata) if row[3] == 1])
    locked = np.array([i for i, row in enumerate(metadata) if row[3] != 1])
    coordinates = [(metadata[i][0], metadata[i][2]) for i in free]
    mass = np.array([metadata[i][4] for i in free], dtype=np.float64)
    cycles = np.arange(start, stop, STRIDE)
    time = cycles * STEP
    observers = cycles // STRIDE
    shape = (len(SIGNS), len(cycles), len(free))
    q = np.empty(shape)
    v = np.empty(shape)
    force = np.empty(shape)

    for j, sign in enumerate(SIGNS):
        recovery_name = f"{sign}_recovery"
        recovery_dir = archive / recovery_name
        fixed_dir = archive / f"{sign}_fixed"
        table, node_map, columns = _observers(recovery_dir, coordinates)
        fixed_table, fixed_node_map, _ = _observers(fixed_dir, coordinates)
        if (len(table) <= observers[-1] or len(fixed_table) <= observers[-1]
                or node_map != fixed_node_map
                or not np.array_equal(table[observers[0]], fixed_table[observers[0]])
                or not np.allclose(table[observers, 0], time, rtol=0.0, atol=CLOCK_ATOL)):
            raise ValueError(f"{sign}: coarse observations no longer match their branch or clock")

        actual = _map_applied(recovery_dir / "w01_native_applied.bin", nominal_bytes)
        fixed = _map_applied(fixed_dir / "w01_native_applied.bin", nominal_bytes)
        if len(actual) != end or len(fixed) != end:
            raise ValueError(f"{sign}: native ledger length differs from the scored run")
        teacher = _recovery_trace(recovery_dir / "w01_recovery_applied.bin", start, stop, end)
        difference = actual["force"][start:stop] - fixed["force"][start:stop]
        tolerance = score["force_audit"][recovery_name]["tolerance_n"] + score["force_audit"][
            f"{sign}_fixed"]["tolerance_n"]
        if (not np.isfinite(difference).all() or len(teacher) != len(cycles)
                or np.max(np.abs(difference[:, free] - np.repeat(teacher["force"], STRIDE, axis=0))) > tolerance
                or np.max(np.abs(difference[:, locked])) > tolerance):
            raise ValueError(f"{sign}: native applied force disagrees with the held teacher")
        q[j] = table[np.ix_(observers, columns)]
        v[j] = table[np.ix_(observers, columns + 2)]
        force[j] = difference[::STRIDE, free]
    if not np.isfinite(q).all() or not np.isfinite(v).all():
        raise ValueError("Nonfinite coarse recovery state")
    node, axis = np.asarray(coordinates).T.copy()
    return {
        "signs": SIGNS, "speed_m_s": speed, "cycles": cycles, "time_s": time,
        "q": q, "v": v, "force": force, "mass": mass, "node": node, "axis": axis,
        "score_sha256": score_sha,
    }
