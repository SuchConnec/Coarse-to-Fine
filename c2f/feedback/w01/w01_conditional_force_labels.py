"""Load actual W01 force and motion labels on the common drive-progress clock."""

import hashlib
import json
from pathlib import Path

import numpy as np

import fit_w01_speed_surrogates as speed_fit
from fit_w01_speed_surrogates import nominal
from prepare_w01_speed_target import native_times


TRAINING_ROOT = speed_fit.W01_OUTPUT / "multicase_speed_01_retry01"
TRAINING_SPEEDS = (1.90, 1.95, 2.00)
MIDPOINT = 1.95
UPDATE_S = speed_fit.OBSERVED_STEP_S
STEP = speed_fit.NATIVE_S
BIN_S = speed_fit.BIN_S
COORDS = 256
CHUNK = 1024


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checked_file(path, expected):
    receipt = speed_fit.model_receipt(path)
    if receipt["sha256"] != expected:
        raise ValueError(f"Frozen W01 archive hash changed: {path}")
    return receipt


def check_phase(values, name, *, allow_empty=False):
    values = np.asarray(values, dtype=np.float64)
    if (values.ndim != 1 or (len(values) == 0 and not allow_empty) or not np.isfinite(values).all()
            or (len(values) and values[0] < 0) or np.any(np.diff(values) <= 0)):
        raise ValueError(f"Expected a nonnegative increasing one-dimensional phase clock for {name}")
    return values


def read_label_header(path, allow_header_only):
    dof_bytes = nominal.FORCE_DOF * nominal.DOF.size
    with path.open("rb") as source:
        magic, nodes, count, cells = nominal.HEADER.unpack(source.read(nominal.HEADER.size))
        mapping = source.read(dof_bytes)
    expected_bytes = nominal.HEADER.size + dof_bytes + cells * (28 + 8 * nominal.FORCE_DOF)
    sizes = (expected_bytes, nominal.HEADER.size + dof_bytes) if allow_header_only else (expected_bytes,)
    if ((magic, nodes, count) != (nominal.SOURCE_MAGIC, nominal.NODES, nominal.FORCE_DOF)
            or cells < 1 or len(mapping) != dof_bytes or path.stat().st_size not in sizes):
        raise ValueError(f"Invalid W01 native label file or staged header: {path}")
    return mapping, cells


def donor_records(root, midpoint_bins, midpoint_dof_header):
    endpoints_path = root / "speed_1p95_models/fit_receipt.json"
    midpoint_path = root / "speed_1p95_cross_ablation_01/inputs/oracle_nominal/status.json"
    endpoints, midpoint = read_json(endpoints_path), read_json(midpoint_path)
    if (endpoints["schema"] != "w01_speed_surrogates_v1"
            or tuple(entry["speed_m_s"] for entry in endpoints["training"]) != speed_fit.TRAINING_SPEEDS
            or midpoint["phase"] != "complete" or midpoint["config"]["heldout_scenario"] != "speed_1p95"
            or midpoint["config"]["nominal_bin_s"] != BIN_S):
        raise ValueError("Expected the frozen two endpoints and audited 1.95 m/s native labels")
    gains = read_json(speed_fit.BETA_RECEIPT)
    beta = (gains["linear_gp_beta_q_s2"], gains["linear_gp_beta_v_s1"])
    if beta != (endpoints["beta_position_s_inv2"], endpoints["beta_velocity_s_inv"]):
        raise ValueError("Archived W01 fixed feedback slopes changed")
    sources = {
        "endpoint_fit_receipt": speed_fit.model_receipt(endpoints_path),
        "midpoint_inverse_receipt": speed_fit.model_receipt(midpoint_path),
        "drive_deck": checked_file(speed_fit.SOURCE_DECK, endpoints["drive_deck"]["sha256"]),
        "feedback_beta_training": checked_file(speed_fit.BETA_RECEIPT, endpoints["feedback_beta_training"]["sha256"]),
    }
    records = []
    mapping = None
    for case, old in zip(speed_fit.training_cases(root), endpoints["training"]):
        case_mapping, cells = nominal.load_dofs(case.native_force, 1)
        if mapping is not None and case_mapping != mapping:
            raise ValueError("Training endpoint DOF metadata differ")
        mapping = case_mapping
        records.append({"speed_m_s": case.speed, "target": checked_file(case.target, old["target"]["sha256"]),
                        "bins": checked_file(case.bins, old["nominal_bins"]["sha256"]),
                        "force_dof_source": str(case.native_force), "target_cells": cells,
                        "native_label_cells": cells})

    midpoint_target = root / "speed_1p95/target_native_025/w01_target.bin"
    target_audit_path = midpoint_target.with_name("target_audit.json")
    target_audit = read_json(target_audit_path)
    sources["midpoint_full_target_audit"] = checked_file(target_audit_path, midpoint["config"]["heldout_target_audit_sha256"])
    if (not target_audit["passed"] or not all(target_audit["checks"].values())
            or not midpoint["stages"]["labels"]["passed"]
            or target_audit["sha256"] != midpoint["config"]["heldout_target_sha256"]
            or midpoint["stages"]["target"]["source_sha256"] != target_audit["sha256"]):
        raise ValueError("The midpoint fine projection or inverse labeling audit did not pass")
    archived_bins = midpoint["stages"]["bins"]
    bins_path = Path(midpoint_bins) if midpoint_bins is not None else Path(archived_bins["bin_table"])
    staged_header = Path(midpoint_dof_header) if midpoint_dof_header is not None else bins_path.with_name("midpoint_dof_header.bin")
    header_path = staged_header if staged_header.is_file() else Path(midpoint["stages"]["labels"]["native_labels"])
    midpoint_mapping, label_cells = read_label_header(header_path, header_path == staged_header)
    if midpoint_mapping != mapping or label_cells != midpoint["stages"]["labels"]["native_cells"]:
        raise ValueError("The midpoint labels do not share the archived endpoint coordinates, masses, and extent")
    records.insert(1, {"speed_m_s": MIDPOINT, "target": checked_file(midpoint_target, target_audit["sha256"]),
                       "bins": checked_file(bins_path, archived_bins["bin_table_sha256"]),
                       "force_dof_source": str(header_path), "target_cells": target_audit["capture_cells"],
                       "native_label_cells": label_cells})
    return mapping, beta, sources, records


def sample_held_force(t, bins, boundary_time):
    """Sample linearly between adjacent native 1-us held-force means."""
    coordinate = t / UPDATE_S
    rounded = np.rint(coordinate)
    coordinate = np.where(np.abs(coordinate - rounded) <= 1e-7, rounded, coordinate)
    max_index = len(bins) * 2 - 1
    if len(t) and (coordinate[0] < 0 or coordinate[-1] > max_index):
        raise ValueError("Training phase crosses the available donor force-label coverage")
    left = np.floor(coordinate).astype(np.int64)
    right = np.minimum(left + 1, max_index)

    def rows(index):
        b = index // 2
        values = bins[b].copy()
        edge = (index > 0) & (index % 2 == 0)
        previous_fraction = (BIN_S * b[edge] - (boundary_time[b[edge]] - STEP / 2)) / STEP
        if not np.all((previous_fraction > 0) & (previous_fraction < 1)):
            raise ValueError("Invalid native 0.5-us step and 2-us interval overlap")
        values[edge] += 0.5 * previous_fraction[:, None] * (bins[b[edge] - 1] - bins[b[edge]])
        return values

    start = rows(left)
    return start + (coordinate - left)[:, None] * (rows(right) - start)


def fill_rows(out, phase, clock, speed, reference, anchor, mass, beta, bins, boundary_time):
    if not len(phase):
        return
    for begin in range(0, len(phase), CHUNK):
        stop = min(begin + CHUNK, len(phase))
        t = clock.map(phase[begin:stop], MIDPOINT, speed)
        force = sample_held_force(t, bins, boundary_time)
        q = speed_fit.sample_positions(reference, t)
        previous_q = speed_fit.sample_positions(reference, np.maximum(0, t - STEP))
        velocity = (q - previous_q) / STEP
        displacement = q - anchor
        direct_bias = force - mass * (beta[0] * displacement + beta[1] * velocity)
        out[begin:stop, :COORDS] = force
        out[begin:stop, COORDS:2 * COORDS] = displacement
        out[begin:stop, 2 * COORDS:] = direct_bias


def build_training(phase_core, phase_tail, *, training_root=TRAINING_ROOT, midpoint_bins=None, midpoint_dof_header=None):
    """Read three common-phase donors and endpoint-only tail without padding the midpoint."""
    phase_core = check_phase(phase_core, "three-donor core")
    phase_tail = check_phase(phase_tail, "two-donor tail", allow_empty=True)
    root = Path(training_root).resolve()
    mapping, beta, sources, records = donor_records(root, midpoint_bins, midpoint_dof_header)
    dofs = np.frombuffer(mapping, dtype=speed_fit.DOF)
    wheel = dofs["role"] == 1
    if np.count_nonzero(wheel) != COORDS or dofs[~wheel][0]["axis"] != 1:
        raise ValueError("Expected 256 free wheel axes and hub Y in the common W01 DOF mapping")
    mass = dofs["mass"][wheel]
    clock = speed_fit.ProgressClock(*speed_fit.read_drive_curve(speed_fit.SOURCE_DECK))
    core = np.empty((3, len(phase_core), 3 * COORDS))
    tail = np.empty((2, len(phase_tail), 3 * COORDS))
    anchor, common_nodes = None, None
    for index, donor in enumerate(records):
        speed = donor["speed_m_s"]
        donor_has_tail = speed != MIDPOINT and len(phase_tail) > 0
        stop_phase = max(phase_core[-1], phase_tail[-1]) if donor_has_tail else phase_core[-1]
        stop_time = clock.map(np.array([stop_phase]), MIDPOINT, speed)[0]
        reference = speed_fit.selected_reference(Path(donor["target"]["path"]), dofs[wheel], donor["target_cells"], stop_time)
        _, slots, axes, nodes = reference
        if common_nodes is None:
            common_nodes = nodes
            anchor = nodes["q0"][slots, axes]
        elif not np.array_equal(common_nodes, nodes):
            raise ValueError("W01 donor reference node order, roles, or initial geometry changed")
        edges, bins = speed_fit.read_force_bins(Path(donor["bins"]["path"]))
        if abs(edges[-1] - edges[-2] - BIN_S) > 2e-15:
            bins = bins[:-1]
        last_update_s = (2 * len(bins) - 1) * UPDATE_S
        if stop_time > last_update_s + 1e-13:
            raise ValueError(f"Speed {speed:g} m/s phase requests {stop_time:.9f} s, later than labels {last_update_s:.9f} s")
        bins = bins[:, wheel]
        boundary_time = native_times(4 * len(bins), STEP)[::4]
        fill_rows(core[index], phase_core, clock, speed, reference, anchor, mass, beta, bins, boundary_time)
        if donor_has_tail:
            fill_rows(tail[index // 2], phase_tail, clock, speed, reference, anchor, mass, beta, bins, boundary_time)
        donor.update(last_full_held_update_s=float(last_update_s), last_requested_time_s=float(stop_time))
    return {
        "mapping": mapping, "beta": beta, "anchor": anchor, "mass": mass, "core": core, "tail": tail,
        "training_speeds_m_s": TRAINING_SPEEDS, "tail_speeds_m_s": speed_fit.TRAINING_SPEEDS,
        "receipts": {"sources": sources, "training": records, "dof_mapping_sha256": hashlib.sha256(mapping).hexdigest(),
                     "features_per_row": ("native_held_force_mean_n", "projected_displacement_m", "direct_force_bias_n"),
                     "canonical_phase_speed_m_s": MIDPOINT, "force_sample_policy": "Linear sample of native 1-us impulse means after phase alignment; midpoint tail is absent.",
                     "velocity_label_policy": "Fine positions differenced over the donor's native old 0.5-us half-step before evaluating the affine bias."},
    }
