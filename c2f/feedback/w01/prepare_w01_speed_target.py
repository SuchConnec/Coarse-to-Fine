"""Create the speed-specific prescribed target and a separate 90 ms scoring clock."""

import hashlib
import math
import struct

import numpy as np


STEP = 0.25e-6
HALF_STEP = 0.5e-6
SCORE_CELLS = 180000
SCORE_END_S = 0.09
CHUNK = 1024


def native_times(records, dt):
    time = np.empty(records)
    t = 0.0
    for index in range(records):
        time[index] = t
        t += dt
    return time


def drive_cards(deck):
    rows = deck.read_text(encoding="ascii").splitlines()
    start = rows.index("/FUNCT/2") + 2
    stop = next(index for index in range(start, len(rows)) if rows[index].startswith("/"))
    curve = np.array([[float(row[:20]), float(row[20:40])] for row in rows[start:stop]])
    if not len(curve) or np.any(np.diff(curve[:, 0]) <= 0):
        raise ValueError("The drive function must have an increasing clock")
    speeds = []
    for number, axis in ((1, "X"), (2, "ZZ")):
        card = rows.index(f"/IMPVEL/{number}")
        controls = list(map(float, rows[card + 3].split()))
        if rows[card + 2].split()[:2] != ["2", axis] or len(controls) != 4 or (
            controls[0], controls[2], controls[3]
        ) != (1., 0., 1.):
            raise ValueError(f"Unexpected IMPVEL/{number} convention")
        speeds.append(controls[1])
    return curve, speeds


def driven_kinematics(time, curve, scales, initial_hub_x):
    ramp_plus = np.interp(time + STEP / 2, curve[:, 0], curve[:, 1])
    vx_plus, omega_plus = (scale * ramp_plus for scale in scales)
    vx_minus = np.r_[0., vx_plus[:-1]]
    omega_minus = np.r_[0., omega_plus[:-1]]

    def planar_increment(value):
        square = np.maximum(1e-10, value * value)
        radius = np.sqrt(square)
        return np.arctan2(value * np.sin(radius) * radius, np.cos(radius) * square)

    theta = np.cumsum(planar_increment(omega_minus * STEP))
    theta_plus = theta + .5 * planar_increment(omega_plus * STEP)
    theta_minus = np.r_[0., theta_plus[:-1]]
    hub_x = np.empty_like(time)
    hub_x[0] = initial_hub_x
    for index in range(1, len(time)):
        hub_x[index] = hub_x[index - 1] + STEP * vx_plus[index - 1]
    return hub_x, theta, theta_minus, theta_plus, vx_minus, vx_plus, omega_minus, omega_plus


def boundary_evidence(raw, fine, time, hub_x, theta, vx_minus):
    from review_prescribed_boundary_v02 import state_slice

    coarse_saved = state_slice(raw)
    fine_saved = state_slice(fine)
    sample = np.rint(coarse_saved["tx"] / STEP).astype(int)
    if not np.array_equal(time[sample], coarse_saved["tx"]):
        raise ValueError("The new coarse saved states disagree with the native clock")
    compare = len(coarse_saved["tx"])
    if len(fine_saved["tx"]) < compare or not np.array_equal(fine_saved["tx"][:compare], coarse_saved["tx"]):
        raise ValueError("The new fine and coarse saved clocks must match")
    raw_errors = {name: float(np.max(abs(values[sample] - coarse_saved[name])))
                  for name, values in (("x", hub_x), ("vx", vx_minus), ("theta", theta))}
    fine_errors = {name: float(np.max(abs(fine_saved[name][:compare] - coarse_saved[name])))
                   for name in ("x", "vx", "theta")}
    if raw_errors["x"] != 0. or raw_errors["vx"] > 1e-12 or raw_errors["theta"] > 1e-10 or (
        fine_errors["x"] != 0. or fine_errors["vx"] != 0. or fine_errors["theta"] > 1e-12
    ):
        raise ValueError(f"Case-specific prescribed-boundary audit failed: {raw_errors=} {fine_errors=}")
    return {"raw_boundary_max_error": raw_errors, "fine_vs_raw_boundary_max_error": fine_errors,
            "saved_samples_checked": compare}


def patch_prescribed(source, raw, fine, destination, speed_mps, radius_m, *, target_layout=None, source_audit=None):
    from audit_native_v02 import audit_target, expected_active, mapping, open_target, read_json
    from audit_energy import columns

    layout = raw if target_layout is None else target_layout
    meta = read_json(layout / "geometry.json")
    native_map = mapping(layout)
    target = open_target(source, meta, native_map)
    frames = target["frames"]
    time = native_times(len(frames), STEP)
    cycle, saved_tt, saved_dt1, saved_dt2 = columns(raw / "panel_history.csv", ("cycle", "time_s", "dt1", "dt2"))
    if len(cycle) < len(frames) or not (np.array_equal(cycle, np.arange(len(cycle))) and
        np.array_equal(saved_tt[:len(time)], time) and saved_dt1[0] == 0.
        and np.all(saved_dt1[1:] == STEP) and np.all(saved_dt2 == STEP)
    ):
        raise ValueError("The case-specific native clock did not cover the target")
    curve, scales = drive_cards(raw / "CONTACT_0000.rad")
    if not (math.isclose(scales[0], speed_mps, abs_tol=1e-13, rel_tol=0.) and
            math.isclose(scales[1], -speed_mps / radius_m, abs_tol=1e-11, rel_tol=0.)):
        raise ValueError("The target speed differs from its coupled translation/spin deck")
    fine_curve, fine_scales = drive_cards(fine / "CONTACT_0000.rad")
    if not np.array_equal(curve, fine_curve) or scales != fine_scales:
        raise ValueError("Fine and coarse cases use different drive cards")

    slots = {int(row["external"]): i for i, row in enumerate(target["moving"])}
    hub = slots[meta["hub_id"]]
    inner = np.array([slots[node] for node in meta["hub_secondary_nodes"]])
    initial = np.column_stack((target["moving"]["x0"], target["moving"]["y0"]))
    radial = initial[inner] - initial[hub]
    hub_x, theta, theta_minus, theta_plus, vx_minus, vx_plus, omega_minus, omega_plus = driven_kinematics(
        time, curve, scales, initial[hub, 0]
    )
    raw_kinematics = driven_kinematics(saved_tt, curve, scales, initial[hub, 0])
    evidence = boundary_evidence(raw, fine, saved_tt, raw_kinematics[0], raw_kinematics[1], raw_kinematics[4])
    active = sorted(expected_active(meta))
    active_nodes, active_axes = (np.array(column) for column in zip(*((slots[node], axis) for node, axis in active)))

    def rotated(angle):
        c, s = np.cos(angle)[:, None], np.sin(angle)[:, None]
        return np.stack((c * radial[:, 0] - s * radial[:, 1], s * radial[:, 0] + c * radial[:, 1]), axis=-1)

    first_driven = int(np.flatnonzero(vx_plus > 0)[0])
    previous = None
    source_hash = hashlib.sha256(target["header"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(".part")
    if destination.exists():
        raise FileExistsError(destination)
    with source.open("rb") as incoming, partial.open("xb") as stream:
        incoming.seek(target["offset"])
        stream.write(target["header"])
        for begin in range(0, len(frames), CHUNK):
            stop = min(len(frames), begin + CHUNK)
            packed = incoming.read((stop - begin) * frames.dtype.itemsize)
            if len(packed) != (stop - begin) * frames.dtype.itemsize:
                raise ValueError("The projected target ended unexpectedly")
            original = np.frombuffer(packed, dtype=frames.dtype)
            source_hash.update(packed)
            modified = original.copy()
            cut = max(begin, first_driven)
            if cut < stop:
                section = slice(cut, stop)
                updated = modified[cut - begin:]
                data = updated["data"]
                data[:, hub, 0] = hub_x[section]
                data[:, hub, 4] = vx_plus[section]
                updated["theta_q"] = theta[section]
                updated["theta_vminus"], updated["theta_vplus"] = theta_minus[section], theta_plus[section]
                updated["omega_minus"], updated["omega_plus"] = omega_minus[section], omega_plus[section]
                data[:, inner, :2] = data[:, hub:hub + 1, :2] + rotated(theta[section])
                radius = rotated(theta_plus[section])
                tangent = np.stack((-radius[:, :, 1], radius[:, :, 0]), axis=-1)
                data[:, inner, 4:6] = data[:, hub:hub + 1, 4:6] + omega_plus[section, None, None] * tangent
                prior = modified[cut - begin - 1] if cut > begin else previous
                if prior is None:
                    raise ValueError("The first drive cell has no predecessor")
                data[0, inner, 2:4] = prior["data"][inner, 4:6]
                data[0, hub, 2] = prior["data"][hub, 4]
                for field in ("theta", "omega"):
                    minus, plus = (("theta_vminus", "theta_vplus") if field == "theta" else ("omega_minus", "omega_plus"))
                    updated[minus][0] = prior[plus]
                    updated[minus][1:] = updated[plus][:-1]
                data[1:, inner, 2:4] = data[:-1, inner, 4:6]
                data[1:, hub, 2] = data[:-1, hub, 4]
            for shift in (0, 2, 4):
                np.testing.assert_array_equal(modified["data"][:, active_nodes, active_axes + shift].view("<u8"),
                                              original["data"][:, active_nodes, active_axes + shift].view("<u8"))
            previous = modified[-1].copy()
            stream.write(modified.tobytes())
    source_receipt = read_json(source.parent / "target_audit.json" if source_audit is None else source_audit)
    if source_hash.hexdigest() != source_receipt["sha256"]:
        raise ValueError("Source target differs from the passed capture audit")
    partial.rename(destination)
    audit = audit_target(destination, layout)
    if not audit["passed"]:
        raise ValueError("The independent strict-target audit failed")
    return audit | evidence | {"source_sha256": source_hash.hexdigest(), "first_driven_cycle": first_driven,
                               "active_components_preserved_bitwise": True}


def export_scoring_target(source, coarse, destination, expected_source_sha256):
    from run_w01_speed_references import REPO, add_import_paths

    add_import_paths(REPO)
    from audit_native_v02 import audit_target, mapping, open_target, read_json

    target = open_target(source, read_json(coarse / "geometry.json"), mapping(coarse))
    native = target["frames"]
    if target["capture"] < 2 * SCORE_CELLS:
        raise ValueError("Insufficient held-out F2 coverage for 90 ms half-step scoring")
    time = native_times(SCORE_CELLS + 1, HALF_STEP)
    if not time[-2] <= SCORE_END_S < time[-1]:
        raise ValueError("Unexpected 90 ms half-step native coverage")
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(".part")
    if destination.exists():
        raise FileExistsError(destination)
    header = struct.pack("<8siiqq", b"W01NAT2\0", len(target["nodes"]), len(target["moving"]),
                         SCORE_CELLS + 1, SCORE_CELLS) + target["header"][32:]
    digest = hashlib.sha256(header)
    max_drift = 0.
    with source.open("rb") as incoming, partial.open("xb") as stream:
        stream.write(header)
        for begin in range(0, SCORE_CELLS + 1, CHUNK):
            stop = min(SCORE_CELLS + 1, begin + CHUNK)
            index = np.arange(begin, stop)
            span_start, span_stop = max(0, begin - 1), min(SCORE_CELLS + 1, stop + 1)
            byte_count = (2 * (span_stop - span_start) - 1) * native.dtype.itemsize
            incoming.seek(target["offset"] + 2 * span_start * native.dtype.itemsize)
            packed_source = incoming.read(byte_count)
            if len(packed_source) != byte_count:
                raise ValueError("The held-out target ended unexpectedly")
            block = np.frombuffer(packed_source, dtype=native.dtype)[::2]
            current = block[index - span_start].copy()
            max_drift = max(max_drift, float(np.max(abs(current["tt"] - time[begin:stop]))))
            positions = block["data"][:, :, :2]
            current["data"][:, :, 2:4] = (current["data"][:, :, :2] - positions[np.maximum(0, index - 1) - span_start]) / HALF_STEP
            current["data"][:, :, 4:6] = (positions[np.minimum(SCORE_CELLS, index + 1) - span_start] - current["data"][:, :, :2]) / HALF_STEP
            current["cycle"], current["tt"] = index, time[begin:stop]
            current["dt1"], current["dt2"] = np.where(index == 0, 0., HALF_STEP), HALF_STEP
            packed = current.tobytes()
            stream.write(packed)
            digest.update(packed)
    if max_drift > 4e-12:
        raise ValueError("Quarter-step and half-step clocks disagree")
    partial.rename(destination)
    audit = audit_target(destination, coarse)
    if not audit["passed"] or audit["sha256"] != digest.hexdigest():
        raise ValueError("Independent scoring-target audit failed")
    return {"purpose": "heldout_offline_scoring_only", "target_sha256": audit["sha256"],
            "source_target_sha256": expected_source_sha256, "native_cells": SCORE_CELLS,
            "dt_s": HALF_STEP, "end_s": SCORE_END_S, "max_retiming_drift_s": max_drift,
            "independent_audit": audit}
