"""Prepare and score paired W01 recovery branches using archived training F2."""
from hashlib import sha256
import json
from pathlib import Path
import struct

import numpy as np

from run_reference_feedback import write_status
from w01_speed_step_artifacts import binary_output


STEP = 0.5e-6
STRIDE = 2
CLOCK_ATOL = 1e-12
LANE_NAMES = tuple(f"{sign}_{mode}" for mode in ("fixed", "recovery") for sign in ("zero", "plus", "minus"))
HEADER = struct.Struct("<8siiq")
FINE_HEADER = struct.Struct("<8siiqq")
FINE_DOF = struct.Struct("<iidd")
NATIVE_DOF = struct.Struct("<iiiid")
FINE_ROW = np.dtype([("cycle", "<i4"), ("clock", "<f8", (8,)), ("state", "<f8", (193, 6))])
APPLIED_ROW = np.dtype([("cycle", "<i4"), ("clock", "<f8", (3,)), ("force", "<f8", (257,))])
RECOVERY_ROW = np.dtype([("cycle", "<i4"), ("time", "<f8"), ("force", "<f8", (256,))])
TARGET_ROW = np.dtype([("cycle", "<i4"), ("time", "<f8"), ("q", "<f8", (256,)), ("v", "<f8", (256,))])


def _native_metadata(path, magic):
    with path.open("rb") as f:
        actual, nodes, dofs, records = HEADER.unpack(f.read(HEADER.size))
        if (actual, nodes, dofs) != (magic, 403, 257) or records <= 0:
            raise ValueError(f"{path}: unexpected native force header")
        data = f.read(dofs * NATIVE_DOF.size)
        table = list(NATIVE_DOF.iter_unpack(data))
    if (len(table) != 257 or sum(row[3] == 1 for row in table) != 256
            or len({(row[0], row[2]) for row in table}) != len(table)
            or any(row[2] not in (0, 1) or row[3] not in (1, 3)
                   or not np.isfinite(row[4]) or row[4] <= 0.0 for row in table)):
        raise ValueError(f"{path}: unexpected native force coordinate map")
    return data, table, records


def _fine_states(path, coordinates, cycles):
    with path.open("rb") as f:
        magic, nodes, moving, records, cells = FINE_HEADER.unpack(f.read(FINE_HEADER.size))
        if (magic, nodes, moving) != (b"W01NAT2\0", 403, 193) or records != cells + 1:
            raise ValueError(f"{path}: unexpected projected fine target header")
        entries = [FINE_DOF.unpack(f.read(FINE_DOF.size)) for _ in range(nodes)]
        offset = f.tell()
    if path.stat().st_size != offset + records * FINE_ROW.itemsize:
        raise ValueError(f"{path}: fine target length differs from the header")
    free = {(node, axis) for node, role, *_ in entries if role == 1 for axis in (0, 1)}
    if len(entries) != len({node for node, *_ in entries}) or set(coordinates) != free:
        raise ValueError(f"{path}: fine and nominal force free DOF maps disagree")
    moving_ids = [node for node, role, *_ in entries if role]
    slots, axes = map(np.asarray, zip(*[(moving_ids.index(node), axis) for node, axis in coordinates]))
    trajectory = np.memmap(path, dtype=FINE_ROW, mode="r", offset=offset, shape=(records,))
    if cycles[0] < 0 or cycles[-1] >= records:
        raise ValueError(f"{path}: requested cycles exceed fine target duration")
    selected = trajectory[cycles]
    clocks = selected["clock"]
    expected_time = cycles * STEP
    if (not np.array_equal(selected["cycle"], cycles)
            or not np.all(np.abs(clocks[:, 0] - expected_time) <= CLOCK_ATOL)
            or not np.all(clocks[:, 1] == np.where(cycles == 0, 0, STEP))
            or not np.all(clocks[:, 2] == STEP)):
        raise ValueError(f"{path}: projected fine target must use the archived 0.5-us integration clock")
    q, v = selected["state"][:, slots, axes], selected["state"][:, slots, axes + 2]
    if not np.isfinite(q).all() or not np.isfinite(v).all():
        raise ValueError(f"{path}: nonfinite fine states in the recovery window")
    return clocks[:, 0], q, v


def prepare_recovery_target(target_path, nominal_path, destination, active_start, active_stop):
    """Extract only active-window teacher rows in the native nominal DOF order."""
    if not 0 <= active_start < active_stop or active_start % STRIDE or active_stop % STRIDE:
        raise ValueError("The active window must start and stop on feedback update cycles")
    target_path, nominal_path, destination = map(Path, (target_path, nominal_path, destination))
    _, nominal, _ = _native_metadata(nominal_path, b"W01NGP1\0")
    coordinates = [(node, axis) for node, _, axis, role, _ in nominal if role == 1]
    cycles = np.arange(active_start, active_stop, STRIDE)
    times, q, v = _fine_states(target_path, coordinates, cycles)
    rows = np.empty(len(cycles), dtype=TARGET_ROW)
    rows["cycle"], rows["time"], rows["q"], rows["v"] = cycles, times, q, v
    payload = HEADER.pack(b"W01RCT1\0", 403, 256, len(cycles)) + rows.tobytes()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with binary_output(destination) as f:
        f.write(payload)
    return {
        "path": str(destination), "sha256": sha256(payload).hexdigest(),
        "source": str(target_path), "first_cycle": active_start,
        "stop_cycle_exclusive": active_stop, "updates": len(cycles),
        "native_step_s": STEP, "update_s": STEP * STRIDE,
    }


def _map_applied(path, nominal_bytes):
    data, _, cells = _native_metadata(path, b"W01APP2\0")
    offset = HEADER.size + len(data)
    if data != nominal_bytes or path.stat().st_size != offset + cells * APPLIED_ROW.itemsize:
        raise ValueError(f"{path}: applied force map or trace length differs from the native protocol")
    records = np.memmap(path, dtype=APPLIED_ROW, mode="r", offset=offset, shape=(cells,))
    if (not np.array_equal(records["cycle"], np.arange(cells))
            or not np.all(np.abs(records["clock"][:, 0] - STEP * records["cycle"]) <= CLOCK_ATOL)
            or not np.all(records["clock"][:, 1] == np.where(records["cycle"] == 0, 0, STEP))
            or not np.all(records["clock"][:, 2] == STEP)):
        raise ValueError(f"{path}: applied force trace has an invalid cycle clock")
    return records


def _observers(folder, coordinates):
    geometry = json.loads((folder / "geometry.json").read_text(encoding="utf-8"))
    path = folder / "selected_states.bin"
    nodes = geometry["selected_nodes"]
    if len(nodes) != len(set(nodes)) or not {node for node, _ in coordinates}.issubset(nodes):
        raise ValueError(f"{folder}: invalid observer node mapping")
    width = 1 + 4 * len(nodes)
    extent, trailing = divmod(path.stat().st_size, 8 * width)
    if trailing or extent <= 0:
        raise ValueError(f"{path}: invalid observer length")
    columns = np.array([1 + 4 * nodes.index(node) + axis for node, axis in coordinates])
    table = np.memmap(path, mode="r", dtype="<f8", shape=(extent, width))
    if not np.all(np.abs(table[:, 0] - np.arange(extent) * STEP * STRIDE) <= CLOCK_ATOL):
        raise ValueError(f"{path}: unexpected observer clock")
    return table, nodes, columns


def _recovery_trace(path, active_start, active_stop, actual_cells):
    with path.open("rb") as f:
        magic, nodes, dofs, planned = HEADER.unpack(f.read(HEADER.size))
        raw = f.read()
    if (magic, nodes, dofs, planned) != (b"W01REC1\0", 403, 256, (active_stop - active_start) // STRIDE):
        raise ValueError(f"{path}: unexpected recovery force header")
    records = np.frombuffer(raw, dtype=RECOVERY_ROW)
    cycles = np.arange(active_start, min(active_stop, actual_cells), STRIDE)
    if (not np.array_equal(records["cycle"], cycles)
            or not np.all(np.abs(records["time"] - cycles * STEP) <= CLOCK_ATOL)
            or not np.isfinite(records["force"]).all()):
        raise ValueError(f"{path}: recovery force trace differs from the active per-update clock")
    return records


def _verify_pair_force(name, actual, reference, held, free_indices, pulse_cycle, pulse_index,
                       expected_pulse, active_start, active_stop, tolerance):
    n = min(len(actual), len(reference))
    if n <= pulse_cycle:
        raise ValueError(f"{name}: branch did not reach the perturbation pulse")
    residual = np.array(actual["force"][pulse_cycle] - reference["force"][pulse_cycle])
    observed_pulse = float(residual[pulse_index])
    residual[pulse_index] -= expected_pulse
    if not np.isfinite(residual).all() or np.max(np.abs(residual)) > tolerance:
        raise ValueError(f"{name}: signed native pulse does not match the intended force")
    max_prefix = max_outside = max_active = 0.0
    for start in range(0, n, 1024):
        stop = min(start + 1024, n)
        cycles = np.arange(start, stop)
        diff = actual["force"][start:stop] - reference["force"][start:stop]
        if not np.isfinite(diff).all():
            raise ValueError(f"{name}: nonfinite applied force data")
        if start <= pulse_cycle < stop:
            diff[pulse_cycle - start, pulse_index] -= expected_pulse
        prefix = cycles < pulse_cycle
        active = (cycles >= active_start) & (cycles < active_stop)
        if np.any(prefix):
            max_prefix = max(max_prefix, float(np.max(np.abs(diff[prefix]))))
        if np.any(~active):
            max_outside = max(max_outside, float(np.max(np.abs(diff[~active]))))
        if np.any(active):
            if held is not None:
                update = (cycles[active] - active_start) // STRIDE
                diff[np.ix_(active, free_indices)] -= held["force"][update]
            max_active = max(max_active, float(np.max(np.abs(diff[active]))))
    if max(max_outside, max_active) > tolerance:
        raise ValueError(f"{name}: applied force disagrees with nominal, impulse or held recovery "
                         f"(outside={max_outside:g}, active={max_active:g}, allowed={tolerance:g} N)")
    return {
        "compared_cells": n, "outside_window_difference_n": max_outside,
        "pre_pulse_difference_n": max_prefix, "active_reconstruction_error_n": max_active,
        "verified_pulse_force_n": observed_pulse, "expected_pulse_force_n": expected_pulse,
        "tolerance_n": tolerance,
    }


def _motion(dq, dv):
    if not len(dq):
        return None
    q2, v2 = (np.sum(x * x, axis=1) / 128 for x in (dq, dv))
    return {
        "frames": int(len(q2)),
        "position_rms_um": float(1e6 * np.sqrt(np.mean(q2))),
        "velocity_rms_m_s": float(np.sqrt(np.mean(v2))),
        "peak_frame_position_rms_um": float(1e6 * np.sqrt(np.max(q2))),
        "peak_frame_velocity_rms_m_s": float(np.sqrt(np.max(v2))),
    }


def _subset_metrics(table, zero, target_q, target_v, start, stop, first):
    begin, end = (start - first) // STRIDE, (stop - first) // STRIDE
    left, base = table[begin:end], zero[begin:end]
    n = min(len(left), len(base), end - begin)
    q, v = left[:n, :256], left[:n, 256:]
    other_q, other_v = base[:n, :256], base[:n, 256:]
    return {
        "complete": n == end - begin,
        "absolute_to_f2": _motion(q - target_q[begin:begin+n], v - target_v[begin:begin+n]),
        "perturbation_vs_same_policy_zero": _motion(q - other_q, v - other_v),
    }


def score_recovery(output, lanes, *, target_path, pulse_cycle, active_start, active_stop,
                   nominal_path, pulse_node, pulse_axis, pulse_dv, score_end_cycle=None, save=True):
    """Audit native branch identity, signed pulse, force hold and active/release motion."""
    output, nominal_path, target_path = map(Path, (output, nominal_path, target_path))
    if not isinstance(lanes, dict):
        lanes = {name: output / name for name in lanes}
    if set(lanes) != set(LANE_NAMES):
        raise ValueError(f"Expected paired lanes {LANE_NAMES}")
    if (not 0 <= pulse_cycle < active_start < active_stop
            or any(cycle % STRIDE for cycle in (pulse_cycle, active_start, active_stop))
            or not np.isfinite(pulse_dv) or pulse_dv <= 0):
        raise ValueError("Pulse and gating must use ordered even native cycles and a positive impulse size")

    nominal_bytes, nominal, _ = _native_metadata(nominal_path, b"W01NGP1\0")
    free_indices = np.asarray([i for i, row in enumerate(nominal) if row[3] == 1])
    coordinates = [(nominal[i][0], nominal[i][2]) for i in free_indices]
    pulse_index, = [i for i, (node, _, axis, role, _) in enumerate(nominal)
                    if (node, axis, role) == (pulse_node, pulse_axis, 1)]

    folders = {name: Path(folder) for name, folder in lanes.items()}
    runtime = {}
    observer = {}
    applied = {}
    node_map = None
    baseline_state = None
    prefix_rows = pulse_cycle // STRIDE + 1
    for name in LANE_NAMES:
        folder = folders[name]
        audit = json.loads((folder / "w01_native_force_audit.json").read_text(encoding="utf-8"))
        applied[name] = _map_applied(folder / "w01_native_applied.bin", nominal_bytes)
        if (audit.get("mapping_and_mass_checked") is not True or audit.get("all_native_components_checked") is not True
                or audit.get("nominal_source") != "gp_prediction" or audit.get("applied_cells") != len(applied[name])
                or not np.isfinite(audit.get("max_active_addition_roundoff_n", np.inf))):
            raise ValueError(f"{folder}: missing successful native force-mask audit")
        states, nodes, columns = _observers(folder, coordinates)
        if len(states) < prefix_rows:
            raise ValueError(f"{folder}: too few observers for the shared prefix")
        if node_map is None:
            node_map, baseline_state = nodes, states
        elif nodes != node_map:
            raise ValueError(f"{folder}: observer map differs from zero fixed")
        else:
            for start in range(0, prefix_rows, 1024):
                stop = min(start + 1024, prefix_rows)
                if not np.array_equal(states[start:stop], baseline_state[start:stop]):
                    raise ValueError(f"{folder}: observed state diverged at or before the shared pulse")
        runtime[name] = audit
        observer[name] = states, columns

    branch_points = {}
    start_row = active_start // STRIDE
    for sign in ("zero", "plus", "minus"):
        fixed = observer[f"{sign}_fixed"][0]
        recovery = observer[f"{sign}_recovery"][0]
        stop = min(start_row + 1, len(fixed), len(recovery))
        if not np.array_equal(fixed[prefix_rows:stop], recovery[prefix_rows:stop]):
            raise ValueError(f"{sign}: fixed and recovery branches diverged before the first candidate update")
        branch_points[sign] = {
            "matching_post_pulse_pre_update_frames": max(0, stop - prefix_rows),
            "observed_first_candidate_state": stop == start_row + 1,
        }

    if score_end_cycle is None:
        score_end_cycle = min(len(rows) for rows in applied.values())
    if score_end_cycle % STRIDE:
        score_end_cycle += 1
    if score_end_cycle <= active_stop:
        raise ValueError("Requested horizon must observe motion after release")

    truth_cycles = np.arange(pulse_cycle, score_end_cycle, STRIDE)
    _, truth_q, truth_v = _fine_states(target_path, coordinates, truth_cycles)
    tables = {}
    force_audit = {}
    fields = {}
    full_reference = applied["zero_fixed"]
    base_eps = runtime["zero_fixed"]["max_active_addition_roundoff_n"]
    for name, folder in folders.items():
        sign, mode = name.split("_")
        signed_dv = {"zero": 0.0, "plus": pulse_dv, "minus": -pulse_dv}[sign]
        dt1, dt2 = full_reference["clock"][pulse_cycle, 1:]
        expected = float(nominal[pulse_index][4] * signed_dv / (0.5 * (dt1 + dt2)))
        logfile = folder / "w01_recovery_applied.bin"
        held = (_recovery_trace(logfile, active_start, active_stop, len(applied[name]))
                if mode == "recovery" or logfile.is_file() else None)
        if mode == "fixed" and held is not None and np.any(held["force"]):
            raise ValueError(f"{name}: fixed lane recorded nonzero recovery force")
        tol = max(1e-9, 2 * (base_eps + runtime[name]["max_active_addition_roundoff_n"]))
        force_audit[name] = _verify_pair_force(name, applied[name], full_reference, held, free_indices, pulse_cycle,
                                               pulse_index, expected, active_start, active_stop, tol)
        states, columns = observer[name]
        cropped = states[pulse_cycle // STRIDE:score_end_cycle // STRIDE]
        table = np.empty((len(cropped), 512))
        table[:, :256], table[:, 256:] = cropped[:, columns], cropped[:, columns + 2]
        if not np.isfinite(table).all():
            raise ValueError(f"{name}: nonfinite recovery observer window")
        tables[name] = table
        failure = folder / "contact_failure.csv"
        fields[name] = {"applied_cells": len(applied[name]), "guard_fired": failure.is_file() and
                        len(failure.read_text(encoding="ascii").splitlines()) > 1,
                        "candidate_updates": 0 if held is None else len(held),
                        "candidate_peak_component_n": (0.0 if held is None or not len(held)
                                                        else float(np.max(np.abs(held["force"]))))}

    pairs = {
        sign: {
            window: {
                mode: _subset_metrics(tables[f"{sign}_{mode}"], tables[f"zero_{mode}"], truth_q, truth_v,
                                      start, stop, pulse_cycle)
                for mode in ("fixed", "recovery")
            }
            for window, start, stop in (("active", active_start, active_stop),
                                        ("released", active_stop, score_end_cycle))
        }
        for sign in ("zero", "plus", "minus")
    }
    result = {
        "native_step_s": STEP, "observer_and_feedback_update_s": STEP * STRIDE,
        "pulse_cycle": pulse_cycle, "active_start": active_start, "active_stop": active_stop,
        "score_end_cycle_exclusive": score_end_cycle,
        "identical_observed_prefix_through_pulse": True,
        "branch_points": branch_points, "force_audit": force_audit, "lanes": fields, "pairs": pairs,
    }
    if save:
        write_status(output / "recovery_score.json", result)
    return result
