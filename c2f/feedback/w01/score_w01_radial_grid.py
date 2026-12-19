"""Score native W01 radial-grid runs on the same outer wheel material nodes."""

from argparse import ArgumentParser
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import struct

import numpy as np


HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = HERE / "runs/radial_grid_c64r1_20261125_r01"
HOLDOUT_ROOT = Path("F:/Coarse-to-Fine/W01-C2F/multicase_speed_kernel_holdouts_01")
CASES = ("speed_1p925", "speed_1p975")
CORRECTED_LANES = ("explicit_reference", "direct_intercept")
OBSERVER_S = 1e-6
TIME_ATOL_S = 1e-12
RAW_STEP_S = 0.25e-6
CORRECTED_STEP_S = 0.5e-6
WINDOWS = {"full_0_90_ms": (0, 90000), "obstacle_76_88_ms": (76000, 88000)}
OUTER_NODES = 64
BLOCK = 2048


@dataclass
class Observer:
    folder: Path
    values: np.ndarray
    columns: np.ndarray
    initial_xy: np.ndarray
    metadata: dict


def read_metadata(folder):
    return json.loads((folder / "geometry.json").read_text(encoding="utf-8-sig"))


def outer_ids(meta):
    radial = meta["radial_elements"]
    angular = meta["angular_elements"]
    stride, remainder = divmod(angular, OUTER_NODES)
    if remainder or not stride or len(meta["wheel_nodes"]) != (radial + 1) * angular:
        raise ValueError("The W01 outer ring is not nested at 64 material nodes")
    return np.asarray(meta["wheel_nodes"], dtype=np.int64).reshape(radial + 1, angular)[-1, ::stride]


def observer_slots(selected, wanted):
    slots = {node: index for index, node in enumerate(selected)}
    if len(slots) != len(selected) or any(node not in slots for node in wanted):
        raise ValueError("Missing or duplicate observer IDs in the common outer-ring mapping")
    return np.asarray([slots[node] for node in wanted])


def native_status(folder, observer_rows, trailing_bytes, expected_step):
    exit_path = folder / "exit_code.txt"
    code = int(exit_path.read_text(encoding="ascii").strip()) if exit_path.is_file() else None
    engine = folder / "engine.log"
    normal = code == 0 and engine.is_file() and "NORMAL TERMINATION" in engine.read_text(errors="replace")
    history_path = folder / "panel_history.csv"
    if not history_path.is_file():
        if observer_rows or normal:
            raise ValueError(f"An observer trajectory requires the corresponding native clock at {folder}")
        return {"returncode": code, "normal_termination": False, "observer_rows": observer_rows,
                "trailing_bytes": trailing_bytes, "native_step_s": expected_step,
                "native_clock_seen": False, "covers_90ms": False}
    with history_path.open(encoding="ascii", newline="") as stream:
        reader = csv.DictReader(stream)
        initial = next(reader, None)
        following = next(reader, None)
    if (initial is None or float(initial["time_s"]) != 0 or float(initial["dt1"]) != 0
            or not np.isclose(float(initial["dt2"]), expected_step, rtol=0, atol=1e-14)
            or (following is not None and not np.isclose(float(following["dt1"]), expected_step, rtol=0, atol=1e-14))):
        raise ValueError(f"Unexpected initial native timestep in {history_path}")
    if normal and trailing_bytes:
        raise ValueError(f"Normal termination left a partial observer record in {folder}")
    return {"returncode": code, "normal_termination": normal, "observer_rows": observer_rows,
            "trailing_bytes": trailing_bytes, "native_step_s": expected_step, "native_clock_seen": True,
            "covers_90ms": observer_rows >= WINDOWS["full_0_90_ms"][1]}


def read_observer(folder, level, expected_step):
    meta = read_metadata(folder)
    if meta["level"] != level or not np.isclose(meta["dt_cap_s"], expected_step, rtol=0, atol=1e-14):
        raise ValueError(f"Expected {level} native grid and timestep at {folder}")
    selected = meta["selected_nodes"]
    ids = outer_ids(meta)
    slots = observer_slots(selected, ids)
    cols = 1 + 4 * slots[:, None] + np.arange(4)
    width = 1 + 4 * len(selected)
    path = folder / "selected_states.bin"
    count, remainder = divmod(path.stat().st_size, width * 8) if path.exists() else (0, 0)
    values = (np.memmap(path, mode="r", dtype="<f8", shape=(count, width)) if count
              else np.empty((0, width)))
    initial_xy = values[0, cols[:, :2]] if count else np.full((OUTER_NODES, 2), np.nan)
    details = native_status(folder, count, remainder, expected_step)
    details.update(path=str(folder), level=level, outer_node_ids=ids.tolist())
    return Observer(folder, values, cols, initial_xy, details)


def compare_samples(coarse, reference_size, read_reference):
    rows = min(len(coarse.values), reference_size, WINDOWS["full_0_90_ms"][1])
    squared = np.empty((rows, 2))
    max_phase_error = 0.0
    for start in range(0, rows, BLOCK):
        end = min(start + BLOCK, rows)
        time = coarse.values[start:end, 0]
        reference_time, reference = read_reference(start, end)
        np.testing.assert_allclose(time, OBSERVER_S * np.arange(start, end), rtol=0, atol=TIME_ATOL_S)
        np.testing.assert_allclose(time, reference_time, rtol=0, atol=TIME_ATOL_S)
        if start == 0:
            np.testing.assert_allclose(coarse.initial_xy, reference[0, :, :2], rtol=0, atol=1e-12)
        max_phase_error = max(max_phase_error, float(np.max(np.abs(time - reference_time))))
        delta = coarse.values[start:end, coarse.columns] - reference
        if not np.isfinite(delta).all():
            raise ValueError(f"Non-finite motion in {coarse.folder}")
        squared[start:end] = np.mean(np.sum(delta.reshape(-1, OUTER_NODES, 2, 2) ** 2, axis=3), axis=1)
    return squared, max_phase_error


def summarize(squared, start, end):
    used_end = min(end, len(squared))
    if used_end <= start:
        return {"frames": 0, "covers_requested_window": False}
    selected = squared[start:used_end]
    return {"frames": used_end - start, "covers_requested_window": used_end == end,
            "first_ms": start * OBSERVER_S * 1e3, "last_ms": (used_end - 1) * OBSERVER_S * 1e3,
            "position_rms_um": float(np.sqrt(selected[:, 0].mean()) * 1e6),
            "velocity_rms_m_s": float(np.sqrt(selected[:, 1].mean())),
            "peak_frame_position_rms_um": float(np.sqrt(selected[:, 0].max()) * 1e6),
            "peak_frame_velocity_rms_m_s": float(np.sqrt(selected[:, 1].max()))}


def lane_score(coarse, reference_size, read_reference):
    squared, clock_error = compare_samples(coarse, reference_size, read_reference)
    return squared, {"native": coarse.metadata, "matched_frames": len(squared), "max_clock_delta_s": clock_error,
                     "windows": {name: summarize(squared, *window) for name, window in WINDOWS.items()}}


def exported_reference(models, archived_raw):
    from run_contact_stability_bound import DOF
    from run_reference_feedback import sha256
    from run_gp_reference_baseline import MODEL_HEADER

    receipt = json.loads((models / "fit_receipt.json").read_text(encoding="utf-8"))
    nominal_path = models / "w01_nominal_gp.bin"
    if sha256(nominal_path) != receipt["nominal_model"]["sha256"]:
        raise ValueError(f"Archived nominal carrier hash changed at {nominal_path}")
    with nominal_path.open("rb") as stream:
        if struct.unpack("<8siiq", stream.read(24)) != (b"W01NGP1\0", 403, 257, 45000):
            raise ValueError(f"Unexpected nominal carrier header at {nominal_path}")
        dofs = np.fromfile(stream, dtype=DOF, count=257)
    wheel = dofs[dofs["role"] == 1]
    if len(wheel) != 256:
        raise ValueError(f"Expected 256 free wheel DOFs at {nominal_path}")
    slots = {(node, axis): i for i, (node, axis) in enumerate(zip(wheel["id"], wheel["axis"]))}
    ids = archived_raw.metadata["outer_node_ids"]
    columns = 1 + np.asarray([[slots[node, 0], slots[node, 1], slots[node, 0] + len(wheel),
                               slots[node, 1] + len(wheel)] for node in ids])
    path = models / "explicit_reference.bin"
    expected = receipt["members"]["explicit_reference"]
    digest = sha256(path)
    if digest != expected["sha256"]:
        raise ValueError(f"Archived exported explicit reference hash changed at {path}")
    with path.open("rb") as stream:
        magic, nodes, axes, rows, step, beta_q, beta_v = MODEL_HEADER.unpack(stream.read(MODEL_HEADER.size))
    width = 1 + 3 * axes
    if ((magic, nodes, axes, rows, step) != (b"W01GPA1\0", 403, 256, 90000, OBSERVER_S)
            or not np.isfinite([beta_q, beta_v]).all()
            or path.stat().st_size != MODEL_HEADER.size + rows * width * 8):
        raise ValueError(f"Unexpected exported explicit reference header at {path}")
    values = np.memmap(path, mode="r", dtype="<f8", offset=MODEL_HEADER.size, shape=(rows, width))
    return Observer(path, values, columns, archived_raw.initial_xy,
                    {"path": str(path), "sha256": digest, "kind": "exported_GP_reference", "outer_node_ids": ids})


def corrected_score(corrected_root, case, holdout, archived_raw):
    # Same 128-node native-staggered F2 projection as the conditional GP score,
    # restricted to the 64 outer material nodes shared with the radial grid.
    from run_gp_feedback_pilot import reference_file

    path = holdout / "scoring_halfstep_90ms/target.bin"
    nodes, states = reference_file(path)
    ids = archived_raw.metadata["outer_node_ids"]
    slots = observer_slots(nodes["id"], ids)
    if np.any(nodes["role"][slots] != 1):
        raise ValueError("Expected the archived outer ring in the free-wheel target roles")
    clock_stride = round(OBSERVER_S / CORRECTED_STEP_S)

    def read_reference(start, end):
        frames = states[clock_stride * start:clock_stride * end:clock_stride]
        return frames["tt"], frames["state"][:, slots, :4]

    result = {}
    for lane in CORRECTED_LANES:
        ar = read_observer(corrected_root / case / "rollout" / lane, "C64R2", CORRECTED_STEP_S)
        _, result[lane] = lane_score(ar, (len(states) - 1) // clock_stride, read_reference)
    exported = exported_reference(corrected_root / case / "models", archived_raw)
    _, reference_score = lane_score(exported, (len(states) - 1) // clock_stride, read_reference)
    reference_score["artifact"] = reference_score.pop("native")
    result["exported_explicit_gp_reference"] = reference_score
    return {"target": str(path), "velocity_time_offset_s": -CORRECTED_STEP_S / 2, "lanes": result}


def score_case(root, holdout_root, case, corrected_root=None):
    holdout = holdout_root / case
    fine = read_observer(holdout / "fine_f2", "F2", RAW_STEP_S)
    c64r2 = read_observer(holdout / "coarse_raw", "C64R2", RAW_STEP_S)
    c64r1 = read_observer(root / case / "coarse_raw", "C64R1", RAW_STEP_S)

    def read_fine(start, end):
        return fine.values[start:end, 0], fine.values[start:end, fine.columns]

    short, short_score = lane_score(c64r1, len(fine.values), read_fine)
    base, base_score = lane_score(c64r2, len(fine.values), read_fine)
    prefix = min(len(short), len(base))
    result = {"raw_f2": fine.metadata, "raw_native_velocity_time_offset_s": -RAW_STEP_S / 2,
              "raw_lanes": {"C64R1": short_score, "C64R2": base_score},
              "raw_common_prefix_frames": prefix,
              "raw_common_windows": {name: {lane: summarize(squared[:prefix], *window)
                                             for lane, squared in (("C64R1", short), ("C64R2", base))}
                                     for name, window in WINDOWS.items()}}
    if corrected_root is not None:
        result["corrected_comparison"] = corrected_score(corrected_root, case, holdout, c64r2)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="C64R1 experiment root")
    parser.add_argument("--holdout-root", type=Path, default=HOLDOUT_ROOT)
    parser.add_argument("--corrected-root", type=Path, help="Optional prior conditional-GP experiment root")
    parser.add_argument("--case", choices=CASES, help="Score one case rather than both")
    parser.add_argument("--output", type=Path, help="Write JSON here if supplied")
    args = parser.parse_args()
    result = {"scope": "Inertial XY on the same 64 outer free material nodes, using native old-half-step velocities.",
              "window_bounds": "Half-open on ordinal 1-us observer rows. Partial native prefixes reported separately.",
              "observer_step_s": OBSERVER_S, "windows_ms": {name: [first / 1000, stop / 1000]
                                                              for name, (first, stop) in WINDOWS.items()},
              "cases": {case: score_case(args.root, args.holdout_root, case, args.corrected_root)
                        for case in ((args.case,) if args.case else CASES)}}
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output is None:
        print(payload, end="")
    else:
        with args.output.open("x", encoding="utf-8") as file:
            file.write(payload)
        print(args.output)


if __name__ == "__main__":
    main()
