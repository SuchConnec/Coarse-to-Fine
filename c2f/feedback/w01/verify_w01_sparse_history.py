"""Check sparse W01 observations against an independently archived dense replay."""

from argparse import ArgumentParser
import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

from run_reference_feedback import sha256, write_status
from score_w01_intercept_stage1 import reference
from score_w01_radial_grid import CORRECTED_STEP_S, OBSERVER_S, WINDOWS, compare_samples, read_observer


def row_check(first, second, stride):
    """Compare exact dense rows at matched indices, including the native clock."""
    h = hashlib.sha256()
    count = 0
    with first.open("rb") as dense, second.open("rb") as sparse:
        if dense.readline() != sparse.readline():
            raise ValueError(f"Different headers in {second}")
        for expected, actual in itertools.zip_longest(itertools.islice(dense, 0, None, stride), sparse):
            if expected != actual:
                raise ValueError(f"Different bytes at sample {count} in {second}")
            h.update(actual)
            count += 1
    return dict(rows=count, matched_rows_sha256=h.hexdigest())


def dense_contact(path):
    out = dict(native_cycles=0, active_cycles=0, contact_episodes=0, first_active_cycle=-1,
               last_active_cycle=-1, peak_penetration_m=0., peak_penetration_cycle=-1,
               peak_abs_vertical_slave_force_n=0., contact_impulse_trapezoid_xy_ns=[0., 0.])
    events = []
    previous_contact = False
    previous = None
    with path.open(newline="", encoding="ascii") as stream:
        for row in csv.DictReader(stream):
            cycle, time = int(row["cycle"]), float(row["time_s"])
            if cycle != out["native_cycles"]:
                raise ValueError("Dense contact clock is missing a step")
            out["native_cycles"] += 1
            now = int(row["active"]) > 0
            if now:
                out["active_cycles"] += 1
                if out["first_active_cycle"] < 0:
                    out["first_active_cycle"] = cycle
                out["last_active_cycle"] = cycle
            if now != previous_contact:
                events.append((cycle, time, int(now)))
                if now:
                    out["contact_episodes"] += 1
                previous_contact = now
            depth = float(row["penetration_m"])
            if depth > out["peak_penetration_m"] or out["peak_penetration_cycle"] < 0:
                out.update(peak_penetration_m=depth, peak_penetration_cycle=cycle)
            fx, fy = (float(row[key]) for key in ("fx_slave_n", "fy_slave_n"))
            out["peak_abs_vertical_slave_force_n"] = max(out["peak_abs_vertical_slave_force_n"], abs(fy))
            if previous is not None:
                old_t, old_fx, old_fy = previous
                for axis, (left, right) in enumerate(((old_fx, fx), (old_fy, fy))):
                    out["contact_impulse_trapezoid_xy_ns"][axis] += (time - old_t) * (left + right) * .5
            out["last_time_s"] = time
            previous = time, fx, fy
    return out, events


def verify(dense, sparse, target, target_root):
    state = json.loads((sparse / "status.json").read_text())
    baseline = json.loads((dense / "status.json").read_text())
    if not all(x.get("normal_termination") is True for x in (state, baseline)):
        raise ValueError("Require two successfully completed native trajectories")
    h = json.loads((sparse / "w01_history_summary.json").read_text())
    stride, cells = h["history_stride"], h["native_cycles"]
    clock_ratio = round(OBSERVER_S / CORRECTED_STEP_S)
    if stride % clock_ratio or baseline["applied_force_cells"] != cells or state["applied_force_cells"] != cells:
        raise ValueError("Dense and sparse native clocks cannot be paired")
    samples = {}
    for name in ("panel_history.csv", "otto_gpts_history.csv"):
        samples[name] = row_check(dense / name, sparse / name, stride)
        if samples[name]["rows"] != h["history_rows"]:
            raise ValueError(f"Wrong sample count for {name}")
    motion = read_observer(dense, "C64R1", CORRECTED_STEP_S)
    downsample = stride // clock_ratio
    expected = motion.values[::downsample]
    actual = np.memmap(sparse / "selected_states.bin", mode="r", dtype="<f8")
    if expected.shape[0] != h["history_rows"] or actual.size != expected.size:
        raise ValueError("State dimensions disagree")
    expected_hash = hashlib.sha256(expected.tobytes()).hexdigest()
    if expected_hash != sha256(sparse / "selected_states.bin"):
        raise ValueError("Sampled native state bytes disagree")
    samples["selected_states.bin"] = dict(rows=len(expected), matched_rows_sha256=expected_hash)
    exact = {}
    for name in ("w01_native_force_audit.json", "node_mapping.csv", "CONTACT_0001.rad"):
        exact[name] = sha256(sparse / name)
        if sha256(dense / name) != exact[name]:
            raise ValueError(f"Changed {name}")

    expected_summary, expected_events = dense_contact(dense / "otto_gpts_history.csv")
    with (sparse / "w01_contact_events.csv").open(newline="") as stream:
        events = [(int(row["cycle"]), float(row["time_s"]), int(row["in_contact"])) for row in csv.DictReader(stream)]
    if events != expected_events:
        raise ValueError("Sparse observer missed a native contact transition")
    with (dense / "panel_history.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            last = row
    for key, old_key in (("min_area_ratio", "min_area_ratio"), ("max_fixed_displacement_m", "max_fixed_displacement"),
                         ("cumulative_correction_work_j", "correction_work_j")):
        expected_summary[key] = float(last[old_key])
    for key, value in expected_summary.items():
        # JSON and the original CSV both print round-trip precision for binary64.
        if key == "contact_impulse_trapezoid_xy_ns":
            np.testing.assert_allclose(h[key], value, rtol=1e-12, atol=1e-15)
        elif h[key] != value:
            raise ValueError(f"Native summary {key}: {h[key]} vs {value}")

    coverage, read_target = reference(target, target_root, CORRECTED_STEP_S)
    squared, max_clock_error = compare_samples(motion, coverage, read_target)
    windows = {}
    for key, (lo, hi) in WINDOWS.items():
        if lo % downsample:
            raise ValueError("Window start does not coincide with a stored sample")
        dense_rms = np.sqrt(squared[lo:hi].mean(axis=0)) * [1e6, 1.]
        sparse_rms = np.sqrt(squared[lo:hi:downsample].mean(axis=0)) * [1e6, 1.]
        windows[key] = dict(dense_frames=hi - lo, sparse_frames=len(squared[lo:hi:downsample]),
                            dense_position_um_velocity_m_s=dense_rms.tolist(),
                            sparse_position_um_velocity_m_s=sparse_rms.tolist(),
                            relative_change_percent=(100 * (sparse_rms / dense_rms - 1)).tolist())
    return dict(dense=str(dense), sparse=str(sparse), target=str(target), target_root=str(target_root),
                native_step_s=CORRECTED_STEP_S, native_cycles=cells, history_interval_s=stride * CORRECTED_STEP_S,
                passed=True, sampled_exact=samples, files_exact=exact, all_step_summary=h,
                native_contact_transitions=len(events), target_max_clock_error_s=max_clock_error, windows=windows)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("dense", "sparse", "target", "target-root", "receipt"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    report = verify(a.dense, a.sparse, a.target, a.target_root)
    write_status(a.receipt, report)
    print(json.dumps(report, indent=2, allow_nan=False))
