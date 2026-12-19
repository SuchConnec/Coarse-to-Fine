"""Compare a W01 explicit-reference replay with the archived coarse baseline."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

from fit_w01_grid_conditional_force_gp import speed_case
from run_w01_intercept_cohort import absolute_path
from score_w01_intercept_stage1 import reference, score
from score_w01_radial_grid import BLOCK, CORRECTED_STEP_S, RAW_STEP_S, WINDOWS, Observer, lane_score, read_observer, summarize


ARCHIVE = Path("F:/Coarse-to-Fine/W01-C2F/direct_intercept_speed_cohort_20261125_r02/cases")
SPEEDS = (1.865, 2.035)
CORRECTED = "explicit_reference"
BASELINE = "uncorrected_c64r1"


def accepted(case, mesh):
    folder = case / mesh
    with (folder / "raw_status.json").open(encoding="utf-8-sig") as stream:
        receipt = json.load(stream)
    attempt = absolute_path(receipt["accepted_path"], folder)
    if not (receipt["state"] == "complete" and receipt["clock"]["normal_termination"]
            and attempt == (folder / receipt["attempt_relative"]).resolve()):
        raise ValueError(f"This archive has no accepted native attempt: {folder}")
    return attempt


def match_half_step(native, frames):
    """Recover the archived 0.5-us target's velocity convention from raw q."""
    count = min(frames, len(native.values))
    columns = 1 + np.arange(native.columns.size).reshape(native.columns.shape)
    values = np.empty((count, 1 + native.columns.size), dtype=np.float64)
    for start in range(0, count, BLOCK):
        stop = min(count, start + BLOCK)
        lo, hi = max(0, start - 3), min(len(native.values), stop + 2)
        tx = native.values[lo:hi, 0]
        q = native.values[lo:hi, native.columns[:, :2]]
        times = native.values[start:stop, 0]
        now = q[start-lo:stop-lo]
        prior = PchipInterpolator(tx, q, axis=0, extrapolate=False)(
            np.maximum(0., times - CORRECTED_STEP_S)
        )
        values[start:stop, 0] = times
        values[start:stop, columns[:, :2]] = now
        values[start:stop, columns[:, 2:]] = (now - prior) / CORRECTED_STEP_S
    meta = dict(native.metadata, velocity_time_offset_s=-CORRECTED_STEP_S / 2,
                velocity="Backward 0.5-us position difference of PCHIP-interpolated native observations")
    return Observer(native.folder, values, columns, native.initial_xy, meta)


def compare(speed, rollouts):
    if speed not in SPEEDS:
        raise ValueError(f"Expected an archived independent speed in {SPEEDS}")
    case = ARCHIVE / speed_case(speed)
    coarse = accepted(case, "coarse_r1")
    fine = accepted(case, "fine_f2")
    layout = case / "coarse_r2"
    target = case / "scoring_halfstep_90ms/target.bin"
    result = score("C64R1", coarse, layout, target, rollouts, (CORRECTED,))
    native = read_observer(coarse, "C64R1", RAW_STEP_S)
    frame_count, read_target = reference(target, layout, CORRECTED_STEP_S)
    raw_values, comparison = lane_score(match_half_step(native, frame_count), frame_count, read_target)
    if len(raw_values) != frame_count or result["common_frames"] > frame_count:
        raise ValueError("The archived uncorrected C64R1 must cover the full scoring target")
    comparison["completed_90ms"] = native.metadata["normal_termination"] and native.metadata["covers_90ms"]
    result["lanes"][BASELINE] = comparison
    result.update(speed_m_s=speed, raw_source=str(coarse), raw_f2_source=str(fine),
                  target_layout=str(layout), velocity_time_offset_s=-CORRECTED_STEP_S / 2)
    reductions = {}
    for name, bounds in WINDOWS.items():
        window = result["common_windows"][name]
        window[BASELINE] = summarize(raw_values[:result["common_frames"]], *bounds)
        base = window[BASELINE]
        reductions[name] = {
            "position_rms_percent": 100 * (1 - window[CORRECTED]["position_rms_um"] / base["position_rms_um"]),
            "velocity_rms_percent": 100 * (1 - window[CORRECTED]["velocity_rms_m_s"] / base["velocity_rms_m_s"]),
        } if base["covers_requested_window"] else None
    result["reductions_vs_uncorrected"] = reductions
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--speed", type=float, choices=SPEEDS, required=True)
    parser.add_argument("--rollouts", type=Path, required=True, help="Directory containing the explicit_reference replay")
    parser.add_argument("--output", type=Path, required=True, help="New JSON score file")
    args = parser.parse_args()
    output = args.output.resolve()
    result = compare(args.speed, args.rollouts.resolve())
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(output)


if __name__ == "__main__":
    main()
