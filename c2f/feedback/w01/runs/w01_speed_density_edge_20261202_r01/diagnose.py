"""Measure W01 GP reference accuracy under speed thinning and short extrapolation."""

from argparse import ArgumentParser
from dataclasses import replace
from functools import partial
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.interpolate import PchipInterpolator

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from compact_w01_donor import compact_reference
from conditional_phase_gp import _Kriging, _matern
from conditional_phase_gp_streamed import fit_phase_gp_streamed
from extended_speed_validation import LIMITS, SAMPLE_STEP_S, WINDOW_S
from fit_w01_grid_conditional_force_gp import STEP, UPDATE, speed_case
from fit_w01_speed_surrogates import ProgressClock, sample_positions
from run_reference_feedback import sha256
from score_w01_radial_grid import OBSERVER_S, RAW_STEP_S, read_observer
from threadpoolctl import threadpool_limits


W01 = Path("F:/Coarse-to-Fine/W01-C2F")
COMPACT = W01 / "c64r1_compact_training_v01"
EXPANSION = W01 / "c64r1_speed_extension_20261127_r01"
HISTORICAL = W01 / "direct_intercept_speed_cohort_20261125_r02"
FROZEN = COMPACT / "validation/diagnostic49_20261202_r01/shared_fit.json"
DEVELOPMENT = (1.790, 2.110)
HISTORICAL_HOLDOUT = (1.865, 1.985, 2.035)
EXTERIOR = (2.170, 2.175, 2.180)
BOUNDARY_CHECKS = (1.710, 2.155)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def archived_observer(speed, grid):
    dataset = HISTORICAL if speed in HISTORICAL_HOLDOUT else EXPANSION
    mesh = {"F2": "fine_f2", "C64R1": "coarse_r1"}[grid]
    case = dataset / "cases" / speed_case(speed) / mesh
    status = read(case / "raw_status.json")
    if status["state"] != "complete" or status["returncode"] != 0:
        raise ValueError(f"{grid} archive is incomplete at {speed:g} m/s")
    attempt = case / status["attempt_relative"]
    observer = read_observer(attempt, grid, RAW_STEP_S)
    if not observer.metadata["normal_termination"]:
        raise ValueError(f"{grid} did not terminate normally at {speed:g} m/s")
    return observer, attempt


def query_clocks(clock, speed, phase_speed, archived):
    bounds = clock.map(np.asarray(WINDOW_S), phase_speed, speed)
    strides = np.arange(*np.ceil(bounds / SAMPLE_STEP_S).astype(int))
    indices = strides * round(SAMPLE_STEP_S / OBSERVER_S)
    if indices[-1] >= len(archived.values):
        raise ValueError(f"F2 at {speed:g} m/s lacks the mapped obstacle window")
    times = indices * OBSERVER_S
    np.testing.assert_allclose(archived.values[indices, 0], times, rtol=0, atol=1e-12)
    np.testing.assert_allclose(archived.values[indices - 1, 0], times - OBSERVER_S,
                               rtol=0, atol=1e-12)
    query = clock.map(np.stack((times - STEP, times), axis=1).ravel(), speed, phase_speed)
    return bounds, indices, query


def scores(guess, truth_current, target_velocity, native_velocity):
    paired = guess.reshape(-1, 2, 64, 2)
    position = paired[:, 1] - truth_current
    velocity = (paired[:, 1] - paired[:, 0]) / STEP
    rms = lambda value: float(np.sqrt(np.sum(value**2, axis=-1).mean()))
    errors = dict(position_rms_um=1e6 * rms(position),
                  velocity_rms_m_s=rms(velocity - target_velocity),
                  velocity_rms_native_clock_m_s=rms(velocity - native_velocity))
    errors["passes_reference_screen"] = all(errors[key] <= limit for key, limit in LIMITS.items())
    return errors


def observer_motion(observer, indices):
    current = observer.values[indices[:, None, None], observer.columns]
    nearby = slice(indices[0] - 2, indices[-1] + 3)
    times = observer.values[nearby, 0]
    positions = observer.values[nearby, observer.columns[:, :2]]
    pchip = PchipInterpolator(times, positions, axis=0)
    previous = pchip(observer.values[indices, 0] - STEP)
    return current[:, :, :2], previous, current[:, :, 2:]


def compare_original_coarse():
    directory = Path(__file__).parent
    score_paths = (directory / "reference_diagnostic.json", directory / "lower_density_diagnostic.json")
    designs = {name: design for path in score_paths for name, design in read(path)["designs"].items()}
    archived_scores = {}
    for design in designs.values():
        for case, row in design["scores"].items():
            archived_scores.setdefault(case, row)
    phase_speed = read(FROZEN)["canonical_phase_speed_m_s"]
    _, _, curve, _ = compact_reference(COMPACT / "cases" / speed_case(1.7), 1.7, order="geometry")
    clock = ProgressClock(*curve.T)
    baseline = {}
    for case, original in sorted(archived_scores.items(), key=lambda item: item[1]["speed_m_s"]):
        speed = original["speed_m_s"]
        f2, f2_path = archived_observer(speed, "F2")
        coarse, coarse_path = archived_observer(speed, "C64R1")
        bounds, indices, _ = query_clocks(clock, speed, phase_speed, f2)
        _, coarse_indices, _ = query_clocks(clock, speed, phase_speed, coarse)
        np.testing.assert_array_equal(coarse_indices, indices)
        np.testing.assert_allclose(f2.initial_xy, coarse.initial_xy, rtol=0, atol=1e-12)
        np.testing.assert_allclose(bounds * 1e3, original["physical_window_ms"], rtol=0, atol=1e-10)
        if f2_path != Path(original["f2_source"]) or len(indices) != original["frames"]:
            raise ValueError(f"The archived F2 scoring inputs differ for {case}")
        current, previous, native_velocity = observer_motion(f2, indices)
        raw_current, raw_previous, _ = observer_motion(coarse, indices)
        raw_q_pairs = np.stack((raw_previous, raw_current), axis=1)
        errors = scores(raw_q_pairs, current, (current - previous) / STEP, native_velocity)
        baseline[case] = dict(speed_m_s=speed, f2_source=str(f2_path), coarse_source=str(coarse_path),
                              frames=len(indices), physical_window_ms=(bounds * 1e3).tolist(), **errors)
        print(f"{speed:g}: {errors['position_rms_um']:.6f} um, {errors['velocity_rms_m_s']:.8f} m/s", flush=True)

    improved = {}
    for name, design in designs.items():
        improved[name] = {}
        for case, prediction in design["scores"].items():
            raw = baseline[case]
            improved[name][case] = {
                f"{field}_reduction_pct": 100 * (1 - prediction[key] / raw[key])
                for field, key in (("position", "position_rms_um"), ("velocity", "velocity_rms_m_s"))
            }
    return dict(schema="w01-reference-diagnostic-original-coarse-v1",
                canonical_obstacle_window_ms=[1e3 * x for x in WINDOW_S],
                phase_speed_m_s=phase_speed, score_sample_step_us=1e6 * SAMPLE_STEP_S,
                velocity="0.5 us backward difference of PCHIP position for F2 and bare C64R1",
                diagnostics={path.name: {"path": str(path), "sha256": sha256(path)} for path in score_paths},
                original_coarse=baseline, reference_error_reduction=improved)


def original_designs(speeds):
    wing = speeds[(speeds < 1.85) | (speeds > 2.05)]
    center = speeds[(speeds >= 1.85) & (speeds <= 2.05)]
    center10 = center[np.round(center * 1000).astype(int) % 10 == 0]
    assert len(wing) == 16 and len(center) == 33 and len(center10) == 21

    full = tuple(speeds)
    design37 = tuple(sorted([*wing, *center10]))
    center_midpoints = (1.875, 1.915, 1.965, 2.015)
    # Use neighboring available 5 mm/s-grid speeds where reserved holdouts
    # occupy a desired midpoint. The choices are independent of target errors.
    extra = [min(set(center) - set(center10), key=lambda s: (round(abs(s - mid), 9), s))
             for mid in center_midpoints]
    design41 = tuple(sorted([*design37, *extra]))
    assert len(design41) == 41 and set(design37) < set(design41) < set(full)
    design25 = (1.700, 1.710, 1.745, 1.765, 1.785, 1.805, 1.825, 1.835, 1.855,
                1.870, 1.890, 1.910, 1.930, 1.950, 1.970, 1.990, 2.005, 2.030,
                2.045, 2.070, 2.090, 2.105, 2.125, 2.140, 2.160)
    assert set(design25) < set(full)
    designs = dict(full49=full, thin41=design41, thin37=design37, thin25=design25,
                   low_cut_010=tuple(speeds[1:]), low_cut_030=tuple(speeds[2:]),
                   high_cut_005=tuple(speeds[:-1]), high_cut_020=tuple(speeds[:-2]))
    cases = {name: DEVELOPMENT + HISTORICAL_HOLDOUT for name in ("thin41", "thin37", "thin25")}
    cases.update(full49=DEVELOPMENT + HISTORICAL_HOLDOUT + EXTERIOR,
                 low_cut_010=(1.7,), low_cut_030=(1.7,),
                 high_cut_005=(2.16,), high_cut_020=(2.16,))
    return designs, cases


def snap_speeds(speeds, target):
    chosen = speeds[np.abs(target[:, None] - speeds).argmin(axis=1)]
    if len(np.unique(chosen)) != len(target) or chosen[0] != speeds[0] or chosen[-1] != speeds[-1]:
        raise ValueError("The requested speed grid does not snap to distinct catalog speeds with both endpoints")
    return tuple(chosen)


def lower_density_designs(speeds):
    designs = {}
    for count in (21, 17, 13, 9, 7):
        uniform = np.linspace(speeds[0], speeds[-1], count)
        designs[f"thin{count}"] = snap_speeds(speeds, uniform)
    cases = {name: DEVELOPMENT + HISTORICAL_HOLDOUT + BOUNDARY_CHECKS for name in designs}
    return designs, cases


def run(lower_density=False, speed_spacing=None):
    receipt = read(FROZEN)
    speeds = np.asarray(read(COMPACT / "catalog.json")["training_speeds_m_s"])
    np.testing.assert_array_equal(speeds, receipt["training_speeds_m_s"])
    assert len(speeds) == 49
    if speed_spacing is not None:
        if not np.isfinite(speed_spacing) or speed_spacing < (speeds[-1] - speeds[0]) / (len(speeds) - 1):
            raise ValueError("The requested spacing is too small for the speed catalog")
        target = np.arange(speeds[0], speeds[-1] - 1e-12, speed_spacing)
        requested_speeds = np.r_[target, speeds[-1]]
        designs = {"fixed_spacing": snap_speeds(speeds, requested_speeds)}
        cases = {"fixed_spacing": DEVELOPMENT + HISTORICAL_HOLDOUT + BOUNDARY_CHECKS}
    elif lower_density:
        designs, cases = lower_density_designs(speeds)
    else:
        designs, cases = original_designs(speeds)
    assert all(not set(cases[name]) & set(train) for name, train in designs.items())

    phase_speed = receipt["canonical_phase_speed_m_s"]
    phase = UPDATE * np.arange(round(receipt["phase_support_extent_s"][1] / UPDATE) + 1)
    _, anchor, curve, _ = compact_reference(COMPACT / "cases" / speed_case(speeds[0]), speeds[0],
                                             order="geometry")
    clock = ProgressClock(*curve.T)
    targets = {}
    for speed in sorted(set().union(*cases.values())):
        observer, path = archived_observer(speed, "F2")
        bounds, indices, query = query_clocks(clock, speed, phase_speed, observer)
        # Recover the F2 reference at the same old-half-step time by the
        # established position interpolation and 0.5 us backward difference.
        current, previous, native_velocity = observer_motion(observer, indices)
        velocity = (current - previous) / STEP
        np.testing.assert_allclose(observer.initial_xy.ravel(), anchor, rtol=0, atol=1e-12)
        targets[speed] = (query, current, velocity, native_velocity, bounds, path)
        print(f"Existing F2 reference sampled at {speed:g} m/s", flush=True)

    def observations(indices):
        slots = np.searchsorted(support, indices)
        np.testing.assert_array_equal(support[slots], indices)
        return values[:, slots]

    base = fit_phase_gp_streamed(
        phase, speeds, len(anchor), observations,
        phase_weights=np.where((phase >= .076) & (phase < .088), 4., 1.), **receipt["config"])
    assert all(block.support.tolist() == original["support_indices"]
               for block, original in zip(base.blocks, receipt["model"]["blocks"], strict=True))
    lo, hi = min(query.min() for query, *_ in targets.values()), max(query.max() for query, *_ in targets.values())
    support = np.unique(np.concatenate([block.support for block in base.blocks
                                        if phase[block.left] <= hi and phase[block.right] >= lo]))
    cache_speeds = np.array(sorted(set().union(*designs.values())))
    values = np.empty((len(cache_speeds), len(support), len(anchor)))
    donor_manifests = {}
    for slot, speed in enumerate(cache_speeds):
        case = COMPACT / "cases" / speed_case(speed)
        reference, origin, drive, provenance = compact_reference(case, speed, order="geometry")
        np.testing.assert_allclose(origin, anchor, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(drive, curve)
        times = clock.map(phase[support], phase_speed, speed)
        if times[-1] > provenance["last_capture_s"]:
            raise ValueError(f"Training reference is too short at {speed:g} m/s")
        values[slot] = sample_positions(reference, times) - anchor
        donor_manifests[speed_case(speed)] = sha256(case / "compact_r1/manifest.json")
        if (slot + 1) % 10 == 0 or slot + 1 == len(cache_speeds):
            print(f"Reference support ready: {slot + 1}/{len(cache_speeds)}", flush=True)

    kernel = partial(_matern, length=receipt["config"]["speed_length_m_s"])
    report = dict(schema="w01-speed-density-edge-reference-v1", frozen_settings=str(FROZEN),
                  frozen_settings_sha256=sha256(FROZEN), training_manifests=donor_manifests,
                  canonical_obstacle_window_ms=[1e3 * x for x in WINDOW_S],
                  score_sample_step_us=1e6 * SAMPLE_STEP_S, limits=LIMITS,
                  truth_velocity="0.5 us backward difference of F2 PCHIP position",
                  designs={})
    if lower_density:
        baseline = Path(__file__).with_name("reference_diagnostic.json")
        report.update(baseline_reference_diagnostic=str(baseline),
                      baseline_reference_diagnostic_sha256=sha256(baseline),
                      selection="equally spaced speeds snapped to the nearest catalog speed",
                      comparable_speeds_m_s=DEVELOPMENT + HISTORICAL_HOLDOUT,
                      boundary_checks_m_s=BOUNDARY_CHECKS)
    if speed_spacing is not None:
        comparison = Path(__file__).with_name("original_coarse_comparison.json")
        original = read(comparison)["original_coarse"]
        report.update(nominal_spacing_m_s=speed_spacing,
                      requested_training_speeds_m_s=np.round(requested_speeds, 12).tolist(),
                      selection="fixed nominal spacing snapped to the nearest catalog speed, with both endpoints",
                      original_coarse_comparison={"path": str(comparison), "sha256": sha256(comparison)},
                      original_coarse={speed_case(s): original[speed_case(s)] for s in cases["fixed_spacing"]},
                      comparable_speeds_m_s=DEVELOPMENT + HISTORICAL_HOLDOUT,
                      boundary_checks_m_s=BOUNDARY_CHECKS)
    for name, train in designs.items():
        slots = np.searchsorted(cache_speeds, train)
        model = replace(base, speed_model=_Kriging(np.asarray(train), kernel, receipt["config"]["nugget"]),
                        read_support=lambda indices: observations(indices)[slots])
        query_speeds = cases[name]
        predictions = model.predict_many([(speed, targets[speed][0]) for speed in query_speeds])
        rows = {}
        for speed, prediction in zip(query_speeds, predictions):
            _, current, velocity, native_velocity, bounds, attempt = targets[speed]
            right = int(np.searchsorted(train, speed))
            bracket = None if right in (0, len(train)) else [train[right - 1], train[right]]
            rows[speed_case(speed)] = dict(
                speed_m_s=speed, f2_source=str(attempt), frames=len(current),
                physical_window_ms=(bounds * 1e3).tolist(),
                bracketing_training_speeds_m_s=bracket,
                extrapolation_distance_m_s=max(train[0] - speed, speed - train[-1], 0.),
                **scores(prediction + anchor, current, velocity, native_velocity))
        report["designs"][name] = dict(training_speeds_m_s=train, scores=rows,
                                        maximum_gap_m_s=float(np.max(np.diff(train))))
        print(name, {case: (row["position_rms_um"], row["velocity_rms_m_s"]) for case, row in rows.items()},
              flush=True)
    return report


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--lower-density", action="store_true")
    mode.add_argument("--compare-original-coarse", action="store_true")
    mode.add_argument("--speed-spacing", type=float, help="Use a nominal speed interval in m/s with both endpoints")
    args = parser.parse_args()
    started = perf_counter()
    with threadpool_limits(limits=1, user_api="blas"):
        if args.compare_original_coarse:
            result = compare_original_coarse()
            name = "original_coarse_comparison.json"
        elif args.speed_spacing is not None:
            result = run(speed_spacing=args.speed_spacing)
            spacing_tag = f"{args.speed_spacing:g}".replace(".", "p")
            name = f"fixed_spacing_{spacing_tag}_diagnostic.json"
        else:
            result = run(args.lower_density)
            name = "lower_density_diagnostic.json" if args.lower_density else "reference_diagnostic.json"
    result["elapsed_wall_s"] = perf_counter() - started
    path = Path(__file__).with_name(name)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
