"""Freeze one W01 C64R1 posterior and export paired full-travel holdout inputs."""

import argparse
from dataclasses import replace
import hashlib
import math
from pathlib import Path
from time import perf_counter

from prepare_w01_single_reference import FrozenReference, SCHEMA, load_frozen, publishing
import benchmark_w01_resident_prediction as paired
import fit_w01_grid_conditional_force_gp as fit
from compact_w01_donor import compact_case_dir, read_compact_donor
from conditional_phase_gp_streamed import fit_phase_gp_streamed
from run_w01_c64r1_replay import plan_clock
import numpy as np


def checked_plan(manifest_path, compact_root):
    manifest = fit.read_json(manifest_path)
    catalog_path = compact_root / "catalog.json"
    catalog = fit.read_json(catalog_path)
    training = manifest["training_speeds_m_s"]
    holdouts = manifest["test_speeds_m_s"]
    if (manifest["schema"] != "w01-wide-speed-cohort-v1" or manifest["grid"] != "C64R1"
            or catalog["schema"] != "w01-c64r1-compact-training-catalog-v1" or catalog["grid"] != "C64R1"
            or len(training) != 27 or len(set(training)) != 27 or len(set(holdouts)) != 4
            or training != catalog["training_speeds_m_s"] or set(training) & set(holdouts)
            or set(catalog["donors"]) != {fit.speed_case(speed) for speed in training}):
        raise ValueError("Expected the frozen 27-train/four-test wide-speed split and its exact compact catalog")
    phase_end = manifest["required_canonical_phase_end_s"]
    phase = np.arange(round(phase_end / fit.UPDATE) + 1) * fit.UPDATE
    if not math.isclose(phase[-1], phase_end, rel_tol=0., abs_tol=1e-14):
        raise ValueError("The manifest phase endpoint does not use the common 1-us grid")
    ends = {}
    for speed in holdouts:
        name = fit.speed_case(speed)
        case = manifest["cases"][name]
        end = case["score_end_s"]
        if (case["role"], case["speed_m_s"]) != ("test", speed) or not math.isclose(
            round(end / fit.BIN) * fit.BIN, end, rel_tol=0., abs_tol=1e-14,
        ):
            raise ValueError(f"Invalid full-travel scoring horizon for {name}")
        ends[speed] = end
    return manifest, catalog, phase, ends


def pack_factors(arrays, name, fitted):
    arrays[name + "_points"] = fitted.points
    arrays[name + "_covariance_cholesky"] = np.tril(fitted.factor[0])
    arrays[name + "_trend_cholesky"] = np.tril(fitted.trend_factor[0])
    arrays[name + "_precision_trend"] = fitted.precision_trend


def freeze(manifest_path, compact_root, output, gains_path):
    started = perf_counter()
    manifest, catalog, phase, ends = checked_plan(manifest_path, compact_root)
    training = manifest["training_speeds_m_s"]
    phase_speed = manifest["canonical_phase_speed_m_s"]
    gains = fit.read_json(gains_path)
    beta = [gains["linear_gp_beta_q_s2"], gains["linear_gp_beta_v_s1"]]
    if not all(np.isfinite(value) and value < 0. for value in beta):
        raise ValueError("Expected finite stabilizing fixed PD slopes")

    def read_donor(speed):
        name = fit.speed_case(speed)
        case = manifest["cases"][name]
        entry = catalog["donors"][name]
        path = compact_case_dir(compact_root, speed) / "manifest.json"
        if (case["role"], case["speed_m_s"], entry["speed_m_s"]) != ("train", speed, speed) or (
            path != compact_root / entry["manifest"] or not path.resolve().is_relative_to(compact_root)
        ):
            raise ValueError(f"Compact donor escaped the training split: {name}")
        donor = read_compact_donor(path.parent.parent, speed)
        if (donor.provenance["compact_manifest_sha256"] != entry["manifest_sha256"]
                or donor.last_time_s != entry["last_complete_training_update_s"]):
            raise ValueError(f"Compact donor differs from frozen catalog: {name}")
        return donor

    first = read_donor(training[0])
    clock = fit.ProgressClock(*first.curve.T)
    _, mass, anchor, _ = fit.training_layout([first], phase, clock, phase_speed)
    params = dict(phase_length_samples=6., speed_length_m_s=.05, block_size=256, overlap=24,
                  max_support=192, dense_windows=((.074, float(phase[-1])),), nugget=1e-10)
    weights = np.where((phase >= .076) & (phase < .088), 4., 1.)
    width = len(first.dofs) + len(mass)
    # Support selection uses only the locations and covariance. Observations
    # are packed after the model has selected its support indices.
    model = fit_phase_gp_streamed(phase, training, width, NoneReader(), phase_weights=weights, **params)
    union = np.unique(np.concatenate([block.support for block in model.blocks]))
    arrays = dict(phase=phase, support_ids=union, curve=first.curve, dofs=first.dofs, anchor=anchor)
    pack_factors(arrays, "speed", model.speed_model)
    templates, blocks = {}, []
    for block in model.blocks:
        token = id(block.model)
        if token not in templates:
            name = f"phase{len(templates)}"
            templates[token] = name
            pack_factors(arrays, name, block.model)
        blocks.append([block.start, block.stop, block.left, block.right, templates[token]])

    output.parent.mkdir(parents=True, exist_ok=True)
    with publishing(output) as stage:
        file = stage / "observations.f64"
        digest = hashlib.sha256()
        donors = []
        with file.open("xb") as stream:
            for speed in training:
                donor = first if speed == first.speed else read_donor(speed)
                _, _, _, clocks = fit.training_layout([first, donor], phase, clock, phase_speed)
                times, boundaries = clocks[-1]
                for begin in range(0, len(union), fit.CHUNK):
                    sample = times[union[begin:begin + fit.CHUNK]]
                    force = fit.sample_held_force(sample, donor.bins, boundaries)
                    q = fit.sample_positions(donor.reference, sample) - anchor
                    values = np.ascontiguousarray(np.column_stack((force, q)), dtype="<f8")
                    if not np.isfinite(values).all():
                        raise ValueError(f"Nonfinite force or displacement support at {speed:g} m/s")
                    data = memoryview(values).cast("B")
                    digest.update(data)
                    stream.write(data)
                donors.append(donor.provenance)
                print(f"Packed {speed:.3f} m/s ({len(donors)}/{len(training)})", flush=True)
        shape = [len(training), len(union), width]
        if file.stat().st_size != math.prod(shape) * 8:
            raise ValueError("Packed W01 support extent differs from its declared layout")
        factors = stage / "factors.npz"
        np.savez(factors, **arrays)
        fit.write_status(stage / "manifest.json", dict(
            schema=SCHEMA, purpose="W01 full-travel paired holdout prediction",
            grid="C64R1", input_heldout_data_opened=False, training_speeds_m_s=training,
            training_manifest_sha256=[d["compact_manifest_sha256"] for d in donors], donors=donors,
            wide_manifest=fit.artifact(manifest_path), compact_catalog=fit.artifact(compact_root / "catalog.json"),
            gain_source=fit.artifact(gains_path), canonical_phase_speed_m_s=phase_speed,
            phase_extent_s=[0., float(phase[-1])], native_horizon_s=max(ends.values()),
            holdout_score_end_s={fit.speed_case(speed): end for speed, end in ends.items()},
            beta=beta, config=params, model=model.diagnostics, blocks=blocks,
            total_nodes=len(first.target_nodes), shape=shape, factors_sha256=fit.sha256(factors),
            observations_sha256=digest.hexdigest(), observations_bytes=file.stat().st_size,
            freeze_wall_s=perf_counter() - started,
        ))
    return ends


class NoneReader:
    def __call__(self, indices):
        raise RuntimeError("The W01 training support is populated after acquisition")


def export_pair(model, speed, end, output):
    cycles, _ = plan_clock(end, fit.STEP)
    # The repeated floating-point clock can execute one step at the nominal
    # endpoint. Cover that row with a complete carrier bin inside donor support.
    records = ((cycles + 3) // 4) * 4
    step_clock = fit.native_times(records, fit.STEP)
    phase = model.clock.map(step_clock[::2][-1:], speed, model.metadata["canonical_phase_speed_m_s"])[0]
    if phase > model.model.phase[-1] + 1e-14:
        raise ValueError(f"Requested final force row exceeds audited common phase at {speed:g} m/s")
    request = replace(model, step_clock=step_clock, metadata=dict(model.metadata, native_horizon_s=end))
    nominal = paired.predict(request, speed, paired.NOMINAL)
    reference = paired.predict(request, speed, paired.REFERENCE)
    rows = {p.lane: paired.export(p, output / p.lane / "models") for p in (nominal, reference)}
    for field in ("nominal_sha256", "nominal_offset_accel_sha256"):
        if rows[paired.NOMINAL][field] != rows[paired.REFERENCE][field]:
            raise ValueError(f"Paired holdout exports differ in shared nominal {field}")
    result = dict(speed_m_s=speed, score_end_s=end, planned_native_cells=cycles,
                  exported_force_bins=records // 4, exported_feedback_rows=records // 2,
                  last_queried_phase_s=phase, lanes=rows, heldout_data_opened=False,
                  prediction_scope="Two resident numerical predictions from one frozen model, with identical nominal inputs")
    fit.write_status(output / "paired_predictions.json", result)
    return result


def run(manifest_path, compact_root, output, gains_path):
    if (output == compact_root or output.is_relative_to(compact_root) or compact_root.is_relative_to(output)
            or manifest_path.is_relative_to(output)):
        raise ValueError("Use a separate root for the frozen W01 model and queries")
    if output.exists():
        raise FileExistsError(output)
    frozen = output / "frozen_gp"
    ends = freeze(manifest_path, compact_root, frozen, gains_path)
    model = load_frozen(frozen)
    cases = {}
    for speed, end in ends.items():
        name = fit.speed_case(speed)
        cases[name] = export_pair(model, speed, end, output / name)
        print(f"Exported {speed:.3f} m/s through {end:.6f} s", flush=True)
    summary = output / "shared_fit.json"
    fit.write_status(summary, dict(
        schema="w01-wide-full-travel-paired-gp-v1", grid="C64R1", heldout_data_opened=False,
        training_speeds_m_s=model.metadata["training_speeds_m_s"], frozen_gp=fit.artifact(frozen / "manifest.json"),
        wide_manifest=fit.artifact(manifest_path), cases=cases,
    ))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--gains", type=Path, default=fit.BETA_RECEIPT)
    args = parser.parse_args()
    print(run(args.manifest.resolve(), args.dataset_root.resolve(), args.output.resolve(), args.gains.resolve()),
          flush=True)


if __name__ == "__main__":
    main()
