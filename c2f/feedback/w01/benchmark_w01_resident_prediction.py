"""Time resident GP predictions with identical nominal force in both W01 lanes."""

import argparse
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
from time import perf_counter

from prepare_w01_single_reference import FrozenReference, load_frozen, publishing
import fit_w01_grid_conditional_force_gp as fit
import numpy as np


NOMINAL = "nominal_exact"
REFERENCE = "explicit_reference"
LANES = (NOMINAL, REFERENCE)


@dataclass
class Prediction:
    model: FrozenReference
    speed: float
    lane: str
    nominal_segments: list
    nominal_fit: dict
    offset_accel: np.ndarray
    position: np.ndarray | None
    velocity: np.ndarray | None
    prediction_wall_s: float


def posterior_outputs(model, columns):
    observations = model.support_observations[:, :, columns]

    def read_support(indices):
        # The selected column range is a strided view. Gather just this block
        # before packing it so each GP block avoids copying the full archive.
        return np.ascontiguousarray(observations[:, indices, :])

    return replace(model.model, output_columns=observations.shape[-1], read_support=read_support)


def predict(model, speed, lane):
    """Measure the resident numerical path, including the exact nominal offset."""
    started = perf_counter()
    speeds = model.metadata["training_speeds_m_s"]
    if lane not in LANES or not speeds[0] < speed < speeds[-1] or speed in speeds:
        raise ValueError("Expected a supported lane and an interior held-out speed")
    dofs = model.dofs
    count = len(dofs)
    wheel = dofs["role"] == 1
    times = model.step_clock[::2]
    canonical = model.metadata["canonical_phase_speed_m_s"]
    now = (speed, model.clock.map(times, speed, canonical))

    # Keep the nominal query identical between arms. In the nominal-only arm
    # no displacement columns are predicted and no old-step query is evaluated.
    nominal = posterior_outputs(model, slice(count)).predict_many([now])[0]
    position = velocity = None
    if lane == REFERENCE:
        old = (speed, model.clock.map(np.maximum(0., times-fit.STEP), speed, canonical))
        q, previous = posterior_outputs(model, slice(count, None)).predict_many([now, old])
        velocity = (q - previous) / fit.STEP
        position = model.anchor + q
    bins = nominal.reshape(-1, 2, count).mean(axis=1)
    carrier, segments, report = fit.fit_nominal_carrier(bins)
    mean = fit.carrier_means(carrier[:, wheel], model.step_clock)
    offset_accel = np.ascontiguousarray((nominal[:, wheel] - mean) / dofs["mass"][wheel])
    arrays = [offset_accel] if position is None else [offset_accel, position, velocity]
    if not all(np.isfinite(value).all() for value in arrays):
        raise ValueError("Nonfinite W01 nominal or reference prediction")
    return Prediction(model, speed, lane, segments, report, offset_accel, position, velocity,
                      perf_counter() - started)


def export(prediction, output):
    """Write the existing native format after the numerical timer stops."""
    started = perf_counter()
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    model = prediction.model
    times = model.step_clock[::2]
    meta = model.metadata
    mass_count = len(model.anchor)
    beta = meta["beta"] if prediction.lane == REFERENCE else (0., 0.)
    output.parent.mkdir(parents=True, exist_ok=True)
    with publishing(output) as stage:
        nominal, affine = stage / "w01_nominal_gp.bin", stage / "explicit_reference.bin"
        fit.write_nominal_carrier(nominal, len(times) // 2, model.dofs, meta["total_nodes"],
                                  prediction.nominal_segments)
        zeros = np.zeros((fit.CHUNK, mass_count))
        with affine.open("xb") as stream:
            stream.write(fit.GP_HEADER.pack(b"W01GPA1\0", meta["total_nodes"], mass_count, len(times),
                                            fit.UPDATE, *beta))
            for begin in range(0, len(times), fit.CHUNK):
                take = slice(begin, min(len(times), begin + fit.CHUNK))
                if prediction.position is None:
                    q = v = zeros[:take.stop - take.start]
                else:
                    q, v = prediction.position[take], prediction.velocity[take]
                np.column_stack((times[take], q, v, prediction.offset_accel[take])).astype("<f8").tofile(stream)
        if affine.stat().st_size != fit.GP_HEADER.size + len(times) * (1 + 3 * mass_count) * 8:
            raise ValueError("Incomplete W01 native affine input")
        nominal_artifact, affine_artifact = fit.artifact(nominal), fit.artifact(affine)
        for item in (nominal_artifact, affine_artifact):
            item["path"] = str(output / Path(item["path"]).name)
        receipt = dict(
            schema="w01_grid_conditional_force_case_v1", heldout_speed_m_s=prediction.speed,
            training_speeds_m_s=meta["training_speeds_m_s"], grid=meta["grid"],
            frozen_manifest_sha256=model.manifest_sha256,
            dimensions=dict(total_nodes=meta["total_nodes"], wheel_axes=mass_count, force_dofs=len(model.dofs)),
            native_step_s=fit.STEP, feedback_step_s=fit.UPDATE, nominal_bin_s=fit.BIN,
            end_s=meta["native_horizon_s"], beta_position_s_inv2=beta[0], beta_velocity_s_inv=beta[1],
            nominal_model=nominal_artifact, members={REFERENCE: affine_artifact},
            nominal_carrier_fit=prediction.nominal_fit,
            force_mapping_sha256=hashlib.sha256(model.dofs.tobytes()).hexdigest(),
            resident_benchmark_lane=prediction.lane, exact_nominal_offset_preserved=True,
        )
        fit.write_status(stage / "fit_receipt.json", receipt)
    correction_digest = hashlib.sha256(memoryview(prediction.offset_accel).cast("B")).hexdigest()
    return dict(lane=prediction.lane, prediction_wall_s=prediction.prediction_wall_s,
                serialize_and_verify_wall_s=perf_counter() - started, model_directory=str(output),
                nominal_sha256=nominal_artifact["sha256"], affine_sha256=affine_artifact["sha256"],
                nominal_offset_accel_sha256=correction_digest, receipt=str(output / "fit_receipt.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--speed", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--lanes", nargs="+", choices=LANES, default=LANES)
    args = parser.parse_args()
    if len(set(args.lanes)) != len(args.lanes):
        parser.error("Each lane may be timed once per fresh output root")
    if args.cpu is not None:
        import psutil

        psutil.Process().cpu_affinity([args.cpu])
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    started = perf_counter()
    model = load_frozen(args.frozen.resolve())
    load_wall = perf_counter() - started
    rows = {}
    for lane in args.lanes:
        rows[lane] = export(predict(model, args.speed, lane), output / lane / "models")
        print(json.dumps(rows[lane], allow_nan=False), flush=True)
    if len(rows) == 2:
        for field in ("nominal_sha256", "nominal_offset_accel_sha256"):
            if rows[NOMINAL][field] != rows[REFERENCE][field]:
                raise ValueError(f"The paired resident predictions changed the shared {field}")
    report = dict(schema="w01-resident-prediction-benchmark-v1", speed_m_s=args.speed, cpu=args.cpu,
                  model_source=str(args.frozen.resolve()), frozen_manifest_sha256=model.manifest_sha256,
                  training_speeds_m_s=model.metadata["training_speeds_m_s"], model_load_wall_s=load_wall,
                  lanes=rows)
    fit.write_status(output / "prediction_timing.json", report)


if __name__ == "__main__":
    main()
