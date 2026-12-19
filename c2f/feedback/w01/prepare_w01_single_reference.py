"""Freeze W01 explicit-reference GP support once, then predict a new speed."""

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
import hashlib
import os
from pathlib import Path
import shutil
from time import perf_counter
from uuid import uuid4

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

import conditional_phase_gp as kernels
from conditional_phase_gp_streamed import StreamedConditionalPhaseGP, _Block
import fit_w01_grid_conditional_force_gp as fit


LANE = "explicit_reference"
SCHEMA = "w01_frozen_explicit_support_v1"


@contextmanager
def publishing(output):
    # Sibling directories inherit the archive's permissions on Windows. A
    # TemporaryDirectory there would attach a private ACL to the published files.
    stage = output.parent / f".{output.name}.{uuid4().hex}.building"
    stage.mkdir()
    try:
        yield stage
        stage.rename(output)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


class LoadedKriging(kernels._Kriging):
    """Restore the trained factors without another covariance solve or acquisition."""

    def __init__(self, arrays, name, kernel):
        self.kernel = kernel
        self.points = arrays[name + "_points"]
        self.origin = .5 * (self.points[0] + self.points[-1])
        self.half_range = .5 * (self.points[-1] - self.points[0])
        self.trend = self.design(self.points)
        self.factor = arrays[name + "_covariance_cholesky"], True
        self.trend_factor = arrays[name + "_trend_cholesky"], True
        self.precision_trend = arrays[name + "_precision_trend"]


def freeze_factors(arrays, name, points, kernel, nugget):
    model = kernels._Kriging(points, kernel, nugget)
    arrays[name + "_points"] = model.points
    arrays[name + "_covariance_cholesky"] = np.tril(model.factor[0])
    arrays[name + "_trend_cholesky"] = np.tril(model.trend_factor[0])
    arrays[name + "_precision_trend"] = model.precision_trend


def freeze(shared_fit, dataset, output):
    """Package precisely the existing support, clock, gains and donor ordering."""
    started = perf_counter()
    shared = fit.read_json(shared_fit)
    if (shared["grid"] != "C64R1" or shared["heldout_data_opened"] is not False
            or shared["gp_source_sha256"] != fit.sha256(Path(kernels.__file__))
            or shared["streamed_gp_source_sha256"] != fit.sha256(Path(__file__).with_name("conditional_phase_gp_streamed.py"))):
        raise ValueError("Expected a compatible frozen streamed C64R1 fit")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    last_case = fit.speed_case(max(shared["heldout_speeds_m_s"]))
    case = shared["cases"][last_case]
    case_receipt = Path(case["nominal_model"]["path"]).with_name("fit_receipt.json")
    if fit.sha256(case_receipt) != case["fit_receipt_sha256"]:
        raise ValueError("Frozen horizon receipt changed")
    horizon = fit.read_json(case_receipt)["end_s"]
    speeds = shared["training_speeds_m_s"]
    diagnostic = shared["model"]
    if [d["speed_m_s"] for d in shared["donors"]] != speeds or diagnostic["train_speeds_m_s"] != speeds:
        raise ValueError("Frozen donor ordering differs across receipts")
    config = shared["config"]
    extent = shared["phase_support_extent_s"]
    phase = np.arange(round(extent[1] / fit.UPDATE) + 1) * fit.UPDATE
    if (extent != [0., phase[-1]] or diagnostic["phase_step"] != (phase[-1]-phase[0])/(len(phase)-1)):
        raise ValueError("Unexpected frozen phase clock")
    gain = Path(shared["gain_source"]["path"])
    if fit.sha256(gain) != shared["gain_source"]["sha256"]:
        raise ValueError("Frozen PD gains changed")
    gains = fit.read_json(gain)
    beta = [gains["linear_gp_beta_q_s2"], gains["linear_gp_beta_v_s1"]]
    arrays = {"phase": phase}
    freeze_factors(arrays, "speed", np.array(speeds),
                   partial(kernels._matern, length=config["speed_length_m_s"]), config["nugget"])
    phase_kernel = partial(kernels._wendland, length=config["phase_length_samples"])
    templates, blocks = {}, []
    union = np.unique(np.concatenate([b["support_indices"] for b in diagnostic["blocks"]]))
    arrays["support_ids"] = union
    for block in diagnostic["blocks"]:
        left, right = block["pool_indices"]
        support = np.asarray(block["support_indices"])
        local = support - left
        key = tuple(local)
        if key not in templates:
            name = f"phase{len(templates)}"
            templates[key] = name
            freeze_factors(arrays, name, local, phase_kernel, config["nugget"])
        blocks.append([*block["core_indices"], left, right, templates[key]])
    factor_wall = perf_counter() - started
    first = None
    read_time = row_time = 0.
    with publishing(output) as stage:
        checksum = hashlib.sha256()
        rows_file = stage / "observations.f64"
        with rows_file.open("xb") as stream:
            for speed, prior in zip(speeds, shared["donors"]):
                t = perf_counter()
                donor = fit.read_donor(dataset, "C64R1", Path("."), speed)
                if donor.provenance.get("compact_manifest_sha256") != prior["compact_manifest_sha256"]:
                    raise ValueError(f"Changed training donor at {speed:g}")
                read_time += perf_counter()-t
                t = perf_counter()
                if first is None:
                    first = donor
                    clock = fit.ProgressClock(*first.curve.T)
                wheel, mass, anchor, clocks = fit.training_layout([first, donor], phase, clock,
                                                                  shared["canonical_phase_speed_m_s"])
                times, boundaries = clocks[-1]
                if times[-1] != prior["last_requested_time_s"]:
                    raise ValueError(f"Frozen donor phase coverage differs at {speed:g}")
                for begin in range(0, len(union), fit.CHUNK):
                    sample = times[union[begin:begin+fit.CHUNK]]
                    force = fit.sample_held_force(sample, donor.bins, boundaries)
                    displacement = fit.sample_positions(donor.reference, sample) - anchor
                    rows = np.ascontiguousarray(np.column_stack((force, displacement)), dtype="<f8")
                    if not np.isfinite(rows).all():
                        raise ValueError(f"Nonfinite explicit support observations at {speed:g}")
                    data = memoryview(rows).cast("B")
                    checksum.update(data)
                    stream.write(data)
                row_time += perf_counter()-t
        shape = [len(speeds), len(union), len(first.dofs)+len(mass)]
        if rows_file.stat().st_size != int(np.prod(shape))*8:
            raise ValueError("Support observation file has incorrect extent")
        arrays.update(curve=first.curve, dofs=first.dofs, anchor=anchor)
        factors_file = stage / "factors.npz"
        np.savez(factors_file, **arrays)
        receipt = dict(schema=SCHEMA, shared_fit=str(shared_fit), shared_fit_sha256=fit.sha256(shared_fit),
                       grid="C64R1", input_heldout_data_opened=False, training_speeds_m_s=speeds,
                       training_manifest_sha256=[d["compact_manifest_sha256"] for d in shared["donors"]],
                       canonical_phase_speed_m_s=shared["canonical_phase_speed_m_s"],
                       phase_extent_s=extent, native_horizon_s=horizon, beta=beta, config=config,
                       blocks=blocks, total_nodes=len(first.target_nodes), shape=shape,
                       factors_sha256=fit.sha256(factors_file), observations_sha256=checksum.hexdigest(),
                       observations_bytes=rows_file.stat().st_size, factor_wall_s=factor_wall,
                       donor_read_check_wall_s=read_time, sample_hash_and_write_wall_s=row_time,
                       freeze_wall_s=perf_counter()-started)
        fit.write_status(stage / "manifest.json", receipt)
    return receipt


@dataclass
class FrozenReference:
    model: StreamedConditionalPhaseGP
    clock: fit.ProgressClock
    dofs: np.ndarray
    anchor: np.ndarray
    step_clock: np.ndarray
    metadata: dict
    manifest_sha256: str
    support_observations: np.ndarray


def load_frozen(folder):
    folder = Path(folder)
    path = folder / "manifest.json"
    metadata = fit.read_json(path)
    factors = folder / "factors.npz"
    source = folder / "observations.f64"
    if (metadata["schema"] != SCHEMA or fit.sha256(factors) != metadata["factors_sha256"]
            or source.stat().st_size != metadata["observations_bytes"]):
        raise ValueError("Frozen explicit GP schema, factor hash or observation extent changed")
    values = np.fromfile(source, dtype="<f8").reshape(metadata["shape"])
    if hashlib.sha256(memoryview(values).cast("B")).hexdigest() != metadata["observations_sha256"]:
        raise ValueError("Frozen explicit GP observations changed")
    values.flags.writeable = False
    config = metadata["config"]
    with np.load(factors, allow_pickle=False) as arrays:
        phase, support_ids = arrays["phase"], arrays["support_ids"]
        dofs, anchor, curve = arrays["dofs"], arrays["anchor"], arrays["curve"]
        speed_model = LoadedKriging(arrays, "speed", partial(kernels._matern, length=config["speed_length_m_s"]))
        kernel = partial(kernels._wendland, length=config["phase_length_samples"])
        by_name = {}
        blocks = []
        for start, stop, left, right, name in metadata["blocks"]:
            if name not in by_name:
                by_name[name] = LoadedKriging(arrays, name, kernel)
            component = by_name[name]
            support = np.asarray(component.points + left, dtype=np.int64)
            packed = np.searchsorted(support_ids, support)
            if not np.array_equal(support_ids[packed], support):
                raise ValueError("Frozen block support does not match its observations")
            # predict_many passes support to the reader; the block's GP factor
            # already stores the original local phase coordinates.
            blocks.append(_Block(start, stop, left, right, packed, component))

    def read_support(indices):
        return np.take(values, indices, axis=1)

    model = StreamedConditionalPhaseGP(phase, (phase[-1] - phase[0]) / (len(phase)-1), values.shape[-1],
                                       read_support, speed_model, blocks, config["overlap"], {})
    steps = fit.native_times(round(metadata["native_horizon_s"]/fit.STEP), fit.STEP)
    return FrozenReference(model, fit.ProgressClock(*curve.T), dofs, anchor, steps, metadata, fit.sha256(path), values)


def predict_explicit(model, speed, output):
    started = perf_counter()
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    meta = model.metadata
    speeds = meta["training_speeds_m_s"]
    if not speeds[0] < speed < speeds[-1] or speed in speeds:
        raise ValueError("Expected an interior speed held out of the frozen training cohort")
    times = model.step_clock[::2]
    dofs = model.dofs
    wheel = dofs["role"] == 1
    canonical = meta["canonical_phase_speed_m_s"]
    queries = [(speed, model.clock.map(t, speed, canonical)) for t in (times, np.maximum(0., times-fit.STEP))]
    current, old_q = model.model.predict_many(queries, columns=(slice(None), slice(len(dofs), None)))
    nominal, q = np.split(current, [len(dofs)], axis=1)
    velocity = (q-old_q)/fit.STEP
    if not np.isfinite(current).all() or not np.isfinite(velocity).all():
        raise ValueError("Nonfinite explicit GP prediction")
    predicted = perf_counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    with publishing(output) as stage:
        nom, ref = stage/"w01_nominal_gp.bin", stage/"explicit_reference.bin"
        bins = nominal.reshape(-1, 2, len(dofs)).mean(axis=1)
        carrier, quality = fit.export_nominal(nom, bins, dofs, meta["total_nodes"])
        mean = fit.carrier_means(carrier[:, wheel], model.step_clock)
        fit.export_affine(ref, times, model.anchor+q, velocity, nominal[:, wheel]-mean, dofs["mass"][wheel],
                          meta["beta"], meta["total_nodes"])
        members = {LANE: fit.artifact(ref)}
        nom_artifact = fit.artifact(nom)
        members[LANE]["path"] = str(output/ref.name)
        nom_artifact["path"] = str(output/nom.name)
        receipt = dict(schema="w01_grid_conditional_force_case_v1", heldout_speed_m_s=speed,
                       training_speeds_m_s=speeds, grid=meta["grid"], frozen_manifest_sha256=model.manifest_sha256,
                       dimensions=dict(total_nodes=meta["total_nodes"], wheel_axes=len(model.anchor), force_dofs=len(dofs)),
                       native_step_s=fit.STEP, feedback_step_s=fit.UPDATE, nominal_bin_s=fit.BIN,
                       end_s=meta["native_horizon_s"], beta_position_s_inv2=meta["beta"][0],
                       beta_velocity_s_inv=meta["beta"][1], nominal_model=nom_artifact,
                       members=members, nominal_carrier_fit=quality,
                       force_mapping_sha256=hashlib.sha256(dofs.tobytes()).hexdigest())
        fit.write_status(stage/"fit_receipt.json", receipt)
    finished = perf_counter()
    return dict(prediction_wall_s=predicted-started, export_wall_s=finished-predicted,
                predict_export_wall_s=finished-started, fit_receipt=str(output/"fit_receipt.json"),
                frozen_manifest_sha256=model.manifest_sha256, written_lanes=[LANE])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("freeze")
    build.add_argument("--shared-fit", type=Path, required=True)
    build.add_argument("--dataset", type=Path, required=True)
    build.add_argument("--output", type=Path, required=True)
    query = commands.add_parser("predict")
    query.add_argument("--frozen", type=Path, required=True)
    query.add_argument("--speed", type=float, required=True)
    query.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "freeze":
        receipt = freeze(args.shared_fit.resolve(), args.dataset.resolve(), args.output.resolve())
        print(f"Frozen {receipt['observations_bytes']} bytes in {receipt['freeze_wall_s']:.3f} s", flush=True)
    else:
        started = perf_counter()
        model = load_frozen(args.frozen)
        load_wall = perf_counter()-started
        result = predict_explicit(model, args.speed, args.output.resolve())
        print(dict(load_wall_s=load_wall, **result), flush=True)


if __name__ == "__main__":
    main()
