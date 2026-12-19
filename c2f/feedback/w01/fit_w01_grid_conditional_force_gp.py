"""Fit shared prescribed-progress W01 GP outputs on C64R1 or C64R2 training donors."""

from argparse import ArgumentParser
from contextlib import ExitStack
import csv
from dataclasses import dataclass
import hashlib
from math import ceil, isclose
import mmap
import os
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from time import perf_counter

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

from conditional_phase_gp import fit_phase_gp
from conditional_phase_gp_streamed import fit_phase_gp_streamed
from fit_w01_speed_surrogates import BETA_RECEIPT, GP_HEADER, MAX_PEAK_N, MAX_RMS_N, ProgressClock, sample_positions
from prepare_w01_speed_target import drive_cards, native_times
from run_contact_stability_bound import DOF, HEAD, NODE
from run_gp_reference_baseline import read_json
from run_reference_feedback import sha256, write_status
import train_w01_autonomous_gp as carrier_gp
from w01_conditional_force_labels import sample_held_force


TRAIN_SPEEDS = (1.85, 1.90, 1.95, 2.00, 2.05)
HOLDOUT_SPEEDS = (1.875, 1.925, 1.975, 2.025)
PHASE_SPEED = 1.95
END_S = .09
REF_STEP, STEP, UPDATE, BIN = .25e-6, .5e-6, 1e-6, 2e-6
COARSE_FOLDERS = {"C64R1": "coarse_r1", "C64R2": "coarse_r2"}
LANES = ("direct_intercept", "explicit_reference")
TARGET_HEADER = struct.Struct("<8siiqq")
CHUNK = 1024
STREAMED_DONOR_THRESHOLD = 8


def speed_case(speed):
    rounded = f"{speed:.6f}".rstrip("0")
    whole, fraction = rounded.split(".")
    if float(rounded) != speed:
        raise ValueError(f"W01 speed needs at most six decimal places: {speed}")
    return f"speed_{whole}p{fraction.ljust(2, '0')}"


def artifact(path):
    return {"path": str(path), "size_bytes": path.stat().st_size, "sha256": sha256(path)}


@dataclass
class Donor:
    speed: float
    dofs: np.ndarray
    target_nodes: np.ndarray
    reference: tuple
    bins: np.ndarray
    last_time_s: float
    curve: np.ndarray
    scales: tuple
    provenance: dict


def read_dofs(path, count, total):
    with path.open("rb") as stream:
        magic, nodes, dofs, cells = carrier_gp.HEADER.unpack(stream.read(carrier_gp.HEADER.size))
        if (magic, nodes, dofs) != (carrier_gp.SOURCE_MAGIC, total, count) or cells < 1:
            raise ValueError(f"Unexpected grid-specific correction header: {path}")
        mapping = np.fromfile(stream, dtype=DOF, count=dofs)
        expected = stream.tell() + cells * (28 + 8 * dofs)
    if len(mapping) != count or path.stat().st_size != expected:
        raise ValueError(f"Incorrect correction label size: {path}")
    return mapping, cells


def read_target(path, total, moving, cells):
    with path.open("rb") as stream:
        header = TARGET_HEADER.unpack(stream.read(TARGET_HEADER.size))
        if header != (b"W01NAT2\0", total, moving, cells+1, cells):
            raise ValueError(f"W01 target dimensions or clock differ from native labels: {path}")
        nodes = np.fromfile(stream, dtype=NODE, count=total)
        offset = stream.tell()
    layout = np.dtype(HEAD + [("hub", "<f8", 5), ("state", "<f8", (moving, 6))])
    if len(nodes) != total or path.stat().st_size != offset + (cells+1)*layout.itemsize:
        raise ValueError(f"Incorrect native target size: {path}")
    states = np.memmap(path, dtype=layout, mode="r", offset=offset, shape=(cells+1,))
    verify = np.unique(np.linspace(0, cells, 129, dtype=np.int64))
    sampled = states[verify]
    if (not np.array_equal(sampled["cycle"], verify) or not np.isfinite(nodes["q0"]).all()
            or not np.allclose(sampled["tt"], REF_STEP*verify, rtol=0., atol=3e-12)
            or not np.array_equal(sampled["dt1"], np.where(verify == 0, 0., REF_STEP))
            or not np.all(sampled["dt2"] == REF_STEP)):
        raise ValueError(f"Invalid native quarter-microsecond training clock: {path}")
    return nodes, states


def native_layout(dofs, nodes, geometry, mapping_path):
    with mapping_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = {int(row["external_id"]): row for row in csv.DictReader(stream)}
    wheel = set(geometry["wheel_nodes"])
    inner = set(geometry["hub_secondary_nodes"])
    hub = geometry["hub_id"]
    expected_roles = {node: 2 for node in inner} | {node: 1 for node in wheel-inner} | {hub: 3}
    expected_roles.update(dict.fromkeys(geometry["fixed_road_nodes"], 0))
    if (set(rows) != set(expected_roles) or set(nodes["id"]) != set(rows)
            or not np.array_equal(nodes["role"], [expected_roles[int(node)] for node in nodes["id"]])):
        raise ValueError(f"Coarse topology and target roles differ: {mapping_path}")
    xyz = np.array([[float(rows[int(node)][axis]) for axis in ("x", "y")] for node in nodes["id"]])
    np.testing.assert_allclose(nodes["q0"], xyz, rtol=0., atol=1e-12)
    active = {(node, axis) for node in wheel-inner for axis in (0, 1)} | {(hub, 1)}
    slots = {(int(row["id"]), int(row["axis"])) for row in dofs}
    if slots != active or len(slots) != len(dofs) or np.count_nonzero(dofs["role"] == 3) != 1:
        raise ValueError(f"Native labels do not contain exactly the free wheel axes and hub Y: {mapping_path}")
    for row in dofs:
        external = int(row["id"])
        source = rows[external]
        if (row["role"] != expected_roles[external] or row["internal"] != int(source["internal_id"])
                or row["mass"] <= 0. or not isclose(row["mass"], float(source["mass"]), rel_tol=1e-12, abs_tol=1e-15)):
            raise ValueError(f"Native mapping or mass differs at node {external}: {mapping_path}")
    moving = nodes[nodes["role"] != 0]
    moving_slot = {int(node): index for index, node in enumerate(moving["id"])}
    free = dofs[dofs["role"] == 1]
    return moving, np.array([moving_slot[int(node)] for node in free["id"]]), free["axis"]


def read_donor(dataset, grid, artifact_dir, speed, work_array=None):
    case = dataset / "cases" / speed_case(speed)
    folder = case / artifact_dir
    if grid == "C64R1":
        from compact_w01_donor import is_compact_case, read_compact_donor
        if is_compact_case(folder):
            return read_compact_donor(folder, speed, work_array)
    return read_full_donor(dataset, grid, artifact_dir, speed, work_array)


def read_full_donor(dataset, grid, artifact_dir, speed, work_array=None):
    """Open the nine original donor artifacts, including when a compact alias is present."""
    case = dataset / "cases" / speed_case(speed)
    folder = case / artifact_dir
    coarse = case / COARSE_FOLDERS[grid]
    suffix = grid[-2:].lower()
    target, labels, bins = folder/f"target_{suffix}_025", folder/f"labels_{suffix}", folder/f"force_bins_{suffix}"
    paths = dict(target=target/"w01_target.bin", target_audit=target/"target_audit.json",
                 labels=labels/"correction_native.bin", labels_audit=labels/"independent_audit.json",
                 bins=bins/"avg2us/interval_table.npz", bins_audit=bins/"labels.json",
                 geometry=coarse/"geometry.json", mapping=coarse/"node_mapping.csv", deck=coarse/"CONTACT_0000.rad")
    geometry = read_json(paths["geometry"])
    curve, scales = drive_cards(paths["deck"])
    if (geometry["level"] != grid or not isclose(scales[0], speed, rel_tol=0., abs_tol=1e-13)
            or not np.isfinite(curve).all() or curve[0, 0] != 0. or curve[0, 1] != 0. or curve[-1, 1] != 1.
            or np.any(np.diff(curve[:, 1]) < 0.)):
        raise ValueError(f"Unexpected grid, speed or common drive clock: {coarse}")
    receipts = {name: artifact(path) for name, path in paths.items()}
    target_audit, labels_audit, bins_report = (read_json(paths[key]) for key in ("target_audit", "labels_audit", "bins_audit"))
    bins_audit = bins_report["avg2us"]
    if (not target_audit["passed"] or not labels_audit["passed"]
            or labels_audit["speed_m_s"] != speed
            or target_audit["sha256"] != receipts["target"]["sha256"]
            or labels_audit["target"]["sha256"] != receipts["target"]["sha256"]
            or labels_audit["labels"]["sha256"] != receipts["labels"]["sha256"]
            or bins_report["native"]["sha256"] != receipts["labels"]["sha256"]
            or bins_audit["source_sha256"] != receipts["labels"]["sha256"]
            or bins_audit["target_sha256"] != receipts["target"]["sha256"]
            or bins_audit["interval_table"]["sha256"] != receipts["bins"]["sha256"]):
        raise ValueError(f"Training artifacts do not match the target, inverse and binning audits: {folder}")
    moving = len(geometry["wheel_nodes"])+1
    count = 2*(moving-1-len(geometry["hub_secondary_nodes"]))+1
    dofs, cells = read_dofs(paths["labels"], count, geometry["nodes"])
    nodes, states = read_target(paths["target"], geometry["nodes"], moving, cells)
    reference_nodes, slots, axes = native_layout(dofs, nodes, geometry, paths["mapping"])
    with np.load(paths["bins"], allow_pickle=False) as table:
        edges, bins = table["edges_s"], table["force_n"]
    if (edges.ndim != 1 or len(edges) < 3 or bins.shape != (len(edges)-1, count) or edges[0] != 0.
            or not np.isfinite(edges).all() or not np.isfinite(bins).all()
            or not np.allclose(np.diff(edges)[:-1], BIN, rtol=0., atol=2e-15)
            or not 0. < edges[-1]-edges[-2] <= BIN+2e-15):
        raise ValueError(f"Invalid audited 2-microsecond force bins: {paths['bins']}")
    if abs(edges[-1]-edges[-2]-BIN) > 2e-15:
        bins = bins[:-1]
    last_time = min(float(states["tt"][-1]), (2*len(bins)-1)*UPDATE)
    if work_array is not None:
        staged = work_array(f"{speed_case(speed)}_bins.work", bins.shape)
        staged[:] = bins
        bins = staged
    return Donor(speed, dofs, nodes, (states["state"], slots, axes, reference_nodes), bins, last_time,
                 curve, tuple(scales), dict(speed_m_s=speed, native_label_cells=cells,
                                            last_complete_training_update_s=last_time, artifacts=receipts))


def training_layout(donors, phase, clock, phase_speed):
    first = donors[0]
    wheel = first.dofs["role"] == 1
    mass = first.dofs["mass"][wheel]
    _, slots, axes, moving = first.reference
    anchor = moving["q0"][slots, axes]
    clocks, boundaries = [], {}
    for donor in donors:
        if (not np.array_equal(donor.dofs, first.dofs) or not np.array_equal(donor.target_nodes, first.target_nodes)
                or not np.array_equal(donor.curve, first.curve)
                or not isclose(donor.scales[1]/donor.speed, first.scales[1]/first.speed, rel_tol=1e-12)):
            raise ValueError(f"Speed {donor.speed:g} differs in frozen DOF order, geometry, mass or drive definition")
        times = clock.map(phase, phase_speed, donor.speed)
        if times[-1] > donor.last_time_s+1e-13:
            raise ValueError(f"Speed {donor.speed:g} covers {donor.last_time_s:.9f} s; the common phase requires "
                             f"{times[-1]:.9f} s. Supply a longer training archive or a shorter scoring horizon.")
        donor.provenance["last_requested_time_s"] = float(times[-1])
        bins = len(donor.bins)
        if bins not in boundaries:
            boundaries[bins] = native_times(4*bins, STEP)[::4]
        clocks.append((times, boundaries[bins]))
    return wheel, mass, anchor, clocks


def fill_training_rows(output, donor, times, boundary_time, wheel, mass, anchor, beta):
    f = sample_held_force(times, donor.bins, boundary_time)
    q_absolute = sample_positions(donor.reference, times)
    v = (q_absolute-sample_positions(donor.reference, np.maximum(0., times-STEP)))/STEP
    q = q_absolute-anchor
    dofs = len(donor.dofs)
    output[:, :dofs] = f
    output[:, dofs:dofs+len(anchor)] = q
    output[:, dofs+len(anchor):] = f[:, wheel]-mass*(beta[0]*q+beta[1]*v)


def common_training(donors, phase, clock, phase_speed, beta):
    wheel, mass, anchor, clocks = training_layout(donors, phase, clock, phase_speed)
    values = np.empty((len(donors), len(phase), len(wheel)+2*len(anchor)))
    for output, donor, (times, boundary_time) in zip(values, donors, clocks):
        for begin in range(0, len(phase), CHUNK):
            take = slice(begin, min(begin+CHUNK, len(phase)))
            fill_training_rows(output[take], donor, times[take], boundary_time, wheel, mass, anchor, beta)
    return values, wheel, mass, anchor


def streamed_training(donors, phase, clock, phase_speed, beta):
    wheel, mass, anchor, clocks = training_layout(donors, phase, clock, phase_speed)
    width = len(wheel)+2*len(anchor)

    def read_support(indices):
        values = np.empty((len(donors), len(indices), width))
        for output, donor, (times, boundary_time) in zip(values, donors, clocks):
            fill_training_rows(output, donor, times[indices], boundary_time, wheel, mass, anchor, beta)
        return values

    return read_support, width, wheel, mass, anchor


def cached_training(donors, phase, clock, phase_speed, beta):
    """Read each donor in time order and serve contiguous float64 support blocks from RAM."""
    started = perf_counter()
    wheel_axes = int(np.count_nonzero(donors[0].dofs["role"] == 1))
    width = len(donors[0].dofs) + 2*wheel_axes
    required = len(donors)*len(phase)*width*np.dtype(np.float64).itemsize
    # Reserve headroom for the concurrent native jobs, OS cache and query/export buffers.
    reserve = 12 * (1 << 30)
    try:
        import psutil
        available = psutil.virtual_memory().available
    except ImportError:
        available = 0
    receipt = dict(bytes_required=required, physical_bytes_available_before=available,
                   minimum_remaining_bytes=reserve, used=False)
    if available >= required+reserve:
        try:
            values, wheel, mass, anchor = common_training(donors, phase, clock, phase_speed, beta)
        except MemoryError:
            receipt["fallback"] = "memory_allocation_failed"
        else:
            def read_support(indices):
                return np.take(values, indices, axis=1)
            receipt.update(used=True, preparation_wall_s=perf_counter()-started)
            return (read_support, width, wheel, mass, anchor), receipt
    else:
        receipt["fallback"] = "insufficient_available_memory"
    receipt["preparation_wall_s"] = perf_counter()-started
    return streamed_training(donors, phase, clock, phase_speed, beta), receipt


def map_work_array(path, shape, resources):
    size = int(np.prod(shape))*np.dtype(np.float64).itemsize
    stream = resources.enter_context(path.open("x+b"))
    stream.truncate(size)
    buffer = resources.enter_context(mmap.mmap(stream.fileno(), size))
    return np.ndarray(shape, dtype=np.float64, buffer=buffer)


def predict_holdouts_streamed(model, holdouts, clock, phase_speed, step_clock, dofs, free_axes, work_array):
    times = step_clock[::2]
    old = np.maximum(0., times-STEP)
    queries, columns, outputs = [], [], []
    forecasts = {}
    for speed in holdouts:
        name = speed_case(speed)
        queries.extend(((speed, clock.map(times, speed, phase_speed)), (speed, clock.map(old, speed, phase_speed))))
        columns.extend((slice(None), slice(dofs, dofs+free_axes)))
        current = work_array(f"{name}_forecast.work", (len(times), model.output_columns))
        old_q = work_array(f"{name}_old_q.work", (len(times), free_axes))
        outputs.extend((current, old_q))
        forecasts[speed] = (current, old_q)
    model.predict_many(queries, columns=columns, out=outputs)
    return forecasts


def evaluate_nominal(segment, rows):
    nearest = np.searchsorted(segment.centers, rows, side="right")
    values = np.zeros((len(rows), segment.alpha.shape[1]))
    for shift in range(-carrier_gp.KERNEL_RADIUS, carrier_gp.KERNEL_RADIUS):
        index = nearest+shift
        keep = (index >= 0) & (index < len(segment.centers))
        centers = index[keep]
        distance = np.abs(rows[keep]-segment.centers[centers])/(carrier_gp.KERNEL_RADIUS*segment.stride)
        values[keep] += carrier_gp.wendland(distance)[:, None]*segment.alpha[centers]
    return values


def fit_nominal_carrier(means):
    known = np.ones(len(means), dtype=bool)
    predicted = np.empty_like(means)
    segments = []
    for start in range(0, len(means), carrier_gp.SEGMENT_BINS):
        stop = min(start+carrier_gp.SEGMENT_BINS, len(means))
        rows = np.arange(start, stop)
        stride = carrier_gp.MAX_STRIDE
        while stride > len(means):
            stride //= 2
        while stride:
            segment = carrier_gp.fit_segment(means, known, start, stop, stride)
            prediction = evaluate_nominal(segment, rows)
            error = prediction-means[rows]
            if np.sqrt(np.mean(error**2)) <= MAX_RMS_N and np.max(np.abs(error)) <= MAX_PEAK_N:
                predicted[rows] = prediction
                segments.append(segment)
                break
            stride //= 2
        if not stride:
            raise ValueError(f"Native nominal GP representation exceeds its fit tolerances near bin {start}")
    return predicted, segments, dict(segments=len(segments), **carrier_gp.metrics(means, predicted, known))


def write_nominal_carrier(path, count, dofs, total, segments):
    with path.open("xb") as stream:
        stream.write(carrier_gp.HEADER.pack(carrier_gp.MODEL_MAGIC, total, len(dofs), count))
        stream.write(dofs.tobytes())
        stream.write(struct.pack("<dq", BIN, len(segments)))
        for segment in segments:
            stream.write(carrier_gp.SEGMENT_HEADER.pack(segment.start, segment.stop, int(segment.centers[0]),
                                                       segment.stride, len(segment.centers)))
            segment.alpha.astype("<f8", copy=False).tofile(stream)


def export_nominal(path, means, dofs, total):
    predicted, segments, report = fit_nominal_carrier(means)
    write_nominal_carrier(path, len(means), dofs, total, segments)
    return predicted, report


def carrier_means(bins, step_clock):
    # Each 1-us feedback row spans two native cells. The first post-bin-edge
    # cell contains part of the old 2-us bin in the stock W01 nominal callback.
    held = np.repeat(bins, 2, axis=0)
    old_fraction = (BIN*np.arange(1, len(bins))-(step_clock[4::4]-STEP/2.))/STEP
    if not np.all((old_fraction > 0.) & (old_fraction < 1.)):
        raise ValueError("Unexpected native nominal-bin overlap")
    held[2::2] += .5*old_fraction[:, None]*(bins[:-1]-bins[1:])
    return held


def export_affine(path, times, q, v, offset, mass, beta, total):
    width = len(mass)
    with path.open("xb") as stream:
        stream.write(GP_HEADER.pack(b"W01GPA1\0", total, width, len(times), UPDATE, *beta))
        for begin in range(0, len(times), CHUNK):
            take = slice(begin, min(begin+CHUNK, len(times)))
            np.column_stack((times[take], q[take], v[take], offset[take]/mass)).astype("<f8").tofile(stream)
    if path.stat().st_size != GP_HEADER.size + 8*len(times)*(1+3*width):
        raise ValueError(f"Incomplete native affine export: {path}")


def export_case(folder, final_folder, speed, end_s, grid, model, clock, phase_speed, step_clock,
                donor, wheel, mass, anchor, beta, training_speeds, forecast=None):
    folder.mkdir(parents=True, exist_ok=False)
    times = step_clock[::2]
    dofs = len(donor.dofs)
    if forecast is None:
        phase = clock.map(times, speed, phase_speed)
        old_phase = clock.map(np.maximum(0., times-STEP), speed, phase_speed)
        forecast = model.predict(speed, phase), model.predict(speed, old_phase)[:, dofs:dofs+len(mass)]
    current, old_q = forecast
    nominal, q, direct = np.split(current, (dofs, dofs+len(mass)), axis=1)
    velocity = (q-old_q)/STEP
    if not all(np.isfinite(value).all() for value in (nominal, q, velocity, direct)):
        raise ValueError("The shared posterior produced nonfinite forces or reference targets")
    nominal_path = folder/"w01_nominal_gp.bin"
    carrier, fit = export_nominal(nominal_path, nominal.reshape(-1, 2, dofs).mean(axis=1), donor.dofs,
                                  len(donor.target_nodes))
    held_mean = carrier_means(carrier[:, wheel], step_clock)
    direct_path, reference_path = (folder/f"{lane}.bin" for lane in LANES)
    rest = np.broadcast_to(anchor, q.shape)
    export_affine(direct_path, times, rest, np.zeros_like(q), direct-held_mean, mass, beta, len(donor.target_nodes))
    export_affine(reference_path, times, rest+q, velocity, nominal[:, wheel]-held_mean, mass, beta,
                  len(donor.target_nodes))
    explicit = nominal[:, wheel]-mass*(beta[0]*q+beta[1]*velocity)
    difference = direct-explicit
    members = {lane: artifact(path) for lane, path in zip(LANES, (direct_path, reference_path))}
    nominal_receipt = artifact(nominal_path)
    for entry in (*members.values(), nominal_receipt):
        entry["path"] = str(final_folder/Path(entry["path"]).name)
    report = dict(schema="w01_grid_conditional_force_case_v1", heldout_speed_m_s=speed,
                  training_speeds_m_s=list(training_speeds), grid=grid,
                  dimensions=dict(total_nodes=len(donor.target_nodes), wheel_axes=len(mass), force_dofs=dofs),
                  native_step_s=STEP, feedback_step_s=UPDATE, nominal_bin_s=BIN, end_s=end_s,
                  beta_position_s_inv2=beta[0], beta_velocity_s_inv=beta[1], nominal_model=nominal_receipt,
                  members=members, nominal_carrier_fit=fit,
                  nominal_scope="Both affine exports use one learned 1-us nominal posterior plus the same zero-mean native carrier ripple. The hub uses the shared 2-us carrier.",
                  explicit_velocity="Difference of posterior positions separated by 0.5 us on the query clock",
                  direct_velocity="Included in training intercept from donor positions separated by 0.5 us on each donor clock",
                  force_mapping_sha256=hashlib.sha256(donor.dofs.tobytes()).hexdigest(),
                  same_state_force_difference_n={name: {
                      "rms": float(np.sqrt(np.mean(difference[take]**2))),
                      "peak": float(np.max(np.abs(difference[take])))} for name, take in
                      (("whole", np.ones(len(times), dtype=bool)), ("76_to_88_ms", (times >= .076) & (times < .088)))
                      if np.any(take)})
    write_status(folder/"fit_receipt.json", report)
    return report


def fit(dataset, output, grid, artifact_dir, train_speeds, holdout_speeds, phase_speed, end_s, gains, *,
        streamed=False, cache_training_rows=False):
    started = perf_counter()
    train_speeds, holdout_speeds = tuple(sorted(train_speeds)), tuple(sorted(holdout_speeds))
    cells = round(end_s/STEP)
    if (len(train_speeds) < 2 or not holdout_speeds or len(set(train_speeds)) != len(train_speeds)
            or len(set(holdout_speeds)) != len(holdout_speeds) or set(train_speeds) & set(holdout_speeds)
            or not all(np.isfinite(speed) and speed > 0. for speed in (*train_speeds, *holdout_speeds, phase_speed))
            or not train_speeds[0] < holdout_speeds[0] <= holdout_speeds[-1] < train_speeds[-1]
            or not 4 <= cells <= 520004 or cells % 4 or not isclose(cells*STEP, end_s, rel_tol=0., abs_tol=1e-14)):
        raise ValueError("Require distinct training and interior query speeds and a complete 2-us bin horizon")
    if artifact_dir.is_absolute() or ".." in artifact_dir.parts:
        raise ValueError("--artifact-dir must be a relative folder within each training case")
    if (output/"shared_fit.json").exists() or any((output/speed_case(speed)/"models").exists() for speed in holdout_speeds):
        raise FileExistsError("Select an unused output directory for the frozen model cohort")
    gains_data = read_json(gains)
    beta = (gains_data["linear_gp_beta_q_s2"], gains_data["linear_gp_beta_v_s1"])
    if not all(np.isfinite(value) and value < 0. for value in beta):
        raise ValueError(f"Invalid frozen PD slopes: {gains}")
    streamed = streamed or cache_training_rows or len(train_speeds) > STREAMED_DONOR_THRESHOLD
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="w01_grid_conditional_", dir=output) as temporary, ExitStack() as resources:
        stage = Path(temporary)

        def work_array(name, shape):
            return map_work_array(stage/name, shape, resources)

        donors = [read_donor(dataset, grid, artifact_dir, speed, work_array if streamed else None) for speed in train_speeds]
        clock = ProgressClock(*donors[0].curve.T)
        step_clock = native_times(cells, STEP)
        final_time = float(step_clock[-2])
        limits = clock.map(np.array([final_time]), holdout_speeds[-1], phase_speed)
        phase = UPDATE*np.arange(ceil(limits[-1]/UPDATE)+1)
        params = dict(phase_length_samples=6., speed_length_m_s=.05, block_size=256, overlap=24,
                      max_support=192, dense_windows=((.074, float(phase[-1])),) if phase[-1] >= .074 else (), nugget=1e-10)
        weights = np.where((phase >= .076) & (phase < .088), 4., 1.)
        if streamed:
            if cache_training_rows:
                layout, cache_info = cached_training(donors, phase, clock, phase_speed, beta)
                write_status(output / "training_row_cache.json", cache_info)
            else:
                layout = streamed_training(donors, phase, clock, phase_speed, beta)
            read_support, width, wheel, mass, anchor = layout
            model = fit_phase_gp_streamed(phase, train_speeds, width, read_support, phase_weights=weights, **params)
            forecasts = predict_holdouts_streamed(model, holdout_speeds, clock, phase_speed, step_clock,
                                                   len(wheel), len(mass), work_array)
        else:
            values, wheel, mass, anchor = common_training(donors, phase, clock, phase_speed, beta)
            model = fit_phase_gp(phase, train_speeds, values, phase_weights=weights, **params)
            forecasts = {}
        cases = {}
        for speed in holdout_speeds:
            case = speed_case(speed)
            report = export_case(stage/case/"models", output/case/"models", speed, end_s, grid, model, clock,
                                 phase_speed, step_clock, donors[0], wheel, mass, anchor, beta, train_speeds,
                                 forecast=forecasts.get(speed))
            cases[case] = {"nominal_model": report["nominal_model"], "members": report["members"],
                           "fit_receipt_sha256": sha256(stage/case/"models/fit_receipt.json")}
        for case in cases:
            (output/case).mkdir(exist_ok=True)
            (stage/case/"models").rename(output/case/"models")
        write_status(output/"shared_fit.json", dict(
            schema="w01_grid_shared_conditional_gp_v1", grid=grid, training_speeds_m_s=train_speeds,
            heldout_speeds_m_s=holdout_speeds, heldout_data_opened=False, cases=cases,
            canonical_phase_speed_m_s=phase_speed, phase_support_extent_s=[0., float(phase[-1])],
            phase_coordinate="Physical time before drive; thereafter equal prescribed travel on the canonical speed clock",
            features_per_row=("held_nominal_force_wheel_xy_and_hub_y_n", "wheel_reference_displacement_m", "composite_force_intercept_n"),
            config=params, model=model.diagnostics, donors=[donor.provenance for donor in donors],
            gain_source=artifact(gains), fit_source_sha256=sha256(Path(__file__)),
            gp_source_sha256=sha256(Path(__file__).with_name("conditional_phase_gp.py")),
            **({"streamed_gp_source_sha256": sha256(Path(__file__).with_name("conditional_phase_gp_streamed.py")),
                "working_buffer_policy": "Disk-mapped donor bins and query forecasts, support labels computed by block"}
               if streamed else {}),
            **({"training_row_cache": cache_info} if cache_training_rows else {}),
            fit_and_export_wall_s=perf_counter()-started))
    return output/"shared_fit.json"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True,
                        help="Root containing cases/speed_* with native data or standalone compact C64R1 donors")
    parser.add_argument("--output", type=Path, required=True, help="Experiment root for the frozen model exports")
    parser.add_argument("--grid", choices=tuple(COARSE_FOLDERS), default="C64R1")
    parser.add_argument("--artifact-dir", type=Path, default=Path("."), help="Relative subfolder for targets, labels and bins in each case")
    parser.add_argument("--train-speed", type=float, action="append", help="Override the default training cohort; repeat per speed")
    parser.add_argument("--holdout-speed", type=float, action="append", help="Override query speeds; repeat per speed")
    parser.add_argument("--phase-speed", type=float, default=PHASE_SPEED)
    parser.add_argument("--end-s", type=float, default=END_S)
    parser.add_argument("--gains", type=Path, default=BETA_RECEIPT)
    parser.add_argument("--streamed", action="store_true", help="Use the block-streamed backend, automatic above eight donors")
    args = parser.parse_args()
    print(fit(args.dataset_root.resolve(), args.output.resolve(), args.grid, args.artifact_dir,
              args.train_speed or TRAIN_SPEEDS, args.holdout_speed or HOLDOUT_SPEEDS,
              args.phase_speed, args.end_s, args.gains.resolve(), streamed=args.streamed), flush=True)


if __name__ == "__main__":
    main()
