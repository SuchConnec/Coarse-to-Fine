"""Publish and read the W01 C64R1 gp-training-data-v1 companion to compact_r1."""

from argparse import ArgumentParser
from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from compact_w01_donor import (COPIES, _identity, _manifest, _open_reference, _verified_hash,
                               compact_case_dir, compact_file_versions)
from fit_w01_grid_conditional_force_gp import BIN, REF_STEP, STEP, UPDATE
from fit_w01_speed_surrogates import BETA_RECEIPT, sample_positions
from prepare_w01_speed_target import native_times


SCHEMA = "gp-training-data-v1"
GENERATOR = "w01-c64r1-common-v1"
FOLDER = "gp_training_data_v1"
ROLE = {"train", "dev", "holdout"}
PAYLOADS = ("nominal_impulse.npy", "reference_v_minus.npy", "clocks.npz")
CHUNK = 2048
F64 = np.dtype("<f8")


@dataclass(frozen=True)
class ReferencePositions:
    """Read initial-anchor displacements in the receipt's ordered reference channels."""

    states: np.ndarray
    slots: np.ndarray
    axes: np.ndarray
    origin_m: np.ndarray

    @property
    def shape(self):
        return len(self.states), len(self.slots)

    def __getitem__(self, rows):
        return self.states[rows][..., self.slots, self.axes] - self.origin_m


@dataclass(frozen=True)
class CommonTraining:
    manifest_path: Path
    receipt: dict
    nominal_impulse: np.ndarray
    reference_q: ReferencePositions
    reference_v_minus: np.ndarray
    clocks: dict


def _receipt(path):
    version = _identity(path)
    return dict(size_bytes=version[0], sha256=_verified_hash(path, version))


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _locations(compact_root, speed, output_root):
    root = Path(compact_root).resolve()
    compact = compact_case_dir(root, speed)
    output = root if output_root is None else Path(output_root).resolve()
    dest = compact_case_dir(output, speed).with_name(FOLDER)
    if not compact.resolve().is_relative_to(root) or not dest.resolve().is_relative_to(output):
        raise ValueError("W01 common training roots contain paths outside their declared directories")
    return compact, dest


def _source(compact, speed):
    manifest = _manifest(compact, speed)
    reference, dofs, _, geometry, curve, scales = _open_reference(compact, manifest)
    clock = manifest["clock"]
    audit = _json(compact / COPIES["target_audit"])
    bin_audit = _json(compact / COPIES["bins_audit"])["avg2us"]
    with np.load(compact / COPIES["bins"], allow_pickle=False) as table:
        edges, force = table["edges_s"], table["force_n"]
    duration = np.diff(edges)
    if (edges.dtype != F64 or force.dtype != F64 or edges.ndim != 1 or len(edges) < 3
            or edges[0] != 0 or not np.isfinite(edges).all() or not np.isfinite(force).all()
            or force.shape != (len(duration), len(dofs)) or len(duration) != bin_audit["bins"]
            or not np.allclose(duration[:-1], BIN, rtol=0, atol=2e-15)
            or not 0 < duration[-1] <= BIN + 2e-15
            or edges[-1] != bin_audit["coverage_end_s"]
            or abs(edges[-1] - (clock["last_capture_s"] + REF_STEP/2)) > 2e-14):
        raise ValueError(f"Invalid W01 physical force intervals: {compact}")
    complete = len(duration) - int(abs(duration[-1] - BIN) > 2e-15)
    if min(clock["last_position_s"], (2*complete-1)*UPDATE) != clock["last_complete_training_update_s"]:
        raise ValueError(f"W01 complete bins disagree with training coverage: {compact}")

    states, slots, axes, outer = reference
    position_t = native_times(len(states), REF_STEP)
    if not np.allclose(position_t[-2:], [clock["last_capture_s"], clock["last_position_s"]], rtol=0, atol=2e-14):
        raise ValueError(f"W01 position-clock reconstruction disagrees with native audited clock: {compact}")
    last_native_cycle = (clock["native_label_cells"] - 1)//2
    native_t = native_times(last_native_cycle + 1, STEP)
    feedback_t = native_t[::2]
    old_t = np.maximum(0., feedback_t - STEP/2)
    clocks = dict(nominal_start_s=edges[:-1], nominal_stop_s=edges[1:], nominal_effective_duration_s=duration,
                  reference_q_time_s=position_t, reference_v_minus_time_s=old_t,
                  feedback_time_s=feedback_t, native_integration_time_s=native_t)
    q = ReferencePositions(states, slots, axes, outer["q0"][slots, axes])
    return manifest, reference, dofs, geometry, curve, scales, audit, force, clocks, q


def _events(geometry, clocks, source_clock):
    observed_end = source_clock["last_capture_s"]
    events = [dict(name=key, time_s=float(geometry[key]), source="geometry.json") for key in
              ("damping_stop_s", "drive_start_s", "drive_ramp_end_s")]
    for event in events:
        event["observed"] = 0 <= event["time_s"] <= observed_end
    return dict(known_events=sorted(events, key=lambda event: event["time_s"]),
                windows=dict(reference_position=dict(available=True, start_s=0., stop_s=observed_end,
                             terminal_ghost_s=source_clock["last_position_s"]),
                             nominal_impulse=dict(available=True, start_s=0., stop_s=float(clocks["nominal_stop_s"][-1])),
                             complete_training=dict(available=True, start_s=0.,
                                                    stop_s=source_clock["last_complete_training_update_s"]),
                             obstacle_contact=dict(available=False, start_s=None, stop_s=None,
                                                   reason="Compact training payload has no contact event observation.")))


def _metadata(compact, role, source):
    manifest, _, dofs, geometry, curve, scales, audit, _, clocks, q = source
    gains = _json(BETA_RECEIPT)
    beta_q, beta_v = (float(gains[key]) for key in ("linear_gp_beta_q_s2", "linear_gp_beta_v_s1"))
    if not np.isfinite([beta_q, beta_v]).all() or beta_q >= 0 or beta_v >= 0:
        raise ValueError("W01 fixed-PD receipt must contain finite negative native gains")
    pairs = dict(zip(audit["coarse_moving_external_ids"], audit["source_moving_external_ids"], strict=True))
    force_channels = [dict(external_node_id=int(dof["id"]), internal_node_id=int(dof["internal"]),
                           direction="XY"[dof["axis"]], coordinate_system="global_inertial",
                           force_unit="N", impulse_unit="N*s", mass_kg=float(dof["mass"]),
                           control="fixed_pd" if dof["role"] == 1 else "nominal_only") for dof in dofs]
    reference_channels = [dict(force_channel=int(index), external_node_id=int(dofs[index]["id"]),
                               source_c64r2_node_id=pairs[int(dofs[index]["id"])],
                               direction="XY"[dofs[index]["axis"]], coordinate_system="global_inertial",
                               position_unit="m", velocity_unit="m/s", origin_m=float(origin),
                               mass_kg=float(dofs[index]["mass"]), kp_s_inv2=-beta_q, kd_s_inv=-beta_v)
                          for index, origin in zip(np.flatnonzero(dofs["role"] == 1), q.origin_m, strict=True)]
    clock = manifest["clock"]
    return dict(schema=SCHEMA, generator_version=GENERATOR, case_id=compact.parent.name, role=role,
                inputs=dict(speed_m_s=float(scales[0]), initial_spin_rad_s=float(scales[1]),
                            drive_curve_time_s_multiplier=curve.tolist()),
                mesh=dict(fine="F2", intermediate="C64R2", coarse="C64R1"),
                source=dict(compact_manifest=_receipt(compact / "manifest.json"),
                            compact_payloads=manifest["files"], original_artifacts=manifest["source_artifacts"],
                            c64r2_target=audit["source_target"], c64r2_projection_audit=audit["source_audit"],
                            c64r2_geometry=audit["source_geometry"], gains=_receipt(BETA_RECEIPT)),
                material_mapping=dict(operation=audit["operation"], geometry_check=audit["geometry_check_source"],
                                      f2_to_c64r2="Frozen constrained material-point projection in C64R2 source audit",
                                      coarse_to_c64r2=sorted([coarse, finer] for coarse, finer in pairs.items()),
                                      projection_condition=geometry["projection_condition"]),
                force_channels=force_channels, reference_channels=reference_channels,
                gains=dict(native_beta_q_s_inv2=beta_q, native_beta_v_s_inv=beta_v,
                           convention="F_PD = M*(kp*(q_ref-q) + kd*(v_ref_minus-v_minus))"),
                clock=dict(position_step_s=REF_STEP, native_integration_step_s=STEP, feedback_step_s=UPDATE,
                           nominal_bin_s=BIN, source_extent=clock,
                           reference_q="Source native accumulated float64 time, including the terminal ghost position.",
                           reference_query="Linear interpolation of absolute positions on the fixed 0.25 us cycle grid, matching W01 fitting.",
                           reference_v_minus="(Q(t_n)-Q(max(0,t_n-0.5 us)))/0.5 us at feedback steps on the native accumulated clock.",
                           velocity_initial_condition="The t_n=0 initial boundary has dt1=0 and v_minus=0.",
                           velocity_hold="At native feedback the reference is sampled at the indexed feedback step and its update is held for two native cycles.",
                           nominal_hold="Piecewise-constant F=J/effective_duration on the physical interval. Native kicks use cell overlap.",
                           nominal_source_cell="[t-dt1/2,t+dt2/2] with initial dt1=0; physical bins include the last partial bin."),
                events=_events(geometry, clocks, clock),
                fields=dict(nominal_impulse=dict(file=PAYLOADS[0], shape=[len(clocks["nominal_start_s"]), len(dofs)], dtype="<f8"),
                            reference_q=dict(storage="logical_view", source_case_file="compact_r1/outer_xy.npy",
                                             shape=list(q.shape), dtype="<f8", convention="Ordered absolute positions minus channel origin."),
                            reference_v_minus=dict(file=PAYLOADS[1], shape=[len(clocks["feedback_time_s"]), q.shape[1]], dtype="<f8"),
                            clocks=dict(file=PAYLOADS[2], dtype="<f8")))


def _reference_velocity(reference, times):
    return (sample_positions(reference, times) - sample_positions(reference, np.maximum(0., times-STEP)))/STEP


def _payloads(folder, source, receipt):
    _, reference, _, _, _, _, _, force, expected_clocks, q = source
    files = receipt["files"]
    if set(files) != set(PAYLOADS) or any(_receipt(folder / name) != files[name] for name in PAYLOADS):
        raise ValueError(f"W01 common payload differs from its receipt: {folder}")
    with np.load(folder / PAYLOADS[2], allow_pickle=False) as table:
        clocks = {name: table[name] for name in table.files}
    if set(clocks) != set(expected_clocks) or any(clocks[key].dtype != F64 or not np.array_equal(clocks[key], clock)
                                                 for key, clock in expected_clocks.items()):
        raise ValueError(f"W01 common physical clocks differ from the audited reconstruction: {folder}")
    duration = clocks["nominal_effective_duration_s"]
    time = clocks["feedback_time_s"]
    impulse, velocity = (np.load(folder / name, mmap_mode="r", allow_pickle=False) for name in PAYLOADS[:2])
    for field, values in (("nominal_impulse", impulse), ("reference_v_minus", velocity)):
        if values.dtype != F64 or list(values.shape) != receipt["fields"][field]["shape"] or not values.flags.c_contiguous:
            raise ValueError(f"Incorrect physical array shape, dtype or layout for W01 {field}: {folder}")
    for first in range(0, len(impulse), CHUNK):
        rows = slice(first, first+CHUNK)
        if not np.array_equal(impulse[rows], force[rows]*duration[rows, None]):
            raise ValueError(f"W01 nominal impulse does not match average force times effective duration: {folder}")
    for first in range(0, len(velocity), CHUNK):
        rows = slice(first, first+CHUNK)
        if not np.isfinite(velocity[rows]).all() or not np.array_equal(velocity[rows], _reference_velocity(reference, time[rows])):
            raise ValueError(f"W01 reference velocity does not match the corresponding old half-step: {folder}")
    for first in range(0, q.shape[0], CHUNK):
        if not np.isfinite(q[first:first+CHUNK]).all():
            raise ValueError(f"Nonfinite W01 reference displacement: {folder}")
    return impulse, velocity, clocks


def _open(folder, source, metadata):
    path = folder / "manifest.json"
    receipt = _json(path)
    fields = ("files", "storage_bytes", "passed")
    if (receipt.get("passed") is not True or {k: v for k, v in receipt.items() if k not in fields} != metadata):
        raise ValueError(f"W01 common receipt differs from the compact source, clock, mapping or split: {path}")
    impulse, velocity, clocks = _payloads(folder, source, receipt)
    core = sum(entry["size_bytes"] for entry in metadata["source"]["compact_payloads"].values())
    core += metadata["source"]["compact_manifest"]["size_bytes"]
    extra = sum((folder / name).stat().st_size for name in (*PAYLOADS, "manifest.json"))
    if receipt["storage_bytes"] != dict(compact_r1=core, common_companion=extra, combined=core+extra):
        raise ValueError(f"W01 common storage accounting differs from actual files: {path}")
    return CommonTraining(path, receipt, impulse, source[-1], velocity, clocks)


def _write(folder, source, metadata):
    manifest, reference, _, _, _, _, _, force, clocks, _ = source
    np.save(folder / PAYLOADS[0], force * clocks["nominal_effective_duration_s"][:, None], allow_pickle=False)
    time = clocks["feedback_time_s"]
    with (folder / PAYLOADS[1]).open("xb") as stream:
        np.lib.format.write_array_header_1_0(stream, dict(descr="<f8", fortran_order=False,
                                                        shape=tuple(metadata["fields"]["reference_v_minus"]["shape"])))
        for first in range(0, len(time), CHUNK):
            _reference_velocity(reference, time[first:first+CHUNK]).astype(F64, copy=False).tofile(stream)
    np.savez(folder / PAYLOADS[2], **clocks)
    files = {name: _receipt(folder / name) for name in PAYLOADS}
    core = sum(entry["size_bytes"] for entry in manifest["files"].values())
    core += metadata["source"]["compact_manifest"]["size_bytes"]
    data_bytes = sum(entry["size_bytes"] for entry in files.values())
    total = data_bytes
    # Include the receipt itself in the byte count; only the size fields change on the next pass.
    while True:
        receipt = dict(metadata, files=files, passed=True,
                       storage_bytes=dict(compact_r1=core, common_companion=total, combined=core+total))
        encoded = (json.dumps(receipt, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
        if len(encoded) + data_bytes == total:
            break
        total = len(encoded) + data_bytes
    (folder / "manifest.json").write_bytes(encoded)


def open_common(compact_root, speed, *, role=None, output_root=None):
    """Validate and open a published case; archive source paths only serve as provenance."""
    compact, dest = _locations(compact_root, speed, output_root)
    role = _json(dest / "manifest.json")["role"] if role is None else role
    if role not in ROLE:
        raise ValueError(f"Unknown W01 split role: {role}")
    source = _source(compact, speed)
    return _open(dest, source, _metadata(compact, role, source))


def refresh_common(compact_root, speed, *, role="train", output_root=None):
    """Publish the companion by same-volume rename or verify a prior publication."""
    if role not in ROLE:
        raise ValueError(f"Unknown W01 split role: {role}")
    compact, dest = _locations(compact_root, speed, output_root)
    initial = compact_file_versions(compact.parent)
    source = _source(compact, speed)
    metadata = _metadata(compact, role, source)
    if dest.exists():
        return _open(dest, source, metadata).manifest_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".w01-common-", dir=dest.parent) as temp:
        stage = Path(temp) / FOLDER
        stage.mkdir()
        _write(stage, source, metadata)
        _open(stage, source, metadata)
        if compact_file_versions(compact.parent) != initial:
            raise ValueError(f"Compact source changed during W01 common publication: {compact}")
        try:
            stage.rename(dest)
        except OSError:
            if not dest.is_dir():
                raise
            _open(dest, source, metadata)
    return dest / "manifest.json"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--compact-root", type=Path, required=True)
    parser.add_argument("--speeds", nargs="+", required=True)
    parser.add_argument("--role", choices=sorted(ROLE))
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for value in args.speeds:
        speed = float(value.removeprefix("speed_").replace("p", "."))
        if args.verify:
            manifest = open_common(args.compact_root, speed, role=args.role, output_root=args.output_root).manifest_path
        else:
            manifest = refresh_common(args.compact_root, speed, role=args.role or "train", output_root=args.output_root)
        print(manifest, flush=True)


if __name__ == "__main__":
    main()
