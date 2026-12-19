"""Export and read self-contained C64R1 training donors for the W01 speed GP."""

from argparse import ArgumentParser
from functools import lru_cache
import json
import os
from pathlib import Path
from shutil import copyfile

import numpy as np

from prepare_w01_speed_target import drive_cards
from run_contact_stability_bound import DOF, NODE
from run_gp_reference_baseline import read_json
from run_reference_feedback import sha256


SCHEMA = "w01-compact-c64r1-donor-v1"
FOLDER = "compact_r1"
COPIES = dict(bins="interval_table.npz", bins_audit="labels.json", target_audit="target_audit.json",
              labels_audit="independent_audit.json", geometry="geometry.json", mapping="node_mapping.csv",
              deck="CONTACT_0000.rad")
PAYLOADS = (*COPIES.values(), "outer_xy.npy", "native_layout.npz")


def compact_case_dir(root, speed):
    from fit_w01_grid_conditional_force_gp import speed_case
    return Path(root) / "cases" / speed_case(speed) / FOLDER


def is_compact_case(case):
    return (Path(case) / FOLDER).exists()


def _identity(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino


def compact_file_versions(case):
    folder = Path(case) / FOLDER
    return tuple(_identity(folder / name) for name in ("manifest.json", *PAYLOADS))


@lru_cache(maxsize=2048)
def _verified_hash(path, identity):
    return sha256(path)


def _manifest(folder, speed):
    """Verify the local archive and original audit chain, without opening source paths."""
    from fit_w01_grid_conditional_force_gp import BIN, REF_STEP, STEP, UPDATE
    manifest = read_json(folder / "manifest.json")
    clocks = manifest["clock"]
    if (manifest["schema"] != SCHEMA or manifest["grid"] != "C64R1" or manifest["speed_m_s"] != speed
            or set(manifest["files"]) != set(PAYLOADS) or clocks["position_step_s"] != REF_STEP
            or clocks["force_bin_s"] != BIN or clocks["previous_position_lag_s"] != STEP
            or clocks["feedback_step_s"] != UPDATE):
        raise ValueError(f"Unexpected compact W01 donor schema, speed or clock: {folder}")
    for name, expected in manifest["files"].items():
        path = folder / name
        identity = _identity(path)
        if identity[0] != expected["size_bytes"] or _verified_hash(path, identity) != expected["sha256"]:
            raise ValueError(f"Compact donor payload differs from its receipt: {path}")
    source = manifest["source_artifacts"]
    if set(source) != set(COPIES) | {"target", "labels"} or any(
            source[key]["sha256"] != manifest["files"][name]["sha256"] or
            source[key]["size_bytes"] != manifest["files"][name]["size_bytes"] for key, name in COPIES.items()):
        raise ValueError(f"Copied W01 source artifacts differ from original receipts: {folder}")
    target, labels, bins = (read_json(folder / COPIES[key]) for key in ("target_audit", "labels_audit", "bins_audit"))
    avg = bins["avg2us"]
    if (not all(audit["passed"] and audit["checks"] and all(audit["checks"].values()) for audit in (target, labels))
            or target["speed_m_s"] != speed or labels["speed_m_s"] != speed
            or target["sha256"] != source["target"]["sha256"] or target["bytes"] != source["target"]["size_bytes"]
            or labels["target"]["sha256"] != target["sha256"] or avg["target_sha256"] != target["sha256"]
            or labels["labels"]["sha256"] != source["labels"]["sha256"]
            or bins["native"]["sha256"] != source["labels"]["sha256"] or avg["source_sha256"] != bins["native"]["sha256"]
            or avg["interval_table"]["sha256"] != source["bins"]["sha256"] or avg["active_dofs"] != 129
            or target["active_dofs"] != 129 or target["capture_cells"] != clocks["native_label_cells"]
            or target["position_records"] != clocks["native_label_cells"] + 1
            or target["last_capture_tt_s"] != clocks["last_capture_s"]
            or target["ghost_position_tt_s"] != clocks["last_position_s"] or avg["averaging_interval_s"] != BIN):
        raise ValueError(f"Compact donor disagrees with the original inverse/target/binning audits: {folder}")
    return manifest


def _open_reference(folder, manifest):
    from fit_w01_grid_conditional_force_gp import native_layout
    geometry = read_json(folder / COPIES["geometry"])
    with np.load(folder / "native_layout.npz", allow_pickle=False) as layout:
        dofs, nodes = layout["dofs"], layout["nodes"]
    curve, scales = drive_cards(folder / COPIES["deck"])
    if (dofs.dtype != DOF or nodes.dtype != NODE or dofs.shape != (129,) or nodes.shape != (geometry["nodes"],)
            or geometry["level"] != "C64R1" or geometry["drive_speed_mps"] != manifest["speed_m_s"]
            or scales[0] != manifest["speed_m_s"] or geometry["dt_cap_s"] != manifest["clock"]["position_step_s"]):
        raise ValueError(f"Unexpected C64R1 node layout or drive: {folder}")
    moving, slots, axes = native_layout(dofs, nodes, geometry, folder / COPIES["mapping"])
    outer = moving[moving["role"] == 1]
    outer_slots = {int(node): i for i, node in enumerate(outer["id"])}
    slots = np.asarray([outer_slots[int(node)] for node in moving["id"][slots]])
    states = np.load(folder / "outer_xy.npy", mmap_mode="r", allow_pickle=False)
    if (len(outer) != 64 or not np.isfinite(outer["q0"]).all() or states.dtype != np.dtype("<f8")
            or states.shape != (manifest["clock"]["native_label_cells"] + 1, len(outer), 2)
            or not states.flags.c_contiguous):
        raise ValueError(f"Unexpected compact position dimensions or dtype: {folder}")
    return (states, slots, axes, outer), dofs, nodes, geometry, curve, tuple(scales)


def compact_reference(case, speed, *, order="dof"):
    """Open the compact, sample_positions-compatible reference in a specified node order."""
    from score_w01_radial_grid import observer_slots, outer_ids
    folder = Path(case) / FOLDER
    manifest = _manifest(folder, speed)
    reference, _, _, geometry, curve, _ = _open_reference(folder, manifest)
    states, slots, axes, outer = reference
    if order == "geometry":
        slots = np.repeat(observer_slots(outer["id"], outer_ids(geometry)), 2)
        axes = np.tile([0, 1], len(outer))
    elif order == "id":
        indices = np.lexsort((axes, outer["id"][slots]))
        slots, axes = slots[indices], axes[indices]
    elif order != "dof":
        raise ValueError(f"Unsupported compact reference order: {order}")
    source = manifest["source_artifacts"]
    receipt = dict(path=source["target"]["path"], sha256=source["target"]["sha256"],
                   compact_position_path=str(folder / "outer_xy.npy"),
                   compact_position_sha256=manifest["files"]["outer_xy.npy"]["sha256"],
                   target_audit=str(folder / COPIES["target_audit"]), target_audit_sha256=source["target_audit"]["sha256"],
                   speed_m_s=speed, last_capture_s=manifest["clock"]["last_capture_s"])
    return (states, slots, axes, outer), outer["q0"][slots, axes], curve, receipt


def read_compact_donor(case, speed, work_array=None):
    """Return the same force bins, DOF layout, drive and sampled reference as a full donor."""
    from fit_w01_grid_conditional_force_gp import BIN, UPDATE, Donor, speed_case
    folder = Path(case) / FOLDER
    manifest = _manifest(folder, speed)
    reference, dofs, nodes, _, curve, scales = _open_reference(folder, manifest)
    with np.load(folder / COPIES["bins"], allow_pickle=False) as table:
        edges, bins = table["edges_s"], table["force_n"]
    coverage = manifest["clock"]
    if (edges.dtype != np.dtype("<f8") or bins.dtype != np.dtype("<f8") or edges.ndim != 1 or len(edges) < 3
            or bins.shape != (len(edges)-1, len(dofs)) or edges[0] != 0. or not np.isfinite(edges).all()
            or not np.isfinite(bins).all() or not np.allclose(np.diff(edges)[:-1], BIN, rtol=0., atol=2e-15)
            or not 0. < edges[-1]-edges[-2] <= BIN+2e-15):
        raise ValueError(f"Invalid compact force bin table: {folder}")
    if abs(edges[-1]-edges[-2]-BIN) > 2e-15:
        bins = bins[:-1]
    last = min(coverage["last_position_s"], (2*len(bins)-1)*UPDATE)
    if last != coverage["last_complete_training_update_s"]:
        raise ValueError(f"Compact donor complete bins disagree with recorded coverage: {folder}")
    if work_array is not None:
        staged = work_array(f"{speed_case(speed)}_bins.work", bins.shape)
        staged[:] = bins
        bins = staged
    provenance = dict(speed_m_s=speed, native_label_cells=coverage["native_label_cells"],
                      last_complete_training_update_s=last, artifacts=manifest["source_artifacts"],
                      compact_manifest=str(folder / "manifest.json"), compact_manifest_sha256=sha256(folder / "manifest.json"))
    return Donor(speed, dofs, nodes, reference, bins, last, curve, scales, provenance)


def _write_positions(folder, donor):
    states, _, _, moving = donor.reference
    slots = np.flatnonzero(moving["role"] == 1)
    if len(slots) != 64:
        raise ValueError("C64R1 compact format requires 64 free outer wheel nodes")
    with (folder / "outer_xy.npy").open("wb") as output:
        np.lib.format.write_array_header_1_0(output, dict(descr="<f8", fortran_order=False,
                                                        shape=(len(states), len(slots), 2)))
        for start in range(0, len(states), 1024):
            rows = states[start:start+1024][:, slots, :2]
            if not np.isfinite(rows).all():
                raise ValueError(f"Nonfinite source positions at or after row {start}")
            np.ascontiguousarray(rows, dtype="<f8").tofile(output)


def export_donor(source_root, compact_root, speed, *, artifact_dir=Path(".")):
    """Publish one independently verified donor by rename; retries reuse the staging directory."""
    from fit_w01_grid_conditional_force_gp import BIN, REF_STEP, STEP, UPDATE, read_donor, speed_case
    if os.name == "nt":
        from run_w01_speed_holdout_references import exclusive_case as lock
    else:
        from run_w01_raw_campaign import lock
    source_root, compact_root = Path(source_root).resolve(), Path(compact_root).resolve()
    artifact_dir = Path(artifact_dir)
    if (source_root == compact_root or source_root in compact_root.parents or compact_root in source_root.parents
            or artifact_dir.is_absolute() or ".." in artifact_dir.parts):
        raise ValueError("Use separate source and compact roots and a case-relative artifact directory")
    source_case = source_root / "cases" / speed_case(speed)
    if is_compact_case(source_case / artifact_dir):
        raise ValueError(f"Expected an audited full source donor: {source_case}")
    dest = compact_case_dir(compact_root, speed)
    if not dest.resolve().is_relative_to(compact_root):
        raise ValueError(f"Compact destination points outside its root: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with lock(dest.parent / ".compact-export.lock"):
        # Revalidate against the requested source: an equal speed alone does not imply an equal donor.
        native_paths = [source_case / artifact_dir / path for path in
                        ("target_r1_025/w01_target.bin", "labels_r1/correction_native.bin")]
        native_versions = [_identity(path) for path in native_paths]
        original = read_donor(source_root, "C64R1", artifact_dir, speed)
        source = original.provenance["artifacts"]
        if dest.exists():
            existing = _manifest(dest, speed)
            if any((v["sha256"], v["size_bytes"]) != (existing["source_artifacts"][k]["sha256"],
                   existing["source_artifacts"][k]["size_bytes"]) for k, v in source.items()):
                raise ValueError(f"Compact speed already exists with different source content: {dest}")
            return dest / "manifest.json"
        stage = dest.with_name(".compact_r1.pending")
        stage.mkdir(exist_ok=True)
        expected_files = {*PAYLOADS, "manifest.json"}
        if (stage.resolve() != stage or any(entry.name not in expected_files or entry.is_symlink()
                or not entry.is_file() or entry.stat().st_nlink != 1 for entry in stage.iterdir())):
            raise ValueError(f"Unexpected files in compact export staging: {stage}")
        identities = {k: _identity(Path(v["path"])) for k, v in source.items()}
        for key, name in COPIES.items():
            copyfile(source[key]["path"], stage / name)
        np.savez(stage / "native_layout.npz", dofs=original.dofs, nodes=original.target_nodes)
        _write_positions(stage, original)
        if (any(_identity(Path(source[k]["path"])) != stamp for k, stamp in identities.items())
                or native_versions != [_identity(path) for path in native_paths]):
            raise ValueError(f"W01 source changed during compact export: {source_case}")
        audit = read_json(stage / COPIES["target_audit"])
        manifest = dict(schema=SCHEMA, grid="C64R1", speed_m_s=speed, source_artifacts=source,
                        source_case=str(source_case), source_artifact_dir=str(artifact_dir),
                        position_order="Original target node order restricted to role 1; absolute X and Y.",
                        clock=dict(native_label_cells=original.provenance["native_label_cells"],
                                   last_capture_s=audit["last_capture_tt_s"], last_position_s=audit["ghost_position_tt_s"],
                                   last_complete_training_update_s=original.last_time_s, position_step_s=REF_STEP,
                                   previous_position_lag_s=STEP, feedback_step_s=UPDATE, force_bin_s=BIN),
                        files={name: dict(size_bytes=(stage / name).stat().st_size, sha256=sha256(stage / name))
                               for name in PAYLOADS})
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        _manifest(stage, speed)
        stage.rename(dest)
        return dest / "manifest.json"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", "--source", required=True, type=Path)
    parser.add_argument("--compact-root", "--output-root", required=True, type=Path)
    parser.add_argument("--speeds", required=True, nargs="+")
    parser.add_argument("--artifact-dir", type=Path, default=Path("."))
    args = parser.parse_args()
    for value in args.speeds:
        speed = float(value.removeprefix("speed_").replace("p", "."))
        print(export_donor(args.source_root, args.compact_root, speed, artifact_dir=args.artifact_dir), flush=True)


if __name__ == "__main__":
    main()
