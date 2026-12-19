"""Prepare isolated 0.50 and 1.00 m/s W01 targets from archived projection evidence."""

from argparse import ArgumentParser
from pathlib import Path
import struct

import numpy as np

from extended_speed_pipeline import saved_projection_skip
from fit_w01_grid_conditional_force_gp import speed_case
from prepare_w01_intercept_targets import _read_static_layout
from prepare_w01_speed_target import drive_cards, patch_prescribed
from run_gp_reference_baseline import read_json
from run_w01_intercept_cohort import absolute_path, raw_attempts
import run_w01_speed_references as raw
from run_reference_feedback import sha256, write_status
from stage_w01_wide_speed import DATA, SCHEMA
from w01_radial_inverse import project


SPEEDS = (0.50, 1.00)
ORIGINAL_LIMIT_M = 0.000160
EXPERIMENTAL_LIMIT_M = 0.000165
EXPERIMENT = DATA.with_name("c64r1_wide_low_depth165_20261203_r01")
MESHES = ("coarse_r1", "fine_f2")
TARGET_HEADER = struct.Struct("<8siiqq")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit_archives(speed):
    require(speed in SPEEDS, "Only the 0.50 and 1.00 m/s recovery pilots are supported")
    return audit_archived_projection(speed, cap_m=EXPERIMENTAL_LIMIT_M,
                                     schema="w01-low-speed-pilot-projection-override-v1")


def accepted_pilot_sources(speed):
    data = DATA.resolve(strict=True)
    manifest_path = data / "manifest.json"
    manifest = read_json(manifest_path)
    name = speed_case(speed)
    entry = manifest["cases"][name]
    require(manifest["schema"] == SCHEMA and manifest["grid"] == "C64R1"
            and Path(manifest["data_root"]).resolve() == data
            and entry["role"] == "train" and entry["speed_m_s"] == speed,
            "The archived wide-speed manifest does not bind this pilot")
    case = data / "cases" / name
    horizon = entry["label_end_s"]
    sources = raw_attempts(data, manifest, name, meshes=MESHES)
    require(sources is not None and set(sources) == set(MESHES), "Missing accepted pilot archives")
    for asset, grid in zip(MESHES, ("C64R1", "F2")):
        folder = sources[asset]
        spec = entry["decks"][asset]
        require(absolute_path(spec["path"], data) == case / asset and folder.is_relative_to(case / asset / "attempts"),
                f"Unexpected archived {grid} attempt: {folder}")
        state = read_json(case / asset / "raw_status.json")
        geometry = read_json(folder / "geometry.json")
        require(state["state"] == "complete" and state["clock"]["normal_termination"] is True
                and state["clock"]["last_native_time_s"] >= horizon + raw.DT
                and state["clock"]["native_step_s"] == raw.DT
                and state["input_sha256"] == spec["sha256"]
                and geometry["level"] == grid and geometry["drive_speed_mps"] == speed
                and geometry["dt_cap_s"] == raw.DT,
                f"The archived {grid} attempt is inconsistent with the staged pilot")
        require(all(sha256(folder / path) == spec["sha256"][path] for path in raw.CORE),
                f"The archived {grid} inputs changed: {folder}")
    return case, entry, sources


def audit_archived_projection(speed, *, cap_m, schema):
    case, entry, sources = accepted_pilot_sources(speed)
    horizon = entry["label_end_s"]
    manifest_path = case.parent.parent / "manifest.json"
    layout = case / "projection_layout_c64r2"
    layout_receipt = _read_static_layout(layout)
    layout_decks = entry["decks"]["coarse_r2"]["sha256"]
    require(all(layout_receipt["sha256"][path] == layout_decks[path]
                for path in ("CONTACT_0000.rad", "geometry.json", "otto_gpts.dat")),
            "The R2 projection layout differs from the staged pilot")
    sources["projection_layout"] = layout
    curves = [drive_cards(folder / "CONTACT_0000.rad") for folder in sources.values()]
    require(all(np.array_equal(curve, curves[0][0]) and scales == curves[0][1]
                for curve, scales in curves[1:]), "The archived sources use different drive cards")

    skip = saved_projection_skip(case, speed, horizon, sources)
    rejection = read_json(case / "projection_skip.json")
    evidence = rejection["evidence"]
    require(skip and rejection["schema"] == "w01-r1-f2-projection-depth-skip-v1"
            and evidence["limit_m"] == ORIGINAL_LIMIT_M,
            "Expected an audited rejection at the original 0.160 mm cap")
    if cap_m is not None:
        require(evidence["bound_m"] < cap_m,
                f"The original rejection exceeds the {cap_m * 1000:.3f} mm experimental cap")
    window = read_json(case / "window_source_audit.json")
    require(set(window["inputs"]) == {"CONTACT_0000.rad", "CONTACT_0001.rad", "geometry.json",
            "panel_history.csv", "selected_states.bin", "engine.log", "exit_code.txt"}
            and all(sha256(sources["fine_f2"] / path) == digest for path, digest in window["inputs"].items()),
            "The archived F2 files no longer match the original window audit")
    source = case / "target_projected_025/w01_target.bin.part"
    with source.open("rb") as stream:
        magic, nodes, moving, frames, captures = TARGET_HEADER.unpack(stream.read(TARGET_HEADER.size))
    expected = TARGET_HEADER.size + nodes * 24 + frames * (68 + 48 * moving)
    require((magic, nodes, moving) == (b"W01NAT2\0", 403, 193)
            and captures == round(horizon / raw.DT) + 1 and frames == captures + 1
            and frames == evidence["native_frames"]
            and source.stat().st_size == expected == evidence["projected_bytes"],
            f"The recovered projection is incomplete: {source}")
    return horizon, sources, source, dict(
        schema=schema,
        speed_m_s=speed, label_end_s=horizon, native_step_s=raw.DT,
        original_rejection=skip, experimental_cap_m=cap_m,
        projected_depth_bound_m=evidence["bound_m"],
        projected_bytes=expected, sha256=evidence["projected_sha256"],
        projected_path=str(source), capture_cells=captures, position_records=frames,
        archive_manifest_sha256=sha256(manifest_path), fine_window_audit_sha256=evidence["source_audit_sha256"],
        projection_layout_sha256=rejection["projection_layout_sha256"],
        fine_source=str(sources["fine_f2"]), coarse_source=str(sources["coarse_r1"]),
    )


def prepare(speed, output):
    return prepare_archived_projection(speed, output, EXPERIMENT, audit_archives)


def recovery_output(speed, output, experiment_root):
    output = Path(output).resolve()
    experiment = experiment_root.absolute() / "cases" / speed_case(speed)
    require(output == experiment or (output.is_relative_to(raw.REPO) and output != raw.REPO),
            "Use a new D: workspace directory or the named experimental F: case")
    if output.exists():
        raise FileExistsError(output)
    return output


def prepare_archived_projection(speed, output, experiment_root, audit):
    output = recovery_output(speed, output, experiment_root)
    raw.add_import_paths(raw.REPO)
    from geometry_c64r2 import g

    horizon, sources, source, receipt = audit(speed)
    output.mkdir(parents=True, exist_ok=False)
    source_audit = output / "projection_recovery_evidence.json"
    write_status(source_audit, receipt)

    coarse = sources["coarse_r1"]
    fine = sources["fine_f2"]
    layout = sources["projection_layout"]
    r2 = output / "target_r2_025" / "w01_target.bin"
    r2_audit = r2.with_name("target_audit.json")
    strict = patch_prescribed(source, coarse, fine, r2, speed, g.RADIUS,
                              target_layout=layout, source_audit=source_audit)
    require(strict["source_sha256"] == receipt["sha256"] and strict["active_components_preserved_bitwise"],
            "The prescribed boundary patch did not retain all active projected state components")
    strict["experimental_projection"] = dict(path=str(source_audit), sha256=sha256(source_audit))
    write_status(r2_audit, strict)
    return publish_r1_target(output, horizon, sources, receipt)


def publish_r1_target(output, horizon, sources, receipt):
    source_audit = output / "projection_recovery_evidence.json"
    r2 = output / "target_r2_025" / "w01_target.bin"
    r2_audit = r2.with_name("target_audit.json")
    r1_folder = output / "target_r1_025"
    audited = project(r2, r2_audit, sources["projection_layout"], sources["coarse_r1"], r1_folder, horizon)
    require(audited["passed"] and audited["active_dofs"] == 129
            and audited["capture_cells"] == receipt["capture_cells"],
            "The independently audited C64R1 target is incomplete")
    target = r1_folder / "w01_target.bin"
    result = output / "prepared_target.json"
    write_status(result, dict(receipt, passed=True, target=str(target), target_sha256=audited["sha256"],
                             target_audit=str(r1_folder / "target_audit.json"),
                             target_audit_sha256=sha256(r1_folder / "target_audit.json"),
                             experimental_projection_evidence=str(source_audit),
                             source_digest_verified_during_boundary_patch=True))
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--speed", type=float, choices=SPEEDS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(prepare(args.speed, args.output), flush=True)


if __name__ == "__main__":
    main()
