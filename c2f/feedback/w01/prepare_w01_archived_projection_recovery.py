"""Recover W01 wide-pilot targets with penetration depth recorded for the experiment."""

from argparse import ArgumentParser
from pathlib import Path

from prepare_w01_intercept_targets import build, static_projection_layout
from prepare_w01_low_speed_recovery import (
    accepted_pilot_sources, audit_archived_projection, prepare_archived_projection,
    publish_r1_target, recovery_output, require,
)
from run_gp_reference_baseline import read_json
from run_reference_feedback import sha256, write_status
from stage_w01_wide_speed import DATA


SPEEDS = (2.30, 2.50, 3.00)
EXPERIMENT = DATA.with_name("c64r1_wide_no_depth_cutoff_20261204_r01")
SCHEMA = "w01-wide-pilot-depth-diagnostic-v1"


def archives(speed):
    horizon, sources, source, receipt = audit_archived_projection(speed, cap_m=None, schema=SCHEMA)
    return horizon, sources, source, dict(receipt, depth_magnitude_enforced=False)


def prepare(speed, output):
    require(speed in SPEEDS, "Only the 2.30, 2.50 and 3.00 m/s archived pilots are supported")
    return prepare_archived_projection(speed, output, EXPERIMENT, archives)


def prepare_fresh(speed, output):
    output = recovery_output(speed, output, EXPERIMENT)
    case, entry, sources = accepted_pilot_sources(speed)
    horizon = entry["label_end_s"]
    coarse = sources["coarse_r1"]
    fine = sources["fine_f2"]
    deck = case / "coarse_r2"
    expected = entry["decks"]["coarse_r2"]["sha256"]
    require(all(sha256(deck / name) == expected[name]
                for name in ("CONTACT_0000.rad", "geometry.json", "otto_gpts.dat")),
            "The raw case no longer matches the staged R2 layout inputs")

    output.mkdir(parents=True, exist_ok=False)
    layout = static_projection_layout(output, deck)
    sources["projection_layout"] = layout
    fine_audit = output / "window_source_audit.json"
    r2, _ = build(output, speed, label_end=horizon, coarse=layout, fine=fine,
                  source_audit_path=fine_audit, native_r1=coarse, enforce_contact_depth=False)
    projected = output / "target_projected_025" / "w01_target.bin"
    projection = read_json(projected.with_name("target_audit.json"))
    r2_audit = r2.with_name("target_audit.json")
    strict = read_json(r2_audit)
    require(projection.get("depth_magnitude_enforced") is False
            and strict["source_sha256"] == projection["sha256"]
            and strict["active_components_preserved_bitwise"],
            "The fresh projection does not match its contact and kinematics evidence")
    receipt = dict(
        schema=SCHEMA, speed_m_s=speed, label_end_s=horizon,
        native_step_s=projection["native_dt_s"], projection_mode="fresh_from_accepted_raw",
        original_rejection=None, experimental_cap_m=None, depth_magnitude_enforced=False,
        projected_depth_bound_m=projection["between_frame_overlap_upper_m"],
        projected_bytes=projection["bytes"], sha256=projection["sha256"], projected_path=str(projected),
        capture_cells=projection["capture_count"], position_records=projection["record_count"],
        archive_manifest_sha256=sha256(case.parent.parent / "manifest.json"),
        fine_window_audit_sha256=sha256(fine_audit), projection_layout_sha256=sha256(layout / "layout.json"),
        fine_source=str(fine), coarse_source=str(coarse),
    )
    source_audit = output / "projection_recovery_evidence.json"
    write_status(source_audit, receipt)
    strict["experimental_projection"] = dict(path=str(source_audit), sha256=sha256(source_audit))
    write_status(r2_audit, strict)
    return publish_r1_target(output, horizon, sources, receipt)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--speed", type=float, required=True, help="Archived pilot speed, or accepted speed with --fresh")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fresh", action="store_true", help="Construct the projection from an accepted R1 and F2 pair")
    args = parser.parse_args()
    run = prepare_fresh if args.fresh else prepare
    print(run(args.speed, args.output), flush=True)


if __name__ == "__main__":
    main()
