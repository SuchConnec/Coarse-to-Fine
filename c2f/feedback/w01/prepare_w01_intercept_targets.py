"""Produce exact native F2 projections for the speed-only W01 campaign."""

from argparse import ArgumentParser
import csv
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

import run_w01_speed_references as raw
from prepare_w01_speed_target import drive_cards, export_scoring_target, patch_prescribed
from stage_w01_intercept_speed import DATA, LABEL_END_S


LAYOUT_FILES = ("geometry.json", "CONTACT_0000.rad", "otto_gpts.dat", "node_mapping.csv")
LAYOUT_SCHEMA = "w01-static-c64r2-projection-layout-v1"


def _read_static_layout(layout):
    receipt = json.loads((layout / "layout.json").read_text(encoding="utf-8"))
    if (receipt["schema"] != LAYOUT_SCHEMA or set(receipt["sha256"]) != set(LAYOUT_FILES)
            or any(raw.sha256(layout / name) != digest for name, digest in receipt["sha256"].items())):
        raise ValueError(f"Missing or changed static C64R2 projection inputs: {layout}")
    return receipt


def static_projection_layout(case, deck):
    """Publish the projection mesh from static inputs; its node map comes from the frozen mesh."""
    from w01_radial_inverse import REFERENCE, deck_coordinates, get_geometry, node_map

    case, deck = Path(case), Path(deck)
    layout = case / "projection_layout_c64r2"
    sources = {name: deck / name for name in LAYOUT_FILES}
    sources["node_mapping.csv"] = REFERENCE / "revisions/c64r2/C64R2_raw_01/node_mapping.csv"
    hashes = {key: raw.sha256(path) for key, path in sources.items()}
    if not layout.is_dir():
        case.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="projection_layout_", dir=case) as tmp:
            staged = Path(tmp) / layout.name
            staged.mkdir()
            for key, path in sources.items():
                shutil.copyfile(path, staged / key)
            meta = get_geometry(staged, 2)
            coordinates = deck_coordinates(staged / "CONTACT_0000.rad", meta)
            mapped = node_map(staged, meta)
            if coordinates.keys() != mapped.keys():
                raise ValueError("The static C64R2 node map differs from this case's deck")
            np.testing.assert_allclose([mapped[node] for node in coordinates], list(coordinates.values()),
                                       atol=1e-12, rtol=0.)
            raw.write_status(staged / "layout.json", {
                "schema": LAYOUT_SCHEMA, "sha256": hashes,
                "node_mapping_source": str(sources["node_mapping.csv"].resolve()),
                "deck_source": str(deck.resolve()),
            })
            _read_static_layout(staged)
            try:
                staged.rename(layout)
            except OSError:
                if not layout.is_dir():
                    raise
    if _read_static_layout(layout)["sha256"] != hashes:
        raise ValueError(f"Static projection inputs differ from the archived case layout: {layout}")
    return layout


def audit_fine_window(fine, speed, radius, label_end, receipt_path=None):
    """Verify the native F2 trajectory and the observation tail for this label window."""
    meta = json.loads((fine / "geometry.json").read_text(encoding="utf-8"))
    curve, scales = drive_cards(fine / "CONTACT_0000.rad")
    step = raw.DT
    if (meta["level"] != "F2" or meta["selected_grid"] != "C64R2"
            or len(meta["selected_nodes"]) != 193 or meta["dt_cap_s"] != step
            or meta["end_s"] < label_end + 3e-6
            or curve[0, 0] != 0.0 or abs(scales[0]-speed) > 1e-13
            or abs(scales[1]+speed/radius) > 1e-11
            or "NORMAL TERMINATION" not in (fine / "engine.log").read_text(errors="replace")):
        raise ValueError(f"Invalid scoped F2 source: {fine}")
    state_path, native_path = fine / "selected_states.bin", fine / "panel_history.csv"
    width = 1 + 4 * len(meta["selected_nodes"])
    rows, extra = divmod(state_path.stat().st_size, 8 * width)
    if extra or rows < round(label_end / 1e-6) + 4:
        raise ValueError(f"F2 fine observations lack the complete label window and ghost tail: {fine}")
    samples = np.memmap(state_path, mode="r", dtype="<f8", shape=(rows, width))
    for start in range(0, rows, 2048):
        block = samples[start:start+2048]
        if (not np.isfinite(block).all()
                or np.max(abs(block[:, 0]-1e-6*np.arange(start, start+len(block)))) > 1e-11):
            raise ValueError(f"Bad fine observer clock or nonfinite states: {fine}")
    last = 0.
    min_area, max_road = 1., 0.
    with native_path.open(newline="", encoding="ascii") as stream:
        for cycle, row in enumerate(csv.DictReader(stream)):
            time = float(row["time_s"])
            area, road = float(row["min_area_ratio"]), float(row["max_fixed_displacement"])
            if (int(row["cycle"]) != cycle or abs(time-cycle*step) > 1e-11
                    or float(row["dt2"]) != step or float(row["dt1"]) != (step if cycle else 0.)
                    or not np.isfinite((time, area, road)).all() or area <= 0. or road > 1e-10):
                raise ValueError(f"F2 native clock or geometry check failed at cycle {cycle}: {fine}")
            min_area, max_road = min(min_area, area), max(max_road, road)
            last = time
    # The final panel row may precede the requested stop by one native
    # step after normal termination. Apply the raw scheduler's same bound.
    if (not meta["end_s"] - step - 1e-12 <= last <= meta["end_s"] + 1e-12
            or abs(samples[-1, 0]-last) > 1.001e-6):
        raise ValueError(f"F2 native trajectory did not cover the intended run: {fine}")
    receipt = fine / "window_source_audit.json" if receipt_path is None else receipt_path
    raw.write_status(receipt, {
        "schema": "w01-f2-native-trajectory-window-v1", "passed": True, "speed_m_s": speed,
        "label_horizon_s": label_end, "native_step_s": step, "native_last_s": last,
        "observer_samples": rows, "minimum_element_area_ratio": min_area, "max_fixed_motion_m": max_road,
        "scope": "Native termination, input speed, full timestep and observer clocks, positive element area and fixed road.",
        "inputs": {name: raw.sha256(fine / name) for name in (
            "CONTACT_0000.rad", "CONTACT_0001.rad", "geometry.json", "panel_history.csv", "selected_states.bin",
            "engine.log", "exit_code.txt")},
    })
    return receipt


def build(case, speed, *, label_end=LABEL_END_S, projected_name="target_projected_025",
          coarse=None, fine=None, source_audit_path=None, native_r1=None, enforce_contact_depth=True):
    raw.add_import_paths(raw.REPO)
    from geometry_c64r2 import g
    from prepare_target_native_v02_buffered import prepare

    coarse = case / "coarse_r2" if coarse is None else coarse
    fine = case / "fine_f2" if fine is None else fine
    observed = coarse if native_r1 is None else native_r1
    for run, level in ((observed, "C64R2" if native_r1 is None else "C64R1"), (fine, "F2")):
        if (run / "exit_code.txt").read_text().strip() != "0":
            raise ValueError(f"Native source requires normal termination: {run}")
        meta = json.loads((run / "geometry.json").read_text(encoding="utf-8"))
        if meta["level"] != level or meta["drive_speed_mps"] != speed or meta["dt_cap_s"] != raw.DT:
            raise ValueError(f"Native source does not match the case and label clock: {run}")
    if native_r1 is not None:
        _read_static_layout(coarse)
        if "NORMAL TERMINATION" not in (observed / "engine.log").read_text(errors="replace"):
            raise ValueError(f"C64R1 native boundary source did not terminate normally: {observed}")
        inputs = [drive_cards(folder / "CONTACT_0000.rad") for folder in (coarse, observed, fine)]
        if any(not np.array_equal(curve, inputs[0][0]) or scales != inputs[0][1] for curve, scales in inputs[1:]):
            raise ValueError("Static projection layout, R1 and F2 have different drive cards")
        if source_audit_path is None:
            source_audit_path = case / "window_source_audit.json"

    source_audit = audit_fine_window(fine, speed, g.RADIUS, label_end, source_audit_path)
    projected = case / projected_name
    projected.mkdir(exist_ok=False)
    projected_target = projected / "w01_target.bin"
    planned_end = label_end + raw.DT / 2
    projected_audit = prepare(fine, coarse, projected_target, planned_end, projected / "target_audit.json",
                              source_audit=source_audit, native_clock_source=native_r1,
                              enforce_contact_depth=enforce_contact_depth)
    if enforce_contact_depth and not projected_audit["capture_hard_guard_passed"]:
        raise ValueError(f"F2 projection exceeded the unchanged native capture protection: {projected}")
    exact = case / "target_r2_025"
    target = exact / "w01_target.bin"
    receipt = patch_prescribed(projected_target, observed, fine, target, speed, g.RADIUS, target_layout=coarse)
    if native_r1 is not None:
        receipt["projection_layout"] = str(coarse.resolve())
        receipt["projection_layout_sha256"] = raw.sha256(coarse / "layout.json")
        receipt["clock_and_boundary_grid"] = "C64R1"
        receipt["clock_and_boundary_source"] = str(native_r1.resolve())
        receipt["native_boundary_input_sha256"] = {
            name: raw.sha256(native_r1 / name) for name in ("CONTACT_0000.rad", "selected_states.bin", "panel_history.csv")
        }
    raw.write_status(exact / "target_audit.json", receipt)
    return target, receipt["sha256"]


def expansion_target(root, manifest, name, projected_name, frozen_fit):
    """Prepare an already released expansion reference using the same inputs as the supervisor."""
    from extended_speed_pipeline import exact_target, scoring_target, source_paths, verify_frozen_exports
    from extended_speed_validation import DEVELOPMENT_SPEEDS

    case = root / "cases" / name
    entry = manifest["cases"][name]
    speed = entry["speed_m_s"]
    selections = root / "selections"

    if entry["role"] == "test":
        tests = sorted(manifest["expansion_test_speeds_m_s"])
        stop_file = selections / "training_stop.json"
        if speed not in tests or not stop_file.is_file() or frozen_fit is None or not frozen_fit.is_file():
            raise ValueError("Expansion test targets require the selected final training set and its frozen model")
        stop = json.loads(stop_file.read_text(encoding="utf-8"))
        if not stop["best_revision"] or not stop["final_training_speeds_m_s"]:
            raise ValueError("Expansion acquisition ended without a validated training set")
        verify_frozen_exports(frozen_fit, sorted(stop["final_training_speeds_m_s"]), tests)
        sources = source_paths(root, manifest, name)
        return scoring_target(root, manifest, name, sources, raw.sha256(frozen_fit), projected_name=projected_name)

    if name in manifest["reused_sources"]:
        audit = json.loads((case / "target_r1_025/target_audit.json").read_text(encoding="utf-8"))
        source = audit["source_target"]
        target = Path(source["path"])
        if not audit["passed"] or target.stat().st_size != source["bytes"] or raw.sha256(target) != source["sha256"]:
            raise ValueError("Archived projection differs from the inherited training target")
        return target

    digest = raw.sha256(root / "manifest.json")
    if speed in DEVELOPMENT_SPEEDS:
        observed = list(manifest["inherited_training_speeds_m_s"])
        for path in selections.glob("batch_[0-9][0-9][0-9]_labels.json"):
            outcomes = json.loads(path.read_text(encoding="utf-8"))
            if outcomes["manifest_sha256"] == digest:
                observed.extend(manifest["cases"][key]["speed_m_s"] for key in outcomes["audited_labels"])
        if not (min(observed) < min(DEVELOPMENT_SPEEDS) and max(observed) > max(DEVELOPMENT_SPEEDS)):
            raise ValueError("Both development speeds must be bracketed by the audited training batch results")
    else:
        def selected(path):
            decision = json.loads(path.read_text(encoding="utf-8"))
            return decision["manifest_sha256"] == digest and any(v["speed_m_s"] == speed for v in decision["selected"])
        if entry["role"] != "train" or not any(selected(p) for p in selections.glob("batch_[0-9][0-9][0-9].json")):
            raise ValueError("Expansion target requires an existing training selection for this speed")
    sources = source_paths(root, manifest, name)
    target, _ = exact_target(case, speed, manifest["label_end_s"], sources, projected_name=projected_name)
    return target


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--case", required=True)
    parser.add_argument("--projected-name", default="target_projected_025")
    parser.add_argument("--frozen-fit", type=Path,
                        help="Existing frozen fit receipt required before exporting test targets")
    args = parser.parse_args()
    root = args.data.resolve()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if Path(args.projected_name).name != args.projected_name or args.projected_name in ("", ".", ".."):
        parser.error("--projected-name must be a single directory name")
    if manifest.get("schema") == "w01-extended-speed-cohort-v1":
        print(expansion_target(root, manifest, args.case, args.projected_name, args.frozen_fit), flush=True)
        return
    entry = manifest["cases"][args.case]
    speed = entry["speed_m_s"]
    is_test = entry["role"] == "test"
    if is_test:
        if args.frozen_fit is None or not args.frozen_fit.is_file():
            parser.error("test target preparation requires a frozen-fit receipt")
        freeze = json.loads(args.frozen_fit.read_text(encoding="utf-8"))
        if (freeze.get("schema") != "w01_grid_shared_conditional_gp_v1"
                or freeze.get("heldout_data_opened") is not False
                or freeze.get("training_speeds_m_s") != manifest["training_speeds_m_s"]
                or speed not in freeze.get("heldout_speeds_m_s", [])
                or args.case not in freeze.get("cases", {})):
            raise ValueError("The F2 test target requires the frozen speed-only campaign fit")
    case = root / "cases" / args.case
    target, digest = build(case, speed, label_end=manifest["label_end_s"], projected_name=args.projected_name)
    if is_test:
        folder = case / "scoring_halfstep_90ms"
        result = export_scoring_target(target, case / "coarse_r2", folder / "target.bin", digest)
        result["frozen_fit_sha256"] = raw.sha256(args.frozen_fit)
        raw.write_status(folder / "receipt.json", result)
    print(target, flush=True)


if __name__ == "__main__":
    main()
