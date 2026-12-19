"""Merge audited W01 speed sources and stage the outer-speed acquisition pool."""

from argparse import ArgumentParser
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import time

import numpy as np

from fit_w01_grid_conditional_force_gp import speed_case
from compact_w01_donor import FOLDER, PAYLOADS, compact_case_dir, export_donor, read_compact_donor
from w01_gp_training_common import refresh_common
from fit_w01_speed_surrogates import ProgressClock, read_drive_curve
from prepare_w01_inference_starter import starter_with_drive as starter
from prepare_w01_speed_target import drive_cards
from run_w01_intercept_cohort import TRAIN_FILES
from run_w01_raw_campaign import tail_progress
from run_w01_speed_holdout_references import exclusive_case
import run_w01_speed_references as native
from stage_w01_intercept_cohort import DATA as PREVIOUS, GRIDS


AUXILIARY = PREVIOUS.with_name("speed_reference_pd_20261125_01")
DATA = PREVIOUS.with_name("c64r1_speed_extension_20261127_r01")
OUTER = tuple(i / 1000 for i in (*range(1700, 1850, 5), *range(2055, 2201, 5)))
OUTER_TEST = (1.715, 1.815, 2.085, 2.185)
AUX_TEST = (1.9375, 1.9625)
CANDIDATES = tuple(speed for speed in OUTER if speed not in OUTER_TEST)
LABEL_END = .102
NATIVE_END = .102006
SCORE_END = .09
TEMPLATE_SPEED = 1.88


def attach_compact(case, compact_root, speed, *, expected=None, required_end=0.):
    """Bind an audited catalog donor to a campaign using same-volume hard links."""
    case = Path(case).resolve()
    source = compact_case_dir(compact_root, speed).resolve()
    donor = read_compact_donor(source.parent, speed)
    original = donor.provenance["artifacts"]
    expected = expected or {}
    if (donor.last_time_s + 1e-13 < required_end or
            any(key + "_sha256" in expected and expected[key + "_sha256"] != original[key]["sha256"]
                for key in ("target", "labels", "bins", "geometry", "deck"))):
        raise ValueError(f"Catalog donor does not match the selected source or horizon: {source}")
    target = case / FOLDER
    files = (*PAYLOADS, "manifest.json")
    if target != source:
        case.mkdir(parents=True, exist_ok=True)
        with exclusive_case(case / ".compact-bind.lock"):
            if target.exists():
                if not all((source / member).samefile(target / member) for member in files):
                    raise ValueError(f"Compact alias does not match the verified catalog files: {target}")
            else:
                stage = case / ".compact-bind.pending"
                stage.mkdir(exist_ok=True)
                if stage.resolve() != stage or any(p.name not in files for p in stage.iterdir()):
                    raise ValueError(f"Unexpected compact binding stage: {stage}")
                for member in files:
                    entry = stage / member
                    if entry.exists():
                        if entry.is_symlink() or not entry.samefile(source / member):
                            raise ValueError(f"Partial compact alias differs from its catalog: {entry}")
                    else:
                        os.link(source / member, entry)
                stage.rename(target)
    return target / "manifest.json"


@contextmanager
def catalog_lock(root):
    # The reader and publisher run in separate Windows processes; a short
    # metadata-only update may overlap an independent accepted case.
    import msvcrt
    with (root / ".catalog.lock").open("a+b") as stream:
        while True:
            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError as exc:
                if exc.errno not in (13, 36):
                    raise
                time.sleep(.2)
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def refresh_compact_catalog(compact_root):
    from compact_w01_donor import SCHEMA
    root = Path(compact_root).resolve()
    path = root / "catalog.json"
    with catalog_lock(root):
        donors = {}
        for manifest in sorted((root / "cases").glob(f"speed_*/{FOLDER}/manifest.json")):
            entry = read(manifest)
            speed = entry["speed_m_s"]
            if entry["schema"] != SCHEMA or entry["grid"] != "C64R1" or manifest.parent != compact_case_dir(root, speed):
                raise ValueError(f"Unexpected compact catalog entry: {manifest}")
            donors[speed_case(speed)] = dict(speed_m_s=speed, manifest=manifest.relative_to(root).as_posix(),
                manifest_sha256=native.sha256(manifest), source_target_sha256=entry["source_artifacts"]["target"]["sha256"],
                source_labels_sha256=entry["source_artifacts"]["labels"]["sha256"],
                source_bins_sha256=entry["source_artifacts"]["bins"]["sha256"],
                last_complete_training_update_s=entry["clock"]["last_complete_training_update_s"])
            common = manifest.parent.parent / "gp_training_data_v1/manifest.json"
            if common.is_file():
                record = read(common)
                row = donors[speed_case(speed)]
                if (record["schema"] != "gp-training-data-v1" or record["passed"] is not True
                        or record["case_id"] != speed_case(speed) or record["role"] != "train"
                        or record["source"]["compact_manifest"]["sha256"] != row["manifest_sha256"]):
                    raise ValueError(f"GP common fields disagree with the indexed compact case: {common}")
                row["common_fields"] = dict(manifest=common.relative_to(root).as_posix(),
                    manifest_sha256=native.sha256(common), bytes=record["storage_bytes"]["common_companion"])
        catalog = dict(schema="w01-c64r1-compact-training-catalog-v1", grid="C64R1",
                       training_speeds_m_s=sorted(row["speed_m_s"] for row in donors.values()), donors=donors)
        if path.is_file():
            prior = read(path)
            if prior == catalog:
                return path
            if prior["schema"] != catalog["schema"] or any(
                    key not in donors or any(donors[key].get(field) != value for field, value in old.items())
                    for key, old in prior["donors"].items()):
                raise ValueError(f"Published compact catalog lost or changed an accepted donor: {path}")
        native.write_status(path, catalog)
    return path


def register_compact_split(compact_root, dataset):
    """Preserve the experiment role of each speed separately from package availability."""
    root, dataset = Path(compact_root).resolve(), Path(dataset).resolve()
    source = dataset / "manifest.json"
    m = read(source)
    record = dict(dataset=str(dataset), manifest=str(source), manifest_sha256=native.sha256(source))
    if "inherited_training_speeds_m_s" in m:
        from extended_speed_validation import make_plan
        dev = make_plan(m)["development_speeds_m_s"]
        record.update(inherited_training_speeds_m_s=m["inherited_training_speeds_m_s"],
            candidate_training_speeds_m_s=sorted(set(m["candidate_training_speeds_m_s"]) - set(dev)),
            development_speeds_m_s=dev, holdout_speeds_m_s=m["expansion_test_speeds_m_s"],
            inherited_reserved_speeds_m_s=m["inherited_reserved_speeds_m_s"],
            selections=str(dataset / "selections"), fit=str(dataset / "results/models/shared_fit.json"))
    else:
        record.update(training_speeds_m_s=m["training_speeds_m_s"],
                      development_speeds_m_s=m["development_speeds_m_s"], holdout_speeds_m_s=m["test_speeds_m_s"])
    path = root / "splits.json"
    with catalog_lock(root):
        registry = read(path) if path.is_file() else dict(schema="w01-c64r1-experiment-splits-v1", cohorts={})
        registered = registry["cohorts"].get(dataset.name)
        if registered != record:
            if registered is not None:
                raise ValueError(f"Frozen split changed for {dataset}: {source}")
            registry["cohorts"][dataset.name] = record
            native.write_status(path, registry)
    return path


def read(path):
    return json.loads(path.read_bytes())


def encoded(data):
    return (json.dumps(data, indent=2, allow_nan=False) + "\n").encode("utf-8")


def engine(text, end):
    rows = text.splitlines()
    rows[rows.index("/RUN/CONTACT/1") + 1] = f"{end:.16e}"
    return ("\n".join(rows) + "\n").encode("ascii")


def inputs(template, role, speed):
    files = template.copy()
    geom = json.loads(files["geometry.json"])
    spin = speed * geom["prescribed_spin_rad_s"] / geom["drive_speed_mps"]
    geom.update(drive_speed_mps=speed, prescribed_spin_rad_s=spin, end_s=NATIVE_END,
                score_end_s=SCORE_END, campaign_role=role)
    files["CONTACT_0000.rad"] = starter(files["CONTACT_0000.rad"].decode("ascii"), speed, spin)
    files["CONTACT_0001.rad"] = engine(files["CONTACT_0001.rad"].decode("ascii"), NATIVE_END)
    files["geometry.json"] = encoded(geom)
    return files


def template_files(previous, stock):
    templates = {}
    for asset, spec in stock["cases"][speed_case(TEMPLATE_SPEED)]["decks"].items():
        folder = previous / spec["path"]
        files = {name: (folder / name).read_bytes() for name in native.CORE}
        hashes = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
        if hashes != spec["sha256"]:
            raise ValueError(f"Frozen template bytes changed at {folder}")
        templates[asset] = files
    if set(templates) != set(GRIDS):
        raise ValueError("The prior cohort must supply complete F2, C64R2 and C64R1 templates")
    return templates


def check_source_geometry(folder, template, speed):
    geom = read(folder / "geometry.json")
    expected = json.loads(template["geometry.json"])
    spin = speed * expected["prescribed_spin_rad_s"] / expected["drive_speed_mps"]
    _, scales = drive_cards(folder / "CONTACT_0000.rad")
    if (geom["level"] != expected["level"] or geom["dt_cap_s"] != native.DT
            or geom["drive_speed_mps"] != speed or abs(scales[0] - speed) > 1e-13
            or abs(scales[1] - spin) > 1e-10 or geom["selected_nodes"] != expected["selected_nodes"]
            or (folder / "CONTACT_0000.rad").read_text(encoding="ascii").splitlines()
            != starter(template["CONTACT_0000.rad"].decode("ascii"), speed, spin).decode("ascii").splitlines()):
        raise ValueError(f"W01 source geometry or drive differs at {folder}")


def check_inherited(folder, speed, required_end, template, compact_root=None):
    packed = compact_case_dir(compact_root, speed) if compact_root else None
    if packed is not None and packed.exists():
        check_source_geometry(packed, template, speed)
        target, labels, bins_file = (read(packed / name) for name in
                                    ("target_audit.json", "independent_audit.json", "labels.json"))
    else:
        for member in TRAIN_FILES:
            if not (folder / member).is_file():
                raise FileNotFoundError(folder / member)
        check_source_geometry(folder / "coarse_r1", template, speed)
        target = read(folder / "target_r1_025/target_audit.json")
        labels = read(folder / "labels_r1/independent_audit.json")
        bins_file = read(folder / "force_bins_r1/labels.json")
        if ((folder / "target_r1_025/w01_target.bin").stat().st_size != target["bytes"]
                or (folder / "force_bins_r1/avg2us/interval_table.npz").stat().st_size != bins_file["avg2us"]["interval_table"]["bytes"]):
            raise ValueError(f"Incomplete archived donor: {folder}")
    bins = bins_file["avg2us"]
    last_update = math.floor((bins["coverage_end_s"] + 1e-12) / 2e-6) * 2e-6 - 1e-6
    last = min(last_update, target["last_capture_tt_s"])
    if (not target["passed"] or not labels["passed"] or labels["grid"] != "C64R1"
            or target["speed_m_s"] != speed or labels["speed_m_s"] != speed
            or bins["source_sha256"] != labels["labels"]["sha256"]
            or not bins["target_sha256"] == labels["target"]["sha256"] == target["sha256"]
            or last + 1e-13 < required_end):
        raise ValueError(f"Existing donor audit or required travel horizon failed at {folder}")
    return {"source": str(folder), "scope": "audited C64R1 training artifacts",
            "last_complete_training_update_s": last, "required_end_s": required_end,
            "labels_sha256": labels["labels"]["sha256"], "target_sha256": target["sha256"],
            "bins_sha256": bins["interval_table"]["sha256"]}


def auxiliary_assets(dataset, templates):
    reused = {}
    for speed in AUX_TEST:
        matches = [row for row in dataset["cases"] if row["speed_m_s"] == speed]
        if len(matches) != 1 or matches[0]["acceptance"] != "heldout_reference_complete" or matches[0]["role"] != "heldout":
            raise ValueError(f"Expected one accepted external held-out reference at {speed:g} m/s")
        row = matches[0]
        state = read(Path(row["status_path"]))
        if not state["stages"]["fine_audit"]["passed"]:
            raise ValueError(f"External fine audit failed for {speed:g}")
        for asset, field in (("fine_f2", "fine"), ("coarse_r2", "coarse")):
            folder = Path(row[field]).resolve()
            template = templates[asset]
            check_source_geometry(folder, template, speed)
            geom = read(folder / "geometry.json")
            if asset == "coarse_r2":
                # This historical holdout supplies its static layout and an already frozen scoring target.
                # The scoring target is opened after the GP is frozen; R2 trajectory files are unnecessary.
                hashes = state["stages"]["decks"][folder.name]["input_sha256"]
                if (any(native.sha256(folder / f) != hashes[f] for f in
                        ("geometry.json", "CONTACT_0000.rad", "otto_gpts.dat")) or
                        (folder / "otto_gpts.dat").read_bytes() != template["otto_gpts.dat"]):
                    raise ValueError(f"External static projection layout changed: {folder}")
                reused.setdefault(speed_case(speed), {})[asset] = str(folder)
                continue
            progress = tail_progress(folder, geom["end_s"])
            observer = folder / "selected_states.bin"
            width = (1 + 4 * len(geom["selected_nodes"])) * 8
            frames, partial = divmod(observer.stat().st_size, width)
            if (progress is None or progress["time_s"] < NATIVE_END or partial or frames <= 0):
                raise ValueError(f"External trajectory does not cover the required scoring horizon at {folder}")
            with observer.open("rb") as stream:
                stream.seek((frames - 1) * width)
                last_time, = struct.unpack("<d", stream.read(8))
            if not math.isclose(last_time, (frames - 1) * 1e-6, abs_tol=3e-12, rel_tol=0.) or last_time < NATIVE_END:
                raise ValueError(f"Unexpected external observer cadence or horizon at {folder}")
            hashes = state["stages"]["decks"][folder.name]["input_sha256"]
            if (geom["end_s"] < NATIVE_END or (folder / "exit_code.txt").read_text().strip() != "0"
                    or not all((folder / member).is_file() for member in
                               (native.RESTART, "node_mapping.csv", "panel_history.csv", "selected_states.bin"))
                    or hashes != {f: native.sha256(folder / f) for f in native.CORE}
                    or any((folder / f).read_bytes() != template[f] for f in
                           ("otto_gpts.dat", "otto_gpts.on", "panel_observer.dat"))
                    or (folder / "CONTACT_0001.rad").read_text(encoding="ascii").splitlines()
                    != engine(template["CONTACT_0001.rad"].decode("ascii"), geom["end_s"]).decode("ascii").splitlines()):
                raise ValueError(f"External raw trajectory is incompatible or incomplete at {folder}")
            reused.setdefault(speed_case(speed), {})[asset] = str(folder)
    return reused


def prepare(root, previous, auxiliary, compact_root=None):
    stock = read(previous / "manifest.json")
    dataset = read(auxiliary / "dataset.json")
    if stock["grid"] != "C64R1" or stock["native_step_s"] != native.DT:
        raise ValueError(f"Expected the audited stage-one C64R1 cohort at {previous}")
    templates = template_files(previous, stock)
    inherited = stock["training_speeds_m_s"]
    dev, test = stock["development_speeds_m_s"], stock["test_speeds_m_s"]
    reserved = sorted(dev + test)
    all_speeds = sorted([*inherited, *reserved, *OUTER, *AUX_TEST])
    other_speeds = [row["speed_m_s"] for row in dataset["cases"]]
    if (len(inherited) != 33 or len(set(all_speeds)) != len(all_speeds)
            or len(set(other_speeds)) != len(other_speeds)
            or set(other_speeds) - set(all_speeds) or len(CANDIDATES) < 24):
        raise ValueError("Overlapping or unclassified speeds in the merged W01 split")
    template_deck = previous / stock["cases"][speed_case(TEMPLATE_SPEED)]["decks"]["coarse_r1"]["path"] / "CONTACT_0000.rad"
    clock = ProgressClock(*read_drive_curve(template_deck))
    canonical = 1.95
    # Match the 1-us GP support ceiling, conservatively including the 90-ms endpoint.
    phase_end = np.ceil(clock.map(np.array([SCORE_END]), max(OUTER), canonical) / 1e-6) * 1e-6
    required = {speed_case(s): float(clock.map(phase_end, canonical, s)[0]) for s in [*inherited, *CANDIDATES]}
    if max(required[speed_case(s)] for s in CANDIDATES) > LABEL_END - 1e-6:
        raise ValueError("New training horizons cannot cover the complete phase grid")
    sources = {speed_case(s): check_inherited(previous / "cases" / speed_case(s), s,
                                              required[speed_case(s)], templates["coarse_r1"], compact_root)
               for s in inherited}
    external = auxiliary_assets(dataset, templates)
    cases = {}
    for speed in all_speeds:
        name = speed_case(speed)
        role = "train" if speed in (*CANDIDATES, *inherited) else ("development" if speed in dev else "test")
        cases[name] = {"speed_m_s": speed, "role": role, "decks": {}}
    manifest = {
        "schema": "w01-extended-speed-cohort-v1", "grid": "C64R1", "data_root": str(root),
        "previous_manifest": str(previous / "manifest.json"), "previous_manifest_sha256": native.sha256(previous / "manifest.json"),
        "auxiliary_manifest": str(auxiliary / "dataset.json"), "auxiliary_manifest_sha256": native.sha256(auxiliary / "dataset.json"),
        "auxiliary_duplicate_speeds_m_s": sorted(set(other_speeds) & (set(inherited) | set(reserved))),
        "vary": "Prescribed linear speed and coupled rolling angular speed; all other physical deck inputs fixed.",
        "training_speeds_m_s": inherited, "inherited_training_speeds_m_s": inherited,
        "candidate_training_speeds_m_s": list(CANDIDATES), "new_training_budget": 24,
        "development_speeds_m_s": dev, "inherited_reserved_speeds_m_s": reserved,
        "test_speeds_m_s": sorted([*test, *OUTER_TEST, *AUX_TEST]),
        "expansion_test_speeds_m_s": sorted([*OUTER_TEST, *AUX_TEST]), "speed_grid_m_s": all_speeds,
        "raw_case_order": [speed_case(s) for s in (*CANDIDATES, *OUTER_TEST, *AUX_TEST)],
        "label_end_s": LABEL_END, "native_stop_s": NATIVE_END, "native_step_s": native.DT,
        "score_end_s": SCORE_END, "score_obstacle_window_s": [.076, .088],
        "required_donor_end_s": required, "required_canonical_phase_end_s": float(phase_end[0]),
        "reused_sources": sources, "reused_raw_assets": external, "cases": cases}
    return manifest, templates


def materialize(root, manifest, templates, *, write):
    for case in manifest["raw_case_order"]:
        info = manifest["cases"][case]
        for asset, grid in GRIDS.items():
            if asset in manifest["reused_raw_assets"].get(case, {}):
                continue
            files = inputs(templates[asset], info["role"], info["speed_m_s"])
            path = Path("cases") / case / asset
            geom = json.loads(files["geometry.json"])
            hashes = {f: hashlib.sha256(data).hexdigest() for f, data in files.items()}
            info["decks"][asset] = {"grid": grid, "path": path.as_posix(), "sha256": hashes,
                                    "nodes": geom["nodes"], "observer_nodes": len(geom["selected_nodes"])}
            if write:
                folder = root / path
                folder.mkdir(parents=True, exist_ok=True)
                for member, data in files.items():
                    target = folder / member
                    if target.is_file() and native.sha256(target) == hashes[member]:
                        continue
                    temporary = target.with_name(member + ".staging")
                    temporary.write_bytes(data)
                    temporary.replace(target)


def plan(root, previous=PREVIOUS, auxiliary=AUXILIARY, *, compact_root=None):
    root, previous, auxiliary = (Path(p).resolve() for p in (root, previous, auxiliary))
    compact_root = root.parent / "c64r1_compact_training_v01" if compact_root is None else compact_root
    manifest, templates = prepare(root, previous, auxiliary, compact_root)
    materialize(root, manifest, templates, write=False)
    return manifest


def stage(root, previous=PREVIOUS, auxiliary=AUXILIARY, *, compact_root=None):
    root, previous, auxiliary = (Path(p).resolve() for p in (root, previous, auxiliary))
    compact_root = root.parent / "c64r1_compact_training_v01" if compact_root is None else compact_root
    manifest, templates = prepare(root, previous, auxiliary, compact_root)
    root.mkdir(parents=True, exist_ok=True)
    marker = root / ".w01_extended_stage.json"
    lock = root / ".w01_extended_stage.lock"
    with exclusive_case(lock):
        record = root / "manifest.json"
        existing = record.is_file()
        if existing:
            materialize(root, manifest, templates, write=False)
            if read(record) != manifest:
                raise ValueError(f"Existing manifest differs from this expansion plan: {record}")
        identity = {k: manifest[k] for k in ("schema", "data_root", "previous_manifest_sha256", "auxiliary_manifest_sha256")}
        if marker.is_file():
            if read(marker) != identity:
                raise ValueError(f"Another campaign owns {root}")
        elif not existing and any(p != lock for p in root.iterdir()):
            raise ValueError(f"Expected an empty expansion directory: {root}")
        elif not existing:
            native.write_status(marker, identity)
        for case, source in manifest["reused_sources"].items():
            speed = manifest["cases"][case]["speed_m_s"]
            if not compact_case_dir(compact_root, speed).exists():
                export_donor(previous, compact_root, speed)
            refresh_common(compact_root, speed)
            attach_compact(root / "cases" / case, compact_root, speed, expected=source,
                           required_end=source["required_end_s"])
        if not existing:
            materialize(root, manifest, templates, write=True)
            native.write_status(record, manifest)
        refresh_compact_catalog(compact_root)
        register_compact_split(compact_root, previous)
        register_compact_split(compact_root, root)
        from w01_raw_native_state import publish_policy
        publish_policy(root)
    return manifest


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--previous", type=Path, default=PREVIOUS)
    parser.add_argument("--auxiliary", type=Path, default=AUXILIARY)
    parser.add_argument("--plan", action="store_true", help="Verify sources and compute the manifest without writing")
    args = parser.parse_args()
    result = (plan if args.plan else stage)(args.data, args.previous, args.auxiliary)
    summary = {k: result[k] for k in ("data_root", "new_training_budget", "expansion_test_speeds_m_s")}
    summary.update(catalog_speeds=len(result["cases"]), inherited_train=len(result["reused_sources"]),
                   training_candidates=len(result["candidate_training_speeds_m_s"]),
                   inherited_reserved=len(result["inherited_reserved_speeds_m_s"]),
                   candidate_and_evaluation_decks=sum(len(case["decks"]) for case in result["cases"].values()),
                   required_raw_meshes=["coarse_r1", "fine_f2"],
                   planned_raw_jobs=2 * (result["new_training_budget"] + len(OUTER_TEST)) + len(AUX_TEST))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
