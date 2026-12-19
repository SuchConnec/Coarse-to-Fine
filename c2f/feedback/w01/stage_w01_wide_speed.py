"""Stage W01 variable-duration speed trials from the frozen C64R1/F2 inputs."""

from argparse import ArgumentParser
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from compact_w01_donor import compact_case_dir
from fit_w01_grid_conditional_force_gp import BIN, PHASE_SPEED, UPDATE, speed_case
from fit_w01_speed_surrogates import ProgressClock, read_drive_curve
from prepare_w01_inference_starter import starter_with_drive
from run_w01_raw_campaign import R1_RAW_MESHES
from run_w01_speed_holdout_references import exclusive_case
import run_w01_speed_references as native
from stage_w01_extended_speed import PREVIOUS, TEMPLATE_SPEED, check_inherited, encoded, engine, read, template_files


DATA = PREVIOUS.with_name("c64r1_wide_speed_20261202_r01")
COMPACT_SOURCE = PREVIOUS.with_name("c64r1_compact_training_v01")
SCHEMA = "w01-wide-speed-cohort-v1"
EXACT_REUSE = (1.700, 1.805, 1.900, 2.000, 2.105, 2.160)
SPEED_SUBSTITUTIONS = {1.800: 1.805, 2.100: 2.105}
PILOT_SPEEDS = (0.500, 1.000, 2.300, 2.500, 3.000)
HOLDOUT_SPEEDS = (0.750, 1.350, 2.350, 2.750)
REPRESENTATIVE_NATIVE_SPEEDS = (0.500, 1.000, 1.700, 2.160, 2.500, 3.000)
TERMINAL_HUB_X_M = 0.040
RAW_MARGIN_S = 6e-6


def ceil_clock(time, step):
    return round(math.ceil((time - 1e-14) / step) * step, 12)


def hub_x(files):
    hub = json.loads(files["geometry.json"])["hub_id"]
    cards = files["CONTACT_0000.rad"].decode("ascii").splitlines()
    start = cards.index("/NODE") + 1
    for card in cards[start:]:
        if card.startswith("/"):
            break
        fields = card.split()
        if fields and int(fields[0]) == hub:
            return float(fields[1])
    raise ValueError(f"W01 deck is missing hub node {hub}")


def case_horizons(clock, start_x, speeds):
    """Align terminal travel on the frozen drive curve, then leave complete force bins."""
    equivalent_start = clock.times[-1] - clock.progress[-1]
    travel = TERMINAL_HUB_X_M - start_x
    target_phase = equivalent_start + travel / PHASE_SPEED
    if not clock.start < target_phase < clock.times[-1] or travel <= 0:
        raise ValueError("Terminal hub position is outside the prescribed W01 drive")

    event_ends = {speed: float(clock.map([target_phase], PHASE_SPEED, speed)[0]) for speed in speeds}
    score_ends = {speed: ceil_clock(end, BIN) for speed, end in event_ends.items()}
    # Rounding a fast query to a 2-us bin can add several microseconds to the
    # slowest donor's physical clock. Plan the shared GP phase after rounding.
    support_end = ceil_clock(max(clock.map([end], speed, PHASE_SPEED)[0]
                                 for speed, end in score_ends.items()), UPDATE)
    horizons = {}
    for speed, event_end in event_ends.items():
        required_end = float(clock.map([support_end], PHASE_SPEED, speed)[0])
        label_end = ceil_clock(max(required_end, score_ends[speed]) + UPDATE, BIN)
        raw_end = round(label_end + RAW_MARGIN_S, 12)
        if not (0 < event_end <= score_ends[speed] + 1e-13 and score_ends[speed] < label_end < raw_end <= 1.0):
            raise ValueError(f"W01 case at {speed:g} m/s cannot cover the terminal travel")
        horizons[speed_case(speed)] = dict(terminal_event_s=event_end, score_end_s=score_ends[speed],
                                           required_donor_end_s=required_end, label_end_s=label_end,
                                           native_end_s=raw_end)
    return horizons, float(support_end), float(target_phase), float(equivalent_start)


def inputs(template, case):
    files = template.copy()
    geom = json.loads(files["geometry.json"])
    speed, end = case["speed_m_s"], case["native_end_s"]
    spin = speed * geom["prescribed_spin_rad_s"] / geom["drive_speed_mps"]
    geom.update(drive_speed_mps=speed, prescribed_spin_rad_s=spin, end_s=end,
                score_end_s=case["score_end_s"], label_end_s=case["label_end_s"], campaign_role=case["role"])
    files["CONTACT_0000.rad"] = starter_with_drive(files["CONTACT_0000.rad"].decode("ascii"), speed, spin)
    files["CONTACT_0001.rad"] = engine(files["CONTACT_0001.rad"].decode("ascii"), end)
    files["geometry.json"] = encoded(geom)
    return files


def prefix_sources(compact_source, template, cases):
    catalog = read(compact_source / "catalog.json")
    if catalog["schema"] != "w01-c64r1-compact-training-catalog-v1" or catalog["grid"] != "C64R1":
        raise ValueError(f"Expected the official C64R1 compact archive: {compact_source}")
    sources = {}
    for speed in EXACT_REUSE:
        name = speed_case(speed)
        compact = compact_case_dir(compact_source, speed)
        record = catalog["donors"][name]
        path = compact / "manifest.json"
        digest = native.sha256(path)
        if (record["speed_m_s"] != speed or digest != record["manifest_sha256"]
                or compact_source / record["manifest"] != path):
            raise ValueError(f"Existing exact-speed donor changed: {path}")
        source = check_inherited(compact.parent, speed, 0., template, compact_source)
        usable_end = source["last_complete_training_update_s"]
        required = cases[name]["required_donor_end_s"]
        sources[name] = dict(source, scope="exact-speed prefix from the official C64R1 compact library",
                             compact_manifest=str(path), compact_manifest_sha256=digest,
                             required_end_s=required, available_for_full_horizon=usable_end + 1e-13 >= required)
    return sources


def prepare(root, previous, compact_source):
    root, previous, compact_source = (Path(p).resolve() for p in (root, previous, compact_source))
    if any(root.is_relative_to(source) or source.is_relative_to(root) for source in (previous, compact_source)):
        raise ValueError("Wide campaign needs its own directory outside existing W01 archives")
    stock_path = previous / "manifest.json"
    stock = read(stock_path)
    if stock["grid"] != "C64R1" or stock["native_step_s"] != native.DT:
        raise ValueError(f"Expected the frozen C64R1 template at {previous}")
    templates = template_files(previous, stock)
    start_x = hub_x(templates["coarse_r1"])
    if start_x != -0.065 or any(hub_x(files) != start_x for files in templates.values()):
        raise ValueError("Frozen W01 templates disagree with the prescribed initial hub X")
    template = stock["cases"][speed_case(TEMPLATE_SPEED)]["decks"]["coarse_r1"]
    clock = ProgressClock(*read_drive_curve(previous / template["path"] / "CONTACT_0000.rad"))

    regular = tuple(n / 10 for n in range(5, 31))
    train = tuple(sorted({SPEED_SUBSTITUTIONS.get(speed, speed) for speed in regular} | set(EXACT_REUSE)))
    if len(train) != 27 or set(HOLDOUT_SPEEDS) & set(train) or not set(PILOT_SPEEDS) <= set(train):
        raise ValueError("Invalid training, pilot or holdout split for the wide W01 campaign")
    horizons, support_end, target_phase, effective_start = case_horizons(clock, start_x, (*train, *HOLDOUT_SPEEDS))
    cases = {}
    ordered_cases = tuple(dict.fromkeys((*PILOT_SPEEDS, *EXACT_REUSE, *train, *HOLDOUT_SPEEDS)))
    for speed in ordered_cases:
        name = speed_case(speed)
        cases[name] = dict(speed_m_s=speed, role="train" if speed in train else "test",
                           decks={}, **horizons[name])

    manifest = dict(schema=SCHEMA, data_root=str(root), grid="C64R1",
                    previous_manifest=str(stock_path), previous_manifest_sha256=native.sha256(stock_path),
                    compact_source_root=str(compact_source), compact_training_root=str(root / "compact_training"),
                    nominal_spacing_m_s=0.1, training_speeds_m_s=train, candidate_training_speeds_m_s=train,
                    pilot_speeds_m_s=PILOT_SPEEDS, reused_training_speeds_m_s=EXACT_REUSE,
                    representative_native_speeds_m_s=REPRESENTATIVE_NATIVE_SPEEDS,
                    development_speeds_m_s=[], test_speeds_m_s=HOLDOUT_SPEEDS,
                    speed_grid_m_s=sorted((*train, *HOLDOUT_SPEEDS)),
                    raw_case_order=list(cases), required_raw_meshes=list(R1_RAW_MESHES),
                    native_step_s=native.DT, native_margin_s=RAW_MARGIN_S,
                    canonical_phase_speed_m_s=PHASE_SPEED, initial_hub_x_m=start_x,
                    terminal_hub_x_m=TERMINAL_HUB_X_M, terminal_canonical_phase_s=target_phase,
                    equivalent_drive_start_s=effective_start, required_canonical_phase_end_s=support_end,
                    required_donor_end_s={name: case["required_donor_end_s"] for name, case in cases.items()
                                          if case["role"] == "train"},
                    reused_sources={}, reused_raw_assets={},
                    reused_prefix_sources=prefix_sources(compact_source, templates["coarse_r1"], cases), cases=cases)
    decks = {}
    for name, case in cases.items():
        for asset, template in templates.items():
            files = inputs(template, case)
            folder = Path("cases") / name / asset
            geom = json.loads(files["geometry.json"])
            digests = {member: hashlib.sha256(data).hexdigest() for member, data in files.items()}
            case["decks"][asset] = dict(grid=geom["level"], path=folder.as_posix(), sha256=digests,
                                        nodes=geom["nodes"], observer_nodes=len(geom["selected_nodes"]))
            decks[folder] = (files, digests)
    # Normalize tuples before using the same equality check after JSON readback.
    return root, json.loads(encoded(manifest)), decks


def plan(root=DATA, previous=PREVIOUS, compact_source=COMPACT_SOURCE):
    return prepare(root, previous, compact_source)[1]


def stage(root=DATA, previous=PREVIOUS, compact_source=COMPACT_SOURCE):
    root, manifest, decks = prepare(root, previous, compact_source)
    root.mkdir(parents=True, exist_ok=True)
    lock = root / ".w01_wide_stage.lock"
    marker = root / ".w01_wide_stage.json"
    record = root / "manifest.json"
    identity = dict(schema=SCHEMA, manifest_sha256=hashlib.sha256(encoded(manifest)).hexdigest())
    with exclusive_case(lock):
        if marker.exists():
            if read(marker) != identity:
                raise ValueError(f"Another staging plan owns {root}")
        elif any(entry != lock for entry in root.iterdir()):
            raise ValueError(f"Expected an empty directory for the new wide W01 data: {root}")
        else:
            native.write_status(marker, identity)
        published = record.is_file()
        if published and read(record) != manifest:
            raise ValueError(f"Existing wide W01 manifest disagrees with staging: {record}")
        for relative, (files, digests) in decks.items():
            folder = root / relative
            if not published:
                folder.mkdir(parents=True, exist_ok=True)
            for member, data in files.items():
                target = folder / member
                if target.exists() or published:
                    if not target.is_file() or native.sha256(target) != digests[member]:
                        raise ValueError(f"Staged W01 input is missing or changed: {target}")
                    continue
                temporary = target.with_name(member + ".staging")
                temporary.write_bytes(data)
                temporary.replace(target)
        (root / "compact_training").mkdir(exist_ok=True)
        if not published:
            native.write_status(record, manifest)
    return manifest


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--previous", type=Path, default=PREVIOUS)
    parser.add_argument("--compact-source", type=Path, default=COMPACT_SOURCE)
    parser.add_argument("--plan", action="store_true", help="Verify inputs and show the plan without writing")
    args = parser.parse_args()
    manifest = (plan if args.plan else stage)(args.data, args.previous, args.compact_source)
    receipt = {key: manifest[key] for key in ("data_root", "training_speeds_m_s", "pilot_speeds_m_s",
                                             "test_speeds_m_s", "required_raw_meshes", "reused_training_speeds_m_s",
                                             "required_canonical_phase_end_s")}
    receipt["horizons_s"] = {name: {key: case[key] for key in ("score_end_s", "label_end_s", "native_end_s")}
                              for name, case in manifest["cases"].items()}
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
