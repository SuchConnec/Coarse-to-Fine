"""Run a C64R1 same-condition diagnostic with audited native force and reference PD."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import struct
from unittest.mock import patch

from native_c64r1_replay_source import optional_applied_trace
from native_cadence_source import generate_cadence_source
from native_source import replace_once
import run_reference_feedback as replay
from run_w01_c64r1_replay import (
    C64R1, CLOCK, FREE_FIRST, QUARTER_STEP, artifact, plan_clock, read_json,
    read_source, verify_engine, verify_oracle,
)


HERE = Path(__file__).resolve().parent
DEFAULT_ENGINE = HERE / "runs/c64r1_applied_trace_20261130_r01/build_c64r1/engine_w01_feedback"
LANE = "oracle_reference_pd"
MAX_END_S = .270
ENGINE_TIMEOUT_S = 21600
GAINS = (8.2e9, 1.28e5)
LIMITS_M = (160e-6, 165e-6)
BUILD_SCHEMA_V1 = "w01-c64r1-long-oracle-pd-build-v1"
BUILD_SCHEMA_V2 = "w01-c64r1-long-oracle-pd-build-v2"
NO_CUTOFF_BRIDGE_SCHEMA = "w01-isolated-probe-depth-measurement-build-v1"
TARGET_HEADER = struct.Struct("<8siiqq")
TARGET_NODES = 129


def generate(base, source):
    cadence, header = generate_cadence_source(base, source)
    text = source.read_text(encoding="utf-8")
    text = replace_once(text, 'total_==n&&n==403&&k==257&&frames_>0,"Native-cell force header is not C64R2"',
                        'total_==n&&n==339&&k==129&&frames_>0,"Native-cell force header is not C64R1"')
    text = replace_once(text, 'free==256&&hub==1,"C64R2 correction mask mismatch"',
                        'free==128&&hub==1,"C64R1 correction mask mismatch"')
    text = replace_once(text, 'd.role==1||(d.role==3&&d.axis==1),"Correction is not an allowed free coordinate"',
                        '(d.role==1&&d.ext>=65&&d.ext<=128)||(d.role==3&&d.ext==129&&d.axis==1),'
                        '"Correction is outside the C64R1 outer wheel or hub Y"')
    text = replace_once(text, "  feedback_.initialize(dofs_,ext);",
                        '  require(exists("w01_target_native.bin")&&exists("w01_feedback.cfg"),'
                        '"C64R1 oracle PD requires its exact target and feedback clock");\n'
                        "  feedback_.initialize(dofs_,ext);")
    source.write_text(optional_applied_trace(text), encoding="utf-8", newline="\n")

    text = header.read_text(encoding="utf-8")
    text = replace_once(text, "static constexpr int total_nodes = 403;", "static constexpr int total_nodes = 339;")
    text = replace_once(text, "static constexpr int moving_nodes = 193;", "static constexpr int moving_nodes = 129;")
    for name in ("q_squared", "v_squared", "force_squared"):
        text = replace_once(text, f"{name} / 128.0", f"{name} / 64.0")
    header.write_text(text, encoding="utf-8", newline="\n")
    return cadence, header


def verify_no_cutoff_bridge(path, contact):
    """Bind the measured, separately built bridge to its depth-policy receipt."""
    evidence = read_json(path)
    if (evidence.get("schema") != NO_CUTOFF_BRIDGE_SCHEMA
            or evidence.get("contact_depth_cutoff_enabled") is not False
            or "contact_guard_m" not in evidence or evidence["contact_guard_m"] is not None
            or evidence.get("penetration_magnitude_gate") is not False
            or evidence.get("bridge_object_sha256") != contact["sha256"]
            or Path(evidence["bridge_object"]).resolve() != Path(contact["path"]).resolve()):
        raise ValueError("Expected an independently verified contact bridge with no depth cutoff")
    return artifact(path)


def contact_input(args, original_cached):
    cutoff_enabled = not args.no_contact_depth_cutoff
    if not cutoff_enabled and args.contact_guard_um is not None:
        raise ValueError("Choose either a numeric penetration guard or no depth cutoff")
    guard_um = (args.contact_guard_um or 160) if cutoff_enabled else None
    variant = guard_um != 160
    if variant != (args.contact_object is not None) or variant != (args.contact_object_sha256 is not None):
        raise ValueError("An isolated contact policy requires a contact object and its independently recorded SHA-256")
    if (not cutoff_enabled) != (args.contact_object_receipt is not None):
        raise ValueError("The no-cutoff policy requires its own contact-object receipt")
    cached = args.contact_object if variant else original_cached
    contact = artifact(cached, args.contact_object_sha256)
    source_receipt = verify_no_cutoff_bridge(args.contact_object_receipt, contact) if not cutoff_enabled else None
    return cached, dict(contact_depth_cutoff_enabled=cutoff_enabled,
                        contact_guard_m=guard_um*1e-6 if cutoff_enabled else None,
                        contact_object=contact, external_contact_object=variant,
                        contact_object_receipt=source_receipt)


def build(args):
    if os.name == "nt":
        raise ValueError("Build the native W01 Engine inside Ubuntu WSL")
    parent = verify_engine(args.base_engine, C64R1, skip_applied_trace=True)
    stock = read_json(args.base_engine.parent / "build_receipt.json")
    original_cached = args.repo / replay.REL / "performance_v01/contact/cached/bridge.o"
    cached, contact_policy = contact_input(args, original_cached)

    link = list(stock["link"])
    native = args.repo / replay.REL / "replay_native_v02/native_force.cpp"
    original_hook = args.base_engine.parent / "native_force_feedback.o"
    responses = [Path(value[1:]) for value in link if value.startswith("@")]
    if (len(responses) != 3 or {path.name for path in responses} != {f"objects{i}.rsp" for i in (1, 2, 3)}
            or any(path.parent != args.base_engine.parent for path in responses)
            or link.count(str(args.base_engine)) != 1 or link.count(str(original_cached)) != 1):
        raise ValueError("Expected the verified C64R1 CORRECT build and its stock cached bridge")
    inputs = {path: path.read_text(encoding="utf-8").splitlines() for path in responses}
    if sum(rows.count(str(original_hook)) for rows in inputs.values()) != 1:
        raise ValueError("Expected one original C64R1 force object in the native link responses")

    args.output.mkdir(parents=True, exist_ok=False)
    source = args.output / "native_force_feedback.cpp"
    hook = args.output / "native_force_feedback.o"
    headers = generate(native, source)
    compile_call = ["g++", "-std=c++14", "-O2", "-Wall", "-Wextra", "-I", str(HERE),
                    "-c", str(source), "-o", str(hook)]
    if replay.run_logged(compile_call, args.output / "compile.log"):
        raise RuntimeError(f"Native oracle PD compilation failed: {args.output / 'compile.log'}")
    for path, rows in inputs.items():
        copy = args.output / path.name
        copy.write_text("\n".join(str(hook) if row == str(original_hook) else row for row in rows) + "\n",
                        encoding="utf-8", newline="\n")
        link[link.index(f"@{path}")] = f"@{copy}"
    engine = args.output / args.base_engine.name
    link[link.index(str(args.base_engine))] = str(engine)
    link[link.index(str(original_cached))] = str(cached)
    if replay.run_logged(link, args.output / "link.log"):
        raise RuntimeError(f"Native oracle PD link failed: {args.output / 'link.log'}")
    contact = contact_policy["contact_object"]
    if artifact(cached, contact["sha256"]) != contact:
        raise RuntimeError("The contact object changed during the isolated link")
    source_receipt = contact_policy["contact_object_receipt"]
    if source_receipt and verify_no_cutoff_bridge(Path(source_receipt["path"]), contact) != source_receipt:
        raise RuntimeError("The no-cutoff bridge receipt changed during the isolated link")
    replay.write_status(args.output / "build_receipt.json", dict(
        schema=BUILD_SCHEMA_V2, mesh=C64R1.name, dimensions=C64R1.dimensions,
        engine_sha256=replay.sha256(engine), optional_applied_trace=True, parent_engine=parent,
        max_end_s=MAX_END_S, native_step_s=QUARTER_STEP, compile=compile_call, link=link,
        generator=artifact(Path(__file__)), original_force_hook=artifact(native),
        generated_sources={path.name: artifact(path) for path in (source, *headers)},
        **contact_policy,
    ))
    return engine


def verify_target(path, receipt_path, raw, force, speed, cells, final_time):
    receipt = read_json(receipt_path)
    if (receipt["schema"] != "w01-native-target-independent-v2" or receipt["passed"] is not True
            or not receipt["checks"] or not all(receipt["checks"].values())
            or receipt["speed_m_s"] != speed or receipt["active_dofs"] != C64R1.force_dofs
            or receipt["native_dt_s"] != QUARTER_STEP
            or receipt["coarse_starter"]["sha256"] != raw["CONTACT_0000.rad"]["sha256"]
            or receipt.get("coarse_restart", raw["CONTACT_0000_0001.rst"])["sha256"]
               != raw["CONTACT_0000_0001.rst"]["sha256"]
            or receipt["sha256"] != force["source_target_sha256"]):
        raise ValueError("Reference target and independent oracle audit must bind the same native case and bytes")
    with path.open("rb") as stream:
        magic, total, moving, records, captured = TARGET_HEADER.unpack(stream.read(TARGET_HEADER.size))
        offset = TARGET_HEADER.size + 24 * total
        width = 68 + 48 * moving
        if ((magic, total, moving) != (b"W01NAT2\0", C64R1.total_nodes, TARGET_NODES)
                or not cells <= captured == force["native_cells"] == receipt["capture_cells"] == records-1
                or path.stat().st_size != offset + width*records or receipt["bytes"] != path.stat().st_size):
            raise ValueError("The native reference does not cover every planned correction cell and its terminal ghost")
        for row, expected in ((0, (0, 0., 0., QUARTER_STEP)),
                              (cells-1, (cells-1, final_time, QUARTER_STEP, QUARTER_STEP))):
            stream.seek(offset + width*row)
            got = CLOCK.unpack(stream.read(CLOCK.size))
            if got[0] != expected[0] or abs(got[1]-expected[1]) > 1e-14 or got[2:] != expected[2:]:
                raise ValueError(f"Unexpected reference clock at native row {row}")
    return artifact(path, receipt["sha256"]) | {"audit": artifact(receipt_path), "native_cells": captured}


def verify_contact_contract(contract):
    schema = contract.get("schema")
    cutoff_enabled = True if schema == BUILD_SCHEMA_V1 else contract.get("contact_depth_cutoff_enabled")
    guard = contract.get("contact_guard_m")
    if schema not in (BUILD_SCHEMA_V1, BUILD_SCHEMA_V2):
        raise ValueError("Use the isolated same-condition oracle PD Engine")
    if cutoff_enabled is True and isinstance(guard, (float, int)) and any(
            math.isclose(guard, limit, rel_tol=0., abs_tol=1e-14) for limit in LIMITS_M):
        return True, guard
    if cutoff_enabled is not False or "contact_guard_m" not in contract or guard is not None:
        raise ValueError("Invalid isolated contact depth contract")
    if contract.get("external_contact_object") is not True:
        raise ValueError("A no-cutoff replay requires an independently built contact bridge")
    contact = contract["contact_object"]
    evidence = contract["contact_object_receipt"]
    if (artifact(Path(contact["path"]), contact["sha256"]) != contact
            or verify_no_cutoff_bridge(Path(evidence["path"]), contact) != evidence):
        raise ValueError("The verified no-cutoff contact bridge or receipt changed")
    return False, None


def preflight(args):
    if not math.isfinite(args.end_s) or not 1e-5 <= args.end_s <= MAX_END_S:
        raise ValueError("The isolated diagnostic requires a positive horizon up to 270 ms")
    geo, mapping, raw = read_source(args.source, C64R1)
    if args.end_s > geo["end_s"]:
        raise ValueError("The raw C64R1 source did not cover the requested horizon")
    engine = verify_engine(args.engine, C64R1, skip_applied_trace=args.no_applied_force_trace)
    contract = read_json(args.engine.parent / "build_receipt.json")
    cutoff_enabled, guard = verify_contact_contract(contract)
    if contract["native_step_s"] != QUARTER_STEP or args.end_s > contract["max_end_s"]:
        raise ValueError("Use the isolated same-condition oracle PD Engine")
    cells, final_time = plan_clock(args.end_s, QUARTER_STEP)
    speed = geo["drive_speed_mps"]
    force = verify_oracle(args.oracle_force, args.oracle_audit, mapping, raw, speed, cells, final_time, QUARTER_STEP)
    target = verify_target(args.target, args.target_audit, raw, force, speed, cells, final_time)
    return dict(schema="w01-c64r1-long-oracle-pd-v1", speed_m_s=speed, planned_end_s=args.end_s,
                native_step_s=QUARTER_STEP, planned_cells=cells, planned_last_force_time_s=final_time,
                pd_gains=list(GAINS), pd_hold_cells=args.pd_hold_cells,
                feedback_step_s=args.pd_hold_cells*QUARTER_STEP, nominal_source="audited_same_condition_force_table",
                diagnostic_uses_same_condition_fine_reference=True, contact_guard_m=guard,
                contact_depth_cutoff_enabled=cutoff_enabled, reporting_depth_thresholds_m=list(LIMITS_M),
                engine=engine, source_files=raw, oracle_force=force, target=target,
                applied_force_trace_enabled=not args.no_applied_force_trace, cpu=args.cpu,
                ram_workdir=args.ram_workdir, engine_timeout_s=args.engine_timeout_s)


def penetration(folder):
    result = dict(history_rows=0, peak=None, first_exceedance={"160_um": None, "165_um": None}, failure=None)

    def observe(row, depth_field):
        sample = dict(cycle=int(row["cycle"]), time_s=float(row["time_s"]), depth_m=float(row[depth_field]))
        if not all(math.isfinite(sample[field]) for field in ("time_s", "depth_m")) or sample["depth_m"] < 0:
            raise ValueError("Invalid native contact penetration record")
        if result["peak"] is None or sample["depth_m"] > result["peak"]["depth_m"]:
            result["peak"] = sample
        for key, limit in zip(result["first_exceedance"], LIMITS_M):
            if result["first_exceedance"][key] is None and sample["depth_m"] > limit:
                result["first_exceedance"][key] = sample
        return sample

    history = folder / "otto_gpts_history.csv"
    if history.is_file():
        with history.open(encoding="ascii", newline="") as stream:
            for row in csv.DictReader(stream):
                sample = observe(row, "penetration_m")
                if sample["cycle"] != result["history_rows"]:
                    raise ValueError("Expected dense native penetration history")
                result["history_rows"] += 1
    failure = folder / "contact_failure.csv"
    if failure.is_file():
        with failure.open(encoding="ascii", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != 1:
            raise ValueError("Expected one native contact failure record")
        row = rows[0]
        guard_text = row["guard_m"].strip()
        guard = float(guard_text) if guard_text else None
        # A disabled native guard can be encoded as an empty field or infinity.
        if guard is not None and not math.isfinite(guard):
            guard = None
        result["failure"] = observe(row, "depth_m") | {"reported_guard_m": guard}
    return result


def run(args, plan):
    if os.name == "nt" or args.cpu not in os.sched_getaffinity(0):
        raise ValueError("Use Ubuntu WSL with an available CPU")
    args.output.mkdir(parents=True, exist_ok=False)
    replay.write_status(args.output / "plan.json", plan)
    cells = plan["planned_cells"]
    settings = replay.ReplaySettings(end_s=args.end_s, start_cycle=0, stop_cycle=cells, step=QUARTER_STEP,
                                     pulse_cycle=0, pulse_node=FREE_FIRST, pulse_dv=0.0)

    def stage(folder):
        config = folder / "w01_force_cadence.cfg"
        config.write_text(f"hold {args.pd_hold_cells} {cells}\n", encoding="ascii")
        if args.no_applied_force_trace:
            marker = folder / "w01_skip_applied_trace.on"
            marker.touch()
            return config.name, marker.name
        return (config.name,)

    launch = replay.run_logged

    def launch_long(command, path, cwd=None, env=None, timeout=None):
        return launch(command, path, cwd=cwd, env=env, timeout=args.engine_timeout_s)

    # The archived replay helper supplies its own short-run timeout. Override
    # only this diagnostic's local Engine call in the current process.
    with patch.object(replay, "run_logged", launch_long):
        state = replay.run_case(args.repo, args.output, LANE, args.engine, args.cpu, args.source,
                                args.oracle_force, args.target, GAINS, settings=settings,
                                nominal_force_sha256=plan["oracle_force"]["sha256"], target_sha256=plan["target"]["sha256"],
                                stage_extra=stage, scratch_root=args.output, ram_workdir=args.ram_workdir)
    folder = args.output / LANE
    contact = penetration(folder)
    audit_path = folder / "w01_native_force_audit.json"
    force = read_json(audit_path) if audit_path.is_file() else None
    applied = force["applied_cells"] if force else 0
    if force and (force["total_nodes"] != C64R1.total_nodes or force["active_dofs"] != C64R1.force_dofs
                  or not force["mapping_and_mass_checked"] or not force["all_native_components_checked"]
                  or force["max_nonactive_change_n"] != 0. or not 0 <= applied <= cells):
        raise ValueError("The combined oracle and PD force did not pass the native mask and range audit")
    trace_exists = (folder / "w01_native_applied.bin").is_file()
    if state["normal_termination"] and (applied != cells or contact["history_rows"] != cells
            or not state["observed_feedback_history"] or trace_exists == args.no_applied_force_trace):
        raise ValueError("Normal termination lacks the requested full force, feedback, or dense contact history")
    if contact["failure"]:
        reported = contact["failure"]["reported_guard_m"]
        guard = plan["contact_guard_m"]
        if ((guard is None and reported is not None) or
                (guard is not None and (reported is None or not math.isclose(reported, guard, abs_tol=1e-12)))):
            raise ValueError("Engine contact failure depth limit differs from the isolated build declaration")
    result = plan | state | dict(native_force_audit=force, applied_force_cells=applied,
                                 completed_planned_force_cells=state["normal_termination"] and applied == cells,
                                 native_penetration=contact)
    replay.write_status(args.output / "receipt.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=replay.SOURCE_REPO)
    commands = parser.add_subparsers(dest="command", required=True)
    builder = commands.add_parser("build", help="Relink an isolated native CORRECT and contact bridge")
    builder.add_argument("--output", type=Path, required=True)
    builder.add_argument("--base-engine", type=Path, default=DEFAULT_ENGINE)
    builder.add_argument("--contact-object", type=Path)
    builder.add_argument("--contact-object-sha256")
    builder.add_argument("--contact-object-receipt", type=Path)
    guard = builder.add_mutually_exclusive_group()
    guard.add_argument("--contact-guard-um", type=int, choices=(160, 165))
    guard.add_argument("--no-contact-depth-cutoff", action="store_true")
    for command in ("plan", "run"):
        runner = commands.add_parser(command)
        for field in ("source", "target", "oracle-force", "engine"):
            runner.add_argument(f"--{field}", type=Path, required=True)
        runner.add_argument("--target-audit", type=Path)
        runner.add_argument("--oracle-audit", type=Path)
        runner.add_argument("--end-s", type=float, required=True)
        runner.add_argument("--cpu", type=int, required=True)
        runner.add_argument("--output", type=Path, required=(command == "run"))
        runner.add_argument("--pd-hold-cells", type=int, choices=(1, 4), default=4)
        runner.add_argument("--ram-workdir", action="store_true")
        runner.add_argument("--no-applied-force-trace", action="store_true")
        runner.add_argument("--engine-timeout-s", type=int, default=ENGINE_TIMEOUT_S)
    args = parser.parse_args()
    for field, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, field, value.resolve())
    if args.command == "build":
        print(build(args))
        return 0
    if args.engine_timeout_s <= 0:
        parser.error("--engine-timeout-s must be positive")
    args.target_audit = args.target_audit or args.target.with_name("target_audit.json")
    args.oracle_audit = args.oracle_audit or args.oracle_force.with_name("independent_audit.json")
    plan = preflight(args)
    if args.command == "plan":
        print(json.dumps(plan, indent=2, allow_nan=False))
        return 0
    result = run(args, plan)
    return 0 if result["completed_planned_force_cells"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
