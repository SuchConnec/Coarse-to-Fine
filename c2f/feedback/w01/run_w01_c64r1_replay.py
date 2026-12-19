"""Build the C64R1 engine and run protected W01 native force-only replays."""

from argparse import ArgumentParser
import csv
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
from time import perf_counter

from native_c64r1_replay_source import (
    FREE_FIRST, TOTAL_NODES, generate_c64r1_replay_source,
)
from run_force_cadence import stage_cadence
import run_reference_feedback as replay


ORACLE = "oracle_force"
NOMINAL = "nominal_gp"
RAW = "raw"
AFFINE_LANES = ("direct_intercept", "explicit_reference")
LANES = (ORACLE, NOMINAL, *AFFINE_LANES, RAW)
QUARTER_STEP = 0.25e-6
GP_STEP = 0.5e-6
BIN_S = 2e-6
AFFINE_S = 1e-6
MAX_END_S = 0.130
HEADER = struct.Struct("<8siiq")
DOF = struct.Struct("<iiiid")
CLOCK = struct.Struct("<iddd")
AFFINE_HEADER = struct.Struct("<8siiqddd")
SEGMENT = struct.Struct("<qqqqq")
C64R2_ENGINE_SHA = "f47b7c4dbf10bb8675ef5ee975e22ee696bea52bc4fd0025b8af8dc5406135a3"


@dataclass(frozen=True)
class Grid:
    name: str
    radial_layers: int
    total_nodes: int

    @property
    def hub_id(self):
        return (self.radial_layers + 1) * 64 + 1

    @property
    def wheel_axes(self):
        return self.radial_layers * 64 * 2

    @property
    def force_dofs(self):
        return self.wheel_axes + 1

    @property
    def dimensions(self):
        return dict(total_nodes=self.total_nodes, wheel_axes=self.wheel_axes, force_dofs=self.force_dofs)


C64R1 = Grid("C64R1", 1, TOTAL_NODES)
C64R2 = Grid("C64R2", 2, 403)
GRIDS = {grid.name: grid for grid in (C64R1, C64R2)}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def artifact(path, expected_sha=None):
    digest = replay.sha256(path)
    if expected_sha is not None and digest != expected_sha:
        raise ValueError(f"Input SHA256 differs from its frozen receipt: {path}")
    return dict(path=str(path), sha256=digest, bytes=path.stat().st_size)


def read_source(source, grid=C64R1):
    geo = read_json(source / "geometry.json")
    if (geo["level"], geo["nodes"], geo["hub_id"], geo["radial_elements"], geo["angular_elements"],
        geo["dt_cap_s"]) != (grid.name, grid.total_nodes, grid.hub_id, grid.radial_layers, 64, QUARTER_STEP):
        raise ValueError(f"The Starter source is not a raw {grid.name} quarter-step case: {source}")
    outer_first = grid.hub_id - 64
    if (geo["wheel_nodes"] != list(range(1, grid.hub_id)) or geo["hub_secondary_nodes"] != list(range(1, FREE_FIRST))
            or geo["slave_nodes"] != [*range(outer_first, grid.hub_id), outer_first]
            ):
        raise ValueError(f"{grid.name} outer, inner or hub IDs differ: {source}")
    mapping_path = source / "node_mapping.csv"
    with mapping_path.open(encoding="ascii", newline="") as stream:
        rows = list(csv.DictReader(stream))
    mapping = {int(row["external_id"]): (int(row["internal_id"]), float(row["mass"])) for row in rows}
    expected_ids = set(range(1, grid.total_nodes + 1))
    if (len(rows) != grid.total_nodes or set(mapping) != expected_ids
            or {internal for internal, _ in mapping.values()} != expected_ids):
        raise ValueError(f"Invalid {grid.name} external/native ID map: {mapping_path}")
    source_files = {name: artifact(source / name) for name in (*replay.CORE, "node_mapping.csv")}
    marker = source / "fresh_starter.json"
    if marker.is_file():
        fresh = read_json(marker)
        if (fresh["schema"] != "w01-fresh-inference-starter-v1" or grid != C64R1
                or fresh["speed_m_s"] != geo["drive_speed_mps"] or fresh["returncode"] != 0
                or fresh["native_errors"] != 0 or fresh["spin_rad_s"] != geo["prescribed_spin_rad_s"]
                or fresh["source_sha256"] != {k: v["sha256"] for k, v in source_files.items()}):
            raise ValueError(f"Fresh Starter receipt does not match the replay source: {source}")
        source_files["fresh_starter.json"] = artifact(marker)
    elif int((source / "exit_code.txt").read_text(encoding="ascii")) != 0:
        raise ValueError(f"Source native run did not complete: {source}")
    return geo, mapping, source_files


def read_force_header(stream, mode, mapping, grid):
    magic, nodes, count, records = HEADER.unpack(stream.read(HEADER.size))
    if (magic, nodes, count) != (mode, grid.total_nodes, grid.force_dofs) or records < 1:
        raise ValueError(f"Invalid {grid.name} force or nominal GP header")
    encoded = stream.read(count * DOF.size)
    entries = list(DOF.iter_unpack(encoded))
    expected = {(node, axis, 1) for node in range(FREE_FIRST, grid.hub_id) for axis in (0, 1)}
    expected.add((grid.hub_id, 1, 3))
    if len(entries) != grid.force_dofs or {(ext, axis, role) for ext, _, axis, role, _ in entries} != expected:
        raise ValueError("Force table does not cover each free wheel XY axis and hub Y exactly once")
    for ext, internal, _, _, mass in entries:
        actual_id, actual_mass = mapping[ext]
        if (internal != actual_id or not math.isfinite(mass) or not mass > 0 or not math.isfinite(actual_mass)
                or abs(mass - actual_mass) > 1e-12 * max(1e-6, mass)):
            raise ValueError(f"Force DOF {ext} does not match the Starter ID and condensed mass")
    return records, encoded


def plan_clock(end, step):
    # Match the Engine's accumulated fixed clock, including its rounding at 90 ms.
    last = current = 0.0
    cells = 0
    while current < end:
        last = current
        current += step
        cells += 1
    return cells, last


def verify_oracle(path, audit_path, mapping, source_files, speed, planned_cells, final_time, step):
    audit = read_json(audit_path)
    if (audit["schema"] != "w01-native-probe-label-independent-v2" or audit["passed"] is not True
            or not all(audit["checks"].values()) or audit["active_dofs"] != C64R1.force_dofs):
        raise ValueError("C64R1 native oracle input lacks a passed independent force audit")
    if (audit["speed_m_s"] != speed or audit["coarse_starter"]["sha256"] != source_files["CONTACT_0000.rad"]["sha256"]
            or audit["coarse_restart"]["sha256"] != source_files["CONTACT_0000_0001.rst"]["sha256"]):
        raise ValueError("Oracle labels were derived from a different C64R1 speed, Starter, or restart")
    width = CLOCK.size + C64R1.force_dofs * 8
    with path.open("rb") as stream:
        records, _ = read_force_header(stream, b"W01NCF2\0", mapping, C64R1)
        start = stream.tell()
        if (records < planned_cells or records != audit["native_cells"]
                or path.stat().st_size != start + width * records):
            raise ValueError("Audited native oracle force extent cannot cover the replay")
        if CLOCK.unpack(stream.read(CLOCK.size)) != (0, 0.0, 0.0, step):
            raise ValueError("Native oracle does not start on the requested initial half-cell")
        stream.seek(start + width * (planned_cells - 1))
        cycle, time, dt1, dt2 = CLOCK.unpack(stream.read(CLOCK.size))
        if cycle != planned_cells - 1 or abs(time - final_time) > 1e-14 or dt1 != step or dt2 != step:
            raise ValueError("Final replay cycle does not match the audited native oracle clock")
    return artifact(path, audit["labels"]["sha256"]) | {
        "native_cells": records, "source_target_sha256": audit["target"]["sha256"],
        "independent_audit": artifact(audit_path),
    }


def verify_nominal(path, expected_sha, mapping, needed_bins, grid=C64R1, *, maximum_bins=65001):
    with path.open("rb") as stream:
        bins, encoded = read_force_header(stream, b"W01NGP1\0", mapping, grid)
        interval, sections = struct.unpack("<dq", stream.read(16))
        if interval != BIN_S or not needed_bins <= bins <= maximum_bins or not 1 <= sections <= bins:
            raise ValueError(f"Nominal GP lacks the 2-us {grid.name} replay horizon")
        end, total_support = 0, 0
        for _ in range(sections):
            begin, stop, first, stride, centers = SEGMENT.unpack(stream.read(SEGMENT.size))
            last = first + (centers - 1) * stride
            total_support += centers
            if not (begin == end < stop <= bins and 0 <= first <= last < bins and 0 < stride <= bins
                    and 0 < centers <= bins and first - 4 * stride < begin and last + 4 * stride >= stop
                    and total_support <= 10 * bins):
                raise ValueError("Nominal GP section cannot cover all declared bins")
            stream.seek(8 * centers * grid.force_dofs, os.SEEK_CUR)
            end = stop
        if end != bins or stream.tell() != path.stat().st_size:
            raise ValueError("Nominal GP section and file extent do not agree")
    return artifact(path, expected_sha) | {"bins": bins, "sections": sections, "support_points": total_support,
                                          "dof_order_sha256": hashlib.sha256(encoded).hexdigest()}


def verify_affine(path, expected_sha, cells, grid=C64R1, *, maximum_rows=130001):
    with path.open("rb") as stream:
        magic, nodes, axes, records, update, beta_q, beta_v = AFFINE_HEADER.unpack(stream.read(AFFINE_HEADER.size))
    if ((magic, nodes, axes, update) != (b"W01GPA1\0", grid.total_nodes, grid.wheel_axes, AFFINE_S)
            or not (cells + 1) // 2 <= records <= maximum_rows or not all(map(math.isfinite, (beta_q, beta_v)))
            or path.stat().st_size != AFFINE_HEADER.size + records * (1 + 3 * axes) * 8):
        raise ValueError(f"Invalid {grid.name} affine GP dimensions, gains, update clock, or extent")
    return artifact(path, expected_sha) | {"records": records, "update_s": update,
                                          "beta_q_s_inv2": beta_q, "beta_v_s_inv": beta_v}


def verify_models(models, lane, geo, mapping, needed_bins, cells, grid=C64R1, *, limits=None):
    path = models / "fit_receipt.json"
    receipt = read_json(path)
    if (receipt["heldout_speed_m_s"] != geo["drive_speed_mps"] or receipt["dimensions"] != grid.dimensions
            or receipt["native_step_s"] != GP_STEP or receipt["feedback_step_s"] != AFFINE_S
            or receipt["nominal_bin_s"] != BIN_S):
        raise ValueError(f"Frozen GP receipt does not match the {grid.name} case, dimensions, or cadence")
    limits = limits or {}
    nominal = verify_nominal(models / "w01_nominal_gp.bin", receipt["nominal_model"]["sha256"],
                             mapping, needed_bins, grid, maximum_bins=limits.get("maximum_nominal_bins", 65001))
    affine = (verify_affine(models / f"{lane}.bin", receipt["members"][lane]["sha256"], cells, grid,
                            maximum_rows=limits.get("maximum_affine_rows", 130001))
              if lane in AFFINE_LANES else None)
    return nominal, affine, artifact(path)


def build(repo, output):
    if os.name == "nt":
        raise ValueError("Build the native W01 Engine inside Ubuntu WSL")
    native = repo / replay.REL / "replay_native_v02"
    output.parent.mkdir(parents=True, exist_ok=True)
    engine = replay.build_engine(repo, native, output, source_generator=generate_c64r1_replay_source)
    path = output / "build_receipt.json"
    receipt = read_json(path)
    receipt.update(mesh=C64R1.name, dimensions=C64R1.dimensions,
                   optional_applied_trace=True,
                   generator=artifact(Path(__file__).with_name("native_c64r1_replay_source.py")),
                   source_force_hook=artifact(native / "native_force.cpp"),
                   scope="Replacement of native CORRECT only, using the original production contact objects.")
    replay.write_status(path, receipt)
    return engine


def verify_engine(engine, grid=C64R1, expected_sha=None, *, skip_applied_trace=False, history_stride=None):
    receipt_path = engine.parent / "build_receipt.json"
    receipt = read_json(receipt_path)
    if grid == C64R2:
        if receipt["engine_sha256"] != C64R2_ENGINE_SHA:
            raise ValueError("Engine receipt does not identify the frozen C64R2 autonomous build")
    elif receipt["mesh"] != grid.name or receipt["dimensions"] != grid.dimensions:
        raise ValueError("Engine receipt is not the isolated C64R1 native build")
    if expected_sha is not None and receipt["engine_sha256"] != expected_sha:
        raise ValueError(f"Engine receipt SHA256 differs from the requested {grid.name} checksum")
    if skip_applied_trace and (grid != C64R1 or receipt.get("optional_applied_trace") is not True):
        raise ValueError("--no-applied-force-trace requires a C64R1 engine built with optional applied-force tracing")
    if history_stride is not None and (history_stride < 1 or grid != C64R1
                                       or receipt.get("optional_history_stride") is not True):
        raise ValueError("--history-stride requires a positive stride and a C64R1 engine with sampled history")
    return artifact(engine, receipt["engine_sha256"]) | {"mesh": grid.name, "receipt": artifact(receipt_path)}


def quiet_engine_deck(scratch):
    deck = scratch / "CONTACT_0001.rad"
    lines = deck.read_text(encoding="ascii").splitlines()
    history = lines.index("/TFILE/4")
    del lines[history:history + 2]
    lines[lines.index("/PRINT/-10000/55")] = "/PRINT/99999/    0"
    deck.write_text("\n".join(lines) + "\n", encoding="ascii")


def verify_quiet_timing(folder, cells, terminal_time, wall, grid):
    timing_path = folder / "w01_inference_timing.json"
    state_path = folder / "w01_inference_terminal.f64"
    timing = read_json(timing_path)
    if (timing["schema"] != "w01-c64r1-pure-native-inference-v1"
            or timing["completed_native_steps"] != cells or timing["model_preloaded"] is not True
            or timing["terminal_node_count"] != grid.total_nodes or timing["native_dt_s"] != GP_STEP
            or not math.isclose(timing["terminal_time_s"], terminal_time, rel_tol=0., abs_tol=1e-13)
            or not 0. < timing["integration_wall_s"] <= wall
            or state_path.stat().st_size != 2 * 3 * grid.total_nodes * 8):
        raise ValueError(f"Invalid quiet W01 terminal certificate in {folder}")
    if any((folder / name).exists() for name in ("w01_native_applied.bin", "selected_states.bin",
                                                 "panel_history.csv", "otto_gpts_history.csv")):
        raise ValueError(f"Unexpected history output from quiet W01 timing in {folder}")
    return timing | {"receipt": artifact(timing_path), "terminal_state": artifact(state_path)}


def solve(args, *, engine_finished=None):
    started = perf_counter()
    if os.name == "nt":
        raise ValueError("Run the native W01 Engine inside Ubuntu WSL")
    if args.cpu not in os.sched_getaffinity(0):
        raise ValueError("Requested CPU is outside the current WSL affinity mask")
    grid = GRIDS[args.grid]
    oracle = args.lane == ORACLE
    raw = args.lane == RAW
    quiet = getattr(args, "quiet_timing", False)
    stride = getattr(args, "history_stride", None)
    scratch_root = getattr(args, "scratch_root", None)
    local_models = getattr(args, "local_models", False)
    capture_force = not (args.no_applied_force_trace or quiet or raw)
    if oracle and grid != C64R1:
        raise ValueError("The frozen C64R2 fallback engine supports GP lanes only")
    if (raw and not quiet) or (quiet and (grid != C64R1 or stride is not None or oracle)):
        raise ValueError("Quiet C64R1 timing accepts only raw or GP and excludes sampled history")
    engine = verify_engine(args.engine, grid, args.engine_sha256,
                           skip_applied_trace=not capture_force, history_stride=stride)
    engine_limits = read_json(Path(engine["receipt"]["path"]))
    maximum = engine_limits.get("maximum_horizon_s", MAX_END_S) if not oracle else MAX_END_S
    if not math.isfinite(args.end_s) or not 1e-5 <= args.end_s <= maximum:
        raise ValueError(f"Invalid {grid.name} replay end time for the selected Engine")
    if quiet and (engine_limits.get("schema") != "w01-c64r1-pure-native-inference-build-v1"
                  or engine_limits.get("engine_progress_output_disabled_during_timing") is not True):
        raise ValueError("Use a verified quiet C64R1 timing Engine")
    geo, mapping, source_files = read_source(args.source, grid)
    step = QUARTER_STEP if oracle else GP_STEP
    cells, final_time = plan_clock(args.end_s, step)
    settings = replay.ReplaySettings(end_s=args.end_s, start_cycle=0, stop_cycle=cells, step=step,
                                     pulse_cycle=0, pulse_node=FREE_FIRST, pulse_dv=0.0)
    if raw:
        if any(value is not None for value in (args.models, args.oracle_force, args.oracle_audit)):
            raise ValueError("Quiet raw C64R1 timing requires no force or reference model")
        force = nominal = affine = model_receipt = None
    elif oracle:
        if args.oracle_force is None or args.models is not None:
            raise ValueError("The oracle lane requires --oracle-force and rejects GP models")
        audit = args.oracle_audit or args.oracle_force.parent / "independent_audit.json"
        force = verify_oracle(args.oracle_force, audit, mapping, source_files, geo["drive_speed_mps"],
                              cells, final_time, step)
        nominal = affine = model_receipt = None
    else:
        if args.models is None or args.oracle_force is not None or args.oracle_audit is not None:
            raise ValueError("GP lanes require --models and reject oracle force and fine targets")
        if not math.isclose(args.end_s / BIN_S, round(args.end_s / BIN_S), rel_tol=0, abs_tol=1e-9):
            raise ValueError("The production GP horizon must cover whole 2-us bins")
        nominal, affine, model_receipt = verify_models(args.models, args.lane, geo, mapping,
                                                      (cells + 3) // 4, cells, grid, limits=engine_limits)
        force = None

    verified = perf_counter()

    def stage(scratch):
        configs = []
        if quiet:
            quiet_engine_deck(scratch)
            marker = "w01_inference_timing.cfg"
            (scratch / marker).write_text(f"{cells} {step:.17g}\n", encoding="ascii")
            configs.append(marker)
        if raw:
            (scratch / "w01_native_force_mode.on").unlink()
            (scratch / "w01_feedback.cfg").unlink()
            return configs
        if local_models:
            (scratch / "inputs").mkdir()
        if nominal is not None:
            (scratch / "w01_autonomous_gp.on").touch()
        for member, name in ((nominal, "w01_nominal_gp.bin"), (affine, "w01_gp_model.bin")):
            if member is not None:
                source = Path(member["path"])
                if local_models:
                    source = Path(shutil.copyfile(source, scratch / "inputs" / name))
                (scratch / name).symlink_to(source)
        configs.extend(stage_cadence(scratch, "hold", 1 if oracle else 2, cells))
        if not capture_force:
            marker = "w01_skip_applied_trace.on"
            (scratch / marker).touch()
            configs.append(marker)
        if stride is not None:
            config = "w01_history_stride.cfg"
            (scratch / config).write_text(f"{stride}\n", encoding="ascii")
            configs.append(config)
        return configs

    args.output.mkdir(parents=True, exist_ok=True)
    name = getattr(args, "output_lane", args.lane)
    state = replay.run_case(args.repo, args.output, name, args.engine, args.cpu, args.source,
                            args.oracle_force, None, (0.0, 0.0), settings=settings,
                            nominal_force_sha256=force["sha256"] if force else None,
                            target_sha256=None, stage_extra=stage, scratch_root=scratch_root or args.output,
                            ram_workdir=args.ram_workdir, engine_finished=engine_finished,
                            engine_flags=("-norst",) if quiet else ())
    folder = args.output / name
    audit_path = folder / "w01_native_force_audit.json"
    audit = read_json(audit_path) if audit_path.is_file() else None
    if audit:
        expected_source = "force_table" if oracle else "gp_prediction"
        if (audit["total_nodes"] != grid.total_nodes or audit["active_dofs"] != grid.force_dofs
                or audit["nominal_source"] != expected_source or audit["state_feedback_model"] != (affine is not None)
                or not audit["mapping_and_mass_checked"] or not audit["all_native_components_checked"]
                or not 0 <= audit["applied_cells"] <= cells):
            raise ValueError(f"Native applied-force audit disagrees with the {grid.name} replay protocol")
    applied = audit["applied_cells"] if audit else 0
    if state["normal_termination"] and not raw and applied != cells:
        raise ValueError("Native normal termination did not cover all planned force cells")
    if quiet and state["normal_termination"]:
        state["native_timing"] = verify_quiet_timing(folder, cells, final_time + step, state["engine_wall_s"], grid)
    if stride is not None and state["normal_termination"]:
        history = read_json(folder / "w01_history_summary.json")
        rows = (cells + stride - 1) // stride
        if (history["native_cycles"], history["history_stride"], history["history_rows"]) != (cells, stride, rows):
            raise ValueError("Sampled history receipt does not cover the planned observation and integration clocks")
        if (folder / "selected_states.bin").stat().st_size != rows * (1 + 4 * len(geo["selected_nodes"])) * 8:
            raise ValueError("Sampled state history has the wrong number of complete frames")
        state.update(history_stride=stride, history_interval_s=stride*step, history_rows=rows,
                     history_summary=history)
    trace_exists = (folder / "w01_native_applied.bin").is_file()
    if (not capture_force and trace_exists) or (state["normal_termination"] and capture_force and not trace_exists):
        raise ValueError("Actual force trace on disk disagrees with the requested recording mode")
    state.update(schema=f"w01-{grid.name.lower()}-replay-v1", mesh=grid.name, dimensions=grid.dimensions,
                 planned_end_s=args.end_s, native_step_s=step, planned_cells=cells,
                 applied_force_cells=applied, completed_planned_force_cells=state["normal_termination"] and applied == cells,
                 speed_m_s=geo["drive_speed_mps"], source_files=source_files, engine=engine,
                 oracle_force=force, nominal_model=nominal, affine_model=affine, model_fit_receipt=model_receipt,
                 fine_target_staged=False, native_force_audit=audit,
                 applied_force_trace_enabled=capture_force, ram_workdir=args.ram_workdir,
                 scratch_filesystem="/dev/shm" if args.ram_workdir else str(scratch_root or args.output),
                 quiet_timing=quiet, completed_planned_steps=(state["normal_termination"] and
                     (("native_timing" in state) if quiet else applied == cells)),
                 input_verification_wall_s=verified-started, solve_wall_s=perf_counter()-started)
    replay.write_status(folder / "status.json", state)
    return state


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=replay.SOURCE_REPO)
    commands = parser.add_subparsers(dest="command", required=True)
    builder = commands.add_parser("build", help="Build a fresh isolated native Engine")
    builder.add_argument("--output", type=Path, required=True)
    runner = commands.add_parser("run", help="Run one native lane into a fresh subdirectory")
    runner.add_argument("--grid", choices=GRIDS, default=C64R1.name, help="Expected mesh for the case and engine")
    runner.add_argument("--source", type=Path, required=True, help="Raw case with native Starter restart")
    runner.add_argument("--engine", type=Path, required=True)
    runner.add_argument("--engine-sha256", help="Additional expected checksum for the native engine")
    runner.add_argument("--output", type=Path, required=True)
    runner.add_argument("--lane", choices=LANES, required=True)
    runner.add_argument("--cpu", type=int, required=True)
    runner.add_argument("--end-s", type=float, default=0.090)
    runner.add_argument("--oracle-force", type=Path)
    runner.add_argument("--oracle-audit", type=Path)
    runner.add_argument("--models", type=Path)
    runner.add_argument("--no-applied-force-trace", action="store_true",
                        help="Skip the per-step applied-force file while retaining the force audit")
    runner.add_argument("--history-stride", type=int, help="Store panel, state and contact history every N native steps")
    runner.add_argument("--quiet-timing", action="store_true",
                        help="Run only the native integration timer and retain its terminal certificate")
    runner.add_argument("--ram-workdir", action="store_true",
                        help="Stage inputs and engine output in /dev/shm, then copy results to --output")
    args = parser.parse_args()
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.resolve())
    if args.command == "build":
        print(build(args.repo, args.output), flush=True)
    else:
        print(json.dumps(solve(args), indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
