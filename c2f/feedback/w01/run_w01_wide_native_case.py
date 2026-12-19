"""Run dense W01 holdout replays and distinct quiet native timing passes."""

from argparse import ArgumentParser, Namespace
from pathlib import Path
import math
import os
import sys
import traceback

from build_w01_inference_timing import OUTPUT as ENGINE_BUILD
import run_w01_c64r1_replay as native
import run_reference_feedback as replay
from wide_native_clock import MAX_END_S


DATA_ROOT = Path("/mnt/f/Coarse-to-Fine/W01-C2F")
LANES = "nominal_exact", "explicit_reference"


def frozen_case(models, speed, score_end):
    pair = native.read_json(models / "paired_predictions.json")
    if (pair["speed_m_s"] != speed or pair["score_end_s"] != score_end
            or pair["heldout_data_opened"] is not False
            or set(pair["lanes"]) != set(LANES)):
        raise ValueError("Frozen pair does not match the selected W01 holdout")
    dense_end = pair.get("dense_end_s", pair.get("native_replay_end_s", score_end))
    planned, _ = native.plan_clock(dense_end, native.GP_STEP)
    if not score_end <= dense_end <= MAX_END_S or pair["exported_force_bins"] * 4 < planned:
        raise ValueError("Frozen pair does not cover the dense replay clock")
    receipts = {}
    for lane in LANES:
        model = models / lane / "models"
        rec = native.read_json(model / "fit_receipt.json")
        beta = rec["beta_position_s_inv2"], rec["beta_velocity_s_inv"]
        valid_beta = beta == (0., 0.) if lane == LANES[0] else all(math.isfinite(g) and g < 0. for g in beta)
        if (not valid_beta or rec["heldout_speed_m_s"] != speed or speed in rec["training_speeds_m_s"]
                or rec["resident_benchmark_lane"] != lane or not rec["exact_nominal_offset_preserved"]
                or rec["nominal_model"]["sha256"] != pair["lanes"][lane]["nominal_sha256"]
                or rec["members"][LANES[1]]["sha256"] != pair["lanes"][lane]["affine_sha256"]):
            raise ValueError(f"Invalid frozen force or feedback configuration in {model}")
        receipts[lane] = rec
    for name in ("training_speeds_m_s", "frozen_manifest_sha256"):
        if receipts[LANES[0]][name] != receipts[LANES[1]][name]:
            raise ValueError(f"Pair uses different training inputs at {name}")
    for name in ("nominal_sha256", "nominal_offset_accel_sha256"):
        if pair["lanes"][LANES[0]][name] != pair["lanes"][LANES[1]][name]:
            raise ValueError(f"Pair has a different nominal correction at {name}")
    return dense_end


def run(args):
    if sys.platform != "linux":
        raise ValueError("Use Ubuntu WSL to run the isolated native holdout")
    output = args.output
    data_root = DATA_ROOT.resolve()
    if (output == data_root or not output.is_relative_to(data_root)
            or output.is_relative_to(args.models_root) or args.models_root.is_relative_to(output)
            or output.is_relative_to(args.source) or args.source.is_relative_to(output)):
        raise ValueError("Use a fresh F: durable output separate from raw inputs and model files")
    engine = native.verify_engine(args.engine, skip_applied_trace=True, history_stride=2)
    geometry, _, _ = native.read_source(args.source)
    speed = geometry["drive_speed_mps"]
    if (not math.isfinite(args.end_s) or not 1e-5 <= args.end_s <= MAX_END_S
            or args.end_s > geometry["end_s"]):
        raise ValueError("Invalid holdout evaluation horizon")
    dense_end = frozen_case(args.models_root, speed, args.end_s)
    if dense_end > geometry["end_s"]:
        raise ValueError("Dense replay exceeds the archived C64R1 source horizon")
    if args.cpu not in os.sched_getaffinity(0):
        raise ValueError("Requested CPU is not available in WSL")
    output.mkdir(parents=True, exist_ok=False)
    status = output / "status.json"
    state = dict(schema="w01-wide-native-case-v1", phase="running", score_end_s=args.end_s,
                 scored_replay_end_s=dense_end, speed_m_s=speed, source=str(args.source),
                 models_root=str(args.models_root), engine=engine, cpu=args.cpu,
                 working_filesystem="/dev/shm" if args.ram_workdir else "/tmp",
                 runs={}, errors={})
    group_lanes = {"scored": LANES, "timing": (native.RAW, *LANES)}
    groups = group_lanes if args.mode == "both" else {args.mode: group_lanes[args.mode]}
    for group, lanes in groups.items():
        quiet = group == "timing"
        state["runs"][group] = {}
        for lane in lanes:
            raw = lane == native.RAW
            label = f"{group}/{lane}"
            lane_root = output / group / lane
            state["current"] = label
            replay.write_status(status, state)
            print(f"{speed:g} m/s {label} on WSL CPU {args.cpu}", flush=True)
            native_args = Namespace(
                repo=replay.SOURCE_REPO, grid=native.C64R1.name, cpu=args.cpu, source=args.source,
                engine=args.engine, engine_sha256=engine["sha256"], end_s=args.end_s if quiet else dense_end,
                lane=native.RAW if raw else LANES[1], output_lane=lane, output=lane_root.parent,
                oracle_force=None, oracle_audit=None, models=None if raw else args.models_root / lane / "models",
                no_applied_force_trace=True, history_stride=None if quiet else 2,
                ram_workdir=args.ram_workdir, quiet_timing=quiet,
                scratch_root=Path("/tmp"), local_models=not args.ram_workdir,
            )
            try:
                result = native.solve(native_args)
                state["runs"][group][lane] = {key: result[key] for key in (
                    "normal_termination", "returncode", "completed_planned_steps", "completed_planned_force_cells",
                    "planned_cells", "applied_force_cells", "engine_wall_s", "stage_wall_s", "archive_wall_s",
                )}
                if result.get("native_timing"):
                    state["runs"][group][lane]["native_timing"] = result["native_timing"]
                if not result["completed_planned_steps"]:
                    state["runs"][group][lane]["phase"] = "early_exit"
                else:
                    state["runs"][group][lane]["phase"] = "completed"
            except Exception as error:
                state["errors"][label] = dict(error=str(error), traceback=traceback.format_exc())
                state["runs"][group][lane] = {"phase": "infrastructure_failed"}
            finally:
                lane_status = lane_root / "status.json"
                if lane_status.is_file():
                    state["runs"][group][lane]["receipt"] = native.artifact(lane_status)
                replay.write_status(status, state)
    state.pop("current")
    state["phase"] = "incomplete" if state["errors"] else "finished"
    replay.write_status(status, state)
    return state


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--models-root", required=True, type=Path)
    parser.add_argument("--end-s", required=True, type=float)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--engine", type=Path, default=ENGINE_BUILD / "engine_w01_feedback")
    parser.add_argument("--cpu", required=True, type=int)
    parser.add_argument("--mode", choices=("both", "scored", "timing"), default="both")
    parser.add_argument("--ram-workdir", action="store_true")
    args = parser.parse_args()
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())
    return int(run(args)["phase"] == "incomplete")


if __name__ == "__main__":
    sys.exit(main())
