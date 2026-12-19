"""Compare one compact-data C64R1 native reference-PD replay with its frozen baseline."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

import run_reference_feedback as replay
from run_w01_c64r1_replay import AFFINE_S, BIN_S, C64R1, GP_STEP, HEADER, DOF
from run_w01_speed_timestep import contact_summary
from score_w01_intercept_stage1 import score


LANE = "explicit_reference"
LANES = (LANE, "direct_intercept")
ROWS_PER_CHUNK = 2048


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def streams(baseline, candidate, name):
    paths = [folder / name for folder in (baseline, candidate)]
    checksums = [replay.sha256(path) for path in paths]
    return paths, dict(baseline_sha256=checksums[0], candidate_sha256=checksums[1],
                       byte_identical=(checksums[0] == checksums[1]))


def read_states(path, nodes):
    width = 1 + 4 * len(nodes)
    rows, trailing = divmod(path.stat().st_size, 8 * width)
    if trailing or rows == 0:
        raise ValueError(f"Invalid native observer extent: {path}")
    return np.memmap(path, dtype="<f8", mode="r", shape=(rows, width))


def read_force(path):
    with path.open("rb") as stream:
        magic, nodes, dofs, rows = HEADER.unpack(stream.read(HEADER.size))
        if (magic, nodes, dofs) != (b"W01APP2\0", C64R1.total_nodes, C64R1.force_dofs) or rows <= 0:
            raise ValueError(f"Invalid C64R1 applied-force header: {path}")
        metadata = stream.read(dofs * DOF.size)
        start = stream.tell()
    record = np.dtype([("cycle", "<i4"), ("clock", "<f8", 3), ("force", "<f8", dofs)])
    if path.stat().st_size != start + rows * record.itemsize:
        raise ValueError(f"Invalid C64R1 applied-force extent: {path}")
    return np.memmap(path, dtype=record, mode="r", offset=start, shape=(rows,)), metadata


def compare_observers(baseline, candidate):
    paths, result = streams(baseline, candidate, "selected_states.bin")
    nodes = [read_json(folder / "geometry.json")["selected_nodes"] for folder in (baseline, candidate)]
    if nodes[0] != nodes[1]:
        raise ValueError("Native observers select different nodes")
    archived, trial = (read_states(path, nodes[0]) for path in paths)
    common = min(len(archived), len(trial))
    position = velocity = clock = 0.0
    if not result["byte_identical"]:
        for begin in range(0, common, ROWS_PER_CHUNK):
            end = min(begin + ROWS_PER_CHUNK, common)
            abs_diff = np.abs(archived[begin:end] - trial[begin:end])
            state = abs_diff[:, 1:].reshape((-1, len(nodes[0]), 4))
            clock = max(clock, float(abs_diff[:, 0].max()))
            position = max(position, float(state[:, :, :2].max()))
            velocity = max(velocity, float(state[:, :, 2:].max()))
    return dict(result, baseline_frames=len(archived), candidate_frames=len(trial), matched_frames=common,
                maximum_clock_delta_s=clock, maximum_xy_component_delta_m=position,
                maximum_velocity_component_delta_m_s=velocity)


def compare_force(baseline, candidate):
    paths, result = streams(baseline, candidate, "w01_native_applied.bin")
    (archived, old_dofs), (trial, new_dofs) = (read_force(path) for path in paths)
    if old_dofs != new_dofs:
        raise ValueError("Applied-force native DOF mapping differs")
    common = min(len(archived), len(trial))
    max_force = max_clock = 0.0
    if not result["byte_identical"]:
        for begin in range(0, common, ROWS_PER_CHUNK):
            end = min(begin + ROWS_PER_CHUNK, common)
            left, right = archived[begin:end], trial[begin:end]
            np.testing.assert_array_equal(left["cycle"], right["cycle"])
            max_clock = max(max_clock, float(np.abs(left["clock"] - right["clock"]).max()))
            max_force = max(max_force, float(np.abs(left["force"] - right["force"]).max()))
    return dict(result, baseline_cells=len(archived), candidate_cells=len(trial), matched_cells=common,
                maximum_clock_delta_s=max_clock, maximum_force_component_delta_n=max_force)


def input_pair(baseline, candidate, target):
    old, new = (read_json(folder / "status.json") for folder in (baseline, candidate))
    for receipt in (old, new):
        if (receipt["mesh"] != C64R1.name or receipt["dimensions"] != C64R1.dimensions
                or receipt["planned_end_s"] != .09 or receipt["native_step_s"] != GP_STEP
                or receipt["fine_target_staged"] is not False or receipt["affine_model"]["update_s"] != AFFINE_S
                or receipt["native_force_audit"]["nominal_source"] != "gp_prediction"
                or receipt["native_force_audit"]["state_feedback_model"] is not True
                or receipt["affine_model"]["records"] != 90000 or receipt["nominal_model"]["bins"] != 45000):
            raise ValueError("The native case is not the frozen 90 ms C64R1 reference-PD protocol")
    for field in ("speed_m_s", "planned_cells"):
        if old[field] != new[field]:
            raise ValueError(f"Paired native {field} differs")
    for gain in ("beta_q_s_inv2", "beta_v_s_inv"):
        if old["affine_model"][gain] != new["affine_model"][gain]:
            raise ValueError("Paired PD gains differ")
    if old["engine"]["sha256"] != new["engine"]["sha256"] or any(
            old_entry["sha256"] != new["source_files"][name]["sha256"]
            for name, old_entry in old["source_files"].items()):
        raise ValueError("Paired native engine, restart or source deck differs")
    target_receipt = read_json(target.with_name("receipt.json"))
    if (target_receipt["purpose"] != "heldout_offline_scoring_only"
            or target_receipt["independent_audit"]["passed"] is not True
            or target_receipt["target_sha256"] != replay.sha256(target)):
        raise ValueError("Held-out F2 scoring target differs from the audited export")
    return old, new, target_receipt["target_sha256"]


def compare(baseline, candidate, target, target_root, source, lane=LANE):
    if lane not in LANES or baseline.name != lane or candidate.name != lane:
        raise ValueError("Compare the same C64R1 affine lane in two native run directories")
    old, new, target_sha256 = input_pair(baseline, candidate, target)
    observer = compare_observers(baseline, candidate)
    force = compare_force(baseline, candidate)
    _, contact = streams(baseline, candidate, "otto_gpts_history.csv")
    contact.update(baseline=contact_summary(baseline), candidate=contact_summary(candidate))
    old_result = read_json(baseline.parent / "score.json")
    if Path(old_result["target"]).resolve() != target.resolve():
        raise ValueError("The archived motion score used a different fine target")
    archived = old_result["lanes"][lane]
    trial = score(C64R1.name, source, target_root, target, candidate.parent, (lane,))["lanes"][lane]
    motion_equal = (archived["windows"] == trial["windows"]
                    and archived["matched_frames"] == trial["matched_frames"])
    return {
        "schema": "w01-c64r1-compact-native-equivalence-v1", "speed_m_s": new["speed_m_s"], "lane": lane,
        "native_step_s": GP_STEP, "nominal_bin_s": BIN_S, "feedback_update_s": AFFINE_S,
        "baseline_path": str(baseline), "candidate_path": str(candidate),
        "fine_target_sha256_scoring_only": target_sha256, "engine_sha256": new["engine"]["sha256"],
        "baseline_nominal_sha256": old["nominal_model"]["sha256"],
        "candidate_nominal_sha256": new["nominal_model"]["sha256"],
        "baseline_reference_sha256": old["affine_model"]["sha256"],
        "candidate_reference_sha256": new["affine_model"]["sha256"],
        "baseline_motion": {"frames": archived["matched_frames"], "windows": archived["windows"],
                            "completed_90ms": archived["completed_90ms"]},
        "candidate_motion": {"frames": trial["matched_frames"], "windows": trial["windows"],
                             "completed_90ms": trial["completed_90ms"]},
        "observer": observer, "applied_force": force, "contact": contact,
        "motion_scores_identical": motion_equal,
        "native_byte_parity_passed": (trial["completed_90ms"] and archived["completed_90ms"] and motion_equal
                                     and all(item["byte_identical"] for item in (observer, force, contact))),
    }


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate", "target", "target-root", "source"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--lane", choices=LANES, default=LANE)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = compare(args.baseline, args.candidate, args.target, args.target_root, args.source, args.lane)
    text = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if args.output is None:
        print(text, end="")
    else:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(text)
    return 0 if result["native_byte_parity_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
