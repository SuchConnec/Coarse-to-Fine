"""Bind byte-identical C64R1 solver packages to the frozen 33-donor replay cohort."""

from argparse import ArgumentParser
import json
import math
import os
from pathlib import Path, PureWindowsPath
import struct

from run_reference_feedback import sha256


LANES = ("explicit_reference", "direct_intercept")
DEVELOPMENT = {"speed_1p925", "speed_1p975"}
TEST = {"speed_1p865", "speed_1p875", "speed_1p915", "speed_1p985", "speed_2p025", "speed_2p035"}
FILES = {"nominal_model": "w01_nominal_gp.bin", **{lane: f"{lane}.bin" for lane in LANES}}
DIMENSIONS = {"total_nodes": 339, "wheel_axes": 128, "force_dofs": 129}
STEP, NOMINAL, FEEDBACK = 0.5e-6, 2e-6, 1e-6
PLANNED_CELLS, PLANNED_FRAMES = 180000, 90000
FORCE_HEADER = struct.Struct("<8siiq")
FORCE_DOF = struct.Struct("<iiiid")
AFFINE_HEADER = struct.Struct("<8siiqddd")
WINDOWS = ("full_0_90_ms", "obstacle_76_88_ms")
FIT_FIELDS = ("schema", "grid", "training_speeds_m_s", "heldout_speeds_m_s",
              "heldout_data_opened", "canonical_phase_speed_m_s", "phase_support_extent_s",
              "config", "features_per_row")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def local_path(value):
    if os.name == "nt" and value.startswith(("/mnt/d/", "/mnt/f/")):
        return Path(f"{value[5].upper()}:{value[6:]}")
    windows = PureWindowsPath(value)
    if os.name != "nt" and windows.drive.upper() in ("D:", "F:"):
        return Path("/mnt") / windows.drive[0].lower() / Path(*windows.parts[1:])
    return Path(value)


def artifact(path, *, digest=True):
    result = {"path": str(path.resolve()), "bytes": path.stat().st_size}
    if digest:
        result["sha256"] = sha256(path)
    return result


def model_entry(package, key):
    return package["nominal_model"] if key == "nominal_model" else package["members"][key]


def binary_header(path, key):
    with path.open("rb") as stream:
        if key == "nominal_model":
            fields = FORCE_HEADER.unpack(stream.read(FORCE_HEADER.size))
            if fields != (b"W01NGP1\0", 339, 129, 45000):
                raise ValueError(f"Invalid canonical 90 ms nominal model {path}")
            stream.seek(fields[2] * FORCE_DOF.size, os.SEEK_CUR)
            if struct.unpack("<d", stream.read(8))[0] != NOMINAL:
                raise ValueError(f"Unexpected nominal clock in {path}")
            return {"bins": fields[-1], "step_s": NOMINAL}
        magic, nodes, dofs, frames, step, beta_q, beta_v = AFFINE_HEADER.unpack(stream.read(AFFINE_HEADER.size))
    if ((magic, nodes, dofs, frames, step) != (b"W01GPA1\0", 339, 128, PLANNED_FRAMES, FEEDBACK)
            or path.stat().st_size != AFFINE_HEADER.size + frames * (1 + 3 * dofs) * 8
            or not (math.isfinite(beta_q) and math.isfinite(beta_v))):
        raise ValueError(f"Invalid canonical 90 ms {key} model {path}")
    return {"frames": frames, "step_s": step, "beta_q_s_inv2": beta_q, "beta_v_s_inv": beta_v}


def check_model_pair(old_root, compact_root, case, key, old_case, new_case):
    path = FILES[key]
    old_path, new_path = (root / case / "models" / path for root in (old_root, compact_root))
    archived, compact = artifact(old_path), artifact(new_path)
    old, new = (model_entry(row, key) for row in (old_case, new_case))
    if new_path.resolve() == old_path.resolve():
        raise ValueError(f"Compact and legacy model paths resolve to one file: {case}/{key}")
    header = binary_header(old_path, key)
    matches = (archived["bytes"] == compact["bytes"] == old["size_bytes"] == new["size_bytes"]
               and archived["sha256"] == compact["sha256"] == old["sha256"] == new["sha256"]
               and header == binary_header(new_path, key))
    return {"archived": archived, "compact": compact, "header": header, "byte_identical": matches}


def check_case_fit(root, case, expected, speed, training):
    path = root / case / "models" / "fit_receipt.json"
    bound = artifact(path)
    row = read_json(path)
    if (bound["sha256"] != expected["fit_receipt_sha256"]
            or row["schema"] != "w01_grid_conditional_force_case_v1" or row["grid"] != "C64R1"
            or row["dimensions"] != DIMENSIONS or row["heldout_speed_m_s"] != speed
            or row["training_speeds_m_s"] != training or row["end_s"] != .09
            or (row["native_step_s"], row["feedback_step_s"], row["nominal_bin_s"])
            != (STEP, FEEDBACK, NOMINAL)):
        raise ValueError(f"Native package receipt differs from the frozen case fit: {path}")
    for key in FILES:
        direct, fallback = model_entry(row, key), model_entry(expected, key)
        if any(direct[field] != fallback[field] for field in ("sha256", "size_bytes")):
            raise ValueError(f"Native package binary metadata differs for {case}/{key}: {path}")
    return bound


def read_observer_count(folder):
    geom = read_json(folder / "geometry.json")
    count, trailing = divmod((folder / "selected_states.bin").stat().st_size, 8 * (1 + 4 * len(geom["selected_nodes"])))
    if trailing or count == 0:
        raise ValueError(f"Invalid native observer extent: {folder}")
    return count


def read_applied_count(path):
    with path.open("rb") as stream:
        magic, nodes, dofs, count = FORCE_HEADER.unpack(stream.read(FORCE_HEADER.size))
    width = 28 + dofs * 8
    if ((magic, nodes, dofs) != (b"W01APP2\0", 339, 129) or not 0 < count <= PLANNED_CELLS
            or path.stat().st_size != FORCE_HEADER.size + dofs * FORCE_DOF.size + count * width):
        raise ValueError(f"Invalid native applied-force extent: {path}")
    return count


def check_baseline_lane(folder, lane, score, models, hash_streams):
    path = folder / "status.json"
    status = read_json(path)
    audit_path = folder / "w01_native_force_audit.json"
    audit = read_json(audit_path)
    if (status["schema"] != "w01-c64r1-replay-v1" or status["mesh"] != "C64R1"
            or status["dimensions"] != DIMENSIONS or status["native_step_s"] != STEP
            or status["planned_end_s"] != .09 or status["planned_cells"] != PLANNED_CELLS
            or status["fine_target_staged"] is not False
            or status["native_force_audit"] != audit
            or audit["nominal_source"] != "gp_prediction"
            or audit["state_feedback_model"] != (lane in LANES)
            or audit["mapping_and_mass_checked"] is not True
            or audit["all_native_components_checked"] is not True
            or audit["max_nonactive_change_n"] != 0.0
            or status["nominal_model"]["sha256"] != models["nominal_model"]["sha256"]
            or (lane in LANES and status["affine_model"]["sha256"] != models["members"][lane]["sha256"])):
        raise ValueError(f"Baseline lane input or native force audit mismatch: {folder}")

    files = {}
    for name in ("selected_states.bin", "w01_native_applied.bin", "otto_gpts_history.csv"):
        files[name] = artifact(folder / name, digest=hash_streams)
    observers, applied = read_observer_count(folder), read_applied_count(folder / "w01_native_applied.bin")
    if (observers != score["matched_frames"] or applied != status["applied_force_cells"]
            or applied != audit["applied_cells"]
            or int((folder / "exit_code.txt").read_text()) != status["returncode"]):
        raise ValueError(f"Canonical score, status and native byte lengths disagree at {folder}")
    guard_path = folder / "contact_failure.csv"
    complete = (status["phase"] == "exited" and status["returncode"] == 0 and status["normal_termination"]
                and status["completed_planned_force_cells"] and score["completed_90ms"]
                and observers == PLANNED_FRAMES and applied == PLANNED_CELLS and not guard_path.is_file()
                and all(score["windows"][key]["covers_requested_window"] for key in WINDOWS))
    if status["returncode"] == 88 and guard_path.is_file():
        outcome = "native_guard"
    else:
        outcome = "complete" if complete else "incomplete"
    result = {"native_status": artifact(path), "native_force_audit": artifact(audit_path),
              "native_engine": status["engine"], "native_input_sha256": status["source_files"],
              "model_fit_receipt_sha256": status["model_fit_receipt"]["sha256"],
              "frames": observers, "applied_cells": applied, "outcome": outcome,
              "returncode": status["returncode"], "completed_90ms": complete, "native_streams": files,
              "windows": score["windows"]}
    if guard_path.is_file():
        result["guard"] = artifact(guard_path)
    return result


def check_replays(paths, cases):
    seen = {}
    for path in paths:
        row = read_json(path)
        speed, lane = row["speed_m_s"], row["lane"]
        case = next((entry for entry in cases.values() if entry["speed_m_s"] == speed), None)
        if case is None or lane not in LANES or lane in seen:
            raise ValueError(f"Unknown or duplicate representative replay: {path}")
        nominal = case["models"]["nominal_model"]
        member = case["models"][lane]
        legacy = case["archived_runs"][lane]
        expected_engine = legacy["native_engine"]["sha256"]
        candidate = local_path(row["candidate_path"]).resolve()
        canonical = local_path(legacy["native_status"]["path"]).parent.resolve()
        native_receipt = candidate / "status.json"
        new = read_json(native_receipt)
        passed = (row["schema"] == "w01-c64r1-compact-native-equivalence-v1"
                  and row["native_byte_parity_passed"] is True and row["motion_scores_identical"] is True
                  and candidate != canonical and local_path(row["baseline_path"]).resolve() == canonical
                  and new["completed_planned_force_cells"] is True and new["fine_target_staged"] is False
                  and new["model_fit_receipt"]["sha256"] == case["compact_model_fit_receipt"]["sha256"]
                  and local_path(new["nominal_model"]["path"]).resolve() == Path(nominal["compact"]["path"])
                  and local_path(new["affine_model"]["path"]).resolve() == Path(member["compact"]["path"])
                  and row["engine_sha256"] == expected_engine
                  and row["fine_target_sha256_scoring_only"] == case["scoring_target"]["recorded_sha256"]
                  and row["baseline_nominal_sha256"] == nominal["archived"]["sha256"]
                  and row["candidate_nominal_sha256"] == nominal["compact"]["sha256"]
                  and row["baseline_reference_sha256"] == member["archived"]["sha256"]
                  and row["candidate_reference_sha256"] == member["compact"]["sha256"])
        seen[lane] = {"comparison": artifact(path), "native_status": artifact(native_receipt),
                      "speed_m_s": speed, "passed": passed}
    return seen


def verify(baseline_root, compact_models, replay_reports=(), *, hash_streams=False):
    old_models = baseline_root / "models"
    old_fit = old_models / "shared_fit.json"
    original = read_json(old_fit)
    samples = original["training_speeds_m_s"]
    expected_cases = DEVELOPMENT | TEST
    if (original["grid"] != "C64R1" or original["heldout_data_opened"] is not False
            or len(set(samples)) != 33 or set(samples) & set(original["heldout_speeds_m_s"])
            or set(original["cases"]) != expected_cases):
        raise ValueError("Expected the frozen 33-donor, eight-query C64R1 cohort")
    new = None
    if compact_models is not None:
        compact_fit = compact_models / "shared_fit.json"
        new = read_json(compact_fit)
        if (any(new[key] != original[key] for key in FIT_FIELDS)
                or new["gain_source"]["sha256"] != original["gain_source"]["sha256"]
                or set(new["cases"]) != expected_cases):
            raise ValueError("Compact fit does not match the complete frozen 33-donor GP setup")
    elif replay_reports:
        raise ValueError("Representative replay verification requires the compact fit")

    cases = {}
    for case in sorted(expected_cases):
        run_root = baseline_root / "rollouts" / case
        score_path = run_root / "score.json"
        score = read_json(score_path)
        model_info = original["cases"][case]
        runs = {lane: check_baseline_lane(run_root / lane, lane, score["lanes"][lane],
                                          model_info, hash_streams)
                for lane in (*LANES, "nominal_gp")}
        lane = read_json(run_root / LANES[0] / "status.json")
        speed = lane["speed_m_s"]
        canonical_id = "speed_" + f"{speed:.3f}".rstrip("0").replace(".", "p")
        if canonical_id != case or speed not in original["heldout_speeds_m_s"]:
            raise ValueError(f"Baseline speed label mismatch: {case}")
        if any(row["model_fit_receipt_sha256"] != model_info["fit_receipt_sha256"] for row in runs.values()):
            raise ValueError(f"Baseline replay did not use the frozen fit receipt: {case}")
        target = local_path(score["target"])
        target_receipt_path = target.with_name("receipt.json")
        target_receipt = read_json(target_receipt_path)
        if (target_receipt["purpose"] != "heldout_offline_scoring_only"
                or target_receipt["independent_audit"]["passed"] is not True
                or (target_receipt["dt_s"], target_receipt["end_s"], target_receipt["native_cells"])
                != (STEP, .09, PLANNED_CELLS)):
            raise ValueError(f"Expected the frozen offline F2 scoring clock for {case}")
        row = {"role": "development" if case in DEVELOPMENT else "heldout", "speed_m_s": speed,
               "archived_score": artifact(score_path),
               "scoring_target": {"path": str(target), "recorded_sha256": target_receipt["target_sha256"],
                                  "receipt": artifact(target_receipt_path)},
               "archived_runs": runs}
        if new is not None:
            row["archived_model_fit_receipt"] = check_case_fit(old_models, case, model_info, speed, samples)
            row["compact_model_fit_receipt"] = check_case_fit(compact_models, case, new["cases"][case], speed, samples)
            row["models"] = {key: check_model_pair(old_models, compact_models, case, key,
                                                     model_info, new["cases"][case]) for key in FILES}
        cases[case] = row
        print(f"{case}: checked", flush=True)

    complete = all(row["archived_runs"][lane]["completed_90ms"] for row in cases.values() for lane in LANES)
    parity = new is not None and all(entry["byte_identical"] for row in cases.values() for entry in row["models"].values())
    replay = check_replays(replay_reports, cases)
    replay_ok = (set(replay) == set(LANES) and all(row["passed"] for row in replay.values())
                 and len({row["speed_m_s"] for row in replay.values()}) == 1)
    return {"schema": "w01-compact-native-cohort-verification-v1", "baseline_shared_fit": artifact(old_fit),
            "compact_shared_fit": artifact(compact_fit) if new is not None else None,
            "training_speeds_m_s": samples, "archived_native_stream_hashes_recomputed": hash_streams,
            "archived_required_lane_count": len(cases) * len(LANES),
            "archived_required_lanes_completed": complete,
            "archived_incomplete_nominal_controls": [key for key, row in cases.items()
                                                      if not row["archived_runs"]["nominal_gp"]["completed_90ms"]],
            "compact_binary_parity_passed": parity, "representative_replays": replay,
            "both_representative_native_replays_passed": replay_ok,
            "full_compatibility_passed": complete and parity and replay_ok, "cases": cases}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--compact-models", type=Path)
    parser.add_argument("--representative-report", type=Path, action="append", default=[])
    parser.add_argument("--require-new-replays", action="store_true")
    parser.add_argument("--hash-native-streams", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.baseline_root, args.compact_models, args.representative_report,
                    hash_streams=args.hash_native_streams)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    if args.require_new_replays:
        return 0 if result["full_compatibility_passed"] else 1
    passed = result["archived_required_lanes_completed"] and (
        args.compact_models is None or result["compact_binary_parity_passed"])
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
