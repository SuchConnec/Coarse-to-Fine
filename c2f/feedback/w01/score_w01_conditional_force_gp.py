"""Score paired W01 conditional-GP motion against the archived held-out F2 projections."""

from argparse import ArgumentParser
import json
from math import isclose
from pathlib import Path

from run_gp_reference_baseline import FEEDBACK_STEPS, NOMINAL_INTERVAL, STEP, read_json, score_observers
import run_reference_feedback as replay
from run_w01_autonomous_gp import CELLS, END_S
from score_w01_composite_force_gp import CASES, HOLDOUT_ROOT, TIME_ATOL, artifact, verify_reference


OUTPUT = Path(__file__).resolve().parent / "runs" / "conditional_force_gp_20261125_r01"
LANES = ("direct_intercept", "explicit_reference")
OBSERVER_STEP = FEEDBACK_STEPS * STEP
FULL_FRAMES = CELLS // FEEDBACK_STEPS
IMPACT = (.076, .088)
IMPACT_FRAMES = round((IMPACT[1] - IMPACT[0]) / OBSERVER_STEP)


def check_rollouts(output, holdout_root, case):
    folder = output / case / "rollout"
    path = folder / "status.json"
    state = read_json(path)
    baseline = read_json(holdout_root / f"{case}_rollout" / "status.json")
    identity = ("processes_exited", CASES[case], STEP, CELLS)
    for receipt in (state, baseline):
        if tuple(receipt[key] for key in ("phase", "heldout_speed_m_s", "native_step_s", "planned_cycles")) != identity:
            raise ValueError(f"Rollout receipts do not share the completed launch protocol for {case}")
    if (state["nominal_model"]["sha256"] != baseline["nominal_model"]["sha256"]
            or state["pulse"] != baseline["pulse"] or state["pulse"]["dv_m_s"] != 0.
            or set(state["reference_lanes"]) != set(LANES) or set(state["runs"]) != set(LANES)):
        raise ValueError(f"Frozen carrier, perturbation protocol or paired model roster changed: {path}")

    restart = "CONTACT_0000_0001.rst"
    frozen_restart = artifact(holdout_root / case / "coarse_raw" / restart)
    folders = {name: folder / name for name in LANES}
    checked = {}
    affine_keys = ("frames", "update_s", "beta_position_s_inv2", "beta_velocity_s_inv")
    for lane, directory in folders.items():
        receipt_path = directory / "status.json"
        receipt = read_json(receipt_path)
        model = state["reference_lanes"][lane]
        geometry = read_json(directory / "geometry.json")
        cadence = (directory / "w01_force_cadence.cfg").read_text(encoding="ascii").split()
        if (receipt != state["runs"][lane] or receipt["phase"] != "exited"
                or receipt["origin"] != state["coarse_source"]
                or receipt["nominal_model_sha256"] != state["nominal_model"]["sha256"]
                or receipt["feedback_model_sha256"] != model["sha256"]
                or any(model[key] != baseline["feedback_model"][key] for key in affine_keys)
                or receipt["true_force_or_f2_target_staged"] is not False
                or receipt["target_sha256"] is not None or receipt["nominal_force_sha256"] is not None
                or replay.sha256(directory / restart) != frozen_restart["sha256"]
                or (geometry["drive_speed_mps"], geometry["level"], geometry["dt_cap_s"], geometry["end_s"])
                != (CASES[case], "C64R2", STEP, END_S) or cadence != ["hold", str(FEEDBACK_STEPS), str(CELLS)]):
            raise ValueError(f"Model, clock, or restart differs from the frozen pair protocol: {directory}")
        audit_path = directory / "w01_native_force_audit.json"
        applied = receipt["applied_force_cells"]
        if audit_path.is_file():
            audit = read_json(audit_path)
            if (audit["applied_cells"] != applied or audit["table_cells"] != CELLS
                    or audit["nominal_source"] != "gp_prediction" or audit["state_feedback_model"] is not True
                    or not audit["mapping_and_mass_checked"] or not audit["all_native_components_checked"]
                    or receipt["native_model_mode_audited"] is not True):
                raise ValueError(f"Native application audit is inconsistent: {audit_path}")
        elif applied or receipt["normal_termination"]:
            raise ValueError(f"Missing force audit for observed native cells: {audit_path}")

        observed_path = directory / "selected_states.bin"
        observed = artifact(observed_path) if observed_path.is_file() else None
        width = 8 * (1 + 4 * len(geometry["selected_nodes"]))
        if not 0 <= applied <= CELLS or (observed["bytes"] if observed else 0) != width * (
                (applied + FEEDBACK_STEPS - 1) // FEEDBACK_STEPS):
            raise ValueError(f"Observer files do not cover the audited native prefix: {directory}")
        checked[lane] = dict(status=receipt, affine_model={key: model[key] for key in (*affine_keys, "sha256")},
                             artifacts={"receipt": artifact(receipt_path), "motion_observer": observed,
                                        "applied_force_audit": artifact(audit_path) if audit_path.is_file() else None})

    return folders, checked, {"paired_rollout": artifact(path), "coarse_restart": frozen_restart,
                              "carrier_sha256": state["nominal_model"]["sha256"],
                              "engine_sha256": state["engine"]["sha256"]}


def rms_window(result):
    if result is None:
        return None
    return {key: result[key] for key in ("frames", "first_s", "last_s")} | {
        "position_rms_mm": result["metrics"]["position_rms_mm"],
        "velocity_rms_m_s": result["metrics"]["velocity_rms_m_s"],
    }


def score(output, holdout_root, case):
    destination = output / case / "score.json"
    if destination.exists():
        raise FileExistsError(destination)
    folders, lanes, provenance = check_rollouts(output, holdout_root, case)
    target, _, reference = verify_reference(holdout_root, case)
    observed = score_observers(output, LANES, target_path=Path(target["path"]), folders=folders,
                               time_atol_s=TIME_ATOL, save=False)
    for lane, detail in lanes.items():
        state = detail["status"]
        motion = observed["runs"][lane]
        full, impact = (rms_window(motion[key]) for key in ("observed", "matched_76_to_88_ms"))
        complete = (state["normal_termination"] and state["returncode"] == 0
                    and state["completed_planned_force_cells"] and state["applied_force_cells"] == CELLS
                    and full is not None and full["frames"] == FULL_FRAMES)
        full_impact = (impact is not None and impact["frames"] == IMPACT_FRAMES
                       and isclose(impact["first_s"], IMPACT[0], rel_tol=0., abs_tol=TIME_ATOL)
                       and isclose(impact["last_s"], IMPACT[1]-OBSERVER_STEP, rel_tol=0., abs_tol=TIME_ATOL))
        detail.update(completed_90ms=complete, full_0_to_90_ms=full if complete else None,
                      matched_76_to_88_ms=impact if full_impact else None,
                      common_valid_prefix=rms_window(motion["matched_prefix"]),
                      common_impact_overlap=impact)

    result = dict(schema="w01-conditional-force-gp-motion-score-v1", case=case, heldout_speed_m_s=CASES[case],
                  planned_end_s=END_S, integration_step_s=STEP, force_bin_s=NOMINAL_INTERVAL,
                  observer_and_feedback_update_s=OBSERVER_STEP, impact_window_s=IMPACT, impact_window_end="exclusive",
                  motion_scope=observed["scope"], common_valid_prefix_frames=observed["matched_frames"],
                  both_completed_90ms=all(detail["completed_90ms"] for detail in lanes.values()),
                  input_artifacts=dict(provenance, **reference, scoring_only_F2=target), lanes=lanes)
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(destination, flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT, help="Conditional GP experiment root")
    parser.add_argument("--holdout-root", type=Path, default=HOLDOUT_ROOT, help="Original W01 F2 holdout archive")
    parser.add_argument("--case", choices=tuple(CASES), required=True)
    args = parser.parse_args()
    score(args.output.resolve(), args.holdout_root.resolve(), args.case)


if __name__ == "__main__":
    main()
