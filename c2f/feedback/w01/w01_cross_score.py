"""Score the matched 1.95 m/s force-by-target ablation against offline F2."""

from run_gp_reference_baseline import FEEDBACK_STEPS, NOMINAL_INTERVAL, STEP, read_json, score_observers
import run_reference_feedback as replay
from run_w01_autonomous_gp import CELLS, END_S
from run_w01_speed_timestep import contact_summary
from run_w01_speed_transfer import TEST_SPEED


LANES = (
    "predicted_force_predicted_target",
    "oracle_force_predicted_target",
    "predicted_force_oracle_target",
    "oracle_force_oracle_target",
)
OBSERVER_S = FEEDBACK_STEPS * STEP
FRAMES = CELLS // FEEDBACK_STEPS
RMS_METRICS = ("position_rms_mm", "velocity_rms_m_s")


def audit_lanes(folders):
    states = {lane: read_json(folders[lane] / "status.json") for lane in LANES}
    initial = states[LANES[0]]
    for lane, state in states.items():
        if state["phase"] != "exited":
            raise ValueError(f"Cannot score an active rollout: {lane}")
        directory = folders[lane]
        geometry = read_json(directory / "geometry.json")
        cadence = (directory / "w01_force_cadence.cfg").read_text(encoding="ascii").split()
        if (state["origin"] != initial["origin"]
                or geometry["dt_cap_s"] != STEP or geometry["end_s"] != END_S
                or geometry["drive_speed_mps"] != TEST_SPEED
                or cadence != ["hold", str(FEEDBACK_STEPS), str(CELLS)]):
            raise ValueError(f"Different restart, integration step or feedback schedule: {lane}")
        if state["true_force_or_f2_target_staged"] is not (lane != LANES[0]):
            raise ValueError(f"Wrong held-out artifact scope: {lane}")

    for parameter, same_group, other_group in (
        ("nominal_model_sha256", (0, 2), (1, 3)),
        ("feedback_model_sha256", (0, 1), (2, 3)),
    ):
        values = [states[lane][parameter] for lane in LANES]
        if not (values[same_group[0]] == values[same_group[1]]
                and values[other_group[0]] == values[other_group[1]]
                and values[same_group[0]] != values[other_group[0]]
                and all(values)):
            raise ValueError(f"The force and target were not varied independently: {parameter}")
    return states


def effects(runs, window):
    comparisons = [runs[lane][window] for lane in LANES]
    if any(result is None for result in comparisons):
        return None
    frames = {(result["frames"], result["first_s"], result["last_s"]) for result in comparisons}
    if len(frames) != 1:
        raise ValueError(f"Ablation contrasts require the same scoring frames: {window}")
    count, first, last = frames.pop()
    deltas = {}
    for metric in RMS_METRICS:
        pp, op, po, oo = [result["metrics"][metric] for result in comparisons]
        deltas[metric] = {
            "oracle_force_given_predicted_target": op - pp,
            "oracle_target_given_predicted_force": po - pp,
            "oracle_force_given_oracle_target": oo - po,
            "oracle_target_given_oracle_force": oo - op,
            "both_oracles_relative_to_both_predictions": oo - pp,
            "interaction": oo - op - po + pp,
        }
    return {"frames": count, "first_s": first, "last_s": last, "error_deltas": deltas}


def score_cross(output, folders, target, *, save=True):
    """Use the archived F2 scoring target after all four solver processes exit."""
    if set(folders) != set(LANES):
        raise ValueError("The cross ablation requires exactly the four force/target combinations")
    states = audit_lanes(folders)
    receipt = read_json(target.with_name("receipt.json"))
    if (receipt["purpose"] != "heldout_offline_scoring_only" or receipt["dt_s"] != STEP
            or receipt["native_cells"] != CELLS or receipt["end_s"] != END_S
            or not receipt["independent_audit"]["passed"]
            or replay.sha256(target) != receipt["target_sha256"]):
        raise ValueError("Unexpected held-out 0.5-us F2 scoring target")

    result = score_observers(output, LANES, target_path=target, folders=folders, observer_stride=FEEDBACK_STEPS,
                             time_atol_s=1e-12, save=False)
    for lane, metrics in result["runs"].items():
        state = states[lane]
        observed_frames = (metrics["observed"] or {}).get("frames", 0)
        contact = contact_summary(folders[lane])
        guard = contact.get("guard_event")
        if guard is not None:
            contact["guard_time_s"] = float(guard["time_s"])
            contact["guard_depth_m"] = float(guard["depth_m"])
            contact["guard_limit_m"] = float(guard["guard_m"])
        complete = (state["normal_termination"] and state["completed_planned_force_cells"]
                    and state["applied_force_cells"] == CELLS and observed_frames == FRAMES
                    and state["native_model_mode_audited"] and guard is None)
        metrics.update({name: state[name] for name in (
            "returncode", "normal_termination", "completed_planned_force_cells", "applied_force_cells",
            "engine_wall_s", "native_model_mode_audited", "true_force_or_f2_target_staged",
            "nominal_model_sha256", "feedback_model_sha256",
        )})
        metrics.update(folder=str(folders[lane]), observed_frames=observed_frames,
                       applied_duration_s=state["applied_force_cells"] * STEP, completed_90ms=complete,
                       contact=contact)

    completed = all(run["completed_90ms"] for run in result["runs"].values())
    ablation = {window: effects(result["runs"], window)
                for window in ("matched_prefix", "matched_76_to_88_ms")}
    result.update(schema="w01-cross-score-v1", heldout_speed_m_s=TEST_SPEED, planned_duration_s=END_S,
                  integration_step_s=STEP, nominal_interval_s=NOMINAL_INTERVAL, observer_interval_s=OBSERVER_S,
                  feedback_update_s=OBSERVER_S, scoring_target_sha256=receipt["target_sha256"],
                  all_runs_completed_90ms=completed, ablation_effects=ablation,
                  ablation_sign="Oracle minus corresponding prediction. Negative changes reduce RMS error.")
    if save:
        replay.write_status(output / "cross_score.json", result)
    return result
