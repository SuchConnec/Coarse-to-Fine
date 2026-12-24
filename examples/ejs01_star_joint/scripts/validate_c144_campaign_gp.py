"""Replay and score frozen EJS01 C144 predictions on independent holdouts."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
from unittest.mock import patch

import numpy as np

import compare_star as compare
import drive_scale_labels as labels
from fit_c144_campaign_gp import mesh_signature
from gp_native_feedback_probe import feedback_cards
import gp_reference_feedback as feedback
import oracle_probe as probe
import run_star as run


LANES = ("direct", "reference")
STARTER = f"{run.CASE}_0000.rad"
ENGINE = f"{run.CASE}_0001.rad"
MODEL_RECEIPT = "receipt.json"
STATE_FILE = "validation_run.json"
SCHEMA = "ejs01-c144-holdout-rollout-v1"
COUNT = round(run.RUN_END/run.DT)+1
PERIOD = feedback.PERIOD
F3_STEP = run.DT/4
PRIMARY = ("rubber_displacement_m", "rubber_speed_m_s", "transmitted_torque_nm")
EVENTS = ("forward_flank_engagement_s", "reverse_flank_dominance_s", "output_rate_reversal_s")
EVENT_TOL_S = .000200001
REJECTED_PHASES = ("protected", "native_audit_failed")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, payload):
    staged = path.with_name(path.name+".tmp")
    staged.write_text(json.dumps(payload, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    staged.replace(path)


def model_source(coarse, scale):
    material = (run.ROOT/"material_nbr80.rad").read_text(encoding="ascii").strip()
    source = labels.source_model(coarse, scale, run.DT, 144, material)
    receipt = read(coarse/"receipt.json")
    if len(receipt["physical_checks"]) != 15:
        raise ValueError("Expected all fifteen EJS01 native raw C144 checks")
    for name in (STARTER, ENGINE, "mesh.npz"):
        if run.digest(coarse/name) != receipt["source_hashes"][name]:
            raise ValueError(f"Frozen raw C144 asset differs from its native receipt: {coarse/name}")
    rubber, _, axes = probe.dofs(source)
    if (len(rubber), len(axes), len(source["interior_nodes"])) != (216, 433, 72):
        raise ValueError("Wrong free rubber and hub-axis dimensions for the C144 prediction")
    if not np.array_equal(run.verify_insert(source), rubber):
        raise ValueError("Raw C144 rubber node order disagrees with the native connectivity")
    return source, labels.fingerprint(coarse/"receipt.json"), axes


def verify_prediction(folder, lane):
    receipt_path = folder/MODEL_RECEIPT
    payload = read(receipt_path)
    scale = payload["drive_scale"]
    training = payload["training_scales"]
    if (payload["schema"] != "ejs01-c144-gp-prediction-v1" or payload["grid"] != "C144"
            or payload["heldout_data_opened"] is not False
            or payload["holdout_coarse_opened"] is not False or not math.isfinite(scale) or not 0. < scale <= 1.
            or not training or any(math.isclose(s, scale, abs_tol=1e-12, rel_tol=0.) for s in training)
            or payload["native_dt_s"] != run.DT or payload["nominal_period_s"] != PERIOD*run.DT):
        raise ValueError("Prediction scope, heldout split, or native/nominal clocks are incompatible")
    files = ("nominal_2us.npy", "reference_feedback.npz")
    if lane == "direct":
        files += ("combined_intercept_2us.npy",)
    fingerprints = {name: labels.fingerprint(folder/name) for name in files}
    for name in files:
        if fingerprints[name]["sha256"] != payload["artifact_sha256"][name]:
            raise ValueError(f"Frozen prediction artifact changed: {folder/name}")
    return payload, dict(receipt=labels.fingerprint(receipt_path), artifacts=fingerprints)


def verify_columns(predicted, axes):
    ordered = [(entry["node_id"], entry["axis"], entry["unit"]) for entry in predicted["nominal_columns"]]
    expected = [(node+1, axis, "N m" if axis == "ZZ" else "N") for node, axis in axes]
    if ordered != expected:
        raise ValueError("Frozen prediction axes do not match EJS01 native X/Y/ZZ order")


def force_inputs(prediction, lane, model, coarse, smoke):
    end_cycles = round((feedback.SMOKE_END if smoke else run.RUN_END)/run.DT)
    knots = np.arange(0, end_cycles+1, PERIOD)
    width = len(probe.dofs(model)[2])
    expected = ((COUNT-1)//PERIOD+1, width)
    source = prediction/("combined_intercept_2us.npy" if lane == "direct" else "nominal_2us.npy")
    stored = np.load(source, allow_pickle=False, mmap_mode="r")
    if stored.shape != expected or stored.dtype.kind != "f":
        raise ValueError(f"Unexpected frozen phase/force layout in {source}")
    table = stored[:len(knots)].astype(float)
    pulse_first, pulse_last = (100, 110) if smoke else (0, 0)
    with np.load(prediction/"reference_feedback.npz", allow_pickle=False) as data, patch.object(probe, "ORIGINAL", coarse):
        masses, beta, gains, declared_pulse = (data[key] for key in ("masses", "beta", "teacher_gains", "pulse"))
        geometric_mass, pulse, _ = feedback.mass_and_pulse(model)
        if (masses.shape != (width,) or declared_pulse.shape != (width,) or np.any(declared_pulse)
                or not np.array_equal(gains, feedback.GAINS) or not np.array_equal(beta, -feedback.GAINS)
                or not np.allclose(masses, geometric_mass, rtol=1e-10, atol=0.)):
            raise ValueError("Prediction does not carry the frozen PD gains, no-pulse and C144 mass/inertia binding")
        if lane == "reference":
            bias = data["bias"]
            if bias.shape != expected or bias.dtype.kind != "f":
                raise ValueError("Reference feedback bias must be on the physical 2-us force/moment clock")
            table += bias[:len(knots)]
    if not np.isfinite(table).all() or np.any(table[0]):
        raise ValueError("Frozen intercept must be finite and start with an unloaded zero row")
    if smoke:
        pulse[-1] = .05
        expanded = np.union1d(knots, (pulse_first-1, pulse_first, pulse_last-1, pulse_last))
        table = feedback.interpolate_steps(knots, table, expanded)
        table[(expanded >= pulse_first) & (expanded < pulse_last)] += pulse
        knots = expanded
    else:
        pulse = np.zeros_like(masses)
    config = dict(mode=lane, model=str(source), dt_s=run.DT, phase_table_spacing_s=PERIOD*run.DT,
                  feedback_period_s=run.DT, end_cycles=end_cycles, pulse_first=pulse_first,
                  pulse_last=pulse_last, fine_state_read_in_solver=False)
    return config, knots, table, masses[:, None]*beta, pulse


def tail(path):
    if not path.is_file():
        return ""
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size-64*1024))
        return stream.read().decode(errors="replace")


def native_rejection(folder, error):
    log = tail(folder/"engine.log") + tail(folder/f"{run.CASE}_0001.out")
    physical = ("penetration exceeds the verified penalty range", "negative volume", "negative jacobian",
                "time step too small", "time step is too small", "element is inverted")
    message = next((phrase for phrase in physical if phrase in log.lower()), None)
    if message is not None:
        return "protected", message
    audit = folder/"feedback_audit.json"
    native = folder/"receipt.json"
    if audit.is_file() and "independently integrated native loads failed" in str(error):
        detail = read(audit)
        kind = "protected" if detail["state_abscissa_max_fraction_of_calibrated_limit"] >= 1. else "native_audit_failed"
        return kind, str(error)
    if native.is_file() and read(native)["status"] == "audit_failed":
        return "native_audit_failed", str(error)
    return "failed", str(error)


def solve(coarse, prediction, folder, lane, *, smoke=False, timeout=3600.):
    if os.name != "nt":
        raise RuntimeError("Run native EJS01 Starter/Engine with Windows Python. The score stage is platform-independent.")
    if folder.exists():
        raise FileExistsError(folder)
    predicted, artifacts = verify_prediction(prediction, lane)
    scale = predicted["drive_scale"]
    model, coarse_receipt, axes = model_source(coarse, scale)
    verify_columns(predicted, axes)
    if mesh_signature(model) != predicted["mesh_signature_sha256"]:
        raise ValueError("Frozen prediction and raw C144 mesh signatures disagree")
    config, knots, table, gains, pulse = force_inputs(prediction, lane, model, coarse, smoke)
    state = dict(schema=SCHEMA, phase="running", smoke=smoke, lane=lane, drive_scale=scale, grid="C144",
                 native_protocol=config, frozen_prediction=artifacts, coarse_receipt=coarse_receipt,
                 solver_source={Path(path).name: run.digest(Path(path)) for path in (
                     __file__, probe.__file__, feedback.__file__, feedback_cards.__code__.co_filename)},
                 native_completed_156ms=False)
    folder.mkdir(parents=True, exist_ok=False)
    output = folder/STATE_FILE
    native = folder/"native"
    write(output, state)
    try:
        with patch.object(probe, "ORIGINAL", coarse):
            timing = probe.solve(native, model, control="CLOAD", clock=knots*run.DT, values=table,
                                 end=config["end_cycles"]*run.DT, dense=True,
                                 additional_cards=feedback_cards(model, gains), timeout=timeout)
            state["timing"] = timing
            write(native/"run_config.json", config)
            write(native/"timing.json", timing)
            feedback.audit(native, model, config, timing, knots, table, gains, pulse, smoke)
        state.update(phase="smoke_verified" if smoke else "completed", native_completed_156ms=not smoke,
                     force_audit=labels.fingerprint(native/"feedback_audit.json"))
        if not smoke:
            receipt = read(native/"receipt.json")
            state["native_receipt"] = labels.fingerprint(native/"receipt.json")
            state["native_physical_checks"] = receipt["physical_checks"]
    except Exception as error:
        phase, reason = native_rejection(native, error)
        state.update(phase=phase, reason=reason, exception_type=type(error).__name__,
                     native_returncode=error.returncode if isinstance(error, subprocess.CalledProcessError) else None)
        for name, key in (("feedback_audit.json", "force_audit"), ("receipt.json", "native_receipt")):
            if (native/name).is_file():
                state[key] = labels.fingerprint(native/name)
        if (native/"receipt.json").is_file():
            state["native_physical_checks"] = read(native/"receipt.json")["physical_checks"]
        write(output, state)
        if phase == "failed":
            raise
        print(f"{scale:g}: {phase}. {reason}", flush=True)
        return state
    write(output, state)
    print(f"{scale:g}: {state['phase']} ({output})", flush=True)
    return state


def score(coarse, fine, prediction, folder, lane):
    destination = folder/"comparison.json"
    if destination.exists():
        raise FileExistsError(destination)
    state = read(folder/STATE_FILE)
    pred, artifacts = verify_prediction(prediction, lane)
    scale = pred["drive_scale"]
    if (state["schema"] != SCHEMA or state["smoke"] or state["lane"] != lane or state["drive_scale"] != scale
            or state["phase"] not in ("completed", *REJECTED_PHASES)
            or state["coarse_receipt"]["sha256"] != run.digest(coarse/"receipt.json")
            or state["frozen_prediction"]["receipt"]["sha256"] != artifacts["receipt"]["sha256"]):
        raise ValueError("Score requires the same frozen prediction, raw C144, and recorded full solve attempt")
    material = (run.ROOT/"material_nbr80.rad").read_text(encoding="ascii").strip()
    labels.source_model(fine, scale, F3_STEP, 11520, material)
    raw, reference = (compare.read_run(path) for path in (coarse, fine))
    corrected = None
    if state["native_completed_156ms"]:
        native = folder/"native"
        for name, key in (("receipt.json", "native_receipt"), ("feedback_audit.json", "force_audit")):
            if state[key]["sha256"] != run.digest(native/name):
                raise ValueError(f"Native validation changed before scoring: {native/name}")
        corrected = compare.read_run(native, verify_starter=False)
        for name in ("coords_m", "elements", "interior_nodes", "contact_hub", "contact_side"):
            if not np.array_equal(raw[name], corrected[name]):
                raise ValueError(f"Raw and corrected runs disagree on the frozen C144 {name}")

    coarse_ids, fine_ids, interior, weights, mapping_error = compare.match_nodes(raw, reference)
    if (len(coarse_ids), int(interior.sum())) != (216, 72):
        raise ValueError("Expected the fixed C144/F3 material mapping")
    threshold = compare.CONTACT_THRESHOLD_FRACTION*float(np.abs(reference["transmitted_torque_nm"]).max())
    if threshold <= 0.:
        raise ValueError("F3 stage reference has no measurable transmitted torque")
    rest = raw["coords_m"][coarse_ids]

    def channels(values, ids):
        command = compare.summarize((raw["time_s"], raw["command_rad"]),
                                    (values["time_s"], values["command_rad"]), 0., run.SCORE_END)
        if (command["max_absolute_error"] > 1e-5 or not np.array_equal(values["phase_time_s"], raw["phase_time_s"])):
            raise ValueError("Only the held-out identical prescribed command is scoreable")
        motion = compare.deforming_motion(values, ids, interior, rest, weights)
        motion.update(transmitted_torque_nm=(values["torque_time_s"], values["transmitted_torque_nm"]),
                      output_angle_rad=(values["time_s"], values["output_angle_rad"]),
                      output_omega_rad_s=(values["velocity_time_s"], values["output_omega_rad_s"]))
        positive, reverse, _, _ = compare.torque_channels(values)
        return motion, compare.events(values, positive, reverse, threshold)

    fine_motion, fine_events = channels(reference, fine_ids)
    raw_motion, raw_events = channels(raw, coarse_ids)
    swap = fine_events["reverse_flank_dominance_s"]
    if swap is None or fine_events["forward_flank_engagement_s"] is None:
        raise ValueError("F3 reference lacks the two sustained flank events needed for scoring")
    windows = dict(full=(0., run.SCORE_END), around_flank_swap=(swap-.005, swap+.010),
                   hold=(float(run.PHASES[-2]), run.SCORE_END))

    def errors(motion):
        return {name: {channel: compare.summarize(motion[channel], fine_motion[channel], *window)
                       for channel in (*PRIMARY, "output_angle_rad", "output_omega_rad_s")}
                for name, window in windows.items()}

    rms = dict(raw_c144=errors(raw_motion), corrected=None)
    events = dict(F3=fine_events, raw_c144=raw_events, corrected=None)
    improved, relative_change, event_error = {}, {}, {}
    accuracy = False
    if corrected is not None:
        corrected_motion, events["corrected"] = channels(corrected, coarse_ids)
        rms["corrected"] = errors(corrected_motion)
        for name in windows:
            before, after = rms["raw_c144"][name], rms["corrected"][name]
            improved[name] = {key: after[key]["absolute_rms"] < before[key]["absolute_rms"] for key in PRIMARY}
            relative_change[name] = {key: (100.*(after[key]["absolute_rms"]/before[key]["absolute_rms"]-1.)
                                           if before[key]["absolute_rms"] > 0. else None) for key in PRIMARY}
        event_error = {key: (events["corrected"][key]-fine_events[key]
                             if events["corrected"][key] is not None and fine_events[key] is not None else None)
                       for key in EVENTS}
        accuracy = (all(all(row.values()) for row in improved.values())
                    and all(event_error[key] is not None and abs(event_error[key]) <= EVENT_TOL_S for key in EVENTS[:2]))
    report = dict(schema="ejs01-c144-holdout-comparison-v1", drive_scale=scale, lane=lane, phase=state["phase"],
                  native_completed_156ms=state["native_completed_156ms"], accuracy_passed=accuracy,
                  accepted=state["native_completed_156ms"] and accuracy, failure_reason=state.get("reason"),
                  windows_s=windows, rms=rms, events=events, corrected_event_error_s=event_error,
                  improved=improved, corrected_relative_rms_change_percent=relative_change,
                  event_tolerance_s=EVENT_TOL_S, event_threshold_nm=threshold,
                  common_rubber_nodes=len(coarse_ids), common_interior_nodes=int(interior.sum()),
                  initial_match_max_distance_m=mapping_error, native_physical_checks=state.get("native_physical_checks"),
                  acceptance_scope="Native full completion and joint displacement, velocity and torque RMS improvement "
                                   "in every scored window, plus first flank engagement and flank swap within one 0.2-ms bin",
                  raw_c144_sha256=raw["sha256"], F3_stage_reference_sha256=reference["sha256"],
                  corrected_sha256=corrected["sha256"] if corrected is not None else None,
                  frozen_prediction_receipt_sha256=state["frozen_prediction"]["receipt"]["sha256"],
                  validation_run_sha256=run.digest(folder/STATE_FILE))
    with destination.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    print(destination, flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "score", "smoke"))
    parser.add_argument("--coarse", type=Path, required=True, help="Solved held-out raw C144 case")
    parser.add_argument("--prediction", type=Path, required=True, help="Frozen per-holdout prediction directory")
    parser.add_argument("--output", type=Path, required=True, help="New rollout directory or existing directory to score")
    parser.add_argument("--fine", type=Path, help="Independent F3 case, opened only by score")
    parser.add_argument("--lane", choices=LANES, default="direct")
    parser.add_argument("--timeout", type=float, default=3600., help="Timeout per native executable in seconds")
    args = parser.parse_args()
    coarse, prediction, folder = (path.resolve() for path in (args.coarse, args.prediction, args.output))
    if args.stage == "score":
        if args.fine is None:
            parser.error("score requires --fine")
        score(coarse, args.fine.resolve(), prediction, folder, args.lane)
    else:
        if args.fine is not None or not math.isfinite(args.timeout) or args.timeout <= 0.:
            parser.error("run/smoke accepts no F3 path and requires a positive timeout")
        solve(coarse, prediction, folder, args.lane, smoke=args.stage == "smoke", timeout=args.timeout)


if __name__ == "__main__":
    main()
