"""Score a frozen W01 direct combined-force rollout against the original holdouts."""

from argparse import ArgumentParser
import csv
import json
import os
from pathlib import Path

import numpy as np

from run_gp_reference_baseline import FEEDBACK_STEPS, NOMINAL_INTERVAL, STEP, read_json, score_observers
import run_reference_feedback as replay
from run_w01_autonomous_gp import CELLS, END_S


CASES = {"speed_1p925": 1.925, "speed_1p975": 1.975}
HOLDOUT_ROOT = Path("F:/" if os.name == "nt" else "/mnt/f/") / (
    "Coarse-to-Fine/W01-C2F/multicase_speed_kernel_holdouts_01")
NOMINAL, PD, CANDIDATE = "nominal_gp", "nominal_gp_feedback", "composite_gp"
LANES = (NOMINAL, PD, CANDIDATE)
FINE = "fine_f2"
FINE_STEP = 2.5e-7
CONTACT_BIN = 1e-4
TIME_ATOL = 1e-12
FORCE_FIELDS = ("fx_slave_n", "fy_slave_n")
CONTACT_FIELDS = ("cycle", "time_s", "dt_s", "penetration_m", *FORCE_FIELDS)


def artifact(path):
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": replay.sha256(path)}


def verify_reference(holdout_root, case):
    folder = holdout_root / case
    status_path = folder / "status.json"
    status = read_json(status_path)
    config = status["config"]
    if (status["phase"] != "complete" or config["role"] != "heldout" or config["case_id"] != case
            or config["speed_mps"] != CASES[case] or config["native_dt_s"] != FINE_STEP):
        raise ValueError(f"Invalid independently solved holdout reference: {status_path}")
    scoring = folder / "scoring_halfstep_90ms"
    receipt_path = scoring / "receipt.json"
    receipt = read_json(receipt_path)
    frozen = status["stages"]
    independent = receipt["independent_audit"]
    target = artifact(scoring / "target.bin")
    if (receipt != frozen["heldout_scoring_clock"] or receipt["purpose"] != "heldout_offline_scoring_only"
            or (receipt["dt_s"], receipt["end_s"], receipt["native_cells"]) != (STEP, END_S, CELLS)
            or receipt["source_target_sha256"] != frozen["target_exact_constraints"]["sha256"]
            or not independent["passed"] or not all(independent["checks"].values())
            or target["sha256"] != receipt["target_sha256"] or target["sha256"] != independent["sha256"]
            or target["bytes"] != independent["bytes"]):
        raise ValueError(f"Scoring target or its physical-clock audit changed: {receipt_path}")
    fine_folder = folder / FINE
    fine_audit = artifact(fine_folder / "reference_audit.json")
    fine = read_json(fine_folder / "reference_audit.json")
    geometry = read_json(fine_folder / "geometry.json")
    if (geometry["level"] != "F2" or geometry["drive_speed_mps"] != CASES[case]
            or geometry["dt_cap_s"] != FINE_STEP or fine["level"] != "F2" or not fine["passed"]
            or not frozen["fine_audit"]["passed"] or fine_audit["sha256"] != frozen["fine_audit"]["sha256"]):
        raise ValueError(f"Native F2 reference or audit changed: {fine_folder}")
    return target, fine, {"case_status": artifact(status_path), "scoring_receipt": artifact(receipt_path),
                          "fine_reference_audit": fine_audit}


def verify_rollouts(output, holdout_root, case):
    archived = holdout_root / f"{case}_rollout"
    candidate = output / case / "rollout"
    parents = {NOMINAL: archived, PD: archived, CANDIDATE: candidate}
    folders = {lane: directory / lane for lane, directory in parents.items()}
    model_dir = output / case / "models"
    fit_path = model_dir / "fit_receipt.json"
    fit = artifact(fit_path)
    fit_config = read_json(fit_path)
    original = read_json(archived / "status.json")
    new = read_json(candidate / "status.json")
    models = {name: artifact(model_dir / filename) for name, filename in
              (("nominal", "w01_nominal_gp.bin"), ("feedback", "w01_gp_model.bin"))}
    if (new["candidate_name"] != CANDIDATE or new["fit_receipt_sha256"] != fit["sha256"]
            or fit_config["schema"] != "w01_composite_force_gp_v1"
            or fit_config["prediction_speed_m_s"] != CASES[case]
            or tuple(row["speed_m_s"] for row in fit_config["training"]) != (1.90, 2.00)
            or (fit_config["native_step_s"], fit_config["nominal_bin_s"], fit_config["feedback_update_s"],
                fit_config["end_s"], fit_config["native_cells"]) != (STEP, NOMINAL_INTERVAL, STEP*FEEDBACK_STEPS, END_S, CELLS)
            or any(model["sha256"] != fit_config["models"][name]["sha256"]
                   or model["bytes"] != fit_config["models"][name]["size_bytes"]
                   or model["sha256"] != new[f"{name}_model"]["sha256"] for name, model in models.items())
            or models["nominal"]["sha256"] != original["nominal_model"]["sha256"]
            or new["engine"]["sha256"] != original["engine"]["sha256"]
            or new["pulse"] != original["pulse"] or new["pulse"]["dv_m_s"] != 0.):
        raise ValueError(f"New rollout is not bound to its frozen composite GP and perturbation protocol: {candidate}")
    for status in (original, new):
        if (status["phase"], status["native_step_s"], status["planned_cycles"], status["heldout_speed_m_s"]) != (
                "processes_exited", STEP, CELLS, CASES[case]):
            raise ValueError("Need completed launcher receipts on the same W01 holdout clock")

    source = holdout_root / case / "coarse_raw"
    restart_file = "CONTACT_0000_0001.rst"
    restart = artifact(source / restart_file)
    status_by_lane = {NOMINAL: original, PD: original, CANDIDATE: new}
    lanes = {}
    for lane, folder in folders.items():
        status = status_by_lane[lane]
        run = read_json(folder / "status.json")
        controls = read_json(folder / "geometry.json")
        cadence = (folder / "w01_force_cadence.cfg").read_text(encoding="ascii").split()
        nominal_hash = status["nominal_model"]["sha256"]
        feedback_hash = status["feedback_model"]["sha256"] if lane != NOMINAL else None
        if (run != status["runs"][lane] or run["phase"] != "exited" or run["origin"] != status["coarse_source"]
                or run["nominal_model_sha256"] != nominal_hash or run["feedback_model_sha256"] != feedback_hash
                or run["true_force_or_f2_target_staged"] is not False or run["target_sha256"] is not None
                or run["nominal_force_sha256"] is not None or run["native_model_mode_audited"] is not True
                or replay.sha256(folder / restart_file) != restart["sha256"]
                or (controls["drive_speed_mps"], controls["level"], controls["dt_cap_s"], controls["end_s"])
                != (CASES[case], "C64R2", STEP, END_S) or cadence != ["hold", str(FEEDBACK_STEPS), str(CELLS)]):
            raise ValueError(f"Unmatched or unverified rollout inputs: {folder}")
        force_audit_path = folder / "w01_native_force_audit.json"
        audit = read_json(force_audit_path)
        if (audit["table_cells"] != CELLS or audit["applied_cells"] != run["applied_force_cells"]
                or audit["nominal_source"] != "gp_prediction" or audit["state_feedback_model"] is not (lane != NOMINAL)
                or not audit["mapping_and_mass_checked"] or not audit["all_native_components_checked"]):
            raise ValueError(f"Native application audit failed: {force_audit_path}")
        lanes[lane] = dict(status=run, force_audit=audit, artifacts={
            "status": artifact(folder / "status.json"), "geometry": artifact(folder / "geometry.json"),
            "states": artifact(folder / "selected_states.bin"), "force_audit": artifact(force_audit_path)})
    return folders, lanes, {"fit_receipt": fit, "candidate_models": models,
                            "candidate_rollout": artifact(candidate / "status.json"),
                            "archived_rollout": artifact(archived / "status.json"), "coarse_restart": restart}


def contact_history(folder, step):
    path = folder / "otto_gpts_history.csv"
    with path.open(encoding="ascii", newline="") as stream:
        header = next(csv.reader(stream))
        data = np.loadtxt(stream, delimiter=",", usecols=[header.index(field) for field in CONTACT_FIELDS], ndmin=2)
    cycle, time_s, dt, depth, fx, fy = data.T
    if (len(time_s) < 2 or not np.isfinite(data).all() or not np.array_equal(cycle, np.arange(len(cycle)))
            or not np.allclose(dt, step, rtol=0., atol=1e-14)
            or not np.allclose(time_s, cycle*step, rtol=0., atol=3e-12) or not np.all(np.diff(time_s) > 0)):
        raise ValueError(f"Native wheel contact history does not follow the expected integration clock: {path}")
    force = np.column_stack((fx, fy))
    cumulative = np.vstack((np.zeros(2), np.cumsum(.5*np.diff(time_s)[:, None]*(force[1:]+force[:-1]), axis=0)))
    peak = int(np.argmax(depth))
    summary = dict(first_time_s=float(time_s[0]), last_time_s=float(time_s[-1]), rows=len(time_s),
                   peak_penetration_m=float(depth[peak]), peak_time_s=float(time_s[peak]), history=artifact(path))
    guard_path = folder / "contact_failure.csv"
    if guard_path.is_file():
        with guard_path.open(encoding="ascii", newline="") as stream:
            record = next(csv.DictReader(stream))
        summary.update(guard_event=dict(cycle=int(record["cycle"]), time_s=float(record["time_s"]),
                                        depth_m=float(record["depth_m"]), limit_m=float(record["guard_m"])),
                       guard_receipt=artifact(guard_path))
    else:
        summary["guard_event"] = None
    return time_s, force, cumulative, depth, summary


def binned_contact(history, edges):
    time_s, force, cumulative, _, _ = history
    # Integrate linearly interpolated force to each common physical-time edge.
    left = np.clip(np.searchsorted(time_s, edges, side="right")-1, 0, len(time_s)-2)
    width = (edges-time_s[left])[:, None]
    slope = (force[left+1]-force[left])/np.diff(time_s)[left, None]
    impulse = cumulative[left] + width*(force[left] + .5*width*slope)
    return np.diff(impulse, axis=0)


def contact_window(histories, names, start, stop):
    all_names = (*names, FINE)
    last = min(stop, *(histories[name][0][-1] for name in all_names))
    edges = np.arange(round(start/CONTACT_BIN), int(np.floor((last+TIME_ATOL)/CONTACT_BIN))+1)*CONTACT_BIN
    if len(edges) < 2:
        return None
    impulses = {name: binned_contact(histories[name], edges) for name in all_names}
    reference = impulses[FINE]/CONTACT_BIN
    scores = {}
    for name, impulse in impulses.items():
        average = impulse/CONTACT_BIN
        change = average-reference
        t, raw, _, depth, _ = histories[name]
        take = (t >= edges[0]-TIME_ATOL) & (t <= edges[-1]+TIME_ATOL)
        scores[name] = dict(
            signed_impulse_xy_N_s=impulse.sum(axis=0).tolist(),
            signed_impulse_error_xy_N_s=(impulse-impulses[FINE]).sum(axis=0).tolist(),
            binned_force_error_rms_xy_N=np.sqrt(np.mean(change**2, axis=0)).tolist(),
            binned_force_vector_error_rms_N=float(np.sqrt(np.mean(np.sum(change**2, axis=1)))),
            binned_force_peak_abs_xy_N=np.max(np.abs(average), axis=0).tolist(),
            raw_sample_peak_penetration_m=float(np.max(depth[take])),
            raw_sample_force_peak_abs_xy_N=np.max(np.abs(raw[take]), axis=0).tolist())
    return dict(window_s=[float(edges[0]), float(edges[-1])], bins=len(edges)-1, scores=scores)


def score(output, holdout_root, case):
    destination = output / case / "score.json"
    if destination.exists():
        raise FileExistsError(destination)
    # Finish checking native rollout/model provenance before opening scoring-only F2.
    folders, lanes, provenance = verify_rollouts(output, holdout_root, case)
    target, fine_audit, reference = verify_reference(holdout_root, case)
    pair = (PD, CANDIDATE)
    motion = {name: score_observers(output, names, target_path=Path(target["path"]), folders=folders,
                                    time_atol_s=TIME_ATOL, save=False)
              for name, names in (("all_three", LANES), ("composite_vs_reference_pd", pair))}

    fine_folder = holdout_root / case / FINE
    histories = {lane: contact_history(folder, STEP) for lane, folder in folders.items()}
    histories[FINE] = contact_history(fine_folder, FINE_STEP)
    fine = histories[FINE][-1]
    if fine["rows"] != fine_audit["native_rows"] or fine["last_time_s"] != fine_audit["last_native_time_s"]:
        raise ValueError(f"F2 contact stream differs from the archived native audit: {fine_folder}")
    for lane, detail in lanes.items():
        run = detail["status"]
        contact = histories[lane][-1]
        if contact["rows"] != run["applied_force_cells"] or abs(
                contact["last_time_s"]-detail["force_audit"]["last_time_s"]) > TIME_ATOL:
            raise ValueError(f"Contact and applied-force clocks disagree for {lane}")
        observed = motion["all_three"]["runs"][lane]["observed"]
        if observed is None or observed["frames"] != (run["applied_force_cells"]+FEEDBACK_STEPS-1)//FEEDBACK_STEPS:
            raise ValueError(f"Motion observer does not cover the applied-force prefix for {lane}")
        detail["contact"] = contact
        detail["completed_90ms"] = (run["returncode"] == 0 and run["normal_termination"]
                                     and run["completed_planned_force_cells"] and contact["guard_event"] is None
                                     and observed["frames"] == CELLS//FEEDBACK_STEPS)

    contact = dict(
        source="Native wheel-side GPTS resultant only, from fx_slave_n and fy_slave_n",
        integration="Piecewise-linear force integrated on the native clock into identical complete physical-time bins",
        bin_width_s=CONTACT_BIN, fine_history=fine,
        own_available={lane: contact_window(histories, (lane,), 0., END_S) for lane in LANES},
        all_three_common_prefix=contact_window(histories, LANES, 0., END_S),
        all_three_common_76_to_88_ms=contact_window(histories, LANES, .076, .088),
        composite_vs_reference_pd_common_prefix=contact_window(histories, pair, 0., END_S),
        composite_vs_reference_pd_common_76_to_88_ms=contact_window(histories, pair, .076, .088))
    result = dict(schema="w01-composite-force-gp-score-v1", case=case, heldout_speed_m_s=CASES[case],
                  planned_end_s=END_S, integration_step_s=STEP, nominal_bin_s=NOMINAL_INTERVAL,
                  observer_and_feedback_update_s=STEP*FEEDBACK_STEPS,
                  artifacts=dict(provenance, **reference, scoring_target=target), runs=lanes,
                  motion=motion, contact=contact)
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(destination, flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Experiment root containing the finished candidate lane")
    parser.add_argument("--holdout-root", type=Path, default=HOLDOUT_ROOT, help="Archive containing F2 and the two controls")
    parser.add_argument("--case", choices=tuple(CASES), required=True)
    args = parser.parse_args()
    score(args.output.resolve(), args.holdout_root.resolve(), args.case)


if __name__ == "__main__":
    main()
