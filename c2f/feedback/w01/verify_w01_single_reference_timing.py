"""Recheck durable W01 timing receipts after all timed requests have finished."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def require(test, reason):
    if not test:
        raise ValueError(reason)


def verify_case(folder, r):
    speed = r["speed_m_s"]
    starter = folder/"starter"
    models = folder/"models"
    lane = folder/"native"/"explicit_reference"
    meta = read(starter/"geometry.json")
    native = read(lane/"status.json")
    fresh = read(starter/"fresh_starter.json")
    output = read(models/"fit_receipt.json")
    history = read(lane/"w01_history_summary.json")
    require(speed == fresh["speed_m_s"] == meta["drive_speed_mps"] == output["heldout_speed_m_s"] == native["speed_m_s"],
            "Request, Starter, GP export and Engine disagree on the submitted speed")
    deck = (starter/"CONTACT_0000.rad").read_text(encoding="ascii").splitlines()
    drive = [float(deck[deck.index(f"/IMPVEL/{k}") + 3].split()[1]) for k in (1, 2)]
    require(drive[0] == speed and math.isclose(drive[1], meta["prescribed_spin_rad_s"], rel_tol=1e-10),
            "The new Starter deck did not encode the submitted speed and spin")
    require(fresh["returncode"] == fresh["native_errors"] == 0 and not (starter/"exit_code.txt").exists(),
            "Missing successful fresh Starter or stale raw exit record")
    for name, fingerprint in fresh["source_sha256"].items():
        require(digest(starter/name) == fingerprint, f"Fresh Starter source changed: {name}")
    require(fresh["source_sha256"]["node_mapping.csv"] == digest(lane/"node_mapping.csv"),
            "Native live node mapping differs from the submitted template")
    require(set(output["members"]) == {"explicit_reference"} and speed not in output["training_speeds_m_s"],
            "Expected a held-out speed with one explicit export")
    require({p.name for p in models.glob("*.bin")} == {"w01_nominal_gp.bin","explicit_reference.bin"},
            "Unexpected deployment binary in this request")
    for name, entry in (("w01_nominal_gp.bin",output["nominal_model"]), ("explicit_reference.bin",output["members"]["explicit_reference"])):
        require(digest(models/name) == entry["sha256"], f"Deployment export changed: {name}")
    require(output["frozen_manifest_sha256"] == r["frozen_manifest_sha256"] and
            native["model_fit_receipt"]["sha256"] == digest(models/"fit_receipt.json"), "Frozen GP provenance mismatch")
    require(native["normal_termination"] and native["applied_force_cells"] == history["native_cycles"] == r["native_cells"]
            and native["ram_workdir"] and not native["fine_target_staged"] and not (lane/"w01_native_applied.bin").exists(),
            "Deployment policy or full-horizon check failed")
    dt = native["native_step_s"]
    cycles = np.arange(0,r["native_cells"],r["history_stride_native_cycles"])
    clock = np.asarray(cycles,dtype=np.float64) * dt
    values = np.fromfile(lane/"selected_states.bin",dtype="<f8").reshape((-1,1+4*len(meta["selected_nodes"])))
    require(len(values) == len(clock) == r["selected_state_records"] == history["history_rows"] and np.isfinite(values).all(),
            "State count or finite-value check failed")
    drift = float(np.max(np.abs(values[:,0] - clock)))
    require(drift < 1e-11, "State history clock mismatch")
    for path in (lane/"panel_history.csv", lane/"otto_gpts_history.csv"):
        with path.open(encoding="ascii",newline="") as stream:
            rows = list(csv.DictReader(stream))
        require(len(rows) == len(cycles) and all(int(row["cycle"]) == cycle and
                    abs(float(row["time_s"]) - time) < 1e-11 for row,cycle,time in zip(rows,cycles,clock)),
                f"Sparse output clock mismatch in {path.name}")
    with (lane/"w01_contact_events.csv").open(encoding="ascii",newline="") as stream:
        events = list(csv.DictReader(stream))
    require(sum(int(event["in_contact"]) for event in events) == history["contact_episodes"], "Contact event count mismatch")
    timeline = list(r["milestones_wall_s"].values())
    require(timeline == sorted(timeline) and timeline[0] == 0 and r["request_to_engine_exit_wall_s"] > r["engine_wall_s"],
            "Non-monotonic continuous timing or missing pre-Engine work")
    require(r["request_to_engine_exit_wall_s"] == r["milestones_wall_s"]["engine_finished"] and
            r["request_to_outputs_archived_wall_s"] == r["milestones_wall_s"]["all_outputs_archived"], "Endpoint mismatch")
    return dict(speed_m_s=speed, drive=drive, frames=len(clock), cycles=r["native_cells"], max_clock_drift_s=drift,
                fresh_starter_restart_sha256=fresh["source_sha256"]["CONTACT_0000_0001.rst"],
                model_fit_receipt_sha256=digest(models/"fit_receipt.json"), events=len(events), passed=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args=parser.parse_args()
    verified = []
    seen = set()
    for root in args.runs:
        batch = read(root/"summary.json")
        rows = batch["requests"]
        require(len({r["gp_worker_pid"] for r in rows}) == 1 and len({r["frozen_manifest_sha256"] for r in rows}) == 1,
                "Resident request must reuse the same process and frozen model")
        require([r["model_state"] for r in rows] == ["fresh_process_frozen_model_load"]+["already_resident"]*(len(rows)-1),
                "Unexpected cold/warm order")
        cases = []
        for r in rows:
            speed=r["speed_m_s"]
            require(speed not in seen and not r["previous_speed_predictions_reused"], "Duplicate or cached per-speed prediction")
            seen.add(speed)
            cases.append(verify_case(root/f"{r['request_index']:02d}_speed_{str(speed).replace('.','p')}", r))
        verified.append(dict(run=str(root),schema=batch["schema"],worker_pid=rows[0]["gp_worker_pid"],cases=cases))
    result=dict(schema="w01-single-reference-timing-audit-v1",batches=verified,passed=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    temp=args.output.with_suffix(".next")
    temp.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    temp.replace(args.output)
    print(f"Verified {len(seen)} full W01 requests")


if __name__ == "__main__":
    main()
