"""Fit the first 34 compact W01 donors and replay both models at 1.925 m/s."""

from datetime import datetime, timezone
import math
import os
from pathlib import Path
import subprocess
import time

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

from compact_w01_donor import compact_case_dir
from extended_speed_pipeline import SCORE_FILES, validate_lane
from fit_w01_grid_conditional_force_gp import PHASE_SPEED, fit, read_json, sha256, speed_case, write_status
from run_w01_speed_holdout_references import exclusive_case
from verify_w01_compact_native_cohort import local_path


HERE = Path(__file__).resolve().parent
ARCHIVE = Path("F:/Coarse-to-Fine/W01-C2F")
COMPACT = ARCHIVE / "c64r1_compact_training_v01"
OUTPUT = COMPACT / "validation/initial34"
SUMMARY = HERE / "runs/c64r1_compact_training_v01/validation/initial34/summary.json"
BASELINE = HERE / "runs/direct_intercept_speed_cohort_20261125_r02"
QUERY = 1.925
CASE = speed_case(QUERY)
OLD_PACKAGE = COMPACT / "validation/legacy33/models/shared_fit.json"
FIELDS = ("position_rms_um", "velocity_rms_m_s")


def status(phase, **fields):
    write_status(OUTPUT / "status.json", dict(phase=phase, updated_utc=datetime.now(timezone.utc).isoformat(),
                                              pid=os.getpid(), **fields))
    print(phase, flush=True)


def choose_cpu():
    # Each core has two sibling threads. Legacy33 reserves cores 1 and 2 (logical 3 and 5).
    def ticks():
        result = {}
        rows = subprocess.check_output(["wsl.exe", "-d", "Ubuntu", "--exec", "cat", "/proc/stat"])
        for line in rows.decode("ascii").splitlines():
            key, *fields = line.split()
            if key.startswith("cpu") and key[3:].isdigit():
                values = list(map(int, fields))
                result[int(key[3:])] = (sum(values[:8]), sum(values[3:5]))
        return result
    before = ticks()
    time.sleep(1)
    after = ticks()
    utilization = {c: 1-(idle-before[c][1])/max(1, total-before[c][0]) for c, (total, idle) in after.items()}
    candidates = {c: .5*(utilization[c]+utilization[c-1]) for c in (1, 7, 9, 11, 13, 15) if c in utilization}
    return dict(cpu=min(candidates, key=candidates.get), core_utilization=candidates, legacy33_reserved=[3,5])


def require_fit(frozen, speeds):
    if (frozen["training_speeds_m_s"] != speeds or frozen["heldout_speeds_m_s"] != [QUERY]
            or frozen["heldout_data_opened"] is not False or frozen["grid"] != "C64R1"
            or len(frozen["donors"]) != len(speeds)):
        raise ValueError("This fit does not match the frozen 34-donor development experiment")
    for donor in frozen["donors"]:
        marker = compact_case_dir(COMPACT, donor["speed_m_s"]) / "manifest.json"
        if Path(donor["compact_manifest"]).resolve() != marker.resolve() or donor["compact_manifest_sha256"] != sha256(marker):
            raise ValueError(f"Fitted donor disagrees with the frozen compact package: {marker}")
    case = frozen["cases"][CASE]
    for model in (case["nominal_model"], *case["members"].values()):
        if sha256(Path(model["path"])) != model["sha256"]:
            raise ValueError(f"Changed frozen model: {model['path']}")


def run():
    baseline = read_json(BASELINE / "models/shared_fit.json")
    seeds = baseline["training_speeds_m_s"]
    speeds = sorted([*seeds, 1.730])
    if (len(set(speeds)) != 34 or len(seeds) != 33 or QUERY not in baseline["heldout_speeds_m_s"]
            or QUERY in speeds or baseline["grid"] != "C64R1" or baseline["heldout_data_opened"] is not False):
        raise ValueError("Invalid legacy training and development split")
    status("waiting_for_legacy33_fit", required=str(OLD_PACKAGE), training_speeds_m_s=speeds, query_m_s=QUERY)
    while not OLD_PACKAGE.is_file():
        time.sleep(15)
    prior = read_json(OLD_PACKAGE)
    if any(prior[k] != baseline[k] for k in ("training_speeds_m_s", "heldout_speeds_m_s", "grid", "heldout_data_opened")):
        raise ValueError("Conflicting legacy33 compact model")
    for speed in speeds:
        if not (compact_case_dir(COMPACT, speed) / "manifest.json").is_file():
            raise ValueError(f"Missing compact training case {speed:g}")
    gains = Path(baseline["gain_source"]["path"])
    if sha256(gains) != baseline["gain_source"]["sha256"]:
        raise ValueError("Frozen PD slopes have changed")
    models = OUTPUT / "models"
    shared = models / "shared_fit.json"
    if not shared.is_file():
        if models.exists():
            models.rename(OUTPUT / f"interrupted_models_{time.time_ns()}")
        status("fitting", training_speeds_m_s=speeds, query_m_s=QUERY)
        fit(COMPACT, models, "C64R1", Path("."), speeds, [QUERY], PHASE_SPEED, .09, gains,
            streamed=True, cache_training_rows=True)
    frozen = read_json(shared)
    require_fit(frozen, speeds)
    # Open the development trajectories only after the new models have been frozen.
    old_score = read_json(BASELINE / "rollouts" / CASE / "score.json")
    old_run = read_json(BASELINE / "rollouts" / CASE / "explicit_reference/status.json")
    target = local_path(old_score["target"])
    target_receipt = read_json(target.with_name("receipt.json"))
    if (target_receipt["purpose"] != "heldout_offline_scoring_only" or not target_receipt["independent_audit"]["passed"]
            or target_receipt["native_cells"] != 180000 or target_receipt["dt_s"] != .5e-6
            or sha256(target) != target_receipt["target_sha256"]):
        raise ValueError("Development target failed the frozen 90 ms scoring protocol")
    paths = dict(coarse_r1=local_path(old_run["origin"]), projection_layout=target.parents[1] / "coarse_raw",
                 fine_f2=target.parents[1] / "fine_f2")
    digest = sha256(shared)
    (OUTPUT / "logs").mkdir(exist_ok=True)
    scope = dict(cases={CASE: dict(speed_m_s=QUERY)}, score_end_s=.09)
    results = {}
    for lane, score_file in SCORE_FILES.items():
        affinity = choose_cpu()
        status("validating", lane=lane, query_m_s=QUERY, affinity=affinity, frozen_fit_sha256=digest)
        result = validate_lane(scope, CASE, OUTPUT, models, digest, affinity["cpu"], lane, paths, target)
        state = read_json(Path(result["attempt"]) / lane / "status.json")
        metric = result["lanes"][lane]
        applied = state["applied_force_cells"]
        if (state["fine_target_staged"] is not False or state["model_fit_receipt"]["sha256"] != frozen["cases"][CASE]["fit_receipt_sha256"]
                or metric["completed_90ms"] != bool(state["normal_termination"] and applied == state["planned_cells"])
                or state["planned_cells"] != 180000):
            raise ValueError(f"Invalid native {lane} receipt")
        windows = {key: dict(current={f: v.get(f) for f in FIELDS},
            historical33={f: old_score["lanes"][lane]["windows"][key].get(f) for f in FIELDS},
            raw={f: result["raw_c64r1"]["windows"][key].get(f) for f in FIELDS},
            reduction_vs_raw_percent=result["rms_reduction_vs_raw_percent"][key])
            for key, v in metric["windows"].items()}
        results[lane] = dict(completed_90ms=metric["completed_90ms"], observed_frames=metric["matched_frames"],
            applied_cells=applied, native_returncode=state["returncode"], engine_wall_s=state["engine_wall_s"],
            windows=windows, score=str(OUTPUT / "rollouts" / CASE / score_file))
    completed = all(row["completed_90ms"] for row in results.values())
    metrics_complete = all(len(row["windows"]) == 2 and all(
        all(f in metric["reduction_vs_raw_percent"] and math.isfinite(metric["reduction_vs_raw_percent"][f])
            for f in FIELDS) for metric in row["windows"].values()) for row in results.values())
    report = dict(schema="w01-initial34-compact-development-v1", training_speeds_m_s=speeds,
        heldout_speeds_m_s=[QUERY], added_speed_m_s=1.730, development_speed_m_s=QUERY,
        passed=completed and metrics_complete, scoring_complete=metrics_complete,
        positive_reduction_all_lanes_fields_windows=metrics_complete and all(
            all(value > 0 for value in window["reduction_vs_raw_percent"].values())
            for row in results.values() for window in row["windows"].values()),
        horizon_s=.09, legacy33_models_sha256=sha256(OLD_PACKAGE), shared_fit=str(shared),
        shared_fit_sha256=digest, fit_predict_export_wall_s=frozen["fit_and_export_wall_s"],
        training_row_cache=frozen.get("training_row_cache"),
        scoring_target_sha256=target_receipt["target_sha256"], baseline_score=str(BASELINE / "rollouts" / CASE / "score.json"),
        raw_reference="Original C64R1 vs native F2, using the matching raw old-half-step clock.",
        lanes=results, both_completed_90ms=completed)
    write_status(OUTPUT / "validation_summary.json", report)
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    write_status(SUMMARY, report)
    status("complete" if report["passed"] else "incomplete_validation", summary=str(OUTPUT / "validation_summary.json"))


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with exclusive_case(OUTPUT / "validation.lock"):
        try:
            run()
        except Exception as err:
            status("failed", error=repr(err))
            raise
