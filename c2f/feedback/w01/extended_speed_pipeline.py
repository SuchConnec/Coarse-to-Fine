"""Resumable C64R1 label construction, frozen fit and independent speed validation."""

from pathlib import Path
import math
from subprocess import SubprocessError
from time import time_ns

from threadpoolctl import threadpool_limits

from fit_w01_grid_conditional_force_gp import BETA_RECEIPT, PHASE_SPEED, fit, speed_case
from fit_w01_speed_surrogates import ProgressClock, read_drive_curve
from prepare_w01_intercept_targets import build
from prepare_w01_speed_target import export_scoring_target
from run_reference_feedback import sha256, write_status
from run_w01_intercept_cohort import R1_ENGINE, absolute_path, link_artifact, raw_attempts
from run_w01_raw_campaign import R1_RAW_MESHES
from run_w01_intercept_stage1 import read_json, run
from score_w01_intercept_stage1 import score
from score_w01_radial_grid import OBSERVER_S, RAW_STEP_S, WINDOWS, lane_score, read_observer, summarize
from w01_radial_inverse import bin_labels, generate_labels, project


LANE = "explicit_reference"
SCORE_FILES = {LANE: "score.json", "direct_intercept": "direct_intercept_score.json"}


class ProjectionSkip(Exception):
    def __init__(self, evidence):
        self.evidence = evidence
        super().__init__(f"The audited W01 projection exceeded the capture guard: {evidence['receipt']}")


def saved_projection_skip(case, speed, horizon, sources):
    """Only a source-bound, physical depth rejection may skip a projection."""
    path = case / "projection_skip.json"
    if not path.is_file():
        return None
    record = read_json(path)
    evidence = record["evidence"]
    audit = case / "window_source_audit.json"
    window = read_json(audit)
    values = [evidence[k] for k in ("bound_m", "limit_m", "closure_m", "shared_velocity_error_m_s", "corner_lower_bound_m2")]
    if record["schema"] == "w01-r1-f2-projection-depth-skip-v1":
        sources_match = (record["clock_source"] == str(sources["coarse_r1"].resolve())
                         and record["projection_layout"] == str(sources["projection_layout"].resolve())
                         and record["projection_layout_sha256"] == sha256(sources["projection_layout"] / "layout.json"))
    elif record["schema"] == "w01-c64r2-projection-depth-skip-v1":
        # An archived legacy decision remains tied to the original accepted R2 attempt.
        deck = case / "coarse_r2"
        status = read_json(deck / "raw_status.json")
        sources_match = (status["state"] == "complete" and
                         record["coarse_source"] == str(absolute_path(status["accepted_path"], deck)))
    else:
        sources_match = False
    if (not sources_match or record["speed_m_s"] != speed
            or record["label_end_s"] != horizon or record["fine_source"] != str(sources["fine_f2"].resolve())
            or not window["passed"] or window["speed_m_s"] != speed or window["label_horizon_s"] != horizon
            or sha256(audit) != evidence["source_audit_sha256"] or not all(map(math.isfinite, values))
            or not evidence["bound_m"] >= evidence["limit_m"] > 0. or evidence["corner_lower_bound_m2"] <= 0.
            or not 0. <= evidence["closure_m"] <= 1e-18 or not 0. <= evidence["shared_velocity_error_m_s"] <= 1e-8
            or evidence["native_frames"] < round(horizon / RAW_STEP_S)
            or len(evidence["projected_sha256"]) != 64 or evidence["projected_bytes"] <= 0):
        raise ValueError(f"Invalid saved projection rejection: {path}")
    return dict(reason="projected_capture_depth", receipt=str(path), receipt_sha256=sha256(path),
                depth_m=evidence["bound_m"], guard_m=evidence["limit_m"])


def archive_incomplete(path):
    """Retain unfinished output before retrying a writer that requires an empty path."""
    if path.exists():
        archive = path.parent / "interrupted"
        archive.mkdir(exist_ok=True)
        path.rename(archive / f"{path.name}_{time_ns()}")


def source_paths(data, manifest, name):
    from prepare_w01_intercept_targets import static_projection_layout

    source = raw_attempts(data, manifest, name, meshes=R1_RAW_MESHES)
    if source is None:
        raise RuntimeError(f"Raw inputs for {name} are not ready")
    reused = manifest.get("reused_raw_assets", {}).get(name, {})
    for asset in R1_RAW_MESHES:
        if asset in reused:
            source[asset] = absolute_path(reused[asset], data)
    entry = manifest["cases"][name]
    speed = entry["speed_m_s"]
    for asset, grid in (("fine_f2", "F2"), ("coarse_r1", "C64R1")):
        path = source[asset]
        geom = read_json(path / "geometry.json")
        if (geom["level"] != grid or geom["drive_speed_mps"] != speed
                or geom["dt_cap_s"] != RAW_STEP_S or (path / "exit_code.txt").read_text().strip() != "0"):
            raise ValueError(f"Unusable {grid} raw inputs for {name}: {path}")
        if asset in entry["decks"]:
            deck = absolute_path(entry["decks"][asset]["path"], data)
            state = read_json(deck / "raw_status.json")
            if (state["state"] != "complete" or not state["clock"]["normal_termination"]
                    or state["input_sha256"] != entry["decks"][asset]["sha256"]):
                raise ValueError(f"Raw run is not accepted for its manifest deck: {path}")
    if "coarse_r2" in reused:
        deck = absolute_path(reused["coarse_r2"], data)
    else:
        spec = entry["decks"]["coarse_r2"]
        deck = absolute_path(spec["path"], data)
        for file in ("geometry.json", "CONTACT_0000.rad", "otto_gpts.dat"):
            if sha256(deck / file) != spec["sha256"][file]:
                raise ValueError(f"Static projection input changed: {deck / file}")
    source["projection_layout"] = static_projection_layout(data / "cases" / name, deck)
    return source


def check_target(folder, active, horizon):
    receipt = read_json(folder / "target_audit.json")
    path = folder / "w01_target.bin"
    if (not receipt["passed"] or not all(receipt["checks"].values()) or receipt["active_dofs"] != active
            or abs(receipt["last_capture_tt_s"] - horizon) > RAW_STEP_S
            or path.stat().st_size != receipt["bytes"] or sha256(path) != receipt["sha256"]):
        raise ValueError(f"Invalid native target: {path}")
    return path, receipt


def exact_target(case, speed, horizon, sources, *, projected_name="target_projected_025"):
    from prepare_target_native_v02_buffered import ProjectionDepthExceeded
    previous_rejection = saved_projection_skip(case, speed, horizon, sources)
    if previous_rejection:
        raise ProjectionSkip(previous_rejection)
    exact = case / "target_r2_025"
    if not (exact / "target_audit.json").is_file():
        if (Path(projected_name).name != projected_name or projected_name in ("", ".", "..", exact.name)):
            raise ValueError("The projection scratch name must be a distinct case subdirectory")
        if projected_name != "target_projected_025" and (case / projected_name).exists():
            raise FileExistsError(case / projected_name)
        archive_incomplete(exact)
        if projected_name == "target_projected_025":
            archive_incomplete(case / projected_name)
        try:
            build(case, speed, label_end=horizon, coarse=sources["projection_layout"], fine=sources["fine_f2"],
                  native_r1=sources["coarse_r1"], projected_name=projected_name,
                  source_audit_path=case / "window_source_audit.json")
        except ProjectionDepthExceeded as exc:
            write_status(case / "projection_skip.json", dict(schema="w01-r1-f2-projection-depth-skip-v1",
                speed_m_s=speed, label_end_s=horizon, fine_source=str(sources["fine_f2"].resolve()),
                clock_source=str(sources["coarse_r1"].resolve()),
                projection_layout=str(sources["projection_layout"].resolve()),
                projection_layout_sha256=sha256(sources["projection_layout"] / "layout.json"), evidence=exc.evidence))
            raise ProjectionSkip(saved_projection_skip(case, speed, horizon, sources)) from exc
    path, audit = check_target(exact, 257, horizon)
    if "clock_and_boundary_source" in audit and (
            audit["clock_and_boundary_source"] != str(sources["coarse_r1"].resolve()) or
            audit["projection_layout_sha256"] != sha256(sources["projection_layout"] / "layout.json")):
        raise ValueError(f"Saved target was generated with different clock or projection inputs: {path}")
    return path, audit


def usable_labels(case, speed, horizon):
    """Check the chain of immutable file identities recorded by the native audits."""
    path = case / "force_bins_r1/labels.json"
    bins = read_json(path)
    averaged = bins["avg2us"]
    labels = read_json(case / "labels_r1/independent_audit.json")
    target = read_json(case / "target_r1_025/target_audit.json")
    if (not labels["passed"] or not all(labels["checks"].values()) or labels["grid"] != "C64R1"
            or not target["passed"] or not all(target["checks"].values())
            or labels["speed_m_s"] != speed or target["speed_m_s"] != speed
            or labels["active_dofs"] != 129 or averaged["active_dofs"] != 129
            or abs(averaged["coverage_end_s"] - horizon) > RAW_STEP_S
            or averaged["averaging_interval_s"] != 2e-6
            or averaged["target_sha256"] != labels["target"]["sha256"] or target["sha256"] != averaged["target_sha256"]
            or averaged["source_sha256"] != labels["labels"]["sha256"] or bins["native"]["sha256"] != averaged["source_sha256"]
            or sha256(case / "force_bins_r1/avg2us/interval_table.npz") != averaged["interval_table"]["sha256"]
            or sha256(case / "labels_r1/correction_native.bin") != averaged["source_sha256"]
            or sha256(case / "target_r1_025/w01_target.bin") != target["sha256"]):
        raise ValueError(f"Native label audit chain does not match {case}")
    return path


def capture_probe(case, r1, target, target_sha, logs, cpu):
    # A restarted Windows supervisor may leave its previous WSL process finishing.
    # Distinct native attempt directories keep its output separate from a new attempt.
    attempts = case / "probe_r1_attempts"
    attempts.mkdir(exist_ok=True)
    for folder in sorted(attempts.iterdir(), reverse=True):
        state_path = folder / "status.json"
        if state_path.is_file():
            state = read_json(state_path)
            if (state.get("phase") == "complete" and state.get("normal_termination")
                    and state["input_sha256"]["w01_target_native.bin"] == target_sha
                    and (folder / "w01_probe_capture.bin").is_file()):
                return folder
    attempt = str(time_ns())
    folder = attempts / attempt
    run(logs, f"{case.name}-probe-{attempt}", "run_w01_intercept_probe.py", "--source", r1,
        "--target", target, "--output", folder, "--cpu", cpu, wsl=True)
    if read_json(folder / "status.json")["phase"] != "complete":
        raise RuntimeError(f"Incomplete native probe: {folder}")
    return folder


def catalog_training_donor(data, manifest, name, *, publish=False):
    """Recover or publish the selected training donor without relying on reclaimed intermediates."""
    from compact_w01_donor import compact_case_dir, export_donor
    from w01_gp_training_common import refresh_common
    from extended_speed_validation import DEVELOPMENT_SPEEDS
    from stage_w01_extended_speed import attach_compact, refresh_compact_catalog
    root = manifest.get("compact_training_root")
    if root is None:
        return None
    entry = manifest["cases"][name]
    speed = entry["speed_m_s"]
    reserved = set(DEVELOPMENT_SPEEDS) | set(manifest["inherited_reserved_speeds_m_s"]) | set(manifest["expansion_test_speeds_m_s"])
    if (speed in reserved or speed not in manifest["candidate_training_speeds_m_s"]
            or entry["role"] != "train" or speed_case(speed) != name):
        raise ValueError(f"Cannot archive a development, test or unselected donor as expansion training: {name}")
    case = data / "cases" / name
    catalog = compact_case_dir(root, speed)
    if not catalog.exists():
        if not publish:
            if (case / "compact_r1").exists():
                raise ValueError(f"Published campaign donor lost its canonical compact archive: {catalog}")
            return None
        export_donor(data, root, speed)
    packed = read_json(catalog / "manifest.json")
    if (Path(packed["source_case"]).resolve() != case.resolve()
            or abs(packed["clock"]["last_capture_s"] - manifest["label_end_s"]) > RAW_STEP_S):
        raise ValueError(f"Compact donor does not belong to this training campaign and horizon: {catalog}")
    deck = entry["decks"]["coarse_r1"]["sha256"]
    expected = dict(geometry_sha256=deck["geometry.json"], deck_sha256=deck["CONTACT_0000.rad"])
    native = case / "force_bins_r1/labels.json"
    if native.is_file():
        receipt = read_json(native)["avg2us"]
        expected.update(target_sha256=receipt["target_sha256"], labels_sha256=receipt["source_sha256"],
                        bins_sha256=receipt["interval_table"]["sha256"])
    refresh_common(root, speed)
    path = attach_compact(case, root, speed, expected=expected, required_end=manifest["required_donor_end_s"][name])
    refresh_compact_catalog(root)
    return path


def label_case(data, manifest, name, logs, cpu):
    """Return a published compact donor receipt, or the bins receipt for legacy callers."""
    entry = manifest["cases"][name]
    speed, horizon = entry["speed_m_s"], manifest["label_end_s"]
    if entry["role"] != "train" or name != speed_case(speed):
        raise ValueError(f"Only a training case may enter inverse labels: {name}")
    completed = catalog_training_donor(data, manifest, name)
    if completed:
        return completed
    case = data / "cases" / name
    if (case / "force_bins_r1/labels.json").is_file():
        bins = usable_labels(case, speed, horizon)
        return catalog_training_donor(data, manifest, name, publish=True) or bins
    paths = source_paths(data, manifest, name)
    r1 = paths["coarse_r1"]
    link_artifact(r1 / "node_mapping.csv", case / "coarse_r1/node_mapping.csv")
    r1_folder, labels, bins = (case / s for s in ("target_r1_025", "labels_r1", "force_bins_r1"))
    if not (r1_folder / "target_audit.json").is_file():
        target, _ = exact_target(case, speed, horizon, paths)
        archive_incomplete(r1_folder)
        project(target, target.parent / "target_audit.json", paths["projection_layout"], r1, r1_folder, horizon)
    target, audit = check_target(r1_folder, 129, horizon)
    if not (labels / "independent_audit.json").is_file():
        logs.mkdir(parents=True, exist_ok=True)
        probe = capture_probe(case, r1, target, audit["sha256"], logs, cpu)
        archive_incomplete(labels)
        generate_labels(probe, target, labels, source_coarse=r1)
    archive_incomplete(bins)
    bin_labels(r1, labels / "correction_native.bin", bins)
    bins = usable_labels(case, speed, horizon)
    return catalog_training_donor(data, manifest, name, publish=True) or bins


def freeze_model(data, manifest, train_speeds, output):
    """Freeze all query-speed exports before the caller releases new held-out FEM runs."""
    from extended_speed_validation import make_plan

    training = sorted(map(float, train_speeds))
    tests = sorted(manifest["expansion_test_speeds_m_s"])
    seeds = set(manifest["inherited_training_speeds_m_s"])
    pool = set(manifest["candidate_training_speeds_m_s"])
    reserved = set(make_plan(manifest)["development_speeds_m_s"])
    if (not seeds <= set(training) <= seeds | pool or len(set(training)) != len(training)
            or reserved.intersection(training)
            or len(set(tests)) != len(tests) or set(training) & set(tests)
            or any(manifest["cases"][speed_case(s)]["role"] != "train" for s in training)
            or any(manifest["cases"][speed_case(s)]["role"] != "test" for s in tests)):
        raise ValueError("Final training and evaluation cases disagree with the expansion split")
    folder = output / "models"
    path = folder / "shared_fit.json"
    if not path.is_file():
        archive_incomplete(folder)
        with threadpool_limits(limits=1, user_api="blas"):
            fit(data, folder, "C64R1", Path("."), training, tests, PHASE_SPEED, .09, BETA_RECEIPT,
                streamed=True, cache_training_rows=True)
    return verify_frozen_exports(path, training, tests)


def verify_frozen_exports(path, training, tests):
    """Verify an existing expansion fit and every requested export before opening a scoring reference."""
    folder = path.parent
    model = read_json(path)
    if (model["schema"] != "w01_grid_shared_conditional_gp_v1" or model["grid"] != "C64R1"
            or model["training_speeds_m_s"] != training or model["heldout_speeds_m_s"] != tests
            or model["heldout_data_opened"] is not False):
        raise ValueError(f"Existing frozen model is not the requested training cohort: {path}")
    for speed in tests:
        name = speed_case(speed)
        receipt_path = folder / name / "models/fit_receipt.json"
        case = model["cases"][name]
        if sha256(receipt_path) != case["fit_receipt_sha256"]:
            raise ValueError(f"Frozen model export checksum differs for {name}")
        exports = {"w01_nominal_gp.bin": case["nominal_model"]}
        exports.update({lane + ".bin": case["members"][lane] for lane in SCORE_FILES})
        for file, expected in exports.items():
            if sha256(receipt_path.parent / file) != expected["sha256"]:
                raise ValueError(f"Frozen file changed: {receipt_path.parent / file}")
    return path


def scoring_target(data, manifest, name, sources, frozen_hash, *, projected_name="target_projected_025"):
    case = data / "cases" / name
    scoring = case / "scoring_halfstep_90ms"
    path = scoring / "target.bin"
    receipt_path = scoring / "receipt.json"
    if not receipt_path.is_file():
        archive_incomplete(scoring)
        if "coarse_r2" in manifest.get("reused_raw_assets", {}).get(name, {}):
            # The historical heldouts already have an independently audited 90 ms half-step target.
            source = absolute_path(manifest["reused_raw_assets"][name]["coarse_r2"], data).parent / "scoring_halfstep_90ms"
            receipt = read_json(source / "receipt.json")
            if receipt["target_sha256"] != sha256(source / "target.bin"):
                raise ValueError(f"External heldout target changed: {source}")
            link_artifact(source / "target.bin", path)
            receipt["reused_scoring_receipt"] = str(source / "receipt.json")
        else:
            speed = manifest["cases"][name]["speed_m_s"]
            target, audit = exact_target(case, speed, manifest["label_end_s"], sources, projected_name=projected_name)
            receipt = export_scoring_target(target, sources["projection_layout"], path, audit["sha256"])
        write_status(receipt_path, dict(receipt, frozen_fit_sha256=frozen_hash))
    receipt = read_json(receipt_path)
    audit = receipt["independent_audit"]
    if (receipt["frozen_fit_sha256"] != frozen_hash or receipt["purpose"] != "heldout_offline_scoring_only"
            or receipt["dt_s"] != .5e-6 or receipt["native_cells"] != 180000
            or not audit["passed"] or not all(audit["checks"].values())
            or sha256(path) != receipt["target_sha256"] or audit["sha256"] != receipt["target_sha256"]):
        raise ValueError(f"Invalid frozen-fit scoring target: {path}")
    return path


def obstacle_phase_coverage(r1, speed, horizon, frames):
    canonical = (.076, .088)
    clock = ProgressClock(*read_drive_curve(r1 / "CONTACT_0000.rad"))
    start, stop = map(float, clock.map(canonical, PHASE_SPEED, speed))
    return dict(canonical_speed_m_s=PHASE_SPEED, canonical_window_s=list(canonical),
                speed_m_s=speed, physical_window_s=[start, stop], planned_horizon_s=horizon,
                covered_by_planned_horizon=stop <= horizon + 1e-12,
                covered_by_observed_frames=stop <= frames * OBSERVER_S + 1e-12)


def validate_lane(manifest, name, output, models, frozen_hash, cpu, lane, paths, target):
    dest = output / "rollouts" / name
    dest.mkdir(parents=True, exist_ok=True)
    fit_receipt = models / name / "models/fit_receipt.json"
    expected_model = sha256(fit_receipt)
    attempts = dest / "attempts"
    attempts.mkdir(exist_ok=True)
    for attempt in sorted(attempts.iterdir(), reverse=True):
        state_file = attempt / lane / "status.json"
        if state_file.is_file():
            state = read_json(state_file)
            if (state.get("phase") == "exited" and state.get("model_fit_receipt", {}).get("sha256") == expected_model
                    and state.get("fine_target_staged") is False):
                break
    else:
        attempt = attempts / str(time_ns())
        run(output / "logs", f"{name}-{lane}-replay-{attempt.name}", "run_w01_c64r1_replay.py",
            "run", "--grid", "C64R1", "--source", paths["coarse_r1"], "--engine", R1_ENGINE,
            "--output", attempt, "--lane", lane, "--models", fit_receipt.parent, "--cpu", cpu, wsl=True)
    state = read_json(attempt / lane / "status.json")
    if state.get("model_fit_receipt", {}).get("sha256") != expected_model or state.get("fine_target_staged") is not False:
        raise ValueError(f"Replay inputs differ from frozen model for {name}")
    score_file = dest / SCORE_FILES[lane]
    if score_file.is_file():
        result = read_json(score_file)
        if result.get("frozen_fit_sha256") != frozen_hash or result.get("attempt") != str(attempt):
            raise ValueError(f"Existing score provenance differs: {score_file}")
        if "obstacle_phase_coverage" not in result:
            result["obstacle_phase_coverage"] = obstacle_phase_coverage(
                paths["coarse_r1"], manifest["cases"][name]["speed_m_s"], manifest["score_end_s"],
                result["lanes"][lane]["matched_frames"])
            write_status(score_file, result)
        return result
    result = score("C64R1", paths["coarse_r1"], paths["projection_layout"], target, attempt, (lane,))
    raw = read_observer(paths["coarse_r1"], "C64R1", RAW_STEP_S)
    fine = read_observer(paths["fine_f2"], "F2", RAW_STEP_S)

    def fine_frames(begin, end):
        return fine.values[begin:end, 0], fine.values[begin:end, fine.columns]

    raw_squared, raw_metrics = lane_score(raw, len(fine.values), fine_frames)
    corrected = result["lanes"][lane]
    gains = {}
    for window, bounds in WINDOWS.items():
        values = corrected["windows"][window]
        baseline = summarize(raw_squared[:corrected["matched_frames"]], *bounds)
        gains[window] = {
            key: 100. * (1. - values[key] / baseline[key])
            for key in ("position_rms_um", "velocity_rms_m_s")
            if values.get("covers_requested_window") and baseline.get("covers_requested_window") and baseline[key] > 0
        }
    speed = manifest["cases"][name]["speed_m_s"]
    result.update(frozen_fit_sha256=frozen_hash, attempt=str(attempt), fit_receipt_sha256=expected_model,
                  raw_c64r1=raw_metrics, rms_reduction_vs_raw_percent=gains,
                  speed_m_s=speed, obstacle_phase_coverage=obstacle_phase_coverage(
                      paths["coarse_r1"], speed, manifest["score_end_s"], corrected["matched_frames"]))
    write_status(score_file, result)
    return result


def fit_and_validate(data, manifest, train_speeds, output, cpu, *, skipped=None):
    """Score both frozen C64R1 feedback branches on the same independently audited targets."""
    path = freeze_model(data, manifest, train_speeds, output)
    digest = sha256(path)
    (output / "logs").mkdir(parents=True, exist_ok=True)
    planned = [speed_case(speed) for speed in manifest["expansion_test_speeds_m_s"]]
    skipped = {} if skipped is None else dict(skipped)
    if not set(skipped).issubset(planned):
        raise ValueError("Validation skips must name planned final test cases")
    summary = dict(phase="validating", completed_all=False, cases={}, errors={}, skipped=skipped,
                   planned_test_cases=planned,
                   frozen_fit=str(path), frozen_fit_sha256=digest, training_speeds_m_s=sorted(train_speeds))
    report = output / "validation_summary.json"
    for name in planned:
        if name in skipped:
            continue
        try:
            paths = source_paths(data, manifest, name)
            target = scoring_target(data, manifest, name, paths, digest)
        except ProjectionSkip as exc:
            skipped[name] = exc.evidence
        except (OSError, ValueError, RuntimeError, KeyError, AssertionError, SubprocessError) as error:
            summary["errors"][name] = repr(error)
        else:
            members = {}
            for lane, filename in SCORE_FILES.items():
                try:
                    result = validate_lane(manifest, name, output, path.parent, digest, cpu, lane, paths, target)
                    metrics = result["lanes"][lane]
                    members[lane] = dict(completed_90ms=metrics["completed_90ms"], windows=metrics["windows"],
                        native_returncode=metrics["native"]["returncode"], obstacle_phase_coverage=result["obstacle_phase_coverage"],
                        rms_reduction_vs_raw_percent=result["rms_reduction_vs_raw_percent"],
                        score=str(output / "rollouts" / name / filename))
                except (OSError, ValueError, RuntimeError, KeyError, AssertionError, SubprocessError) as error:
                    summary["errors"][f"{name}/{lane}"] = repr(error)
            both = len(members) == len(SCORE_FILES) and all(m["completed_90ms"] for m in members.values())
            summary["cases"][name] = dict(members.get(LANE, {}), lanes=members, both_completed_90ms=both)
        write_status(report, summary)
    summary["completed_all"] = len(summary["cases"]) == len(planned) and all(
        c["both_completed_90ms"] for c in summary["cases"].values())
    eligible_complete = (len(summary["cases"]) + len(skipped) == len(planned)
                         and all(c["both_completed_90ms"] for c in summary["cases"].values()))
    summary["phase"] = ("complete_with_skips" if skipped else "complete") if eligible_complete else "incomplete"
    write_status(report, summary)
    return summary
