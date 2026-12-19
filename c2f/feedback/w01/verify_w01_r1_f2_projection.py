"""Compare W01 production targets and native labels with a campaign that solved all three grids."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
import tempfile

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

from run_w01_speed_references import REPO, add_import_paths, sha256, write_status

add_import_paths(REPO)
from prepare_target_native_v02_buffered import ProjectionDepthExceeded
from prepare_w01_speed_target import export_scoring_target
from w01_radial_inverse import project, generate_labels, bin_labels


W01 = Path("F:/Coarse-to-Fine/W01-C2F")
ARCHIVE = W01 / "c64r1_speed_extension_20261127_r01"
WORK = W01 / "c64r1_r1_f2_validation_20261130_r01"
REPORTS = Path(__file__).resolve().parent / "runs/c64r1_r1_f2_validation_20261130_r01"
HORIZON = .102
STATIC_DECK = ("geometry.json", "CONTACT_0000.rad", "otto_gpts.dat")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def accepted_attempt(case, asset):
    status = read(case / asset / "raw_status.json")
    if status["state"] != "complete" or status["returncode"] != 0:
        raise ValueError(f"Missing accepted raw source: {case}/{asset}")
    return case / asset / status["attempt_relative"]


def equal(name, new, frozen):
    if new != frozen:
        raise ValueError(f"{name} changed: {new!r} vs {frozen!r}")
    return new


@contextmanager
def restrict_r2(sources):
    """Raise if production code attempts to open any undeclared F-drive R2 input."""
    declared = {os.path.normcase(str(path.absolute())) for path in sources}
    opened = set()
    enabled = True

    def guard(event, args):
        if not enabled or event != "open" or not isinstance(args[0], (str, bytes)):
            return
        name = os.path.normcase(os.path.abspath(os.fsdecode(args[0])))
        path = Path(name)
        if path.is_relative_to(W01) and not path.is_relative_to(WORK):
            if "coarse_r2" in path.parts or any("c64r2" in part for part in path.parts):
                if name not in declared:
                    raise PermissionError(f"Undeclared solver output under R2: {name}")
                opened.add(name)

    sys.addaudithook(guard)
    try:
        yield opened
    finally:
        enabled = False


def score_reference(scratch):
    case = ARCHIVE / "cases/speed_1p70"
    source = case / "target_r2_025/w01_target.bin"
    source_sha = read(source.parent / "target_audit.json")["sha256"]
    equal("archived scoring source", sha256(source), source_sha)
    metric = export_scoring_target(source, accepted_attempt(case, "coarse_r2"),
                                   scratch / "original/target.bin", source_sha)
    return dict(target_sha256=metric["target_sha256"], source_sha256=source_sha,
                native_cells=metric["native_cells"], dt_s=metric["dt_s"],
                bytes=(scratch / "original/target.bin").stat().st_size)


def verify_case(scratch, reject):
    from prepare_w01_intercept_targets import build, static_projection_layout

    case = ARCHIVE / "cases" / ("speed_2p17" if reject else "speed_1p70")
    speed = 2.17 if reject else 1.70
    r1, fine = (accepted_attempt(case, level) for level in ("coarse_r1", "fine_f2"))
    staged = case / "coarse_r2"
    old_projected = None if reject else read(case / "target_projected_025/target_audit.json")
    expected_rejection = read(case / "projection_skip.json")["evidence"] if reject else None
    work_case = scratch / case.name
    work_case.mkdir()
    with restrict_r2([staged / name for name in STATIC_DECK]) as opened:
        layout = static_projection_layout(work_case, staged)
        try:
            target, target_sha = build(work_case, speed, coarse=layout, fine=fine, native_r1=r1,
                                       source_audit_path=work_case / "window_source_audit.json", label_end=HORIZON)
        except ProjectionDepthExceeded as error:
            if not reject:
                raise
            features = ("bound_m", "limit_m", "closure_m", "shared_velocity_error_m_s",
                        "corner_lower_bound_m2", "native_frames", "projected_bytes", "projected_sha256")
            evidence = {key: equal(key, error.evidence[key], expected_rejection[key]) for key in features}
            return dict(passed=True, speed_m_s=speed, old_receipt=str(case / "projection_skip.json"),
                        rejection_type=type(error).__name__, evidence=evidence, archive_r2_files_opened=sorted(opened))
        if reject:
            raise ValueError("The old projection depth rejection unexpectedly passed")
        actual_projection = read(work_case / "target_projected_025/target_audit.json")
        fields = ("sha256", "between_frame_overlap_upper_m", "native_penetration_hard_guard_m",
                  "capture_hard_guard_passed", "physical_penetration_gate_passed", "record_count", "bytes")
        projection = {k: equal(k, actual_projection[k], old_projected[k]) for k in fields}
        native_receipt = read(case / "target_r2_025/target_audit.json")
        equal("native full-layout target", target_sha, native_receipt["sha256"])
        target_folder = work_case / "target_r1_025"
        reduced = project(target, target.parent / "target_audit.json", layout, r1, target_folder, HORIZON)
        reduced_sha = equal("R1 native target SHA", reduced["sha256"], read(case / "target_r1_025/target_audit.json")["sha256"])
        print(f"matched native targets: {reduced_sha}", flush=True)
        probes = [p for p in (case / "probe_r1_attempts").iterdir() if (p / "status.json").is_file()
                  and read(p / "status.json").get("phase") == "complete"
                  and read(p / "status.json")["input_sha256"]["w01_target_native.bin"] == reduced_sha]
        if len(probes) != 1:
            raise ValueError("Expected one complete original probe with the bitwise identical target")
        labels = generate_labels(probes[0], target_folder / "w01_target.bin", work_case / "labels_r1", source_coarse=r1)
        native_sha = equal("all 129 native force columns", labels["labels"]["sha256"],
                           read(case / "labels_r1/independent_audit.json")["labels"]["sha256"])
        binned = bin_labels(r1, work_case / "labels_r1/correction_native.bin", work_case / "force_bins_r1")["avg2us"]
        bins_sha = equal("averaged bins and edges", binned["interval_table"]["sha256"],
                         read(case / "force_bins_r1/labels.json")["avg2us"]["interval_table"]["sha256"])
        print(f"matched native force and bins: {native_sha} {bins_sha}", flush=True)
        metric = export_scoring_target(target, layout, work_case / "score/target.bin", target_sha)
        original = read(REPORTS / "score_reference.json")
        score_sha = equal("0.5 us scoring binary", metric["target_sha256"], original["target_sha256"])
        return dict(passed=True, speed_m_s=speed, source_case=str(case), r1_source=str(r1), f2_source=str(fine),
                    archive_r2_files_opened=sorted(opened), projected=projection, full_layout_target_sha256=target_sha,
                    reduced_target_sha256=reduced_sha, reduced_target_records=reduced["position_records"],
                    scoring_sha256=score_sha, scoring_native_cells=metric["native_cells"], scoring_dt_s=metric["dt_s"],
                    native_force_sha256=native_sha, native_cells=labels["native_cells"], active_dofs=labels["active_dofs"],
                    bins_sha256=bins_sha, bins=binned["bins"], averaging_interval_s=binned["averaging_interval_s"],
                    reused_probe=str(probes[0]), new_native_solves=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lane", choices=("score_reference", "accepted", "rejected"))
    lane = parser.parse_args().lane
    WORK.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=WORK, prefix=f"{lane}_") as directory:
        scratch = Path(directory)
        if scratch.parent.resolve() != WORK.resolve() or WORK.drive.upper() != "F:":
            raise ValueError("Expected isolated verification scratch directly under the F-drive validation folder")
        result = score_reference(scratch) if lane == "score_reference" else verify_case(scratch, lane == "rejected")
    result["script_sha256"] = sha256(Path(__file__))
    write_status(REPORTS / f"{lane}.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
