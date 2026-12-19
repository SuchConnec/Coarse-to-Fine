"""Retire bulky W01 training intermediates between serial follow-up cases."""

import os
from pathlib import Path
import re

from fit_w01_grid_conditional_force_gp import speed_case
from prepare_w01_archived_projection_recovery import EXPERIMENT
from retain_w01_wide_speed import (
    CAMPAIGN, EVALUATION_FILES, REPRESENTATIVES, accepted_attempt, closed_campaign,
    collect_file, confined, read, remove_single_link, require, sha256, verify_pack, windows_path,
)
from run_w01_active_speed_batches import atomic_write


COMPACT = EXPERIMENT.with_name(EXPERIMENT.name + "_compact")
RECEIPT_SCHEMA = "w01-wide-no-depth-cutoff-partial-retention-v1"
PROTECTED_FIELDS = (
    "pilot_speeds_m_s", "test_speeds_m_s", "development_speeds_m_s",
    "representative_native_speeds_m_s",
)


def fixed_root(path, expected):
    root = Path(path).resolve(strict=True)
    require(root == Path(path).absolute() == expected.absolute(), f"Unexpected campaign root: {root}")
    return root


def sources_for_cleanup(case, coarse, fine, speed, packed):
    prepared = read(confined(case, "prepared_target.json"))
    installed = read(confined(packed, "manifest.json"))["source_artifacts"]
    projected = case / "target_projected_025/w01_target.bin"
    r2 = case / "target_r2_025/w01_target.bin"
    r1 = case / "target_r1_025/w01_target.bin"
    labels = case / "labels_r1/correction_native.bin"
    bins = case / "force_bins_r1/avg2us/interval_table.npz"
    require(prepared["passed"] is True and prepared["speed_m_s"] == speed
            and prepared["depth_magnitude_enforced"] is False
            and prepared["projection_mode"] == "fresh_from_accepted_raw"
            and windows_path(prepared["coarse_source"]) == coarse
            and windows_path(prepared["fine_source"]) == fine
            and windows_path(prepared["projected_path"]) == projected
            and windows_path(prepared["target"]) == r1
            and prepared["target_sha256"] == installed["target"]["sha256"],
            f"Prepared target does not bind these new training artifacts: {case}")
    r2_audit = read(confined(case, "target_r2_025/target_audit.json"))
    labels_audit = read(confined(packed, "independent_audit.json"))
    require(r2_audit["passed"] is True and r2_audit["source_sha256"] == prepared["sha256"]
            and labels_audit["passed"] is True and all(labels_audit["checks"].values())
            and labels_audit["target"]["sha256"] == installed["target"]["sha256"]
            and labels_audit["labels"]["sha256"] == installed["labels"]["sha256"],
            f"Target and inverse-label audits disagree: {case}")
    for key, path in (("target", r1), ("labels", labels), ("bins", bins)):
        require(windows_path(installed[key]["path"]) == path, f"Compact source path changed: {path}")

    capture_info = labels_audit["capture"]
    capture = windows_path(capture_info["capture"])
    relative = capture.relative_to(case).as_posix()
    require(re.fullmatch(r"probe_r1_attempts/[0-9]+/w01_probe_capture\.bin", relative),
            f"Unexpected audited capture path: {capture}")
    probe = read(confined(case, capture.with_name("status.json")))
    require(probe["phase"] == "complete" and probe["normal_termination"] is True
            and probe["input_sha256"]["w01_target_native.bin"] == installed["target"]["sha256"],
            f"Native inverse probe is still active or has changed: {capture}")

    files, linked = [], []
    for path, size in (
        (projected, prepared["projected_bytes"]), (r2, r2_audit["bytes"]),
        (r1, installed["target"]["size_bytes"]), (labels, installed["labels"]["size_bytes"]),
        (bins, installed["bins"]["size_bytes"]), (capture, capture_info["capture_bytes"]),
    ):
        before = len(files)
        collect_file(case, speed, 3, path, files, linked)
        if len(files) != before:
            require(files[-1]["identity"][2] == size, f"Audited source extent changed: {path}")
    for name in EVALUATION_FILES:
        collect_file(case, speed, 3, capture.with_name(name), files, linked)
    return files, linked


def retain_completed_training_case(raw_root, recovery_root, compact_root, case_key):
    """Apply the selected retention from the locked supervisor, after a training case closes."""
    raw_root = fixed_root(raw_root, CAMPAIGN)
    recovery_root = fixed_root(recovery_root, EXPERIMENT)
    compact_root = fixed_root(compact_root, COMPACT)
    manifest_path = confined(raw_root, "manifest.json")
    manifest = read(manifest_path)
    staged = manifest["cases"][case_key]
    speed = staged["speed_m_s"]
    require(staged["role"] == "train" and case_key == speed_case(speed),
            "Only a named training case can enter rolling retention")
    previous, idle_receipts = closed_campaign(raw_root, sha256(manifest_path))
    protected = set(REPRESENTATIVES)
    for field in PROTECTED_FIELDS:
        protected.update(manifest.get(field, ()))
    if speed in protected or case_key in previous["outcomes"]:
        return dict(schema=RECEIPT_SCHEMA, phase="preserved", speed_m_s=speed, removed_bytes=0)

    confined(recovery_root, ".wide_followup.lock")
    status_path = confined(recovery_root, "wide_followup_status.json")
    status = read(status_path)
    outcome = status["outcomes"][case_key]
    require(status["schema"] == "w01-wide-no-depth-cutoff-followup-v1" and status["pid"] == os.getpid()
            and outcome["state"] == "accepted_training" and outcome["speed_m_s"] == speed
            and outcome["closure_required"] is False and windows_path(outcome["native_raw_root"]) == raw_root,
            "The current supervisor has not finished this non-closure training case")

    case = confined(recovery_root, Path("cases") / case_key)
    receipt_path = case / "partial_retention.json"
    catalog_path = confined(compact_root, "catalog.json")
    catalog = read(catalog_path)
    require(catalog["schema"] == "w01-c64r1-compact-training-catalog-v1"
            and catalog["grid"] == "C64R1", "Unexpected rolling compact catalog")
    entry = catalog["donors"][case_key]
    compact_hash = outcome["compact_manifest_sha256"]
    require(entry["manifest_sha256"] == compact_hash, "Accepted case hash differs from the compact catalog")
    identity = dict(schema=RECEIPT_SCHEMA, case=case_key, speed_m_s=speed, compact_sha256=compact_hash)
    prior = read(confined(case, receipt_path)) if receipt_path.exists() else None
    if prior is not None:
        require(all(prior[key] == value for key, value in identity.items()), "Prior retention receipt changed")
        if prior["phase"] == "complete":
            return prior

    source = confined(raw_root, Path("cases") / case_key)
    coarse = accepted_attempt(raw_root, source, "coarse_r1", speed)
    fine = accepted_attempt(raw_root, source, "fine_f2", speed)
    compact_outcome = dict(compact_alias=outcome["compact_manifest"], compact_manifest_sha256=compact_hash)
    packed, packs = verify_pack(compact_root, compact_root, case_key, speed, entry, compact_outcome,
                               source_case=case)
    files, linked = sources_for_cleanup(case, coarse, fine, speed, packed)
    current = {row["path"]: row for row in files}
    if prior is None:
        receipt = dict(identity, phase="retiring", idle_receipts=idle_receipts, compact_packs=packs,
                       planned=files, removed=[], already_absent=[], skipped_linked=linked)
    else:
        receipt = prior
        planned = {row["path"]: row for row in receipt["planned"]}
        require(all(planned.get(path) == row for path, row in current.items()),
                "The interrupted retention plan no longer matches the current files")
    require(sha256(raw_root / "raw_campaign_status.json") == idle_receipts["raw_campaign_status.json"],
            "The raw scheduler changed during retention preflight")
    atomic_write(receipt_path, receipt)
    done = set(receipt["removed"]) | set(receipt["already_absent"])
    for row in receipt["planned"]:
        path = row["path"]
        if path in done or path in linked:
            continue
        if path in current:
            remove_single_link(confined(case, path), row["identity"])
            receipt["removed"].append(path)
        else:
            receipt["already_absent"].append(path)
        atomic_write(receipt_path, receipt)
    receipt.update(phase="complete", skipped_linked=sorted(set(receipt["skipped_linked"]) | set(linked)),
                   removed_bytes=sum(row["identity"][2] for row in receipt["planned"]
                                     if row["path"] in receipt["removed"]))
    atomic_write(receipt_path, receipt)
    return receipt


def retain_finished_training_evaluation(raw_root, recovery_root, compact_root):
    from retain_w01_finished_evaluation import retain_finished_training_evaluation as finish

    return finish(raw_root, recovery_root, compact_root)
