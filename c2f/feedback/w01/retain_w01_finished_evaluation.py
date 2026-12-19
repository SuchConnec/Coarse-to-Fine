"""Prune selected W01 training evaluation files once the entire follow-up finishes."""

import os
from pathlib import Path

from fit_w01_grid_conditional_force_gp import speed_case
from retain_w01_wide_followup import COMPACT, PROTECTED_FIELDS, fixed_root
from retain_w01_wide_speed import (
    CAMPAIGN, EVALUATION_FILES, REPRESENTATIVES, accepted_attempt, closed_campaign,
    collect_file, confined, read, remove_single_link, require, sha256, supervisor_lock,
    verify_pack, windows_path,
)
from prepare_w01_archived_projection_recovery import EXPERIMENT
from run_w01_active_speed_batches import atomic_write


SCHEMA = "w01-wide-followup-final-evaluation-retention-v1"
MESHES = ("coarse_r1", "fine_f2")


def accepted_observers(raw, name, speed):
    case = confined(raw, Path("cases") / name)
    for mesh in MESHES:
        folder = accepted_attempt(raw, case, mesh, speed)
        clock = read(confined(raw, case / mesh / "raw_status.json"))["clock"]
        yield mesh, folder, clock["output_sizes"]


def verify_holdout(raw, recovery, name, speed, outcome):
    require(outcome["state"] == "holdout_evidence_ready" and outcome["speed_m_s"] == speed,
            f"Expected completed evaluation evidence: {name}")
    audit = confined(recovery, Path("holdout_audits") / f"{name}.json")
    require(windows_path(outcome["audit"]) == audit and sha256(audit) == outcome["audit_sha256"]
            and read(audit)["passed"] is True, f"Holdout audit changed: {audit}")
    for mesh, folder, sizes in accepted_observers(raw, name, speed):
        require(windows_path(outcome["paths"][mesh]) == folder, f"Holdout source changed: {folder}")
        for filename in ("selected_states.bin", "panel_history.csv"):
            member = confined(raw, folder / filename)
            require(member.stat().st_size == sizes[filename], f"Holdout evaluation file changed: {member}")


def collect_training_evaluation(raw, name, speed, files, linked):
    for _, folder, sizes in accepted_observers(raw, name, speed):
        for member in EVALUATION_FILES:
            if member not in sizes:
                continue
            count = len(files)
            collect_file(raw, speed, 2, folder / member, files, linked)
            if len(files) != count:
                require(files[-1]["identity"][2] == sizes[member],
                        f"Audited raw evaluation extent changed: {folder / member}")


def retire(raw, path, identity, files, linked, prior, idle):
    current = {row["path"]: row for row in files}
    if prior is None:
        receipt = dict(identity, phase="retiring", idle_receipts=idle, planned=files,
                       removed=[], already_absent=[], skipped_linked=linked)
    else:
        receipt = prior
        planned = {row["path"]: row for row in receipt["planned"]}
        require(all(planned.get(key) == value for key, value in current.items()),
                "The interrupted final retention plan no longer matches the selected raw files")
    require(sha256(raw / "raw_campaign_status.json") == idle["raw_campaign_status.json"],
            "The raw scheduler changed during final retention preflight")
    atomic_write(path, receipt)
    done = set(receipt["removed"]) | set(receipt["already_absent"])
    for row in receipt["planned"]:
        relative = row["path"]
        if relative in done or relative in linked:
            continue
        if relative in current:
            remove_single_link(confined(raw, relative), row["identity"])
            receipt["removed"].append(relative)
        else:
            receipt["already_absent"].append(relative)
        atomic_write(path, receipt)
    receipt.update(phase="complete", skipped_linked=sorted(set(receipt["skipped_linked"]) | set(linked)),
                   removed_bytes=sum(row["identity"][2] for row in receipt["planned"]
                                     if row["path"] in receipt["removed"]))
    atomic_write(path, receipt)
    return receipt


def retain_finished_training_evaluation(raw_root, recovery_root, compact_root):
    raw = fixed_root(raw_root, CAMPAIGN)
    recovery = fixed_root(recovery_root, EXPERIMENT)
    compact_root = fixed_root(compact_root, COMPACT)
    manifest_path = confined(raw, "manifest.json")
    manifest = read(manifest_path)
    manifest_hash = sha256(manifest_path)
    confined(recovery, ".wide_followup.lock")
    status_path = confined(recovery, "wide_followup_status.json")
    status_hash = sha256(status_path)
    status = read(status_path)
    train = manifest["candidate_training_speeds_m_s"]
    holdout = manifest["test_speeds_m_s"]
    train_names = {speed_case(speed) for speed in train}
    test_names = {speed_case(speed) for speed in holdout}
    outcomes = status["outcomes"]
    require(status["phase"] == "complete" and status["schema"] == "w01-wide-no-depth-cutoff-followup-v1"
            and status["pid"] == os.getpid() and status["manifest_sha256"] == manifest_hash
            and windows_path(status["dataset"]) == recovery and windows_path(status["native_raw_root"]) == raw
            and windows_path(status["compact_training_root"]) == compact_root
            and len(train_names) == 27 and len(test_names) == 4 and not train_names & test_names
            and status["accepted_training_speeds_m_s"] == train and status["holdout_speeds_m_s"] == holdout
            and set(outcomes) == train_names | test_names,
            "The terminal follow-up does not certify all 27 training and four holdout cases")
    catalog_path = confined(compact_root, "catalog.json")
    catalog = read(catalog_path)
    require(catalog["schema"] == "w01-c64r1-compact-training-catalog-v1" and catalog["grid"] == "C64R1"
            and catalog["training_speeds_m_s"] == train and set(catalog["donors"]) == train_names,
            "The final compact library does not match the frozen training split")
    identity = dict(schema=SCHEMA, manifest_sha256=manifest_hash, compact_catalog_sha256=sha256(catalog_path))
    receipt = recovery / "final_evaluation_retention.json"

    with supervisor_lock(raw):
        legacy, idle = closed_campaign(raw, manifest_hash)
        for speed in holdout:
            name = speed_case(speed)
            verify_holdout(raw, recovery, name, speed, outcomes[name])
        protected = set(REPRESENTATIVES)
        for field in PROTECTED_FIELDS:
            protected.update(manifest.get(field, ()))

        prior = read(confined(recovery, receipt)) if receipt.exists() else None
        if prior is not None:
            require(all(prior[key] == value for key, value in identity.items()), "Final retention receipt changed")
            if prior["phase"] == "complete":
                return prior
        files, linked = [], []
        for speed in train:
            name = speed_case(speed)
            outcome = outcomes[name]
            entry = catalog["donors"][name]
            marker = confined(compact_root, Path("cases") / name / "compact_r1/manifest.json")
            require(outcome["state"] == "accepted_training" and outcome["speed_m_s"] == speed
                    and windows_path(outcome["compact_manifest"]) == marker
                    and sha256(marker) == entry["manifest_sha256"] == outcome["compact_manifest_sha256"],
                    f"Final training acceptance differs from its compact package: {name}")
            if speed in protected or name in legacy["outcomes"] or outcome.get("reused_pilot"):
                continue
            require(outcome["closure_required"] is False and windows_path(outcome["native_raw_root"]) == raw
                    and outcome["retention"]["phase"] == "complete",
                    f"Training case lacks its completed nonrepresentative archiving receipt: {name}")
            case = confined(recovery, Path("cases") / name)
            compact_outcome = dict(compact_alias=str(marker), compact_manifest_sha256=entry["manifest_sha256"])
            verify_pack(compact_root, compact_root, name, speed, entry, compact_outcome, source_case=case)
            collect_training_evaluation(raw, name, speed, files, linked)
        require(sha256(status_path) == status_hash,
                "The terminal follow-up status changed during retention preflight")
        return retire(raw, receipt, identity, files, linked, prior, idle)
