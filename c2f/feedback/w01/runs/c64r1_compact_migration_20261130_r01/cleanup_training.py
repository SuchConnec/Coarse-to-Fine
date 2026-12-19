"""Dry-run by default. Remove only pre-inventoried, independently recoverable W01 training intermediates."""
from argparse import ArgumentParser
from contextlib import contextmanager, ExitStack
import ctypes
from ctypes import wintypes
import hashlib
import json
import msvcrt
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

from recover_r1_target import recover
from w01_inventory import (BINS, CANON, HERE, NATIVE, OLD, PILOT, REPORT, TARGET, cases,
                           digest, exact_local, file_path, manifests, object_id, read, require, stamp)
from compact_w01_donor import PAYLOADS
from fit_w01_grid_conditional_force_gp import read_donor
from w01_gp_training_common import open_common

TRAIN_GATE = HERE / "training_comparison.json"
LEGACY_GATE = CANON / "validation/legacy33/native_cohort_compatibility.json"
NEW_GATE = CANON / "validation/initial34/validation_summary.json"
SAMPLE_GATE = HERE / "initial34_speed_1p73_samples.json"
LANES = {"direct_intercept", "explicit_reference"}
OPS = HERE / "cleanup_journal"


def gate_legacy():
    old, _, _ = manifests()
    speed_set = set(old["training_speeds_m_s"])
    names = {n for n, c in old["cases"].items() if c["speed_m_s"] in speed_set}
    expected = {n for n, c in old["cases"].items() if c["speed_m_s"] in old["development_speeds_m_s"]+old["test_speeds_m_s"]}
    report, native = read(TRAIN_GATE), read(LEGACY_GATE)
    require(report["passed"] is True and report["grid"] == "C64R1" and set(report["donors"]) == names
            and set(report["exports"]) == expected, "Incomplete legacy 33-donor training and 8-query verification")
    require(all(r["bitwise_identical"] is True and r["feature_columns"] == 385 and
                len(r["native_rows_sha256"]) == 64 and r["native_rows_sha256"] == r["compact_rows_sha256"]
                for r in report["donors"].values()), "Missing bitwise training-row evidence")
    require(all(set(row) == LANES | {"nominal_model"} and all(
            c["bitwise_identical"] is True and len(c["native_sha256"]) == 64 and
            c["native_sha256"] == c["compact_sha256"] for c in row.values()) for row in report["exports"].values()),
            "Missing bitwise model evidence")
    require(native["schema"] == "w01-compact-native-cohort-verification-v1" and
            all(native[k] is True for k in ("full_compatibility_passed", "compact_binary_parity_passed",
                "both_representative_native_replays_passed", "archived_required_lanes_completed"))
            and native["archived_required_lane_count"] == 16 and set(native["training_speeds_m_s"]) == speed_set
            and set(native["cases"]) == expected and set(native["representative_replays"]) == LANES,
            "Incomplete two-lane native replay and archive comparison")
    for value in native["representative_replays"].values():
        entry = value["comparison"]
        require(value["passed"] is True and digest(entry["path"]) == entry["sha256"], "Native rerun receipt changed")
    for k, t in (("compact_shared_fit", "compact_fit"), ("baseline_shared_fit", "native_fit")):
        fit = native[k]
        require(Path(fit["path"]).resolve() == Path(report[t]).resolve() and digest(fit["path"]) == fit["sha256"],
                "Mismatch between native replay and training fit")
    for name in expected:
        row = native["cases"][name]
        score_target = Path(row["scoring_target"]["path"])
        require(score_target.is_file() and not ("/cases/" in score_target.as_posix().lower() and
                score_target.as_posix().lower().endswith("/" + TARGET)), "Scoring depends on a training target")
        for lane in LANES:
            require(row["archived_runs"][lane]["completed_90ms"] is True and row["models"][lane]["byte_identical"] is True,
                    "Archived completion or frozen model evidence changed")
    return {str(p): digest(p) for p in (TRAIN_GATE, LEGACY_GATE)}


def gate_new():
    a, b = read(SAMPLE_GATE), read(NEW_GATE)
    old, _, _ = manifests()
    expected = set(old["training_speeds_m_s"]) | {1.73}
    manifest = file_path(CANON, "speed_1p73", "compact_r1/manifest.json")
    require(a["speed_m_s"] == 1.73 and a["passed"] is True and a["positions_shape"] == [408002,64,2]
            and a["all_position_rows_bitwise_identical"] is True and a["all_bins_identical"] is True
            and Path(a["compact_manifest"]) == manifest and digest(manifest) == a["compact_manifest_sha256"],
            "102 ms source sample comparison missing")
    require(b["schema"] == "w01-initial34-compact-development-v1" and b["passed"] is True and
            b["scoring_complete"] is True and b["horizon_s"] == .09 and
            set(b["training_speeds_m_s"]) == expected and b["heldout_speeds_m_s"] == [1.925]
            and digest(b["shared_fit"]) == b["shared_fit_sha256"], "Missing 34-donor development validation")
    scores = b["lanes"]
    require(set(scores) == LANES, "Expected both 34-donor native lanes")
    for lane, value in scores.items():
        path = exact_local(value["score"], NEW_GATE.parent)
        require(value["completed_90ms"] is True and value["applied_cells"] == 180000 and
                value["native_returncode"] == 0 and read(path)["lanes"][lane]["completed_90ms"] is True,
                "34-donor native runs are incomplete")
    return {str(p): digest(p) for p in (SAMPLE_GATE, NEW_GATE)}


def safe_sources(case, row, groups, authoritative):
    speed, source, roots = authoritative
    require(set(row["legacy_roots"]) == set(map(str, roots)) and row["source_case"] == str(file_path(source, case, ""))
            and row["speed_m_s"] == speed and set(groups) == {TARGET, BINS}, f"Invalid target or source allowlist: {case}")
    source_case = file_path(source, case, "")
    canonical = exact_local(file_path(CANON, case, "compact_r1"))
    manifest = read(canonical / "manifest.json")
    require(digest(canonical / "target_audit.json") == row["audit_sha256"]["target_r1_025/target_audit.json"]
            and digest(canonical / "independent_audit.json") == row["audit_sha256"]["labels_r1/independent_audit.json"]
            and digest(canonical / "labels.json") == row["audit_sha256"]["force_bins_r1/labels.json"],
            "Canonical audits differ from frozen migration snapshot")
    for kind, key in ((TARGET, "target"), (BINS, "bins")):
        g = groups[kind]
        expected = [exact_local(file_path(root, case, kind)) for root in roots]
        require({Path(p) for p in g["paths"]} == set(expected) and len(expected) == len(g["paths"])
                and g["canonical"] == str(canonical) and g["case"] == case and g["member"] == kind
                and g["sha256"] == manifest["source_artifacts"][key]["sha256"]
                and g["size"] == manifest["source_artifacts"][key]["size_bytes"], f"Invalid physical plan: {case}/{kind}")
    for group in row["groups"]:
        if group["kind"] in {NATIVE, "preserve_r2_source", "preserve_native_probe_capture"}:
            for path in group["expected_links"]:
                s = stamp(exact_local(path))
                require(s["id"] == group["id"] and s["size"] == group["size"] and s["mtime_ns"] == group["mtime_ns"],
                        f"Native survivor changed: {path}")
    require(exact_local(row["preserved_probe_states"]).stat().st_size > 0, "Prescribed probe states are missing")
    for root in roots:
        local = file_path(root, case, "compact_r1")
        for member in ("manifest.json", *PAYLOADS):
            a, b = (exact_local(p / member) for p in (local, canonical))
            require(a.samefile(b), f"Legacy donor missing a canonical, byte-identical package: {a}")
        loaded = read_donor(root, "C64R1", Path("."), speed)
        require(Path(loaded.provenance["compact_manifest"]) == local / "manifest.json" and
                loaded.provenance["artifacts"] == manifest["source_artifacts"],
                f"Standard fit reader did not load the bound compact donor: {root}/{case}")
    old, ext, _ = manifests()
    if speed in old["training_speeds_m_s"]:
        from stage_w01_extended_speed import check_inherited, template_files
        entry = ext["reused_sources"][case]
        template = template_files(OLD, old)["coarse_r1"]
        evidence = check_inherited(file_path(OLD, case, ""), speed, entry["required_end_s"], template, CANON)
        require(evidence == entry, "Current expansion restaging differs from the immutable inherited source")
    original = read(source_case / "target_r1_025/target_audit.json")
    require(original["sha256"] == groups[TARGET]["sha256"], "Original target certificate changed")
    archived_bins = exact_local(canonical / "interval_table.npz")
    require(digest(archived_bins) == groups[BINS]["sha256"] and stamp(archived_bins)["id"] != groups[BINS]["ntfs_id"],
            "Canonical exact duplicate bins are missing or alias the retirement object")
    if PILOT in roots:
        verify_pilot_consumers(case, speed, groups)
    return canonical


def verify_pilot_consumers(case, speed, groups):
    """Run legacy seed consumers with retirement paths virtually missing, including the oracle fallback."""
    from check_w01_c64r1_speed_acquisition import SEEDS, reference
    from run_w01_intercept_stage1 import oracle_reference
    retired = {Path(p) for g in groups.values() for p in g["paths"]}
    original_stat, original_open = Path.stat, Path.open
    def missing_stat(path, *args, **kwargs):
        if path in retired:
            raise FileNotFoundError(2, "Simulated retirement", str(path))
        return original_stat(path, *args, **kwargs)
    def missing_open(path, *args, **kwargs):
        if path in retired:
            raise FileNotFoundError(2, "Simulated retirement", str(path))
        return original_open(path, *args, **kwargs)
    with patch.object(Path, "stat", missing_stat), patch.object(Path, "open", missing_open):
        if speed in SEEDS:
            ref, rest, _ = reference(speed)
            require(len(ref[0]) > 360000 and rest.shape == (64,2) and len(ref[1]) == len(ref[2]) == 128,
                    "Pilot acquisition backtest lost its native outer-ring reference")
        if speed == 1.95:
            _, projected = oracle_reference(file_path(PILOT, case, ""))
            require(Path(projected) not in retired and Path(projected).is_file(),
                    "Pilot oracle lost its surviving scoring input")


def journal_flags(plan_sha, path):
    token = hashlib.sha256(str(path).casefold().encode("utf8")).hexdigest()[:32]
    base = OPS / plan_sha
    return base / (token + ".intent.json"), base / (token + ".done.json")


def publish(path, record):
    if path.is_file():
        require(read(path) == record, f"Existing journal differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf8", dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            json.dump(record, out, allow_nan=False)
            out.flush()
            os.fsync(out.fileno())
        finally:
            out.close()
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


@contextmanager
def locked_file(path, *, delete=False):
    """Share only read access while checking or retiring the selected physical file."""
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                       wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    create.restype = wintypes.HANDLE
    handle = create(str(path), 0x80010000 if delete else 0x80000000, 1, None, 3, 0x00200000, None)
    if handle == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    with os.fdopen(fd, "rb", buffering=0) as retained:
        yield retained, handle


def checked_handle_unlink(path, group, links):
    """Bind the checksum and unlink to the same handle, even during concurrent filesystem changes."""
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    with locked_file(path, delete=True) as (retained, handle):
        s = os.fstat(retained.fileno())
        require(object_id(s) == group["ntfs_id"] and s.st_size == group["size"] and
                s.st_mtime_ns == group["mtime_ns"] and s.st_nlink == links, f"Identity changed under lock: {path}")
        h = hashlib.sha256()
        for block in iter(lambda: retained.read(8 << 20), b""):
            h.update(block)
        require(h.hexdigest() == group["sha256"], f"Content changed under lock: {path}")
        info = ctypes.c_ubyte(1)
        dispose = kernel.SetFileInformationByHandle
        dispose.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
        dispose.restype = wintypes.BOOL
        if not dispose(handle, 4, ctypes.byref(info), ctypes.sizeof(info)):
            raise ctypes.WinError(ctypes.get_last_error())


def retire(group, proof, plan_sha, apply, acceptance):
    paths = [exact_local(p) for p in group["paths"]]
    def operation(path):
        return dict(path=str(path), file_id=group["ntfs_id"], bytes=group["size"], sha256=group["sha256"],
                    case=group["case"], kind=group["member"], plan_sha256=plan_sha,
                    survivor_proof=proof, acceptance_receipts=acceptance)

    remaining = []
    for path in paths:
        intent, done = journal_flags(plan_sha, path)
        record = operation(path)
        if path.exists():
            require(not done.exists(), f"Retired filename now refers to another file: {path}")
            remaining.append(path)
        else:
            require(intent.is_file() and read(intent) == record, f"Unjournaled missing file: {path}")
            if apply:
                publish(done, record)
    if remaining:
        for path in remaining:
            s = stamp(path)
            require((s["id"], s["size"], s["mtime_ns"], s["links"]) == (
                group["ntfs_id"], group["size"], group["mtime_ns"], len(remaining)), f"Ineligible or unlisted alias: {path}")
        if not apply:
            require(digest(remaining[0]) == group["sha256"], f"Live training intermediate SHA differs: {remaining[0]}")
    if apply:
        for i, path in enumerate(remaining):
            intent, done = journal_flags(plan_sha, path)
            record = operation(path)
            publish(intent, record)
            checked_handle_unlink(path, group, len(remaining)-i)
            require(not path.exists(), f"NTFS did not retire the selected hard link: {path}")
            publish(done, record)
    return dict(paths_pending_before=len(remaining), unique_file_bytes=group["size"] if remaining else 0)


@contextmanager
def writer_lock(apply):
    if not apply:
        yield
        return
    OPS.mkdir(exist_ok=True)
    with (OPS / ".exclusive.lock").open("a+b") as lock:
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=("legacy33", "new173", "all"), default="legacy33")
    parser.add_argument("--case", help="Optionally limit execution to one already admitted case")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--plan-sha256", help="Immutable D cleanup_inventory.json SHA required for apply")
    args = parser.parse_args()
    psha = digest(REPORT)
    require(not args.apply or args.plan_sha256 == psha, "Apply requires the exact reviewed inventory SHA-256")
    plan = read(REPORT)
    authoritative = cases()
    old, _, _ = manifests()
    expected = {n for n, v in old["cases"].items() if v["speed_m_s"] in old["training_speeds_m_s"]} | {"speed_1p73"}
    require(plan["schema"] == "w01-c64r1-conservative-migration-inventory-v1" and
            set(plan["accepted_cases"]) == expected and expected <= authoritative.keys(), "Unrecognized migration scope")
    chosen = expected - {"speed_1p73"} if args.cohort == "legacy33" else (
        {"speed_1p73"} if args.cohort == "new173" else expected)
    if args.case:
        require(args.case in chosen, "Case outside requested frozen training cohort")
        chosen = {args.case}
    with writer_lock(args.apply):
        acceptance = gate_legacy()
        if "speed_1p73" in chosen:
            acceptance.update(gate_new())
        for case in sorted(chosen):
            row = plan["accepted_cases"][case]
            groups = {g["member"]: g for g in plan["candidate_file_groups"] if g["case"] == case}
            with ExitStack() as locks:
                # Keep the recoverable bytes reachable and immutable during this case's retirement.
                canonical = file_path(CANON, case, "compact_r1")
                survivors = [row["retained_exact_r2_source"]["path"], row["retained_r2_audit"]["path"],
                             *(canonical / member for member in ("manifest.json", *PAYLOADS))]
                for path in survivors:
                    locks.enter_context(locked_file(exact_local(path)))
                folder = safe_sources(case, row, groups, authoritative[case])
                packed = read(folder / "manifest.json")
                common = open_common(CANON, row["speed_m_s"], role="train")
                require(common.receipt["source"]["compact_manifest"]["sha256"] == digest(folder / "manifest.json"),
                        f"Published common training fields differ from this legacy case: {case}")
                recovered = recover(folder, row["speed_m_s"])
                require(recovered["r1_sha256"] == groups[TARGET]["sha256"], "Reconstruction does not match planned target")
                bins_proof = dict(archive=str(folder/"interval_table.npz"), sha256=packed["files"]["interval_table.npz"]["sha256"])
                checks = {TARGET: recovered, BINS: bins_proof}
                for member in (TARGET, BINS):
                    result = retire(groups[member], checks[member], psha, args.apply, acceptance)
                    print(json.dumps(dict(case=case, member=member, applied=args.apply, **result)), flush=True)
        print(f"Cases verified: {len(chosen)}. Applied: {args.apply}. Plan SHA-256: {psha}.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(f"Cleanup stopped: {error}") from None
