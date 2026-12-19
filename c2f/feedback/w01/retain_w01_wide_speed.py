"""Inventory or apply a reviewed retention plan after the W01 wide run closes."""

from argparse import ArgumentParser
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import stat


CAMPAIGN = Path("F:/Coarse-to-Fine/W01-C2F/c64r1_wide_speed_20261202_r01")
SCHEMA = "w01-wide-retention-plan-v1"
REPRESENTATIVES = (0.50, 1.00, 1.70, 2.16, 2.50, 3.00)
EVALUATION_FILES = (
    "selected_states.bin", "panel_history.csv", "otto_gpts_history.csv", "CONTACTT01",
)
NATIVE_FILES = (
    "target_projected_025/w01_target.bin",
    "target_r1_025/w01_target.bin",
    "target_r2_025/w01_target.bin",
    "labels_r1/correction_native.bin",
    "force_bins_r1/avg2us/interval_table.npz",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def confined(root, path):
    """Check the named path and all ancestors down to the fixed archive root."""
    path = Path(path)
    relative = path.relative_to(root) if path.is_absolute() else path
    require(".." not in relative.parts, f"Path escapes the wide archive: {path}")
    checked = root
    for part in relative.parts:
        checked /= part
        attrs = checked.lstat()
        require(not stat.S_ISLNK(attrs.st_mode)
                and not getattr(attrs, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT,
                f"Reparse point in wide archive: {checked}")
    require(checked.resolve(strict=True) == checked, f"Unexpected resolved archive path: {checked}")
    return checked


def windows_path(value):
    value = str(value).replace("\\", "/")
    return Path("F:/" + value[len("/mnt/f/"):]) if value.startswith("/mnt/f/") else Path(value)


@contextmanager
def supervisor_lock(root):
    import msvcrt

    with confined(root, ".wide_supervisor.lock").open("r+b") as stream:
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def closed_campaign(root, manifest_hash):
    status_path = confined(root, "wide_status.json")
    status = read(status_path)
    require(status.get("schema") == "w01-wide-speed-supervisor-v1"
            and windows_path(status["dataset"]) == root
            and status.get("phase") in {"complete", "complete_with_skips", "stopped_after_pilot"},
            f"Wide workflow has not finished: {status.get('phase')}")
    require(status.get("manifest_sha256", manifest_hash) == manifest_hash,
            "Wide status belongs to a different manifest")
    raw_path = confined(root, "raw_campaign_status.json")
    raw = read(raw_path)
    active = {"starting", "starter", "engine", "archiving", "legacy_active", "adopting_dispatch", "dispatching"}
    require(raw.get("schema") == "w01-raw-campaign-status-v1"
            and windows_path(raw["dataset_root"]) == root
            and raw.get("manifest_sha256") == manifest_hash
            and raw.get("state") in {"complete", "incomplete", "finished"}
            and raw.get("active_job_counts") and not any(raw["active_job_counts"].values())
            and all(job["state"] not in active for job in raw["jobs"].values()),
            "Raw scheduler has not reported a terminal, idle state for this manifest")
    if raw.get("dispatch_policy") is not None:
        require(raw["dispatch_policy"].get("valid") is True
                and raw["dispatch_policy"].get("finished") is True,
                "Raw dispatch remains authorized")
    return status, {path.name: sha256(path) for path in (status_path, raw_path)}


def accepted_attempt(root, case, mesh, speed):
    asset = case / mesh
    status = read(confined(root, asset / "raw_status.json"))
    attempt = status["attempt_relative"]
    require(status["state"] == "complete" and status["returncode"] == 0
            and status["speed_m_s"] == speed and status["clock"]["normal_termination"] is True
            and re.fullmatch(r"attempts/[0-9]+", attempt),
            f"Missing accepted raw attempt: {asset}")
    folder = confined(root, asset / attempt)
    require(windows_path(status["accepted_path"]) == folder and folder.is_dir(),
            f"Raw attempt path differs from its acceptance receipt: {folder}")
    return folder


def verify_pack(root, compact_root, case, speed, entry, outcome, *, source_case=None):
    from compact_w01_donor import FOLDER, PAYLOADS
    from w01_gp_training_common import FOLDER as COMMON, PAYLOADS as COMMON_PAYLOADS, open_common

    base = Path("cases") / case
    compact = confined(root, compact_root / base / FOLDER)
    common = confined(root, compact_root / base / COMMON)
    for folder, names in ((compact, PAYLOADS), (common, COMMON_PAYLOADS)):
        for name in ("manifest.json", *names):
            require(confined(root, folder / name).is_file(), f"Compact member missing: {folder / name}")
    common_entry = entry["common_fields"]
    require(entry["speed_m_s"] == speed and Path(entry["manifest"]) == base / FOLDER / "manifest.json"
            and Path(common_entry["manifest"]) == base / COMMON / "manifest.json",
            f"Catalog target differs from its local publication: {case}")
    hashes = {str(path.relative_to(root)): sha256(path) for path in
              (compact / "manifest.json", common / "manifest.json")}
    require(list(hashes.values()) == [entry["manifest_sha256"], common_entry["manifest_sha256"]]
            and outcome["compact_manifest_sha256"] == entry["manifest_sha256"],
            f"Published compact manifest hash changed: {case}")
    alias = confined(root, windows_path(outcome["compact_alias"]))
    require(alias in {compact / "manifest.json", root / "cases" / case / FOLDER / "manifest.json"}
            and sha256(alias) == entry["manifest_sha256"],
            f"Accepted case alias disagrees with its published manifest: {case}")
    compact_receipt = read(compact / "manifest.json")
    source_case = root / "cases" / case if source_case is None else source_case
    require(windows_path(compact_receipt["source_case"]) == source_case,
            f"Compact training artifacts were sourced from a different case: {case}")
    open_common(compact_root, speed, role="train")
    return compact, hashes


def snapshot(attrs):
    return [attrs.st_dev, attrs.st_ino, attrs.st_size, attrs.st_mtime_ns, attrs.st_nlink]


def collect_file(root, speed, tier, name, files, linked):
    try:
        path = confined(root, name)
    except FileNotFoundError:
        return
    attrs = path.lstat()
    require(stat.S_ISREG(attrs.st_mode) and attrs.st_size > 0, f"Unexpected source file: {path}")
    relative = path.relative_to(root).as_posix()
    if attrs.st_nlink != 1:
        linked.append(relative)
    else:
        files.append(dict(path=relative, speed_m_s=speed, tier=tier, identity=snapshot(attrs)))


def build_plan(root, compact_root, representatives):
    manifest_path = confined(root, "manifest.json")
    manifest_hash = sha256(manifest_path)
    status, guards = closed_campaign(root, manifest_hash)
    manifest = read(manifest_path)
    require(manifest.get("schema") == "w01-wide-speed-cohort-v1" and manifest.get("grid") == "C64R1",
            "Expected the staged wide C64R1 manifest")
    require(windows_path(manifest.get("compact_training_root", status["compact_training_root"])) == compact_root
            and windows_path(status["compact_training_root"]) == compact_root,
            "Wide campaign does not own this compact catalog")
    entries = manifest["cases"]
    outcomes = status["outcomes"]
    accepted = {case for case, row in outcomes.items() if row["state"] == "accepted_training"}
    catalog_path = compact_root / "catalog.json"
    if catalog_path.exists() or accepted:
        catalog_path = confined(root, catalog_path)
        catalog = read(catalog_path)
        require(catalog["schema"] == "w01-c64r1-compact-training-catalog-v1" and catalog["grid"] == "C64R1",
                "Unexpected wide compact catalog")
        donors = catalog["donors"]
        require(set(donors) == accepted and accepted <= set(entries)
                and sorted(row["speed_m_s"] for row in donors.values()) == sorted(catalog["training_speeds_m_s"]),
                "Wide catalog does not match the completed training outcomes")
        catalog_hash = sha256(catalog_path)
    else:
        donors, catalog_hash = {}, None
    protected = set(representatives) | set(REPRESENTATIVES)
    protected.update(manifest.get("pilot_speeds_m_s", ()))
    protected.update(manifest.get("development_speeds_m_s", ()))
    protected.update(manifest.get("test_speeds_m_s", ()))
    if donors:
        trained = sorted(entry["speed_m_s"] for entry in donors.values())
        protected.update((trained[0], trained[-1]))
    files, linked, packs, preserved = [], [], {}, {}
    for case, row in sorted(entries.items()):
        speed = row["speed_m_s"]
        if row["role"] != "train" or case not in donors or speed in protected:
            preserved[case] = outcomes.get(case, {}).get("state", "not_run")
            continue
        outcome = outcomes[case]
        require(outcome["role"] == "train" and outcome["speed_m_s"] == speed
                and outcome["label_end_s"] == row["label_end_s"],
                f"Accepted training outcome differs from its staged case: {case}")
        require(re.fullmatch(r"speed_[0-9]+p[0-9]+", case), f"Invalid staged speed ID: {case}")
        source = confined(root, Path("cases") / case)
        compact, packs[case] = verify_pack(root, compact_root, case, speed, donors[case], outcome)
        raw_r1 = accepted_attempt(root, source, "coarse_r1", speed)
        raw_f2 = accepted_attempt(root, source, "fine_f2", speed)
        for raw in (raw_r1, raw_f2):
            for name in EVALUATION_FILES:
                collect_file(root, speed, 2, raw / name, files, linked)
        collect_file(root, speed, 2, source / "scoring_halfstep_90ms/target.bin", files, linked)
        for name in NATIVE_FILES:
            collect_file(root, speed, 3, source / name, files, linked)
        collect_file(root, speed, 3, raw_r1 / "w01_raw_c64r1_state.bin", files, linked)
        audit = read(compact / "independent_audit.json")
        capture = windows_path(audit["capture"]["capture"])
        relative = capture.relative_to(source).as_posix()
        require(re.fullmatch(r"probe_r1_attempts/[0-9]+/w01_probe_capture\.bin", relative),
                f"Probe capture is outside its expected attempt: {capture}")
        collect_file(root, speed, 3, capture, files, linked)
        collect_file(root, speed, 3, capture.with_name("selected_states.bin"), files, linked)
    return dict(schema=SCHEMA, campaign=str(root), representative_speeds_m_s=sorted(protected),
                manifest_sha256=manifest_hash, catalog_sha256=catalog_hash, guards=guards,
                compact_packs=packs, preserved_cases=preserved, skipped_linked=linked, files=files,
                logical_bytes=sum(row["identity"][2] for row in files))


def remove_single_link(path, expected):
    """Retire the verified NTFS object while its handle excludes writers and renames."""
    import ctypes
    from ctypes import wintypes
    import msvcrt

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
                       wintypes.DWORD, wintypes.HANDLE]
    create.restype = wintypes.HANDLE
    handle = create(str(path), 0x80010000, 1, None, 3, 0x00200000, None)
    if handle == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except OSError:
        close = kernel.CloseHandle
        close.argtypes = [wintypes.HANDLE]
        close(handle)
        raise
    try:
        require(expected[-1] == 1 and snapshot(os.fstat(fd)) == expected,
                f"File changed after preflight: {path}")
        disposition = ctypes.c_ubyte(1)
        retire = kernel.SetFileInformationByHandle
        retire.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
        retire.restype = wintypes.BOOL
        if not retire(handle, 4, ctypes.byref(disposition), ctypes.sizeof(disposition)):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        os.close(fd)


def apply_plan(root, verified, report):
    outcome = dict(schema="w01-wide-retention-receipt-v1", campaign=str(root), removed=[])
    try:
        for row in verified["files"]:
            path = confined(root, row["path"])
            remove_single_link(path, row["identity"])
            outcome["removed"].append(row)
        outcome["phase"] = "complete"
    except BaseException as error:
        outcome.update(phase="interrupted", error=str(error))
        raise
    finally:
        outcome["removed_bytes"] = sum(row["identity"][2] for row in outcome["removed"])
        json.dump(outcome, report, indent=2, allow_nan=False)
        report.write("\n")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, default=CAMPAIGN)
    parser.add_argument("--compact-root", type=Path)
    parser.add_argument("--report", type=Path, required=True, help="New JSON report in campaign/retention or the workspace")
    parser.add_argument("--representative-speed", type=float, action="append", default=[],
                        help="Keep both additional archival tiers for this speed")
    parser.add_argument("--apply-plan", type=Path, help="Apply only the supplied unchanged dry-run plan")
    args = parser.parse_args()
    require(os.name == "nt", "Wide archive retention runs on Windows")
    root = args.campaign.resolve(strict=True)
    require(root == args.campaign.absolute() == CAMPAIGN.absolute(), "Expected the fixed wide archive path")
    compact_root = confined(root, args.compact_root.resolve(strict=True) if args.compact_root
                            else root / "compact_training")
    require(compact_root == root / "compact_training", "Expected the wide archive's dedicated compact root")
    report_path = args.report.absolute()
    if report_path.is_relative_to(root):
        require(report_path.parent == confined(root, "retention") and report_path.suffix == ".json",
                "Place an in-archive report under campaign/retention")
    require(report_path.parent.resolve(strict=True) == report_path.parent, "Report parent resolves to a different path")
    with supervisor_lock(root):
        if args.apply_plan:
            require(not args.representative_speed, "Representative speeds come from the approved plan")
            plan = read(args.apply_plan)
            require(plan.get("schema") == SCHEMA, "Expected a wide retention dry-run plan")
            verified = build_plan(root, compact_root, plan["representative_speeds_m_s"])
            require(plan == verified, "Approved dry-run plan changed; review a fresh plan")
            with report_path.open("x", encoding="utf-8") as report:
                apply_plan(root, verified, report)
        else:
            result = build_plan(root, compact_root, args.representative_speed)
            with report_path.open("x", encoding="utf-8") as report:
                json.dump(result, report, indent=2, allow_nan=False)
                report.write("\n")
    print(args.report)


if __name__ == "__main__":
    main()
