"""Report reclaimed NTFS allocation only for fully journaled, absent W01 training files."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from cleanup_training import CANON, REPORT, OPS, HERE, digest, exact_local, journal_flags, read, read_donor, require
from run_reference_feedback import write_status


def summarize():
    plan, plan_hash = read(REPORT), digest(REPORT)
    allocation = read(HERE / "cleanup_allocation.json")
    require(allocation["snapshot_sha256"] == plan_hash, "Allocation snapshot is for another inventory")
    physical = {row["ntfs_id"]: row for row in allocation["files"]}
    totals = Counter()
    by_case = {}
    for group in plan["candidate_file_groups"]:
        source = physical[group["ntfs_id"]]
        require(source["case"] == group["case"] and source["member"] == group["member"]
                and source["bytes"] == group["size"], "Mismatch between physical file and planned removal")
        for value in group["paths"]:
            path = exact_local(value)
            _, done = journal_flags(plan_hash, path)
            record = read(done)
            require(not path.exists() and record["file_id"] == source["ntfs_id"]
                    and record["sha256"] == group["sha256"] and record["path"] == str(path)
                    and record["plan_sha256"] == plan_hash,
                    f"Removal has no matching completed transaction: {path}")
        case = group["case"]
        counts = dict(physical_files=1, retired_names=len(group["paths"]), file_bytes=source["bytes"],
                      released_allocation_bytes=source["allocated_bytes"])
        totals.update(counts)
        by_case.setdefault(case, Counter()).update(counts)
    for case, row in plan["accepted_cases"].items():
        require(case in by_case and by_case[case]["physical_files"] == 2, f"Incomplete case {case}")
        donor = read_donor(CANON, "C64R1", Path("."), row["speed_m_s"])
        manifest = exact_local(Path(row["canonical_compact"]) / "manifest.json")
        require(Path(donor.provenance["compact_manifest"]) == manifest,
                f"Normal GP training reader opened a different source for {case}")
        del donor
        for field in ("retained_exact_r2_source", "retained_r2_audit"):
            require(exact_local(row[field]["path"]).is_file(), f"Lost retained {case}/{field}")
        require(exact_local(row["preserved_probe_states"]).is_file(), f"Lost prescribed probe states for {case}")
        for group in row["groups"]:
            if group["kind"] in {"labels_r1/correction_native.bin", "preserve_native_probe_capture", "preserve_r2_source"}:
                require(all(exact_local(path).is_file() for path in group["expected_links"]),
                        f"Missing retained higher-rate or R2 source for {case}")
    observers = plan["protected_state_path_examples_and_observer_index"]
    for value in observers:
        require(exact_local(value).is_file(), f"Missing indexed historical state or contact history: {value}")
    return dict(passed=True, inventory_sha256=plan_hash, journal=str(OPS / plan_hash),
                verified_observer_paths=len(observers), verified_normal_gp_reads=len(by_case),
                cases=by_case, totals=dict(totals), verified_training_speeds=len(by_case))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=HERE / "cleanup_completed.json")
    args = parser.parse_args()
    report = summarize()
    write_status(args.report, report)
    print(report["totals"], flush=True)
