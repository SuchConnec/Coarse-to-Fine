"""Read-only inventory of W01. The only output is this run's D-drive JSON."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path


HERE = Path(__file__).resolve().parent
BASE = Path("F:/Coarse-to-Fine/W01-C2F")
OLD = BASE / "direct_intercept_speed_cohort_20261125_r02"
PILOT = BASE / "direct_intercept_speed_stage1_20261125_r01"
EXT = BASE / "c64r1_speed_extension_20261127_r01"
R2 = BASE / "speed_reference_pd_20261125_01"
CANON = BASE / "c64r1_compact_training_v01"
REPORT = HERE / "cleanup_inventory.json"
TARGET = "target_r1_025/w01_target.bin"
BINS = "force_bins_r1/avg2us/interval_table.npz"
NATIVE = "labels_r1/correction_native.bin"
R2TARGET = "target_r2_025/w01_target.bin"
TRAIN9 = (TARGET, "target_r1_025/target_audit.json", NATIVE, "labels_r1/independent_audit.json",
          BINS, "force_bins_r1/labels.json", "coarse_r1/CONTACT_0000.rad", "coarse_r1/geometry.json",
          "coarse_r1/node_mapping.csv")


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(path):
    with Path(path).open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
        return h.hexdigest()


def require(test, message):
    if not test:
        raise ValueError(message)


def object_id(stat):
    require(stat.st_ino and stat.st_dev and stat.st_nlink > 0, "Missing NTFS file identity")
    return f"{stat.st_dev:x}-{stat.st_ino:x}"


def stamp(path):
    stat = path.stat()
    return dict(id=object_id(stat), size=stat.st_size, mtime_ns=stat.st_mtime_ns, links=stat.st_nlink)


def file_path(root, name, rel):
    return root / "cases" / name / rel


def exact_local(path, root=BASE):
    path = Path(path)
    require(path.is_absolute() and path.is_relative_to(root) and path.resolve(strict=False) == path,
            f"Indirect or foreign path: {path}")
    for item in (path, *path.parents):
        if item.exists():
            require(not (item.lstat().st_file_attributes & 0x400), f"Reparse path: {item}")
        if item == root:
            break
    return path


def passed(report):
    return report.get("passed") is True and bool(report.get("checks")) and all(
        value is True for value in report["checks"].values())


def r2_survivor(name, target):
    source = Path(target["source_target"]["path"])
    audit = Path(target["source_audit"]["path"])
    reference = HERE.parents[2] / "FEM/v016_learning/wheel_obstacle_w01/reference_v03/replay_native_v02/full_target_exact_constraints_01"
    if name == "speed_2p00" and source == reference / "w01_target.bin" and audit == reference / "target_audit.json":
        require(digest(audit) == target["source_audit"]["sha256"], "Original 2 m/s target receipt changed")
        original = read(audit)
        require(original["passed"] and original["sha256"] == target["source_target"]["sha256"], "Wrong D origin")
        source = file_path(PILOT, name, R2TARGET)
        audit = source.parent / "target_audit.json"
    else:
        exact_local(audit)
        require(digest(audit) == target["source_audit"]["sha256"], f"Wrong R2 audit: {name}")
    exact_local(source)
    exact_local(audit)
    survivor = read(audit)
    require(survivor["passed"] is True and survivor["active_dofs"] == 257 and
            survivor["sha256"] == target["source_target"]["sha256"] and
            survivor["bytes"] == target["source_target"]["bytes"] == source.stat().st_size,
            f"Wrong R2 survivor: {name}")
    return source, audit, survivor


def manifests():
    old, ext, pilot = [read(r / "manifest.json") for r in (OLD, EXT, PILOT)]
    require(old["schema"] == "w01-intercept-speed-cohort-v2" and old["grid"] == ext["grid"] == "C64R1"
            and set(old["training_speeds_m_s"]) == set(ext["inherited_training_speeds_m_s"])
            and len(set(old["training_speeds_m_s"])) == 33 and len(set(pilot["training_speeds_m_s"])) == 5
            and digest(OLD / "manifest.json") == ext["previous_manifest_sha256"], "Unexpected donor/split manifests")
    return old, ext, pilot


def cases():
    old, ext, pilot = manifests()
    selected = {row["speed_m_s"] for p in (EXT / "selections").glob("batch_*.json")
                for row in read(p).get("selected", []) if isinstance(row, dict) and "speed_m_s" in row}
    role_exclusions = set(old["development_speeds_m_s"] + old["test_speeds_m_s"] +
                          ext["development_speeds_m_s"] + ext["expansion_test_speeds_m_s"])
    result = {}
    for name, info in ext["cases"].items():
        speed = info["speed_m_s"]
        if speed in role_exclusions or info["role"] != "train":
            continue
        if speed in old["training_speeds_m_s"]:
            require(old["cases"][name]["role"] == "train", f"Wrong old role: {name}")
            roots = [OLD, EXT]
            source = OLD
            require(Path(ext["reused_sources"][name]["source"]) == file_path(OLD, name, ""), f"Wrong parent: {name}")
            if speed in pilot["training_speeds_m_s"]:
                require(pilot["cases"][name]["role"] == "train" and Path(old["reused_sources"][name]["source"])
                        == file_path(PILOT, name, ""), f"Wrong pilot source: {name}")
                source = PILOT
                roots.insert(0, PILOT)
        elif speed in selected and speed in ext["candidate_training_speeds_m_s"]:
            roots = [EXT]
            source = EXT
            if not file_path(EXT, name, "force_bins_r1/labels.json").is_file():
                continue
        else:
            continue
        result[name] = (speed, source, roots)
    return result


def proof(name, speed, source, roots):
    case = file_path(source, name, "")
    target = read(case / TRAIN9[1])
    label = read(case / TRAIN9[3])
    bins = read(case / TRAIN9[5])["avg2us"]
    inner = read(case / "labels_r1/label_audit.json")
    require(passed(target) and passed(label) and speed == target["speed_m_s"] == label["speed_m_s"]
            and target["active_dofs"] == label["active_dofs"] == bins["active_dofs"] == 129
            and target["sha256"] == label["target"]["sha256"] == bins["target_sha256"]
            and inner["force_table_sha256"] == label["labels"]["sha256"] == bins["source_sha256"]
            and bins["averaging_interval_s"] == 2e-6
            and target["capture_cells"] == bins["native_cells"] == label["native_cells"]
            and Path(target["target"]) == case / TARGET and Path(label["labels"]["path"]) == case / NATIVE
            and Path(bins["interval_table"]["path"]) == case / BINS, f"Broken native target/label/bin chain: {name}")
    for k, rel in (("target", TRAIN9[1]), ("label", "labels_r1/label_audit.json")):
        require(digest(case / rel) == label["prior_receipts"][k]["sha256"], f"Broken prior audit: {name}/{rel}")
    source_r2 = target["source_target"]
    r2, r2rece, r2audit = r2_survivor(name, target)
    probe = exact_local(label["capture"]["capture"])
    require(probe.is_relative_to(case) and probe.name == "w01_probe_capture.bin" and probe.is_file()
            and probe.stat().st_size == label["capture"]["capture_bytes"]
            and inner["capture_sha256"] == label["capture"]["sha256"]
            and label["actual_saved_probe_pose"]["passed"] and (probe.parent / "selected_states.bin").is_file(),
            f"Original probe/state chain is incomplete: {name}")
    groups = []
    for member, checksum, size in ((TARGET, target["sha256"], target["bytes"]),
                                   (BINS, bins["interval_table"]["sha256"], bins["interval_table"]["bytes"]),
                                   (NATIVE, label["labels"]["sha256"], inner["force_table_bytes"])):
        paths = [exact_local(file_path(root, name, member)) for root in roots]
        stamps = [stamp(p) for p in paths]
        require(all(s == stamps[0] for s in stamps) and size == stamps[0]["size"], f"Unexpected inherited aliases: {paths}")
        groups.append(dict(kind=member, sha256=checksum, expected_links=[str(p) for p in paths], **stamps[0]))
    for member in TRAIN9:
        physical = {stamp(exact_local(file_path(root, name, member)))["id"] for root in roots}
        require(len(physical) == 1, f"Inherited original differs: {name}/{member}")
    for kind, path, checksum in (("preserve_r2_source", r2, source_r2["sha256"]),
                                 ("preserve_native_probe_capture", probe, label["capture"]["sha256"])):
        groups.append(dict(kind=kind, sha256=checksum, expected_links=[str(path)], **stamp(path)))
    for folder in case.glob("target_projected*"):
        candidate = folder / "w01_target.bin"
        if candidate.is_file():
            receipt = folder / "target_audit.json"
            record = read(receipt) if receipt.is_file() else {}
            bound = (record.get("sha256") == r2audit.get("source_sha256") and bool(record.get("sha256"))
                     and r2audit.get("active_components_preserved_bitwise") is True)
            groups.append(dict(kind="preserve_prepatch_projection", expected_links=[str(candidate)],
                               sha256=record.get("sha256"), linked_to_r2_audit=bound, **stamp(candidate)))
    return dict(speed_m_s=speed, source_case=str(case), legacy_roots=[str(r) for r in roots],
                canonical_compact=str(file_path(CANON, name, "compact_r1")), label_cells=label["native_cells"],
                last_capture_s=target["last_capture_tt_s"], groups=groups,
                preserved_probe_states=str(probe.parent / "selected_states.bin"),
                original_r2_source=source_r2, retained_exact_r2_source=dict(path=str(r2), sha256=r2audit["sha256"]),
                retained_r2_audit=dict(path=str(r2rece), sha256=digest(r2rece)),
                audit_sha256={rel: digest(case / rel) for rel in (TRAIN9[1],TRAIN9[3],TRAIN9[5])})


def file_survey(root, ids):
    roots, known_paths, trajectories, excluded, errors = {}, defaultdict(list), [], [], []
    def inaccessible(error):
        errors.append(dict(path=str(error.filename), reason=str(error)))

    for directory, dirs, files in os.walk(root, onerror=inaccessible):
        current = Path(directory)
        project = current.relative_to(root).parts[:1]
        top = project[0] if project else "."
        stats = roots.setdefault(top, dict(files=0, apparent_bytes=0, states_files=0))
        allowed = []
        for name in dirs:
            path = current / name
            if path.lstat().st_file_attributes & 0x400:
                excluded.append(str(path))
            else:
                allowed.append(name)
        dirs[:] = allowed
        for name in files:
            path = current / name
            try:
                info = path.lstat()
                if info.st_file_attributes & 0x400:
                    excluded.append(str(path))
                    continue
                stats["files"] += 1
                stats["apparent_bytes"] += info.st_size
                key = object_id(info)
                if key in ids:
                    known_paths[key].append(str(path))
                if name in {"selected_states.bin", "panel_history.csv", "actual_force.bin", "w01_feedback_actual.bin"}:
                    stats["states_files"] += 1
                    trajectories.append(str(path))
            except OSError as error:
                inaccessible(error)
    return roots, known_paths, trajectories, excluded, errors


def inventory():
    rows = {name: proof(name, *args) for name, args in cases().items()}
    ids = {group["id"] for row in rows.values() for group in row["groups"]}
    roots, paths, states, reparse, errors = file_survey(BASE, ids)
    require(not any(Path(error["path"]).is_relative_to(r / "cases") for error in errors for r in (OLD, EXT, PILOT)),
            f"Inaccessible entries in any donor source: {errors}")
    counts, logical, unique = Counter(), Counter(), Counter()
    by_id = set()
    proposals = []
    for name, row in rows.items():
        for group in row["groups"]:
            ident = group["id"]
            actual = sorted(paths[ident], key=str.casefold)
            group["observed_links_in_w01"] = actual
            group["all_links_enumerated"] = len(actual) == group["links"]
            exclusive = ({Path(p) for p in actual} == {Path(p) for p in group["expected_links"]}
                         and group["all_links_enumerated"])
            group["exclusive_to_declared_aliases"] = exclusive
            kind = group["kind"]
            counts[kind] += 1
            logical[kind] += group["size"] * len(group["expected_links"])
            if ident not in by_id:
                unique[kind] += group["size"]
                by_id.add(ident)
            if kind in {TARGET, BINS} and exclusive:
                proposals.append(dict(case=name, member=kind, sha256=group["sha256"], ntfs_id=ident,
                                      size=group["size"], mtime_ns=group["mtime_ns"],
                                      paths=group["expected_links"], canonical=row["canonical_compact"]))
    old, ext, pilot = manifests()
    external = read(R2 / "dataset.json")
    return dict(schema="w01-c64r1-conservative-migration-inventory-v1",
                snapshot_utc=datetime.now(timezone.utc).isoformat(), data_root=str(BASE),
                canonical_root=str(CANON), mode="report_only",
                unique_donors=len(rows), accepted_cases=rows, candidate_file_groups=proposals,
                candidate_unique_file_bytes=sum(r["size"] for r in proposals),
                groups_by_kind=counts, apparent_candidate_and_retained_bytes_by_kind=logical,
                unique_file_bytes_by_kind=unique, all_project_file_metadata=roots,
                protected_state_path_examples_and_observer_index=states,
                protected_reparse_entries=reparse,
                protected_inaccessible_entries=errors,
                scope_of_project_counts="Counts cover accessible non-reparse entries only. Exact allowlist exclusivity "
                    "is established per file by matching the complete observed alias set to the NTFS hard-link count.",
                protected_policy="Every path outside the two exact training members is retained, including raw coarse/fine, "
                    "closed-loop fields, probe force/cell records and sampled state, all native 0.25 us force labels, "
                    "257-DOF R2 and prepatch projections, unopened/failed training, all original receipts, heldouts and development.",
                scope_notes="A compact package stores selected outer-node XY and force bins. Future coarse-state pairing "
                    "requires original coarse/fine or closed-loop trajectories, their physical clocks and ID mappings. "
                    "Reconstructing R1 as a byte-identical restriction also requires the retained full R2 target.",
                protected_roles=dict(old_development=old["development_speeds_m_s"], old_final=old["test_speeds_m_s"],
                    pilot_development=pilot["development_speeds_m_s"],pilot_final=pilot["test_speeds_m_s"],
                    expansion_development=ext["development_speeds_m_s"],expansion_final=ext["expansion_test_speeds_m_s"]),
                protected_c64r2_data=dict(dataset=str(R2 / "dataset.json"), cases=external["cases"]),
                extension_status=read(EXT / "expansion_status.json"), retained_dependencies=[
                    "No unlink before all legacy training roots can load and verify the canonical compact package.",
                    "Staging's inherited checks and resume must support the compact donor under the predecessor and expansion roots.",
                    "Scoring must continue to consume preserved raw coarse/fine and its own scoring targets.",
                    "All training cases require local compact and original-byte survival or exact recovery proof."])


if __name__ == "__main__":
    out = inventory()
    require(not REPORT.exists(), "Preserve this inventory snapshot; never overwrite a cleanup plan.")
    with REPORT.open("x", encoding="utf-8") as stream:
        json.dump(out, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(out["unique_donors"], len(out["candidate_file_groups"]), out["candidate_unique_file_bytes"], REPORT)
