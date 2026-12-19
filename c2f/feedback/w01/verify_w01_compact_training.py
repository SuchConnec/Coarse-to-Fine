"""Compare native and compact W01 donors on every GP training row and frozen export."""

from argparse import ArgumentParser
import hashlib
from pathlib import Path

import numpy as np

from compact_w01_donor import compact_case_dir, is_compact_case
from fit_w01_grid_conditional_force_gp import (
    BIN, UPDATE, CHUNK, ProgressClock, fill_training_rows, read_donor, read_full_donor, read_json,
    sha256, speed_case, training_layout, write_status,
)


def compare_native_samples(original, compact, speed):
    """Check every recorded XY sample, bin and native map for a new training speed."""
    a = read_full_donor(original, "C64R1", Path("."), speed)
    b = read_donor(compact, "C64R1", Path("."), speed)
    manifest_path = compact_case_dir(compact, speed) / "manifest.json"
    packed = read_json(manifest_path)
    native, _, _, moving = a.reference
    packed_xy, _, _, outer = b.reference
    slots = np.flatnonzero(moving["role"] == 1)
    if (len(native) != len(packed_xy) or not np.array_equal(moving[slots], outer)
            or not np.array_equal(a.dofs, b.dofs) or not np.array_equal(a.target_nodes, b.target_nodes)
            or not np.array_equal(a.curve, b.curve) or a.scales != b.scales
            or a.last_time_s != b.last_time_s or a.provenance["artifacts"] != packed["source_artifacts"]):
        raise ValueError("Native and compact case layout, provenance, drive or clocks differ")
    hashes = [hashlib.sha256(), hashlib.sha256()]
    for start in range(0, len(native), CHUNK):
        rows = slice(start, start + CHUNK)
        for digest, block in zip(hashes, (native[rows][:, slots, :2], packed_xy[rows])):
            digest.update(np.ascontiguousarray(block, dtype="<f8"))
    same_positions = hashes[0].digest() == hashes[1].digest()
    same_bins = np.array_equal(a.bins, b.bins)
    return dict(passed=bool(same_positions and same_bins), speed_m_s=speed,
                compact_manifest=str(manifest_path), compact_manifest_sha256=sha256(manifest_path),
                positions_shape=packed_xy.shape, complete_bins_shape=b.bins.shape,
                all_position_rows_bitwise_identical=same_positions, all_bins_identical=same_bins,
                native_rows_sha256=hashes[0].hexdigest(), compact_rows_sha256=hashes[1].hexdigest(),
                native_nine_files_bytes=sum(v["size_bytes"] for v in a.provenance["artifacts"].values()),
                compact_bytes=sum(p.stat().st_size for p in manifest_path.parent.iterdir()),
                last_complete_training_update_s=a.last_time_s)


def compare_rows(original, compact, native_fit):
    baseline = read_json(native_fit)
    if baseline["grid"] != "C64R1" or baseline["heldout_data_opened"] is not False:
        raise ValueError("Expected a C64R1 training-only fit")
    gains = read_json(Path(baseline["gain_source"]["path"]))
    beta = gains["linear_gp_beta_q_s2"], gains["linear_gp_beta_v_s1"]
    end = baseline["phase_support_extent_s"][1]
    phase = UPDATE * np.arange(round(end/UPDATE) + 1)
    if phase[-1] != end or BIN != 2*UPDATE:
        raise ValueError("Unexpected phase grid")
    report = dict(native_fit=str(native_fit), native_fit_sha256=sha256(native_fit),
                  source_root=str(original.resolve()), compact_root=str(compact.resolve()), grid="C64R1",
                  rows_per_speed=len(phase), donors={})
    for speed in baseline["training_speeds_m_s"]:
        case = speed_case(speed)
        if original.resolve() == compact.resolve() or not is_compact_case(compact/"cases"/case):
            raise ValueError(f"Expected separate native and compact training inputs for {case}")
        a = read_full_donor(original, "C64R1", Path("."), speed)
        b = read_donor(compact, "C64R1", Path("."), speed)
        archived = next(row for row in baseline["donors"] if row["speed_m_s"] == speed)
        for key, info in archived["artifacts"].items():
            if a.provenance["artifacts"][key]["sha256"] != info["sha256"]:
                raise ValueError(f"Reference source changed: {case}/{key}")
        if not np.array_equal(a.bins, b.bins) or a.last_time_s != b.last_time_s:
            raise ValueError(f"Force bins or usable horizon differ: {case}")
        wheel, mass, anchor, clocks = training_layout([a, b], phase, ProgressClock(*a.curve.T),
                                                      baseline["canonical_phase_speed_m_s"])
        width = len(wheel) + 2*len(anchor)
        hashes = [hashlib.sha256(), hashlib.sha256()]
        for start in range(0, len(phase), CHUNK):
            stop = min(start+CHUNK, len(phase))
            for donor, (times, boundaries), digest in zip((a, b), clocks, hashes):
                rows = np.empty((stop-start, width), dtype="<f8")
                fill_training_rows(rows, donor, times[start:stop], boundaries, wheel, mass, anchor, beta)
                if not np.isfinite(rows).all():
                    raise ValueError(f"Nonfinite training features for {case}")
                digest.update(rows)
        pair = [h.hexdigest() for h in hashes]
        package = compact_case_dir(compact, speed)
        report["donors"][case] = dict(
            native_cells=a.provenance["native_label_cells"], feature_columns=width,
            compact_manifest_sha256=sha256(package / "manifest.json"),
            native_nine_files_bytes=sum(row["size_bytes"] for row in archived["artifacts"].values()),
            compact_bytes=sum(p.stat().st_size for p in package.rglob("*") if p.is_file()),
            native_rows_sha256=pair[0], compact_rows_sha256=pair[1], bitwise_identical=pair[0] == pair[1])
        print(f"{case}: {len(phase)} x {width} rows; equal={pair[0] == pair[1]}", flush=True)
    return report


def compare(original, compact, native_fit, compact_fit, row_report=None):
    baseline, candidate = map(read_json, (native_fit, compact_fit))
    for field in ("grid", "training_speeds_m_s", "heldout_speeds_m_s", "canonical_phase_speed_m_s",
                  "phase_support_extent_s", "config", "features_per_row", "heldout_data_opened"):
        if baseline[field] != candidate[field]:
            raise ValueError(f"Different GP setup: {field}")
    if baseline["gain_source"]["sha256"] != candidate["gain_source"]["sha256"]:
        raise ValueError("Expected the original frozen PD gains")
    report = compare_rows(original, compact, native_fit) if row_report is None else read_json(row_report)
    if (report["native_fit_sha256"] != sha256(native_fit) or Path(report["source_root"]) != original.resolve()
            or Path(report["compact_root"]) != compact.resolve()
            or set(report["donors"]) != {speed_case(s) for s in baseline["training_speeds_m_s"]}):
        raise ValueError("Training-row comparison belongs to another dataset or frozen cohort")
    for donor in candidate["donors"]:
        speed = donor["speed_m_s"]
        manifest_hash = sha256(compact_case_dir(compact, speed) / "manifest.json")
        if (report["donors"][speed_case(speed)]["compact_manifest_sha256"] != manifest_hash
                or donor["compact_manifest_sha256"] != manifest_hash):
            raise ValueError(f"Training-row comparison differs from the fitted donor: {speed}")
    report.update(compact_fit=str(compact_fit), compact_fit_sha256=sha256(compact_fit), exports={})
    for case, expected in baseline["cases"].items():
        actual = candidate["cases"][case]
        rows = {}
        for key in ("nominal_model", *expected["members"]):
            old = expected["nominal_model"] if key == "nominal_model" else expected["members"][key]
            new = actual["nominal_model"] if key == "nominal_model" else actual["members"][key]
            path = Path(new["path"])
            digest = sha256(path)
            rows[key] = dict(bytes=path.stat().st_size, native_sha256=old["sha256"], compact_sha256=digest,
                             bitwise_identical=(digest == old["sha256"] == new["sha256"]
                                                and path.stat().st_size == old["size_bytes"] == new["size_bytes"]))
        report["exports"][case] = rows
    report["passed"] = (all(row["bitwise_identical"] for row in report["donors"].values())
                        and all(row["bitwise_identical"] for rows in report["exports"].values() for row in rows.values()))
    return report


if __name__ == "__main__":
    args = ArgumentParser(description=__doc__)
    for key in ("source-root", "compact-root", "report"):
        args.add_argument("--"+key, type=Path, required=True)
    group = args.add_mutually_exclusive_group(required=True)
    group.add_argument("--native-fit", type=Path)
    group.add_argument("--native-speed", type=float, help="Compare all native position samples of a single speed")
    args.add_argument("--compact-fit", type=Path)
    args.add_argument("--row-report", type=Path, help="Reuse a completed row comparison of these exact package manifests")
    cfg = args.parse_args()
    if cfg.native_speed is not None:
        if cfg.compact_fit or cfg.row_report:
            args.error("Single-speed native samples are checked independently of fitted exports")
        result = compare_native_samples(cfg.source_root, cfg.compact_root, cfg.native_speed)
    elif cfg.compact_fit is None:
        if cfg.row_report:
            args.error("--row-report is used with --compact-fit")
        result = compare_rows(cfg.source_root, cfg.compact_root, cfg.native_fit)
        result["passed"] = all(row["bitwise_identical"] for row in result["donors"].values())
    else:
        result = compare(cfg.source_root, cfg.compact_root, cfg.native_fit, cfg.compact_fit, cfg.row_report)
    cfg.report.parent.mkdir(parents=True, exist_ok=True)
    write_status(cfg.report, result)
    print(f"Training and model parity: {result['passed']} ({cfg.report})")
    raise SystemExit(0 if result["passed"] else 1)
