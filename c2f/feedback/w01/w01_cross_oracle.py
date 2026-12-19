"""Prepare held-out W01 nominal-force inputs for offline crossover diagnostics."""

import hashlib
import json
from pathlib import Path
import struct
import tempfile

import numpy as np

import fit_w01_speed_surrogates as transfer
import run_w01_speed_references as references
import train_w01_autonomous_gp as nominal
from run_reference_feedback import sha256, write_status


TEST_CASE = "speed_1p95"
SCOPE = "heldout_offline_diagnostic_only"
COUNT = round(transfer.END_S / nominal.BIN_S)
# Capture the cell centered at 90 ms so that the bin ending at 90 ms has
# its full impulse. Stop between observations to avoid rounding a cycle.
PROBE_CELLS = round(transfer.END_S / references.DT) + 1
PROBE_END_S = transfer.END_S + references.DT / 2
TARGET_HEADER = struct.Struct("<8siiqq")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def copy_target_prefix(source, destination, expected_sha256, cells):
    """Keep unchanged native records and one ghost position for the crop."""
    with source.open("rb") as original:
        header = original.read(TARGET_HEADER.size)
        magic, nodes, moving, records, capture = TARGET_HEADER.unpack(header)
        offset = TARGET_HEADER.size + 24 * nodes
        width = 68 + 48 * moving
        if ((magic, nodes, moving) != (b"W01NAT2\0", 403, 193)
                or records != capture + 1 or not 1 < cells <= capture
                or source.stat().st_size != offset + width * records):
            raise ValueError("Unexpected extent of the audited held-out quarter-step target")
        remaining = offset - TARGET_HEADER.size + width * (cells + 1)
        digest = hashlib.sha256(header)
        with destination.open("xb") as cropped:
            cropped.write(TARGET_HEADER.pack(magic, nodes, moving, cells + 1, cells))
            for block in iter(lambda: original.read(4 * 1024 * 1024), b""):
                digest.update(block)
                if remaining:
                    copied = min(remaining, len(block))
                    cropped.write(block[:copied])
                    remaining -= copied
        if remaining or digest.hexdigest() != expected_sha256:
            raise ValueError("Held-out F2 source target differs from the archived audit")


def predicted_forces(path, mapping, count):
    """Decode the frozen W01NGP1 using the production kernel and bin index."""
    force = np.empty((count, nominal.FORCE_DOF))
    with path.open("rb") as model:
        if nominal.HEADER.unpack(model.read(nominal.HEADER.size)) != (
                nominal.MODEL_MAGIC, nominal.NODES, nominal.FORCE_DOF, count
        ) or model.read(len(mapping)) != mapping:
            raise ValueError("Frozen predicted nominal model has a different DOF or bin mapping")
        period, span_count = struct.unpack("<dq", model.read(16))
        if period != nominal.BIN_S or not 0 < span_count <= count:
            raise ValueError("Frozen predicted nominal model uses a different force clock")
        previous = 0
        for _ in range(span_count):
            start, stop, first, stride, support = nominal.SEGMENT_HEADER.unpack(
                model.read(nominal.SEGMENT_HEADER.size)
            )
            if not (start == previous < stop <= count and 0 <= first <= start
                    and 0 < stride <= nominal.MAX_STRIDE and 0 < support <= count
                    and first + (support - 1) * stride < count):
                raise ValueError("Invalid W01NGP1 segment layout")
            weights = np.fromfile(model, dtype="<f8", count=support * nominal.FORCE_DOF)
            centers = first + stride * np.arange(support)
            segment = nominal.Segment(start, stop, stride, centers, weights.reshape(support, nominal.FORCE_DOF))
            force[start:stop] = nominal.predict(segment, np.arange(start, stop))
            previous = stop
        if previous != count or model.read(1) or not np.isfinite(force).all():
            raise ValueError("Incomplete or invalid predictions from frozen W01NGP1")
    return force


def force_comparison(truth, prediction, mapping):
    bins = np.arange(len(truth))
    impact = (bins >= round(.076 / nominal.BIN_S)) & (bins < round(.088 / nominal.BIN_S))
    impulse_error = nominal.BIN_S * (prediction[impact] - truth[impact]).sum(axis=0)
    dofs = list(nominal.DOF.iter_unpack(mapping))
    axes = np.array([axis for _, _, axis, _, _ in dofs])
    return {
        "all": nominal.metrics(truth, prediction, np.ones(len(truth), dtype=bool)),
        "76_to_88_ms": {
            **nominal.metrics(truth, prediction, impact),
            "per_dof_signed_impulse_error_rms_ns": float(np.sqrt(np.mean(impulse_error**2))),
            "per_dof_signed_impulse_error_peak_abs_ns": float(np.abs(impulse_error).max()),
            "total_signed_impulse_error_xy_ns": [float(impulse_error[axes == axis].sum()) for axis in (0, 1)],
        },
        "scope": "Frozen predicted 2 us force means minus held-out F2-derived 2 us force means. "
                 "Impulse uses signed prediction minus reference sums over the specified bins.",
    }


def prepare_oracle_nominal(repo: Path, campaign: Path, output: Path, cpu: int) -> tuple[Path, dict]:
    references.add_import_paths(repo)
    from audit_native_v02 import audit_target

    heldout = campaign / TEST_CASE
    heldout_status = heldout / "status.json"
    raw = heldout / "coarse_raw"
    source = heldout / "target_native_025/w01_target.bin"
    source_target_audit = source.with_name("target_audit.json")
    frozen = campaign / "speed_1p95_models"
    predicted = frozen / "w01_nominal_gp.bin"
    state = read_json(heldout_status)
    archived = state["stages"]
    target_sha = archived["target_exact_constraints"]["sha256"]
    target_audit = read_json(source_target_audit)
    if (state["phase"] != "complete" or state["config"]["role"] != "heldout"
            or state["config"]["speed_mps"] != transfer.PREDICTION_SPEED
            or state["config"]["native_dt_s"] != references.DT
            or not archived["fine_audit"]["passed"] or not target_audit["passed"]
            or target_audit["sha256"] != target_sha
            or not all(target_audit["checks"].values())):
        raise ValueError("Expected the completed, audited 1.95 m/s held-out quarter-step reference")
    for name, expected in archived["decks"]["coarse_raw"]["input_sha256"].items():
        if sha256(raw / name) != expected:
            raise ValueError(f"Held-out coarse deck differs from its native receipt: {name}")
    expected_prediction_sha = read_json(frozen / "fit_receipt.json")["models"]["nominal"]["sha256"]
    if sha256(predicted) != expected_prediction_sha:
        raise ValueError("Frozen predicted nominal model differs from its fit receipt")
    config = {
        "scope": SCOPE,
        "heldout_scenario": TEST_CASE,
        "heldout_status_sha256": sha256(heldout_status),
        "heldout_target": str(source),
        "heldout_target_sha256": target_sha,
        "heldout_target_audit_sha256": sha256(source_target_audit),
        "coarse_restart_sha256": sha256(raw / references.RESTART),
        "predicted_nominal_sha256": expected_prediction_sha,
        "force_horizon_s": transfer.END_S,
        "probe_end_s": PROBE_END_S,
        "probe_cells": PROBE_CELLS,
        "nominal_bin_s": nominal.BIN_S,
        "cpu": cpu,
    }
    output.mkdir(parents=True, exist_ok=True)
    status = output / "status.json"
    progress = read_json(status) if status.is_file() else {"config": config, "stages": {}}
    if progress["config"] != config:
        raise ValueError(f"Saved oracle nominal progress has different inputs: {status}")

    def stage(key, run):
        if key not in progress["stages"]:
            attempt = Path(tempfile.mkdtemp(prefix=f"{key}-", dir=output))
            progress.update(phase=key, attempt=str(attempt))
            progress.pop("error", None)
            write_status(status, progress)
            print(f"W01 {TEST_CASE} offline oracle nominal: {key} at {attempt}", flush=True)
            try:
                progress["stages"][key] = run(attempt)
            except Exception as error:
                progress.update(phase="failed", failed_stage=key, error=repr(error))
                write_status(status, progress)
                raise
            write_status(status, progress)
        return progress["stages"][key]

    def make_target(attempt):
        path = attempt / "w01_target.bin"
        copy_target_prefix(source, path, target_sha, PROBE_CELLS)
        receipt = audit_target(path, raw)
        if (not receipt["passed"] or receipt["capture_cells"] != PROBE_CELLS
                or not receipt["last_capture_tt_s"] < PROBE_END_S < receipt["ghost_position_tt_s"]):
            raise ValueError("Shortened native target failed the original F2 audit or probe end clock")
        receipt.update(source_sha256=target_sha, purpose=SCOPE)
        write_status(path.with_name("target_audit.json"), receipt)
        return receipt

    def make_probe(attempt):
        folder = attempt / "run"
        receipt = references.capture_probe(repo, raw, Path(target["target"]), folder, cpu,
                                           target["sha256"], end_s=PROBE_END_S)
        return {**receipt, "path": str(folder)}

    def make_labels(attempt):
        folder = attempt / "labels"
        receipt = references.audited_labels(Path(probe["path"]), Path(target["target"]), folder)
        if receipt["native_cells"] != PROBE_CELLS:
            raise ValueError("Held-out native label coverage differs from the probe contract")
        return {**receipt, "native_labels": str(folder / "correction_native.bin")}

    def make_bins(attempt):
        folder = attempt / "force_bins"
        receipt = references.prepare_bins(Path(labels["native_labels"]), folder, labels["sha256"])
        return {**receipt, "bin_table": str(folder / "avg2us/interval_table.npz")}

    def pack_nominal(attempt):
        path = attempt / "w01_nominal_gp.bin"
        bin_table = Path(bins["bin_table"])
        if sha256(bin_table) != bins["bin_table_sha256"]:
            raise ValueError("Audited held-out nominal force bins have changed")
        mapping, rows = nominal.load_dofs(Path(labels["native_labels"]), PROBE_CELLS)
        if rows != PROBE_CELLS:
            raise ValueError("Unexpected number of native held-out labels")
        mean = nominal.load_means(bin_table, COUNT)
        known = np.ones(COUNT, dtype=bool)
        segments, reconstructed = nominal.fit(mean, known, transfer.MAX_RMS_N, transfer.MAX_PEAK_N)
        packing = nominal.score(mean, reconstructed, known)
        if any(score["rmse_n"] > transfer.MAX_RMS_N or score["peak_component_error_n"] > transfer.MAX_PEAK_N
               for score in packing.values()):
            raise ValueError("Oracle nominal compression did not preserve the physical 2 us force bins")
        nominal.export_model(path, mapping, segments, COUNT)
        prediction = predicted_forces(predicted, mapping, COUNT)
        return {**transfer.model_receipt(path), "bins": COUNT, "fit_against_audited_force_bins": packing,
                "frozen_nominal_prediction_vs_heldout_truth": force_comparison(mean, prediction, mapping)}

    target = stage("target", make_target)
    probe = stage("probe", make_probe)
    labels = stage("labels", make_labels)
    bins = stage("bins", make_bins)
    model = stage("model", pack_nominal)
    path = Path(model["path"])
    if path.stat().st_size != model["size_bytes"] or sha256(path) != model["sha256"]:
        raise ValueError("Saved oracle nominal model differs from its audited export")
    progress.update(phase="complete")
    progress.pop("attempt", None)
    progress.pop("failed_stage", None)
    write_status(status, progress)
    return path, {"scope": SCOPE, "status": str(status), "inputs": config,
                  "force_bins": bins, "model": model}
