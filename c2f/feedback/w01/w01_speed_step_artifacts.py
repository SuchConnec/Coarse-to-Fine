"""Restagger the held-out W01 feedback and offline truth onto a 1 µs integrator."""

from argparse import ArgumentParser
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import struct

import numpy as np

from prepare_w01_speed_target import HALF_STEP, native_times
from run_reference_feedback import sha256, write_status


STEP = 1e-6
END_S = 0.09
CELLS = 90000
GP_HEADER = struct.Struct("<8siiqddd")
TARGET_HEADER = struct.Struct("<8siiqq")
COORDINATES = 256
ROWS_PER_BLOCK = 512


@contextmanager
def binary_output(destination):
    if destination.exists():
        raise FileExistsError(destination)
    partial = destination.with_suffix(".part")
    with partial.open("xb") as stream:
        try:
            yield stream
        except BaseException:
            stream.close()
            partial.unlink()
            raise
    partial.rename(destination)


def feedback_model_1us(source, destination, source_sha):
    """Preserve the learned goal positions and form the new old-half-step velocities."""
    width = 1 + 3 * COORDINATES
    row_bytes = 8 * width
    max_clock_error = 0.
    times = native_times(CELLS, STEP)
    with source.open("rb") as incoming:
        header = incoming.read(GP_HEADER.size)
        if len(header) != GP_HEADER.size:
            raise ValueError("Truncated archived W01 feedback header")
        magic, total, coordinates, frames, update_s, beta_q, beta_v = GP_HEADER.unpack(header)
        if ((magic, total, coordinates, frames, update_s) != (b"W01GPA1\0", 403, COORDINATES, CELLS, STEP)
                or source.stat().st_size != GP_HEADER.size + CELLS * row_bytes
                or not all(map(math.isfinite, (beta_q, beta_v)))):
            raise ValueError("Expected the 90 ms, 1 µs update, training-only W01 feedback model")
        source_hash, output_hash = hashlib.sha256(header), hashlib.sha256(header)
        previous_q = None
        positions = slice(1, 1 + coordinates)
        velocities = slice(1 + coordinates, 1 + 2 * coordinates)
        with binary_output(destination) as stream:
            stream.write(header)
            for start in range(0, CELLS, ROWS_PER_BLOCK):
                stop = min(CELLS, start + ROWS_PER_BLOCK)
                raw = incoming.read((stop - start) * row_bytes)
                if len(raw) != (stop - start) * row_bytes:
                    raise ValueError("Truncated archived W01 feedback rows")
                source_hash.update(raw)
                block = np.frombuffer(raw, dtype="<f8").reshape((-1, width)).copy()
                if not np.isfinite(block).all() or np.any(block[:, 1 + 2 * coordinates:]):
                    raise ValueError("Expected finite learned goal rows with zero feedback bias")
                max_clock_error = max(max_clock_error, float(np.max(np.abs(block[:, 0] - times[start:stop]))))
                position = block[:, positions]
                block[1:, velocities] = (position[1:] - position[:-1]) / STEP
                block[0, velocities] = 0. if previous_q is None else (position[0] - previous_q) / STEP
                previous_q = position[-1].copy()
                raw = block.tobytes()
                stream.write(raw)
                output_hash.update(raw)
            if source_hash.hexdigest() != source_sha or max_clock_error > 1e-12:
                raise ValueError("Archived feedback model failed hash or phase verification")
    return {"path": str(destination), "sha256": output_hash.hexdigest(), "source_sha256": source_sha,
            "records": CELLS, "update_s": STEP, "max_engine_phase_error_s": max_clock_error,
            "goal_positions_preserved": True, "first_old_halfstep_velocity_zero": True,
            "scope": "Training-only feedback. Original phase, goal positions, gains and zero bias preserved."}


def scoring_target_1us(source, destination, source_sha):
    """Decimate offline truth positions and reconstruct both staggered velocities."""
    if sha256(source) != source_sha:
        raise ValueError("Archived offline held-out truth failed hash verification")
    with source.open("rb") as incoming:
        prefix = incoming.read(TARGET_HEADER.size)
        if len(prefix) != TARGET_HEADER.size:
            raise ValueError("Truncated archived W01 truth header")
        magic, nodes, moving, frames, captures = TARGET_HEADER.unpack(prefix)
        if (magic, nodes, moving, frames, captures) != (b"W01NAT2\0", 403, 193, 2 * CELLS + 1, 2 * CELLS):
            raise ValueError("Expected the archived 90 ms W01 0.5 µs offline truth")
        node_header = incoming.read(24 * nodes)
    dtype = np.dtype([("cycle", "<i4"), *[(key, "<f8") for key in
                     ("tt", "dt1", "dt2", "theta_q", "theta_vminus", "theta_vplus", "omega_minus", "omega_plus")],
                     ("data", "<f8", (moving, 6))])
    offset = TARGET_HEADER.size + len(node_header)
    if len(node_header) != 24 * nodes or source.stat().st_size != offset + frames * dtype.itemsize:
        raise ValueError("Archived W01 offline truth has the wrong extent")
    truth = np.memmap(source, dtype=dtype, mode="r", offset=offset, shape=(frames,))[::2]
    time = native_times(CELLS + 1, STEP)
    if not time[-2] <= END_S < time[-1]:
        raise ValueError("Unexpected 90 ms coverage of the accumulated 1 µs clock")
    header = TARGET_HEADER.pack(magic, nodes, moving, CELLS + 1, CELLS) + node_header
    digest = hashlib.sha256(header)
    max_source_clock_error = 0.
    with binary_output(destination) as stream:
        stream.write(header)
        for start in range(0, CELLS + 1, ROWS_PER_BLOCK):
            stop = min(CELLS + 1, start + ROWS_PER_BLOCK)
            index = np.arange(start, stop)
            block = truth[start:stop].copy()
            if (not np.array_equal(block["cycle"], 2 * index)
                    or not np.all(block["dt1"] == np.where(index == 0, 0., HALF_STEP))
                    or not np.all(block["dt2"] == HALF_STEP)
                    or not all(np.isfinite(block[key]).all() for key in dtype.names)):
                raise ValueError("Archived W01 truth does not follow the audited 0.5 µs clock")
            max_source_clock_error = max(max_source_clock_error, float(np.max(np.abs(block["tt"] - time[start:stop]))))
            positions = block["data"][:, :, :2]
            block["data"][:, :, 2:4] = (positions - truth["data"][np.maximum(0, index - 1), :, :2]) / STEP
            block["data"][:, :, 4:6] = (truth["data"][np.minimum(CELLS, index + 1), :, :2] - positions) / STEP
            block["cycle"], block["tt"] = index, time[start:stop]
            block["dt1"], block["dt2"] = np.where(index == 0, 0., STEP), STEP
            raw = block.tobytes()
            stream.write(raw)
            digest.update(raw)
        if max_source_clock_error > 1e-12:
            raise ValueError("Archived W01 truth and 1 µs clocks disagree")
    return {"purpose": "heldout_offline_scoring_only", "path": str(destination), "sha256": digest.hexdigest(),
            "target_sha256": digest.hexdigest(), "source_sha256": source_sha, "native_cells": CELLS,
            "dt_s": STEP, "end_s": END_S, "ghost_position_time_s": float(time[-1]),
            "max_source_clock_error_s": max_source_clock_error,
            "scope": "Offline-only 1 µs scorer clock, positions retained and linear velocities restaggered."}


def prepare(campaign, output):
    models = campaign / "speed_1p95_models"
    score = campaign / "speed_1p95/scoring_halfstep_90ms"
    fit_receipt = json.loads((models / "fit_receipt.json").read_text(encoding="utf-8"))
    score_receipt = json.loads((score / "receipt.json").read_text(encoding="utf-8"))
    if (fit_receipt["schema"] != "w01_speed_surrogates_v1" or fit_receipt["prediction_speed_m_s"] != 1.95
            or tuple(row["speed_m_s"] for row in fit_receipt["training"]) != (1.90, 2.00)
            or fit_receipt["native_step_s"] != HALF_STEP or fit_receipt["feedback_update_s"] != STEP
            or fit_receipt["end_s"] != END_S or fit_receipt["native_cells"] != 2 * CELLS
            or score_receipt["purpose"] != "heldout_offline_scoring_only"
            or score_receipt["dt_s"] != HALF_STEP or score_receipt["native_cells"] != 2 * CELLS
            or score_receipt["end_s"] != END_S or not score_receipt["independent_audit"]["passed"]):
        raise ValueError("Expected the frozen training split and independently audited 90 ms held-out truth")
    output.mkdir(parents=True, exist_ok=True)
    feedback = feedback_model_1us(models / "w01_gp_model.bin", output / "w01_gp_model_1us.bin",
                                  fit_receipt["models"]["feedback"]["sha256"])
    target = scoring_target_1us(score / "target.bin", output / "target_1us.bin", score_receipt["target_sha256"])
    receipt = {"schema": "w01_speed_step_artifacts_v1", "native_cells": CELLS, "dt_s": STEP,
               "end_s": END_S, "feedback": feedback, "scoring_target": target,
               "nominal_model_sha256": fit_receipt["models"]["nominal"]["sha256"]}
    write_status(output / "receipt.json", receipt)
    return receipt


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.campaign.resolve(), args.output.resolve()), indent=2))
