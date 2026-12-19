"""Package the held-out F2 trajectory for W01 oracle rollout comparisons only."""

import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from run_reference_feedback import sha256
from w01_speed_step_artifacts import binary_output


NATIVE_STEP = 0.5e-6
UPDATE_STEP = 1e-6
END_S = 0.09
CELLS = 180000
RECORDS = CELLS // 2
NODES = 403
ACTIVE_COORDS = 256
GP_HEADER = struct.Struct("<8siiqddd")
F2_HEADER = struct.Struct("<8siiqq")
CLOCK_TOL_S = 1e-12


def free_coordinates(nominal_path, nominal_sha):
    if sha256(nominal_path) != nominal_sha:
        raise ValueError("The training-only nominal model differs from its receipt")
    with nominal_path.open("rb") as nominal:
        header = struct.Struct("<8siiq")
        if header.unpack(nominal.read(header.size)) != (b"W01NGP1\0", NODES, 257, CELLS // 4):
            raise ValueError("Expected the 90 ms W01 nominal model and its coordinate order")
        dof = struct.Struct("<iiiid")
        coordinates = [(node, axis) for node, _, axis, role, _ in
                       dof.iter_unpack(nominal.read(257 * dof.size)) if role == 1]
    if len(set(coordinates)) != ACTIVE_COORDS or len(coordinates) != ACTIVE_COORDS:
        raise ValueError("Expected 256 distinct free wheel components in the W01 nominal model")
    return coordinates


def build_oracle_target(scoring_archive: Path, models: Path, output: Path) -> dict:
    """Use the F2 old-half-step state with the original gains and 1 us update clock."""
    score = json.loads((scoring_archive / "receipt.json").read_text(encoding="utf-8"))
    fit = json.loads((models / "fit_receipt.json").read_text(encoding="utf-8"))
    if (score["purpose"] != "heldout_offline_scoring_only" or not score["independent_audit"]["passed"]
            or score["independent_audit"]["sha256"] != score["target_sha256"]
            or (score["dt_s"], score["end_s"], score["native_cells"]) != (NATIVE_STEP, END_S, CELLS)
            or fit["schema"] != "w01_speed_surrogates_v1" or fit["prediction_speed_m_s"] != 1.95
            or tuple(row["speed_m_s"] for row in fit["training"]) != (1.90, 2.00)
            or (fit["native_step_s"], fit["feedback_update_s"], fit["end_s"], fit["native_cells"])
            != (NATIVE_STEP, UPDATE_STEP, END_S, CELLS)):
        raise ValueError("Expected the frozen W01 speed split and audited held-out 0.5 us truth")
    if output.exists():
        raise FileExistsError(output)

    nominal_sha = fit["models"]["nominal"]["sha256"]
    coordinates = free_coordinates(models / "w01_nominal_gp.bin", nominal_sha)
    truth_path = scoring_archive / "target.bin"
    forecast_path = models / "w01_gp_model.bin"
    with truth_path.open("rb") as truth, forecast_path.open("rb") as forecast:
        truth_header = truth.read(F2_HEADER.size)
        if F2_HEADER.unpack(truth_header) != (b"W01NAT2\0", NODES, 193, CELLS + 1, CELLS):
            raise ValueError("Unexpected held-out F2 target extent or header")
        node = struct.Struct("<iidd")
        nodes_header = truth.read(NODES * node.size)
        nodes = [(node_id, role) for node_id, role, _, _ in node.iter_unpack(nodes_header)]
        moving = {node_id: slot for slot, (node_id, _) in enumerate((n, r) for n, r in nodes if r != 0)}
        free = {(node_id, axis) for node_id, role in nodes if role == 1 for axis in (0, 1)}
        if len(nodes) != NODES or len(moving) != 193 or free != set(coordinates):
            raise ValueError("F2 and nominal GP disagree on free wheel coordinates")
        slots, axes = map(np.asarray, zip(*[(moving[node_id], axis) for node_id, axis in coordinates]))

        header = forecast.read(GP_HEADER.size)
        magic, total, ncoords, frames, update_s, beta_q, beta_v = GP_HEADER.unpack(header)
        if ((magic, total, ncoords, frames, update_s) != (b"W01GPA1\0", NODES, ACTIVE_COORDS, RECORDS, UPDATE_STEP)
                or (beta_q, beta_v) != (fit["beta_position_s_inv2"], fit["beta_velocity_s_inv"])
                or not np.isfinite([beta_q, beta_v]).all()):
            raise ValueError("The feedback header disagrees with the frozen training-only fit")

        model_width = 1 + 3 * ncoords
        model_record_bytes = 8 * model_width
        truth_dtype = np.dtype([("cycle", "<i4"), ("clock", "<f8", (8,)),
                                ("node", "<f8", (len(moving), 6))])
        if (truth_path.stat().st_size != F2_HEADER.size + NODES * node.size + (CELLS + 1) * truth_dtype.itemsize
                or forecast_path.stat().st_size != GP_HEADER.size + RECORDS * model_record_bytes):
            raise ValueError("Unexpected F2 or forecast model file size")

        truth_digest = hashlib.sha256(truth_header + nodes_header)
        forecast_digest = hashlib.sha256(header)
        oracle_digest = hashlib.sha256(header)
        clock_error = 0.0
        q = slice(1, 1 + ncoords)
        v = slice(1 + ncoords, 1 + 2 * ncoords)
        output.parent.mkdir(parents=True, exist_ok=True)
        with binary_output(output) as oracle:
            oracle.write(header)
            for start in range(0, RECORDS, 512):
                stop = min(start + 512, RECORDS)
                count = stop - start
                raw_truth = truth.read(2 * count * truth_dtype.itemsize)
                raw_forecast = forecast.read(count * model_record_bytes)
                truth_digest.update(raw_truth)
                forecast_digest.update(raw_forecast)
                source = np.frombuffer(raw_truth, dtype=truth_dtype)[::2]
                prior = np.frombuffer(raw_forecast, dtype="<f8").reshape(-1, model_width)
                cycle = 2 * np.arange(start, stop)
                time = prior[:, 0]
                if (not np.array_equal(source["cycle"], cycle) or not np.isfinite(prior).all()
                        or not np.isfinite(source["clock"]).all() or np.any(prior[:, v.stop:])
                        or not np.all(source["clock"][:, 1] == np.where(cycle == 0, 0., NATIVE_STEP))
                        or not np.all(source["clock"][:, 2] == NATIVE_STEP)):
                    raise ValueError("Unexpected F2 clocks or nonzero bias in the frozen forecast model")
                clock_error = max(clock_error, float(np.max(np.abs(time - source["clock"][:, 0]))),
                                  float(np.max(np.abs(time - cycle * NATIVE_STEP))))
                oracle_block = np.zeros((count, model_width), dtype="<f8")
                oracle_block[:, 0] = time
                oracle_block[:, q] = source["node"][:, slots, axes]
                oracle_block[:, v] = source["node"][:, slots, axes + 2]
                if not np.isfinite(oracle_block).all():
                    raise ValueError("Nonfinite held-out F2 position or velocity")
                raw = oracle_block.tobytes()
                oracle.write(raw)
                oracle_digest.update(raw)

            truth_digest.update(truth.read(truth_dtype.itemsize))
            forecast_sha = forecast_digest.hexdigest()
            if (clock_error > CLOCK_TOL_S or truth_digest.hexdigest() != score["target_sha256"]
                    or forecast_sha != fit["models"]["feedback"]["sha256"]):
                raise ValueError("The oracle inputs failed their archived hash or clock checks")

    return {"purpose": "heldout_oracle_rollout_only", "path": str(output), "sha256": oracle_digest.hexdigest(),
            "frames": frames, "update_s": update_s, "beta_position_s_inv2": beta_q, "beta_velocity_s_inv": beta_v,
            "target_sha256": score["target_sha256"], "forecast_model_sha256": forecast_sha,
            "nominal_model_sha256": nominal_sha, "max_clock_error_s": clock_error,
            "scope": "Held-out F2 positions and native old-half-step velocities. Original forecast clock and gains, zero bias."}
