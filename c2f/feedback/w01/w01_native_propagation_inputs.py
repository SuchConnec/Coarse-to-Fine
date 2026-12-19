"""Freeze paired native W01 inputs from the existing 1.865 m/s wide GP pilot."""

from argparse import ArgumentParser
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

import numpy as np

from run_contact_stability_bound import DOF
from run_gp_reference_baseline import MODEL_HEADER, read_json
from score_w01_radial_grid import WINDOWS, outer_ids, read_metadata


W01 = Path("F:/Coarse-to-Fine/W01-C2F")
PILOT = W01 / "c64r1_wide_gp_pilot20_20261206_r01"
LEGACY = W01 / "direct_intercept_speed_cohort_20261125_r02" / "cases" / "speed_1p865"
MODEL = PILOT / "models" / "speed_1p865" / "models"
TARGET = LEGACY / "scoring_halfstep_90ms" / "target.bin"
ARCHIVED_LANE = PILOT / "rollouts" / "speed_1p865" / "explicit_reference"
SPEED = 1.865
TRAINING = (0.5, 1.0, 1.4, 1.5, 1.6, 1.7, 1.805, 1.9, 2.0, 2.105,
            2.16, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 2.9, 3.0)
LANES = {
    "oracle_reference": (True, 0.0),
    "plus_quarter": (True, 0.25),
    "minus_quarter": (True, -0.25),
    "plus_eighth": (True, 0.125),
    "minus_eighth": (True, -0.125),
    "gp_only": (False, 0.0),
    "gp_only_plus_eighth": (False, 0.125),
    "gp_only_minus_eighth": (False, -0.125),
}
ATOL_S = 1e-12
NATIVE_STEP_S = 0.5e-6
UPDATE_S = 1e-6
FRAMES = 90_000
AXES = 128
BLOCK = 1024
NOMINAL_HEADER = struct.Struct("<8siiq")
TARGET_HEADER = struct.Struct("<8siiqq")
NODE = np.dtype([("id", "<i4"), ("role", "<i4"), ("q0", "<f8", 2)])


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_exact(source, count):
    data = source.read(count)
    if len(data) != count:
        raise ValueError(f"Truncated frozen input: {getattr(source, 'name', 'binary stream')}")
    return data


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def frozen_models():
    shared_file = PILOT / "models" / "shared_fit.json"
    shared = read_json(shared_file)
    fit_path = MODEL / "fit_receipt.json"
    fit_bytes = fit_path.read_bytes()
    fit = json.loads(fit_bytes)
    case = shared["cases"]["speed_1p865"]
    require(shared["heldout_data_opened"] is False
            and tuple(shared["training_speeds_m_s"]) == tuple(fit["training_speeds_m_s"]) == TRAINING
            and tuple(shared["heldout_speeds_m_s"]) == (SPEED, 2.035)
            and fit["heldout_speed_m_s"] == SPEED and fit["grid"] == "C64R1"
            and fit["native_step_s"] == NATIVE_STEP_S and fit["feedback_step_s"] == UPDATE_S
            and fit["nominal_bin_s"] == 2e-6 and fit["end_s"] == 0.09
            and fit["nominal_model"] == case["nominal_model"] and fit["members"] == case["members"]
            and digest(fit_bytes) == case["fit_receipt_sha256"],
            "The archived model no longer matches the frozen 20-donor holdout")
    nominal_path = MODEL / "w01_nominal_gp.bin"
    nominal = nominal_path.read_bytes()
    expected = fit["nominal_model"]
    require(Path(expected["path"]) == nominal_path and len(nominal) == expected["size_bytes"]
            and digest(nominal) == expected["sha256"], "The nominal carrier changed")
    require(NOMINAL_HEADER.unpack_from(nominal) == (b"W01NGP1\0", 339, 129, 45_000),
            "Unexpected W01 nominal carrier dimensions")
    mapping = nominal[NOMINAL_HEADER.size:NOMINAL_HEADER.size+129*DOF.itemsize]
    dofs = np.frombuffer(mapping, dtype=DOF)
    axes = dofs[dofs["role"] == 1]
    require(digest(mapping) == fit["force_mapping_sha256"] and len(axes) == AXES
            and np.isfinite(axes["mass"]).all() and (axes["mass"] > 0).all(),
            "The ordered positive-mass wheel DOFs changed")
    return fit, nominal, axes


def target_mapping(nodes, axes):
    r1 = outer_ids(read_metadata(LEGACY / "coarse_r1"))
    r2 = outer_ids(read_metadata(LEGACY / "coarse_r2"))
    angular = dict(zip(r1, r2))
    require(set(zip(axes["id"], axes["axis"])) == {(node, axis) for node in r1 for axis in (0, 1)},
            "Nominal mapping must contain XY exactly once on each R1 outer node")
    moving = nodes[nodes["role"] != 0]
    slots = {node: offset for offset, node in enumerate(moving["id"])}
    indices = np.array([slots[angular[node]] for node in axes["id"]])
    require(len(slots) == len(moving) and np.all(moving["role"][indices] == 1),
            "R2 outer material nodes are missing from the active F2 projection")
    return indices, axes["axis"], moving["q0"][indices, axes["axis"]]


def process_rows(affine, target, lanes, mapping, masses, beta, input_hash, target_hash):
    ind, axis, anchor = mapping
    target_row = np.dtype([("cycle", "<i4"), ("clock", "<f8", 8), ("state", "<f8", (193, 6))])
    row_bytes = 8 * (1 + 3*AXES)
    q_slice, v_slice, offset_slice = slice(1, 129), slice(129, 257), slice(257, 385)
    sums = {name: np.zeros(3) for name in WINDOWS}
    for start in range(0, FRAMES, BLOCK):
        stop = min(FRAMES, start + BLOCK)
        count = stop - start
        body = read_exact(affine, count * row_bytes)
        raw = read_exact(target, 2 * count * target_row.itemsize)
        input_hash.update(body)
        target_hash.update(raw)
        gp = np.frombuffer(body, dtype="<f8").reshape(count, 385)
        records = np.frombuffer(raw, dtype=target_row)
        np.testing.assert_array_equal(records["cycle"], np.arange(2*start, 2*stop))
        np.testing.assert_allclose(records["clock"][:, 0], NATIVE_STEP_S*records["cycle"], rtol=0, atol=ATOL_S)
        np.testing.assert_array_equal(records["clock"][:, 2], np.full(2*count, NATIVE_STEP_S))
        np.testing.assert_array_equal(records["clock"][:, 1], np.where(records["cycle"] == 0, 0., NATIVE_STEP_S))
        even = records[::2]
        np.testing.assert_allclose(gp[:, 0], even["clock"][:, 0], rtol=0, atol=ATOL_S)
        q = even["state"][:, ind, axis]
        v = even["state"][:, ind, axis+2]
        require(np.isfinite(gp).all() and np.isfinite(q).all() and np.isfinite(v).all(),
                "Nonfinite reference or affine GP values")
        if start == 0:
            np.testing.assert_allclose(gp[0, q_slice], anchor, rtol=0, atol=1e-12)
            np.testing.assert_allclose(q[0], anchor, rtol=0, atol=1e-12)
        dq, dv = gp[:, q_slice]-q, gp[:, v_slice]-v
        change_accel = -beta[0]*dq - beta[1]*dv
        change_force = change_accel * masses
        for name, (first, end) in WINDOWS.items():
            lo, hi = max(first, start)-start, min(end, stop)-start
            if hi > lo:
                keep = slice(lo, hi)
                sums[name] += [np.sum(array[keep]**2) for array in (dq, dv, change_force)]
        for name, (stream, sha) in lanes.items():
            pd, alpha = LANES[name]
            if pd:
                changed = gp.copy()
                changed[:, q_slice] = q if alpha == 0. else q + alpha*dq
                changed[:, v_slice] = v if alpha == 0. else v + alpha*dv
                packed = changed.tobytes()
            elif alpha:
                changed = gp.copy()
                changed[:, offset_slice] += alpha*change_accel
                packed = changed.tobytes()
            else:
                packed = body
            stream.write(packed)
            sha.update(packed)
    ghost = read_exact(target, target_row.itemsize)
    target_hash.update(ghost)
    tail = np.frombuffer(ghost, dtype=target_row)[0]
    require(tail["cycle"] == 2*FRAMES and abs(tail["clock"][0] - 0.09) <= ATOL_S
            and not affine.read(1) and not target.read(1), "Invalid 90 ms ghost or input extent")
    return sums


def metrics(sums, reference_alpha, forcing_alpha):
    result = {}
    for name, (first, stop) in WINDOWS.items():
        count = stop-first
        q, v, f = np.sqrt(sums[name] / (count*64))
        result[name] = dict(frames=count, position_rms_um=float(abs(reference_alpha)*q*1e6),
                            velocity_rms_m_s=float(abs(reference_alpha)*v),
                            force_node_vector_rms_n=float(abs(forcing_alpha)*f),
                            force_component_rms_n=float(abs(forcing_alpha)*f/np.sqrt(2)))
    return result


def prepare(output: Path) -> dict:
    output = Path(output).resolve()
    require(not any(output.is_relative_to(path.resolve()) for path in (PILOT, LEGACY)),
            "Use an isolated output outside both original archives")
    output.mkdir(parents=True, exist_ok=True)
    final = output / "inputs"
    receipt_path = output / "propagation_inputs.json"
    require(not final.exists() and not receipt_path.exists(), "Select a new propagation input destination")
    fit, nominal, axes = frozen_models()
    truth_receipt = read_json(TARGET.with_name("receipt.json"))
    audit = truth_receipt["independent_audit"]
    require(audit["passed"] is True and all(audit["checks"].values())
            and truth_receipt["target_sha256"] == audit["sha256"]
            and truth_receipt["dt_s"] == NATIVE_STEP_S and truth_receipt["native_cells"] == 2*FRAMES,
            "Expected the complete audited native half-step truth")
    beta = fit["beta_position_s_inv2"], fit["beta_velocity_s_inv"]
    require(all(np.isfinite(beta)) and max(beta) < 0., "Invalid original fixed PD coefficients")
    affine_path = MODEL / "explicit_reference.bin"
    expected_affine = fit["members"]["explicit_reference"]
    require(Path(expected_affine["path"]) == affine_path
            and affine_path.stat().st_size == expected_affine["size_bytes"] == MODEL_HEADER.size+FRAMES*385*8
            and TARGET.stat().st_size == audit["bytes"],
            "Frozen affine model or F2 target does not match its archived extent")

    with TemporaryDirectory(prefix=".propagation-inputs-", dir=output) as temp:
        stage = Path(temp) / "inputs"
        streams = {}
        nominal_anchor = None
        with ExitStack() as stack:
            affine = stack.enter_context(affine_path.open("rb"))
            target = stack.enter_context(TARGET.open("rb"))
            gp_header = read_exact(affine, MODEL_HEADER.size)
            truth_header = read_exact(target, TARGET_HEADER.size)
            require(MODEL_HEADER.unpack(gp_header) == (b"W01GPA1\0", 339, AXES, FRAMES, UPDATE_S, *beta)
                    and TARGET_HEADER.unpack(truth_header) == (b"W01NAT2\0", 403, 193, 2*FRAMES+1, 2*FRAMES),
                    "The archived affine or scoring target header changed")
            node_bytes = read_exact(target, 403*NODE.itemsize)
            mapping = target_mapping(np.frombuffer(node_bytes, dtype=NODE), axes)
            source_hash = hashlib.sha256(gp_header)
            truth_hash = hashlib.sha256(truth_header + node_bytes)
            for name, (pd, _) in LANES.items():
                folder = stage / name / "models"
                folder.mkdir(parents=True)
                carrier = folder / "w01_nominal_gp.bin"
                if nominal_anchor is None:
                    nominal_anchor = carrier
                    carrier.write_bytes(nominal)
                else:
                    os.link(nominal_anchor, carrier)
                header = MODEL_HEADER.pack(b"W01GPA1\0", 339, AXES, FRAMES, UPDATE_S,
                                           *(beta if pd else (0., 0.)))
                stream = stack.enter_context((folder / "explicit_reference.bin").open("xb"))
                stream.write(header)
                streams[name] = stream, hashlib.sha256(header)
            sums = process_rows(affine, target, streams, mapping, axes["mass"], beta, source_hash, truth_hash)
            require(source_hash.hexdigest() == expected_affine["sha256"]
                    and truth_hash.hexdigest() == truth_receipt["target_sha256"],
                    "Frozen explicit prediction or F2 truth failed its archive hash")
        lane_receipts = {}
        for name, (pd, alpha) in LANES.items():
            folder = final / name / "models"
            model_hash = streams[name][1].hexdigest()
            gains = beta if pd else (0., 0.)
            carrier_artifact = dict(fit["nominal_model"], path=str(folder / "w01_nominal_gp.bin"))
            affine_artifact = dict(path=str(folder / "explicit_reference.bin"),
                                   sha256=model_hash, size_bytes=expected_affine["size_bytes"])
            training_receipt = {key: value for key, value in fit.items() if key != "same_state_force_difference_n"}
            training_receipt.update(nominal_model=carrier_artifact, members={"explicit_reference": affine_artifact},
                                    beta_position_s_inv2=gains[0], beta_velocity_s_inv=gains[1],
                                    propagation_preparation=dict(lane=name, forcing_alpha=alpha, pd_enabled=pd))
            save(stage / name / "models" / "fit_receipt.json", training_receipt)
            ref_alpha = alpha if pd else 1.
            lane_receipts[name] = dict(models=str(folder), model_sha256=model_hash, alpha=alpha,
                                       reference_alpha=ref_alpha, forcing_alpha=alpha, pd_enabled=pd,
                                       beta_position_s_inv2=gains[0], beta_velocity_s_inv=gains[1],
                                       windows=metrics(sums, ref_alpha, alpha))
        receipt = dict(
            schema="w01-native-propagation-inputs-v1", speed_m_s=SPEED,
            training_speeds_m_s=list(TRAINING), heldout_data_opened_for_fit=False,
            archived_alpha1_lane=str(ARCHIVED_LANE), archived_alpha1_affine=str(affine_path),
            archived_alpha1_sha256=expected_affine["sha256"], f2_scoring_target=str(TARGET),
            archived_fit_receipt=str(MODEL / "fit_receipt.json"),
            archived_fit_receipt_sha256=digest((MODEL / "fit_receipt.json").read_bytes()),
            f2_scoring_target_sha256=truth_receipt["target_sha256"],
            nominal_model_sha256=fit["nominal_model"]["sha256"],
            native_step_s=NATIVE_STEP_S, observer_clock_stride=2, feedback_step_s=UPDATE_S,
            gp_reference_residual=metrics(sums, 1., 1.), lanes=lane_receipts,
            model_sha256={name: lane["model_sha256"] for name, lane in lane_receipts.items()},
        )
        staged_receipt = Path(temp) / receipt_path.name
        save(staged_receipt, receipt)
        stage.rename(final)
        staged_receipt.rename(receipt_path)
    return receipt


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.output)
    print(args.output / "propagation_inputs.json")


if __name__ == "__main__":
    main()
