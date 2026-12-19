"""Fit paired causal affine-in-state recovery GPs for the local W01 experiment."""
import json
from pathlib import Path
import struct

import numpy as np

from run_reference_feedback import sha256, write_status
from w01_recovery_labels import load_training_window
from w01_recovery_scoring import STEP, STRIDE
from w01_speed_step_artifacts import binary_output


MODEL_HEADER = struct.Struct("<8siiqqdd")
MODEL_ROW = np.dtype([("cycle", "<i4"), ("time", "<f8"), ("bias", "<f8", (256,))])
STATE_SCALE = np.array([1e-8, 1e-3])
STATE_RIDGE = 1e-8
PHASE_LENGTH_S = 4e-6
PHASE_NUGGET = 1e-9


def phase_posterior(time_s, along_acceleration):
    distance = abs(time_s[:, None] - time_s) * (np.sqrt(3.0) / PHASE_LENGTH_S)
    kernel = (1.0 + distance) * np.exp(-distance)
    covariance = kernel + PHASE_NUGGET * np.eye(len(time_s))
    return kernel @ np.linalg.solve(covariance, along_acceleration)


def state_posterior(x, y):
    # Bayesian linear regression is the posterior mean of a linear-kernel GP.
    # The magnitude of STATE_RIDGE is the noise/prior variance ratio in the
    # two standardized coordinates. All 256 force coordinates share two gains.
    x = x.reshape(-1, 2)
    singular = np.linalg.svd(x, compute_uv=False)
    coefficients = np.linalg.solve(x.T @ x + STATE_RIDGE * np.eye(2), x.T @ y.ravel())
    return coefficients / STATE_SCALE, singular


def export_model(path, cycles, bias, gains):
    start, stop = int(cycles[0]), int(cycles[-1]) + STRIDE
    if (start % STRIDE or not np.array_equal(cycles, np.arange(start, stop, STRIDE))
            or bias.shape != (len(cycles), 256) or not np.isfinite(bias).all()
            or not np.isfinite(gains).all()):
        raise ValueError("Invalid recovery GP update grid or coefficients")
    rows = np.empty(len(cycles), dtype=MODEL_ROW)
    rows["cycle"], rows["time"], rows["bias"] = cycles, cycles * STEP, bias
    with binary_output(path) as stream:
        stream.write(MODEL_HEADER.pack(b"W01RGP1\0", 403, 256, start, stop, *gains))
        stream.write(rows.tobytes())
    return {
        "filename": path.name, "sha256": sha256(path), "first_cycle": start, "stop_cycle": stop,
        "updates": len(cycles), "size_bytes": path.stat().st_size,
        "beta_q_s2": float(gains[0]), "beta_v_s1": float(gains[1]),
    }


def fit_models(archive, nominal_path, output):
    """Fit the same kernel with and without native paired recovery observations."""
    archive, nominal_path, output = map(Path, (archive, nominal_path, output))
    output.mkdir(parents=True, exist_ok=True)
    receipt_path = output / "fit_receipt.json"
    paths = {arm: output / (arm + ".bin") for arm in ("along", "recovery")}
    for path in (*paths.values(), receipt_path):
        if path.exists():
            raise FileExistsError(path)

    data = load_training_window(archive, nominal_path)
    time_s, q, v, force, mass = (data[key] for key in ("time_s", "q", "v", "force", "mass"))
    acceleration = force / mass
    state = np.stack((q, v), axis=-1)
    # Represent the phase function at the actual unperturbed coarse state.
    # This induces zero information about same-phase state sensitivity from A.
    # In B, force and state differences at each phase are additional observations.
    delta_state = state[1:] - state[0]
    delta_acceleration = acceleration[1:] - acceleration[0]
    x = delta_state / STATE_SCALE
    gain, singular = state_posterior(x, delta_acceleration)
    if singular[-1] <= 1e-6 * singular[0]:
        raise ValueError("The pilot does not resolve both standardized state directions")
    along = phase_posterior(time_s, acceleration[0])
    shared = {"along": np.zeros(2), "recovery": gain}
    models, diagnostics = {}, {}
    delta_force = force[1:] - force[0]
    informative = np.max(np.abs(delta_force), axis=(0, 2)) > 1e-5
    if not np.any(informative):
        raise ValueError("The archive has no informative force differences")
    for arm, coefficients in shared.items():
        bias = along - state[0] @ coefficients
        models[arm] = export_model(paths[arm], data["cycles"], bias, coefficients)
        response_error = (delta_state @ coefficients) * mass - delta_force
        early = response_error[:, informative]
        reconstructed = (bias[None] + state @ coefficients) * mass
        diagnostics[arm] = {
            "on_track_force_rms_n_component": float(np.sqrt(np.mean((reconstructed[0] - force[0])**2))),
            "informative_paired_force_difference_rms_n_component": float(np.sqrt(np.mean(early**2))),
            "paired_force_difference_max_abs_n": float(np.max(np.abs(response_error))),
        }

    plus_only, _ = state_posterior(x[0], delta_acceleration[0])
    negative_reconstruction = (delta_state[1] @ plus_only) * mass - delta_force[1]
    receipt = {
        "protocol": "Same state/phase GP, same unperturbed coarse recovery observations, and only B sees "
                    "matched signed force differences from the recovery branches. No F2 trajectory supplied to the fit.",
        "scope": "2.00 m/s local identification and replay only. The phase-specific force intercept is fitted at "
                 "the training speed. Neither the force intercept nor the gains were validated at a new speed.",
        "teacher": "Correction forces logged by the audited fixed-gain exact-reference recovery pilot.",
        "state_inputs": ["coarse pre-step position", "coarse old half-step velocity", "clock"],
        "start_speed_m_s": data["speed_m_s"],
        "archive_score_sha256": data["score_sha256"],
        "nominal_sha256": sha256(nominal_path),
        "first_cycle": int(data["cycles"][0]),
        "stop_cycle": int(data["cycles"][-1]) + STRIDE,
        "rows_per_branch": len(time_s),
        "informative_frames": int(informative.sum()),
        "informative_coordinates": int(np.sum(np.max(np.abs(delta_force), axis=(0, 1)) > 1e-5)),
        "force_difference_threshold_n": 1e-5,
        "excitation_singular_values": singular.tolist(),
        "phase_length_s": PHASE_LENGTH_S,
        "phase_nugget": PHASE_NUGGET,
        "state_scales_m_m_s": STATE_SCALE.tolist(),
        "state_ridge": STATE_RIDGE,
        "models": models,
        "diagnostics": diagnostics,
        "plus_only_slope_negative_difference_max_abs_n": float(np.max(np.abs(negative_reconstruction))),
    }
    write_status(receipt_path, receipt)
    return receipt


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("nominal", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(fit_models(args.archive, args.nominal, args.output), indent=2))
