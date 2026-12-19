"""Prepare predictions for an interior W01 speed using the two frozen endpoints."""

from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import fit_w01_speed_surrogates as fit
from run_reference_feedback import write_status


DEFAULT_TRAINING_ROOT = fit.W01_OUTPUT / "multicase_speed_01_retry01"


def fit_holdout_models(training_root, output, speed_m_s, end_ms=90.0):
    """Export nominal force and position feedback goals without a held-out F2 run."""
    training_root, output = Path(training_root).resolve(), Path(output).resolve()
    baseline_path = training_root / "speed_1p95_models/fit_receipt.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    if (baseline["schema"] != "w01_speed_surrogates_v1"
            or tuple(case["speed_m_s"] for case in baseline["training"]) != fit.TRAINING_SPEEDS):
        raise ValueError("The archived model receipt does not describe the frozen W01 speed endpoints")
    if not fit.TRAINING_SPEEDS[0] < speed_m_s < fit.TRAINING_SPEEDS[1]:
        raise ValueError("The held-out W01 speed must be strictly between 1.90 and 2.00 m/s")
    if output.exists():
        raise FileExistsError(f"Select a new model output directory: {output}")

    gains = json.loads(fit.BETA_RECEIPT.read_text(encoding="utf-8"))
    beta = (gains["linear_gp_beta_q_s2"], gains["linear_gp_beta_v_s1"])
    if beta != (baseline["beta_position_s_inv2"], baseline["beta_velocity_s_inv"]):
        raise ValueError("The archived W01 feedback gains have changed")
    deck_receipt = fit.model_receipt(fit.SOURCE_DECK)
    gain_receipt = fit.model_receipt(fit.BETA_RECEIPT)
    for key, current in (("drive_deck", deck_receipt), ("feedback_beta_training", gain_receipt)):
        if current["sha256"] != baseline[key]["sha256"]:
            raise ValueError(f"The archived W01 {key} has changed")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="w01_speed_models_", dir=output.parent) as temporary:
        staging = Path(temporary) / "models"
        receipt = fit.fit_speed_surrogates(fit.training_cases(training_root), speed_m_s, staging,
                                           fit.read_drive_curve(fit.SOURCE_DECK), beta, end_s=end_ms * 1e-3)
        for old, new in zip(baseline["training"], receipt["training"]):
            for key in ("target", "nominal_bins"):
                if old[key]["sha256"] != new[key]["sha256"]:
                    raise ValueError(f"The {new['speed_m_s']:.2f} m/s training {key} has changed")
        receipt.update(drive_deck=deck_receipt, feedback_beta_training=gain_receipt,
                       frozen_split_receipt=fit.model_receipt(baseline_path),
                       data_scope="F2 training endpoints only. No held-out F2 force or trajectory.")
        for model in receipt["models"].values():
            model["path"] = str(output / Path(model["path"]).name)
        write_status(staging / "fit_receipt.json", receipt)
        if output.exists():
            raise FileExistsError(f"Prediction models already exist: {output}")
        staging.rename(output)
    return receipt


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--training-root", type=Path, default=DEFAULT_TRAINING_ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--speed-m-s", type=float, required=True)
    parser.add_argument("--end-ms", type=float, default=90.0)
    args = parser.parse_args()
    result = fit_holdout_models(args.training_root, args.output, args.speed_m_s, args.end_ms)
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
