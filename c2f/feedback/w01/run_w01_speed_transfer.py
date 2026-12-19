"""Run the W01 whole-condition holdout at 1.95 m/s."""
from argparse import ArgumentParser, Namespace
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

from native_autonomous_gp_source import generate_autonomous_gp_source
from run_average6_feedback import AVERAGING, W01_OUTPUT
from run_gp_reference_baseline import BIN_TABLE_SHA, score_observers, verify_model
import run_reference_feedback as replay
import run_w01_autonomous_gp as autonomous


SOURCE_DIR = Path(__file__).resolve().parent
CAMPAIGN = W01_OUTPUT / "multicase_speed_01"
ENGINE = autonomous.DEFAULT_OUTPUT / "build/engine_w01_feedback"
TRAIN_SPEEDS = (1.90, 2.00)
TEST_SPEED = 1.95
TEST_CASE = "speed_1p95"
MODEL_DIR = "speed_1p95_models"
SOLVE_DIR = "speed_1p95_rollout"


def verify_engine(native, engine):
    receipt = autonomous.read_json(engine.with_name("build_receipt.json"))
    if replay.sha256(engine) != receipt["engine_sha256"]:
        raise ValueError("The prior W01 native engine differs from its receipt")
    if replay.sha256(SOURCE_DIR / "feedback.hpp") != receipt["feedback_header_sha256"]:
        raise ValueError("W01 feedback source differs from the prior native engine")
    with TemporaryDirectory(prefix="w01_transfer_engine_") as scratch:
        generated = Path(scratch) / "native_force_feedback.cpp"
        headers = generate_autonomous_gp_source(native / "native_force.cpp", generated)
        if replay.sha256(generated) != receipt["generated_source_sha256"] or any(
            replay.sha256(header) != receipt["additional_source_sha256"].get(header.name)
            for header in headers
        ):
            raise ValueError("Autonomous GP source differs from the prior native engine")
    return receipt["engine_sha256"]


def plan(args):
    native, _, force, target = replay.inputs(args.repo, hashes=False, settings=replay.FULL_SETTINGS)
    bins = AVERAGING / "labels/avg2us/interval_table.npz"
    if replay.sha256(bins) != BIN_TABLE_SHA:
        raise ValueError("The archived W01 nominal-force bins have changed")
    return {"training_speeds_m_s": list(TRAIN_SPEEDS), "heldout_speed_m_s": TEST_SPEED,
            "reference_policy": "Fixed W01 topology, obstacle, load and preload; spin follows speed/radius.",
            "split_policy": "2.00 m/s archived and 1.90 m/s generated labels train both models. Entire 1.95 m/s F2 trajectory is scoring only.",
            "phase_coordinate": "Prescribed longitudinal progress from the known drive schedule; pre-drive data use physical time.",
            "prior_engine_sha256": verify_engine(native, args.engine),
            "archived_training": {"labels": str(force), "target": str(target), "bins": str(bins)},
            "rollout_step_s": autonomous.STEP, "rollout_end_s": autonomous.END_S,
            "outputs": {"campaign": str(args.output), "models": str(args.output / MODEL_DIR),
                        "paired_rollout": str(args.output / SOLVE_DIR)}}


def fit_models(args):
    models = args.output / MODEL_DIR
    receipt = autonomous.read_json(models / "fit_receipt.json")
    if (receipt["schema"] != "w01_speed_surrogates_v1"
            or receipt["prediction_speed_m_s"] != TEST_SPEED
            or tuple(r["speed_m_s"] for r in receipt["training"]) != TRAIN_SPEEDS
            or receipt["native_cells"] != autonomous.CELLS or receipt["end_s"] != autonomous.END_S):
        raise ValueError("The model receipt does not match the frozen W01 speed split")
    nominal = autonomous.nominal_model_info(models / "w01_nominal_gp.bin")
    feedback = verify_model(models / "w01_gp_model.bin", autonomous.CELLS)
    for name, model in (("nominal", nominal), ("feedback", feedback)):
        if model["sha256"] != receipt["models"][name]["sha256"]:
            raise ValueError(f"Changed {name} model after training-only fit")
    return nominal, feedback


def score(args):
    folder = args.output / TEST_CASE / "scoring_halfstep_90ms"
    target = folder / "target.bin"
    receipt = autonomous.read_json(folder / "receipt.json")
    if (receipt["purpose"] != "heldout_offline_scoring_only"
            or replay.sha256(target) != receipt["target_sha256"]):
        raise ValueError("Held-out F2 scoring target differs from the audited offline export")
    output = args.output / SOLVE_DIR
    result = score_observers(output, autonomous.LANES, target_path=target)
    result["predicted_target_vs_heldout_f2"] = score_predicted_target(args.output / MODEL_DIR, target)
    replay.write_status(output / "offline_motion_score.json", result)
    return result


def score_predicted_target(models, target, *, feedback_path=None, score_pd_force=False):
    """Measure reference error and optionally its force effect at an identical coarse state."""
    dof = struct.Struct("<iiiid")
    with (models / "w01_nominal_gp.bin").open("rb") as nominal:
        _, _, count, _ = struct.unpack("<8siiq", nominal.read(24))
        coordinates, masses = [], []
        for node, _, axis, role, mass in dof.iter_unpack(nominal.read(count * dof.size)):
            if role == 1:
                coordinates.append((node, axis))
                masses.append(mass)
    if len(coordinates) != 256 or len(set(coordinates)) != 256:
        raise ValueError("Expected 256 free wheel coordinates in the nominal model")
    if score_pd_force and any(not math.isfinite(mass) or mass <= 0. for mass in masses):
        raise ValueError("Expected finite positive masses for the feedback coordinates")
    if feedback_path is None:
        feedback_path = models / "w01_gp_model.bin"

    with target.open("rb") as truth, feedback_path.open("rb") as forecast:
        magic, nodes, moving, frames, captures = struct.unpack("<8siiqq", truth.read(32))
        if (magic, nodes, moving, frames, captures) != (
            b"W01NAT2\0", 403, 193, autonomous.CELLS + 1, autonomous.CELLS
        ):
            raise ValueError("Expected a 90 ms held-out F2 target at the native rollout cadence")
        moving_ids = []
        for _ in range(nodes):
            node, role, _, _ = struct.unpack("<iidd", truth.read(24))
            if role:
                moving_ids.append(node)
        slots = {node: i for i, node in enumerate(moving_ids)}
        selected = [9 + 6 * slots[node] + axis for node, axis in coordinates]
        fm, fn, nd, rows, update_s, beta_q, beta_v = struct.unpack("<8siiqddd", forecast.read(48))
        if (fm, fn, nd, rows, update_s) != (
            b"W01GPA1\0", nodes, 256, autonomous.CELLS // 2, 2 * autonomous.STEP
        ):
            raise ValueError("Predicted feedback target uses a different clock")
        if score_pd_force and not all(map(math.isfinite, (beta_q, beta_v))):
            raise ValueError("Expected finite position and velocity feedback gains")
        predicted_record = struct.Struct("<769d")
        expected_record = struct.Struct(f"<i{8 + 6 * moving}d")
        whole = replay.TraceSummary()
        impact = replay.TraceSummary()
        whole_force2 = whole_force_peak = 0.
        impact_force2 = impact_force_peak = 0.
        for row in range(rows):
            predicted = predicted_record.unpack(forecast.read(predicted_record.size))
            expected = expected_record.unpack(truth.read(expected_record.size))
            truth.seek(expected_record.size, os.SEEK_CUR)
            if (expected[0] != 2 * row or not math.isclose(predicted[0], expected[1], rel_tol=0., abs_tol=1e-12)
                    or any(predicted[513:])):
                raise ValueError("Predicted target is misaligned or includes an unexpected phase bias")
            q2 = v2 = 0.
            force2 = force_peak = 0.
            for index, slot in enumerate(selected):
                dq = predicted[1 + index] - expected[slot]
                dv = predicted[257 + index] - expected[slot + 2]
                q2 += dq ** 2
                v2 += dv ** 2
                if score_pd_force:
                    # Native feedback applies beta to coarse minus reference.
                    force = -masses[index] * (beta_q * dq + beta_v * dv)
                    force2 += force ** 2
                    force_peak = max(force_peak, abs(force))
            sample = (2 * row, expected[1], math.sqrt(q2 / 128.), math.sqrt(v2 / 128.), 0., 0., 0.)
            whole.add(sample)
            whole_force2 += force2
            whole_force_peak = max(whole_force_peak, force_peak)
            if 0.076 <= expected[1] <= 0.088:
                impact.add(sample)
                impact_force2 += force2
                impact_force_peak = max(impact_force_peak, force_peak)

    def metrics(summary, force2, force_peak):
        if not summary.count:
            return {"frames": 0, "metrics": None}
        values = {
            key: value for key, value in summary.metrics().items() if not key.startswith("feedback_")
        }
        if score_pd_force:
            values.update(reference_pd_force_rms_component_n=math.sqrt(force2 / (summary.count * nd)),
                          reference_pd_force_peak_component_n=force_peak)
        return {"frames": summary.count, "metrics": values}

    return {"full": metrics(whole, whole_force2, whole_force_peak),
            "76_to_88_ms": metrics(impact, impact_force2, impact_force_peak)}


def solve(args):
    nominal, feedback = fit_models(args)
    native, _ = autonomous.replay_sources(args.repo)
    source = args.output / TEST_CASE / "coarse_raw"
    for name in replay.CORE:
        if not (source / name).is_file():
            raise FileNotFoundError(source / name)
    state = {"training_speeds_m_s": list(TRAIN_SPEEDS), "heldout_speed_m_s": TEST_SPEED,
             "coarse_source": str(source), "native_step_s": autonomous.STEP,
             "planned_cycles": autonomous.CELLS, "nominal_model": nominal, "feedback_model": feedback,
             "pulse": {"cycle": 0, "time_ms": None, "dv_m_s": 0.0}}
    pair = Namespace(repo=args.repo, cpu=args.cpu, output=args.output / SOLVE_DIR, pulse_dv=0.0,
                     nominal_model=Path(nominal["path"]), feedback_model=Path(feedback["path"]))
    verify_engine(native, args.engine)
    autonomous.solve_pair(pair, state, native, source, lambda: score(args), engine=args.engine)


def launch(args):
    # A Windows wrapper keeps preprocessing on the established NumPy/SciPy
    # environment and uses the caller's ordinary Ubuntu registration for the FEM.
    subprocess.run(["wsl.exe", "-d", "Ubuntu", "--exec", "/bin/true"], check=True)
    manifest = plan(args)
    args.output.mkdir(parents=True, exist_ok=True)
    status = args.output / "launcher_status.json"
    references = [sys.executable, "-B", "-u", str(SOURCE_DIR / "run_w01_speed_references.py"),
                  "launch", "--repo", str(args.repo), "--output", str(args.output)]
    if args.resume:
        references.append("--resume")
    fitting = [sys.executable, "-B", "-u", str(SOURCE_DIR / "fit_w01_speed_surrogates.py"),
               "--data-root", str(args.output), "--output", str(args.output / MODEL_DIR)]
    native = ["wsl.exe", "-d", "Ubuntu", "--exec", "python3", "-B", "-u", autonomous.wsl_path(Path(__file__).resolve()),
              "solve", "--repo", autonomous.wsl_path(args.repo), "--output", autonomous.wsl_path(args.output),
              "--engine", autonomous.wsl_path(args.engine)]
    if args.cpu is not None:
        references.extend(("--cpu", str(args.cpu)))
        native.extend(("--cpu", str(args.cpu)))
    with (args.output / "launcher.log").open("ab", buffering=0) as log:
        try:
            replay.write_status(status, dict(manifest, phase="generating_references_and_training_labels"))
            subprocess.run(references, stdout=log, stderr=subprocess.STDOUT, check=True)
            replay.write_status(status, dict(manifest, phase="fitting_training_speeds_only"))
            if not (args.output / MODEL_DIR / "fit_receipt.json").is_file():
                subprocess.run(fitting, stdout=log, stderr=subprocess.STDOUT, check=True)
            fit_models(args)
            replay.write_status(status, dict(manifest, phase="advancing_heldout_speed"))
            subprocess.run(native, stdout=log, stderr=subprocess.STDOUT, check=True)
            replay.write_status(status, dict(manifest, phase="rollout_and_scoring_exited"))
        except Exception as error:
            replay.write_status(status, dict(manifest, phase="launcher_failed", error=repr(error)))
            raise


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "launch", "solve", "score"))
    parser.add_argument("--repo", type=Path, default=replay.SOURCE_REPO)
    parser.add_argument("--output", type=Path, default=CAMPAIGN)
    parser.add_argument("--engine", type=Path, default=ENGINE)
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--resume", action="store_true", help="Resume the reference-generation checkpoints")
    args = parser.parse_args()
    args.repo, args.output, args.engine = args.repo.resolve(), args.output.resolve(), args.engine.resolve()
    if args.stage == "plan":
        print(json.dumps(plan(args), indent=2), flush=True)
    elif args.stage == "score":
        print(json.dumps(score(args), indent=2), flush=True)
    elif args.stage == "launch":
        if os.name != "nt":
            parser.error("Launch the campaign from Windows PowerShell")
        launch(args)
    else:
        if os.name == "nt":
            parser.error("Run solve in Ubuntu, or use launch on Windows")
        solve(args)


if __name__ == "__main__":
    main()
