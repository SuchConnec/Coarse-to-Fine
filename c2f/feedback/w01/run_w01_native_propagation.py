"""Measure finite-horizon propagation in held-out W01 native replay pairs."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import traceback

from run_gp_reference_baseline import read_json
from run_w01_active_speed_batches import atomic_write
from run_w01_intercept_cohort import absolute_path
from run_w01_intercept_stage1 import run
from run_reference_feedback import sha256


HERE = Path(__file__).resolve().parent
W01 = Path("F:/Coarse-to-Fine/W01-C2F")
GP_PILOT = W01 / "c64r1_wide_gp_pilot20_20261206_r01"
CASE = "speed_1p865"
ORIGINAL_PD = GP_PILOT / "rollouts" / CASE / "explicit_reference"
CPU = (4, 10, 12, 14)
WAVES = (
    ("oracle_reference", "gp_only", "plus_eighth", "minus_eighth"),
    ("plus_quarter", "minus_quarter", "gp_only_plus_eighth", "gp_only_minus_eighth"),
)


def pilot(output):
    from w01_native_propagation_inputs import prepare

    output = output.resolve()
    if not output.is_relative_to(W01.resolve()):
        raise ValueError("Put the W01 experiment under its F: data root")
    original = read_json(ORIGINAL_PD / "status.json")
    if not (original["completed_planned_force_cells"] and original["speed_m_s"] == 1.865):
        raise ValueError("Need the frozen completed 1.865 m/s GP+PD replay")
    source = absolute_path(original["origin"], W01)
    engine = absolute_path(original["engine"]["path"], HERE)
    engine_sha = original["engine"]["sha256"]
    if sha256(engine) != engine_sha:
        raise ValueError("The archived no-depth C64R1 replay engine changed")

    output.mkdir(parents=False, exist_ok=False)
    logs = output / "logs"
    logs.mkdir()
    report = output / "status.json"
    state = dict(speed_m_s=1.865, end_s=0.090, integration_step_s=0.5e-6, hold_steps=2,
                 original_gp_pd=str(ORIGINAL_PD), coarse_source=str(source), engine=str(engine),
                 engine_sha256=engine_sha, cpu_assignments=[dict(zip(wave, CPU)) for wave in WAVES],
                 scoring_windows_s={"full": [0.0, 0.090], "obstacle": [0.076, 0.088]},
                 reference_error_amplitudes=[0.125, 0.25],
                 comparison="Apply the same signed reference-induced force error with and without state feedback. "
                            "Use the two PD perturbation amplitudes to check the predicted full-error response.",
                 runs={})

    def publish(phase, **fields):
        state.update(phase=phase, **fields)
        atomic_write(report, state)
        print(phase, fields, flush=True)

    def replay_lane(lane, cpu):
        rollout = output / "rollouts" / lane
        run(logs, lane, "run_w01_c64r1_replay.py", "run", "--grid", "C64R1", "--source", source,
            "--models", output / "inputs" / lane / "models", "--lane", "explicit_reference",
            "--engine", engine, "--engine-sha256", engine_sha, "--end-s", "0.090", "--cpu", cpu,
            "--output", rollout, "--ram-workdir", "--no-applied-force-trace", wsl=True)
        status = rollout / "explicit_reference/status.json"
        state = read_json(status)
        if (state["speed_m_s"] != 1.865 or state["nominal_model"]["sha256"] != original["nominal_model"]["sha256"]
                or state["fine_target_staged"] or state["origin"] != original["origin"]):
            raise ValueError(f"The new W01 rollout differs in its common frozen inputs: {status}")
        return {key: state[key] for key in ("normal_termination", "returncode", "applied_force_cells",
                                            "completed_planned_force_cells", "engine_wall_s")}

    try:
        publish("preparing_inputs")
        prepare(output)
        for index, wave in enumerate(WAVES, 1):
            publish("native_replays", wave=index)
            with ThreadPoolExecutor(max_workers=len(wave)) as workers:
                jobs = {workers.submit(replay_lane, lane, cpu): lane for lane, cpu in zip(wave, CPU)}
                for job in as_completed(jobs):
                    lane = jobs[job]
                    state["runs"][lane] = job.result()
                    publish("native_replays", latest_lane=lane)
        publish("scoring")
        from w01_native_propagation_score import score

        result = score(output)
        result_path = output / "score.json"
        atomic_write(result_path, result)
        publish("complete", score=str(result_path))
    except Exception:
        publish("failed", error=traceback.format_exc())
        raise


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    pilot(args.output)


if __name__ == "__main__":
    main()
