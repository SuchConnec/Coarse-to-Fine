"""Run the W01 speed-only inverse, mesh gate, fit and validation campaign."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import time

from run_w01_speed_references import linux
from stage_w01_intercept_speed import DATA, DEVELOPMENT, TEST, TRAIN, case_id


HERE = Path(__file__).resolve().parent
ARCHIVE = DATA.parent
PREVIOUS = ARCHIVE / "multicase_speed_kernel_holdouts_01"
R2_ENGINE = ARCHIVE / "autonomous_gp_90ms_01/build/engine_w01_feedback"
BRIDGE_TRAIN = (1.90, 1.95, 2.00)
LANES = ("nominal_gp", "direct_intercept", "explicit_reference")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def await_file(path, parse, predicate=lambda _: True, timeout_s=36000):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            value = parse(path)
        except (OSError, ValueError):
            time.sleep(15)
            continue
        if predicate(value):
            return value
        time.sleep(15)
    raise TimeoutError(f"Timed out waiting for {path}")


def require_native(folder):
    code = await_file(folder / "exit_code.txt", lambda path: int(path.read_text().strip()))
    if code:
        raise ValueError(f"Raw native job failed with {code}: {folder}")


def run(logs, name, script, *args, wsl=False):
    script = HERE / script
    if wsl:
        command = ["wsl.exe", "-d", "Ubuntu", "--exec", "python3", "-B", "-u", linux(script)]
        command.extend(linux(value) if isinstance(value, Path) else str(value) for value in args)
    else:
        command = [sys.executable, "-B", "-u", str(script), *(str(value) for value in args)]
    print(name, flush=True)
    with (logs / f"{name}.log").open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(command) + "\n")
        stream.flush()
        subprocess.run(command, cwd=HERE.parent, stdout=stream, stderr=subprocess.STDOUT,
                       check=True, timeout=21600)


def prepare_donor(logs, data, case, suffix, cpu):
    folder = data / "cases" / case
    source = folder / f"coarse_{suffix}"
    target = folder / f"target_{suffix}_025/w01_target.bin"
    probe, labels, bins = (folder / f"{name}_{suffix}" for name in ("probe", "labels", "force_bins"))
    if (bins / "labels.json").is_file():
        return
    if case in {"speed_1p85", "speed_2p05"}:
        require_native(folder / "fine_f2")
        require_native(folder / "coarse_r2")
        if not (folder / "target_r2_025/target_audit.json").is_file():
            run(logs, f"{case}-exact", "prepare_w01_intercept_targets.py", "--data", data, "--case", case)
        if suffix == "r1" and not target.is_file():
            run(logs, f"{case}-project-r1", "w01_radial_inverse.py", "project",
                "--source-target", folder / "target_r2_025/w01_target.bin",
                "--source-coarse", folder / "coarse_r2", "--coarse", source,
                "--out", target.parent, "--end-s", ".096")
    await_file(target.with_name("target_audit.json"), read_json)
    await_file(source / "CONTACT_0000_0001.rst", lambda path: path.stat().st_size, bool)
    if not probe.exists():
        run(logs, f"{case}-probe-{suffix}", "run_w01_intercept_probe.py", "--source", source,
            "--target", target, "--output", probe, "--cpu", cpu, wsl=True)
    probe_state = await_file(probe / "status.json", read_json,
                             lambda state: state["phase"] in {"complete", "failed"})
    if probe_state["phase"] != "complete":
        raise ValueError(f"Native inverse capture failed: {probe}")
    if not (labels / "independent_audit.json").is_file():
        args = ["--source-coarse", source] if suffix == "r2" else []
        run(logs, f"{case}-labels-{suffix}", "w01_radial_inverse.py", "labels",
            "--probe", probe, "--target", target, "--out", labels, *args)
    run(logs, f"{case}-bins-{suffix}", "w01_radial_inverse.py", "bins",
        "--coarse", source, "--labels", labels / "correction_native.bin", "--out", bins)


def replay_one(logs, output, grid, engine, source, lane, cpu, inputs):
    args = ["run", "--source", source, "--engine", engine, "--output", output,
            "--lane", lane, "--cpu", cpu, "--grid", grid]
    option = "--oracle-force" if lane == "oracle_force" else "--models"
    run(logs, f"{output.parent.name}-{output.name}-{lane}", "run_w01_c64r1_replay.py",
        *args, option, inputs, wsl=True)


def fit(logs, data, output, grid, train, queries):
    args = ["--dataset-root", data, "--output", output, "--grid", grid]
    for option, values in (("--train-speed", train), ("--holdout-speed", queries)):
        for speed in values:
            args.extend((option, speed))
    run(logs, f"{output.name}-fit", "fit_w01_grid_conditional_force_gp.py", *args)


def validate_case(logs, data, stage, model_root, grid, engine, speed, cpu, reuse_test_target=False):
    case = case_id(speed)
    folder, output = data / "cases" / case, stage / case
    if speed in DEVELOPMENT:
        old = PREVIOUS / case
        source = (HERE / "runs/radial_grid_c64r1_20261125_r01" / case / "coarse_raw"
                  if grid == "C64R1" else old / "coarse_raw")
        topology, target = old / "coarse_raw", old / "scoring_halfstep_90ms/target.bin"
    else:
        topology = folder / "coarse_r2"
        source = folder / ("coarse_r1" if grid == "C64R1" else "coarse_r2")
        require_native(folder / "fine_f2")
        require_native(topology)
        target = folder / "scoring_halfstep_90ms/target.bin"
        if reuse_test_target:
            await_file(target.with_name("receipt.json"), read_json)
        else:
            run(logs, f"{stage.name}-{case}-test-target", "prepare_w01_intercept_targets.py",
                "--data", data, "--case", case, "--frozen-fit", model_root / "shared_fit.json")
    for lane in LANES:
        replay_one(logs, output, grid, engine, source, lane, cpu, model_root / case / "models")
    run(logs, f"{stage.name}-{case}-score", "score_w01_intercept_stage1.py",
        "--grid", grid, "--source", source, "--target-root", topology, "--target", target,
        "--rollouts", output, "--output", output / "score.json")


def gate_r1(logs, output, pilot, donor_job):
    source = pilot / "coarse_r1"
    engine = output / "build_c64r1/engine_w01_feedback"
    gate = output / "gate_c64r1"
    score = gate / "score.json"
    try:
        donor_job.result()
        await_file(engine.parent / "build_receipt.json", read_json)
        replay_one(logs, gate, "C64R1", engine, source, "oracle_force", 13,
                   pilot / "labels_r1/correction_native.bin")
        require_native(source)
        target_root, target = oracle_reference(pilot)
        run(logs, "gate-c64r1-score", "score_w01_intercept_stage1.py",
            "--grid", "C64R1", "--source", source, "--target-root", target_root,
            "--target", target, "--rollouts", gate,
            "--output", score, "--oracle")
    except (subprocess.CalledProcessError, ValueError):
        for folder in (pilot / "probe_r1", gate / "oracle_force"):
            log = folder / "engine.log"
            if log.is_file() and "penetration exceeds the verified penalty range" in log.read_text(errors="replace"):
                return False, engine, log
        raise
    return read_json(score)["mesh_viability_passed"], engine, score


def oracle_reference(pilot):
    """Use the original outer material states on the audited native target clock."""
    from run_reference_feedback import sha256
    target = pilot / "target_r1_025/w01_target.bin"
    if target.is_file():
        return pilot / "coarse_r1", target
    audit = read_json(target.with_name("target_audit.json"))
    source = Path(audit["source_target"]["path"])
    geometry = Path(audit["source_geometry"]["path"])
    if (audit["passed"] is not True or not audit["operation"].startswith("Bitwise restriction of R2")
            or source.stat().st_size != audit["source_target"]["bytes"]
            or sha256(source) != audit["source_target"]["sha256"]
            or sha256(geometry) != audit["source_geometry"]["sha256"]):
        raise ValueError(f"Missing or changed source of the projected oracle target: {source}")
    return geometry.parent, source


def run_campaign(data, output):
    logs = output / "campaign_logs"
    logs.mkdir(exist_ok=False)
    state_path = output / "campaign_status.json"
    state = {"data": str(data), "training_speeds_m_s": TRAIN, "development_speeds_m_s": DEVELOPMENT,
             "test_speeds_m_s": TEST, "phase": "running"}

    def update(**values):
        state.update(values)
        ready = state_path.with_suffix(".partial")
        ready.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        ready.replace(state_path)

    update(stage="initial_native_inverse")
    try:
        with ThreadPoolExecutor(max_workers=6) as executor:
            initial = {
                speed: executor.submit(prepare_donor, logs, data, case_id(speed), "r1", cpu)
                for speed, cpu in zip(BRIDGE_TRAIN, (9, 13, 11))
            }
            passed, r1_engine, evidence = gate_r1(logs, output, data / "cases/speed_1p95", initial[1.95])
            grid, suffix, engine = ("C64R1", "r1", r1_engine) if passed else ("C64R2", "r2", R2_ENGINE)
            update(stage="selected_grid", grid=grid, gate_evidence=str(evidence), gate_passed=passed)
            if not passed:
                for speed in BRIDGE_TRAIN:
                    run(logs, f"{case_id(speed)}-adopt-r2", "w01_radial_inverse.py", "adopt-r2",
                        "--speed", speed, "--out", data / "cases" / case_id(speed))
                initial = {
                    speed: executor.submit(prepare_donor, logs, data, case_id(speed), suffix, cpu)
                    for speed, cpu in zip(BRIDGE_TRAIN, (9, 13, 11))
                }
            added = {
                speed: executor.submit(prepare_donor, logs, data, case_id(speed), suffix, cpu)
                for speed, cpu in ((1.85, 8), (2.05, 10))
            }
            for job in initial.values():
                job.result()
            bridge_model = output / "bridge_models"
            fit(logs, data, bridge_model, grid, BRIDGE_TRAIN, DEVELOPMENT)
            bridge = [
                executor.submit(validate_case, logs, data, output / "bridge_rollouts", bridge_model,
                                grid, engine, speed, cpu)
                for speed, cpu in zip(DEVELOPMENT, (12, 14))
            ]
            update(stage="bridge_and_expansion")
            for job in added.values():
                job.result()
            final_model = output / "expanded_models"
            fit(logs, data, final_model, grid, TRAIN, (*DEVELOPMENT, *TEST))
            for job in bridge:
                job.result()
            update(stage="final_native_validation", frozen_fit=str(final_model / "shared_fit.json"))
            final = [
                executor.submit(validate_case, logs, data, output / "expanded_rollouts", final_model,
                                grid, engine, speed, cpu)
                for speed, cpu in zip((*DEVELOPMENT, *TEST), (8, 10, 12, 14))
            ]
            for job in final:
                job.result()
        update(phase="complete", stage="scored")
    except Exception as error:
        update(phase="failed", error=str(error))
        raise


def continue_r1(data, output, bridge):
    """Expand R1 when its deployment method passes the development comparison."""
    raw_root = HERE / "runs/radial_grid_c64r1_20261125_r01"
    raw = read_json(raw_root / "score.json")["cases"]
    decision_path = bridge / "mesh_decision.json"
    evidence = {}
    for speed in DEVELOPMENT:
        case = case_id(speed)
        score_path = bridge / "rollouts" / case / "score.json"
        observed = await_file(score_path, read_json)["lanes"]["direct_intercept"]
        uncorrected = raw[case]["raw_lanes"]["C64R1"]["windows"]
        checks = {}
        for window, baseline in uncorrected.items():
            corrected = observed["windows"][window]
            checks[window] = all(corrected.get(metric, float("inf")) < baseline[metric]
                                 for metric in ("position_rms_um", "velocity_rms_m_s"))
        evidence[case] = {"score": str(score_path), "completed_90ms": observed["completed_90ms"],
                          "motion_improved": checks}
    passed = all(value["completed_90ms"] and all(value["motion_improved"].values())
                 for value in evidence.values())
    state = {"mesh_selected_by_direct_intercept": "C64R1" if passed else "C64R2",
             "bridge_scores": evidence, "phase": "awaiting_added_donors" if passed else "complete"}
    with decision_path.open("x", encoding="utf-8") as stream:
        json.dump(state, stream, indent=2, allow_nan=False)
    if not passed:
        return

    logs = bridge / "expanded_logs"
    logs.mkdir(exist_ok=False)
    model_root = bridge / "expanded_models"
    engine = output / "build_c64r1/engine_w01_feedback"
    with ThreadPoolExecutor(max_workers=4) as executor:
        for speed in (1.85, 2.05):
            target = data / "cases" / case_id(speed) / "target_r2_025/target_audit.json"
            await_file(target, read_json)
        donors = [executor.submit(prepare_donor, logs, data, case_id(speed), "r1", cpu)
                  for speed, cpu in ((1.85, 9), (2.05, 11))]
        for job in donors:
            job.result()
        fit(logs, data, model_root, "C64R1", TRAIN, (*DEVELOPMENT, *TEST))
        jobs = [executor.submit(validate_case, logs, data, bridge / "expanded_rollouts", model_root,
                                "C64R1", engine, speed, cpu, True)
                for speed, cpu in zip((*DEVELOPMENT, *TEST), (9, 11, 13, 15))]
        for job in jobs:
            job.result()
    state["phase"] = "complete"
    state["expanded_fit"] = str(model_root / "shared_fit.json")
    decision_path.write_text(json.dumps(state, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--r1-method-bridge", type=Path,
                        help="Expand C64R1 if the finished development runs support it")
    args = parser.parse_args()
    if args.r1_method_bridge:
        continue_r1(args.data.resolve(), args.output.resolve(), args.r1_method_bridge.resolve())
    else:
        run_campaign(args.data.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
