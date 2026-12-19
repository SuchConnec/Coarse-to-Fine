"""Measure C64R1 on matched RAM, ext4 and mounted-drive work directories."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import median
import json
import os
import shutil
import subprocess
import tempfile
from time import perf_counter

from run_reference_feedback import ReplaySettings, SOURCE_REPO, sha256, stage_case
from run_w01_c64r1_replay import plan_clock


HERE = Path(__file__).resolve().parent
W01 = Path("/mnt/f/Coarse-to-Fine/W01-C2F")
CASE = W01 / "direct_intercept_speed_cohort_20261125_r02/cases/speed_1p865"
SOURCE = CASE / "coarse_r1/attempts/1795764562185164725"
LANES = "nominal_exact", "explicit_reference"
FILES = "w01_nominal_gp.bin", "explicit_reference.bin"
STEP = 0.5e-6


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, value):
    stage = path.with_suffix(".partial")
    stage.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    stage.replace(path)


def validate_inputs(inputs, engine):
    engine_receipt = read(engine.parent / "build_receipt.json")
    engine_sha = sha256(engine)
    if (engine_receipt["engine_sha256"] != engine_sha
            or engine_receipt.get("contact_depth_cutoff_enabled") is not False):
        raise ValueError("Expected the isolated W01 C64R1 timing Engine")
    assets = {}
    for lane in LANES:
        model = inputs / lane / "models"
        fit = read(model / "fit_receipt.json")
        archive = [fit["nominal_model"], fit["members"]["explicit_reference"]]
        if fit["heldout_speed_m_s"] != 1.865 or fit["native_step_s"] != STEP:
            raise ValueError(f"Wrong W01 training exports at {model}")
        if (lane == LANES[0]) != (fit["beta_position_s_inv2"] == fit["beta_velocity_s_inv"] == 0.0):
            raise ValueError(f"Feedback gain does not match {lane}")
        for name, member in zip(FILES, archive):
            if sha256(model / name) != member["sha256"]:
                raise ValueError(f"Changed benchmark model: {model / name}")
        assets[lane] = archive[0]["sha256"]
    if len(set(assets.values())) != 1:
        raise ValueError("The exact GP and GP+PD must share the same nominal carrier")
    return engine_sha, assets


def stage(work, lane, end_s, cells, inputs, *, parity=False):
    settings = ReplaySettings(end_s=end_s, start_cycle=0, stop_cycle=cells, step=STEP,
                              pulse_cycle=0, pulse_node=65, pulse_axis=0, pulse_dv=0.)
    stage_case(work, SOURCE, None, None, (0.0, 0.0), settings)
    engine_deck = work / "CONTACT_0001.rad"
    lines = engine_deck.read_text(encoding="ascii").splitlines()
    history = lines.index("/TFILE/4")
    del lines[history:history + 2]
    lines[lines.index("/PRINT/-10000/55")] = "/PRINT/99999/    0"
    engine_deck.write_text("\n".join(lines) + "\n", encoding="ascii")
    if lane == "raw":
        (work / "w01_native_force_mode.on").unlink()
        (work / "w01_feedback.cfg").unlink()
    else:
        (work / "w01_autonomous_gp.on").touch()
        (work / "w01_skip_applied_trace.on").touch()
        (work / "w01_force_cadence.cfg").write_text(f"hold 2 {cells}\n", encoding="ascii")
        for model, native in zip(FILES, ("w01_nominal_gp.bin", "w01_gp_model.bin")):
            shutil.copyfile(inputs / lane / "models" / model, work / native)
    if parity:
        (work / "w01_history_stride.cfg").write_text(f"{cells - 2}\n", encoding="ascii")
    else:
        (work / "w01_inference_timing.cfg").write_text(f"{cells} {STEP:.17g}\n", encoding="ascii")


def trial(lane, disk, scratch, end_s, inputs, engine, cpu, evidence, *, parity=False):
    cells, last_time = plan_clock(end_s, STEP)
    if shutil.disk_usage(scratch).free < 2 * (1 << 30):
        raise OSError(f"The temporary disk check found insufficient space at {scratch}")
    evidence.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(prefix="w01-timing-", dir=scratch) as location:
        work = Path(location)
        started = perf_counter()
        stage(work, lane, end_s, cells, inputs, parity=parity)
        staged = perf_counter()
        engine_log = work / "engine.log"
        rad = SOURCE_REPO / "FEM/Fortran/OpenRadioss"
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   RAD_CFG_PATH=str(rad / "hm_cfg_files"), LD_LIBRARY_PATH=str(rad / "exec"),
                   TMPDIR=str(work), TMP=str(work), TEMP=str(work))
        command = ["taskset", "-c", str(cpu), str(engine), "-i", "CONTACT_0001.rad"]
        if not parity:
            command.append("-norst")
        with engine_log.open("xb") as stream:
            result = subprocess.run(command,
                                    stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                    cwd=work, env=env, timeout=5400, check=False)
        finished = perf_counter()
        for name in ("engine.log", "w01_inference_timing.json", "w01_native_force_audit.json",
                     "w01_history_summary.json", "w01_inference_terminal.f64", "selected_states.bin"):
            path = work / name
            if path.exists():
                shutil.copyfile(path, evidence / name)
        if result.returncode != 0 or "NORMAL TERMINATION" not in engine_log.read_text(errors="replace"):
            raise RuntimeError(f"The {lane} {disk} measurement did not finish, see {evidence}")
        if parity:
            core = read(work / "w01_history_summary.json")
            if core["native_cycles"] != cells:
                raise ValueError(f"Wrong number of steps in parity comparison: {evidence}")
        else:
            core = read(work / "w01_inference_timing.json")
            if (core["completed_native_steps"] != cells or abs(core["terminal_time_s"] - (last_time + STEP)) > 1e-13
                    or not 0 < core["integration_wall_s"] <= finished - staged
                    or (work / "w01_inference_terminal.f64").stat().st_size != 2 * 339 * 3 * 8):
                raise ValueError(f"Invalid in-process timing or incomplete solve: {evidence}")
        restart = work / "CONTACT_0001_0001.rst"
        terminal = work / "w01_inference_terminal.f64"
        row = dict(lane=lane, storage=disk, scratch=str(scratch), cpu=cpu, native_cycles=cells,
                   planned_end_s=end_s, stage_wall_s=staged-started, engine_s=finished-staged,
                   core_s=core.get("integration_wall_s"), prepare_and_engine_s=finished-started, terminal=core,
                   outside_core_s=None if parity else finished-started-core["integration_wall_s"],
                   terminal_state_sha256=sha256(terminal) if terminal.exists() else None,
                   terminal_restart_sha256=sha256(restart) if restart.exists() else None)
        write(evidence / "receipt.json", row)
    return row


def run(args):
    output = args.output.resolve()
    if not output.is_relative_to(W01):
        raise ValueError("Publish durable W01 timing results on F:")
    if args.cpu not in os.sched_getaffinity(0):
        raise ValueError(f"WSL CPU {args.cpu} is outside the available set")
    mounts = {
        "ram": Path("/dev/shm"), "ext4": Path("/tmp"),
        "c": Path("/mnt/c/Users/win10/AppData/Local/Temp"),
        "d": HERE.parent / "tmp", "f": output,
    }
    output.mkdir(parents=True, exist_ok=False)
    engine_sha, assets = validate_inputs(args.inputs, args.engine)
    results = dict(phase="running", speed_m_s=1.865, cpu=args.cpu, engine_sha256=engine_sha,
                   model_sha256=assets, mode=args.mode, rows=[])
    write(output / "status.json", results)
    with tempfile.TemporaryDirectory(prefix="w01-executable-", dir="/dev/shm") as folder:
        executable = Path(folder) / args.engine.name
        shutil.copy2(args.engine, executable)
        if args.mode == "screen":
            jobs = [(repeat, lane, disk) for repeat in range(1, args.repeats + 1)
                    for disk in (args.storage if repeat % 2 else args.storage[::-1])
                    for lane in (LANES if repeat % 2 else LANES[::-1])]
            end_s = args.screen_end_s
        elif args.mode == "full":
            jobs = [(1, lane, args.storage[0]) for lane in ("raw", *LANES)]
            end_s = .09
        else:
            jobs = [(1, lane, args.storage[0]) for lane in LANES]
            end_s = args.screen_end_s
        for repeat, lane, disk in jobs:
            evidence = output / f"r{repeat}_{disk}_{lane}"
            print(f"{lane} [{disk}] {end_s * 1000:g} ms", flush=True)
            row = trial(lane, disk, mounts[disk], end_s, args.inputs, executable, args.cpu, evidence,
                        parity=args.mode == "parity")
            results["rows"].append(row)
            write(output / "status.json", results)
    if args.mode == "screen":
        for lane in LANES:
            fingerprints = {row["terminal_state_sha256"] for row in results["rows"] if row["lane"] == lane}
            if len(fingerprints) != 1:
                raise ValueError(f"The disk runs changed the native terminal state for {lane}")
        results["median_by_lane_and_disk"] = {
            lane: {disk: {key: median(row[key] for row in results["rows"]
                                     if row["lane"] == lane and row["storage"] == disk)
                          for key in ("core_s", "engine_s", "prepare_and_engine_s", "outside_core_s")}
                   for disk in args.storage} for lane in LANES}
    results["phase"] = "complete"
    write(output / "status.json", results)
    return results


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--engine", required=True, type=Path)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--cpu", type=int, default=12)
    parser.add_argument("--mode", choices=("screen", "full", "parity", "suite"), required=True)
    parser.add_argument("--storage", nargs="+", choices=("ram", "ext4", "c", "d", "f"),
                        default=["ram", "ext4", "c", "d", "f"])
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--screen-end-s", type=float, default=.010)
    args = parser.parse_args()
    if args.repeats < 1 or not 4 <= round(args.screen_end_s / STEP) <= 180000:
        parser.error("Require a positive repeat count and a valid screen horizon")
    if args.mode == "suite":
        suite = args.output.resolve()
        if not suite.is_relative_to(W01):
            parser.error("Publish durable W01 timing results on F:")
        suite.mkdir(parents=True, exist_ok=False)
        args.mode, args.output = "screen", suite / "screen"
        screen = run(args)
        medians = screen["median_by_lane_and_disk"]
        storage = min(args.storage, key=lambda disk: sum(medians[lane][disk]["outside_core_s"] for lane in LANES))
        write(suite / "storage_selection.json", dict(storage=storage, metric="median_outside_core_s", lanes=LANES))
        args.mode, args.output, args.storage = "full", suite / "full", [storage]
    run(args)


if __name__ == "__main__":
    main()
