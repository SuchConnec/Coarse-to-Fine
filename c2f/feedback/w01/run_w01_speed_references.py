"""Generate the W01 1.90 m/s training and 1.95 m/s held-out references."""

from argparse import ArgumentParser
from contextlib import contextmanager, ExitStack
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from run_reference_feedback import sha256, write_status


HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DEFAULT_OUTPUT = Path("F:/Coarse-to-Fine/W01-C2F/multicase_speed_01" if os.name == "nt" else
                      "/mnt/f/Coarse-to-Fine/W01-C2F/multicase_speed_01")
W01 = Path("FEM/v016_learning/wheel_obstacle_w01")
PLAN = {"train": ("speed_1p90", 1.90), "heldout": ("speed_1p95", 1.95)}
STOP = .130006
PROBE_STOP = .130001
DT = 2.5e-7
CORE = ("CONTACT_0000.rad", "CONTACT_0001.rad", "otto_gpts.dat", "otto_gpts.on",
        "panel_observer.dat", "geometry.json")
RESTART = "CONTACT_0000_0001.rst"
STARTER_TIMEOUT = 120


def paths(repo):
    root = repo / W01
    reference = root / "reference_v03"
    native = reference / "replay_native_v02"
    return root, reference, native


def add_import_paths(repo):
    root, reference, native = paths(repo)
    for path in (root, root / "preload_v02", reference, native, native / "postprocess",
                 reference / "probe", reference / "averaging_diagnostic_v01",
                 reference / "revisions/c64r2"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))


@contextmanager
def case_speed(speed_mps):
    from geometry_c64r2 import g

    prior = g.SPEED
    g.SPEED = speed_mps
    try:
        yield
    finally:
        g.SPEED = prior


def make_decks(folder, role, speed_mps):
    from geometry_c64r2 import g, mesh, v03, write_decks
    from prepare_w01_speed_target import drive_cards

    result = {}
    for name, level in (("coarse_raw", "C64R2"), ("fine_f2", "F2")):
        run = folder / name
        with case_speed(speed_mps):
            metadata = write_decks(run, level, end=STOP, dt_cap=DT)
        # The native F2 audit supports nested C64R2 observations, as its existing
        # sensitivity deck does. Geometry/contact still use the full F2 mesh.
        metadata.update(score_end_s=v03.STOP, drive_speed_mps=speed_mps,
                        prescribed_spin_rad_s=-speed_mps / g.RADIUS, campaign_role=role)
        if level == "F2":
            metadata["comparison_node_sets"] = {"C64R2": metadata["selected_nodes"]}
        write_status(run / "geometry.json", metadata)
        baseline = v03.starter(mesh(level), level).splitlines()
        deck = run / "CONTACT_0000.rad"
        actual = deck.read_text(encoding="ascii").splitlines()
        expected_changes = [actual.index(f"/IMPVEL/{i}") + 3 for i in (1, 2)]
        changed = [i for i, (a, b) in enumerate(zip(actual, baseline)) if a != b]
        if len(baseline) != len(actual) or changed != expected_changes:
            raise ValueError(f"{level} starter differs beyond the two coupled drive scales")
        _, (translation, spin) = drive_cards(deck)
        if abs(translation - speed_mps) > 1e-13 or abs(spin + speed_mps / g.RADIUS) > 1e-11:
            raise ValueError("Generated translation and angular velocity do not match the case speed")
        result[name] = {"level": level, "nodes": metadata["nodes"], "observers": len(metadata["selected_nodes"]),
                        "input_sha256": {item: sha256(run / item) for item in CORE}}
    return result


def linux(path):
    absolute = path.resolve()
    if os.name != "nt":
        return str(absolute)
    if len(absolute.drive) != 2 or absolute.drive[1] != ":":
        raise ValueError(f"The Windows path must use a mounted local drive: {absolute}")
    return f"/mnt/{absolute.drive[0].lower()}/" + "/".join(absolute.parts[1:])


def starter_scratch(repo, run, scratch_root=None):
    """Run Starter in an isolated directory, then archive its outputs to the job."""
    fem = repo / "FEM"
    starter = fem / "Fortran/OpenRadioss/starter/cbuild_starter_linux64_gf/starter_linux64_gf"
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               RAD_CFG_PATH=str(fem / "Fortran/OpenRadioss/hm_cfg_files"),
               LD_LIBRARY_PATH=str(fem / "Fortran/OpenRadioss/exec"))
    deck_name = "CONTACT_0000.rad"
    parent = Path("/tmp") if scratch_root is None else scratch_root
    with ExitStack() as stack:
        scratch = Path(stack.enter_context(TemporaryDirectory(prefix="w01-speed-starter-", dir=parent)))
        fortran_tmp = scratch
        if scratch_root is not None:
            if scratch.is_relative_to("/mnt"):
                # Fortran STATUS='SCRATCH' needs Linux unlink semantics. Keep decks and restart on the mounted drive.
                fortran_tmp = Path(stack.enter_context(TemporaryDirectory(prefix="w01-fortran-", dir="/dev/shm")))
            env.update(TMPDIR=str(fortran_tmp), TMP=str(fortran_tmp), TEMP=str(fortran_tmp))
        shutil.copyfile(run / deck_name, scratch / deck_name)
        print(f"Starter staging: {scratch}; source deck: {run / deck_name}", flush=True)
        result = subprocess.run(["timeout", "--kill-after=10s", f"{STARTER_TIMEOUT}s", str(starter),
                                 "-i", deck_name, "-np", "1"], cwd=scratch, env=env,
                                stdin=subprocess.DEVNULL, check=False)
        outputs = {}
        for path in scratch.iterdir():
            if path.name == deck_name or not path.is_file():
                continue
            with path.open("rb") as source, (run / path.name).open("xb") as destination:
                shutil.copyfileobj(source, destination)
            outputs[path.name] = path.stat().st_size
        write_status(run / "starter_scratch_receipt.json", {
            "run_location": "WSL local /tmp" if scratch_root is None else str(scratch),
            "returncode": result.returncode,
            "fortran_tmpdir": env.get("TMPDIR"), "timeout_s": STARTER_TIMEOUT, "outputs_bytes": outputs,
        })
        print(f"Starter exit: {result.returncode}; archived outputs: {outputs}", flush=True)
    return result.returncode


def native_program(repo, run, name, executable, *arguments, cpu, timeout, scratch_root=None):
    if not executable.is_file():
        raise FileNotFoundError(executable)
    fem = repo / "FEM"
    env = ["OMP_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1", "MKL_NUM_THREADS=1",
           f"RAD_CFG_PATH={linux(fem / 'Fortran/OpenRadioss/hm_cfg_files')}",
           f"LD_LIBRARY_PATH={linux(fem / 'Fortran/OpenRadioss/exec')}"]
    working = linux(run)
    if name == "starter":
        working = "/tmp" if scratch_root is None else linux(scratch_root)
        command = ["python3", "-B", "-u", linux(Path(__file__)), "starter-scratch",
                   "--repo", linux(repo), "--run-dir", linux(run)]
        if scratch_root is not None:
            command.extend(("--scratch-root", working))
        # GNU timeout controls and reaps the actual Linux Starter child.
        timeout += 60
    else:
        if scratch_root is not None:
            env.extend(f"{key}={linux(scratch_root)}" for key in ("TMPDIR", "TMP", "TEMP"))
        command = ["env", *env, "taskset", "-c", str(cpu), linux(executable), *arguments]
    if os.name == "nt":
        command = ["wsl.exe", "-d", "Ubuntu", "--cd", working, "--exec", *command]
    began = time.time_ns()
    with (run / f"{name}.log").open("xb") as log:
        result = subprocess.run(command, cwd=run, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
    stopped = time.time_ns()
    (run / f"{name}_start_ns.txt").write_text(f"{began}\n", encoding="ascii")
    (run / f"{name}_end_ns.txt").write_text(f"{stopped}\n", encoding="ascii")
    if name == "engine":
        (run / "exit_code.txt").write_text(f"{result.returncode}\n", encoding="ascii")
    elif name == "starter":
        (run / "starter_exit_code.txt").write_text(f"{result.returncode}\n", encoding="ascii")
    if result.returncode:
        raise RuntimeError(f"{name} at {run} exited {result.returncode}; retained all logs and outputs")
    return {"exit_code": result.returncode, "seconds": (stopped - began) * 1e-9,
            "binary_sha256": sha256(executable)}


def engine_run(repo, run, engine, cpu, *, scratch_root=None):
    options = {} if scratch_root is None else {"scratch_root": scratch_root}
    result = native_program(repo, run, "engine", engine, "-i", "CONTACT_0001.rad", cpu=cpu, timeout=36000,
                            **options)
    if "NORMAL TERMINATION" not in (run / "engine.log").read_text(errors="replace"):
        raise RuntimeError(f"No verified normal termination in {run / 'engine.log'}")
    for item in (RESTART, "CONTACTT01", "node_mapping.csv", "panel_history.csv", "selected_states.bin"):
        if not (run / item).is_file() or (run / item).stat().st_size == 0:
            raise ValueError(f"Missing native output {run / item}")
    return result


def reference_run(repo, run, cpu, deck_receipt):
    if any(sha256(run / name) != digest for name, digest in deck_receipt["input_sha256"].items()):
        raise ValueError(f"Preflight deck hashes changed at {run}")
    starter = repo / "FEM/Fortran/OpenRadioss/starter/cbuild_starter_linux64_gf/starter_linux64_gf"
    engine = repo / "FEM/v016_learning/panel_impact_v157/build/engine"
    result = native_program(repo, run, "starter", starter, "-i", "CONTACT_0000.rad", "-np", "1",
                            cpu=cpu, timeout=STARTER_TIMEOUT)
    listing = (run / "CONTACT_0000.out").read_text(errors="replace")
    if not any(line.split()[-1] == "600.000000000000" or float(line.split()[-1]) == 600.
               for line in listing.splitlines() if "ALPHA IN Y-DIRECTION" in line):
        raise ValueError(f"Starter did not verify the 600 s^-1 preload damping at {run}")
    if not (run / RESTART).is_file():
        raise ValueError(f"Starter did not emit the case-specific restart at {run}")
    return {"starter": result, "engine": engine_run(repo, run, engine, cpu)}


def reference_audit(run, speed_mps):
    from audit_energy import CONVERTER, audit as energy_audit
    from audit_reference import audit as native_audit

    energy = run / "energy_audit.json"
    if energy.exists():
        raise FileExistsError(energy)
    write_status(energy, energy_audit(run, CONVERTER))
    with case_speed(speed_mps):
        receipt = native_audit(run, energy, comparison_grid="C64R2")
    write_status(run / "reference_audit.json", receipt)
    if not receipt["passed"]:
        raise ValueError(f"Native F2 physical/reference gates failed at {run / 'reference_audit.json'}")
    return {"passed": True, "sha256": sha256(run / "reference_audit.json"),
            "scope": "Speed-specific F2 native physical gates; baseline mesh resolution retained"}


def direct_target(fine, coarse, folder):
    from prepare_target_native_v02_buffered import prepare

    receipt = prepare(fine, coarse, folder / "w01_target.bin", PROBE_STOP, folder / "target_audit.json")
    if not receipt["capture_hard_guard_passed"]:
        raise ValueError("The prescribed target did not pass the original native capture guard")
    return {"sha256": receipt["sha256"], "capture_cells": receipt["capture_count"],
            "projected_overlap_upper_m": receipt["between_frame_overlap_upper_m"],
            "physical_projected_penetration_passed": receipt["physical_penetration_gate_passed"]}


def prescribed_target(source, coarse, fine, folder, speed_mps):
    from geometry_c64r2 import g
    from prepare_w01_speed_target import patch_prescribed

    receipt = patch_prescribed(source, coarse, fine, folder / "w01_target.bin", speed_mps, g.RADIUS)
    write_status(folder / "target_audit.json", receipt)
    return {"sha256": receipt["sha256"], "capture_cells": receipt["capture_cells"],
            "case_boundary_audited": True}


def capture_probe(repo, raw, target, folder, cpu, target_sha256, *, end_s=PROBE_STOP):
    _, _, native = paths(repo)
    engine = native / "probe_build_01/engine_w01_probe_native_v02"
    folder.mkdir(exist_ok=False)
    for item in (*CORE, RESTART):
        shutil.copyfile(raw / item, folder / item)
    deck = folder / "CONTACT_0001.rad"
    lines = deck.read_text().splitlines()
    lines[lines.index("/RUN/CONTACT/1") + 1] = f"{end_s:.16e}"
    deck.write_text("\n".join(lines) + "\n", encoding="ascii")
    metadata = json.loads((folder / "geometry.json").read_text())
    metadata["end_s"] = end_s
    write_status(folder / "geometry.json", metadata)
    shutil.copyfile(target, folder / "w01_target_native.bin")
    (folder / "w01_probe_mode.on").touch()
    hashes = {p.name: sha256(p) for p in folder.iterdir()}
    if hashes["w01_target_native.bin"] != target_sha256:
        raise ValueError("The staged speed-specific probe target does not match the independent audit")
    receipt = {"phase": "running", "input_sha256": hashes, "case_specific_starter": True}
    write_status(folder / "status.json", receipt)
    result = engine_run(repo, folder, engine, cpu)
    if not (folder / "w01_probe_capture.bin").is_file():
        raise ValueError("The native probe did not produce a force capture")
    receipt.update(phase="complete", normal_termination=True, returncode=0, engine=result)
    write_status(folder / "status.json", receipt)
    return {"passed": True, "target_sha256": target_sha256, "engine": result}


def audited_labels(probe, target, folder):
    from audit_probe_labels_streamed_v02 import audit
    from build_labels_native_buffered import generate

    generate(probe, folder)
    labels = folder / "correction_native.bin"
    receipt = audit(probe, labels, target, target.parent / "target_audit.json", folder / "label_audit.json")
    write_status(folder / "independent_audit.json", receipt)
    if not receipt["passed"]:
        raise ValueError("Independent speed-specific native force label audit failed")
    return {"passed": True, "sha256": receipt["labels"]["sha256"], "native_cells": receipt["native_cells"]}


def prepare_bins(labels, folder, expected_hash):
    from prepare_labels import prepare

    receipts = prepare(labels, folder, expected_hash)
    return {"bin_table_sha256": sha256(folder / "avg2us/interval_table.npz"), "avg2us": receipts["avg2us"]}


def score_target(target, raw, folder, expected_sha):
    from prepare_w01_speed_target import export_scoring_target

    if sha256(target) != expected_sha:
        raise ValueError("Held-out F2 source target changed since its audit")
    result = export_scoring_target(target, raw, folder / "target.bin", expected_sha)
    write_status(folder / "receipt.json", result)
    return result


def process_case(args, kind, *, case=None, repair=None):
    name, speed = PLAN[kind] if case is None else case
    folder = args.output / name
    status = folder / "status.json"
    config = {"case_id": name, "role": kind, "speed_mps": speed, "native_dt_s": DT,
              "fine_stop_s": STOP, "probe_stop_s": PROBE_STOP, "cpu": args.cpu}
    if status.exists():
        if not args.resume:
            raise FileExistsError(f"Case {name} already exists; use --resume to continue verified stages")
        state = json.loads(status.read_text(encoding="utf-8"))
        if state["config"] != config:
            raise ValueError(f"Existing configuration differs at {status}")
        if repair is not None:
            repair(folder, state)
    else:
        folder.mkdir(exist_ok=False)
        state = {"config": config, "stages": {}, "phase": "starting"}

    def stage(key, action):
        if key not in state["stages"]:
            print(f"{name}: {key}", flush=True)
            state.update(phase=key)
            state.pop("error", None)
            write_status(status, state)
            state["stages"][key] = action()
            write_status(status, state)
        return state["stages"][key]

    raw, fine = folder / "coarse_raw", folder / "fine_f2"
    unpatched, strict = folder / "target_projected_025", folder / "target_native_025"
    original, target = unpatched / "w01_target.bin", strict / "w01_target.bin"
    try:
        decks = stage("decks", lambda: make_decks(folder, kind, speed))
        if args.stage == "decks":
            if state["phase"] != "complete":
                state.update(phase="decks_ready")
        else:
            stage("raw_native", lambda: reference_run(args.repo, raw, args.cpu, decks["coarse_raw"]))
            stage("fine_native", lambda: reference_run(args.repo, fine, args.cpu, decks["fine_f2"]))
            stage("fine_audit", lambda: reference_audit(fine, speed))
            stage("target_projection", lambda: direct_target(fine, raw, unpatched))
            accepted = stage("target_exact_constraints", lambda: prescribed_target(original, raw, fine, strict, speed))
            if kind == "train":
                probe, labels = folder / "probe_native", folder / "labels_native"
                stage("force_probe", lambda: capture_probe(args.repo, raw, target, probe, args.cpu, accepted["sha256"]))
                result = stage("force_labels", lambda: audited_labels(probe, target, labels))
                stage("force_bins", lambda: prepare_bins(labels / "correction_native.bin", folder / "force_bins", result["sha256"]))
            else:
                stage("heldout_scoring_clock", lambda: score_target(target, raw, folder / "scoring_halfstep_90ms", accepted["sha256"]))
            state.update(phase="complete")
        write_status(status, state)
        return state
    except Exception as error:
        state.update(failed_stage=state["phase"], phase="failed", error=repr(error))
        write_status(status, state)
        raise


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("decks", "launch", "starter-scratch"))
    parser.add_argument("--repo", type=Path, default=REPO)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--run-dir", type=Path, help="Existing deck folder for the WSL-local Starter stage")
    parser.add_argument("--scratch-root", type=Path, help="Existing scratch parent for the WSL Starter stage")
    parser.add_argument("--cpu", type=int, default=14)
    parser.add_argument("--case", choices=("all", *PLAN), default="all")
    parser.add_argument("--resume", action="store_true", help="Continue only beyond completed stages; keep failed stage outputs")
    args = parser.parse_args()
    args.repo, args.output = args.repo.resolve(), args.output.resolve()
    if args.stage == "starter-scratch":
        if os.name == "nt" or args.run_dir is None:
            parser.error("The staged Starter is an internal WSL job and requires --run-dir")
        sys.exit(starter_scratch(args.repo, args.run_dir.resolve(), args.scratch_root))
    if args.stage == "launch" and os.name != "nt":
        parser.error("Launch from Windows (WSL native solves plus Windows time-history converter)")
    add_import_paths(args.repo)
    args.output.mkdir(parents=True, exist_ok=True)
    for name in PLAN if args.case == "all" else (args.case,):
        result = process_case(args, name)
        print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
