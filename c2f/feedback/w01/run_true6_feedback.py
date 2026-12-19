"""Stage the W01 6 µs native probe and force-only/feedback replays in Ubuntu."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import shutil
import struct
import tempfile

from run_reference_feedback import (
    CORE, FEEDBACK, REL, ReplaySettings, SOURCE_REPO, compare_traces,
    run_case, run_logged, sha256, verify_reused_engine, write_status,
)


STEP = 6e-6
END_S = 0.130
BRIDGE_SHA = "7e2a5ecdd1d4e439240cf38224966bd1cddece62a2dee8e8c452720003902146"
RESOL_SHA = "eb4f8dd8e3373fe542e2274f4c822871ae7d21a7d0bdc19bc002c4b27ae67c44"
F_ROOT = Path("/mnt/f/Coarse-to-Fine/W01-C2F")


def probe_inputs(native):
    known = native / "probe_build_01"
    probe_source = known / "w01_target_bridge_native_v02.cpp"
    if sha256(probe_source) != BRIDGE_SHA or sha256(known / "resol_w01_probe.o") != RESOL_SHA:
        raise ValueError("Frozen W01 probe inputs changed")
    source = probe_source.read_text(encoding="utf-8")
    if source.count("f.dt2 == 2.5e-7") != 1:
        raise ValueError("Expected one native probe step check")
    return known, source.replace("f.dt2 == 2.5e-7", "f.dt2 == 6e-6")


def build_probe(native, destination):
    known, source = probe_inputs(native)
    destination.mkdir()
    cpp = destination / "w01_target_bridge_true6.cpp"
    obj = destination / "w01_target_bridge_true6.o"
    engine = destination / "engine_w01_probe_true6"
    cpp.write_text(source, encoding="utf-8")
    command = ["g++", "-std=c++14", "-O2", "-Wall", "-Wextra", "-c", str(cpp), "-o", str(obj)]
    if run_logged(command, destination / "compile.log"):
        raise RuntimeError("Unable to compile the 6 µs probe bridge. See compile.log.")
    receipt = json.loads((known / "build_receipt.json").read_text(encoding="utf-8"))
    link = receipt["link_command"]
    old_bridge = str(known / "w01_target_bridge.o")
    if link.count(old_bridge) != 1 or link.count(receipt["engine"]) != 1:
        raise ValueError("Expected one bridge and one executable in the frozen link command")
    link = [str(obj) if item == old_bridge else str(engine) if item == receipt["engine"] else item for item in link]
    if run_logged(link, destination / "link.log"):
        raise RuntimeError("Unable to link the 6 µs probe. See link.log.")
    write_status(destination / "build_receipt.json", {
        "engine_sha256": sha256(engine), "source_sha256": sha256(cpp),
        "frozen_resol_object_sha256": RESOL_SHA, "compile": command, "link": link,
    })
    return engine


def target_header(path):
    with path.open("rb") as f:
        magic, total, moving, records, captures = struct.unpack("<8siiqq", f.read(32))
        if (magic, total, moving) != (b"W01NAT2\0", 403, 193) or records != captures + 1:
            raise ValueError("Invalid 6 µs target header")
        width = 68 + 48 * moving
        offset = 32 + 24 * total
        if path.stat().st_size != offset + records * width:
            raise ValueError("Invalid 6 µs target size")
        for cycle in (0, 1, captures - 1, captures):
            f.seek(offset + cycle * width)
            index, tt, dt1, dt2 = struct.unpack("<iddd", f.read(28))
            if (index != cycle or abs(tt - cycle * STEP) > 3e-12 or dt2 != STEP
                    or dt1 != (0.0 if cycle == 0 else STEP)):
                raise ValueError(f"6 µs target clock mismatch at cycle {cycle}")
        if not (captures - 1) * STEP <= END_S < captures * STEP:
            raise ValueError("6 µs target does not cover the complete trajectory")
    return offset, width, captures


def verify_force(force, target):
    offset, width, expected = target_header(target)
    with target.open("rb") as q, force.open("rb") as r:
        magic, total, ndof, count = struct.unpack("<8siiq", r.read(24))
        if (magic, total, ndof, count) != (b"W01NCF2\0", 403, 257, expected):
            raise ValueError("6 µs labels must cover all captured native cells")
        frame = 28 + 8 * ndof
        header = 24 + 24 * ndof
        if force.stat().st_size != header + count * frame:
            raise ValueError("Invalid 6 µs label file size")
        for cycle in range(count):
            r.seek(header + cycle * frame)
            q.seek(offset + cycle * width)
            if r.read(28) != q.read(28):
                raise ValueError(f"6 µs target and label clocks differ at cycle {cycle}")
    return count


def stage_probe(scratch, source, target):
    for name in CORE:
        shutil.copyfile(source / name, scratch / name)
    deck = scratch / "CONTACT_0001.rad"
    lines = deck.read_text().splitlines()
    lines[lines.index("/DTIX") + 1] = f"{STEP:.16e} {STEP:.16e}"
    lines[lines.index("/RUN/CONTACT/1") + 1] = f"{END_S:.16e}"
    deck.write_text("\n".join(lines) + "\n")
    metadata_path = scratch / "geometry.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata.update(end_s=END_S, dt_cap_s=STEP)
    write_status(metadata_path, metadata)
    (scratch / "w01_target_native.bin").symlink_to(target)
    (scratch / "w01_probe_mode.on").touch()


def run_probe(repo, output, native, source, target, cpu):
    engine = build_probe(native, output / "probe_build")
    archive = output / "probe"
    archive.mkdir()
    log = archive / "engine.log"
    with tempfile.TemporaryDirectory(prefix="w01_true6_probe_") as local:
        scratch = Path(local)
        stage_probe(scratch, source, target)
        rad = repo / "FEM/Fortran/OpenRadioss"
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   RAD_CFG_PATH=str(rad / "hm_cfg_files"), LD_LIBRARY_PATH=str(rad / "exec"))
        command = ["taskset", "-c", str(cpu), str(engine), "-i", "CONTACT_0001.rad"]
        try:
            rc = run_logged(command, log, cwd=scratch, env=env, timeout=5400)
        finally:
            for file in scratch.iterdir():
                if file.is_file() and not file.is_symlink():
                    shutil.copyfile(file, archive / file.name)
        (archive / "exit_code.txt").write_text(f"{rc}\n")
    if rc or "NORMAL TERMINATION" not in log.read_text(errors="replace"):
        raise RuntimeError(f"6 µs target probe halted with rc={rc}; see probe/engine.log")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("probe", "replay", "preflight"))
    parser.add_argument("--repo", default=SOURCE_REPO, type=Path)
    parser.add_argument("--output", default=F_ROOT / "feedback_reference_true6us_01", type=Path)
    parser.add_argument("--cpu", type=int)
    args = parser.parse_args()
    repo = args.repo.resolve()
    output = args.output.resolve()
    native = repo / REL / "replay_native_v02"
    source = native / "matched_diag_01/r1_replay"
    if args.stage == "preflight":
        probe_inputs(native)
        print("TRUE6_FROZEN_PROBE_INPUTS_OK")
        return
    if os.name == "nt":
        raise RuntimeError("Launch the 6 µs native stages from Ubuntu")
    available = os.sched_getaffinity(0)
    cpu = args.cpu if args.cpu is not None else (14 if 14 in available else min(available))
    if cpu not in available:
        raise ValueError(f"CPU {cpu} is outside allowed affinity")
    target = output / "target/w01_target.bin"
    _, _, expected_captures = target_header(target)
    target_digest = sha256(target)
    target_receipt = json.loads((target.parent / "target_audit.json").read_text(encoding="utf-8"))
    if target_receipt["sha256"] != target_digest or target_receipt["capture_count"] != expected_captures:
        raise ValueError("6 µs target differs from the preparation receipt")
    if args.stage == "probe":
        run_probe(repo, output, native, source, target, cpu)
        return

    force = output / "labels/correction_native.bin"
    actual = verify_force(force, target)
    force_digest = sha256(force)
    label_receipt = json.loads((force.parent / "label_audit.json").read_text(encoding="utf-8"))
    if label_receipt["force_table_sha256"] != force_digest or label_receipt["native_dt_s"] != STEP:
        raise ValueError("6 µs nominal force differs from the native label receipt")
    engine = F_ROOT / "feedback_reference_pulse_01/build/engine_w01_feedback"
    receipt = verify_reused_engine(repo, native, engine)
    settings = ReplaySettings(end_s=END_S, start_cycle=0, stop_cycle=actual, pulse_cycle=0,
                              pulse_dv=0.0, step=STEP)
    summary = {"phase": "replaying", "step_s": STEP, "requested_end_s": END_S, "engine": receipt,
               "target_sha256": target_digest, "force_sha256": force_digest, "runs": {}}
    status_path = output / "replay_status.json"
    for name, gains in (("fixed_force", (0.0, 0.0)), ("reference_feedback", FEEDBACK)):
        summary["current_case"] = name
        write_status(status_path, summary)
        summary["runs"][name] = run_case(repo, output, name, engine, cpu, source, force, target, gains,
                                         settings=settings, nominal_force_sha256=force_digest,
                                         target_sha256=target_digest)
    summary["phase"] = "both_processes_exited"
    write_status(status_path, summary)
    compare_traces(output, settings=settings)


if __name__ == "__main__":
    main()
