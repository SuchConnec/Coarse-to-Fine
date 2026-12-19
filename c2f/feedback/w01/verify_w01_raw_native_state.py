"""Compare original and native-state C64R1 Engines on one identical nonzero-contact raw prefix."""
from argparse import ArgumentParser
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import re
import struct
import subprocess
import time

import run_w01_raw_campaign as raw
import run_w01_speed_references as native
from run_reference_feedback import sha256, write_status
import w01_raw_native_state as state


END = .01325
CASE = "speed_1p73"
COMPARE = ("selected_states.bin", "otto_gpts_history.csv", "panel_history.csv", "node_mapping.csv", "CONTACTT01")


def th_payload(path):
    """Hash all RADIOSS TH bytes with only its 24-byte run creation timestamp normalized."""
    raw = bytearray(path.read_bytes())
    initial_length, = struct.unpack_from(">I", raw)
    second = initial_length+8
    length, = struct.unpack_from(">I", raw, second)
    initial_trailer, = struct.unpack_from(">I", raw, 4+initial_length)
    trailer, = struct.unpack_from(">I", raw, second+4+length)
    stamp = bytes(raw[second+4:second+28])
    date = rb"(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun) (?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) [ 0-3][0-9] [0-2][0-9]:[0-5][0-9]:[0-6][0-9] [0-9]{4}"
    if initial_trailer != initial_length or length != trailer or length != 80 or not re.fullmatch(date, stamp):
        raise ValueError(f"Unrecognized native time-history creation-date record: {path}")
    raw[second+4:second+28] = b" "*24
    return hashlib.sha256(raw).hexdigest(), stamp.decode("ascii")


def source_prefix_matches(short, full):
    expected = hashlib.sha256()
    remaining = short.stat().st_size
    with full.open("rb") as raw:
        while remaining:
            chunk = raw.read(min(4 << 20, remaining))
            if not chunk:
                raise ValueError("Archived long raw observer ended before the reference prefix")
            expected.update(chunk)
            remaining -= len(chunk)
    return expected.hexdigest() == sha256(short)


def elapsed(folder):
    matched = re.findall(r"(?m)^\s*ELAPSED TIME\s*=\s*([0-9.]+)\s*s\s*$", (folder/"engine.log").read_text(errors="replace"))
    if not matched:
        raise ValueError(f"Missing engine elapsed time in {folder}")
    return float(matched[-1])


def launch(source, job, label, engine, cpu):
    root = state.PROVEN / "short_validation"
    root.mkdir(exist_ok=True)
    for folder in sorted(root.glob(label + "_*"), reverse=True):
        if (folder / "completed.json").is_file():
            receipt = state.read(folder / "completed.json")
            if receipt["engine_sha256"] == sha256(engine) and receipt["restart_sha256"] == sha256(source / native.RESTART):
                return folder, receipt
    folder = root / f"{label}_{time.time_ns()}"
    folder.mkdir()
    for item in (*native.CORE, native.RESTART, "CONTACT_0000.out"):
        shutil.copyfile(source / item, folder / item)
    deck = folder / "CONTACT_0001.rad"
    rows = deck.read_text(encoding="ascii").splitlines()
    rows[rows.index("/RUN/CONTACT/1")+1] = f"{END:.17g}"
    deck.write_text("\n".join(rows)+"\n", encoding="ascii")
    if label == "state":
        state.write_config(folder)
    _, _, env = raw.commands(raw.HERE.parent)
    env.update(TMPDIR=str(folder), TMP=str(folder), TEMP=str(folder))
    cmd = ["taskset", "-c", str(cpu), str(engine), "-i", "CONTACT_0001.rad"]
    with (folder / "engine.log").open("xb") as log:
        execution = subprocess.run(cmd, cwd=folder, env=env, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT, timeout=1800)
    (folder / "exit_code.txt").write_text(str(execution.returncode)+"\n")
    clock = raw.completed_clock(folder, job)
    receipt = dict(folder=str(folder), cpu=cpu, engine_sha256=sha256(engine), restart_sha256=sha256(source/native.RESTART),
                   deck_sha256=sha256(deck), clock=clock)
    write_status(folder / "completed.json", receipt)
    return folder, receipt


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=int, required=True)
    args = parser.parse_args()
    if os.name != "posix" or args.cpu not in os.sched_getaffinity(0) or not state.PROVEN.resolve().is_relative_to("/mnt/f"):
        parser.error("Run on a permitted WSL CPU with the dedicated F validation root")
    data = state.EXPANSION / "cases" / CASE / "coarse_r1"
    pointer = state.read(data / "raw_status.json")
    if pointer["state"] != "complete":
        raise ValueError("Expected complete 1.73 m/s training raw archive")
    source = data / pointer["attempt_relative"]
    if not source.resolve().is_relative_to(data) or sha256(source / "CONTACT_0000.rad") != pointer["input_sha256"]["CONTACT_0000.rad"]:
        raise ValueError("Wrong source training deck")
    _, baseline, _ = raw.commands(raw.HERE.parent)
    if sha256(baseline) != pointer["engine_sha256"]:
        raise ValueError("Short native baseline differs from the original training solver")
    job = raw.Job(CASE,"coarse_r1",1.73,data,{},END)
    a, old = launch(source, job, "baseline", baseline, args.cpu)
    b, new = launch(source, job, "state", state.EXECUTABLE, args.cpu)
    if old["deck_sha256"] != new["deck_sha256"] or old["clock"]["native_cycles"] != new["clock"]["native_cycles"]:
        raise ValueError("Different input deck or native clock")
    outputs = {}
    for member in COMPARE:
        x,y = sha256(a/member),sha256(b/member)
        outputs[member] = dict(original=x, instrumented=y, identical=x == y, bytes=(a/member).stat().st_size)
        if member == "CONTACTT01":
            first, da = th_payload(a/member)
            second, db = th_payload(b/member)
            outputs[member].update(identical=first == second, original_physics_sha256=first,
                instrumented_physics_sha256=second, original_creation_time=da, instrumented_creation_time=db,
                comparison="All bytes except the 24-byte ASCII wall-clock field in RADIOSS TH header record 2")
    with (a / "otto_gpts_history.csv").open(newline="", encoding="ascii") as f:
        contact = sum(int(row["active"]) > 0 for row in csv.DictReader(f))
    verified = state.verify(b, new["clock"]["native_cycles"])
    historical_prefix = source_prefix_matches(a/"selected_states.bin", source/"selected_states.bin")
    wall = dict(original=elapsed(a), buffered_writer=elapsed(b))
    extra = {}
    earlier_build = state.PROVEN / "build/build.json"
    if earlier_build.is_file():
        earlier = state.read(earlier_build)["engine_sha256"]
        previous = next((p.parent for p in sorted((state.PROVEN/"short_validation").glob("state_*/completed.json"))
                         if state.read(p)["engine_sha256"] == earlier), None)
        if previous is not None:
            if sha256(previous/state.NAME) != verified["sha256"]:
                raise ValueError("Buffered native rows differ from the initial per-cycle observer")
            extra = dict(every_native_byte_identical=True, prior_engine_sha256=earlier,
                         prior_folder=str(previous), native_state_sha256=verified["sha256"])
            wall["per_cycle_writer"] = elapsed(previous)
    okay = all(row["identical"] for row in outputs.values()) and contact > 0 and historical_prefix
    if not okay:
        raise ValueError(f"Original observations, clock or contact changed: cycles={contact}, outputs={outputs}")
    result = dict(schema="w01-free-coarse-native-state-validation-v1", passed=True, speed_m_s=1.73, end_s=END,
                  raw_origin=str(source), restart_sha256=new["restart_sha256"], deck_sha256=new["deck_sha256"],
                  baseline_folder=str(a), observer_folder=str(b), baseline_sha256=old["engine_sha256"],
                  state_engine_sha256=new["engine_sha256"], new_state=verified, legacy_outputs=outputs,
                  historical_raw_observer_prefix_bitwise_equal=historical_prefix, active_contact_cycles=contact,
                  buffered_vs_original_writes=extra, observed_engine_wall_s=wall)
    if state.RECEIPT.is_file():
        prior = state.read(state.RECEIPT)
        # Timings are descriptive. The accepted input, native kinematics and every physics digest stay frozen.
        if {k:v for k,v in prior.items() if k != "observed_engine_wall_s"} != {
                k:v for k,v in result.items() if k != "observed_engine_wall_s"}:
            raise ValueError("A different acceptance receipt already exists in this frozen validation root")
    write_status(state.RECEIPT, result)
    print(state.RECEIPT, verified["native_cycles"], verified["original_observer_frames_checked"], contact, flush=True)


if __name__ == "__main__":
    main()
