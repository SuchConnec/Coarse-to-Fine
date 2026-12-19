"""Compare production W01 CLI runs with and without the optional applied-force trace."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import statistics
import subprocess
import time

import psutil


HERE = Path(__file__).resolve().parent
W01 = HERE.parents[1]
ARCHIVE = Path("F:/Coarse-to-Fine/W01-C2F")
DEST = ARCHIVE / HERE.name
MODEL = ARCHIVE / "c64r1_compact_training_v01/validation/initial34/models/speed_1p925/models"
SOURCE = W01 / "runs/radial_grid_c64r1_20261125_r01/speed_1p925/coarse_raw"
ENGINE = W01 / "runs/c64r1_applied_trace_20261130_r01/build_c64r1/engine_w01_feedback"
PREVIOUS = W01 / "runs/c64r1_pd_runtime_20261130_r01"
CPU = 2
LANE = "explicit_reference"
CASES = {"ram_off": (90, True, False), "ram_on": (90, True, True),
         "f_on": (14, False, True), "f_off": (14, False, False),
         "f_off_full": (90, False, False),
         "ram_on_short": (14, True, True), "ram_off_short": (14, True, False)}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    temp = path.with_suffix(".next")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def wsl(path):
    return "/mnt/" + path.drive[0].lower() + path.as_posix()[2:]


def host_processes():
    sample = {}
    for item in psutil.process_iter(("name", "cpu_times", "create_time")):
        info = item.info
        if (info.get("name") or "").lower().startswith(("engine", "vmmem", "python")) and info["cpu_times"]:
            sample[(item.pid, info["create_time"], info["name"])] = sum(info["cpu_times"][:2])
    return sample


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


def run(name):
    duration, ram, trace = CASES[name]
    out = DEST / name
    out.mkdir(parents=True, exist_ok=False)
    command = ["wsl.exe", "-d", "Ubuntu", "--exec", "python3", "-B",
               wsl(W01 / "run_w01_c64r1_replay.py"), "run", "--grid", "C64R1",
               "--source", wsl(SOURCE), "--engine", wsl(ENGINE), "--output", wsl(out),
               "--lane", LANE, "--models", wsl(MODEL), "--cpu", str(CPU),
               "--end-s", str(duration / 1000)]
    if ram:
        command.append("--ram-workdir")
    if not trace:
        command.append("--no-applied-force-trace")
    print(name, "starting", datetime.now(timezone.utc).isoformat(), flush=True)
    with (out / "cli.log").open("wb") as log:
        launch = time.perf_counter()
        child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        previous = host_processes()
        samples = []
        psutil.cpu_percent(percpu=True)
        previous_time = time.perf_counter()
        while child.poll() is None:
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
            now = time.perf_counter()
            current = host_processes()
            elapsed = now - previous_time
            cores = {f"{pid}/{exe}": round((current[key] - previous[key]) / elapsed, 3)
                     for key in previous.keys() & current.keys() for pid, _, exe in [key]}
            usage = psutil.cpu_percent(percpu=True)
            samples.append(dict(elapsed=elapsed, since_launch_s=now-launch, host_cpu_busy_percent=usage,
                                active_cores={k:v for k,v in cores.items() if v >= .05}))
            previous, previous_time = current, now
        cli_wall = time.perf_counter() - launch
    save(out / "host_samples.json", samples)
    if child.returncode:
        raise RuntimeError(f"{name} CLI returned {child.returncode}; see {out / 'cli.log'}")
    folder = out / LANE
    state = read(folder / "status.json")
    cells = duration * 2000
    if not (state["normal_termination"] and state["completed_planned_force_cells"]
            and state["applied_force_cells"] == cells and state["native_step_s"] == .5e-6
            and state["applied_force_trace_enabled"] == trace and state["ram_workdir"] == ram
            and state["native_force_audit"]["max_nonactive_change_n"] == 0
            and state["native_force_audit"]["max_clock_difference_s"] == 0
            and state["fine_target_staged"] is False):
        raise ValueError(f"{name} native completion, trace, placement or audit mismatch")
    actual = folder / "w01_native_applied.bin"
    if actual.exists() != trace or (trace and actual.stat().st_size != 3120 + cells * 1060):
        raise ValueError(f"{name} applied trace has unexpected existence/extent")
    if (folder / "selected_states.bin").stat().st_size != (cells//2) * 4136:
        raise ValueError(f"{name} observed frame count differs")
    progress = {}
    for cycle, wall in re.findall(r"NC=\s*(\d+)\s+T=[^\n]*\n\s*ELAPSED TIME=\s*([0-9.]+)",
                                  (folder / "engine.log").read_text(errors="replace")):
        progress[int(cycle)] = float(wall)
    result = {k:v for k,v in state.items() if k.endswith("_wall_s")}
    result.update(folder=str(folder), trace=trace, ram=ram, duration_ms=duration,
                  cpu=CPU, cycles=cells, observed_frames=cells//2, cli_wall_s=cli_wall,
                  engine_sha256=state["engine"]["sha256"],
                  current_model_sha256=state["model_fit_receipt"]["sha256"],
                  actual_force_bytes=actual.stat().st_size if trace else 0,
                  setup_engine_archive_s=sum(state[k] for k in ("stage_wall_s","engine_wall_s","archive_wall_s")),
                  progress_elapsed_s=progress, host_samples=str(out/"host_samples.json"))
    save(HERE / (name+".json"), result)
    save(out/"timing.json", result)
    print(name, json.dumps({k:v for k,v in result.items() if k.endswith("_wall_s")}), flush=True)


def validate():
    trials, verification = {}, {}
    complete = [name for name in CASES if (HERE / (name+".json")).is_file()]
    previous = read(PREVIOUS / "full_verification.json")
    primary = ("selected_states.bin","panel_history.csv","otto_gpts_history.csv","CONTACT_0001.rad")
    for name in complete:
        trial = read(HERE / (name+".json"))
        folder = Path(trial["folder"])
        full = trial["duration_ms"] == 90
        archive = Path(previous["archive"].replace("/mnt/f/", "F:/")) if full else ARCHIVE/PREVIOUS.name/"f_pd"
        baseline = ({key:value["archive_sha256"] for key,value in previous["files"].items()} if full else
                    read(PREVIOUS / "f_pd.json")["hashes"])
        hashes = {}
        for field in (*primary,"node_mapping.csv","w01_native_force_audit.json","w01_native_applied.bin"):
            if field == "w01_native_applied.bin" and not trial["trace"]:
                continue
            observed = digest(folder / field)
            expected = baseline[field] if field in baseline else digest(archive / field)
            if field == "w01_native_force_audit.json" and not trial["trace"]:
                # A build can add an explicit disabled-trace marker to its diagnostic receipt.
                old, new = read(archive / field), read(folder / field)
                equal = all(new.get(k) == v for k,v in old.items())
            else:
                equal = observed == expected
            hashes[field] = dict(sha256=observed, expected=expected, equivalent=equal,
                                 bytes=(folder / field).stat().st_size)
        verification[name] = hashes
        trials[name] = {k:v for k,v in trial.items() if k != "progress_elapsed_s"}
        native_log = (folder / "CONTACT_0001.out").read_text(errors="replace")
        cpu_times = native_log.split("** CUMULATIVE CPU TIME SUMMARY **")[1].split("** ELAPSED TIME **")[0]
        trials[name]["native_user_cpu_s"] = float(re.search(r"^ TOTAL\.+:\s*([\d.E+-]+)",cpu_times,re.M)[1])
        trials[name]["native_elapsed_s"] = float(re.search(r"ELAPSED TIME\s*=\s*([\d.]+) s",native_log)[1])
    if len({trial["engine_sha256"] for trial in trials.values()}) != 1:
        raise ValueError("Different engines used across trials")
    pairs = {}
    for a,b in (("ram_on","ram_off"),("f_on","f_off"),("ram_on_short","ram_off_short"),
                ("f_off_full","ram_off")):
        if a not in complete or b not in complete:
            continue
        first,second = (read(HERE/(case+".json")) for case in (a,b))
        changes = {}
        for metric in ("engine_wall_s","archive_wall_s","setup_engine_archive_s","solve_wall_s"):
            changes[metric] = dict(first=first[metric], second=second[metric],
                                   saved_s=first[metric]-second[metric],
                                   saved_percent=100*(1-second[metric]/first[metric]))
        duration = 10000 if first["duration_ms"]==90 else 2000
        ends = range(1000+duration, first["cycles"], duration)
        progress = {}
        for end in ends:
            start = str(end-duration)
            times = []
            for trial in (first,second):
                values = trial["progress_elapsed_s"]
                if start in values and str(end) in values:
                    times.append(values[str(end)]-values[start])
            if len(times) == 2:
                progress[f"{start}_{end}"] = [round(x, 4) for x in times]
        pairs[f"{a}_vs_{b}"] = dict(changes=changes, matched_block_wall_s=progress)
    for trial in trials.values():
        samples = read(Path(trial["host_samples"]))
        ten_sec = [s for s in samples if s["elapsed"] >= 7]
        if ten_sec:
            cpu = [sum(v for k,v in s["active_cores"].items() if "engine_win64" in k.lower()) for s in ten_sec]
            trial["windows_native_engine_cores"] = dict(median=statistics.median(cpu), min=min(cpu), max=max(cpu))
    result = dict(speed_m_s=1.925,training_donors=34,lane=LANE,CPU=CPU,results=trials,
                  checks=verification,comparison=pairs)
    save(HERE/"summary.json", result)
    save(DEST/"summary.json", result)
    if not all(entry["equivalent"] for rows in verification.values() for entry in rows.values()):
        raise ValueError("An output differs from the archived reference")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cases", nargs="*", choices=tuple(CASES)+("verify",))
    args = parser.parse_args()
    if any(case != "verify" for case in args.cases):
        deadline = time.monotonic() + 600
        receipt = ENGINE.parent / "build_receipt.json"
        while not receipt.is_file() or read(receipt).get("optional_applied_trace") is not True:
            if time.monotonic() >= deadline:
                raise TimeoutError("The updated native build has not published its capability receipt")
            time.sleep(3)
    for case in args.cases:
        if case == "verify":
            validate()
        else:
            run(case)
