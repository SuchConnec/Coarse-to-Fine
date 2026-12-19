"""Schedule and resume manifest-driven W01 raw meshes without overwriting attempts."""

from argparse import ArgumentParser
from contextlib import contextmanager
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PureWindowsPath
import shutil
import struct
import subprocess
import sys
from tempfile import mkdtemp
import time

import run_w01_speed_references as native
import w01_raw_native_state as native_state
from run_reference_feedback import sha256, write_status


HERE = Path(__file__).resolve().parent
ASSETS = {"coarse_r1": "C64R1", "coarse_r2": "C64R2", "fine_f2": "F2"}
R1_RAW_MESHES = ("coarse_r1", "fine_f2")
REQUIRED_OUTPUTS = (native.RESTART, "CONTACTT01", "node_mapping.csv", "panel_history.csv", "selected_states.bin")
POLL_S = 3.0
OBSERVER_S = 1e-6
ACTIVE_STATES = {"starting", "starter", "engine", "archiving", "legacy_active", "adopting_dispatch"}
ISOLATED_RAW_SCHEMA = "w01-isolated-raw-depth-measurement-build-v1"
ISOLATED_RAW_NAMES = {"raw": "engine_w01_raw_no_depth", "native_state": "engine_w01_raw_state_no_depth"}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def linux_path(value):
    path = PureWindowsPath(value)
    if len(path.drive) == 2 and path.drive[1] == ":":
        return Path("/mnt") / path.drive[0].lower() / Path(*path.parts[1:])
    return Path(value)


def local_path(value):
    if os.name != "nt":
        return linux_path(value)
    path = Path(value)
    if value.startswith("/mnt/") and len(value) >= 7 and value[6] == "/":
        return Path(value[5].upper() + ":/" + value[7:])
    return path


@dataclass(frozen=True)
class Job:
    case: str
    asset: str
    speed: float
    root: Path
    checksums: dict
    end_s: float
    role: str = "train"

    @property
    def key(self):
        return f"{self.case}/{self.asset}"

    @property
    def mesh(self):
        return ASSETS[self.asset]

    @property
    def is_fine(self):
        return self.asset == "fine_f2"

    @property
    def pointer(self):
        return self.root / "raw_status.json"

    @property
    def identity(self):
        fields = (self.case, self.asset, self.speed, self.end_s, self.checksums)
        return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


def manifest_jobs(root, path):
    manifest = read(path)
    if manifest["native_step_s"] != native.DT:
        raise ValueError("W01 raw campaign requires the frozen native 0.25-us step")
    jobs = {}
    used_paths = set()
    roster = manifest["cases"]
    order = manifest.get("raw_case_order", [])
    if (not isinstance(order, list) or len(set(order)) != len(order) or any(case not in roster for case in order)):
        raise ValueError("Manifest raw_case_order must list distinct existing case IDs")
    for case in dict.fromkeys((*order, *roster)):
        item = roster[case]
        if not case or case in (".", "..") or Path(case).name != case or "\\" in case:
            raise ValueError(f"Invalid W01 case identifier: {case}")
        speed = item["speed_m_s"]
        for asset, spec in item["decks"].items():
            directory = (root / local_path(spec["path"])).resolve()
            if not directory.is_relative_to(root) or directory == root or directory in used_paths:
                raise ValueError(f"Raw deck must use a unique directory inside the dataset: {directory}")
            if asset not in ASSETS or spec["grid"] != ASSETS[asset] or set(spec["sha256"]) != set(native.CORE):
                raise ValueError(f"Invalid mesh or six-file deck manifest for {case}/{asset}")
            geometry = read(directory / "geometry.json")
            end = geometry["end_s"]
            if (geometry["level"] != ASSETS[asset] or geometry["drive_speed_mps"] != speed
                    or geometry["dt_cap_s"] != native.DT or not math.isfinite(end) or not 0 < end <= 1):
                raise ValueError(f"Deck geometry disagrees with manifest: {directory}")
            job = Job(case, asset, speed, directory, spec["sha256"], end, item.get("role", "train"))
            jobs[job.key] = job
            used_paths.add(directory)
    return jobs


def verify_deck(job, folder):
    if any(sha256(folder / name) != digest for name, digest in job.checksums.items()):
        raise ValueError(f"Raw deck changed since staging: {folder}")
    lines = (folder / "CONTACT_0001.rad").read_text(encoding="ascii").splitlines()
    step = tuple(map(float, lines[lines.index("/DTIX") + 1].split()))
    stop = float(lines[lines.index("/RUN/CONTACT/1") + 1])
    if step != (native.DT, native.DT) or stop != job.end_s:
        raise ValueError(f"Engine deck differs from the staged timestep or stop time: {folder}")


@contextmanager
def lock(path):
    import fcntl

    with path.open("a+b") as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another W01 process holds {path}") from error
        try:
            yield
        finally:
            fcntl.flock(file, fcntl.LOCK_UN)


def linux_process(pid):
    try:
        stat = (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
        if stat[0] == "Z":
            return None
        boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        return {"pid": pid, "start_ticks": int(stat[19]), "boot_id": boot_id}
    except (OSError, IndexError, ValueError):
        return None


def verified_alive(identity):
    return bool(identity and os.name != "nt" and linux_process(identity["pid"]) == identity)


def topology_group(cpu):
    path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
    values = []
    for segment in path.read_text().strip().split(","):
        first, marker, last = segment.partition("-")
        values.extend(range(int(first), int(last) + 1) if marker else [int(first)])
    if cpu not in values:
        raise ValueError(f"CPU {cpu} has inconsistent WSL topology")
    return tuple(sorted(values))


def verified_cpus(explicit):
    affinity = sorted(os.sched_getaffinity(0))
    pool = affinity if explicit is None else [int(part) for part in explicit.split(",")]
    if not pool or len(set(pool)) != len(pool) or not set(pool) <= set(affinity):
        raise ValueError(f"Requested CPU list lies outside the WSL affinity mask {affinity}")
    groups = {}
    for cpu in pool:
        group = topology_group(cpu)
        if explicit is not None and group in groups:
            raise ValueError(f"CPUs {groups[group]} and {cpu} are siblings on the same physical core")
        groups.setdefault(group, cpu)
    return list(groups.values())


def commands(repo):
    fem = repo / "FEM"
    radioss = fem / "Fortran/OpenRadioss"
    starter = radioss / "starter/cbuild_starter_linux64_gf/starter_linux64_gf"
    engine = fem / "v016_learning/panel_impact_v157/build/engine"
    environment = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                       RAD_CFG_PATH=str(radioss / "hm_cfg_files"), LD_LIBRARY_PATH=str(radioss / "exec"))
    return starter, engine, environment


def verify_engine_build(root, repo, manifest, folder):
    if folder is None:
        return None
    if root != native_state.WIDE_EXPANSION.resolve() or read(manifest).get("schema") != "w01-wide-speed-cohort-v1":
        raise ValueError("The isolated measurement-only raw Engines are scoped to the staged wide W01 campaign")
    if folder.parent != (HERE / "runs").resolve():
        raise ValueError("Use an isolated raw Engine build under w01_feedback_v01/runs")
    receipt_path = folder / "build_receipt.json"
    digest = sha256(receipt_path)
    receipt = read(receipt_path)
    contact_scope = receipt.get("contact_scope", {})
    if (receipt.get("schema") != ISOLATED_RAW_SCHEMA or receipt.get("contact_depth_cutoff_enabled") is not False
            or "contact_guard_m" not in receipt or receipt["contact_guard_m"] is not None
            or receipt.get("solver_launched") is not False or set(receipt["engines"]) != set(ISOLATED_RAW_NAMES)
            or contact_scope.get("closed_slave_nodes") != [65, 257]
            or receipt.get("penetration_history_field") != "penetration_m"
            or receipt.get("old_raw_engine_sha256") != sha256(commands(repo)[1])):
        raise ValueError(f"Unexpected measurement-only raw build contract: {receipt_path}")
    engines = {}
    for key, name in ISOLATED_RAW_NAMES.items():
        source = receipt["engines"][key]
        path = local_path(source["path"]).resolve(strict=True)
        if (path != folder / name or sha256(path) != source["sha256"] or path.stat().st_size != source["bytes"]
                or (os.name != "nt" and not os.access(path, os.X_OK))):
            raise ValueError(f"Isolated raw Engine differs from its build receipt: {path}")
        engines[key] = dict(path=str(path), sha256=source["sha256"])
    if sha256(receipt_path) != digest:
        raise ValueError(f"Isolated raw Engine receipt changed during verification: {receipt_path}")
    return dict(schema=ISOLATED_RAW_SCHEMA, receipt=str(receipt_path), receipt_sha256=digest,
                contact_depth_cutoff_enabled=False, contact_guard_m=None, engines=engines)


def live_native_paths(engine, isolated=None):
    running = {}
    engines = {engine, native_state.EXECUTABLE}
    if isolated is not None:
        engines.update(Path(record["path"]) for record in isolated["engines"].values())
    for entry in Path("/proc").glob("[0-9]*"):
        try:
            executable = (entry / "exe").resolve(strict=True)
            if (executable not in engines and not (executable.name in ISOLATED_RAW_NAMES.values()
                    and executable.parent.parent == HERE / "runs")):
                continue
            cpus = os.sched_getaffinity(int(entry.name))
            directory = (entry / "cwd").resolve(strict=True)
        except (OSError, RuntimeError):
            continue
        running[directory] = cpus
    return running


def detached_dispatches(root, jobs):
    """Recognize matching WSL workers that have started before their pointer is written."""
    found = {}
    script = Path(__file__).resolve()
    for entry in Path("/proc").glob("[0-9]*"):
        try:
            argv = [os.fsdecode(word) for word in (entry / "cmdline").read_bytes().split(b"\0") if word]
            index = argv.index("worker")
            if index == 0 or Path(argv[index - 1]).resolve() != script:
                continue
            raw_root = argv[argv.index("--dataset-root", index) + 1]
            if Path(raw_root).resolve() != root:
                continue
            case = argv[argv.index("--case", index) + 1]
            asset = argv[argv.index("--mesh", index) + 1]
            cpu = int(argv[argv.index("--cpu", index) + 1])
            identity = linux_process(int(entry.name))
        except (OSError, RuntimeError, ValueError, IndexError):
            continue
        key = f"{case}/{asset}"
        if key in jobs and identity is not None:
            found[key] = {"state": "adopting_dispatch", "selected_cpu": cpu, "worker": identity}
    return found


def completed_clock(folder, job):
    log = folder / "engine.log"
    if int((folder / "exit_code.txt").read_text(encoding="ascii")) != 0 or "NORMAL TERMINATION" not in log.read_text(errors="replace"):
        raise ValueError(f"No normal Engine completion at {folder}")
    listing = (folder / "CONTACT_0000.out").read_text(errors="replace")
    if not any(float(line.split()[-1]) == 600.0 for line in listing.splitlines() if "ALPHA IN Y-DIRECTION" in line):
        raise ValueError(f"Starter did not confirm the original preload damping at {folder}")
    sizes = {name: (folder / name).stat().st_size for name in REQUIRED_OUTPUTS}
    if min(sizes.values()) <= 0:
        raise ValueError(f"Incomplete native output at {folder}")
    last_time = expected_time = 0.0
    count = 0
    max_error = 0.0
    with (folder / "panel_history.csv").open(encoding="ascii", newline="") as stream:
        reader = csv.reader(stream)
        fields = next(reader)
        indices = [fields.index(name) for name in ("cycle", "time_s", "dt1", "dt2")]
        for cycle, row in enumerate(reader):
            stored_cycle, last_time, dt1, dt2 = (float(row[i]) for i in indices)
            error = abs(last_time - expected_time)
            if (stored_cycle != cycle or dt1 != (native.DT if cycle else 0.0) or dt2 != native.DT
                    or not math.isfinite(last_time) or error > 1e-12):
                raise ValueError(f"Raw native clock differs from 0.25 us at cycle {cycle}: {folder}")
            max_error = max(max_error, error)
            expected_time += native.DT
            count += 1
    if not count or not job.end_s - native.DT - 1e-12 <= last_time <= job.end_s + 1e-12:
        raise ValueError(f"Raw native panel did not reach {job.end_s:.9f}s: {folder}")
    geometry = read(folder / "geometry.json")
    width = 8 * (1 + 4 * len(geometry["selected_nodes"]))
    frames, trailing = divmod(sizes["selected_states.bin"], width)
    if trailing or not frames:
        raise ValueError(f"Partial or empty W01 observer row at {folder}")
    with (folder / "selected_states.bin").open("rb") as stream:
        for index in sorted({0, frames // 2, frames - 1}):
            stream.seek(index * width)
            observed, = struct.unpack("<d", stream.read(8))
            if not math.isclose(observed, OBSERVER_S * index, rel_tol=0.0, abs_tol=3e-12):
                raise ValueError(f"Observer clock differs from 1 us at frame {index}: {folder}")
    if observed < job.end_s - OBSERVER_S - 3e-12:
        raise ValueError(f"Observer frames did not cover the requested W01 duration: {folder}")
    return {"normal_termination": True, "native_cycles": count, "native_step_s": native.DT,
            "last_native_time_s": last_time, "observer_frames": frames, "last_observer_time_s": observed,
            "max_native_clock_error_s": max_error, "output_sizes": sizes}


def tail_progress(folder, end_s):
    path = folder / "panel_history.csv"
    try:
        stream = path.open("rb")
    except FileNotFoundError:
        return None
    with stream:
        size = stream.seek(0, os.SEEK_END)
        stream.seek(max(0, size - 16384))
        lines = stream.read().split(b"\n")
    for line in reversed(lines[1:-1]):
        try:
            cycle, physical_time, *_ = line.split(b",")
            reached = float(physical_time)
            if math.isfinite(reached):
                return {"cycle": int(cycle), "time_s": reached,
                        "fraction_of_physical_horizon": max(0.0, min(1.0, reached / end_s))}
        except ValueError:
            continue
    return None


def current_job(job, native_paths):
    try:
        pointer = read(job.pointer)
    except FileNotFoundError:
        if job.root in native_paths:
            return {"state": "legacy_active", "cpu": sorted(native_paths[job.root]),
                    "progress": tail_progress(job.root, job.end_s)}
        return {"state": "pending_legacy_check" if (job.root / "engine.log").exists() else "pending"}
    if pointer["identity"] != job.identity:
        raise ValueError(f"Archived W01 attempt was built from other manifest inputs: {job.pointer}")
    folder = (job.root / pointer["attempt_relative"]).resolve()
    if not folder.is_relative_to(job.root):
        raise ValueError(f"Raw attempt escaped its manifest directory: {folder}")
    state = dict(pointer)
    detail = folder / "raw_attempt_status.json"
    try:
        state.update(read(detail))
    except FileNotFoundError:
        # The worker's last published pointer remains valid during a detail-file replacement.
        pass
    work = Path(state.get("scratch_path", folder))
    if state["state"] in ("starting", "starter", "engine", "archiving"):
        if os.name != "nt" and not (verified_alive(state.get("worker")) or verified_alive(state.get("engine"))
                                     or work in native_paths):
            state["state"] = "interrupted"
    if state["state"] == "complete" and any((folder / name).stat().st_size != size
                                              for name, size in state["clock"]["output_sizes"].items()):
        raise ValueError(f"Completed W01 archive output sizes changed: {folder}")
    state["progress"] = (tail_progress(work, job.end_s) if os.name != "nt" and work.is_dir() else None
                         ) or tail_progress(folder, job.end_s) or state.get("progress")
    return state


def completed_attempt(folder, job, state):
    clock = completed_clock(folder, job)
    if "native_state_profile" in state:
        evidence = native_state.verify(folder, clock["native_cycles"])
        clock["native_state"] = evidence
        clock["output_sizes"][native_state.NAME] = evidence["size_bytes"]
        clock["output_sizes"][native_state.CONFIG] = (folder / native_state.CONFIG).stat().st_size
    return clock


def recover_attempt(job, state):
    if state["state"] != "interrupted":
        return False
    folder = job.root / state["attempt_relative"]
    try:
        work = Path(state.get("scratch_path", folder))
        outputs = (*REQUIRED_OUTPUTS, native_state.NAME, native_state.CONFIG) if "native_state_profile" in state else REQUIRED_OUTPUTS
        if (work != folder and work.is_dir() and not all((folder / name).is_file() for name in outputs)
                and work.name.startswith(f"w01_raw_{job.case}_{job.asset}_")):
            verify_deck(job, work)
            completed_attempt(work, job, state)
            archive_attempt(work, folder)
        if ("native_state_profile" in state and work != folder and (work / native_state.NAME).is_file()
                and sha256(work / native_state.NAME) != sha256(folder / native_state.NAME)):
            raise ValueError(f"Recovered raw states differ from original solver scratch: {folder}")
        verify_deck(job, folder)
        evidence = completed_attempt(folder, job, state)
    except (OSError, ValueError, StopIteration):
        return False
    verified = dict(state, state="complete", accepted_path=str(folder), clock=evidence, recovered_utc=utc_now())
    write_status(folder / "raw_attempt_status.json", verified)
    write_status(job.pointer, verified)
    return True


def archive_attempt(work, folder):
    for source in work.iterdir():
        destination = folder / source.name
        if not source.is_file() or source.is_symlink() or destination.is_file():
            continue
        pending = destination.with_name(f"{destination.name}.copying_{time.time_ns()}")
        with source.open("rb") as original, pending.open("xb") as copy:
            if source.name == native_state.NAME:
                source_digest = hashlib.sha256()
                for block in iter(lambda: original.read(4 << 20), b""):
                    source_digest.update(block)
                    copy.write(block)
            else:
                shutil.copyfileobj(original, copy, length=4 << 20)
        if pending.stat().st_size != source.stat().st_size or destination.exists():
            raise ValueError(f"Native output could not be copied without overwriting: {destination}")
        if source.name == native_state.NAME and sha256(pending) != source_digest.hexdigest():
            raise ValueError(f"Native state archive bytes differ from solver scratch: {destination}")
        pending.rename(destination)


def run_engine(job, folder, status, repo, cpu, state, engine_override=None):
    _, engine, environment = commands(repo)
    if engine_override is not None:
        engine = engine_override
    environment.update(TMPDIR=str(folder), TMP=str(folder), TEMP=str(folder))
    call = ["taskset", "-c", str(cpu), str(engine), "-i", "CONTACT_0001.rad"]
    started = time.time_ns()
    (folder / "engine_start_ns.txt").write_text(f"{started}\n", encoding="ascii")
    with (folder / "engine.log").open("xb") as log:
        process = subprocess.Popen(call, cwd=folder, env=environment, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT)
        state.update(state="engine", engine=linux_process(process.pid), engine_command=call)
        write_status(status, state)
        while process.poll() is None:
            time.sleep(POLL_S)
            state["progress"] = tail_progress(folder, job.end_s)
            write_status(status, state)
        rc = process.returncode
    ended = time.time_ns()
    (folder / "engine_end_ns.txt").write_text(f"{ended}\n", encoding="ascii")
    (folder / "exit_code.txt").write_text(f"{rc}\n", encoding="ascii")
    state["engine_seconds"] = (ended - started) * 1e-9
    state["returncode"] = rc
    if rc:
        raise RuntimeError(f"Native Engine exited {rc}; attempt retained at {folder}")
    return None


def worker(root, repo, job, cpu, retry, scratch_root, isolated=None):
    if cpu not in os.sched_getaffinity(0):
        raise ValueError(f"CPU {cpu} is outside the verified WSL affinity mask")
    core = min(topology_group(cpu))
    locks = root / ".w01_raw_locks"
    locks.mkdir(exist_ok=True)
    with lock(job.root / ".raw_worker.lock"), lock(locks / f"core_{core}.lock"):
        _, engine, _ = commands(repo)
        running = live_native_paths(engine, isolated)
        state = current_job(job, running)
        if state["state"] == "complete" or recover_attempt(job, state):
            return 0
        if state["state"] in ("starting", "starter", "engine", "archiving", "legacy_active"):
            raise RuntimeError(f"A native writer is still active for {job.key}")
        if state["state"] in ("failed", "interrupted") and not retry:
            return 1
        verify_deck(job, job.root)
        if state["state"] == "pending_legacy_check":
            try:
                evidence = completed_clock(job.root, job)
            except (OSError, ValueError, StopIteration) as error:
                archived = {"state": "failed", "case": job.key, "identity": job.identity,
                            "attempt_relative": ".", "legacy_error": repr(error)}
                write_status(job.pointer, archived)
                if not retry:
                    return 1
            else:
                write_status(job.pointer, {"state": "complete", "case": job.key, "identity": job.identity,
                                           "attempt_relative": ".", "accepted_path": str(job.root),
                                           "clock": evidence, "verified_existing_utc": utc_now()})
                return 0
        if any(set(topology_group(other)) & set(topology_group(cpu)) for mask in running.values()
               if len(mask) == 1 for other in mask):
            raise RuntimeError(f"A native W01 Engine is already using physical core {core}")
        profile = native_state.approved_profile(engine) if native_state.eligible(root, job) else None
        if profile:
            profile.update(policy=native_state.POLICY, policy_sha256=sha256(root / native_state.POLICY))
            if native_state.path_on_f(scratch_root) is None:
                scratch_root = (root / "scratch").resolve()
                if native_state.path_on_f(scratch_root) is None:
                    raise ValueError(f"Native state scratch must reside on F: {scratch_root}")
                scratch_root.mkdir(exist_ok=True)
        path = Path("attempts") / str(time.time_ns())
        folder = job.root / path
        folder.mkdir(parents=True, exist_ok=False)
        work = Path(mkdtemp(prefix=f"w01_raw_{job.case}_{job.asset}_", dir=scratch_root)).resolve()
        if work.parent != scratch_root:
            raise ValueError(f"Native scratch escaped its configured parent: {work}")
        current = {"state": "starting", "case": job.key, "mesh": job.mesh, "speed_m_s": job.speed,
                   "identity": job.identity, "attempt_relative": path.as_posix(), "worker": linux_process(os.getpid()),
                   "selected_cpu": cpu, "physical_core_siblings": topology_group(cpu), "started_utc": utc_now(),
                   "requested_end_s": job.end_s, "input_sha256": job.checksums, "scratch_path": str(work)}
        status = folder / "raw_attempt_status.json"
        write_status(status, current)
        write_status(job.pointer, current)
        try:
            for name in native.CORE:
                shutil.copyfile(job.root / name, work / name)
            verify_deck(job, work)
            starter, engine, _ = commands(repo)
            if profile:
                native_state.write_config(work)
                current["native_state_profile"] = profile
                engine = native_state.EXECUTABLE
            if isolated is not None:
                variant = isolated["engines"]["native_state" if profile else "raw"]
                engine = Path(variant["path"])
                if sha256(engine) != variant["sha256"]:
                    raise ValueError(f"Isolated raw Engine changed before launch: {engine}")
                current["isolated_raw_engine"] = {key: isolated[key] for key in (
                    "schema", "receipt", "receipt_sha256", "contact_depth_cutoff_enabled", "contact_guard_m")}
                if profile:
                    profile["baseline_native_state_engine_sha256"] = profile["engine_sha256"]
                    profile["engine_sha256"] = variant["sha256"]
            current.update(state="starter", engine_path=str(engine), engine_sha256=sha256(engine))
            write_status(status, current)
            current["starter"] = native.native_program(repo, work, "starter", starter, "-i", "CONTACT_0000.rad",
                                                        "-np", "1", cpu=cpu, timeout=native.STARTER_TIMEOUT,
                                                        scratch_root=work)
            if not (work / native.RESTART).is_file():
                raise ValueError(f"Starter did not produce a raw restart for {job.key}")
            run_engine(job, work, status, repo, cpu, current, engine_override=engine)
            current.update(state="archiving")
            write_status(status, current)
            archive_attempt(work, folder)
            verify_deck(job, folder)
            current["clock"] = completed_attempt(folder, job, current)
            current.update(state="complete", accepted_path=str(folder))
        except Exception as error:
            current.update(state="failed", error=repr(error))
            try:
                archive_attempt(work, folder)
            except Exception as archive_error:
                current["archive_error"] = repr(archive_error)
        else:
            # Only this worker's newly created, successfully archived WSL scratch may be removed.
            try:
                if work.resolve() != work or work.parent != scratch_root:
                    raise ValueError(f"Scratch location changed before cleanup: {work}")
                shutil.rmtree(work)
                current["scratch_removed"] = True
            except (OSError, ValueError) as cleanup_error:
                current["scratch_cleanup_error"] = repr(cleanup_error)
        current["finished_utc"] = utc_now()
        write_status(status, current)
        write_status(job.pointer, current)
        print(f"{job.key}: {current['state']} ({folder})", flush=True)
        return 0 if current["state"] == "complete" else 1


def select(jobs, cases, meshes):
    names = {job.case for job in jobs.values()}
    if any(case not in names for case in cases):
        raise ValueError(f"Selected case is absent from the frozen manifest: {cases}")
    selected = {key: job for key, job in jobs.items()
                if (not cases or job.case in cases) and (not meshes or job.asset in meshes)}
    if not selected:
        raise ValueError("No raw assets match the requested case and mesh filters")
    return selected


def dispatch_meshes(stage, manifest, requested):
    """Preserve historical R2 for inspection while limiting new extension jobs to R1 and F2."""
    if stage not in ("launch", "worker") or read(manifest).get("schema") not in (
            "w01-extended-speed-cohort-v1", "w01-wide-speed-cohort-v1"):
        return requested
    if set(requested).difference(R1_RAW_MESHES):
        raise ValueError("W01 speed extension schedules only coarse_r1 and fine_f2; use status or plan to inspect R2")
    return requested or R1_RAW_MESHES


def report(root, path, entries, selected, campaign_state, **fields):
    jobs = {key: {"selected": key in selected, **status} for key, status in entries.items()}
    return {"schema": "w01-raw-campaign-status-v1", "state": campaign_state, "dataset_root": str(root),
            "manifest": str(path), "updated_utc": utc_now(), "jobs": jobs, **fields}


def dispatch_policy(path, manifest_digest, jobs, previous=None):
    """Read a complete policy snapshot and fail closed while it is missing or invalid."""
    receipt = {"path": str(path), "valid": False, "finished": False, "release_tests": False,
               "authorized_train_cases": {}, "active_arm": None}
    try:
        raw = path.read_bytes()
        policy = json.loads(raw.decode("utf-8-sig"))
        digest = hashlib.sha256(raw).hexdigest()
        version = policy["revision"]
        if (policy["schema"] != "w01-raw-dispatch-policy-v1" or policy["manifest_sha256"] != manifest_digest
                or type(version) is not int or version < 0):
            raise ValueError("Policy schema, manifest checksum, or revision is invalid")
        if previous is not None and (version < previous[0] or (version == previous[0] and digest != previous[1])):
            raise ValueError("Policy revision went backwards or changed in place")
        flags = {key: policy[key] for key in ("finished", "release_tests")}
        if any(type(value) is not bool for value in flags.values()):
            raise ValueError("finished and release_tests both require an explicit boolean")
        arm = policy.get("active_arm")
        if arm is not None and (not isinstance(arm, str) or not arm.strip()):
            raise ValueError("active_arm must name a nonempty arm")
        train = {job.case for job in jobs.values() if job.role == "train"}
        choices = policy["train_cases"]
        if not isinstance(choices, dict) or not set(choices) <= train:
            raise ValueError("train_cases may authorize only training cases of the bound manifest")
        ranks = {}
        for case, decision in choices.items():
            allow, priority = decision["allow"], decision["priority"]
            case_arm = decision.get("arm")
            if (type(allow) is not bool or type(priority) is not int or priority < 0
                    or (case_arm is not None and (not isinstance(case_arm, str) or not case_arm.strip()))):
                raise ValueError(f"Invalid dispatch decision for {case}")
            if allow and (arm is None or case_arm == arm):
                ranks[case] = {"priority": priority, "arm": case_arm}
        receipt.update(flags, valid=True, revision=version, sha256=digest, authorized_train_cases=ranks, active_arm=arm)
        return receipt, (version, digest)
    except (OSError, KeyError, TypeError, ValueError) as error:
        receipt["error"] = str(error)
        return receipt, previous


def authorized_jobs(selected, policy):
    if policy is None:
        return selected
    if not policy["valid"] or policy["finished"]:
        return {}
    train = policy["authorized_train_cases"]
    allowed = {key: job for key, job in selected.items()
               if (job.role == "train" and job.case in train) or (job.role == "test" and policy["release_tests"])}
    ranked = sorted(allowed.items(), key=lambda item: (item[1].role == "test", train.get(item[1].case, {}).get("priority", 0)))
    return dict(ranked)


def launch(args, manifest, jobs, selected):
    cpus = verified_cpus(args.cpus)
    limits = {True: args.max_f2, False: args.max_coarse}
    starter, engine, _ = commands(args.repo)
    if any(not path.is_file() or not os.access(path, os.X_OK) for path in (starter, engine)):
        raise FileNotFoundError(f"WSL production Starter or Engine is unavailable: {starter}, {engine}")
    history = args.dataset_root / "raw_campaign_status.json"
    logs = args.dataset_root / "raw_scheduler_logs"
    logs.mkdir(exist_ok=True)
    campaign = str(time.time_ns())
    digest = sha256(manifest)
    children = {}
    attempted = set()
    worker_errors = {}
    previous_policy = None
    adopted = set()
    with lock(args.dataset_root / ".w01_raw_scheduler.lock"):
        while True:
            running = live_native_paths(engine, args.isolated_engine)
            states = {key: current_job(job, running) for key, job in jobs.items()}
            policy = None
            if args.dispatch_policy is not None:
                policy, previous_policy = dispatch_policy(args.dispatch_policy, digest, jobs, previous_policy)
            allowed = authorized_jobs(selected, policy)
            for key, (process, _, stream) in list(children.items()):
                if process.poll() is not None:
                    stream.close()
                    children.pop(key)
                    if process.returncode and states[key]["state"] in ("pending", "pending_legacy_check"):
                        worker_errors[key] = process.returncode
            for key, identity in detached_dispatches(args.dataset_root, jobs).items():
                if key not in children and states[key]["state"] not in ACTIVE_STATES | {"complete"}:
                    states[key].update(identity)
            for key, returncode in worker_errors.items():
                if states[key]["state"] in ("pending", "pending_legacy_check"):
                    states[key].update(state="scheduler_worker_failed", worker_returncode=returncode)
            active = {key for key, state in states.items() if state["state"] in ACTIVE_STATES} | set(children)
            adopted.update(active - attempted)
            busy = {cpu for _, cpu, _ in children.values()}
            busy.update(state["selected_cpu"] for key, state in states.items() if key in active and "selected_cpu" in state)
            busy.update(cpu for mask in running.values() if len(mask) == 1 for cpu in mask)
            groups = {topology_group(cpu) for cpu in busy}
            available = [cpu for cpu in cpus if topology_group(cpu) not in groups]
            counts = {kind: sum(jobs[key].is_fine == kind for key in active) for kind in limits}
            for key, job in allowed.items():
                state = states[key]["state"]
                ready = state in ("pending", "pending_legacy_check", "interrupted") or (args.retry_failed and state == "failed")
                if not ready or key in attempted or key in active or not available or counts[job.is_fine] >= limits[job.is_fine]:
                    continue
                cpu = available.pop(0)
                command = [sys.executable, "-B", "-u", str(Path(__file__).resolve()), "worker",
                           "--dataset-root", str(args.dataset_root), "--manifest", str(manifest), "--manifest-sha256", digest,
                           "--repo", str(args.repo), "--case", job.case, "--mesh", job.asset, "--cpu", str(cpu),
                           "--scratch-root", str(args.scratch_root)]
                if args.engine_build is not None:
                    command.extend(("--engine-build", str(args.engine_build)))
                if args.retry_failed:
                    command.append("--retry-failed")
                stream = (logs / f"{campaign}_{job.case}_{job.asset}.log").open("xb")
                try:
                    process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                               start_new_session=True)
                except BaseException:
                    stream.close()
                    raise
                children[key] = (process, cpu, stream)
                attempted.add(key)
                counts[job.is_fine] += 1
                states[key] = dict(states[key], state="dispatching", selected_cpu=cpu, worker_pid=process.pid)
                print(f"{key} dispatched on WSL CPU {cpu}", flush=True)
            pending = any(states[key]["state"] in ("pending", "pending_legacy_check", "interrupted") or
                          (args.retry_failed and states[key]["state"] == "failed")
                          for key in allowed if key not in attempted)
            watching = bool(children or active.intersection(selected) or pending)
            if policy is None:
                phase = "running" if watching else ("complete" if all(states[key]["state"] == "complete" for key in selected) else "incomplete")
            elif policy["finished"]:
                watching = bool(children or active)
                phase = "draining" if watching else "finished"
            else:
                phase = "running" if pending or watching else "waiting_for_selection"
                watching = True
            for key, state in states.items():
                state["dispatch_authorized"] = key in allowed
                if policy is not None and key in allowed:
                    state["dispatch_selection"] = policy["authorized_train_cases"].get(jobs[key].case)
            engine_fields = {"isolated_raw_engine": args.isolated_engine} if args.isolated_engine else {}
            write_status(history, report(args.dataset_root, manifest, states, selected, phase, manifest_sha256=digest,
                                         launch_id=campaign, allowed_cpus=cpus, max_f2=args.max_f2, max_coarse=args.max_coarse,
                                         coordinator=linux_process(os.getpid()), adopted_jobs=sorted(adopted),
                                         dispatch_policy=policy, engine_timeout_s=None,
                                         active_job_counts={"fine_f2": counts[True], "coarse": counts[False]}, **engine_fields))
            if not watching:
                return 0 if phase in ("complete", "finished") else 1
            time.sleep(POLL_S)


def windows_launch(args):
    command = ["wsl.exe", "-d", "Ubuntu", "--exec", "python3", "-B", "-u", native.linux(Path(__file__)), "launch",
               "--dataset-root", native.linux(args.dataset_root), "--repo", native.linux(args.repo),
               "--max-f2", str(args.max_f2), "--max-coarse", str(args.max_coarse)]
    if args.manifest is not None:
        command.extend(("--manifest", native.linux(args.manifest)))
    if args.cpus is not None:
        command.extend(("--cpus", args.cpus))
    if args.scratch_root is not None:
        command.extend(("--scratch-root", str(args.scratch_root)))
    if args.dispatch_policy is not None:
        command.extend(("--dispatch-policy", native.linux(args.dispatch_policy)))
    if args.engine_build is not None:
        command.extend(("--engine-build", native.linux(args.engine_build)))
    for option, values in (("--case", args.case), ("--mesh", args.mesh)):
        for value in values:
            command.extend((option, value))
    if args.retry_failed:
        command.append("--retry-failed")
    return subprocess.run(command, check=False).returncode


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("launch", "status", "plan", "worker"))
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--repo", type=Path, default=HERE.parent)
    parser.add_argument("--max-f2", type=int, default=4)
    parser.add_argument("--max-coarse", type=int, default=4)
    parser.add_argument("--cpus", help="Comma-separated Linux CPU IDs on distinct physical cores")
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--mesh", action="append", choices=ASSETS, default=[])
    parser.add_argument("--retry-failed", action="store_true", help="Retry in new attempt directories while retaining prior runs")
    parser.add_argument("--cpu", type=int, help="CPU for an individual WSL worker")
    parser.add_argument("--scratch-root", type=Path, help="WSL-local scratch parent (default /tmp)")
    parser.add_argument("--dispatch-policy", type=Path, help="Opt-in policy JSON for adaptive dispatch")
    parser.add_argument("--engine-build", type=Path, help="Use an isolated wide-W01 raw Engine build receipt")
    parser.add_argument("--manifest-sha256", help="Frozen manifest checksum expected by a dispatched worker")
    args = parser.parse_args()
    args.dataset_root, args.repo = args.dataset_root.resolve(), args.repo.resolve()
    if args.dispatch_policy is not None:
        args.dispatch_policy = args.dispatch_policy.resolve()
    if args.engine_build is not None:
        args.engine_build = args.engine_build.resolve(strict=True)
    manifest = args.manifest.resolve() if args.manifest is not None else args.dataset_root / "manifest.json"
    if args.max_f2 < 1 or args.max_coarse < 1:
        parser.error("Concurrency caps must be positive")
    args.mesh = dispatch_meshes(args.stage, manifest, args.mesh)
    if args.stage == "launch" and os.name == "nt":
        return windows_launch(args)
    if args.stage == "worker" and (os.name == "nt" or args.cpu is None):
        parser.error("Use worker with --cpu inside Ubuntu WSL")
    if args.stage in ("launch", "worker"):
        args.scratch_root = (args.scratch_root or Path("/tmp")).resolve(strict=True)
        if not args.scratch_root.is_dir():
            parser.error("WSL scratch parent must be an existing directory")
    if args.manifest_sha256 is not None and sha256(manifest) != args.manifest_sha256:
        raise ValueError("Raw manifest changed after dispatch")
    args.isolated_engine = verify_engine_build(args.dataset_root, args.repo, manifest, args.engine_build)
    jobs = manifest_jobs(args.dataset_root, manifest)
    selected = select(jobs, args.case, args.mesh)
    if args.stage == "worker":
        if len(selected) != 1:
            parser.error("A worker requires exactly one selected case and mesh")
        return worker(args.dataset_root, args.repo, next(iter(selected.values())), args.cpu, args.retry_failed,
                      args.scratch_root, args.isolated_engine)
    if args.stage == "launch":
        return launch(args, manifest, jobs, selected)
    running = live_native_paths(commands(args.repo)[1], args.isolated_engine) if os.name != "nt" else {}
    entries = {key: current_job(job, running) for key, job in selected.items()}
    policy = (dispatch_policy(args.dispatch_policy, sha256(manifest), jobs)[0] if args.dispatch_policy is not None else None)
    allowed = authorized_jobs(selected, policy)
    for key, state in entries.items():
        state["dispatch_authorized"] = key in allowed
    engine_fields = {"isolated_raw_engine": args.isolated_engine} if args.isolated_engine else {}
    print(json.dumps(report(args.dataset_root, manifest, entries, selected, args.stage, dispatch_policy=policy,
                            **engine_fields),
                     indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
