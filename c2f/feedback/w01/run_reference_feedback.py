"""Run paired W01 quarter-step replays with and without reference feedback."""
from argparse import ArgumentParser
from contextlib import contextmanager
import csv
from dataclasses import dataclass, replace
import hashlib
from itertools import zip_longest
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import time


HERE = Path(__file__).resolve().parent
REL = Path("FEM/v016_learning/wheel_obstacle_w01/reference_v03")
SOURCE_REPO = Path("D:/2026Spring/Coarse-to-Fine" if os.name == "nt" else "/mnt/d/2026Spring/Coarse-to-Fine")
DEFAULT_OUTPUT = Path("/mnt/f/Coarse-to-Fine/W01-C2F/feedback_reference_pulse_01")
STEP = 2.5e-7
END_S = 0.079
START_CYCLE = 312000
STOP_CYCLE = 316005
PULSE_CYCLE = 313400
PULSE_NODE = 189
PULSE_AXIS = 0
PULSE_DV = 0.001
FEEDBACK = (8.2e9, 1.28e5)
CORE = (
    "CONTACT_0000.rad", "CONTACT_0001.rad", "CONTACT_0000_0001.rst",
    "otto_gpts.dat", "otto_gpts.on", "panel_observer.dat", "geometry.json",
)
FORCE_SHA = "a056b43b2ab1c3bf01fd6d4fac8e71756ee944e01e71e2a187db57c76bb6891f"
TARGET_SHA = "f9f5f3c1b3af0d3216c0019c90c10d3fb8eed32b1a7d0abc41573f6b7de66441"
OUTPUT_ROOT = DEFAULT_OUTPUT.parent
FULL_OUTPUT = OUTPUT_ROOT / "feedback_reference_full_025us_01"


@dataclass(frozen=True)
class ReplaySettings:
    end_s: float = END_S
    start_cycle: int = START_CYCLE
    stop_cycle: int = STOP_CYCLE
    pulse_cycle: int = PULSE_CYCLE
    pulse_node: int = PULSE_NODE
    pulse_axis: int = PULSE_AXIS
    pulse_dv: float = PULSE_DV
    step: float = STEP


DEFAULT_SETTINGS = ReplaySettings()
FULL_SETTINGS = ReplaySettings(end_s=0.130, start_cycle=0, stop_cycle=520005, pulse_dv=0.0)


def sha256(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            result.update(block)
    return result.hexdigest()


def write_status(path, value):
    temporary = path.with_suffix(".next")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def inputs(repo, hashes, settings=DEFAULT_SETTINGS):
    ref = repo / REL
    native = ref / "replay_native_v02"
    source = native / "matched_diag_01/r1_replay"
    force = native / "labels_full_01/correction_native.bin"
    target = native / "full_target_exact_constraints_01/w01_target.bin"
    for file in [force, target, native / "native_force.cpp", *(source / name for name in CORE)]:
        if not file.is_file():
            raise FileNotFoundError(file)

    with target.open("rb") as qs, force.open("rb") as rs:
        tm, tn, moving, nrecords, ncapture = struct.unpack("<8siiqq", qs.read(32))
        fm, fn, ndof, nforce = struct.unpack("<8siiq", rs.read(24))
        if (tm, tn, moving, fm, fn, ndof) != (b"W01NAT2\0", 403, 193, b"W01NCF2\0", 403, 257):
            raise ValueError("Unexpected W01 target or nominal force format")
        if nrecords != ncapture + 1 or ncapture != nforce or ncapture < settings.stop_cycle:
            raise ValueError("W01 target and nominal force do not cover the experiment")
        width_q, width_r = 68 + moving * 48, 28 + ndof * 8
        start_q, start_r = 32 + tn * 24, 24 + ndof * 24
        if target.stat().st_size != start_q + nrecords * width_q:
            raise ValueError("W01 target size does not match its format")
        if force.stat().st_size != start_r + nforce * width_r:
            raise ValueError("W01 nominal force size does not match its format")
        for k in sorted({0, settings.start_cycle, settings.pulse_cycle, settings.stop_cycle - 1}):
            qs.seek(start_q + k * width_q)
            rs.seek(start_r + k * width_r)
            q_clock, r_clock = (struct.unpack("<iddd", stream.read(28)) for stream in (qs, rs))
            if q_clock != r_clock or q_clock[0] != k or abs(q_clock[1] - k * settings.step) > 3e-12:
                raise ValueError(f"W01 force and target clocks disagree at cycle {k}")
            if q_clock[3] != settings.step or q_clock[2] != (settings.step if k else 0):
                raise ValueError(f"Unexpected native timestep at cycle {k}")
    audit_path = native / "postprocess/probe_labels_full_audit_01.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit["passed"] is not True or audit["target"]["sha256"] != TARGET_SHA or audit["labels"]["sha256"] != FORCE_SHA:
        raise ValueError("W01 independent source audit does not match the nominal experiment")
    if hashes and (sha256(force) != FORCE_SHA or sha256(target) != TARGET_SHA):
        raise ValueError("W01 input file changed since the validated native replay")
    return native, source, force, target


def run_logged(command, path, cwd=None, env=None, timeout=1800):
    with path.open("wb") as stream:
        return subprocess.run(command, cwd=cwd, env=env, stdout=stream,
                              stderr=subprocess.STDOUT, timeout=timeout, check=False).returncode


def build_engine(repo, native, destination, *, source_generator=None):
    if source_generator is None:
        from native_source import generate as source_generator

    fem = repo / "FEM"
    production = fem / "v016_learning/panel_impact_v157/build"
    destination.mkdir()
    cpp = destination / "native_force_feedback.cpp"
    generated_dependencies = source_generator(native / "native_force.cpp", cpp) or ()
    obj = destination / "native_force_feedback.o"
    compile_call = ["g++", "-std=c++14", "-O2", "-Wall", "-Wextra", "-I",
                    str(HERE), "-c", str(cpp), "-o", str(obj)]
    if run_logged(compile_call, destination / "compile.log"):
        raise RuntimeError("Feedback source compilation failed. See build/compile.log")
    old = str(production / "correct_nodiag.o")
    helpers = native / "build/legacy_force_helpers.o"
    cached = native.parent / "performance_v01/contact/cached/bridge.o"
    projected = fem / "v016_learning/contact_projection_repair_v60/build/dependencies/projected_state_bridge.o"
    responses = []
    replacements = 0
    for number in (1, 2, 3):
        filename = f"objects{number}.rsp"
        lines = (production / filename).read_text().splitlines()
        replacements += lines.count(old)
        path = destination / filename
        path.write_text("\n".join(str(obj) if line == old else line for line in lines) + "\n")
        responses.append(f"@{path}")
    if replacements != 1:
        raise ValueError(f"Expected one CORRECT entry, got {replacements}")
    engine = destination / "engine_w01_feedback"
    radi = fem / "Fortran/OpenRadioss"
    command = [
        "gfortran", "-rdynamic", "-fopenmp", "-ldl", "-lrt", "-lstdc++", *responses,
        "-o", str(engine), "-lrt", str(radi / "extlib/zlib/linux64/lib/libz.a"),
        str(radi / "extlib/md5/linux64/libmd5.a"), "-ldl", "-lstdc++",
        str(helpers), str(cached), str(projected), "-Wl,--wrap=correct_",
    ]
    if run_logged(command, destination / "link.log"):
        raise RuntimeError("Native feedback engine link failed. See build/link.log")
    receipt = {
        "engine_sha256": sha256(engine), "generated_source_sha256": sha256(cpp),
        "feedback_header_sha256": sha256(HERE / "feedback.hpp"), "compile": compile_call,
        "link": command,
    }
    if generated_dependencies:
        receipt["additional_source_sha256"] = {path.name: sha256(path) for path in generated_dependencies}
    write_status(destination / "build_receipt.json", receipt)
    return engine


def verify_reused_engine(repo, native, engine):
    from native_source import generate

    receipt_path = engine.parent / "build_receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if sha256(engine) != receipt["engine_sha256"]:
        raise ValueError("Prior engine differs from its build receipt")
    if sha256(HERE / "feedback.hpp") != receipt["feedback_header_sha256"]:
        raise ValueError("Prior engine uses a different feedback header")
    with tempfile.TemporaryDirectory(prefix="w01_verify_engine_") as folder:
        generated = Path(folder) / "native_force_feedback.cpp"
        generate(native / "native_force.cpp", generated)
        if sha256(generated) != receipt["generated_source_sha256"]:
            raise ValueError("Prior engine uses a different native force source")
    return {"path": str(engine), "sha256": receipt["engine_sha256"], "build_receipt": str(receipt_path)}


def stage_case(scratch, source, force, target, gains, settings=DEFAULT_SETTINGS):
    for name in CORE:
        shutil.copyfile(source / name, scratch / name)
    deck = scratch / "CONTACT_0001.rad"
    lines = deck.read_text().splitlines()
    lines[lines.index("/RUN/CONTACT/1") + 1] = f"{settings.end_s:.16e}"
    if settings.step != STEP:
        raw_step = f"{settings.step:.17g}"
        lines[lines.index("/DTIX") + 1] = f"{raw_step} {raw_step}"
    deck.write_text("\n".join(lines) + "\n")
    geometry = scratch / "geometry.json"
    metadata = json.loads(geometry.read_text())
    metadata["end_s"] = settings.end_s
    if settings.step != STEP:
        metadata["dt_cap_s"] = settings.step
    if "score_end_s" in metadata:
        metadata["score_end_s"] = min(settings.end_s, metadata["score_end_s"])
    write_status(geometry, metadata)
    if force is not None:
        (scratch / "correction_native.bin").symlink_to(force)
    if target is not None:
        (scratch / "w01_target_native.bin").symlink_to(target)
    (scratch / "w01_native_force_mode.on").touch()
    values = (settings.start_cycle, settings.stop_cycle, *gains, settings.pulse_cycle,
              settings.pulse_node, settings.pulse_axis, settings.pulse_dv)
    (scratch / "w01_feedback.cfg").write_text(" ".join(map(str, values)) + "\n", encoding="ascii")


@contextmanager
def _replay_workspace(folder, name, scratch_root, ram_workdir):
    prefix = f"w01_{name}_"
    if not ram_workdir:
        with tempfile.TemporaryDirectory(prefix=prefix, dir=scratch_root) as local:
            yield Path(local)
        return

    scratch = Path(tempfile.mkdtemp(prefix=prefix, dir="/dev/shm"))
    try:
        write_status(folder / "status.json", {"phase": "staging", "scratch": str(scratch)})
        yield scratch
    except BaseException as exc:
        # A failed archive can be recovered from this exact directory.
        try:
            write_status(folder / "status.json", {"phase": "interrupted", "scratch": str(scratch),
                                                 "error": str(exc)})
        except OSError:
            print(f"Retained replay workspace after failure: {scratch}", flush=True)
        raise
    else:
        shutil.rmtree(scratch)


def run_case(repo, output, name, engine, cpu, source, force, target, gains,
             settings=DEFAULT_SETTINGS, nominal_force_sha256=FORCE_SHA, target_sha256=TARGET_SHA,
             *, stage_extra=None, scratch_root=None, ram_workdir=False, engine_finished=None, engine_flags=()):
    started = time.perf_counter()
    folder = output / name
    folder.mkdir()
    with _replay_workspace(folder, name, scratch_root, ram_workdir) as scratch:
        stage_case(scratch, source, force, target, gains, settings)
        configs = ("CONTACT_0001.rad", "geometry.json")
        if stage_extra is not None:
            configs += tuple(stage_extra(scratch))
        if (scratch / "w01_feedback.cfg").is_file():
            configs += ("w01_feedback.cfg",)
        model_transfer_s = 0.
        if ram_workdir:
            # Model and force inputs normally point to the archive. Stage their
            # contents once without including duplicate inputs in the result.
            transfer_started = time.perf_counter()
            inputs = scratch / "inputs"
            inputs.mkdir()
            for link in [path for path in scratch.iterdir() if path.is_symlink()]:
                staged = inputs / link.name
                shutil.copyfile(link, staged)
                link.unlink()
                link.symlink_to(staged)
            model_transfer_s = time.perf_counter() - transfer_started
        for config in configs:
            shutil.copyfile(scratch / config, folder / config)
        rad = repo / "FEM/Fortran/OpenRadioss"
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", RAD_CFG_PATH=str(rad / "hm_cfg_files"),
                   LD_LIBRARY_PATH=str(rad / "exec"))
        if scratch_root is not None or ram_workdir:
            env.update(TMPDIR=str(scratch), TMP=str(scratch), TEMP=str(scratch))
        call = ["taskset", "-c", str(cpu), str(engine), "-i", "CONTACT_0001.rad", *engine_flags]
        log_path = (scratch if ram_workdir else folder) / "engine.log"
        write_status(folder / "status.json", {"phase": "running", "scratch": str(scratch), "command": call})
        start = time.perf_counter()
        try:
            rc = run_logged(call, log_path, cwd=scratch, env=env, timeout=5400)
        except subprocess.TimeoutExpired:
            rc = 124
        finally:
            archive_started = time.perf_counter()
            wall = archive_started - start
            if engine_finished is not None:
                engine_finished(archive_started)
            for path in scratch.iterdir():
                dest = folder / path.name
                if path.is_file() and not path.is_symlink() and not dest.exists():
                    if ram_workdir:
                        partial = dest.with_name(dest.name + ".partial")
                        shutil.copyfile(path, partial)
                        partial.replace(dest)
                    else:
                        shutil.copyfile(path, dest)
            archived = time.perf_counter()
        (folder / "exit_code.txt").write_text(f"{rc}\n")
        log = (folder / "engine.log").read_text(errors="replace")
        state = {
            "phase": "exited", "returncode": rc, "normal_termination": rc == 0 and "NORMAL TERMINATION" in log,
            "engine_wall_s": wall, "stage_wall_s": start-started, "archive_wall_s": archived-archive_started,
            "ram_input_transfer_wall_s": model_transfer_s,
            "gains": list(gains), "origin": str(source), "target_sha256": target_sha256,
            "nominal_force_sha256": nominal_force_sha256,
            "observed_feedback_history": (folder / "w01_feedback_history.csv").is_file(),
        }
        write_status(folder / "status.json", state)
        print(name, json.dumps(state), flush=True)
        return state


@dataclass
class TraceSummary:
    count: int = 0
    start_s: float = 0.0
    end_s: float = 0.0
    position_squared: float = 0.0
    velocity_squared: float = 0.0
    force_squared: float = 0.0
    maximum_position: float = 0.0
    maximum_velocity: float = 0.0
    maximum_force: float = 0.0

    def add(self, sample):
        _, time_s, q, v, rms_force, max_force, _ = sample
        if self.count == 0:
            self.start_s = time_s
        self.count += 1
        self.end_s = time_s
        self.position_squared += q * q
        self.velocity_squared += v * v
        self.force_squared += rms_force * rms_force
        self.maximum_position = max(self.maximum_position, q)
        self.maximum_velocity = max(self.maximum_velocity, v)
        self.maximum_force = max(self.maximum_force, max_force)

    def metrics(self):
        if self.count == 0:
            return None
        return {
            "position_rms_mm": 1e3 * math.sqrt(self.position_squared / self.count),
            "velocity_rms_m_s": math.sqrt(self.velocity_squared / self.count),
            "peak_frame_position_rms_mm": 1e3 * self.maximum_position,
            "peak_frame_velocity_rms_m_s": self.maximum_velocity,
            "feedback_force_rms_n": math.sqrt(self.force_squared / self.count),
            "feedback_peak_component_n": self.maximum_force,
        }

    def recorded(self, settings):
        return {
            "first_saved_s": self.start_s if self.count else None,
            "last_saved_s": self.end_s if self.count else None,
            "recorded_cycles": self.count,
            "covers_requested_end": self.count > 0 and self.end_s >= settings.end_s - settings.step / 2,
            "metrics": self.metrics(),
        }


def read_trace(path, settings):
    fields = ("time_s", "position_rms_m", "velocity_rms_m_s", "feedback_rms_n",
              "feedback_max_abs_n", "pulse_applied_n")
    with path.open(newline="", encoding="ascii") as stream:
        for expected, row in enumerate(csv.DictReader(stream), start=settings.start_cycle):
            cycle = int(row["cycle"])
            values = tuple(float(row[field]) for field in fields)
            if cycle != expected or cycle >= settings.stop_cycle or not all(map(math.isfinite, values)):
                raise ValueError(f"Invalid trace row at cycle {cycle} in {path}")
            yield (cycle, *values)


def summarize_trace(path, settings=DEFAULT_SETTINGS):
    summary = TraceSummary()
    for row in read_trace(path, settings):
        summary.add(row)
    return summary.recorded(settings)


def compare_traces(output, settings=DEFAULT_SETTINGS):
    names = ("fixed_force", "reference_feedback")
    traces = [read_trace(output / name / "w01_feedback_history.csv", settings) for name in names]
    observed = [TraceSummary(), TraceSummary()]
    paired = [TraceSummary(), TraceSummary()]
    common_pulse = 0.0
    for fixed, reference in zip_longest(*traces):
        for summary, sample in zip(observed, (fixed, reference)):
            if sample is not None:
                summary.add(sample)
        if fixed is None or reference is None:
            continue
        if fixed[:2] != reference[:2]:
            raise ValueError("A/B native cycle clocks differ")
        cycle = fixed[0]
        if settings.pulse_dv and cycle == settings.pulse_cycle:
            common_pulse = fixed[-1]
            if not common_pulse or not math.isclose(common_pulse, reference[-1], rel_tol=1e-10):
                raise ValueError("A/B traces do not confirm the same nonzero perturbation")
        if settings.pulse_dv == 0 or cycle > settings.pulse_cycle:
            paired[0].add(fixed)
            paired[1].add(reference)
    common = paired[0]
    if common.count == 0:
        raise ValueError("The two runs have no common cycles in the scoring window")
    result = {
        "scope": "Matched post-pulse cycles" if settings.pulse_dv else "Matched cycles over the shared trajectory prefix",
        "requested_end_s": settings.end_s,
        "common_start_s": common.start_s,
        "common_end_s": common.end_s,
        "common_cycles": common.count,
        "pulse_force_n": common_pulse,
        "last_saved_s": {name: summary.end_s for name, summary in zip(names, observed)},
        "observed_trajectory": {
            name: summary.recorded(settings) for name, summary in zip(names, observed)
        },
        **{name: summary.metrics() for name, summary in zip(names, paired)},
    }
    write_status(output / "comparison.json", result)
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=SOURCE_REPO)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--full", action="store_true", help="Run 0–130 ms with feedback active from the first step")
    parser.add_argument("--pulse-dv", type=float, help="Shared velocity increment in m/s at 78.35 ms; full default is zero")
    parser.add_argument("--engine", type=Path, help="Reuse a matching native engine with its build_receipt.json")
    parser.add_argument("--preflight", action="store_true", help="Check existing inputs without staging or launching")
    args = parser.parse_args()
    settings = FULL_SETTINGS if args.full else DEFAULT_SETTINGS
    if args.pulse_dv is not None:
        if not math.isfinite(args.pulse_dv):
            parser.error("--pulse-dv must be finite")
        settings = replace(settings, pulse_dv=args.pulse_dv)
    repo = args.repo.resolve()
    native, source, force, target = inputs(repo, hashes=False, settings=settings)
    engine = args.engine.resolve() if args.engine else None
    if args.full and engine is None:
        prior = DEFAULT_OUTPUT / "build/engine_w01_feedback"
        if prior.is_file():
            engine = prior.resolve()
    requested_output = args.output
    if requested_output is None and args.full:
        requested_output = OUTPUT_ROOT / "feedback_reference_full_025us_pulse_01" if settings.pulse_dv else FULL_OUTPUT
    requested_output = requested_output or DEFAULT_OUTPUT
    details = {
        "phase": "preflight_passed", "target": str(target), "nominal_force": str(force),
        "native_h_s": settings.step, "requested_end_s": settings.end_s,
        "feedback_from_s": settings.start_cycle * settings.step,
        "feedback_stop_before_cycle": settings.stop_cycle,
        "feedback_kp_s2": FEEDBACK[0], "feedback_kd_s1": FEEDBACK[1],
        "shared_pulse": None, "output": str(requested_output),
    }
    if settings.pulse_dv:
        details["shared_pulse"] = {
            "time_s": settings.pulse_cycle * settings.step, "external_node": settings.pulse_node,
            "axis": "XYZ"[settings.pulse_axis], "velocity_increment_m_s": settings.pulse_dv,
        }
    if engine is not None:
        details["reused_engine"] = verify_reused_engine(repo, native, engine)
    if args.preflight:
        print(json.dumps(details, indent=2), flush=True)
        return
    if os.name == "nt":
        raise RuntimeError("This project engine uses WSL Ubuntu. Run the launcher inside Ubuntu.")
    allowed = os.sched_getaffinity(0)
    cpu = args.cpu if args.cpu is not None else (14 if 14 in allowed else min(allowed))
    if cpu not in allowed:
        raise ValueError(f"Requested CPU {cpu} is outside the current affinity")
    output = requested_output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    status_path = output / "status.json"
    details["cpu"] = cpu
    try:
        details["phase"] = "verifying_inputs"
        write_status(status_path, details)
        inputs(repo, hashes=True, settings=settings)
        if engine is None:
            details["phase"] = "building"
            write_status(status_path, details)
            engine = build_engine(repo, native, output / "build")
        results = {}
        for name, gains in (("fixed_force", (0.0, 0.0)), ("reference_feedback", FEEDBACK)):
            details["phase"] = name
            write_status(status_path, details)
            results[name] = run_case(repo, output, name, engine, cpu, source, force, target, gains, settings)
            details["runs"] = results
        details["phase"] = "both_processes_exited"
        if not all(result["observed_feedback_history"] for result in results.values()):
            raise RuntimeError("At least one case stopped before producing feedback-window diagnostics")
        compare_traces(output, settings)
        write_status(status_path, details)
    except Exception as error:
        details.update(phase="launcher_failed", error=repr(error))
        write_status(status_path, details)
        raise


if __name__ == "__main__":
    main()
