"""Time a submitted W01 speed through single-lane prediction, fresh Starter and Engine."""

import argparse
from contextlib import redirect_stdout
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
from time import perf_counter


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TRIAL = "c64r1_single_reference_timing_20261201_r01"
NATIVE_BUILD = "c64r1_sparse_history_20261201_r01"
DRIVE_ROOT = Path("/mnt/f/Coarse-to-Fine/W01-C2F")
LANE = "explicit_reference"
THREAD_SETTINGS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def windows_path(path):
    parts = Path(path).resolve().parts
    if len(parts) < 4 or parts[1] != "mnt" or len(parts[2]) != 1:
        raise ValueError(f"The Windows GP worker needs a drive-mounted input or output: {path}")
    return parts[2].upper() + ":/" + "/".join(parts[3:])


def write_json(path, values):
    scratch = path.with_suffix(".next")
    scratch.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    scratch.replace(path)


def host_snapshot(worker_pid=None):
    import psutil

    tasks = []
    for other in psutil.process_iter(("pid", "name")):
        label = (other.info["name"] or "").lower()
        if label.startswith(("engine", "vmmem")) or other.pid == worker_pid:
            try:
                cpu = other.cpu_times()
                tasks.append(dict(pid=other.pid, name=other.info["name"], born=other.create_time(),
                                  cpu_s=cpu.user+cpu.system))
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
    return dict(observed_utc=datetime.now(timezone.utc).isoformat(), windows_clock_s=perf_counter(),
                logical_cpus=psutil.cpu_count(), processes=tasks)


def windows_worker():
    # The parent timestamps every request and every response on its own WSL clock.
    # Only durations internal to the predictor are measured on the Windows clock.
    def send(payload):
        print(json.dumps(payload, allow_nan=False, default=str), flush=True)

    for key in THREAD_SETTINGS:
        os.environ[key] = "1"
    model = None
    for line in sys.stdin:
        try:
            message = json.loads(line)
            operation = message["operation"]
            if operation == "shutdown":
                return
            if operation == "identify":
                send(dict(ok=True, cwd=str(Path.cwd()), executable=sys.executable, pid=os.getpid(),
                          coordinator_visible=Path(message["coordinator"]).is_file()))
            elif operation == "load":
                temporary = str(Path(message["temporary"]).resolve())
                for key in ("TMP", "TEMP", "TMPDIR"):
                    os.environ[key] = temporary
                with redirect_stdout(sys.stderr):
                    from prepare_w01_single_reference import load_frozen, predict_explicit
                    import psutil
                    import numpy as np
                    from threadpoolctl import threadpool_info

                    process = psutil.Process()
                    process.cpu_affinity([message["cpu"]])
                    start = perf_counter()
                    model = load_frozen(Path(message["model"]))
                    load_seconds = perf_counter() - start
                send(dict(ok=True, load_wall_s=load_seconds, pid=process.pid, affinity=process.cpu_affinity(),
                          libraries=threadpool_info(), numpy_version=np.__version__,
                          python=sys.executable, thread_environment={k:os.environ[k] for k in THREAD_SETTINGS}))
            elif operation == "predict":
                if model is None:
                    raise RuntimeError("Prediction before model load")
                with redirect_stdout(sys.stderr):
                    result = predict_explicit(model, message["speed"], Path(message["output"]))
                send(dict(ok=True, worker_pid=process.pid, timing=result))
            elif operation == "host":
                send(dict(ok=True, **host_snapshot(process.pid)))
            else:
                raise ValueError(operation)
        except Exception as error:
            import traceback
            traceback.print_exc(file=sys.stderr)
            send(dict(ok=False, error=str(error)))
            return


def rpc(worker, operation, **fields):
    worker.stdin.write(json.dumps(dict(operation=operation, **fields))+"\n")
    worker.stdin.flush()
    line = worker.stdout.readline()
    if not line:
        raise RuntimeError(f"GP worker exited with code {worker.poll()} during {operation}")
    reply = json.loads(line)
    if not reply.pop("ok"):
        raise RuntimeError(f"GP worker failed during {operation}: {reply}")
    return reply


def linux_cpu_snapshot():
    return dict(
        loadavg=Path("/proc/loadavg").read_text().strip(),
        cpu_stat=[s for s in Path("/proc/stat").read_text().splitlines() if s.startswith("cpu")],
        affinity=sorted(os.sched_getaffinity(0)))


def start_worker(args, error_stream):
    return subprocess.Popen([str(args.windows_python), "-u", "-B", windows_path(Path(__file__)), "worker"],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=error_stream,
                            encoding="utf-8", cwd=ROOT, bufsize=1)


def run_request(args, output, speed, worker, sequence, engine_sha, error_stream, workers,
                initial_host, initial_linux, coordinator_sha):
    from prepare_w01_inference_starter import build_fresh_source
    import run_w01_c64r1_replay as replay

    name = f"{sequence:02d}_speed_{str(speed).replace('.', 'p')}"
    started_utc = datetime.now(timezone.utc).isoformat()
    start = perf_counter()
    ticks = {"request_accepted": 0.}
    def mark(label, observed=None):
        ticks[label] = (perf_counter() if observed is None else observed) - start

    out = output/name
    out.mkdir()
    fresh = worker is None
    workspace = Path(tempfile.mkdtemp(prefix=f"w01_starter_{name}_",dir="/dev/shm"))
    source = workspace/"starter"
    try:
        write_json(out/"status.json", dict(phase="request", source_scratch=str(source),
                                          started_utc=started_utc, speed_m_s=speed))
        mark("request_setup_done")
        loading = None
        if fresh:
            worker = start_worker(args, error_stream)
            workers.append(worker)
            loading = rpc(worker, "load", model=windows_path(args.model), cpu=args.cpu,
                          temporary=windows_path(output/"gp_tmp"))
        mark("model_ready")
        model_dir = out/"models"
        prediction = rpc(worker, "predict", speed=speed, output=windows_path(model_dir))
        mark("prediction_files_ready")
        if {p.name for p in model_dir.glob("*.bin")} != {"w01_nominal_gp.bin", "explicit_reference.bin"}:
            raise ValueError("Expected only the nominal and explicit-reference deployment binaries")

        mark("starter_setup_begin")
        starter = build_fresh_source(args.template, speed, source, args.cpu, ROOT)
        mark("starter_ready")

        native_out = out/"native"
        native_args = argparse.Namespace(repo=ROOT, grid="C64R1", lane=LANE, source=source, cpu=args.cpu,
                                         engine=args.engine, engine_sha256=engine_sha, end_s=.09,
                                         output=native_out, models=model_dir, oracle_force=None, oracle_audit=None,
                                         no_applied_force_trace=True, ram_workdir=True, history_stride=args.history_stride)
        mark("native_input_verification_begin")
        state = replay.solve(native_args, engine_finished=lambda boundary: mark("engine_finished", boundary))
        mark("engine_outputs_archived")
        if workspace.parent != Path("/dev/shm") or not workspace.name.startswith(f"w01_starter_{name}_"):
            raise ValueError(f"Unexpected Starter workspace: {source}")
        shutil.copytree(source,out/"starter")
        mark("all_outputs_archived")
        if (not state["normal_termination"] or state["applied_force_cells"] != 180000
                or not state["completed_planned_force_cells"] or state["applied_force_trace_enabled"]
                or not state["ram_workdir"] or state["fine_target_staged"] or state.get("history_stride") != args.history_stride
                or state["native_force_audit"]["max_nonactive_change_n"] != 0):
            raise ValueError("Native replay completion, output policy or mask audit differs from request")
        folder = native_out/LANE
        starter_receipt = json.loads((out/"starter/fresh_starter.json").read_text())
        if replay.replay.sha256(folder/"node_mapping.csv") != starter_receipt["source_sha256"]["node_mapping.csv"]:
            raise ValueError("Native live node mapping differs from the checked fixed mesh")
        starter.update(receipt=str(out/"starter/fresh_starter.json"),
                       submitted_deck_sha256=starter_receipt["source_sha256"]["CONTACT_0000.rad"],
                       produced_restart_sha256=starter_receipt["source_sha256"]["CONTACT_0000_0001.rst"])
        if (folder/"w01_native_applied.bin").exists():
            raise ValueError("Unexpected applied-force trace")
        geometry = json.loads((source/"geometry.json").read_text())
        row_bytes = 8*(1+4*len(geometry["selected_nodes"]))
        frame_count = 1+(state["applied_force_cells"]-1)//args.history_stride
        if (folder/"selected_states.bin").stat().st_size != row_bytes*frame_count:
            raise ValueError("State history does not cover the requested clock")
        audit = state["native_force_audit"]
        elapsed = ticks["engine_finished"]
        summary = dict(schema="w01-single-reference-request-timing-v2", speed_m_s=speed,
                       received_utc=started_utc, request_index=sequence,
                       coordinator_sha256=coordinator_sha,
                       model_state="fresh_process_frozen_model_load" if fresh else "already_resident",
                       grid=state["mesh"], grid_dimensions=state["dimensions"], lane=LANE,
                       frozen_model=str(args.model), engine_build=str(args.engine), engine_sha256=engine_sha,
                       frozen_manifest_sha256=prediction["timing"]["frozen_manifest_sha256"],
                       gp_worker_pid=prediction["worker_pid"],
                       model_files_receipt="models/fit_receipt.json", native_state_receipt=f"native/{LANE}/status.json",
                       fresh_starter_receipt="starter/fresh_starter.json",
                       previous_speed_predictions_reused=False, fresh_starter=True, cpu=args.cpu, native_threads=1,
                       native_step_s=replay.GP_STEP, feedback_step_s=replay.AFFINE_S, nominal_bin_s=replay.BIN_S,
                       history_interval_s=state["history_interval_s"], end_time_s=.09, native_cells=state["applied_force_cells"],
                       selected_state_records=frame_count, history_stride_native_cycles=args.history_stride,
                       applied_force_trace=False, tmpfs_workdir=True, archive=str(out),
                       milestones_wall_s=ticks, request_to_engine_exit_wall_s=elapsed,
                       request_to_outputs_archived_wall_s=ticks["all_outputs_archived"],
                       archive_after_engine_exit_wall_s=ticks["all_outputs_archived"]-elapsed,
                       predictor_process_and_load_rpc_wall_s=ticks["model_ready"]-ticks["request_setup_done"] if fresh else 0.,
                       prediction_through_files_rpc_wall_s=ticks["prediction_files_ready"]-ticks["model_ready"],
                       predictor_load=loading, predictor=prediction, starter=starter,
                       engine_wall_s=state["engine_wall_s"], native_input_verification_s=state["input_verification_wall_s"],
                       native_stage_s=state["stage_wall_s"], deployment_files_to_ram_s=state["ram_input_transfer_wall_s"],
                       engine_outputs_copy_s=state["archive_wall_s"],
                       host_before=initial_host, host_after=rpc(worker,"host"), linux_before=initial_linux,
                       linux_after=linux_cpu_snapshot(), force_audit=audit, physical_result_scoring_in_wall=False,
                       OS_cache="ordinary session cache; no OS cache flush",
                       coordinator_setup="CLI setup and host load samples run outside measured requests",
                       outer_clock="WSL time.perf_counter, one coordinator process through Engine exit and F archive")
        write_json(out/"receipt.json",summary)
        write_json(out/"status.json",dict(phase="complete",speed_m_s=speed,receipt=str(out/"receipt.json")))
        shutil.rmtree(workspace)
        return worker, summary
    except BaseException as error:
        write_json(out/"status.json",dict(phase="failed",error=str(error),speed_m_s=speed,
                                         source_scratch=str(source),milestones_wall_s=ticks))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New durable F-drive request root")
    parser.add_argument("--model", type=Path, default=DRIVE_ROOT/TRIAL/"shared_explicit_gp")
    parser.add_argument("--engine", type=Path, default=HERE/"runs"/NATIVE_BUILD/"build_c64r1/engine_w01_feedback")
    parser.add_argument("--template", type=Path,
                        default=HERE/"runs/radial_grid_c64r1_20261125_r01/speed_1p925/coarse_raw")
    parser.add_argument("--windows-python", type=Path, default=ROOT/".venv_gnn_cuda212/Scripts/python.exe")
    parser.add_argument("--speeds", type=float, nargs="+", required=True, help="First cold request followed by warm requests")
    parser.add_argument("--cpu", type=int, default=2)
    parser.add_argument("--history-stride", type=int, default=100)
    parser.add_argument("--summary-copy", type=Path, help="Optional small summary copy after all measurements")
    args=parser.parse_args()
    if os.name == "nt" or args.cpu not in os.sched_getaffinity(0):
        parser.error("Run inside WSL with a CPU in its affinity mask")
    if len(set(args.speeds)) != len(args.speeds) or args.history_stride <= 0:
        parser.error("Require distinct submitted speeds and a positive native output stride")
    for attr in ("output","engine","template","model","windows_python"):
        setattr(args,attr,getattr(args,attr).resolve())
    if not args.output.is_relative_to(DRIVE_ROOT.parent.parent) or not args.model.is_dir():
        parser.error("Use durable F-drive outputs and a prepared frozen model directory")
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/"gp_tmp").mkdir()
    receipt = json.loads((args.engine.parent/"build_receipt.json").read_text())
    engine_sha=receipt["engine_sha256"]
    coordinator_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    results, workers = [], []
    worker = None
    try:
        with (args.output/"gp_worker.log").open("xb") as error_stream:
            # This independent sampler imports psutil, never the numerical predictor.
            # Its very first sample and all later samples occur outside the request clocks.
            host = json.loads(subprocess.check_output(
                [str(args.windows_python), "-B", windows_path(Path(__file__)), "host"],
                cwd=ROOT, text=True, stderr=error_stream))
            linux = linux_cpu_snapshot()
            for idx, speed in enumerate(args.speeds,1):
                worker, result=run_request(args,args.output,speed,worker,idx,engine_sha,error_stream,workers,
                                           host,linux,coordinator_sha)
                results.append(result)
                host, linux = result["host_after"], result["linux_after"]
                print(f"{speed:g} m/s to Engine exit {result['request_to_engine_exit_wall_s']:.3f} s; "
                      f"through F archive {result['request_to_outputs_archived_wall_s']:.3f} s",flush=True)
        summary = dict(schema="w01-single-reference-timing-v2", requests=results, coordinator_sha256=coordinator_sha,
                       platform=platform.platform(), engine_sha256=engine_sha)
        write_json(args.output/"summary.json", summary)
        if args.summary_copy is not None:
            args.summary_copy.parent.mkdir(parents=True, exist_ok=True)
            write_json(args.summary_copy, summary)
    finally:
        for child in workers:
            if child.poll() is None:
                child.stdin.close()
                try:
                    child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    child.terminate()
                    child.wait()


if __name__ == "__main__":
    if len(sys.argv)==2 and sys.argv[1]=="worker":
        windows_worker()
    elif len(sys.argv)==2 and sys.argv[1]=="host":
        print(json.dumps(host_snapshot(), allow_nan=False))
    else:
        main()
