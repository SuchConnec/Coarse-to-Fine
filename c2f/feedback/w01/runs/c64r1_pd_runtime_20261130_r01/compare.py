"""Run one W01 native timing trial with controls shared across lanes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
W01 = HERE.parents[1]
sys.path.insert(0, str(W01))
import run_reference_feedback as replay
from run_w01_c64r1_replay import plan_clock
from run_force_cadence import stage_cadence

REPO = W01.parent
FROOT = Path("/mnt/f/Coarse-to-Fine/W01-C2F")
RUN = FROOT / HERE.name
RAW = W01 / "runs/radial_grid_c64r1_20261125_r01/speed_1p925/coarse_raw"
MODELS = FROOT / "c64r1_compact_training_v01/validation/initial34/models/speed_1p925/models"
RAD = REPO / "FEM/Fortran/OpenRadioss"
BARE = REPO / "FEM/v016_learning/panel_impact_v157/build/engine"
FEEDBACK = W01 / "runs/direct_intercept_speed_stage1_20261125_r01/build_c64r1/engine_w01_feedback"

def sample(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

def selected_state_counts(folder):
    count = int((folder/"panel_observer.dat").read_text().split()[0])
    geometry_count = len(json.loads((folder/"geometry.json").read_text())["selected_nodes"])
    if count != geometry_count:
        raise ValueError("Observer and geometry selected node counts differ")
    width = 8 * (1 + 4 * count)
    rows, trailing = divmod((folder/"selected_states.bin").stat().st_size,width)
    return dict(selected_state_records=rows,selected_state_record_bytes=width,selected_state_trailing_bytes=trailing)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("lane", choices=("bare", "off", "nominal", "pd"))
    p.add_argument("--end-ms", type=float, default=14.0)
    p.add_argument("--step-us", type=float, default=.5)
    p.add_argument("--cpu", type=int, default=2)
    p.add_argument("--engine", type=Path)
    p.add_argument("--tmpfs", action="store_true")
    p.add_argument("--model-tmpfs", action="store_true")
    p.add_argument("--trace", action="store_true")
    args = p.parse_args()
    stage_started = time.perf_counter()
    out = RUN / args.name
    out.mkdir(parents=True)
    scratch = Path("/dev/shm") / f"w01_{HERE.name}_{args.name}" if args.tmpfs else out
    if args.tmpfs:
        scratch.mkdir()
    end, step = args.end_ms / 1000.0, args.step_us / 1e6
    cells, last = plan_clock(end, step)
    engine = args.engine or (BARE if args.lane == "bare" else FEEDBACK)
    settings = replay.ReplaySettings(end_s=end, start_cycle=0, stop_cycle=cells, step=step,
                                     pulse_cycle=0, pulse_node=65, pulse_dv=0)
    replay.stage_case(scratch, RAW, None, None, (0.,0.), settings)
    if args.lane in ("bare", "off"):
        (scratch / "w01_native_force_mode.on").unlink()
        (scratch / "w01_feedback.cfg").unlink()
    else:
        (scratch / "w01_autonomous_gp.on").touch()
        stage_cadence(scratch, "hold", 2, cells)
        models = [("w01_nominal_gp.bin","w01_nominal_gp.bin")]
        if args.lane == "pd":
            models.append(("explicit_reference.bin","w01_gp_model.bin"))
        for src, dst in models:
            if args.model_tmpfs:
                shutil.copyfile(MODELS / src, scratch / dst)
            else:
                (scratch / dst).symlink_to((MODELS / src).resolve())
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               RAD_CFG_PATH=str(RAD / "hm_cfg_files"), LD_LIBRARY_PATH=str(RAD / "exec"),
               TMPDIR=str(scratch), TMP=str(scratch), TEMP=str(scratch))
    cmd = ["taskset", "-c", str(args.cpu)]
    if args.trace:
        cmd.extend(["strace","-qq","-f","-y","-s","0","-e",
                    "trace=openat,newfstatat,access,read,write,writev,lseek,close,statx,stat,open,fstat,pwrite64",
                    "-o",str(scratch/"syscalls.log")])
    cmd.extend([str(engine), "-i", "CONTACT_0001.rad"])
    meta = dict(lane=args.lane, cpu=args.cpu, scratch=str(scratch), models=str(MODELS), engine=str(engine),
                end_s=end, step_s=step, planned_cells=cells, last_s=last, tmpfs=args.tmpfs,
                model_tmpfs=args.model_tmpfs, restart=str(RAW), command=cmd)
    stage_s = time.perf_counter() - stage_started
    log = scratch / "engine.log"
    replay.write_status(out / "status.json", dict(meta,phase="running"))
    with log.open("wb") as fd:
        then = time.perf_counter()
        child = subprocess.Popen(cmd, cwd=scratch, env=env, stdout=fd, stderr=subprocess.STDOUT)
        _, exit_status, ru = os.wait4(child.pid, 0)
        wall = time.perf_counter() - then
        child.returncode = os.waitstatus_to_exitcode(exit_status)
    text = log.read_text(errors="replace")
    audit = scratch / "w01_native_force_audit.json"
    files = {f.name:f.stat().st_size for f in scratch.iterdir() if f.is_file() and not f.is_symlink()}
    digest_started = time.perf_counter()
    hashes = {name:sample(scratch/name) for name in ("panel_history.csv","selected_states.bin",
             "otto_gpts_history.csv","w01_native_applied.bin","CONTACT_0001.rad") if name in files}
    hash_s = time.perf_counter() - digest_started
    collect_started = time.perf_counter()
    if args.tmpfs:
        for f in scratch.iterdir():
            if f.is_file() and not f.is_symlink() and f.name not in ("w01_nominal_gp.bin","w01_gp_model.bin"):
                shutil.copyfile(f, out / f.name)
    collect_s = time.perf_counter() - collect_started
    native_out = (scratch/"CONTACT_0001.out").read_text(errors="replace")
    cycle_match = re.search(r"TOTAL NUMBER OF CYCLES\s*:\s*(\d+)",native_out)
    log_cycles = re.findall(r"(?i)(?:cycle|NC)\s*[=:]\s*(\d+)",text)
    result = dict(meta,phase="exited",normal="NORMAL TERMINATION" in text,rc=child.returncode,
                  wall_s=wall, stage_s=stage_s, copy_outputs_to_f_s=collect_s, hash_before_archive_s=hash_s,
                  setup_engine_copy_s=stage_s + wall + collect_s,
                  user_s=ru.ru_utime, system_s=ru.ru_stime, voluntary_switches=ru.ru_nvcsw,
                  involuntary_switches=ru.ru_nivcsw, minor_faults=ru.ru_minflt,major_faults=ru.ru_majflt,
                  fsin_blocks=ru.ru_inblock, fsout_blocks=ru.ru_oublock, files=files, hashes=hashes,
                  cycles=int(cycle_match.group(1)) if cycle_match else None,
                  last_logged_cycles=log_cycles[-3:], **selected_state_counts(scratch),
                  audit=json.loads(audit.read_text()) if audit.exists() else None)
    replay.write_status(out / "status.json", result)
    replay.write_status(HERE / (args.name + ".json"), result)
    print(args.name, result["normal"], result["wall_s"], result["user_s"], result["system_s"],
          result["cycles"], result["audit"] and result["audit"]["applied_cells"], flush=True)
    if args.tmpfs:
        if scratch.parent != Path("/dev/shm") or not scratch.name.startswith("w01_"+HERE.name+"_"):
            raise ValueError(str(scratch))
        shutil.rmtree(scratch)
    if not result["normal"] or result["rc"] or result["cycles"] != cells:
        sys.exit(1)
    if args.lane in ("pd","nominal"):
        receipt = result["audit"] or {}
        if (receipt.get("applied_cells") != cells or receipt.get("max_nonactive_change_n") != 0
                or receipt.get("state_feedback_model") != (args.lane == "pd")
                or receipt.get("max_clock_difference_s") != 0 or not receipt.get("all_native_components_checked")):
            sys.exit(1)

if __name__ == "__main__":
    main()
