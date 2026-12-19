"""Bounded four-worker scheduler: full single-case gate -> frozen512 -> supplemental128."""
from pathlib import Path
import argparse,fcntl,json,os,signal,subprocess,sys,time,shutil,platform
os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
from io_utils import read,write,sha
PACKAGE=Path(__file__).resolve().parents[1]
ACTIVE_PROCESS={}
ACTIVE_LOGS={}
SAFE_ERROR_ROOT=None
def verify_package():
    m=read(PACKAGE/"manifest.json")
    for rel,h in m["files"].items():
        if sha(PACKAGE/rel)!=h:raise RuntimeError("Packaged file changed: "+rel)
def gate_state(path,expected):
    fail=path/"failure.json"
    if fail.exists():return "failed",read(fail)
    end=path/"outcome.json"
    if not end.exists():return "waiting",{}
    d=read(end)
    if not d.get("passed") or not d.get("complete_single_sample_migration") or d.get("case")!="NC001":return "failed",d
    env=read(path/"environment.json")
    if env["package_sha"]!=expected:return "failed",{"error":"Single-case gate package does not match frozen v02"}
    files=["n6_transport_comparison.json","n120_transport_comparison.json","label_replay_transport_comparison.json",
      "data/physical/NC001/n6/metrics_r03.json","data/physical/NC001/n120/metrics_r03.json","data/labels/NC001/quality_r03.json"]
    if any(not (path/p).exists() for p in files):return "failed",{"error":"Incomplete single-case gate evidence"}
    if any(not read(path/p).get("passed") for p in files):return "failed",{"error":"Failed physical/transport/replay check"}
    return "passed",dict(path=str(path),outcome_sha256=sha(end),package_sha=expected)
def geometry_check(root):
    from geometry_preflight import run_preflight
    return run_preflight(root/"preflight/geometry")
def available_memory():
    return int(next(l.split()[1] for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemAvailable:")))*1024
def snapshot(root,plan,running,stage,**extra):
    accepted=[p.stem for p in (root/"receipts").glob("*.json") if read(p).get("passed")]
    skipped=[p.stem for p in (root/"skipped").glob("*.json")]
    old=plan["completed_local"]
    status=dict(stage=stage,pid=os.getpid(),at=time.time(),local_accepted=len(old),server_accepted=len(accepted),
        original512_accounted=len(old)+sum(plan["cases"][x]["stage"]=="original512" for x in accepted+skipped),
        original512_accepted=len(old)+sum(plan["cases"][x]["stage"]=="original512" for x in accepted),
        supplement128_accepted=sum(plan["cases"][x]["stage"]=="supplement128" for x in accepted),
        server_skipped=len(skipped),running=list(running),remaining=sum(x not in accepted+skipped for x in plan["cases"]),**extra)
    write(root/"status.json",status);return status
def choose_stage(plan,done):
    prior={k for k,v in plan["cases"].items() if v["stage"]=="original512"}
    return "original512" if prior-done else "supplement128"
def eligible(plan,done,active):
    stage=choose_stage(plan,done)
    if stage=="supplement128" and any(plan["cases"][c]["stage"]=="original512" for c in active):return []
    candidates=[cid for cid,e in plan["cases"].items() if e["stage"]==stage and cid not in done and cid not in active]
    pilots=plan.get("pilots",[])
    missing=[c for c in pilots if c in plan["cases"] and plan["cases"][c]["stage"]==stage and c not in done]
    if missing:candidates=[c for c in candidates if c in missing]
    return candidates
def run(a):
    global SAFE_ERROR_ROOT
    root=a.root.resolve();gate_dir=a.gate_dir.resolve()
    if root==gate_dir or root.is_relative_to(gate_dir) or gate_dir.is_relative_to(root):raise RuntimeError("Dataset root and gate directory must be disjoint")
    if root==PACKAGE or root.is_relative_to(PACKAGE) or PACKAGE.is_relative_to(root):raise RuntimeError("Dataset root and package must be disjoint")
    if root.exists() and not (root/"binding.json").exists():
        unexpected=[p.name for p in root.iterdir() if p.name not in ("host.log","launcher_pid.txt")]
        if unexpected:raise RuntimeError("Refuse nonempty unbound dataset directory: "+str(unexpected))
    SAFE_ERROR_ROOT=root;root.mkdir(parents=True,exist_ok=True)
    for name in ["state","receipts","skipped","cases"]:(root/name).mkdir(exist_ok=True)
    with (root/"manager.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        verify_package()
        fleetdir=Path("/var/tmp")/("openradioss-batch-"+str(os.getuid()))
        fleetdir.mkdir(mode=0o700,exist_ok=True)
        fleet=(fleetdir/(sha(PACKAGE/"config/plan.json")+".lock")).open("a+")
        fcntl.flock(fleet,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan=read(PACKAGE/"config/plan.json");handoff=read(PACKAGE/"config/ownership_release.json")
        if not handoff.get("ready") or handoff["plan_sha256"]!=sha(PACKAGE/"config/plan.json"):raise RuntimeError("Local-to-server handoff not ready")
        if set(handoff["server_case_ids"])!=set(plan["cases"]):raise RuntimeError("Ownership mismatch")
        binding=dict(plan_sha=sha(PACKAGE/"config/plan.json"),package_sha=sha(PACKAGE/"manifest.json"),root=str(root))
        if (root/"binding.json").exists():
            if read(root/"binding.json")!=binding:raise RuntimeError("Dataset directory belongs to another package/plan")
        else:write(root/"binding.json",binding)
        if (root/"failure.json").exists():raise RuntimeError("Recorded batch failure needs review")
        if (root/"STOP_REQUESTED").exists():raise RuntimeError("STOP_REQUESTED exists; inspect before explicit resume")
        write(root/"environment.json",dict(python=sys.executable,platform=platform.platform(),workers=a.workers,
            data_root=str(root),gate_dir=str(a.gate_dir),storage="server directory; no external archive",pid=os.getpid()))
        deadline=time.time()+28*86400
        while True:
            state,evidence=gate_state(a.gate_dir,plan["single_gate_package_sha"])
            snapshot(root,plan,{},"waiting_single_sample_gate" if state=="waiting" else "gate_"+state,gate=evidence)
            if state=="failed":raise RuntimeError("Single-sample n120/true-label gate failed; batch not launched")
            if state=="passed":write(root/"single_gate_acceptance.json",evidence);break
            if time.time()>deadline or (root/"STOP_REQUESTED").exists():return 75
            time.sleep(15)
        snapshot(root,plan,{},"parameterized_geometry_preflight")
        print("Checking six geometry families at n6/n120; no FEM is launched in this step.",flush=True)
        geometry=geometry_check(root)
        if not geometry.get("passed"):raise RuntimeError("Server parameterized geometry comparison failed")
        write(root/"geometry_acceptance.json",dict(passed=True,report=str(root/"preflight/geometry/report.json"),
           report_sha256=sha(root/"preflight/geometry/report.json")))
        # Revalidate completion evidence, including archives, before treating it as done.
        from manager_integrity import verify_receipt,verify_skip
        from compact_storage import compact,verify_finalization
        engine_sha=sha(PACKAGE/"runtime/bin/engine");done=set()
        receipts={p.stem for p in (root/"receipts").glob("*.json")}
        skips={p.stem for p in (root/"skipped").glob("*.json")}
        if receipts&skips or not (receipts|skips)<=set(plan["cases"]):raise RuntimeError("Inconsistent case completion records")
        for cid in receipts:
            r=verify_receipt(root,cid,plan["cases"][cid],engine_sha)
            compact(root/"cases"/cid,root,r);verify_finalization(root/"cases"/cid,root,r);done.add(cid)
        for cid in skips:verify_skip(root,cid);done.add(cid)
        active=ACTIVE_PROCESS;logs=ACTIVE_LOGS;failure=None
        def request_stop(sig,frame):(root/"STOP_REQUESTED").touch()
        signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGINT,request_stop)
        while time.time()<deadline:
            for cid,proc in list(active.items()):
                rc=proc.poll()
                if rc is None:continue
                logs.pop(cid).close();active.pop(cid)
                if rc==0:
                    r=verify_receipt(root,cid,plan["cases"][cid],engine_sha)
                    verify_finalization(root/"cases"/cid,root,r);done.add(cid)
                if rc==88:verify_skip(root,cid);done.add(cid)
                if rc not in (0,88,75):
                    failure=dict(case=cid,returncode=rc,time=time.time(),reason="Worker failed; stop dispatch, preserve running solver stages")
                    write(root/"failure.json",failure);(root/"STOP_REQUESTED").touch()
            skipped_pilots=[c for c in plan.get("pilots",[]) if (root/"skipped"/f"{c}.json").exists()]
            if skipped_pilots:raise RuntimeError("Required representative pilot skipped, stop for review: "+str(skipped_pilots))
            if failure or (root/"STOP_REQUESTED").exists():
                snapshot(root,plan,active,"stopping_at_safe_boundaries",failure=failure)
                if not active:return 1 if failure else 75
                time.sleep(5);continue
            if len(done)==len(plan["cases"]) and not active:
                s=snapshot(root,plan,active,"completed")
                write(root/"outcome.json",dict(completed=True,passed=not s["server_skipped"],**s));return 0
            candidates=eligible(plan,done,active)
            if not candidates and not active:raise RuntimeError("No eligible tasks; inspect pilot/stage dependency")
            mem=available_memory();disk=shutil.disk_usage(root).free
            can_start=(mem>=a.memory_reserve_gib*2**30+8*2**30 and disk>=a.disk_reserve_gib*2**30+(len(active)+1)*a.case_work_gib*2**30)
            while candidates and len(active)<a.workers and can_start:
                cid=candidates.pop(0);folder=root/"cases"/cid;folder.mkdir(parents=True,exist_ok=True)
                if (folder/"failure.json").exists():raise RuntimeError("Case requires explicit failure review: "+cid)
                log=(folder/"worker.log").open("ab")
                proc=subprocess.Popen([sys.executable,"-u",str(PACKAGE/"code/case_worker.py"),"--root",str(root),"--case",cid],
                    stdin=subprocess.DEVNULL,stdout=log,stderr=log)
                active[cid]=proc;logs[cid]=log
                write(folder/"launch.json",dict(pid=proc.pid,time=time.time(),record=plan["cases"][cid]["record"]))
                print("START",cid,"pid",proc.pid,flush=True)
                mem=available_memory();disk=shutil.disk_usage(root).free
                can_start=mem>=a.memory_reserve_gib*2**30+(len(active)+1)*8*2**30 and disk>=a.disk_reserve_gib*2**30+(len(active)+1)*a.case_work_gib*2**30
            snapshot(root,plan,active,"running" if active else "waiting_resources",phase=choose_stage(plan,done),
                     free_disk_gib=disk/2**30,available_memory_gib=mem/2**30)
            time.sleep(5)
        (root/"STOP_REQUESTED").touch()
        # Do not exit while children are still executing; wait for native calls to finish.
        while any(p.poll() is None for p in active.values()):time.sleep(5)
        raise RuntimeError("28-day manager session budget exhausted")
def main():
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);p.add_argument("--gate-dir",type=Path,required=True)
    p.add_argument("--workers",type=int,choices=[1,2,4],default=4)
    p.add_argument("--disk-reserve-gib",type=float,default=100)
    p.add_argument("--memory-reserve-gib",type=float,default=64)
    p.add_argument("--case-work-gib",type=float,default=12)
    a=p.parse_args()
    try:return run(a)
    except BlockingIOError:print("Another manager already owns this dataset.",flush=True);return 2
    except Exception as exc:
        import traceback
        if ACTIVE_PROCESS:
            (a.root/"STOP_REQUESTED").touch()
            while any(p.poll() is None for p in ACTIVE_PROCESS.values()):time.sleep(2)
            for f in ACTIVE_LOGS.values():f.close()
        if SAFE_ERROR_ROOT is not None:
            SAFE_ERROR_ROOT.mkdir(parents=True,exist_ok=True)
            write(SAFE_ERROR_ROOT/"manager_error.json",dict(error=str(exc),traceback=traceback.format_exc(),time=time.time()))
        traceback.print_exc();return 1
if __name__=="__main__":sys.exit(main())
