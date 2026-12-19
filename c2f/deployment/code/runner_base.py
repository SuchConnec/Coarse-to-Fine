"""Linux single-sample pipeline gate; frozen NC001 inputs, unchanged numerical functions."""
from pathlib import Path
import argparse,contextlib,datetime,fcntl,json,os,platform,resource,shutil,subprocess,sys,tarfile,time,traceback
os.environ["OMP_NUM_THREADS"]="1";os.environ["OPENBLAS_NUM_THREADS"]="1";os.environ["MKL_NUM_THREADS"]="1";os.environ["NUMEXPR_NUM_THREADS"]="1"
PACKAGE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(Path(__file__).parent))
import numpy as np
from threadpoolctl import threadpool_limits
from io_utils import read,write,sha
import label_core as core,label_pipeline as base,acceptance as gate
from mesh_adapter144 import validate
from checkpoint_integrity import hashes, verify_files, write as checkpoint_write

class Runner:
    def __init__(self,out,runtime,deadline_s=21600):
        self.out=Path(out);self.runtime=Path(runtime);self.started=time.time();self.deadline=self.started+deadline_s
        self.package_hash=sha(PACKAGE/"manifest.json") if (PACKAGE/"manifest.json").exists() else "unsealed-local-test"
        (self.out/"state").mkdir(parents=True,exist_ok=True)
        self.counts=read(self.out/"state/calls.json") if (self.out/"state/calls.json").exists() else []
    def status(self,stage,**kw):
        if not getattr(self,"_solve_in_progress",False):
            if time.time()>self.deadline:raise RuntimeError("Six-hour session budget exhausted")
            if (self.out/"STOP_REQUESTED").exists():raise RuntimeError("Stop requested at stage boundary")
        write(self.out/"status.json",dict(stage=stage,time=time.time(),pid=os.getpid(),**kw))
        print(time.strftime("%H:%M:%S"),stage,kw,flush=True)
    def command(self,exe,args):
        env=["env","-u","LD_PRELOAD","-u","LD_AUDIT","-u","LD_LIBRARY_PATH",
             "OMP_NUM_THREADS=1","OPENBLAS_NUM_THREADS=1","MKL_NUM_THREADS=1","NUMEXPR_NUM_THREADS=1","LC_ALL=C",
             "RAD_CFG_PATH="+str(self.runtime/"hm_cfg_files")]
        return [*env,str(self.runtime/"lib/ld-linux-x86-64.so.2"),"--inhibit-cache","--library-path",str(self.runtime/"lib"),str(self.runtime/"bin"/exe),*map(str,args)]
    def call(self,exe,args,cwd,logfile=None,timeout=900):
        self.status("native_program",program=exe,folder=str(cwd))
        args=list(args);cwd=Path(cwd)
        own=logfile is None
        log=logfile or (cwd/(exe+".log")).open("ab")
        start=time.perf_counter()
        try:
            cmd=["nice","-n","10","timeout","-k","10s",str(timeout)+"s",*self.command(exe,args)]
            p=subprocess.run(cmd,cwd=cwd,stdin=subprocess.DEVNULL,stdout=log,stderr=log,timeout=timeout+30)
        finally:
            if own:log.close()
        elapsed=time.perf_counter()-start
        write(cwd/(exe+"_runtime.json"),dict(wall_s=elapsed,returncode=p.returncode))
        if p.returncode:raise RuntimeError(exe+" exit "+str(p.returncode)+": "+str(cwd))
        return elapsed
    def solver(self,folder,engine,names,budget=1200):
        folder=Path(folder);engine=Path(engine);folder.mkdir(parents=True,exist_ok=True)
        manifest=dict(engine_sha=sha(engine),inputs={n:sha(folder/n) for n in names},pipeline_package_sha=self.package_hash)
        receipt=folder/"run_complete.json"
        if receipt.exists():
            r=read(receipt)
            if r["manifest"]!=manifest or not r.get("normal_termination"):raise RuntimeError("Completed solver binding mismatch: "+str(folder))
            verify_files(folder,r.get("outputs",{}))
            return r
        if (folder/"started.json").exists():raise RuntimeError("Incomplete prior solver call retained for review: "+str(folder))
        if len(self.counts)>=5:raise RuntimeError("Five new FEM-call limit reached")
        self.status("solver_start",folder=str(folder))
        if "otto_gpts.dat" in names:validate(folder/"CONTACT_0000.rad",folder/"otto_gpts.dat",True)
        # A cooperative stop applies before this transaction or after its receipt.
        # Native errors/timeouts still propagate, retaining started.json and logs.
        self._solve_in_progress=True
        try:
            self.counts.append(dict(folder=str(folder),engine=engine.name,time=time.time()))
            checkpoint_write(self.out/"state/calls.json",self.counts)
            checkpoint_write(folder/"started.json",dict(manifest=manifest,at=time.time()))
            begin=time.perf_counter()
            with (folder/"starter.log").open("wb") as f:self.call("starter",["-i","CONTACT_0000.rad","-np","1"],folder,f,180)
            with (folder/"engine.log").open("wb") as f:elapsed=self.call(engine.name,["-i","CONTACT_0001.rad"],folder,f,budget)
            if "NORMAL TERMINATION" not in (folder/"engine.log").read_text(errors="replace"):raise RuntimeError("Engine incomplete")
            outputs=[p for p in folder.iterdir() if p.is_file() and p.name not in set(names)|{"started.json","run_complete.json"}]
            result=dict(manifest=manifest,wrapper_s=time.perf_counter()-begin,engine_wall_with_diagnostics_s=elapsed,
                        normal_termination=True,pure_compute=False,observer_included="coverage_boundary.dat" in names,
                        outputs=hashes(folder,outputs))
            checkpoint_write(receipt,result);return result
        finally:
            self._solve_in_progress=False
    def configure(self):
        data=self.out/"data";engine=self.runtime/"bin/engine"
        for mod in [core,base,gate]:mod.ROOT=self.out
        base.DATA=gate.DATA=data;gate.ENGINE=base.ENGINE=core.ENGINE=engine
        core.SOURCE=data/"physical";core.DATA=data/"labels";core.PROBE=self.runtime/"bin/engine_probe"
        core.execute=gate.run_solver=self.solver
        base.INPUTS=["CONTACT_0000.rad","CONTACT_0001.rad","otto_gpts.dat","otto_gpts.on","mass_project.dat","mass_project.on","diagnostic_mesh.dat","coverage_boundary.dat"]
        base.physical_dir=lambda c,n:data/"physical"/c/("n"+str(n))
        base.label_dir=lambda c:data/"labels"/c
        base.runtime_call=self.call;base.status=gate.status=self.status
        core.contact=base.offline_contact;base.replay=gate.replay
        gate.noninterference=lambda job:write(Path(job["folder"])/"comparison_scope.json",dict(comparison="Linux environment migration",contact_law_changed=False))
        return data
    def import_previous_n6(self,destination):
        if (destination/"run_complete.json").exists():return False
        root=Path("/var/tmp")/("openradioss-"+str(os.getuid()))
        candidates=sorted(root.glob("probe-*/report.json"),key=lambda p:p.stat().st_mtime,reverse=True)
        expected=(PACKAGE/"reference/n6/mass_history.sha256").read_text().strip()
        for p in candidates:
            report=read(p);source=p.parent/"case"
            if report.get("status")!="passed" or not (source/"mass_project_history.txt").exists():continue
            if any(not (source/name).exists() or sha(source/name)!=sha(destination/name) for name in base.INPUTS):continue
            if sha(source/"mass_project_history.txt")!=expected:continue
            if "NORMAL TERMINATION" not in (p.parent/"engine.log").read_text(errors="replace"):continue
            self.status("reuse_verified_n6",source=str(source))
            for f in source.iterdir():
                if f.is_file() and not (destination/f.name).exists():shutil.copy2(f,destination/f.name)
            for name in ["engine.log","starter.log"]:shutil.copy2(p.parent/name,destination/name)
            manifest=dict(engine_sha=sha(gate.ENGINE),inputs={n:sha(destination/n) for n in base.INPUTS},pipeline_package_sha=self.package_hash)
            write(destination/"run_complete.json",dict(manifest=manifest,normal_termination=True,pure_compute=False,
                 observer_included=True,wrapper_s=None,engine_wall_with_diagnostics_s=report["timing"]["engine"]["wall_s"],
                 reused=True,source_report=str(p),source_report_sha=sha(p),mass_history_sha256=expected,
                 outputs=hashes(destination,[f for f in destination.iterdir() if f.is_file() and f.name not in set(base.INPUTS)|{'run_complete.json','started.json'}])))
            return True
        return False

def check_trajectory(actual,reference):
    a,b=base.load_trajectory(actual),base.load_trajectory(reference)
    np.testing.assert_allclose(a["times"],b["times"],atol=1e-12,rtol=0)
    q=float(np.linalg.norm(a["d"]-b["d"],axis=-1).max());v=float(np.linalg.norm(a["v"]-b["v"],axis=-1).max())
    return dict(passed=q<=1e-8 and v<=1e-5,max_displacement_difference_m=q,max_velocity_difference_m_s=v)

def run(args):
    out=args.output.expanduser().resolve();out.mkdir(parents=True,exist_ok=True)
    if (out/"status.json").exists() and not args.resume:raise RuntimeError("Existing run: inspect then use --resume")
    if (out/"failure.json").exists():raise RuntimeError("Recorded failure requires review; no automatic retry")
    runtime=PACKAGE/"runtime"
    manifest=read(PACKAGE/"manifest.json")
    for name,h in manifest["files"].items():
        if sha(PACKAGE/name)!=h:raise RuntimeError("Changed packaged file: "+name)
    runner=Runner(out,runtime);data=runner.configure()
    available=int(next(l.split()[1] for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemAvailable:")))*1024
    if shutil.disk_usage(out).free<30*2**30 or available<16*2**30:raise RuntimeError("Need 30GiB free disk and 16GiB available RAM for full case")
    write(out/"environment.json",dict(python=sys.executable,version=sys.version,numpy=np.__version__,kernel=platform.release(),
        cpu_count=os.cpu_count(),available_memory_bytes=available,disk_free_bytes=shutil.disk_usage(out).free,
        package_sha=runner.package_hash,scope="NC001 fixed-case full workflow migration; not a batch generator"))
    # Verify dependency resolution for all binary programs before any long solver work.
    for exe in ["starter","engine","engine_probe","offline_contact","th_to_csv"]:
        command=[str(runtime/"lib/ld-linux-x86-64.so.2"),"--inhibit-cache","--library-path",str(runtime/"lib"),"--list",str(runtime/"bin"/exe)]
        p=subprocess.run(command,capture_output=True,text=True,check=True)
        (out/(exe+"_dependencies.log")).write_text(p.stdout)
        import re
        resolved=re.findall(r"=>\s+(/[^\s]+)",p.stdout)
        if "not found" in p.stdout or any(not Path(s).resolve().is_relative_to((runtime/"lib").resolve()) for s in resolved):raise RuntimeError("Dependency outside bundle")
    for n in [6,120]:
        folder=data/"physical/NC001"/("n"+str(n));folder.mkdir(parents=True,exist_ok=True)
        for p in (PACKAGE/"inputs"/("n"+str(n))).iterdir():
            dst=folder/p.name
            if dst.exists() and sha(dst)!=sha(p):raise RuntimeError("Changed case input")
            if not dst.exists():shutil.copy2(p,dst)
        if n==6:runner.import_previous_n6(folder)
        runner.status("physical_stage",case="NC001",n=n)
        gate.physics(dict(case="NC001",n=n,folder=str(folder)))
        comparison=check_trajectory(folder,PACKAGE/"reference"/("n"+str(n)))
        write(out/("n"+str(n)+"_transport_comparison.json"),comparison)
        if not comparison["passed"]:raise RuntimeError("Fine/coarse trajectory differs after migration")
    runner.status("build_and_replay_true_labels",case="NC001")
    with threadpool_limits(2):quality=gate.labels_r03("NC001")
    a=np.load(data/"labels/NC001/labels/interval_label.npz");b=np.load(PACKAGE/"reference/labels/interval_label.npz")
    np.testing.assert_allclose(a["starts"],b["starts"],atol=1e-12,rtol=0)
    relative=float(np.linalg.norm(a["label"]-b["label"])/max(np.linalg.norm(b["label"]),1e-30))
    compare=check_trajectory(data/"labels/NC001/replay",PACKAGE/"reference/replay")
    compare["force_label_relative_l2"]=relative;compare["passed"]=compare["passed"] and relative<=1e-7
    write(out/"label_replay_transport_comparison.json",compare)
    if not compare["passed"]:raise RuntimeError("Label/replay migration consistency failed")
    write(out/"outcome.json",dict(passed=True,complete_single_sample_migration=True,batch_generation_validated=False,
        case="NC001",new_solver_calls=len(runner.counts),quality=quality,transport=compare,
        peak_child_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,elapsed_s=time.time()-runner.started,
        next="parameterized geometry generation and bounded concurrent throughput"))
    runner.status("completed")

def report_archive(out,report_dir):
    dst=out/"return_pipeline_report.tar.gz"
    with tarfile.open(dst,"w:gz") as tar:
        for p in sorted(out.rglob("*")):
            if not p.is_file() or p==dst:continue
            if p.suffix in [".json",".png"] or p.name.endswith(".log"):
                if p.stat().st_size<10*2**20:tar.add(p,arcname=str(p.relative_to(out)))
    if report_dir:
        report_dir=Path(report_dir);report_dir.mkdir(parents=True,exist_ok=True)
        target=report_dir/(out.name+"_return_pipeline_report.tar.gz")
        tmp=target.with_suffix(target.suffix+".partial");shutil.copy2(dst,tmp)
        if sha(tmp)!=sha(dst):raise RuntimeError("Report copy checksum mismatch")
        os.replace(tmp,target);print("RETURN_REPORT:",target,flush=True)
    else:print("RETURN_REPORT:",dst,flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True);ap.add_argument("--report-dir",type=Path)
    ap.add_argument("--resume",action="store_true");args=ap.parse_args()
    args.output=args.output.expanduser().resolve();args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/"run.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (args.output/"outcome.json").exists() and read(args.output/"outcome.json").get("passed"):
            print("Already completed; keeping accepted results.",flush=True)
            report_archive(args.output,args.report_dir);return 0
        if (args.output/"status.json").exists() and not args.resume:
            print("Existing output. Inspect status and use --resume; no result overwritten.",flush=True);return 2
        if (args.output/"failure.json").exists():
            print("Recorded failure requires review; no automatic retry.",flush=True);return 2
        try:run(args);rc=0
        except Exception as exc:
            write(args.output/"failure.json",dict(error=str(exc),traceback=traceback.format_exc(),time=time.time()))
            print(traceback.format_exc(),flush=True);rc=1
        finally:report_archive(args.output,args.report_dir)
    return rc
if __name__=="__main__":sys.exit(main())

