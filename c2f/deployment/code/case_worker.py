"""One isolated worker per case; reuses frozen numerical pipeline."""
from pathlib import Path
import argparse,fcntl,os,json,time,traceback,sys,shutil,resource,csv
os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
from io_utils import read,write,sha
from runner_base import Runner
import acceptance as gate, label_pipeline as base
from threadpoolctl import threadpool_limits
from checkpoint_integrity import Checkpoints, contained, hashes, write as checkpoint_write
PACKAGE=Path(__file__).resolve().parents[1]
class PauseAtBoundary(Exception):pass
class NativeFailure(Exception):
    def __init__(self,program,folder,returncode):
        self.program=program;self.folder=Path(folder);self.returncode=returncode
        super().__init__(f"{program} exit {returncode}: {folder}")
class BatchRunner(Runner):
    def __init__(self,out,runtime,root):
        super().__init__(out,runtime,deadline_s=21600);self.batch_root=root
    def status(self,stage,**kw):
        if not getattr(self,"_solve_in_progress",False) and (self.batch_root/"STOP_REQUESTED").exists():raise PauseAtBoundary("Stop at safe stage boundary")
        super().status(stage,**kw)
    def call(self,exe,args,cwd,logfile=None,timeout=900):
        try:return super().call(exe,args,cwd,logfile,timeout)
        except RuntimeError:
            p=Path(cwd)/(exe+"_runtime.json")
            if p.exists() and read(p).get("returncode",0):raise NativeFailure(exe,cwd,read(p)["returncode"])
            raise
def classify_skip(exc):
    if not isinstance(exc,NativeFailure) or exc.returncode!=88:return None
    p=exc.folder/"contact_failure.csv";log=exc.folder/"engine.log"
    if not p.exists() or not log.exists():return None
    if "penetration exceeds the verified penalty range" not in log.read_text(errors="replace").lower():return None
    import math
    rows=list(csv.DictReader(p.open()))
    depths=[float(r["depth_m"]) for r in rows]
    if not any(math.isfinite(v) and v>.008 for v in depths):return None
    return dict(reason="evidenced_GPTS_penetration_guard",exit_code=88,maximum_finite_depth_m=max(v for v in depths if math.isfinite(v)),
                failure_csv=str(p),failure_sha256=sha(p),log_sha256=sha(log),accepted=False)
def acquire_post_slot(root):
    for _ in range(21600):
        if (root/"STOP_REQUESTED").exists():raise PauseAtBoundary()
        for i in range(2):
            f=(root/"state"/f"postprocess_{i}.lock").open("a+")
            try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);return f
            except BlockingIOError:f.close()
        time.sleep(1)
    raise RuntimeError("Postprocessing resource wait exhausted")
class StageIntegrity:
    """Wrap cache boundaries without changing the numerical implementations."""
    def __init__(self,folder,cid,runner,binding):
        self.folder=folder;self.cid=cid;self.runner=runner
        self.checkpoints=Checkpoints(folder,binding)
        self.label=base.label_dir(cid)

    def physical(self,n):
        d=base.physical_dir(self.cid,n)
        return ([d/x for x in base.INPUTS],
                [d/x for x in ('metrics_r03.json','trajectory.npz','run_complete.json','engine.log')],d/'metrics_r03.json')

    def dependencies(self):
        result=[]
        for n in (6,120):
            inputs,outputs,_=self.physical(n)
            result+=inputs+outputs+[self.checkpoints.path('physical_'+str(n))]
        return result

    def spec(self,name):
        if name.startswith('physical_'):return self.physical(int(name.split('_')[1]))
        d=self.label;inputs=self.dependencies()
        mapping=d/'mapping/mapping.json'
        probe=[d/'probe/probe.npz',d/'probe/audit.json']
        labels=[d/'labels/interval_label.npz',d/'labels/audit.json']
        if name=='mapping':return inputs,[mapping],mapping
        if name=='probe':return inputs+[mapping],probe,probe[0]
        if name=='labels':return inputs+[mapping]+probe,labels,labels[0]
        if name=='replay':
            replay=d/'replay'
            outputs=[d/'quality_r03.json']+[replay/x for x in
                ['trajectory.npz','run_complete.json','engine.log','force_application_audit.json']+
                base.INPUTS+['correction_force.txt','force_correct_mode.on','correction_interval_mode.on','force_read_audit.on']]
            return inputs+[mapping]+labels,outputs,d/'quality_r03.json'
        raise ValueError(name)

    def run(self,name,action):
        inputs,outputs,marker=self.spec(name)
        return self.checkpoints.run(name,inputs,outputs,marker,action)

    def verify_existing(self):
        self.checkpoints.verify_all()
        for name in ('physical_6','physical_120','mapping','probe','labels','replay'):
            inputs,outputs,marker=self.spec(name)
            if marker.exists() or self.checkpoints.path(name).exists():
                self.checkpoints.verify(name,inputs,outputs)
        if (self.label/'quality.json').exists():
            raise RuntimeError('Unbound legacy label quality requires review')

    def run_physical(self,n):
        d=base.physical_dir(self.cid,n)
        if (d/'metrics.json').exists() and not self.checkpoints.path('physical_'+str(n)).exists():
            raise RuntimeError('Unbound legacy physical metrics require review')
        return self.run('physical_'+str(n),lambda:gate.physics(dict(case=self.cid,n=n,folder=str(d))))

    def install(self):
        mapping,probe,labels,replay,collect=base.r74.mapping,base.probe,base.r74.labels,base.replay,base.collect
        base.r74.mapping=lambda *a,**k:self.run('mapping',lambda:mapping(*a,**k))
        base.probe=lambda *a,**k:self.run('probe',lambda:probe(*a,**k))
        base.r74.labels=lambda *a,**k:self.run('labels',lambda:labels(*a,**k))
        base.replay=lambda *a,**k:self.run('replay',lambda:replay(*a,**k))
        def collect_checked(d):
            d=Path(d)
            name='trajectory_'+d.relative_to(self.folder).as_posix().replace('/','_').lower()
            inputs=[d/x for x in ('run_complete.json','CONTACT_0000.rad','mass_project_matrix.txt','mass_project_history.txt')]
            return self.checkpoints.run(name,inputs,[d/'trajectory.npz'],d/'trajectory.npz',lambda:collect(d))
        base.collect=collect_checked

    def adopt_seed(self,manifest,source_sha):
        # Only source-manifest-covered outputs may bootstrap a checkpoint.
        for name in ('physical_6','physical_120','mapping','probe'):
            inputs,outputs,marker=self.spec(name)
            key=marker.relative_to(self.folder).as_posix()
            if key not in manifest['files']:continue
            for p in outputs:
                if p.name=='run_complete.json':continue  # derived from certified source receipt below
                rel=p.relative_to(self.folder).as_posix()
                if rel not in manifest['files'] or sha(p)!=manifest['files'][rel]:
                    raise RuntimeError('Incomplete seed stage: '+name)
            if name in ('mapping','probe'):
                for n in (6,120):self.checkpoints.verify('physical_'+str(n),*self.physical(n)[:2])
            self.checkpoints.seal(name,inputs,outputs,provenance=dict(seed_manifest_sha256=source_sha))

def import_seed(case,folder,runner,integrity):
    src=PACKAGE/"seeds"/case
    if not src.exists():return
    manifest=read(src/"seed_manifest.json")
    if manifest.get('case')!=case:raise RuntimeError('Seed case mismatch')
    for rel,h in manifest["files"].items():
        source=contained(src,rel)
        if sha(source)!=h:raise RuntimeError("Changed seed "+rel)
        dst=contained(folder,rel);dst.parent.mkdir(parents=True,exist_ok=True)
        if dst.exists():
            if sha(dst)!=h:raise RuntimeError("Existing seed destination differs "+str(dst))
        else:shutil.copy2(source,dst)
    for n in (6,120):
        dest=folder/"data/physical"/case/f"n{n}"
        old=dest/"source_run_complete.json"
        metrics_key=(dest/'metrics_r03.json').relative_to(folder).as_posix()
        if metrics_key not in manifest['files']:continue
        source_key=old.relative_to(folder).as_posix()
        if source_key not in manifest['files'] or sha(old)!=manifest['files'][source_key]:
            raise RuntimeError('Seed source receipt is not certified')
        r=read(old);m=r["manifest"]
        if m["engine_sha"]!=sha(runner.runtime/"bin/engine"):raise RuntimeError("Seed Engine mismatch")
        for name,h in m["inputs"].items():
            if sha(dest/name)!=h:raise RuntimeError("Seed physical input mismatch")
        metrics=read(dest/'metrics_r03.json')
        if (not r.get("normal_termination") or metrics.get('passed') is not True
                or metrics.get('case')!=case or metrics.get('n')!=n
                or not metrics.get('checks') or not all(metrics['checks'].values())):raise RuntimeError("Seed physical gate not passed")
        if set(m['inputs'])!=set(base.INPUTS):raise RuntimeError('Seed physical input set mismatch')
        if "NORMAL TERMINATION" not in (dest/"engine.log").read_text(errors="replace"):raise RuntimeError("Seed incomplete")
        new=dest/"run_complete.json"
        r.update(manifest=dict(engine_sha=m["engine_sha"],inputs=m["inputs"],pipeline_package_sha=runner.package_hash),
            reused_from_windows=True,source_receipt_sha=sha(old),
            outputs=hashes(dest,[dest/x for x in ('trajectory.npz','metrics_r03.json','engine.log','source_run_complete.json')]))
        if new.exists():
            if read(new)!=r:raise RuntimeError('Seed derived receipt changed')
        else:checkpoint_write(new,r)
    integrity.adopt_seed(manifest,sha(src/'seed_manifest.json'))
def worker(root,cid):
    from parameterized_inputs import prepare_case
    plan=read(PACKAGE/"config/plan.json");entry=plan["cases"][cid]
    folder=root/"cases"/cid;folder.mkdir(parents=True,exist_ok=True)
    with (folder/"worker.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        receipt=root/"receipts"/f"{cid}.json"
        if receipt.exists():
            r=read(receipt)
            if r["record"]!=entry["record"] or not r["passed"]:raise RuntimeError("Accepted receipt record mismatch")
            for rel,h in r["files"].items():
                if sha(root/rel)!=h:raise RuntimeError("Accepted artifact changed: "+rel)
            from compact_storage import compact
            compact(folder,root,r)
            return 0
        if (folder/"failure.json").exists():raise RuntimeError("Recorded failure requires review")
        runner=BatchRunner(folder,PACKAGE/"runtime",root);data=runner.configure();gate.sha=sha
        binding=dict(case=cid,record=entry["record"],plan_sha=sha(PACKAGE/"config/plan.json"),package_sha=runner.package_hash)
        bound=folder/'case_binding.json'
        if bound.exists() and read(bound)!=binding:raise RuntimeError('Existing case binding mismatch')
        if not bound.exists():checkpoint_write(bound,binding)
        integrity=StageIntegrity(folder,cid,runner,binding)
        integrity.checkpoints.verify_all()
        import_seed(cid,folder,runner,integrity)
        integrity.install()
        for n in (6,120):
            dest=data/"physical"/cid/f"n{n}"
            if not (dest/"run_complete.json").exists():
                runner.status("prepare_inputs",case=cid,n=n);prepare_case(entry["record"],n,dest)
            runner.status("physical_stage",case=cid,n=n)
            integrity.run_physical(n)
        integrity.verify_existing()
        runner.status("waiting_postprocess_slot",case=cid)
        with acquire_post_slot(root),threadpool_limits(2):quality=gate.labels_r03(cid)
        if not quality["passed"]:raise RuntimeError("Label gate failed")
        integrity.verify_existing()
        paths=[data/"labels"/cid/"quality_r03.json",data/"labels"/cid/"labels/interval_label.npz",
               data/"labels"/cid/"labels/audit.json",data/"labels"/cid/"mapping/mapping.json",data/"labels"/cid/"replay/trajectory.npz"]
        for n in (6,120):
            d=data/"physical"/cid/f"n{n}"
            paths += [d/"trajectory.npz",d/"metrics_r03.json",d/"run_complete.json"]
            paths += [d/name for name in base.INPUTS]
        paths += [folder/'case_binding.json']+list(integrity.checkpoints.directory.glob('*.json'))
        for stage in ('mapping','probe','labels','replay'):paths += integrity.spec(stage)[1]
        for n in (6,120):paths += integrity.physical(n)[1]
        for completed in folder.rglob('run_complete.json'):
            paths += [completed]+[contained(completed.parent,name) for name in read(completed)['manifest']['inputs']]
        paths += list(folder.rglob('source_run_complete.json'))
        r=dict(case=cid,record=entry["record"],family=entry["family"],split=entry["record"]["split"],stage=entry["stage"],
            passed=True,contact_version="v142-repaired-mechanism-v145-engine",acceptance_protocol="v145-r03-advisory",
            engine_sha256=sha(PACKAGE/"runtime/bin/engine"),files={p.relative_to(root).as_posix():sha(p) for p in paths},
            completed_at=time.time(),elapsed_s=time.time()-runner.started,peak_child_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
        checkpoint_write(receipt,r)
        from compact_storage import compact
        compact(folder,root,r)
        write(folder/"status.json",dict(stage="completed",time=time.time(),case=cid));return 0
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,required=True);ap.add_argument("--case",required=True)
    a=ap.parse_args();root=a.root.resolve();folder=root/"cases"/a.case;folder.mkdir(parents=True,exist_ok=True)
    try:return worker(root,a.case)
    except PauseAtBoundary:
        write(folder/"status.json",dict(stage="paused_at_boundary",time=time.time()));return 75
    except Exception as exc:
        evidence=classify_skip(exc)
        if evidence:
            write(root/"skipped"/f"{a.case}.json",dict(case=a.case,time=time.time(),**evidence));return 88
        write(folder/"failure.json",dict(case=a.case,error=str(exc),traceback=traceback.format_exc(),time=time.time(),automatic_retry=False))
        traceback.print_exc();return 1
if __name__=="__main__":sys.exit(main())
