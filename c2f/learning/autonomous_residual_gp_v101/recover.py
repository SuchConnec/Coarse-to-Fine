"""Audited recovery after externally interrupted v101; original limits unchanged."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

ROOT = Path('D:/2026Spring/Coarse-to-Fine/FEM/v016_learning/autonomous_residual_gp_v101')
sys.path.insert(0, str(ROOT/'code'))
import experiment as e
import driver as d
import learning as l
import rollout as r
import numpy as np
import psutil
from threadpoolctl import threadpool_limits


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.recover.tmp')
    with temp.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


for mod in (e, d, l, r):
    mod.write = write


def prepare():
    receipt = ROOT/'state/recovery.json'
    if receipt.exists():
        return e.read(receipt)
    for f in ('outcome.json', 'failure.json'):
        if (ROOT/f).exists():
            raise RuntimeError('Recorded terminal outcome must not be automatically resumed')
    for f in ('host.json', 'worker.json'):
        old = e.read(ROOT/'state'/f)
        try:
            if abs(psutil.Process(old['pid']).create_time()-old['create_time']) < .1:
                raise RuntimeError('Original process still alive')
        except psutil.NoSuchProcess:
            pass
    e.verify_sources()
    stamp = time.strftime('%Y%m%d-%H%M%S')
    backup = ROOT/'backups'/('interruption-'+stamp)
    backup.mkdir(parents=True)
    bad = []
    for path in ROOT.rglob('*.json'):
        if backup in path.parents:
            continue
        try:
            e.read(path)
        except (ValueError, UnicodeError):
            bad.append(path)
    extra = ROOT/'fem/update12/T006/neural_2394us'
    bad += [extra/'trajectory.npz', extra/'engine_runtime_ns.txt']
    for path in bad:
        target = backup/path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    shutil.copy2(ROOT/'events.jsonl', backup/'events.jsonl')
    updates = e.read(ROOT/'training/updates.json')
    assert updates[-1]['update'] == 12
    l.verify_model('update12')
    events = []
    for line in (ROOT/'events.jsonl').read_text().splitlines():
        try:
            events.append(json.loads(line))
        except ValueError:
            pass
    calls = [dict(folder=str(p.parent), nodes=98, started=p.stat().st_mtime,
                  recovered_from='retained run.sh') for p in (ROOT/'fem').rglob('run.sh')]
    used = max(len(calls), max(x.get('n6_calls', 0) for x in events)+1)
    started = e.read(ROOT/'state/worker.json')['create_time']
    write(ROOT/'state/budget.json', dict(started=started, deadline=started+14400,
        updates=12, n6_calls=used, other_calls=0, calls=calls,
        limits=dict(updates=24,n6=200,wall_s=14400),
        recovery='Conservatively reconstructed launches; interruption time not refunded'))
    for path in bad:
        if path.name != 'budget.json':
            path.unlink()
    # This native solve finished; regenerate only lost derived records.
    text = (extra/'engine.log').read_text()
    assert 'NORMAL TERMINATION' in text
    a, audit = e.load(extra/'online_history.npz'), e.load(extra/'assembly_audit.npz')
    assert a['steps'].shape == (23940,4) and a['predicted_force'].shape == (399,98,2)
    assert a['steps'][-1,1] >= .0023938
    assert np.isfinite(audit['rows']).all() and np.max(abs(audit['rows'][:,3:5])) < 1e-7
    names = list(e.read(ROOT/'fem/update12/T002/neural_2394us/run_complete.json')['manifest']['inputs'])
    log_s = float(re.findall(r'ELAPSED TIME\s*=\s*([\d.]+) s', text)[-1])
    dm = max([abs(float(v)) for v in re.findall(r'DM/M=\s*([\d.E+-]+)',text)]+[0.])
    write(extra/'run_complete.json', dict(manifest=dict(engine=str(e.old.base.ENGINE),
        engine_sha=e.sha(e.old.base.ENGINE), inputs={n:e.sha(extra/n) for n in names}),
        wrapper_s=None, engine_wall_with_diagnostics_s=log_s,
        maximum_printed_mass_change=dm, normal_termination=True,
        recovered_from='Native normal-termination log and complete causal/assembly arrays',
        timing_source='Rounded Engine log; nanosecond wrapper timer lost'))
    projection = audit['projection_s']
    moment = audit['rows'][:,7:9]
    write(extra/'server_status.json',dict(status='complete',mode='neural',error=None,
        cycles=len(a['steps']),queries=len(a['query_times']),serving_s=None,
        inference_mean_ms=float(a['inference_s'].mean()*1e3),
        inference_p95_ms=float(np.quantile(a['inference_s'],.95)*1e3),
        assembly_mean_us=float(projection.mean()*1e6),assembly_total_s=float(projection.sum()),
        weighted_momentum_max_change_ns=float(np.max(abs(moment-moment[0]))),
        no_target_state_input=True,static_geometry_weights=True,current_FEM_force_input=True,
        state_reset=False,force_clipping=False,
        recovered_from='All 23940 steps, 399 queries and matching normally terminated Engine'))
    result = dict(timestamp=time.time(),backup=str(backup),completed_update=12,
        original_deadline=started+14400,used_n6_conservative=used,
        bad_files=[str(x.relative_to(ROOT)) for x in bad],
        completed_native_solve_reused='update12/T006',pending='update12 full TRAIN check',
        limits_reset=False,source_sha=e.sha(Path(__file__)))
    write(receipt,result)
    return result


def train():
    began = time.perf_counter()
    updates = e.read(ROOT/'training/updates.json')
    checks = e.read(ROOT/'training/checkpoints.json')
    baseline = e.read(ROOT/'training/baseline_loss.json')['loss']
    best = np.zeros((e.M,e.OUTPUTS))
    best_total, stale = baseline+l.analytic(best)[0], 0
    for c in checks:
        if c['accepted']:
            best = e.load(ROOT/'models'/c['candidate']/'coefficients.npz')['U']
            best_total, stale = c['total'], 0
        else:
            stale += 1
    last = updates[-1]['update']
    u = e.load(ROOT/'models'/f'update{last:02d}'/'coefficients.npz')['U']

    def full_check(iteration):
        nonlocal best,best_total,stale,u
        tag = f'update{iteration:02d}'
        dynamic,rows = r.objective(tag,e.DYNAMIC_TRAIN)
        total = dynamic+l.analytic(u)[0]
        accepted = total < best_total*.99
        if accepted:
            best,best_total,stale = u.copy(),total,0
        else:
            stale += 1
        checks.append(dict(update=iteration,candidate=tag,dynamic=dynamic,total=total,
            accepted=accepted,cases=rows,force=l.force_score(u),consecutive_no_improvement=stale))
        write(ROOT/'training/checkpoints.json',checks)
        e.status('full_TRAIN_check',update=iteration,accepted=accepted,no_improvement=stale,total=total)
        u = best.copy()

    if last%6==0 and (not checks or checks[-1]['update']<last):
        full_check(last)
    rng = np.random.default_rng(1012026)
    for _ in range(last):
        rng.choice([-1.,1.],size=u.shape)
    batches = [('T002','T006'),('E010','T010'),('T014','E020'),('L1_CC_train_00','L1_CC_train_01')]
    for iteration in range(last+1,25):
        if stale>=2:
            break
        e.guard(600)
        b=e.budget()
        if b['updates']>=24:
            raise e.BudgetStop('Original 24 update attempts exhausted')
        b['updates']+=1
        write(ROOT/'state/budget.json',b)
        names=batches[(iteration-1)%4]
        direction=rng.choice([-1.,1.],size=u.shape)
        c=2e-4/(iteration**.101)
        for _ in range(12):
            if l.force_score(u+c*direction)['passed'] and l.force_score(u-c*direction)['passed']:
                break
            c*=.5
        else:
            raise RuntimeError('No admissible symmetric TRAIN force probe')
        plus,minus=f'iter{iteration:02d}_plus',f'iter{iteration:02d}_minus'
        l.save(plus,u+c*direction);l.save(minus,u-c*direction)
        lp,_=r.objective(plus,names);lm,_=r.objective(minus,names)
        exact,gradient=l.analytic(u)
        gradient=gradient+(lp-lm)/(2*c)*direction
        step=1e-4/(1.+iteration/6.)**.602
        rate=min(1e-3,step/max(float(np.sqrt(np.mean(gradient**2))),1e-20))
        u=l.admissible(u-rate*gradient)
        l.save(f'update{iteration:02d}',u)
        updates.append(dict(update=iteration,batch=list(names),plus_loss=lp,minus_loss=lm,
            perturbation=c,rate=rate,analytic_before=exact,coefficient_rms=float(np.sqrt(np.mean(u*u))),
            force=l.force_score(u)))
        write(ROOT/'training/updates.json',updates)
        e.status('update_complete',update=iteration,n6_calls=e.budget()['n6_calls'])
        if iteration%6==0:
            full_check(iteration)
    l.save('force_qv',best)
    score=l.force_score(best)
    write(ROOT/'models/force_qv/force_fit.json',score)
    result=dict(updates=len(updates),best_objective=best_total,initial_objective=baseline,
        improved_on_train=bool(best_total<baseline*.99),early_stop=stale>=2,
        elapsed_s=time.time()-e.budget()['started'],resume_execution_s=time.perf_counter()-began,force=score)
    write(ROOT/'training/result.json',result)
    return result


def worker():
    import traceback
    try:
        with threadpool_limits(4):
            e.verify_sources();e.guard(600);e.configure();e.old.base.wsl_check()
            d.train=train
            d.main()
    except e.BudgetStop as exc:
        write(ROOT/'outcome.json',dict(completed=False,stopped='budget_or_user',reason=str(exc),
            baseline_replaced=False,budget=e.budget()))
        e.status('stopped',reason=str(exc))
    except Exception:
        write(ROOT/'failure.json',dict(error=traceback.format_exc(),baseline_replaced=False,
            automatic_retries=0,budget=e.budget()))
        raise
    finally:
        d.report()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--launch',action='store_true')
    parser.add_argument('--worker',action='store_true');args=parser.parse_args()
    if args.worker:
        worker();return
    if args.launch:
        receipt=prepare()
        if time.time()>=receipt['original_deadline']-600:
            raise RuntimeError('No fresh four-hour allowance: original deadline exhausted')
        for filename in ('resume_host.json','resume_worker.json'):
            p=ROOT/'state'/filename
            if p.exists():
                value=e.read(p)
                try:
                    if abs(psutil.Process(value['pid']).create_time()-value['create_time'])<.1:
                        raise RuntimeError('Resume process already running')
                except psutil.NoSuchProcess:
                    pass
        with (ROOT/'resume_host.log').open('a') as log:
            child=subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__).resolve())],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=log,stderr=log,
                creationflags=subprocess.DETACHED_PROCESS|subprocess.CREATE_NEW_PROCESS_GROUP|subprocess.CREATE_NO_WINDOW)
        out=dict(pid=child.pid,create_time=psutil.Process(child.pid).create_time(),root=str(ROOT),
                 original_deadline=receipt['original_deadline'])
        write(ROOT/'state/resume_host.json',out);print(json.dumps(out));return
    import msvcrt
    with (ROOT/'host.lock').open('r+b') as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        with (ROOT/'resume_pipeline.log').open('a') as log:
            p=subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__).resolve()),'--worker'],
                cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW)
            write(ROOT/'state/resume_worker.json',dict(pid=p.pid,create_time=psutil.Process(p.pid).create_time()))
            try:
                code=p.wait(timeout=max(1,e.remaining()))
            except subprocess.TimeoutExpired:
                children=psutil.Process(p.pid).children(recursive=True)
                for ch in reversed(children):
                    try: ch.kill()
                    except psutil.NoSuchProcess: pass
                p.kill();p.wait();code=124
                write(ROOT/'outcome.json',dict(completed=False,stopped='hard_deadline',
                    baseline_replaced=False,budget=e.budget()))
        write(ROOT/'state/resume_host_exit.json',dict(returncode=code,at=time.time()))


if __name__=='__main__':
    main()
