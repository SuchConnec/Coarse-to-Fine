"""Two fixed difference-noise candidates; TRAIN selection before locked DEV."""
from experiment import *
import traceback
import subprocess
import joblib
from threadpoolctl import threadpool_limits
import learning
import rollout


def report():
    b=budget()
    trials=read(ROOT/'trials.json') if (ROOT/'trials.json').exists() else []
    lines=['# v106 Anchored Finite-Difference GP', '',
        'v93 remains frozen. Only four already accepted physical perturbation trajectories are reused.',
        'Finite-difference supervision is not an oracle for arbitrary off-trajectory states.',
        f"Elapsed: {time.time()-b['started']:.1f} s / {WALL_S} s. Candidate fits: {b['fits']}/{MAX_FITS}. n6 calls: {b['n6_calls']}/{MAX_N6}.", '',
        '| Candidate | Difference variance | Max force error | TRAIN objective | Worst ratio | Eligible |',
        '|---|---:|---:|---:|---:|---|']
    for r in trials:
        lines.append(f"| {r['candidate']} | {r['difference_noise']:.3g} | {100*r['max_train_force_relative_l2']:.5g}% | {r.get('objective')} | {r.get('worst_ratio')} | {r['eligible']} |")
    for tag,_ in CANDIDATES:
        p=learning.model_root(tag)/'circle/fit.json'
        if p.exists():
            f=read(p)
            lines += ['',f"{tag}: fit {f['fit_s']:.2f} s; fit and diagnostics {f['total_s']:.2f} s; nominal maximum force relative L2 {f['nominal_max_relative_l2']:.7g}.",
                'Held-out perturbation family (nominal parent remains in original TRAIN):',
                '```json',json.dumps(f['held_out_perturbation_parent'],indent=2),'```']
    lines += ['', '| Case | Model | q RMS mm | v RMS m/s | Final q mm | Original gate |',
        '|---|---|---:|---:|---:|---|']
    for p in sorted((ROOT/'fem').glob('*/*/neural_2394us/summary.json')):
        r=read(p);e=r['error']
        lines.append(f"| {r['case']} | {r['variant']} | {e['q_rms_mm']:.7g} | {e['v_rms_m_s']:.7g} | {e['last_q_rms_mm']:.7g} | {r['passed']} |")
    for filename in ('training/conditioning.json','selection.json','development_gates.json','outcome.json','failure.json'):
        if (ROOT/filename).exists():
            value=read(ROOT/filename)
            if filename=='development_gates.json':value={k:v for k,v in value.items() if k!='comparisons'}
            lines += ['',filename+':','```json',json.dumps(value,indent=2),'```']
    lines += ['', 'Anchors are soft zero residual observations, not exact invariance.',
        '3/7/11/15 mm are previously reported regressions, not blind tests.',
        'No broad shape or multiple-collision generalization is claimed.',
        'Runtime includes transport and diagnostics; conditioning and online query timing are reported separately.']
    (ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def finish(reason,**kwargs):
    verify_sources()
    write(ROOT/'outcome.json',dict(completed=True,reason=reason,baseline_replaced=False,
        elapsed_s=time.time()-budget()['started'],budget=budget(),**kwargs))
    report();status('complete',reason=reason,**kwargs)


def baseline_force():
    path=ROOT/'training/baseline_force.json'
    if path.exists():return read(path)
    base=joblib.load(SOURCE/'models/circle/model.joblib')
    x=np.load(MATRICES/'training/x.npy',mmap_mode='r')
    y=np.load(MATRICES/'training/y.npy',mmap_mode='r')
    pred=base.predict(x,np.zeros((1,1)),np.zeros(len(x),dtype=int))
    per=learning.per_trajectory(pred,y,read(MATRICES/'training/data.json')['lineage'],'nominal')
    for name in NEW:
        _,x,y=learning.inputs(name)
        pred=base.predict(x,np.zeros((1,1)),np.zeros(len(x),dtype=int))
        per+=learning.per_trajectory(pred,y,[dict(case=name,body=b,rows=399) for b in (0,1)],'real_perturbation')
    result=dict(per_body_trajectory=per,penalty=float(np.mean([(r['relative_l2']/.01)**2 for r in per])))
    write(path,result)
    return result


def main():
    verify_sources()
    if not read(ROOT/'tests/preflight.json')['passed']:raise ValueError('Preflight failed')
    check=subprocess.run(['wsl.exe','-d','Ubuntu','--','/bin/true'],capture_output=True,timeout=45)
    if check.returncode:raise RuntimeError('WSL failed: '+repr(check.stdout+check.stderr))
    status('prepare_anchored_conditioning')
    learning.prepare()
    fits={}
    for tag,noise in CANDIDATES:
        fits[tag]=learning.fit(tag,noise)
        report()
    if not any(r['passed'] for r in fits.values()):
        write(ROOT/'trials.json',[dict(candidate=t,difference_noise=n,eligible=False,
            max_train_force_relative_l2=fits[t]['max_train_force_relative_l2'],stop='force_or_anchor_guard') for t,n in CANDIDATES])
        finish('Both candidates failed force/anchor guards; no FEM launched',improved_candidate=False)
        return
    learning.deployment('zero')
    if not (ROOT/'tests/zero_FEM_parity.json').exists():rollout.parity()
    if not read(ROOT/'tests/zero_FEM_parity.json')['passed']:raise ValueError('Frozen FEM parity failed')
    for name in NEW:rollout.run(name,'zero')
    baseline={n:rollout.case_loss(n,rollout.baseline_folder(n)) for n in DYNAMIC_TRAIN}
    j0=1+.01*baseline_force()['penalty']
    write(ROOT/'training/baseline_objective.json',dict(rows=baseline,objective=j0))
    trials=[]
    for tag,noise in CANDIDATES:
        fit=fits[tag]
        trial=dict(candidate=tag,difference_noise=noise,eligible=False,
            max_train_force_relative_l2=fit['max_train_force_relative_l2'],fit_s=fit['fit_s'])
        if fit['passed']:
            learning.deployment(tag)
            rows=[]
            for name in DYNAMIC_TRAIN:
                result=rollout.run(name,tag)
                loss=rollout.case_loss(name,rollout.folder(tag,name))
                loss.update(ratio=loss['loss']/baseline[name]['loss'],original_gate=result['passed'])
                rows.append(loss)
                write(ROOT/'training'/(tag+'_partial.json'),dict(rows=rows))
            objective=float(np.mean([r['ratio'] for r in rows]))+.01*fit['force_penalty']
            worst=max(r['ratio'] for r in rows)
            trial.update(objective=objective,worst_ratio=worst,rows=rows,
                eligible=bool(objective<=.99*j0 and worst<=1.1 and all(r['original_gate'] for r in rows)))
        trials.append(trial);write(ROOT/'trials.json',trials);report()
    eligible=[r for r in trials if r['eligible']]
    selected=min(eligible,key=lambda r:r['objective'])['candidate'] if eligible else None
    write(ROOT/'selection.json',dict(selected=selected,selected_on=list(DYNAMIC_TRAIN),
        dev_used_for_selection=False,test_used_for_selection=False,locked_before_DEV=True))
    if selected is None:
        finish('Neither anchored candidate improved TRAIN dynamics under unchanged guards',improved_candidate=False)
        return
    result=rollout.paired(selected);report()
    if not result['eligible']:
        finish('Selected candidate failed unchanged paired DEV; no alternate DEV search',improved_candidate=False)
        return
    rows=[]
    for name in old.ANCHORS+old.TEST:
        value=rollout.run(name,selected)
        rows.append(dict(case=name,error=value['error'],passed=value['passed']))
        write(ROOT/'regression_gates.json',dict(complete=False,cases=rows))
        if not value['passed']:
            finish('Original regression gate failed: '+name,improved_candidate=False)
            return
    write(ROOT/'regression_gates.json',dict(complete=True,passed=True,cases=rows))
    finish('Paired DEV and regressions passed; candidate retained, fresh combinations not started',
        improved_candidate=True,selected=selected,independent_tests_started=False)


if __name__=='__main__':
    try:
        with threadpool_limits(4):main()
    except BudgetStop as exc:
        write(ROOT/'outcome.json',dict(completed=False,reason=str(exc),stopped='budget_or_user',baseline_replaced=False))
        report();status('budget_stop',reason=str(exc))
    except Exception:
        write(ROOT/'failure.json',dict(error=traceback.format_exc(),automatic_retries=0,baseline_replaced=False))
        report();status('failed');raise
