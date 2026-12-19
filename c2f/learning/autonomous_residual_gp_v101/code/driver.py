"""One bounded optimization, predeclared DEV gates, then conditional fresh tests."""
from experiment import *
import traceback
from threadpoolctl import threadpool_limits
import learning
import rollout


def train():
    start = time.perf_counter()
    rng = np.random.default_rng(1012026)
    u = np.zeros((M,OUTPUTS))
    base_loss,base_rows = rollout.objective('zero',DYNAMIC_TRAIN,baseline=True)
    best,best_total = u.copy(),base_loss+learning.analytic(u)[0]
    checks,updates = [],[]
    stale = 0
    write(ROOT/'training/baseline_loss.json',dict(loss=base_loss,cases=base_rows))
    # Two TRAIN scenes per SPSA pair: four actual n6 integrations per update.
    batches = [('T002','T006'),('E010','T010'),('T014','E020'),
               ('L1_CC_train_00','L1_CC_train_01')]
    for iteration in range(1,MAX_UPDATES+1):
        guard(600)
        b = budget()
        if b['updates']>=MAX_UPDATES:
            raise BudgetStop('24 update attempts exhausted')
        b['updates']+=1
        write(ROOT/'state/budget.json',b)
        names = batches[(iteration-1)%4]
        direction = rng.choice([-1.,1.],size=u.shape)
        c = 2e-4/(iteration**.101)
        # Shrink the symmetric probe radius, not either side separately.
        for _ in range(12):
            if learning.force_score(u+c*direction)['passed'] and learning.force_score(u-c*direction)['passed']:
                break
            c *= .5
        else:
            raise RuntimeError('No admissible symmetric TRAIN force probe')
        plus,minus = f'iter{iteration:02d}_plus',f'iter{iteration:02d}_minus'
        learning.save(plus,u+c*direction)
        learning.save(minus,u-c*direction)
        lp,_ = rollout.objective(plus,names)
        lm,_ = rollout.objective(minus,names)
        dynamic_gradient = (lp-lm)/(2*c)*direction
        exact_loss,exact_gradient = learning.analytic(u)
        gradient = dynamic_gradient+exact_gradient
        # Conservative coordinate-RMS trust step; the full 16 x 98 output field moves.
        step_rms = 1e-4/(1.+iteration/6.)**.602
        rate = min(1e-3,step_rms/max(float(np.sqrt(np.mean(gradient**2))),1e-20))
        u = learning.admissible(u-rate*gradient)
        tag = f'update{iteration:02d}'
        learning.save(tag,u)
        updates.append(dict(update=iteration,batch=list(names),plus_loss=lp,minus_loss=lm,
            perturbation=c,rate=rate,analytic_before=exact_loss,
            coefficient_rms=float(np.sqrt(np.mean(u*u))),force=learning.force_score(u)))
        write(ROOT/'training/updates.json',updates)
        status('update_complete',update=iteration,n6_calls=budget()['n6_calls'])
        if iteration%6==0:
            dynamic,rows = rollout.objective(tag,DYNAMIC_TRAIN)
            total = dynamic+learning.analytic(u)[0]
            accepted = total < best_total*.99
            if accepted:
                best,best_total,stale = u.copy(),total,0
            else:
                stale+=1
            checks.append(dict(update=iteration,candidate=tag,dynamic=dynamic,total=total,
                accepted=accepted,cases=rows,force=learning.force_score(u),consecutive_no_improvement=stale))
            write(ROOT/'training/checkpoints.json',checks)
            status('full_TRAIN_check',update=iteration,accepted=accepted,no_improvement=stale,total=total)
            if stale>=2:
                break
            # Resume from the best TRAIN checkpoint, never from DEV feedback.
            u = best.copy()
    learning.save('force_qv',best)
    score = learning.force_score(best)
    write(ROOT/'models/force_qv/force_fit.json',score)
    result = dict(updates=len(updates),best_objective=best_total,initial_objective=base_loss,
        improved_on_train=bool(best_total<base_loss*.99),early_stop=stale>=2,
        elapsed_s=time.perf_counter()-start,force=score)
    write(ROOT/'training/result.json',result)
    return result


def paired_validation():
    comparison = module('v101_original_gates',PHASE/'code/driver.py')
    rows = {}
    for tag in TAGS:
        if not learning.force_score(load(ROOT/'models'/tag/'coefficients.npz')['U'])['passed']:
            raise RuntimeError('Unchanged TRAIN force gate failed: '+tag)
        current = {}
        for name in old.DEV:
            learning.table(tag,name)
            rollout.run(name,tag,.000240)
            auto = rollout.run(name,tag)
            rollout.run(name,tag,.000240,teacher=True)
            teacher = rollout.run(name,tag,teacher=True)
            current[name] = comparison.compare(tag,name,auto,teacher)
        rows[tag] = comparison.improvement(current)
        write(ROOT/'development_gates.json',rows)
    return rows


def regressions(tag):
    rows = []
    for name in old.ANCHORS+old.ECC_TRAIN+old.TEST:
        result = rollout.run(name,tag)
        prior = read(rollout.baseline_folder(name)/'summary.json')
        ratio = {k:result['error'][k]/prior['error'][k]
                 for k in ('q_rms_mm','v_rms_m_s','last_q_rms_mm')}
        passed = result['passed'] and all(v<=1.1 for v in ratio.values())
        rows.append(dict(case=name,ratios=ratio,passed=bool(passed),error=result['error']))
        write(ROOT/'regression_gates.json',dict(complete=False,cases=rows))
        if not passed:
            return False
    write(ROOT/'regression_gates.json',dict(complete=True,passed=True,cases=rows))
    return True


def report():
    rows = []
    for p in sorted((ROOT/'fem').glob('*/*/neural_2394us/summary.json')):
        if p.parents[2].name not in ('force_only','force_qv','force_only_teacher','force_qv_teacher','zero'):
            continue
        r = read(p)
        rows.append(r)
    write(ROOT/'closed_loop_results.json',rows)
    lines = ['# v101 Full-output residual GP with actual autonomous FEM training','',
        'Frozen baseline: '+str(FROZEN),
        'Baseline selection is never overwritten. All paths and numerical gates remain auditable.',
        'Three arms: reused v93; force-only residual; force + autonomous-dynamics residual.',
        '16 inducing histories, 98 output components, 1568 coefficients. No output POD truncation.',
        'No target-state resets; no off-state oracle force relabeling; no contact-law change.',
        '', '| Case | Arm | q RMS mm | v RMS m/s | Last q mm | Original gate |',
        '|---|---|---:|---:|---:|---|']
    for n in old.DEV:
        r = read(SOURCE/'fem/candidate'/n/'neural_2394us/summary.json');e=r['error']
        lines.append(f"| {n} | v93 reused | {e['q_rms_mm']:.6g} | {e['v_rms_m_s']:.6g} | {e['last_q_rms_mm']:.6g} | {r['passed']} |")
    for r in rows:
        e = r['error']
        lines.append(f"| {r['case']} | {r['variant']} | {e['q_rms_mm']:.6g} | {e['v_rms_m_s']:.6g} | {e['last_q_rms_mm']:.6g} | {r['passed']} |")
    for f in ('training/result.json','development_gates.json','outcome.json','failure.json','state/budget.json'):
        p = ROOT/f
        if p.exists():
            val = read(p)
            if f=='state/budget.json':
                val = {k:v for k,v in val.items() if k!='calls'}
            lines += ['',f'## {f}','```json',json.dumps(val,indent=2),'```']
    lines += ['', 'Fresh tests, only after all earlier gates: 5/9/13 mm x 72/88 m/s.',
        'Old held-out offsets have already been inspected; they are regressions, not fresh blind evidence.',
        'The global four-hour and 200-n6 limits include validation and conditional fresh-data generation.',
        'A budget stop is incomplete evidence, not an accuracy pass or failure.',
        'Results directory: '+str(ROOT), 'Fresh data directory: '+str(FRESH)]
    (ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    began = time.time()
    verify_sources()
    guard(600)
    configure()
    old.base.wsl_check()
    learning.save('zero',np.zeros((M,OUTPUTS)))
    status('zero_residual_FEM_parity')
    rollout.parity()
    folders = rollout.ensure_baseline()
    status('inducing_histories_and_force_algebra')
    learning.initialize(folders)
    module('v101_runtime_checks',ROOT/'code/checks.py').runtime()
    train_result = train()
    verify_sources()
    gates = paired_validation()
    eligible = gates['force_qv']['eligible'] and train_result['force']['passed']
    outcome = dict(completed=True,baseline_replaced=False,development_passed=bool(eligible),
        generalization_started=False,elapsed_s=time.time()-began)
    if eligible:
        if regressions('force_qv'):
            verify_sources()
            write(ROOT/'selected_candidate.json',dict(tag='force_qv',
                checkpoint_sha=sha(ROOT/'models/force_qv/coefficients.npz'),
                selection='TRAIN checkpoint and unchanged DEV/regression gates only',
                frozen_before_fresh_test=True))
            status('fresh_test_stage')
            import fresh_tests
            outcome['generalization_started']=True
            outcome['fresh_tests']=fresh_tests.run('force_qv')
        else:
            outcome['reason']='Regression gate failed; fresh tests not generated'
    else:
        outcome['reason']='Unchanged paired DEV gate failed; no fresh-data expansion or further tuning'
    outcome['elapsed_s']=time.time()-began
    write(ROOT/'outcome.json',outcome)
    status('complete',**outcome)


if __name__=='__main__':
    try:
        with threadpool_limits(4):
            main()
    except BudgetStop as exc:
        write(ROOT/'outcome.json',dict(completed=False,stopped='budget_or_user',reason=str(exc),
              baseline_replaced=False,budget=budget()))
        status('stopped',reason=str(exc))
    except Exception:
        write(ROOT/'failure.json',dict(error=traceback.format_exc(),baseline_replaced=False,
              automatic_retries=0,budget=budget()))
        status('failed',reason=traceback.format_exc())
        raise
    finally:
        report()
