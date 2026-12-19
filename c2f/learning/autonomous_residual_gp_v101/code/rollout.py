"""Actual autonomous FEM dynamics, without intermediate target resets."""
from experiment import *
import learning


def folder(tag,name,end=END,teacher=False):
    return ROOT/'fem'/(tag+'_teacher' if teacher else tag)/name/f'neural_{round(end*1e6)}us'


def run(name,tag,end=END,teacher=False):
    guard(300)
    learning.verify_model(tag)
    path = folder(tag,name,end,teacher)
    ev = evaluator(name)
    if not (path/'nn_config.json').exists():
        write(path/'nn_config.json',dict(case=name,mode='neural',end_s=end,output=str(path),
            port=ev.port(),interval_count=399,variant='teacher_history' if teacher else tag,
            candidate=tag,model_root=str(ROOT/'models'/tag)))
    status('FEM',case=name,candidate=tag,end_us=round(end*1e6),teacher=teacher,n6_calls=budget()['n6_calls'])
    r = ev.fem(name,end,variant=tag+'_teacher' if teacher else tag,required=False)
    if teacher:
        r.update(autonomous_gp=False,deployable=False,diagnostic_only=True,reference_used_to_build_force_table=True)
        write(path/'summary.json',r)
    if not all(r['checks'][k] for k in ('finite','penetration','reduced_residual','face_scope','mass')):
        raise RuntimeError('Physical safety gate failed: '+str(path))
    return r


def baseline_folder(name):
    p = SOURCE/'fem/candidate'/name/'neural_2394us'
    return p if (p/'summary.json').exists() else folder('zero',name)


def ensure_baseline():
    # The two speed TRAIN scenes have reference data but no saved v93 autonomous run.
    for name in DYNAMIC_TRAIN:
        p = baseline_folder(name)
        if not (p/'summary.json').exists():
            run(name,'zero')
    return {n:baseline_folder(n) for n in DYNAMIC_TRAIN}


def parity():
    run('T010','zero',.000240)
    a = load(folder('zero','T010',.000240)/'trajectory.npz')
    b = load(baseline_folder('T010')/'trajectory.npz')
    e = old.base.errors(a,b,a['times'])
    passed = e['q_rms_mm']<=1e-7 and e['v_rms_m_s']<=1e-6
    write(ROOT/'tests/zero_FEM_parity.json',dict(passed=passed,error=e))
    if not passed:
        raise ValueError('Zero residual failed frozen v93 FEM parity')


def case_loss(name,path):
    actual = load(path/'trajectory.npz')
    ref = load(physical_dir(name,120)/'trajectory.npz')
    meta = read(physical_dir(name,120)/'metrics.json')
    onset,sep = meta['contact_start_s'],meta['separation_s']
    centers = onset+np.array([.25,.5,.75])*(sep-onset)
    # Windows choose scoring samples only: native integration always starts at t=0.
    times = np.unique(np.concatenate([c+np.arange(0,h+1,6)*1e-6 for c in centers for h in (24,48,96)]))
    free = actual['times'][(actual['times']>sep)&(actual['times']<=END+1e-12)]
    if len(free)<2 or actual['times'][-1]<END-2.1e-6:
        raise ValueError('Full autonomous/free-motion horizon is required')
    values = {}
    interp = old.base.r74.interp
    for label,t in [('windows',times),('free',free),('terminal',actual['times'][-1:])]:
        for key,scale in [('d',Q_SCALE),('v',V_SCALE)]:
            e = interp(actual['times'],actual[key],t)-interp(ref['times'],ref[key],t)
            values[label+'_'+key] = float(np.mean(np.sum(e*e,axis=-1))/scale**2)
    loss = .5*(values['windows_d']+values['windows_v'])
    loss += .4*(values['free_d']+values['free_v'])+.1*(values['terminal_d']+values['terminal_v'])
    return dict(case=name,loss=loss,components=values,full_autonomous=True,target_resets=0)


def objective(tag,names,baseline=False):
    rows = []
    for name in names:
        if name not in DYNAMIC_TRAIN:
            raise ValueError('DEV/TEST data cannot enter dynamic fitting')
        if baseline:
            path = baseline_folder(name)
        else:
            run(name,tag)
            path = folder(tag,name)
        rows.append(case_loss(name,path))
    return float(np.mean([r['loss'] for r in rows])),rows
