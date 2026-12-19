"""Full actual FEM trajectories; no target resets or differentiable surrogate."""
from experiment import *
import learning


def folder(tag, name, end=END, teacher=False):
    return ROOT/'fem'/(tag+'_teacher' if teacher else tag)/name/f'neural_{round(end*1e6)}us'


def run(name, tag, end=END, teacher=False):
    path = folder(tag, name, end, teacher)
    learning.verify_model(tag)
    if not (path/'summary.json').exists():
        guard(300)
    ev = evaluator(name)
    if not (path/'nn_config.json').exists():
        write(path/'nn_config.json', dict(case=name,mode='neural',end_s=end,output=str(path),
            port=ev.port(),interval_count=399,variant='teacher_history' if teacher else tag,
            candidate=tag,model_root=str(learning.model_root(tag))))
    status('FEM', case=name,candidate=tag,teacher=teacher,end_us=round(end*1e6),n6_calls=budget()['n6_calls'])
    value = ev.fem(name,end,variant=tag+'_teacher' if teacher else tag,required=False)
    if teacher:
        value.update(autonomous_gp=False,deployable=False,diagnostic_only=True,reference_used_to_build_force_table=True)
        write(path/'summary.json',value)
    if not all(value['checks'][k] for k in ('finite','penetration','reduced_residual','face_scope','mass')):
        raise ValueError('Unchanged numerical safety gate failed: '+str(path))
    return value


def baseline_folder(name, teacher=False):
    if name in NEW:
        return folder('zero',name,teacher=teacher)
    return SOURCE/'fem'/('teacher_history' if teacher else 'candidate')/name/'neural_2394us'


def case_loss(name, path):
    actual = load(path/'trajectory.npz')
    ref = load(physical_dir(name,120)/'trajectory.npz')
    meta = read(physical_dir(name,120)/'metrics.json')
    onset, sep = meta['contact_start_s'], meta['separation_s']
    centers = onset+np.array([.25,.5,.75])*(sep-onset)
    times = np.unique(np.concatenate([c+np.arange(0,h+1,6)*1e-6 for c in centers for h in (24,48,96)]))
    free = actual['times'][(actual['times']>sep)&(actual['times']<=END+1e-12)]
    if len(free)<2 or actual['times'][-1]<END-2.1e-6:
        raise ValueError('Full horizon required')
    values = {}
    interp = old.base.r74.interp
    for label,t in [('windows',times),('free',free),('terminal',actual['times'][-1:])]:
        for key,scale in [('d',Q_SCALE),('v',V_SCALE)]:
            e=interp(actual['times'],actual[key],t)-interp(ref['times'],ref[key],t)
            values[label+'_'+key]=float(np.mean(np.sum(e*e,axis=-1))/scale**2)
    loss=.5*(values['windows_d']+values['windows_v'])+.4*(values['free_d']+values['free_v'])+.1*(values['terminal_d']+values['terminal_v'])
    return dict(case=name,loss=loss,components=values,full_autonomous=True,target_resets=0)


def parity():
    run('T010','zero',.000240)
    a=load(folder('zero','T010',.000240)/'trajectory.npz')
    b=load(baseline_folder('T010')/'trajectory.npz')
    e=old.base.errors(a,b,a['times'])
    passed=e['q_rms_mm']<=1e-7 and e['v_rms_m_s']<=1e-6
    write(ROOT/'tests/zero_FEM_parity.json',dict(passed=passed,error=e))
    if not passed:
        raise ValueError('Identity adapter failed frozen FEM parity')


def gap(a, b):
    a,b=load(a/'trajectory.npz'),load(b/'trajectory.npz')
    values={}
    for key,scale in [('d',1e3),('v',1.)]:
        e=a[key]-old.base.r74.interp(b['times'],b[key],a['times'])
        values[key]=float(np.sqrt(np.mean(np.sum(e*e,axis=-1)))*scale)
    return dict(q_gap_mm=values['d'],v_gap_m_s=values['v'])


def paired(tag):
    rows={}
    for name in ('E015','E005'):
        learning.table(tag,name)
        auto=run(name,tag)
        teacher=run(name,tag,teacher=True)
        pa=read(baseline_folder(name)/'summary.json')
        pt=read(baseline_folder(name,True)/'summary.json')
        rows[name]=dict(autonomous=auto,teacher=teacher,parent_autonomous=pa,parent_teacher=pt,
            current_gap=gap(folder(tag,name),folder(tag,name,teacher=True)),
            parent_gap=gap(baseline_folder(name),baseline_folder(name,True)))
        write(ROOT/'comparisons'/(tag+'_'+name+'.json'),rows[name])
    result=paired_gate(rows)
    write(ROOT/'development_gates.json',dict(candidate=tag,**result,comparisons=rows))
    return result


def paired_gate(rows):
    a,b=rows['E015'],rows['E005']
    changes={n:dict(q_reduction=1-r['autonomous']['error']['q_rms_mm']/r['parent_autonomous']['error']['q_rms_mm'],
        v_reduction=1-r['autonomous']['error']['v_rms_m_s']/r['parent_autonomous']['error']['v_rms_m_s'],
        gap_reduction=1-r['current_gap']['v_gap_m_s']/r['parent_gap']['v_gap_m_s']) for n,r in rows.items()}
    checks=dict(original_autonomous=all(r['autonomous']['passed'] for r in rows.values()),
        teacher_preserved=all(r['teacher']['error'][k]<=1.25*r['parent_teacher']['error'][k]
            for r in rows.values() for k in ('q_rms_mm','v_rms_m_s')),
        velocity_improvement=changes['E015']['v_reduction']>=.1,
        gap_improvement=changes['E015']['gap_reduction']>=.2,
        q12_preserved=all(a['autonomous']['error'][k]<=a['parent_autonomous']['error'][k]
            for k in ('q_rms_mm','last_q_rms_mm')),
        qv4_preserved=all(b['autonomous']['error'][k]<=1.1*b['parent_autonomous']['error'][k]
            for k in ('q_rms_mm','v_rms_m_s','last_q_rms_mm')))
    return dict(eligible=bool(all(checks.values())),checks=checks,changes=changes)
