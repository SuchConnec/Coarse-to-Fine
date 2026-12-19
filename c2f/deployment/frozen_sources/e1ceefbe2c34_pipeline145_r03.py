"""Bounded full-time coverage observer and the existing 6 us true-force replay pipeline."""
from pathlib import Path
import argparse,csv,importlib.util,json,msvcrt,os,shlex,shutil,subprocess,sys,time,traceback
import numpy as np
import psutil
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT.parents[1]
DATA=BASE/'v016_dataset/contact_coverage_replay_v145'
ENGINE=ROOT/'build/engine_coverage_v145'
sys.path.insert(0,str(BASE/'v016_learning/shape_family_gp_v84/code'))
import pipeline as base
sys.path.insert(0,str(ROOT/'code'))
from mesh_adapter144 import sha,validate
from replay_audit import audit as force_audit

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    def scalar(x):
        if isinstance(x,np.generic):return x.item()
        raise TypeError(type(x).__name__)
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False,default=scalar),encoding='utf-8');os.replace(tmp,p)
def linux(p):
    s=str(p).replace('\\','/');return '/mnt/'+s[0].lower()+s[2:]
def status(stage,**kw):
    write(ROOT/'state/status_r03.json',dict(stage=stage,at=time.time(),pid=os.getpid(),**kw));print(stage,kw,flush=True)
def verify(mapping):
    for p,h in mapping.items():
        if sha(p)!=h:raise RuntimeError('Changed immutable input: '+p)
def alive(p):
    try:
        x=read(p);return abs(psutil.Process(x['pid']).create_time()-x['create_time'])<.1
    except (OSError,KeyError,psutil.Error):return False
def guard():
    if (ROOT/'STOP_REQUESTED').exists():raise RuntimeError('User stop requested')
    if time.time()>read(ROOT/'state/budget_r03.json')['deadline']:raise RuntimeError('Six-hour budget exhausted')
def run_wsl(script,logpath,seconds):
    guard();seconds=min(seconds,int(read(ROOT/'state/budget_r03.json')['deadline']-time.time()-15))
    if seconds<=0:raise RuntimeError('No remaining execution time')
    with Path(logpath).open('a',encoding='utf-8') as log:
        p=subprocess.Popen(['wsl.exe','-d','Ubuntu','--','timeout','-k','10s',str(seconds)+'s','bash',linux(script)],
            stdin=subprocess.DEVNULL,stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW)
        write(ROOT/'state/child_r03.json',dict(pid=p.pid,create_time=psutil.Process(p.pid).create_time(),script=str(script)))
        while p.poll() is None:
            write(ROOT/'state/heartbeat_r03.json',dict(time=time.time(),host_pid=os.getpid(),child_pid=p.pid,stage=read(ROOT/'state/status_r03.json')['stage']))
            try:p.wait(timeout=15)
            except subprocess.TimeoutExpired:pass
    if p.returncode:raise RuntimeError(f'WSL stage exit {p.returncode}: {logpath}')

def run_solver(folder,engine,names,budget=1200):
    folder=Path(folder);engine=Path(engine)
    manifest=dict(engine=str(engine),engine_sha=sha(engine),inputs={n:sha(folder/n) for n in names})
    if (folder/'run_complete.json').exists():
        r=read(folder/'run_complete.json')
        if r['manifest']!=manifest:raise RuntimeError('Completed run binding mismatch')
        return r
    if (folder/'started.json').exists():raise RuntimeError('Interrupted or failed solver call needs explicit review')
    guard();plan=read(ROOT/'protocol_r03.json');counts=read(ROOT/'state/budget_r03.json')
    n=120 if folder.name=='n120' else 6
    key='fine_calls' if n==120 else 'n6_calls';limit=plan['max_fine_calls'] if n==120 else plan['max_n6_calls']
    if counts[key]>=limit:raise RuntimeError('Solver count budget reached')
    counts[key]+=1;counts['calls'].append(dict(folder=str(folder),engine=str(engine),started=time.time(),n=n));write(ROOT/'state/budget_r03.json',counts)
    verify(plan['immutable'])
    if 'otto_gpts.dat' in names:validate(folder/'CONTACT_0000.rad',folder/'otto_gpts.dat',True)
    rad=linux(BASE/'Fortran/OpenRadioss')
    script=f'''#!/bin/bash
set -euo pipefail
cd '{linux(folder)}'
export OMP_NUM_THREADS=1
export LD_LIBRARY_PATH='{rad}/exec'
export RAD_CFG_PATH='{rad}/hm_cfg_files'
timeout -k 5s 180s '{rad}/starter/cbuild_starter_linux64_gf/starter_linux64_gf' -i CONTACT_0000.rad -np 1 > starter.log 2>&1
t0=$(date +%s%N)
set +e
timeout -k 10s {budget}s '{linux(engine)}' -i CONTACT_0001.rad > engine.log 2>&1
rc=$?
set -e
t1=$(date +%s%N)
printf '%s %s %s\\n' "$t0" "$t1" "$rc" > engine_runtime_ns.txt
exit "$rc"
'''
    runner=folder/'run.sh';runner.write_text(script,encoding='ascii',newline='\n')
    write(folder/'started.json',dict(manifest=manifest,at=time.time()))
    begin=time.perf_counter();run_wsl(runner,folder/'wrapper.log',budget+200)
    a,b,rc=map(int,(folder/'engine_runtime_ns.txt').read_text().split())
    if rc or 'NORMAL TERMINATION' not in (folder/'engine.log').read_text(errors='replace'):raise RuntimeError('Incomplete FEM')
    result=dict(manifest=manifest,wrapper_s=time.perf_counter()-begin,engine_wall_with_diagnostics_s=(b-a)/1e9,
        normal_termination=True,pure_compute=False,observer_included='coverage_boundary.dat' in names)
    write(folder/'run_complete.json',result);return result

def load_csv(p):
    a=np.atleast_1d(np.genfromtxt(p,delimiter=',',names=True))
    if len(a)<2 or any(not np.isfinite(a[n]).all() for n in a.dtype.names):raise RuntimeError('Incomplete/nonfinite '+str(p))
    return a

def apply_coverage_policy(result):
    import copy
    result=copy.deepcopy(result)
    result['strict_passed']=all(result['checks'].values())
    mandatory=('every_cycle','same_time')
    result['mandatory_checks']={k:result['checks'][k] for k in mandatory}
    result['warning_checks']={k:v for k,v in result['checks'].items() if k not in mandatory}
    result['passed']=all(result['mandatory_checks'].values())
    result['warning_present']=not all(result['warning_checks'].values())
    result['acceptance_protocol']='v145-r03-coverage-advisory'
    result['user_authorized_coverage_advisory']=True
    return result

def coverage_gate(folder):
    h=load_csv(folder/'coverage_history.csv');c=load_csv(folder/'otto_gpts_history.csv')
    indices=('endpoint_missed','interior_missed','vertex_missed')
    checks=dict(every_cycle=len(h)==len(c) and np.array_equal(h['cycle'],c['cycle']),
        same_time=len(h)==len(c) and np.max(np.abs(h['time_s']-c['time_s']))<1e-13,
        no_endpoint_misses=int(np.sum(h['endpoint_missed']))==0,
        no_interior_misses=int(np.sum(h['interior_missed']))==0,
        no_vertex_misses=int(np.sum(h['vertex_missed']))==0)
    result=dict(passed=all(checks.values()),checks=checks,frames=len(h),start_s=float(h['time_s'][0]),end_s=float(h['time_s'][-1]),
        gauss_points_each_step=int(h['gauss_total'][0]),miss_counts={k:int(h[k].sum()) for k in indices},
        max_missed_fe_depth_m=float(h['max_missed_fe_depth_m'].max()),
        near_boundary_events=int(h['near_boundary'].sum()),active_outside_fe_events=int(h['active_outside_fe'].sum()),
        tolerance_m=1e-6,scope='Every integrated time; complete slave FE perimeter Gauss points plus vertices',
        spatial_continuum_proof=False,interstep_continuum_proof=False)
    result=apply_coverage_policy(result)
    write(folder/'coverage_gate_r03.json',result)
    return result

def noninterference(job):
    folder=Path(job['folder']);source=Path(job['source'])
    if sha(source/'otto_gpts_history.csv')!=job['history_sha256']:raise RuntimeError('Source history changed')
    a=load_csv(folder/'otto_gpts_history.csv');b=load_csv(source/'otto_gpts_history.csv')
    fields=('time_s','dt_s','active','potential_j','penetration_m','fx_slave_n','fy_slave_n','projection_count','global_search_count')
    if len(a)!=len(b):raise RuntimeError('Observer changed cycle count')
    dif={k:float(np.max(np.abs(a[k]-b[k]))) for k in fields}
    good=dif['time_s']<1e-12 and dif['dt_s']<1e-12 and dif['active']==0 and dif['potential_j']<1e-5 and dif['penetration_m']<1e-9
    good=good and max(dif['fx_slave_n'],dif['fy_slave_n'])<1e-3 and dif['projection_count']==0 and dif['global_search_count']==0
    r=dict(passed=bool(good),maximum_absolute_differences=dif,source=str(source),force_kernel_identical=True)
    write(folder/'observer_noninterference.json',r)
    if not good:raise RuntimeError('Read-only observer noninterference check failed')

def physics(job):
    case,n=job['case'],job['n'];folder=Path(job['folder'])
    if (folder/'metrics_r03.json').exists():
        v=read(folder/'metrics_r03.json')
        if not v['passed']:raise RuntimeError('Recorded failed physical gate')
        return v
    original=folder/'metrics.json'
    if original.exists():
        status('reassess_existing_metrics',case=case,n=n)
        # Verify the completed solver receipt; this returns without rerunning FEM.
        run_solver(folder,ENGINE,base.INPUTS,budget=7200 if n==120 else 900)
        v=read(original)
        v['coverage']=coverage_gate(folder)
        v['checks']['coverage']=v['coverage']['passed']
        v['passed']=all(v['checks'].values())
        v['acceptance_protocol']='v145-r03-coverage-advisory'
        v['reassessment_source']=dict(path=str(original),sha256=sha(original),FEM_rerun=False)
        write(folder/'metrics_r03.json',v)
        if not v['passed']:raise RuntimeError('Non-coverage physical gate remains failed: '+str(v['checks']))
        return v
    status('coverage_FEM',case=case,n=n)
    run_solver(folder,ENGINE,base.INPUTS,budget=7200 if n==120 else 900)
    noninterference(job)
    coverage=coverage_gate(folder)
    with threadpool_limits(2):base.collect(folder)
    tr=base.load_trajectory(folder);h=load_csv(folder/'otto_gpts_history.csv');mesh=load_csv(folder/'local_state_summary.csv')
    energy=base.native_energy(folder);m=tr['mass_matrix'];v=tr['v'];momentum=np.einsum('ij,tjd->td',m,v)
    scale=max(float(np.sum(np.linalg.norm(m@v[0],axis=1))),1.)
    pd=float(np.max(np.linalg.norm(momentum-momentum[0],axis=1))/scale)
    active=h[h['active']>0]
    separation=float(active['time_s'][-1]) if len(active) else None
    checks=dict(coverage=coverage['passed'],finite=all(np.isfinite(a).all() for a in tr.values()),
        nonzero_contact=len(active)>0,full_horizon=tr['times'][-1]>=.0024-2.1e-6,
        post_contact_coverage=separation is not None and tr['times'][-1]-separation>=.0005,
        penetration=float(h['penetration_m'].max())<=.005,reduced_equation=float(abs(h['residual']).max())<=1e-10,
        energy=energy['maximum_relative_drift']<=.02,mass=energy['mass_relative_variation']<=1e-12,
        momentum=pd<=.01,no_bad_mesh=mesh['focus_nonpositive_area'].max()==0 and mesh['focus_min_corner_cross'].min()>0)
    result=dict(case=case,n=n,separation_s=separation,energy=energy,momentum_drift_relative=pd,coverage=coverage,
        maximum_penetration_m=float(h['penetration_m'].max()),checks=checks,passed=all(checks.values()),
        timing=read(folder/'run_complete.json'),continuum_convergence_established=False)
    write(folder/'metrics_r03.json',result)
    if not result['passed']:raise RuntimeError('Physical/coverage gate failed: '+case+' n'+str(n)+': '+str(checks))
    return result

def mesh_advisory(folder):
    mesh=load_csv(Path(folder)/'local_state_summary.csv')
    bad=mesh['focus_min_corner_cross']<=0
    return dict(corner_concavity_warning=bool(bad.any()),
        warning_cycles=int(bad.sum()),first_warning_time_s=float(mesh['time_s'][bad][0]) if bad.any() else None,
        min_corner_cross=float(mesh['focus_min_corner_cross'].min()),
        max_nonpositive_area=int(mesh['focus_nonpositive_area'].max()),
        strict_original_no_bad_mesh=bool(mesh['focus_nonpositive_area'].max()==0 and not bad.any()),
        policy='Corrected replay only: positive total area mandatory; corner concavity retained as user-authorized advisory')

def labels_r03(case):
    folder=base.label_dir(case);dest=folder/'quality_r03.json';original=folder/'quality.json'
    if dest.exists():
        r=read(dest)
        if not r['passed']:raise RuntimeError('Recorded r03 label failure')
        return r
    if original.exists():
        r=read(original);mesh=mesh_advisory(folder/'replay')
        r['checks']['no_bad_mesh']=mesh['max_nonpositive_area']==0
        r['mesh_quality']=mesh;r['passed']=all(r['checks'].values())
        r['acceptance_protocol']='v145-r03-corner-concavity-advisory'
        r['original_assessment']=dict(path=str(original),sha256=sha(original),FEM_rerun=False)
        write(dest,r)
        if not r['passed']:raise RuntimeError('Other replay gate remains failed: '+case+str(r['checks']))
        return r
    return base.labels(case)

def replay(case,ref,end,mapping,starts,force):
    folder=base.label_dir(case)/'replay'
    base.r74.stage_inputs(folder,base.physical_dir(case,6),[n for n in base.INPUTS if n!='CONTACT_0001.rad'])
    (folder/'CONTACT_0001.rad').write_text(base.r74.deck(end-base.CAP),encoding='ascii')
    base.r74.force_table(folder/'correction_force.txt',starts,force,mapping['internal_ids'])
    markers=['force_correct_mode.on','correction_interval_mode.on','force_read_audit.on']
    for name in markers:(folder/name).touch()
    if any((folder/n).exists() for n in ('force_probe_mode.on','target_kinematics.txt','neural_force_mode.on')):
        raise RuntimeError('Target overwrite forbidden in autonomous replay')
    status('true_label_replay',case=case)
    run_solver(folder,ENGINE,base.INPUTS+['correction_force.txt']+markers,1200)
    coverage=coverage_gate(folder)
    with threadpool_limits(2):base.collect(folder)
    applied=force_audit(starts,force,mapping['internal_ids'],np.loadtxt(folder/'correction_impulse_audit.txt',ndmin=2),6e-6)
    write(folder/'force_application_audit.json',applied)
    actual=base.load_trajectory(folder);raw=base.load_trajectory(base.physical_dir(case,6));t=actual['times']
    uncorrected=base.errors(raw,ref,t);corrected=base.errors(actual,ref,t)
    sep=read(base.physical_dir(case,120)/'metrics_r03.json')['separation_s']
    post=dict(start_s=sep,raw=base.errors(raw,ref,t,t>sep),corrected=base.errors(actual,ref,t,t>sep))
    h=load_csv(folder/'otto_gpts_history.csv');mesh=load_csv(folder/'local_state_summary.csv')
    checks=dict(full_horizon=t[-1]>=end-2.1e-6,coverage=coverage['passed'],
        q=corrected['q_rms_mm']<=.5,v=corrected['v_rms_m_s']<=6.,final_q=corrected['last_q_rms_mm']<=1.,
        improves_q=corrected['q_rms_mm']<uncorrected['q_rms_mm'],improves_v=corrected['v_rms_m_s']<uncorrected['v_rms_m_s'],
        post_q=post['corrected']['q_rms_mm']<post['raw']['q_rms_mm'],post_v=post['corrected']['v_rms_m_s']<post['raw']['v_rms_m_s'],
        bounded_contact=float(h['penetration_m'].max())<=.005,residual=float(abs(h['residual']).max())<=1e-10,
        no_bad_mesh=mesh['focus_nonpositive_area'].max()==0)
    result=dict(case=case,raw_n6=uncorrected,true_label_replay=corrected,post_separation=post,
        coverage=coverage,force_application=applied,checks=checks,passed=all(checks.values()),
        target_state_overwrite=False,label_tau_s=6e-6,reference_protocol='v145-r03-fixed-n120-v142-contact-coverage-advisory',continuum_convergence_established=False)
    result['mesh_quality']=mesh_advisory(folder)
    result['acceptance_protocol']='v145-r03-corner-concavity-advisory'
    write(base.label_dir(case)/'quality_r03.json',result);base.plot_errors(case,raw,actual,ref,t,sep)
    if not result['passed']:raise RuntimeError('True-label replay failed: '+case+': '+str(checks))
    return result

def configure():
    base.ROOT=ROOT;base.DATA=DATA;base.ENGINE=ENGINE
    base.physical_dir=lambda c,n:DATA/'physical'/c/f'n{n}'
    base.label_dir=lambda c:DATA/'labels'/c
    base.r74.ROOT=ROOT;base.r74.V73.ROOT=ROOT
    base.INPUTS=['CONTACT_0000.rad','CONTACT_0001.rad','otto_gpts.dat','otto_gpts.on','mass_project.dat','mass_project.on','diagnostic_mesh.dat','coverage_boundary.dat']
    base.configure();base.r74.execute=run_solver;base.status=status;base.replay=replay

def report():
    rows=[]
    for case in ('RXS004','RXE007'):
        phys=[]
        for n in (6,120):
            p=DATA/'physical'/case/f'n{n}'/'metrics_r03.json'
            phys.append('通过' if p.exists() and read(p)['passed'] else '未通过' if p.exists() else '待完成')
        p=DATA/'labels'/case/'quality_r03.json'
        if p.exists():
            v=read(p);q=v['true_label_replay'];raw=v['raw_n6']
            replay_text=f"{'通过' if v['passed'] else '未通过'}；q {raw['q_rms_mm']:.4f}→{q['q_rms_mm']:.4f} mm，v {raw['v_rms_m_s']:.4f}→{q['v_rms_m_s']:.4f} m/s"
        else:replay_text='待完成'
        rows.append(f'|{case}|{phys[0]}|{phys[1]}|{replay_text}|')
    text='# v145-r03 全时段诊断与真实标签回放\n\n|算例|n6覆盖及物理|n120覆盖及物理|真实标签回放|\n|---|---|---|---|\n'+'\n'.join(rows)
    text+='\n\n用户授权：漏覆盖和修正回放中总面积为正的局部角点变凹改为告警；原始判定保留。通过仅指r02可继续及其余物理/回放门槛通过，不代表零漏覆盖。\n'
    text+='\n\n覆盖指每个已积分时刻的完整从侧FE边界高斯点＋顶点检查；不是连续时空的数学证明。原样本任务和冻结baseline不变；本轮没有GP训练。所有耗时包含诊断与输出。\n'
    if (ROOT/'failure_r03.json').exists():text+='\n停止原因：\n```text\n'+read(ROOT/'failure_r03.json')['error']+'\n```\n'
    (ROOT/'reports/本轮状态_r03.md').write_text(text,encoding='utf-8')

def launch(resume=False):
    if alive(ROOT/'state/host_r02.json'):raise RuntimeError('Previous revision still running')
    if alive(ROOT/'state/host.json'):raise RuntimeError('Original host is still running')
    if alive(ROOT/'state/host_r03.json'):print(json.dumps(dict(already_running=True)));return
    if (ROOT/'failure_r03.json').exists() or (ROOT/'outcome_r03.json').exists():raise RuntimeError('Inspect terminal result before new work')
    if (ROOT/'state/budget_r03.json').exists() and not resume:raise RuntimeError('Explicit --resume required after external interruption')
    startup=subprocess.STARTUPINFO();startup.dwFlags|=subprocess.STARTF_USESHOWWINDOW;startup.wShowWindow=0
    with (ROOT/'host_r03.log').open('a',encoding='utf-8') as f:
        p=subprocess.Popen([sys.executable,'-B','-u',str(__file__)],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=f,startupinfo=startup,
            creationflags=subprocess.DETACHED_PROCESS|subprocess.CREATE_NEW_PROCESS_GROUP|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
    r=dict(pid=p.pid,create_time=psutil.Process(p.pid).create_time(),root=str(ROOT));write(ROOT/'state/launch_receipt_r03.json',r);print(json.dumps(r))

def work():
    with (ROOT/'host.lock').open('a+b') as lock:
        lock.seek(0)
        if not lock.read(1):lock.write(b'0');lock.flush()
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        write(ROOT/'state/host_r03.json',dict(pid=os.getpid(),create_time=psutil.Process().create_time()))
        plan=read(ROOT/'protocol_r03.json')
        if not (ROOT/'state/budget_r03.json').exists():write(ROOT/'state/budget_r03.json',dict(started=time.time(),deadline=time.time()+plan['max_wall_s'],fine_calls=0,n6_calls=0,calls=[]))
        status('preflight_and_build');verify(plan['immutable']);verify(plan['source_bindings']);verify(plan['dependency_bindings'])
        configure();report()
        # Bind all imported project modules actually used by the existing label pipeline.
        paths={str(Path(m.__file__).resolve()) for m in list(sys.modules.values()) if getattr(m,'__file__',None) and str(m.__file__).endswith('.py') and ('Coarse-to-Fine' in str(m.__file__) or 'solid_ellipse_contact_eval' in str(m.__file__))}
        if (ROOT/'state/legacy_bindings_r03.json').exists():verify(read(ROOT/'state/legacy_bindings_r03.json'))
        else:write(ROOT/'state/legacy_bindings_r03.json',{p:sha(p) for p in paths})
        if not (ROOT/'build/build_receipt.json').exists():
            run_wsl(ROOT/'build/build.sh',ROOT/'build/build.log',900)
            if 'coverage geometry tests passed' not in (ROOT/'tests/geometry_selftest.txt').read_text():raise RuntimeError('Geometry self-test failed')
            import re
            symbols=(ROOT/'build/symbols.txt').read_text()
            for name in ('dependent_contact_step_','dependent_contact_apply_','dependent_contact_audit_'):
                if len(re.findall(r'\bT '+name+r'$',symbols,re.M))!=1:raise RuntimeError('Invalid contact ABI')
            write(ROOT/'build/build_receipt.json',dict(binaries={str(p):sha(p) for p in (ENGINE,ROOT/'build/offline_contact')},kernel_sha256=sha(ROOT/'code/nurbs_gpts_bridge.cpp')))
        verify(read(ROOT/'build/build_receipt.json')['binaries'])
        # Cheap same-trajectory observer checks come before either expensive n120 replay.
        for n in (6,120):
            for case in plan['cases']:
                physics(next(j for j in plan['jobs'] if j['case']==case and j['n']==n));report()
        for case in plan['cases']:
            status('label_pipeline',case=case)
            with threadpool_limits(2):labels_r03(case)
            report()
        verify(plan['source_bindings'])
        write(ROOT/'outcome_r03.json',dict(passed=True,cases=plan['cases'],coverage_and_truth_replay_complete=True,acceptance_protocol='v145-r03-coverage-advisory',
            strict_zero_miss_coverage_passed=all(read(DATA/'physical'/c/f'n{n}'/'coverage_gate_r03.json')['strict_passed'] for c in plan['cases'] for n in (6,120)),
            baseline_replaced=False,production_switched=False,GP_training=False,at=time.time()))
        status('completed');report()

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--launch',action='store_true');ap.add_argument('--resume',action='store_true');args=ap.parse_args()
    if args.launch:launch(args.resume)
    else:
        try:work()
        except Exception:
            write(ROOT/'failure_r03.json',dict(error=traceback.format_exc(),at=time.time(),automatic_retries=0));status('stopped_for_review');report();raise
