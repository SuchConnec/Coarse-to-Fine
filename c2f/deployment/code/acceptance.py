from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import label_pipeline as base
from replay_audit import audit as force_audit
from io_utils import read,write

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
