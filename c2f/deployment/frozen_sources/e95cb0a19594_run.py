"""Two bounded three-body truth-label replays; no learning or contact tuning."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time
import traceback
import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
HOME=Path('D:/2026Spring/Coarse-to-Fine/FEM')
PREVIOUS=HOME/'v016_learning/multibody_gp_v73'
SOURCE=HOME/'v016_dataset/multibody_gp_v73'
DATA=HOME/'v016_dataset/multibody_truth_replay_v74'
TAU=6e-6
CAP=1e-7
CASES=('sequential','simultaneous')
ENGINE=PREVIOUS/'build/engine_multi_nurbs'
PROBE=HOME/'v01/bin/engine_probe_bounded'
spec=importlib.util.spec_from_file_location('v73_physical',PREVIOUS/'code/run.py')
V73=importlib.util.module_from_spec(spec);spec.loader.exec_module(V73)
TABLE=V73.extended.BASE.TABLE
interp=V73.extended.BASE.interp
cumulative_integral=V73.extended.BASE.cumulative_integral
write=V73.write
sha=V73.sha
linux=V73.linux


def status(stage,**kw):
    write(ROOT/'state/status.json',dict(stage=stage,pid=os.getpid(),updated=time.time(),**kw))
    print(stage,kw,flush=True)


def deck(end,cap=CAP):
    return ('#RADIOSS ENGINE\n/DT/NODA/STOP\n0.67 1e-10 0\n/DTIX\n'
            f'{cap:.16e} {cap:.16e}\n/PRINT/-100/55\n/TFILE/4\n2e-6\n'
            f'/RUN/CONTACT/1\n{end:.16e}\n/VERS/2023\n')


def stage_inputs(folder,source,names):
    folder.mkdir(parents=True,exist_ok=True)
    for name in names:
        dst=folder/name
        if dst.exists() and sha(dst)!=sha(source/name):
            raise ValueError('Existing staged input changed: '+str(dst))
        if not dst.exists(): shutil.copy2(source/name,dst)


def execute(folder,engine,names,budget=1200):
    if (ROOT/'STOP_REQUESTED').exists(): raise RuntimeError('Stop requested')
    manifest=dict(engine=str(engine),engine_sha=sha(engine),
                  inputs={n:sha(folder/n) for n in names})
    done=folder/'run_complete.json'
    if done.exists():
        saved=json.loads(done.read_text())
        if saved['manifest']!=manifest: raise ValueError('Completed inputs changed')
        return saved
    ft=HOME/'Fortran/OpenRadioss'
    script='set -eu\ntarget='+shlex.quote(linux(folder))+'\n'
    script+='work=$(mktemp -d /tmp/multibody_v74_XXXXXX)\n'
    script+='''finish() {
 rc=$?
 cp -a "$work"/. "$target"/
 case "$work" in /tmp/multibody_v74_*) rm -rf -- "$work" ;; *) exit 99 ;; esac
 exit "$rc"
}
trap finish EXIT
'''
    script+='\n'.join('cp '+shlex.quote(linux(folder/n))+' "$work/"' for n in names)+'\n'
    script+='cd "$work"\nexport OMP_NUM_THREADS=1\n'
    script+='export LD_LIBRARY_PATH='+shlex.quote(linux(ft/'exec'))+'\n'
    script+='export RAD_CFG_PATH='+shlex.quote(linux(ft/'hm_cfg_files'))+'\n'
    script+='timeout -k 5s 180s '+shlex.quote(linux(Path(V73.CONFIG['paths']['starter'])))+' -i CONTACT_0000.rad -np 1 > starter.log 2>&1\n'
    script+='t0=$(date +%s%N)\n'
    script+=f'timeout -k 5s {budget}s '+shlex.quote(linux(engine))+' -i CONTACT_0001.rad > engine.log 2>&1\n'
    script+='t1=$(date +%s%N)\nprintf "%s %s\\n" "$t0" "$t1" > engine_runtime_ns.txt\n'
    runner=folder/'run.sh';runner.write_text(script,encoding='ascii',newline='\n')
    start=time.perf_counter()
    with (folder/'wrapper.log').open('w') as stream:
        subprocess.run(['wsl.exe','-d','Ubuntu','--','bash',linux(runner)],stdout=stream,
                       stderr=subprocess.STDOUT,check=True,timeout=budget+240)
    log=(folder/'engine.log').read_text(errors='replace')
    if 'NORMAL TERMINATION' not in log: raise RuntimeError('FEM did not terminate normally')
    mass_change=max([abs(float(v)) for v in re.findall(r'DM/M=\s*([\d.E+-]+)',log)]+[0.])
    if mass_change>1e-12: raise RuntimeError('Unexpected mass change')
    ns=np.loadtxt(folder/'engine_runtime_ns.txt',dtype=np.int64)
    result=dict(manifest=manifest,wrapper_s=time.perf_counter()-start,
                engine_wall_with_diagnostics_s=float(ns[1]-ns[0])*1e-9,
                maximum_printed_mass_change=mass_change,normal_termination=True)
    write(done,result);return result


def frame_table(path,count=147):
    t,nodes,values=TABLE.frame_table(path)
    if len(nodes)!=count or not np.isfinite(values).all(): raise ValueError('Invalid frame table')
    if len(t)>1 and not np.all(np.diff(t)>0): raise ValueError('Nonmonotone time')
    return t,nodes,values


def node_order(initial,x0):
    distances,order=cKDTree(initial).query(x0)
    if distances.max()>1e-8 or len(np.unique(order))!=len(x0):
        raise ValueError('Initial node mapping is not one-to-one')
    return order


def reference(name):
    with np.load(SOURCE/name/'n120/trajectory.npz') as f:
        ref={k:f[k] for k in ('times','x','d','v')}
    if not all(np.isfinite(v).all() for v in ref.values()): raise ValueError('Nonfinite reference')
    end=int(np.floor((ref['times'][-1]+1e-12)/TAU))*TAU
    return ref,end


def mapping(name):
    folder=DATA/name/'mapping'
    source=SOURCE/name/'n6'
    stage_inputs(folder,source,['CONTACT_0000.rad'])
    (folder/'CONTACT_0001.rad').write_text(deck(2*CAP),encoding='ascii')
    for n in ('dump_node_trajectory.on','dump_total_force.on'): (folder/n).touch()
    names=['CONTACT_0000.rad','CONTACT_0001.rad','dump_node_trajectory.on','dump_total_force.on']
    execute(folder,ENGINE,names)
    t,ids,states=frame_table(folder/'nodal_trajectory.txt')
    ft,fi,forces=frame_table(folder/'coarse_total_force.txt')
    np.testing.assert_array_equal(ids,fi)
    x0=V73.coordinates(source/'CONTACT_0000.rad')
    order=node_order(states[0,:,:2],x0)
    # All target and correction tables use internal solver IDs, not deck ordering.
    result=dict(internal_ids=ids[order].astype(int).tolist(),mass=forces[0,order,0].tolist(),
                mapping_error_m=float(np.max(np.abs(states[0,order,:2]-x0))))
    write(folder/'mapping.json',result)
    return result


def write_target(path,ref,internal_ids):
    n=len(internal_ids)
    with path.open('w',encoding='ascii',newline='\n') as f:
        f.write('# cycle time node_id x y dx dy vx vy ax_unused ay_unused\n')
        # APPLY_TARGET_STATE reads x,d,v only. No acceleration estimate enters labels.
        for k,t in enumerate(ref['times']):
            rows=np.column_stack((np.full(n,k),np.full(n,t),internal_ids,
                                  ref['x'][k],ref['d'][k],ref['v'][k],np.zeros((n,2))))
            np.savetxt(f,rows,fmt=['%d','%.16e','%d']+['%.16e']*8)


def prepare_probe(name,ref,end,mapinfo):
    folder=DATA/name/'probe'
    stage_inputs(folder,SOURCE/name/'n6',['CONTACT_0000.rad'])
    (folder/'CONTACT_0001.rad').write_text(deck(end+1e-6,1e-6),encoding='ascii')
    if end+1e-6>ref['times'][-1]: raise ValueError('Probe exceeds fine coverage')
    write_target(folder/'target_kinematics.txt',ref,mapinfo['internal_ids'])
    for n in ('force_probe_mode.on','dump_node_trajectory.on','dump_total_force.on'): (folder/n).touch()
    (folder/'probe_max_step.txt').write_text('1e-6\n',encoding='ascii')
    names=['CONTACT_0000.rad','CONTACT_0001.rad','target_kinematics.txt','probe_max_step.txt',
           'force_probe_mode.on','dump_node_trajectory.on','dump_total_force.on']
    if any(folder.glob('otto_gpts*.on')): raise ValueError('Bulk-only probe contains contact')
    execute(folder,PROBE,names)
    t,nodes,states=frame_table(folder/'nodal_trajectory.txt')
    ft,fn,force=frame_table(folder/'coarse_total_force.txt')
    np.testing.assert_allclose(t,ft,atol=1e-13,rtol=0);np.testing.assert_array_equal(nodes,fn)
    order=np.searchsorted(nodes,mapinfo['internal_ids'])
    np.testing.assert_array_equal(nodes[order],mapinfo['internal_ids'])
    states=states[:,order];force=force[:,order]
    qerr=float(np.max(np.abs(states[:,:,:2]-interp(ref['times'],ref['x'],t))))
    verr=float(np.max(np.abs(states[:,:,4:6]-interp(ref['times'],ref['v'],t))))
    mass=force[0,:,0]
    np.testing.assert_allclose(force[:,:,0],np.broadcast_to(mass,force[:,:,0].shape),atol=1e-14,rtol=0)
    np.testing.assert_allclose(mass,mapinfo['mass'],atol=1e-14,rtol=1e-12)
    if qerr>1e-8 or verr>1e-5 or t[-1]<end-1e-12:
        raise ValueError(f'Probe mismatch or coverage: {qerr}, {verr}, {t[-1]}')
    write(folder/'audit.json',dict(position_max_m=qerr,velocity_max_m_s=verr,frames=len(t),
                                 start_s=float(t[0]),end_s=float(t[-1]),contact_disabled=True))
    np.savez_compressed(folder/'probe.npz',times=t,states=states,bulk=force[:,:,1:3],mass=mass)
    return t,states,force[:,:,1:3],mass


def build_native():
    build=ROOT/'native';build.mkdir(parents=True,exist_ok=True)
    cpp=ROOT/'code/offline_contact.cpp'
    dependencies=[cpp,ROOT/'code/nurbs_gpts_bridge.cpp',ROOT/'code/closest_quadratic.h']
    manifest={str(p):sha(p) for p in dependencies}
    if (build/'receipt.json').exists():
        old=json.loads((build/'receipt.json').read_text())
        if old['sources']!=manifest or old['binary_sha']!=sha(build/'offline_contact'):
            raise ValueError('Native build changed')
        return
    command=['wsl.exe','-d','Ubuntu','--','g++','-std=c++14','-O2','-Wall','-Wextra',
             linux(cpp),'-o',linux(build/'offline_contact')]
    result=subprocess.run(command,capture_output=True,text=True,timeout=180)
    (build/'build.log').write_text(result.stdout+result.stderr,encoding='utf-8')
    result.check_returncode()
    write(build/'receipt.json',dict(sources=manifest,binary_sha=sha(build/'offline_contact')))


def contact(folder,name,x,mass,bulk):
    folder.mkdir(parents=True,exist_ok=True)
    inp=folder/'contact_input.bin';out=folder/'contact_output.bin'
    x0=V73.coordinates(SOURCE/name/'n6/CONTACT_0000.rad');n=len(mass)
    x03=np.column_stack((x0,np.zeros(n)))
    packed=np.zeros((len(x),2,n,3));packed[:,0,:,:2]=x;packed[:,1,:,:2]=bulk
    with inp.open('wb') as f:
        np.array([len(x),n],dtype='<i4').tofile(f)
        np.arange(1,n+1,dtype='<i4').tofile(f)
        np.asarray(mass,dtype='<f8').tofile(f);x03.astype('<f8').tofile(f)
        packed.astype('<f8').tofile(f)
    subprocess.run(['wsl.exe','-d','Ubuntu','--',linux(ROOT/'native/offline_contact'),linux(inp),linux(out),
                    linux(SOURCE/name/'n6/pair0.dat'),linux(SOURCE/name/'n6/pair1.dat')],
                   capture_output=True,text=True,check=True,timeout=600)
    result=np.fromfile(out,dtype='<f8').reshape(len(x),n*3+5)
    if not np.isfinite(result).all(): raise ValueError('Nonfinite native output')
    metrics=result[:,-5:]
    if metrics[:,3:].max()>1e-10: raise ValueError('Contact residual/order audit failed')
    return result[:,:n*3].reshape(-1,n,3)[:,:,:2],metrics


def interval_average(t,values,starts):
    if starts[0]<t[0]-1e-12 or starts[-1]+TAU>t[-1]+1e-12: raise ValueError('Integral outside evidence')
    return (cumulative_integral(t,values,starts+TAU)-cumulative_integral(t,values,starts))/TAU


def labels(name,ref,end,mapinfo,probe):
    folder=DATA/name/'labels';folder.mkdir(parents=True,exist_ok=True)
    t,states,bulk,mass=probe
    extra,cm=contact(folder,name,states[:,:,:2],mass,bulk)
    starts=np.arange(int(round(end/TAU)))*TAU
    v0=interp(ref['times'],ref['v'],starts);v1=interp(ref['times'],ref['v'],starts+TAU)
    dp=mass[None,:,None]*(v1-v0)
    ba=interval_average(t,bulk,starts);ca=interval_average(t,extra,starts)
    label=dp/TAU-ba-ca
    closure=float(np.linalg.norm(TAU*(label+ba+ca)-dp)/max(np.linalg.norm(dp),1e-30))
    if closure>1e-12: raise ValueError('Impulse residual does not close')
    np.savez_compressed(folder/'interval_label.npz',starts=starts,centers=starts+TAU/2,
        internal_ids=mapinfo['internal_ids'],external_ids=np.arange(1,len(mass)+1),mass=mass,
        velocity_start=v0,velocity_end=v1,momentum_change=dp,bulk_average=ba,
        contact_operator_increment_average=ca,label=label)
    result=dict(intervals=len(starts),nodes=len(mass),label_shape=list(label.shape),tau_s=TAU,end_s=end,
        momentum_closure_relative_l2=closure,force_vector_rms_n=float(np.sqrt(np.mean(np.sum(label**2,axis=-1)))),
        force_node_max_n=float(np.max(np.linalg.norm(label,axis=-1))),
        native_residual_max=float(cm[:,3].max()),assembly_order_relative_max=float(cm[:,4].max()),
        maximum_contact_penetration_on_target_m=float(cm[:,1].max()),contact_active_samples=int((cm[:,2]>0).sum()))
    write(folder/'audit.json',result)
    return starts,label,result


def force_table(path,starts,label,internal):
    times=np.r_[starts,starts[-1]+TAU]
    values=np.concatenate((label,label[-1:]),axis=0)
    with path.open('w',encoding='ascii',newline='\n') as f:
        f.write('# cycle time node_id fx_corr fy_corr\n')
        for k,t in enumerate(times):
            np.savetxt(f,np.column_stack((np.full(len(internal),k),np.full(len(internal),t),internal,values[k])),
                       fmt=['%d','%.16e','%d','%.16e','%.16e'])


def replay(name,end,mapinfo,starts,label):
    folder=DATA/name/'replay'
    names=['CONTACT_0000.rad','pair0.dat','pair1.dat','otto_gpts_pairs.txt','otto_gpts.on',
           'mass_project.dat','mass_project.on']
    stage_inputs(folder,SOURCE/name/'n6',names)
    (folder/'CONTACT_0001.rad').write_text(deck(end-CAP),encoding='ascii')
    force_table(folder/'correction_force.txt',starts,label,mapinfo['internal_ids'])
    markers=['force_correct_mode.on','correction_interval_mode.on','force_read_audit.on']
    for n in markers: (folder/n).touch()
    if (folder/'force_probe_mode.on').exists() or (folder/'target_kinematics.txt').exists():
        raise ValueError('Target state must not enter autonomous replay')
    names+=['CONTACT_0001.rad','correction_force.txt']+markers
    timing=execute(folder,ENGINE,names)
    metrics=V73.collect(folder,3,'CONTACT')
    audit=np.loadtxt(folder/'correction_impulse_audit.txt',ndmin=2)
    # Independent exact piecewise-constant reintegration of the audited node.
    idx=mapinfo['internal_ids'].index(int(audit[0,2]))
    bounds=np.r_[starts,starts[-1]+TAU]
    prefix=np.vstack((np.zeros((1,2)),np.cumsum(label[:,idx]*TAU,axis=0)))
    def primitive(query):
        j=np.clip(np.searchsorted(bounds,query,side='right')-1,0,len(starts)-1)
        return prefix[j]+(query-starts[j])[:,None]*label[j,idx]
    expected=(primitive(audit[:,4])-primitive(audit[:,3]))/(audit[:,4]-audit[:,3])[:,None]
    err=float(np.linalg.norm(expected-audit[:,5:7])/max(np.linalg.norm(expected),1e-30))
    if err>1e-10: raise ValueError('Applied impulse differs from force table')
    write(folder/'force_application_audit.json',dict(relative_l2=err,rows=len(audit),internal_node=int(audit[0,2]),
                                                  target_state_overwrite=False))
    return metrics,timing


def errors(actual,ref,t,mask=None):
    q=interp(actual['times'],actual['d'],t)-interp(ref['times'],ref['d'],t)
    v=interp(actual['times'],actual['v'],t)-interp(ref['times'],ref['v'],t)
    if mask is not None: q=q[mask];v=v[mask]
    return dict(q_rms_mm=float(np.sqrt(np.mean(np.sum(q*q,axis=-1)))*1e3),
                v_rms_m_s=float(np.sqrt(np.mean(np.sum(v*v,axis=-1)))),
                last_q_rms_mm=float(np.sqrt(np.mean(np.sum(q[-1]**2,axis=-1)))*1e3),
                per_body=[dict(body=k,q_rms_mm=float(np.sqrt(np.mean(np.sum(q[:,k*49:(k+1)*49]**2,axis=-1)))*1e3),
                    v_rms_m_s=float(np.sqrt(np.mean(np.sum(v[:,k*49:(k+1)*49]**2,axis=-1))))) for k in range(3)])


def analyze(name,ref,label_audit,solver):
    with np.load(DATA/name/'replay/trajectory.npz') as f: corrected=dict(f)
    with np.load(SOURCE/name/'n6/trajectory.npz') as f: raw=dict(f)
    t=corrected['times'];t=t[t<=min(ref['times'][-1],raw['times'][-1])+1e-12]
    base=errors(raw,ref,t);corr=errors(corrected,ref,t)
    checks=dict(position=corr['q_rms_mm']<=.5,velocity=corr['v_rms_m_s']<=6.,
        improves_position=corr['q_rms_mm']<base['q_rms_mm'],
        improves_velocity=corr['v_rms_m_s']<base['v_rms_m_s'],
        contact_residual=solver['residual_max']<=1e-10,assembly_order=solver['assembly_order_relative_max']<=1e-12)
    contact_history=np.genfromtxt(SOURCE/name/'n120/otto_gpts_history.csv',delimiter=',',names=True)
    active=contact_history[contact_history['active']>0]
    separation=float(active['time_s'].max())
    result=dict(case=name,raw_n6=base,true_label_replay=corr,comparison_end_s=float(t[-1]),
        post_final_separation=dict(start_s=separation,raw=errors(raw,ref,t,t>separation),
                                  corrected=errors(corrected,ref,t,t>separation)),
        labels=label_audit,solver=solver,checks=checks,passed=all(checks.values()),
        interpretation='Truth-label autonomous replay, not a learned GP and not arbitrary contact-graph validation.')
    write(DATA/name/'comparison.json',result)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(2,1,figsize=(8,5),sharex=True)
    for data,title in ((raw,'Raw n6'),(corrected,'True-label corrected')):
        for a,key,scale in ((ax[0],'d',1e3),(ax[1],'v',1.)):
            e=interp(data['times'],data[key],t)-interp(ref['times'],ref[key],t)
            a.plot(t*1e3,np.sqrt(np.mean(np.sum(e*e,axis=-1),axis=1))*scale,label=title)
    ax[0].set_ylabel('Displacement RMS [mm]');ax[1].set_ylabel('Velocity RMS [m/s]');ax[1].set_xlabel('Time [ms]')
    ax[0].legend();fig.suptitle(name)
    for a in ax: a.grid(alpha=.2);a.axvline(separation*1e3,color='gray',ls='--',lw=1)
    fig.tight_layout();fig.savefig(DATA/name/'error_history.png',dpi=160);plt.close(fig)
    return result


def freeze():
    files=list((ROOT/'code').glob('*.py'))+list((ROOT/'code').glob('*.cpp'))+list((ROOT/'code').glob('*.h'))
    files += [PREVIOUS/'code/run.py',ENGINE,PROBE,ROOT/'PROTOCOL.md']
    for name in CASES:
        files += [SOURCE/name/f'n{n}'/file for n in (6,120) for file in
                  ('trajectory.npz','CONTACT_0000.rad','pair0.dat','pair1.dat','metrics.json')]
    manifest={str(p):sha(p) for p in files}
    path=ROOT/'input_manifest.json'
    if path.exists() and json.loads(path.read_text())!=manifest: raise ValueError('Frozen experiment dependencies changed')
    write(path,manifest)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--preflight',action='store_true');args=parser.parse_args()
    build_native()
    if args.preflight:
        import test_run
        test_run.run();return
    freeze()
    results={}
    for name in CASES:
        try:
            status('mapping',case=name);m=mapping(name);ref,end=reference(name)
            status('bulk_probe',case=name,end_s=end);probe=prepare_probe(name,ref,end,m)
            status('label_generation',case=name);starts,label,audit=labels(name,ref,end,m,probe)
            status('truth_replay',case=name);solver,timing=replay(name,end,m,starts,label)
            status('analysis',case=name);results[name]=analyze(name,ref,audit,solver)
        except Exception:
            results[name]=dict(passed=False,error=traceback.format_exc())
            write(DATA/name/'failure.json',results[name]);print(results[name]['error'],flush=True)
        write(ROOT/'RESULTS.json',results)
    lines=['# Three-body True-label Replay v74','',
           'No GP was trained. Completed n120 trajectories were reused without re-running.',
           '', '| Case | Raw q RMS mm | Corrected q RMS mm | Raw v RMS m/s | Corrected v RMS m/s | Gate |',
           '|---|---:|---:|---:|---:|---|']
    for name,r in results.items():
        if 'error' in r: lines.append(f'| {name} | - | - | - | - | execution failed; see failure.json |')
        else:
            b,c=r['raw_n6'],r['true_label_replay']
            lines.append(f'| {name} | {b["q_rms_mm"]:.6f} | {c["q_rms_mm"]:.6f} | {b["v_rms_m_s"]:.6f} | {c["v_rms_m_s"]:.6f} | {r["passed"]} |')
    lines+=['','Comparisons use only common observed physical times. No target state is imposed during replay.',
            'Diagnostic solver timings are not pure-compute deployment benchmarks.',
            'A failed gate stops promotion to GP training; there is no automatic contact or label tuning.',
            '',f'Data: `{DATA}`',f'Sources and protocol: `{ROOT}`']
    (ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    status('complete' if all(r['passed'] for r in results.values()) else 'complete_with_failed_gates',
           cases={n:r['passed'] for n,r in results.items()})


if __name__=='__main__':
    with threadpool_limits(4):
        main()
