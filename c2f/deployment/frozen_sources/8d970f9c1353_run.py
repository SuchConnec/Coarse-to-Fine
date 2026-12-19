"""Bounded three-body physical gates. No training or contact-law search."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT.parent.parent
DATA = HOME/'v016_dataset/multibody_gp_v73'
OLD = HOME/'v016_learning/m2_shape_gp_v69'
LEGACY = Path('C:/Users/win10/Documents/Codex/solid_ellipse_contact_eval')
FEM = LEGACY/'contact_enhancement_v01/fem'
sys.path.extend([str(LEGACY),str(FEM),str(FEM/'otto_nurbs_interface'),str(FEM/'nurbs_impulse_label')])
import mesh_and_deck as mesh
import run_consistent_extended_audit as extended
from projection import nested_q4_map, write_map
from openradioss_bridge import build_interface_reduction

CONFIG = json.loads((HOME/'v016_dataset/nurbs-gpts-label-v1-pilot64-v01/config.json').read_text())
CASES = dict(sequential=dict(centers=[-.165,0.,.210],speeds=[80.,0.,0.],end=.0048),
    simultaneous=dict(centers=[-.165,0.,.165],speeds=[50.,0.,-50.],end=.0024))


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2),encoding='utf-8'); tmp.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def linux(path):
    p=Path(path).as_posix()
    return '/mnt/'+p[0].lower()+p[2:]


def status(stage,**extra):
    write(ROOT/'state/status.json',dict(stage=stage,pid=os.getpid(),updated=time.time(),**extra))
    print(stage,extra,flush=True)


def stopped():
    if (ROOT/'STOP_REQUESTED').exists():
        raise RuntimeError('Stop requested at stage boundary')


def cards(text):
    result=[]
    for line in text.splitlines():
        if line.startswith('/') or not result:
            result.append([line])
        else:
            result[-1].append(line)
    return result


def coordinates(deck):
    block=next(c for c in cards(deck.read_text()) if c[0]=='/NODE')
    return np.array([[float(line[10:30]),float(line[30:50])] for line in block[1:] if line.strip() and not line.startswith('#')])


def prepare_three(name,n):
    case=CASES[name]; folder=DATA/name/f'n{n}'
    folder.mkdir(parents=True,exist_ok=True)
    template_case=dict(id=name,axis_ratio_1=1.,axis_ratio_2=1.,angle_1_deg=0.,angle_2_deg=0.,relative_speed_m_s=100.)
    template,_=mesh.starter_deck('CONTACT',n,template_case,dict(CONFIG,contact_model='type7'))
    blocks=cards(template)
    head=[]
    for block in blocks:
        if block[0]=='/NODE': break
        head+=block
    prop=next(c for c in blocks if c[0]=='/PROP/SHELL/1')[2:]
    bodies=[mesh.body_mesh(n,.08,.08,0.,cx,k*(n+1)**2+1,k*n*n+1) for k,cx in enumerate(case['centers'])]
    lines=head+['/NODE']+sum([b[0] for b in bodies],[])
    for k,b in enumerate(bodies,1):
        gid=100+k
        lines += [f'/BCS/{k}',f'body_{k}_planar','   001 111         0'+f'{gid:10d}',
            f'/GRNOD/NODE/{gid}',f'body_{k}_nodes']+mesh.fmt_ids(b[2])
        lines += [f'/PART/{k}',f'body_{k}',f'{k:10d}{1:10d}{0:10d}',f'/SHELL/{k}']+b[1]
        lines += [f'/PROP/SHELL/{k}',f'body_{k}_property']+prop
        lines += [f'/INIVEL/TRA/{k}',f'body_{k}_velocity',
            f'{case["speeds"][k-1]:20.8E}{0:20.8E}{0:20.8E}{gid:10d}{0:10d}']
    lines+=['/END']
    assert not any(line.startswith('/INTER/') for line in lines)
    (folder/'CONTACT_0000.rad').write_text('\n'.join(lines)+'\n',encoding='ascii')
    (folder/'CONTACT_0001.rad').write_text('#RADIOSS ENGINE\n/DT/NODA/STOP\n0.67 1e-10 0\n/DTIX\n1e-7 1e-7\n/PRINT/-100/55\n/TFILE/4\n2e-6\n/RUN/CONTACT/1\n'+str(case['end'])+'\n/VERS/2023\n',encoding='ascii')
    x=coordinates(folder/'CONTACT_0000.rad'); count=(n+1)**2
    master=extended.extended_master_indices(n)
    grid=np.arange(count).reshape(n+1,n+1)
    pair_indices=[(master, count+grid[:,0]),(2*count+(count-1-master),count+grid[:,-1])]
    for k,(mi,si) in enumerate(pair_indices):
        red=build_interface_reduction(x[mi],np.ones(len(mi)),quadrature_order=8)
        extended.LEGACY.write_model(folder/f'pair{k}.dat',mi+1,x[mi],red.projection,red.curve,
            si+1,x[si],extended.LEGACY.TRANSITION,extended.LEGACY.PRESSURE_TRANSITION,.01,8)
    (folder/'otto_gpts_pairs.txt').write_text('pair0.dat\npair1.dat\n',encoding='ascii')
    (folder/'otto_gpts.on').touch()
    indices,weights=nested_q4_map(n,6,bodies=3)
    write_map(folder/'mass_project.dat',x,indices,weights,2e-6)
    (folder/'mass_project.on').touch()
    write(folder/'case.json',dict(name=name,n=n,**case,nodes=len(x),elements=3*n*n,
        contact_pairs=[dict(master=0,slave=1),dict(master=2,slave=1)],contact_law_changed=False))
    return folder


def prepare_parity(name):
    source=HOME/'v016_dataset/nurbs-gpts-label-v1-pilot64-v01/cases/S017/replay/baseline'
    model=HOME/'v016_learning/m2_targeted_gp_v72/fem/anchor64/S017/1896us/bundle/otto_gpts.dat'
    folder=DATA/'parity'/name;folder.mkdir(parents=True,exist_ok=True)
    for filename in ('COARSE_0000.rad','COARSE_0001.rad'):
        shutil.copy2(source/filename,folder/filename)
    shutil.copy2(model,folder/'otto_gpts.dat');(folder/'otto_gpts.on').touch()
    x=coordinates(folder/'COARSE_0000.rad')
    indices,weights=nested_q4_map(6,6,bodies=2)
    write_map(folder/'mass_project.dat',x,indices,weights,2e-6)
    (folder/'mass_project.on').touch()
    return folder


def execute(folder,engine,deckroot,timeout):
    stopped()
    inputs=[p for p in folder.iterdir() if p.suffix in ('.rad','.dat','.on') or p.name=='otto_gpts_pairs.txt']
    manifest=dict(inputs={p.name:sha(p) for p in inputs},engine=str(engine),engine_sha=sha(engine))
    if (folder/'run_complete.json').exists():
        assert json.loads((folder/'run_complete.json').read_text())['manifest']==manifest
        return
    target=shlex.quote(linux(folder));fortran=HOME/'Fortran/OpenRadioss'
    script=f'''set -eu
target={target}
work=$(mktemp -d /tmp/multibody_v73_XXXXXX)
finish() {{
 rc=$?
 cp -a "$work"/. "$target"/
 case "$work" in /tmp/multibody_v73_*) rm -rf -- "$work" ;; *) exit 99 ;; esac
 exit "$rc"
}}
trap finish EXIT
'''
    script+='\n'.join('cp '+shlex.quote(linux(p))+' "$work/"' for p in inputs)+'\n'
    script+=f'''cd "$work"
export OMP_NUM_THREADS=1
export LD_LIBRARY_PATH={shlex.quote(linux(fortran/'exec'))}
export RAD_CFG_PATH={shlex.quote(linux(fortran/'hm_cfg_files'))}
timeout -k 5s 180s {shlex.quote(linux(Path(CONFIG['paths']['starter'])))} -i {deckroot}_0000.rad -np 1 > starter.log 2>&1
t0=$(date +%s%N)
timeout -k 5s {timeout}s {shlex.quote(linux(engine))} -i {deckroot}_0001.rad > engine.log 2>&1
t1=$(date +%s%N)
printf '%s %s\\n' "$t0" "$t1" > engine_runtime_ns.txt
'''
    path=folder/'run.sh';path.write_text(script,encoding='ascii',newline='\n')
    start=time.perf_counter()
    with (folder/'wrapper.log').open('w') as log:
        subprocess.run(['wsl.exe','-d','Ubuntu','--','bash',linux(path)],stdout=log,stderr=log,
            check=True,timeout=timeout+240)
    text=(folder/'engine.log').read_text(errors='replace')
    if 'NORMAL TERMINATION' not in text:
        raise RuntimeError('Abnormal FEM termination: '+str(folder))
    write(folder/'run_complete.json',dict(manifest=manifest,wrapper_s=time.perf_counter()-start))


def collect(folder,body_count,deckroot):
    matrix=np.loadtxt(folder/'mass_project_matrix.txt')
    raw=np.loadtxt(folder/'mass_project_history.txt',ndmin=2)
    count=body_count*49
    if len(raw)%count: raise ValueError('Incomplete projection output')
    raw=raw.reshape(-1,count,9); times=raw[:,0,1]
    assert np.isfinite(raw).all() and np.linalg.eigvalsh(matrix).min()>0
    np.testing.assert_allclose(times,np.arange(len(times))*2e-6,atol=1e-12,rtol=0)
    with threadpool_limits(4):
        solved=np.linalg.solve(matrix,raw[:,:,3:9].transpose(1,0,2).reshape(count,-1)).reshape(count,len(times),6).transpose(1,0,2)
    # Displacement projection plus the n6 reference geometry is the established target convention.
    x0=coordinates(folder/f'{deckroot}_0000.rad')
    if len(x0)!=count:
        n=int(round(np.sqrt(len(x0)/body_count)))-1
        grid=np.arange((n+1)**2).reshape(n+1,n+1)
        local=grid[::n//6,::n//6].ravel()
        x0=np.concatenate([x0[local+b*(n+1)**2] for b in range(body_count)])
    d,v=solved[:,:,2:4],solved[:,:,4:6]
    np.savez_compressed(folder/'trajectory.npz',times=times,x=x0[None]+d,d=d,v=v,mass_matrix=matrix)
    runtime=np.loadtxt(folder/'engine_runtime_ns.txt')
    contact=np.genfromtxt(folder/'otto_gpts_history.csv',delimiter=',',names=True)
    result=dict(frames=len(times),end_s=float(times[-1]),engine_wall_with_diagnostics_s=float((runtime[1]-runtime[0])*1e-9),
        penetration_max_m=float(np.max(contact['penetration_m'])),residual_max=float(np.max(contact['residual'])))
    momenta=np.einsum('ij,tjd->td',matrix,v)
    scale=max(float(np.sum(np.linalg.norm(matrix@v[0],axis=1))),1.)
    result['momentum_drift_relative']=float(np.max(np.linalg.norm(momenta-momenta[0],axis=1))/scale)
    if 'assembly_order_relative' in contact.dtype.names:
        result['assembly_order_relative_max']=float(np.max(contact['assembly_order_relative']))
        events=[]
        for pair in np.unique(contact['pair']):
            active=contact[(contact['pair']==pair)&(contact['active']>0)]
            events.append(dict(pair=int(pair),active_steps=len(active),start_s=float(active['time_s'][0]) if len(active) else None,
                end_s=float(active['time_s'][-1]) if len(active) else None))
        activecycles=[set(contact[(contact['pair']==p)&(contact['active']>0)]['cycle'].astype(int)) for p in np.unique(contact['pair'])]
        result.update(events=events,simultaneous_steps=len(set.intersection(*activecycles)))
        assert result['assembly_order_relative_max']<1e-12
    assert result['penetration_max_m']<.008 and result['residual_max']<1e-10
    write(folder/'metrics.json',result)
    return result


def event_gate(name,metrics):
    case=CASES[name]
    assert metrics['end_s']>=case['end']-2.1e-6
    assert len(metrics['events'])==2 and all(e['active_steps']>0 for e in metrics['events'])
    if name=='sequential':
        assert metrics['events'][0]['end_s']<metrics['events'][1]['start_s'], 'Sequential collision ordering not achieved'
    else:
        assert metrics['simultaneous_steps']>0, 'No simultaneous contact occurred'


def compare(name):
    folder=DATA/name
    with np.load(folder/'n6/trajectory.npz') as a,np.load(folder/'n120/trajectory.npz') as b:
        count=min(len(a['times']),len(b['times']))
        np.testing.assert_allclose(a['times'][:count],b['times'][:count],atol=1e-12,rtol=0)
        dq=a['d'][:count]-b['d'][:count]; dv=a['v'][:count]-b['v'][:count]
        result=dict(case=name,displacement_rms_mm=float(np.sqrt(np.mean(np.sum(dq*dq,axis=-1)))*1e3),
            velocity_rms_m_s=float(np.sqrt(np.mean(np.sum(dv*dv,axis=-1)))),
            final_displacement_rms_mm=float(np.sqrt(np.mean(np.sum(dq[-1]**2,axis=-1)))*1e3),
            learned_correction_tested=False)
    write(folder/'comparison.json',result)
    return result


def main():
    source_manifest=json.loads((ROOT/'source_manifest.json').read_text())
    for path,digest in source_manifest['files'].items():
        assert sha(path)==digest,path
    from test_interface import run as interface_test
    status('interface_tests')
    interface_test()
    engine=ROOT/'build/engine_multi_nurbs'
    inputs={n:sha(ROOT/'code'/n) for n in ('multi_bridge.cpp','nurbs_gpts_bridge.cpp','closest_quadratic.h','build.sh')}
    receipt=ROOT/'build/receipt.json'
    reuse=False
    if receipt.exists() and engine.exists():
        saved=json.loads(receipt.read_text())
        reuse=saved['inputs']==inputs and saved['engine_sha']==sha(engine)
    status('build',reuse_verified_build=reuse)
    if not reuse:
        with (ROOT/'build.log').open('w') as log:
            subprocess.run(['wsl.exe','-d','Ubuntu','--','bash',linux(ROOT/'code/build.sh')],
                check=True,stdout=log,stderr=log,timeout=300)
        write(receipt,dict(inputs=inputs,engine_sha=sha(engine)))
    status('dual_body_fem_parity')
    for name,binary in [('original',OLD/'build/engine_neural_nurbs'),('adapter',engine)]:
        folder=prepare_parity(name)
        execute(folder,binary,'COARSE',600);collect(folder,2,'COARSE')
    with np.load(DATA/'parity/original/trajectory.npz') as a,np.load(DATA/'parity/adapter/trajectory.npz') as b:
        assert a['times'].shape==b['times'].shape
        metrics={k:float(np.linalg.norm(a[k]-b[k])/max(np.linalg.norm(a[k]),1e-30)) for k in ('d','v')}
        assert max(metrics.values())<=1e-10,metrics
    write(ROOT/'tests/fem_parity.json',dict(passed=True,relative=metrics))
    for name in CASES:
        status('three_body_coarse',case=name)
        folder=prepare_three(name,6);execute(folder,engine,'CONTACT',600)
        event_gate(name,collect(folder,3,'CONTACT'))
    results=[]
    for name in CASES:
        status('three_body_fine',case=name)
        folder=prepare_three(name,120);execute(folder,engine,'CONTACT',3000)
        event_gate(name,collect(folder,3,'CONTACT'));results.append(compare(name))
    write(ROOT/'RESULTS.json',dict(status='physical_gate_complete',results=results,
        baseline_replaced=False,gp_retrained=False,gp_multibody_closed_loop_validated=False,
        next_gate='review physical trajectories, generate consistent probe labels, truth replay, then bounded shared-GP training'))
    status('physical_gate_complete',results=results)


if __name__=='__main__':
    try: main()
    except Exception as e:
        status('failed',error=str(e),traceback=traceback.format_exc());raise
