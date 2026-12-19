"""Run the bounded three-case TYPE7 reference and correction-replay evaluation."""
from __future__ import annotations
import argparse
import csv
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np
from scipy.spatial import cKDTree

from mesh_and_deck import write_deck

HERE = Path(__file__).resolve().parent


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def import_file(name, path):
    spec=importlib.util.spec_from_file_location(name,path); module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module); return module


def solver_helpers(config):
    pipeline=Path(config['paths']['pipeline']).parent.parent/'v01'/'pipeline'
    # The v01 helper owns the proven Windows-to-WSL launch and termination checks.
    sys.path.insert(0,str(pipeline))
    import common
    return common


def runtime_config(config):
    return {'paths':{'fortran_root':config['paths']['fortran_root']},
            'generation':{'omp_threads':1,'wsl_distribution':config['paths']['wsl_distribution']}}


def parse_deck_nodes(deck):
    parser=import_file('deck_parser',Path(HERE.parent)/'_missing_') if False else None
    module=import_file('fine_map_parser',Path(json.loads((HERE/'config.json').read_text())['paths']['pipeline'])/'build_fine_to_coarse_map.py')
    return module.parse_radioss_nodes_and_q4(deck)[0]


def compact_trajectory(folder, root, audit, delete_text=True):
    path=folder/'nodal_trajectory.txt'; deck=folder/f'{root}_0000.rad'
    nodes=parse_deck_nodes(deck); count=len(nodes)
    raw=np.loadtxt(path,ndmin=2)
    if len(raw)%count: raise ValueError(f'incomplete trajectory {path}')
    values=raw.reshape(-1,count,11); times=values[:,0,1]
    if len(times)<2:
        raise ValueError(f'trajectory requires at least two frames: {path}; source retained')
    if not np.isfinite(values).all() or not np.all(np.diff(times)>0):
        raise ValueError(f'nonfinite or nonmonotone trajectory: {path}; source retained')
    if not np.all(values[:,:,1]==times[:,None]): raise ValueError('mixed frame times')
    reference=np.asarray([nodes[k] for k in sorted(nodes)])
    first=values[0,:,3:5]
    distance,index=cKDTree(first).query(reference)
    if distance.max()>1e-8 or len(np.unique(index))!=count: raise ValueError('node map failed')
    ordered=values[:,index]
    external=np.asarray(sorted(nodes),dtype=np.int64)
    internal=values[0,index,2].astype(np.int64)
    ext_to_col={int(n):i for i,n in enumerate(external)}
    left=np.asarray([ext_to_col[n] for n in audit['left_boundary_external']],dtype=np.int64)
    right=np.asarray([ext_to_col[n] for n in audit['right_boundary_external']],dtype=np.int64)
    temporary=folder/'trajectory.tmp.npz'
    np.savez_compressed(temporary,times=times,external=external,internal=internal,
        x=ordered[:,:,3:5].astype(np.float32),d=ordered[:,:,5:7].astype(np.float32),
        v=ordered[:,:,7:9].astype(np.float32),a=ordered[:,:,9:11].astype(np.float32),
        left_boundary=left,right_boundary=right)
    temporary.replace(folder/'trajectory.npz')
    if delete_text: path.unlink()
    return {'frames':len(times),'start_s':float(times[0]),'end_s':float(times[-1]),
            'min_dt_s':float(np.diff(times).min()),'median_dt_s':float(np.median(np.diff(times))),
            'max_dt_s':float(np.diff(times).max()),'compressed_bytes':(folder/'trajectory.npz').stat().st_size}


def run_variant(run, case, n, alpha, config, root='FINE', probe_engine=False, extra_markers=()):
    ready=run/'READY.json'
    if ready.exists(): return json.loads(ready.read_text())
    run.mkdir(parents=True,exist_ok=True)
    audit=write_deck(run,root,n,case,config); atomic_json(run/'mesh_audit.json',audit)
    for marker in ('dump_node_trajectory',*extra_markers): (run/f'{marker}.on').touch()
    if alpha>0:
        (run/'type7_contact_regularization.on').touch()
        (run/'type7_contact_regularization.txt').write_text(f'{alpha:.16E}\n0.0\n',encoding='utf-8')
        (run/'type7_contact_diagnostics.on').touch()
    common=solver_helpers(config); rc=runtime_config(config)
    starter=common.run_radioss(run,root,Path(config['paths']['starter']),True,rc)
    engine_path=Path(config['paths']['probe_engine'] if probe_engine else config['paths']['engine'])
    engine=common.run_radioss(run,root,engine_path,False,rc)
    trajectory=compact_trajectory(run,root,audit)
    result={'case':case,'mesh_n':n,'regularization_floor':alpha,'mesh':audit,
            'starter':starter,'engine':engine,'trajectory':trajectory}
    diag=run/'type7_contact_diagnostics.txt'
    if diag.exists():
        rows=[]
        for line in diag.read_text(errors='ignore').splitlines():
            if line.strip() and not line.startswith('#'): rows.append(line.split())
        result['regularization_diagnostics']={'rows':len(rows),'regularized_rows':sum(int(x[10])!=0 for x in rows) if rows else 0}
    atomic_json(ready,result); return result


def interp(times,values,query):
    out=np.empty((len(query),)+values.shape[1:],dtype=np.float64)
    flat=values.reshape(len(times),-1)
    for j in range(flat.shape[1]): out.reshape(len(query),-1)[:,j]=np.interp(query,times,flat[:,j])
    return out


def vector_rms(x): return float(np.sqrt(np.mean(np.sum(np.square(x,dtype=np.float64),axis=-1))))


def nested_indices(n, observation_n=6):
    if n%observation_n: raise ValueError('mesh is not nested with observation grid')
    ids=[]; step=n//observation_n; per=(n+1)*(n+1)
    for body in range(2):
        for j in range(0,n+1,step):
            for i in range(0,n+1,step): ids.append(body*per+j*(n+1)+i)
    return np.asarray(ids,dtype=np.int64)


def geometric_gap(x,left,right):
    result=[]
    for frame in x:
        a,b=frame[left],frame[right]
        best=np.inf
        for p,ring in ((a,b),(b,a)):
            q=np.roll(ring,-1,axis=0); seg=q-ring
            rel=p[:,None]-ring[None]
            fraction=np.clip((rel*seg[None]).sum(-1)/np.maximum((seg*seg).sum(-1)[None],1e-30),0,1)
            distance=np.linalg.norm(rel-fraction[...,None]*seg[None],axis=-1).min()
            best=min(best,float(distance))
        result.append(best)
    return np.asarray(result)


def compare_runs(path_a,path_b,config,idx_a=None,idx_b=None):
    with np.load(path_a) as a, np.load(path_b) as b:
        start=max(a['times'][0],b['times'][0]); end=min(a['times'][-1],b['times'][-1],config['run_end_s'])
        grid=np.arange(math.ceil(start/config['comparison_dt_s'])*config['comparison_dt_s'],end+1e-14,config['comparison_dt_s'])
        xa=interp(a['times'],a['x'] if idx_a is None else a['x'][:,idx_a],grid)
        xb=interp(b['times'],b['x'] if idx_b is None else b['x'][:,idx_b],grid)
        va=interp(a['times'],a['v'] if idx_a is None else a['v'][:,idx_a],grid)
        vb=interp(b['times'],b['v'] if idx_b is None else b['v'][:,idx_b],grid)
        return {'frames':len(grid),'start_s':float(grid[0]),'end_s':float(grid[-1]),
                'position_rms_mm':vector_rms(xa-xb)*1000,'velocity_rms_m_s':vector_rms(va-vb),
                'last_position_rms_mm':vector_rms((xa-xb)[-1:])*1000,'last_velocity_rms_m_s':vector_rms((va-vb)[-1:])}


def phase_fine(root,config):
    records=[]
    for case in config['cases']:
        for n in (config['fine_mesh'],config['fine_refined_mesh']):
            for alpha in config['regularization_floors']:
                run=root/case['id']/f'fine_n{n}_a{int(round(alpha*100)):02d}'
                records.append(run_variant(run,case,n,alpha,config))
                atomic_json(root/'progress.json',{'phase':'fine','completed':len(records),'total':len(config['cases'])*6,'last':str(run),'updated_at':time.time()})
    sensitivity={}
    for case in config['cases']:
        cid=case['id']; sensitivity[cid]={}
        for n in (config['fine_mesh'],config['fine_refined_mesh']):
            base=root/cid/f'fine_n{n}_a00/trajectory.npz'
            for alpha in (0.01,0.02):
                sensitivity[cid][f'n{n}_a{int(alpha*100):02d}_vs_native']=compare_runs(base,root/cid/f'fine_n{n}_a{int(alpha*100):02d}/trajectory.npz',config)
        for alpha in config['regularization_floors']:
            tag=f'a{int(alpha*100):02d}'
            sensitivity[cid][f'n{config["fine_mesh"]}_vs_n{config["fine_refined_mesh"]}_{tag}']=compare_runs(
                root/cid/f'fine_n{config["fine_mesh"]}_{tag}/trajectory.npz',root/cid/f'fine_n{config["fine_refined_mesh"]}_{tag}/trajectory.npz',config,
                nested_indices(config['fine_mesh']),nested_indices(config['fine_refined_mesh']))
        for n in (config['fine_mesh'],config['fine_refined_mesh']):
            for alpha in config['regularization_floors']:
                tag=f'a{int(alpha*100):02d}'; p=root/cid/f'fine_n{n}_{tag}/trajectory.npz'
                with np.load(p) as a:
                    gap=geometric_gap(a['x'],a['left_boundary'],a['right_boundary'])
                    active=gap<=config['contact_gap_m']; ids=np.flatnonzero(active)
                    sensitivity[cid][f'events_n{n}_{tag}']={'minimum_geometric_gap_m':float(gap.min()),
                        'first_contact_proxy_s':float(a['times'][ids[0]]) if len(ids) else None,
                        'last_contact_proxy_s':float(a['times'][ids[-1]]) if len(ids) else None,
                        'free_motion_after_last_contact_s':float(a['times'][-1]-a['times'][ids[-1]]) if len(ids) else None,
                        'meets_free_motion_requirement':bool(len(ids) and a['times'][-1]-a['times'][ids[-1]]>=config['free_motion_required_s'])}
    atomic_json(root/'fine_evaluation.json',sensitivity)
    return sensitivity


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--run',type=Path,default=HERE/'runs/three-case-v01'); ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args(); config=json.loads((HERE/'config.json').read_text()); run=args.run.resolve(); run.mkdir(parents=True,exist_ok=True)
    atomic_json(run/'config.json',config)
    try:
        if args.smoke:
            smoke=config.copy(); smoke['run_end_s']=2e-5
            result=run_variant(run/'smoke',config['cases'][0],4,0.02,smoke,root='SMOKE')
            atomic_json(run/'smoke_result.json',result); print(json.dumps(result,indent=2)); return
        phase_fine(run,config)
        atomic_json(run/'status.json',{'status':'fine_phase_complete','next':'review_then_correction_replay','updated_at':time.time()})
    except Exception:
        atomic_json(run/'status.json',{'status':'failed','error':traceback.format_exc(),'updated_at':time.time()}); raise


if __name__=='__main__': main()
