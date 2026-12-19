"""Bounded own-state/contact-environment GP comparison with real FEM gates."""
from __future__ import annotations
import argparse
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import zipfile

for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='2'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
sys.dont_write_bytecode=True
import joblib
import numpy as np
import psutil
from threadpoolctl import threadpool_limits
from body_gp import fit_normalization, fit_gp, targets, restore_force, force_metrics, DURATION
from contact_features import ContactFields, CHANNELS, build_contact_history, fit_extra_normalization, feature_case

HOME=Path('D:/2026Spring/Coarse-to-Fine/FEM')
ROOT=HOME/'v016_learning/local_contact_gp_v45'
SOURCE=HOME/'v016_learning/body_gp_v39_r1'
CODE=ROOT/'code'
JOINT=HOME/'v016_learning/geometry_protocol_v32'
spec=importlib.util.spec_from_file_location('source_run_v45', SOURCE/'code/run.py')
base=importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
base.ROOT=ROOT
read,write,sha,status=base.read,base.write,base.sha,base.status
TRAIN=['A000','S007','S010','S015','S001','S000','G000','G001','G002','G003','G004','G005']
DEV=['V000','V001','S017']
FULL_END=DURATION-1e-7


def contact_path(cid):
    return base.dataset_for(cid)/'cases'/cid/'replay/corrected/otto_gpts.dat'


def prepare():
    if (ROOT/'manifest.json').exists():
        raise RuntimeError('Prepared experiment cannot be overwritten')
    cfg=read(SOURCE/'config.json')
    cfg.update(protocol='self-local-contact-GP-v45', train_ids=TRAIN, dev_ids=DEV,
        single_id='G000', variants=['full_context','self_only','local_contact'],
        max_fits=4,max_fem=6,max_host_s=3600,max_memory_gib=16,auto_retries=0,
        train_gate=.01,offline_FEM_limit=.25,relative_contact_benefit_gate=.9,
        relative_full_context_gate=1.25,threads=2,prediction_threads=8,
        description='12 TRAIN cases plus single G000 diagnostic; no full49 fit',
        no_new_independent_tests=True,baseline_read_only=True)
    write(ROOT/'config.json',cfg)
    files=list(CODE.glob('*'))+[ROOT/'PROTOCOL.md',ROOT/'config.json',ROOT/'native/contact_descriptor.dll']
    deps=[SOURCE/'code/run.py',SOURCE/'full49/model.joblib',SOURCE/'full49/normalization.json',
          JOINT/'code/online.py',JOINT/'code/fem_runtime.py',JOINT/'selection.json',base.ENGINE]
    for cid in TRAIN+DEV:
        folder=base.dataset_for(cid)/'cases'/cid
        deps += [base.dataset_for(cid)/'processed'/f'{cid}.npz',folder/'quality.json',
                 folder/'replay/corrected/trajectory.npz',contact_path(cid)]
    write(ROOT/'source_snapshot.json',dict(files={str(p):sha(p) for p in deps}))
    files += [ROOT/'source_snapshot.json']
    write(ROOT/'manifest.json',dict(files={str(p):sha(p) for p in files},time=time.time()))
    with zipfile.ZipFile(ROOT/'source_snapshot.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in files: z.write(p,str(p.relative_to(ROOT)))
    write(ROOT/'environment.json',dict(python=sys.executable,numpy=np.__version__,memory=psutil.virtual_memory()._asdict()))


def verify_manifest():
    for name in ('manifest.json','source_snapshot.json'):
        bad=[p for p,h in read(ROOT/name)['files'].items() if sha(p)!=h]
        if bad: raise ValueError('Frozen source changed: '+repr(bad))


def get_case(cid):
    c=base.load_case(cid)
    cache=ROOT/'contact_cache'/f'{cid}.npz'
    if cache.exists():
        with np.load(cache) as f: c['contact']=f['history']
    else:
        tic=time.perf_counter()
        c['contact'], audit=build_contact_history(c,contact_path(cid))
        cache.parent.mkdir(exist_ok=True)
        np.savez_compressed(cache,history=c['contact'],audit=audit)
        write(cache.with_suffix('.json'),dict(case=cid,seconds=time.perf_counter()-tic,
              channels=CHANNELS,source_model_sha256=sha(contact_path(cid)),
              only_current_or_past_coarse_states=True))
    return c


def compact(c):
    return {k:v for k,v in c.items() if k!='tr'} | {'data':{k:c['data'][k] for k in
        ('initial_geometry','edge_index','nodal_mass','label_starts','correction_force','label_nodes')}}


def preflight():
    status('preflight')
    c=get_case('G000'); x0=c['data']['initial_geometry']; path=contact_path('G000')
    evaluator=ContactFields(path,x0); evaluator.x0_for_audit=x0
    lines=path.read_text().splitlines()
    nb,nc,ns=map(int,lines[0].split()[1:4])
    boundary=np.array([int(lines[2+j].split()[0])-1 for j in range(nb)])
    projection=np.array([np.fromstring(lines[2+nb+j],sep=' ') for j in range(nb)])
    errors=[]
    for j in (0,10,40,75,120,200,315):
        raw=c['raw'][j,-1]
        x,v=raw[:,:2]+x0,raw[:,2:]
        fields,audit=evaluator.evaluate(x,v)
        slave,control,original=evaluator.original_force(x,path)
        truth=slave.copy(); truth[boundary]+=np.linalg.solve(projection.T,control)
        error=float(np.max(np.abs(fields[:,7:9]-truth)))
        np.testing.assert_allclose(fields[:,7:9],truth,rtol=2e-7,atol=2e-5)
        np.testing.assert_allclose(audit,original[:3],rtol=2e-7,atol=2e-6)
        np.testing.assert_allclose(fields[:,7:9].sum(axis=0),0,atol=2e-8)
        errors.append(error)
    evaluator.close()
    norm=fit_extra_normalization([c],fit_normalization([c],['G000']))
    original=feature_case(c,norm,'local_contact')[0][:316]
    changed=dict(c,raw=c['raw'].copy(),record=dict(c['record']))
    changed['raw'][:,:,49:,:]+=13.7
    changed['record']['axis_ratio_2']=99.
    # The descriptor is an explicit API boundary; remote full-state metadata cannot leak past it.
    np.testing.assert_array_equal(original,feature_case(changed,norm,'local_contact')[0][:316])
    now=120; original_field=c['contact'][now].copy()
    future=dict(c,raw=c['raw'].copy())
    future['raw'][now+1:]*=2
    rebuilt,_=build_contact_history(dict(future,raw=future['raw'][:now+1],valid=c['valid'][:now+1]),path)
    np.testing.assert_array_equal(original_field,rebuilt[-1])
    # The extractor itself must ignore opponent interior nodes, not only the GP adapter.
    evaluator=ContactFields(path,x0)
    raw=c['raw'][40,-1]
    x,v=raw[:,:2]+x0,raw[:,2:]
    fields,_=evaluator.evaluate(x,v)
    interior=np.setdiff1d(np.arange(49,98),np.array([int(s.split()[0])-1 for s in
             lines[2+nb+nb+2+nc:2+nb+nb+2+nc+ns]]))
    xx=x.copy(); vv=v.copy(); xx[interior]+=.1; vv[interior]+=17
    changed,_=evaluator.evaluate(xx,vv)
    np.testing.assert_array_equal(fields[:49],changed[:49])
    evaluator.close()
    write(ROOT/'tests/preflight.json',dict(passed=True,native_force_max_error_N=max(errors),
          original_contact_law_parity=True,no_opponent_interior_input=True,no_future_input=True,
          fields_shape=list(c['contact'].shape),partial_contact_arcs=True))
    del c; gc.collect()


def fit(name,ids,variant):
    status('prepare_'+name,cases=len(ids))
    begun=time.perf_counter()
    cases=[compact(get_case(cid)) for cid in ids]
    norm=fit_extra_normalization(cases,fit_normalization(cases,ids))
    xx,yy,pp,rr=[],[],[],[]
    for i,c in enumerate(cases):
        x,p=feature_case(c,norm,variant)
        xx.append(x); pp.append(p); yy.append(targets(c,norm)); rr.append(np.repeat([2*i,2*i+1],316))
    x,y,p,rc=map(np.concatenate,(xx,yy,pp,rr))
    del xx,yy,pp,rr
    setup_s=time.perf_counter()-begun
    cfg=read(ROOT/'config.json')
    tic=time.perf_counter()
    with threadpool_limits(limits=2):
        gp,pred=fit_gp(x,y,p,rc,cfg['theta'],cfg['noise'],lambda stage,**kw:status(name+'_'+stage,**kw))
    fitting_s=time.perf_counter()-tic
    train=[]
    for i,c in enumerate(cases):
        f=restore_force(pred[i*632:(i+1)*632],c['record'],norm)
        train.append(dict(case=ids[i],**force_metrics(f,c['data']['correction_force'],c['data']['label_starts'],
                          c['quality']['contact']['contact_end_s'])))
    check_x,check_p=feature_case(cases[0],norm,variant)
    with threadpool_limits(limits=2):
        np.testing.assert_allclose(gp.predict(check_x[:8],p,np.zeros(8,dtype=int)),pred[:8],atol=1e-6,rtol=1e-5)
    folder=ROOT/'arms'/name;folder.mkdir(parents=True)
    joblib.dump(gp,folder/'model.joblib')
    write(folder/'normalization.json',norm)
    result=dict(name=name,variant=variant,training_cases=ids,rows=len(x),features=x.shape[1],outputs=98,
        setup_s=setup_s,fitting_s=fitting_s,training=train,solver=gp.solver_audit,
        passed=max(t['relative_l2'] for t in train)<=cfg['train_gate'],max_train_force=max(t['relative_l2'] for t in train))
    write(folder/'fit.json',result)
    del gp,cases,x,y,p,pred;gc.collect(); report()
    return result


def evaluate(name):
    folder=ROOT/'arms'/name
    fit_info=read(folder/'fit.json'); norm=read(folder/'normalization.json')
    gp=joblib.load(folder/'model.joblib');results=[]
    with threadpool_limits(limits=8):
        for cid in DEV:
            status('offline_'+name,case=cid)
            c=compact(get_case(cid))
            tic=time.perf_counter();x,p=feature_case(c,norm,fit_info['variant'])
            force=restore_force(gp.predict(x,p,np.repeat([0,1],316)),c['record'],norm)
            elapsed=time.perf_counter()-tic
            met=force_metrics(force,c['data']['correction_force'],c['data']['label_starts'],c['quality']['contact']['contact_end_s'])
            out=folder/'offline'/cid;out.mkdir(parents=True)
            np.savez_compressed(out/'forces.npz',force=force,truth=c['data']['correction_force'])
            row=dict(case=cid,**met,predict_full_table_s=elapsed,autonomous=False)
            write(out/'metrics.json',row);results.append(row)
            print(name,cid,met['relative_l2'],flush=True)
    write(folder/'offline.json',results)
    del gp;gc.collect();report()


def install(name,cid,work):
    c=base.load_case(cid);d=c['data'];bundle=work/'bundle';bundle.mkdir(parents=True)
    np.savez_compressed(bundle/'deployment.npz',initial_geometry=d['initial_geometry'],node_internal=d['label_nodes'],
                        edge_index=d['edge_index'],initial_velocity=c['velocity0'])
    arm=ROOT/'arms'/name
    shutil.copy2(arm/'normalization.json',bundle/'body_normalization.json')
    os.link(arm/'model.joblib',bundle/'gp.joblib')
    shutil.copy2(contact_path(cid),bundle/'otto_gpts.dat')
    write(bundle/'body_meta.json',dict(record=c['record'],variant=read(arm/'fit.json')['variant']))
    (work/'build').mkdir();shutil.copy2(base.ENGINE,work/'build/engine_neural_nurbs')
    return c


def deployment_parity():
    from online import Predictor
    work=ROOT/'tests/parity';c=install('single_local','G000',work)
    predictor=Predictor(work/'bundle')
    norm=read(ROOT/'arms/single_local/normalization.json')
    c['contact']=get_case('G000')['contact']
    x,p=feature_case(c,norm,'local_contact')
    table=restore_force(predictor.gp.predict(x,p,np.repeat([0,1],316)),c['record'],norm)
    errors=[]
    selected=[0,10,40,75,120,200,315]
    tr=c['tr']; j=0
    for t,xx,vv in zip(tr['times'],tr['x'],tr['v']):
        predictor.observe(t,xx,vv)
        if j<len(selected) and abs(t-c['data']['label_starts'][selected[j]])<2e-12:
            force=predictor.predict(float(t))
            np.testing.assert_allclose(force,table[selected[j]],atol=.03,rtol=1e-5)
            errors.append(float(np.max(np.abs(force-table[selected[j]]))))
            j+=1
    if j!=len(selected):raise ValueError('Parity states not covered')
    write(ROOT/'tests/deployment_parity.json',dict(passed=True,max_force_error_N=max(errors),tested_times=selected))
    predictor.evaluator.close();del predictor,c;gc.collect()


def fem(name,cid,end):
    import online
    sys.path.append(str(JOINT/'code'))
    import fem_runtime as runtime
    work=ROOT/'fem'/name/cid/f'{round(end*1e6)}us'
    c=install(name,cid,work);del c
    runtime.CODE,runtime.DATA=CODE,base.OLD
    runtime.ROOT,runtime.CASE,runtime.END=work,base.dataset_for(cid)/'cases'/cid,end
    status('FEM_'+name,case=cid,end_s=end)
    result=runtime.run_case('neural')
    gate=base.fem_gate(result,end)
    with np.load(work/'neural/online_history.npz') as f:
        dt=f['inference_s'];latency=dict(mean_ms=float(dt.mean()*1000),p95_ms=float(np.quantile(dt,.95)*1000),
                                       total_prediction_s=float(dt.sum()),queries=len(dt))
    row=dict(name=name,case=cid,end_s=end,result=result,gate=gate,latency=latency,
             stability_passed=all(v for k,v in gate['checks'].items() if k not in ('position_rms','velocity_rms')))
    write(work/'summary.json',row);report()
    return row


def report():
    lines=['# Own-state and local-contact GP v45','','12-case controlled pilot; all evaluation cases are previously consumed development cases.','',
           '| Arm | Train cases | Input width | Fit s | Max train force % |','|---|---:|---:|---:|---:|']
    for f in sorted((ROOT/'arms').glob('*/fit.json')):
        r=read(f);lines.append(f"| {r['name']} | {len(r['training_cases'])} | {r['features']} | {r['fitting_s']:.3f} | {100*r['max_train_force']:.4f} |")
    lines+=['','| Arm | Case | Offline force % | Nodal impulse RMS Ns |','|---|---|---:|---:|']
    for f in sorted((ROOT/'arms').glob('*/offline/*/metrics.json')):
        r=read(f);lines.append(f"| {f.parents[2].name} | {r['case']} | {100*r['relative_l2']:.4f} | {r['final_nodal_impulse_rms_N_s']:.6f} |")
    lines+=['','| Arm | Case | Horizon us | q RMS mm | v RMS m/s | Predict ms | Pass |','|---|---|---:|---:|---:|---:|---|']
    for f in sorted((ROOT/'fem').glob('*/*/*/summary.json')):
        r=read(f);e=r['result']['error'];lines.append(f"| {r['name']} | {r['case']} | {r['end_s']*1e6:.1f} | {e['position_rms_mm']:.5f} | {e['velocity_rms_m_s']:.5f} | {r['latency']['mean_ms']:.2f} | {r['gate']['passed']} |")
    if (ROOT/'outcome.json').exists():lines+=['','Outcome: '+json.dumps(read(ROOT/'outcome.json'),ensure_ascii=False)]
    (ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def worker():
    begun=time.perf_counter()
    try:
        verify_manifest();preflight()
        if not fit('single_local',['G000'],'local_contact')['passed']:
            write(ROOT/'outcome.json',dict(status='stopped',reason='single trajectory interpolation failed'));return
        deployment_parity()
        wsl=subprocess.run(['wsl.exe','-d','Ubuntu','--','/bin/true'],capture_output=True,timeout=40)
        if wsl.returncode:
            write(ROOT/'FEM_PENDING.json',dict(code=wsl.returncode,stdout=wsl.stdout.decode(errors='replace'),stderr=wsl.stderr.decode(errors='replace')))
        else:
            single=fem('single_local','G000',FULL_END)
            if not single['stability_passed']:
                write(ROOT/'outcome.json',dict(status='stopped',reason='single trajectory FEM stability failed'));return
        for variant in ('full_context','self_only','local_contact'):
            name='pilot_'+variant
            if not fit(name,TRAIN,variant)['passed']:
                write(ROOT/'outcome.json',dict(status='stopped',reason='pilot interpolation failed',arm=name));return
            evaluate(name)
        comparisons=[]
        for cid in DEV:
            a={v:read(ROOT/'arms'/('pilot_'+v)/'offline'/cid/'metrics.json') for v in ('full_context','self_only','local_contact')}
            comparisons.append(dict(case=cid,contact_to_self=a['local_contact']['relative_l2']/a['self_only']['relative_l2'],
                contact_to_full=a['local_contact']['relative_l2']/a['full_context']['relative_l2']))
        write(ROOT/'comparison.json',comparisons)
        if not wsl.returncode:
            r=fem('pilot_full_context','V001',FULL_END)
            if not r['stability_passed']:
                write(ROOT/'outcome.json',dict(status='stopped',reason='pilot baseline FEM stability failed'));return
            for cid in ('V001','S017'):
                met=read(ROOT/'arms/pilot_local_contact/offline'/cid/'metrics.json')
                if met['relative_l2']>read(ROOT/'config.json')['offline_FEM_limit']:
                    write(ROOT/'fem/pilot_local_contact'/cid/'SKIPPED.json',dict(reason='offline force above 25%',value=met['relative_l2']));continue
                short=fem('pilot_local_contact',cid,120e-6)
                if short['gate']['passed']:
                    full=fem('pilot_local_contact',cid,FULL_END)
                    if not full['stability_passed']:break
        write(ROOT/'outcome.json',dict(status='completed',elapsed_s=time.perf_counter()-begun,
             FEM_executed=not bool(wsl.returncode),pilot_cases=12,comparisons=comparisons,
             new_independent_tests=False,baseline_replaced=False))
        verify_manifest()
    except BaseException:
        write(ROOT/'outcome.json',dict(status='failed',traceback=traceback.format_exc(),elapsed_s=time.perf_counter()-begun))
        raise
    finally:
        report()
        write(ROOT/'progress.json',dict(status=read(ROOT/'outcome.json')['status'] if (ROOT/'outcome.json').exists() else 'failed',updated=time.time()))


def host():
    cfg=read(ROOT/'config.json');start=time.monotonic()
    with (ROOT/'worker.log').open('w') as log:
        child=subprocess.Popen([sys.executable,'-u',str(CODE/'run.py'),'--worker'],stdout=log,stderr=log,
                               stdin=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW,cwd=CODE)
        write(ROOT/'host.json',dict(host_pid=os.getpid(),worker_pid=child.pid,started=time.time()))
        reason=None
        while child.poll() is None:
            process=psutil.Process(child.pid)
            memory=sum(p.memory_info().rss for p in [process]+process.children(recursive=True) if p.is_running())
            if time.monotonic()-start>cfg['max_host_s'] or memory>cfg['max_memory_gib']*2**30 or (ROOT/'STOP_REQUESTED').exists():
                reason='bounded resource/stop guard'
                for p in process.children(recursive=True):
                    try:p.terminate()
                    except psutil.NoSuchProcess:pass
                child.terminate();child.wait(timeout=15);break
            time.sleep(2)
        write(ROOT/'host_exit.json',dict(worker_exit_code=child.returncode,reason=reason,elapsed_s=time.monotonic()-start))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--prepare',action='store_true');parser.add_argument('--preflight',action='store_true')
    parser.add_argument('--worker',action='store_true');parser.add_argument('--host',action='store_true');parser.add_argument('--launch',action='store_true')
    args=parser.parse_args()
    if args.prepare:prepare()
    elif args.preflight:preflight()
    elif args.worker:worker()
    elif args.host:host()
    elif args.launch:
        if (ROOT/'host.json').exists():raise RuntimeError('Host already launched; inspect results before any restart')
        with (ROOT/'host.log').open('w') as log:
            p=subprocess.Popen([sys.executable,'-u',str(CODE/'run.py'),'--host'],stdout=log,stderr=log,
                               stdin=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW,cwd=CODE)
        print(json.dumps(dict(host_pid=p.pid,root=str(ROOT))))
