"""Outer 19.75 degree holdout. E family fixed, selection rerun entirely inside the training set."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,sys,hashlib,os
import numpy as np
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'padthr_abc_20261215_r01'))
from protocol import gp,compact,MANIFEST,EXPECTED,SHA,read,now,ARCH,ROOT as ABC
import validate as v
from native_eval import publish
ROOT=ARCH/'c52_E_19p75_20261217_r01'
H=19.75
OLD=ARCH/'c52_gp_angle_holdout_20261129_r01/a19p75'
HOLD=[1.,9.,15.,H,23.,29.]
EDGES,CLOCK,GRID=gp.time_axes(.1)
E=[i for i,p in enumerate(v.PARAMS) if p['k'] and p['cap']]
assert len(E)==180
def select_events(folds):
    trials=[]
    for length in [None,*gp.LENGTHS_DEG]:
        err=[]; failures=[]
        for h,ds in folds:
            try: ev=gp._events(ds,h.angle,length)
            except gp.PhaseCoverageError:
                failures.append(h.angle);continue
            assert ev.topology==h.events.topology and len(ev.times_s)>2
            err.append(gp._rms(ev.times_s[1:-1]-h.events.times_s[1:-1]))
        trials.append(dict(length_deg=length,loss_s=float(np.mean(err)) if not failures else None,
                           inadmissible=failures,errors_s=err))
    return min((t for t in trials if t['loss_s'] is not None),key=lambda t:t['loss_s'])['length_deg'],trials
def cv_fold(args):
    h,ds,event,bins=args
    keep=v.group_indices(ds,h.angle,8)
    local=[ds[i] for i in keep]
    w=v.angular_weights(local,h.angle)[len(gp.LENGTHS_DEG):]
    weights=np.stack([gp._weights(ds,h.angle,length) for length in gp.LENGTHS_DEG])
    ref_scores=[]
    scores=[]
    for warp in gp.WARPS:
        ref=gp._reference_donors(ds,event,warp,CLOCK)
        preds=(weights@ref.reshape(len(ds),-1)).reshape(len(weights),*ref.shape[1:])
        del ref
        for pred in preds:
            ref_scores.append(gp._reference_errors(pred,h,CLOCK)[0])
        del preds
        paths=[v.base_map(event,d.events,warp,GRID) for d in local]
        rates=np.array([r for _,r in paths])
        y0=np.stack([gp._cumulative_at(d.cumulative_impulse,path) for d,(path,r) in zip(local,paths)])
        for cap in v.CAPS:
            alpha=v.limiter(rates,cap)
            tapes=y0.copy()
            for i in np.flatnonzero(alpha<1.):
                tapes[i]=v.transport(local[i].cumulative_impulse,GRID,paths[i][0],alpha[i],cap)
            pred=(v.weight_table(w,rates,cap)@tapes.reshape(len(local),-1)).reshape(len(w),len(GRID),-1)
            scores.append(v.losses(pred,h.cumulative_impulse[::50],bins,h.windows))
    sc=np.concatenate(scores,axis=0)
    if h.angle in (19.5,20.):
        full=v.one_fold((h,ds,event),bins)
        np.testing.assert_allclose(sc,full[E],atol=1e-10,rtol=1e-9,equal_nan=True)
    return sc,ref_scores
def refit(training,layout):
    folds=[];out=[]
    for i,h in enumerate(training):
        if i==0 or i==len(training)-1:continue
        try:ds=gp.compatible_donors(training[:i]+training[i+1:],h.angle)
        except gp.PhaseCoverageError:out.append(h.angle);continue
        assert len(ds)>1 and not set([h.angle,*HOLD]).intersection(d.angle for d in ds)
        folds.append((h,ds))
    assert len(folds)==95 and len(out)==18
    length,trials=select_events(folds)
    print(now(),'folds',len(folds),'event length',length,flush=True)
    bins=np.add.reduceat(layout['durations_s'],np.arange(0,len(EDGES)-1,50))
    work=[(h,ds,gp._events(ds,h.angle,length),bins) for h,ds in folds]
    output=[]
    with ThreadPoolExecutor(4) as pool:
        for i,res in enumerate(pool.map(cv_fold,work),1):
            output.append(res)
            if i%5==0:print(now(),i,'of',len(work),flush=True)
    scores,ref=np.stack([r[0] for r in output]),np.stack([r[1] for r in output])
    good=np.isfinite(scores[:,0,:,0])
    assert good[:,:2].all() and good[:,2].sum()==51 and np.all(np.isfinite(scores)==good[:,None,:,None])
    weights=np.array([gp.WINDOW_WEIGHTS[k] for k in v.WINDOWS])
    vals=(np.nansum(scores[:,:,:,0]*weights[None,None,:],axis=2)/(good@weights)[:,None]).mean(axis=0)
    idx=min((i for i in range(len(E)) if vals[i]<=vals.min()+1e-11),key=lambda i:v.tiebreak(E[i]))
    rcfg=[dict(warp=warp,length_deg=l) for warp in gp.WARPS for l in gp.LENGTHS_DEG]
    cfg=v.PARAMS[E[idx]]
    refcfg=rcfg[int(ref.mean(axis=0).argmin())]
    with (ROOT/'inner_cv.npz').open('xb') as f:
        np.savez_compressed(f,angle_deg=[h.angle for h,_ in folds],scores=scores,reference_losses=ref,
                            shared=good[:,2],candidates=E)
    result=dict(angle_deg=H,held_out=HOLD,train_angles_deg=[r.angle for r in training],
                fit_split_sha256=SHA(ROOT/'split.json'),strategy='E',event_length_deg=length,event_trials=trials,
                reference_model=refcfg,nominal_model=cfg,reference_grid=rcfg,reference_mean_losses=ref.mean(axis=0).tolist(),
                algorithm_sha256=SHA(Path(v.__file__)),source_sha256=SHA(Path(__file__)),fold_grid_sha256=SHA(ROOT/'inner_cv.npz'),
                nominal_grid=[v.PARAMS[i] for i in E],E_F_loss=vals.tolist(),best_F=vals[idx],shared_mean_FJ=scores[good[:,2],idx,2].mean(),
                folds=[dict(angle_deg=h.angle,donors=[r.angle for r in ds]) for h,ds in folds],unresolved=out,
                shared_count=int(good[:,2].sum()),uses_target_fine=False,completed_at=now())
    publish(ROOT/'selection.json',result)
    print(now(),'E',cfg,'ref',refcfg,'event',length,flush=True)
    return result
def predict(training,layout,fit,folder):
    ds=gp.compatible_donors(training,H)
    ev=gp._events(ds,H,fit['event_length_deg'])
    p=fit['nominal_model']
    local=[ds[i] for i in v.group_indices(ds,H,p['k'])]
    assert H not in [d.angle for d in ds] and len(ds)==35
    w=gp._weights(local,H,p['length_deg'])
    maps=[v.base_map(ev,d.events,p['warp'],EDGES) for d in local]
    rates=np.array([r for _,r in maps])
    alpha=v.limiter(rates,p['cap'])
    weights=v.weight_table(w[None],rates,p['cap'])[0]
    cum=np.zeros_like(local[0].cumulative_impulse)
    for d,(path,_),a,wt in zip(local,maps,alpha,weights):
        if wt: cum+=wt*v.transport(d.cumulative_impulse,EDGES,path,a,p['cap'])
    impulse=np.diff(cum,axis=0)
    np.testing.assert_allclose(impulse.sum(axis=0),sum(wt*d.cumulative_impulse[-1] for wt,d in zip(weights,local)),rtol=1e-9,atol=1e-11)
    force=impulse/layout['durations_s'][:,None]
    r=fit['reference_model']
    wr=gp._weights(ds,H,r['length_deg'])
    q,vel=np.tensordot(wr,gp._reference_donors(ds,ev,r['warp'],CLOCK),axes=1)
    assert all(np.isfinite(x).all() for x in (q,vel,force))
    folder.mkdir(exist_ok=False)
    n=37000;m=3701
    dest=folder/'prediction.npz'
    with dest.open('xb') as fd:
        np.savez(fd,angle_deg=H,node_ids=layout['node_ids'],force_node_ids=layout['force_node_ids'],dof=layout['dof'],
                 durations_s=layout['durations_s'][:n],interval_start_s=EDGES[:n],impulse_Ns_or_Nms=impulse[:n],
                 force_N_or_Nm=force[:n],time_s=CLOCK[:m],local_q=q[:m],local_v=vel[:m])
    lock=dict(at=now(),model='E',angle_deg=H,uses_holdout_fine=False,uses_training_target=False,
              fitted_on_s=.1,native_end_s=.074,force_bins=n,reference_frames=m,clipped_without_rescaling=True,
              force_donors=[d.angle for d in local],event_and_reference_donors=[r.angle for r in ds],
              weights=weights.tolist(),raw_weights=w.tolist(),max_rates=rates.tolist(),blend=alpha.tolist(),
              reference_weights=wr.tolist(),event_times_s=ev.times_s.tolist(),event_names=['+'.join(g) for g in ev.labels],
              nominal_model=p,reference_model=r,event_length_deg=fit['event_length_deg'],selection_sha256=SHA(ROOT/'selection.json'),
              prediction_sha256=SHA(dest),nominal_sha256=hashlib.sha256(force[:n].tobytes()).hexdigest(),
              full_100ms_force_sha256=hashlib.sha256(force.tobytes()).hexdigest(),topology=ev.overlap_class)
    publish(folder/'prediction_lock.json',lock)
    print(now(),'predicted',folder,lock['force_donors'],lock['weights'],flush=True)
def main():
    assert ROOT.drive.lower()=='f:' and ROOT.resolve()==ROOT
    assert SHA(MANIFEST)==EXPECTED['dataset'] and SHA(Path(gp.__file__))==EXPECTED['source']
    m=read(MANIFEST)
    assert len(m['train'])==116
    m['train']=[r for r in m['train'] if r['angle_deg']!=H]
    m['holdout_angles_deg']=HOLD
    keep=[d['angle_deg'] for d in compact._rows(m)]
    assert keep==sorted(set(np.arange(121)*.25)-set(HOLD)) and len(keep)==115
    ROOT.mkdir(exist_ok=True)
    publish(ROOT/'split.json',dict(source=str(MANIFEST),source_sha256=SHA(MANIFEST),compact_root=str(MANIFEST.parent),
                                   train_degs=keep,holdouts=HOLD,train=m['train'],target=H,phase_mode='multi_regime',
                                   source_horizon_s=.1,replay_horizon_s=.074))
    print(now(),'loading 115 only',flush=True)
    training,layout=compact.load_training(m,'multi_regime',root=MANIFEST.parent)
    assert keep==[d.angle for d in training]
    print(now(),'loaded',flush=True)
    if (ROOT/'selection.json').exists():
        sel=read(ROOT/'selection.json')
        assert sel['fit_split_sha256']==SHA(ROOT/'split.json') and SHA(ROOT/'inner_cv.npz')==sel['fold_grid_sha256']
    else:sel=refit(training,layout)
    predict(training,layout,sel,ROOT/'new')
    fixed=dict(event_length_deg=2.4,nominal_model=dict(k=8,cap=2.,length_deg=.15,warp='with_release'),
               reference_model=dict(warp='with_release',length_deg=.30))
    if any(sel[k]!=v for k,v in fixed.items()):
        predict(training,layout,fixed,ROOT/'fixed')
if __name__=='__main__':
    with threadpool_limits(1):main()
