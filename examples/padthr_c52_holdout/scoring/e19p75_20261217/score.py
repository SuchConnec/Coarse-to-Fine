"""Score sealed rollouts against the original serial 74 ms F16. No refit or tuning here."""
from fit import *
from native import configure,checked,active,replay
from certify_threshold import force_metrics,rms_metrics
from threshold_tilt_gp_score import mask,event_windows
PREV=ARCH/'c52_refit_showcase_20261216_r01/metrics/a19p75'
T=gp.time_axes(.074)[1]
W='shared_support'
def frames(x):
    return np.sqrt(np.mean(np.sum(x*x,axis=-1),axis=-1))
def score_motion(cur,ref,windows):
    results={}
    for key,bounds in windows.items():
        use=mask(T,bounds);time=T[use]
        out=results[key]=dict(samples=int(use.sum()),limits_s=bounds)
        for x,name,scale in [('local_q','q_um',1e6),('local_v','v_mm_s',1e3)]:
            diff=(cur[x]-ref[x])[use]
            e=frames(diff)*scale
            peak=int(e.argmax())
            stat=rms_metrics(cur[x][use],ref[x][use],time)['rms_error']*scale
            np.testing.assert_allclose(stat,np.sqrt(np.trapezoid(e**2,time)/np.ptp(time)),rtol=1e-10)
            out[name]=dict(rms=stat,peak=e[peak],peak_at_ms=1000*time[peak])
            for side in ('heel','forefoot'):
                take=np.isin(replay.FREE,replay.SMALL['grid'][0 if side=='heel' else 1])
                assert take.sum()==28
                out[name][side]=np.sqrt(np.trapezoid(frames(diff[:,take])**2,time)/np.ptp(time))*scale
        if 'impulse' in cur:
            out['reaction']=force_metrics(cur,ref,T,*bounds,.0001)
    return results
def load_previous():
    archive=read(PREV/'metrics.json')
    baseline=read(checked(OLD/'final_score.json',archive['baseline_score']['sha256']))
    assert Path(baseline['fine_path']).name=='a19p75_serial' and baseline['training_angles_deg']==archive['training_angles_deg']
    assert H not in baseline['training_angles_deg'] and len(baseline['training_angles_deg'])==10
    assert baseline['windows_s']==archive['windows_s']
    controls=read(checked(OLD/'rollout_receipt.json',baseline['rollout_receipt_sha256']))
    assert controls['identical_nominal_trace'] and controls['max_nominal_trace_difference']==0
    originals={}
    for route in ('fine','gp','pd','raw'):
        with np.load(PREV/(route+'.npz')) as a:
            np.testing.assert_array_equal(a['time_s'],T)
            originals[route]={k:a[k] for k in ('local_q','local_v','impulse')}
            assert str(a['source_sha256'])==archive['lanes'][route]['history_sha256']
    assert archive['lanes']['fine']['history_sha256']==baseline['fine_t01_sha256']
    wins,_=event_windows(originals['fine'],T,mode='legacy')
    for k,b in wins.items(): np.testing.assert_allclose(b,baseline['windows_s'][k],atol=1e-13)
    return baseline,archive,originals
def label_posthoc(ref):
    m=read(MANIFEST)
    row=next(r for r in m['train'] if r['angle_deg']==H)
    fetch=lambda entry:checked(MANIFEST.parent/entry['path'],entry['sha256'])
    meta=read(fetch(row['metadata']))
    truth=fetch(meta['files']['labels'])
    with np.load(truth) as data,np.load(fetch(m['layout'])) as layout:
        np.testing.assert_array_equal(layout['force_node_ids'],[n+1 for n,axis in replay.DOFS])
        np.testing.assert_array_equal(layout['dof'],[axis for n,axis in replay.DOFS])
        np.testing.assert_array_equal(layout['time_s'][:3701],T)
        eff=layout['durations_s'][:37000]
        truth_force=data[compact.IMPULSE][:37000]/eff[:,None]
        cross={x:float(np.max(np.abs(data['reference_'+x][:3701]-ref[x]))) for x in ('local_q','local_v')}
        return truth_force,eff,dict(source=str(truth),sha256=meta['files']['labels']['sha256'],
             fine_sha256=row['fine_sha256'],max_diff_vs_74ms_F16_SI=cross,
             use='100 ms held-out inverse labels, post-seal force diagnostic only, first 74 ms; native score uses original F16.')
def diagnostic(pred,truth,eff,ref,windows):
    with np.load(pred) as p:
        np.testing.assert_array_equal(p['node_ids'],replay.FREE+1)
        np.testing.assert_array_equal(p['dof'],[axis for n,axis in replay.DOFS])
        np.testing.assert_array_equal(p['force_node_ids'],[n+1 for n,axis in replay.DOFS])
        np.testing.assert_allclose(p['durations_s'],eff,atol=1e-14)
        np.testing.assert_array_equal(p['time_s'],T)
        errors=score_motion(p,ref,windows)
        for key,(a,b) in windows.items():
            use=slice(round(a/2e-6),round(b/2e-6))
            y=errors[key]['force']={}
            for i,name in enumerate(['heel','forefoot']):
                which=np.isin(p['force_node_ids']-1,replay.SMALL['grid'][i])
                diff=(p['force_N_or_Nm'][use][:,which]-truth[use][:,which]).reshape(-1,28,2)
                cum=np.cumsum(diff*eff[use,None,None],axis=0)
                net=diff[:,:,1].sum(axis=-1)
                y[name]=dict(node_xy_N=replay.vector_rms(diff),net_y_N=np.sqrt(np.mean(net**2)),
                             node_cumulative_mNs=replay.vector_rms(cum)*1000,net_y_impulse_mNs=1000*cum[-1,:,1].sum())
        return errors
def main():
    configure()
    variants=['new']+(['fixed'] if (ROOT/'fixed').exists() else [])
    sealed={t:read(ROOT/t/'rollout.json') for t in variants}
    assert all(s['applied_tapes_identical'] and not s['uses_heldout_fine'] for s in sealed.values())
    baseline,archive,sources=load_previous()
    ref=sources['fine'];windows=baseline['windows_s']
    records={}; lens={}
    for key,short in [('raw','raw'),('old_gp','gp'),('old_pd','pd'),('fine','fine')]:
        row=archive['lanes'][short]
        result=score_motion(sources[short],ref,windows)
        for w in windows:
            for field,base in [('q_um','local_q_um'),('v_mm_s','local_v_mm_s')]:
                for k,old in [('rms','rms'),('peak','frame_peak')]:
                    np.testing.assert_allclose(result[w][field][k],row['windows'][w][base][old],atol=1e-8)
            for pad in ('heel','forefoot'):
                np.testing.assert_allclose(result[w]['reaction'][pad]['vertical_rms_error_n'],
                      row['windows'][w]['reaction'][pad]['vertical_rms_error_n'],atol=1e-9)
        records[key]=dict(windows=result,**{f:row[f] for f in ('native_path','checks','failed_checks','history_sha256',
                                                'min_fore_node_gap_um','max_relative_energy_residual')})
    for t in variants:
        for short,method in [('gp','nominal'),('pd','reference_pd')]:
            src=sealed[t]['lanes'][method]; lane=Path(src['path'])
            checked(lane/'PADTHRT01',src['history_sha256'])
            active.completed(lane)
            audit=read(checked(lane/'audit.json',src['audit_sha256']))
            data=active.motion(lane,T)
            result=score_motion(data,ref,windows)
            key=t+'_'+short
            records[key]=dict(native_path=str(lane),checks=audit['checks'],failed_checks=[k for k,v in audit['checks'].items() if not v],
                     history_sha256=src['history_sha256'],max_relative_energy_residual=audit['max_relative_energy_residual'],
                     min_fore_node_gap_um=audit['min_fore_node_gap_m']*1.e6,windows=result)
            out=ROOT/t/'series'/'a19p75'/(short+'.npz')
            out.parent.mkdir(parents=True,exist_ok=True)
            if not out.exists():
                with out.open('xb') as fd:
                    np.savez_compressed(fd,x=data['position_m'],time_s=T,local_q=data['local_q'],local_v=data['local_v'],impulse=data['impulse'])
        publish(ROOT/t/'series'/'a19p75'/'metrics.json',dict(lanes={k:records[t+'_'+k] for k in ('gp','pd')}))
    for route,r in records.items():
        for w in windows:
            for f in ['q_um','v_mm_s']:
                for stat in ['rms','peak']:
                    val=r['windows'][w][f][stat]
                    for label,tag in [('raw','raw'),('ten','old_'+route.split('_')[-1])]:
                        if tag not in records or route=='fine':continue
                        v0=records[tag]['windows'][w][f][stat]
                        r['windows'][w][f][stat+'_reduction_vs_'+label+'_pct']=100*(1.-val/v0)
        print(route,'shared q,v',*(r['windows'][W][x]['rms'] for x in ('q_um','v_mm_s')),'whole v',r['windows']['whole']['v_mm_s']['rms'],r['failed_checks'],flush=True)
    truth,eff,info=label_posthoc(ref)
    oldlock=read(checked(OLD/'prediction_lock.json',baseline['prediction_lock_sha256']))
    preds={'old':checked(Path(oldlock['prediction_path']),oldlock['prediction_sha256'])}
    for t in variants:
        preds[t]=checked(ROOT/t/'prediction.npz',read(ROOT/t/'prediction_lock.json')['prediction_sha256'])
    errors={k:diagnostic(p,truth,eff,ref,windows) for k,p in preds.items()}
    print('post-hoc',info,flush=True)
    print('prediction diagnostics',[(k,d[W]['v_mm_s']['rms'],d[W]['force']['forefoot']) for k,d in errors.items()],flush=True)
    publish(ROOT/'comparison.json',dict(lanes=records,prediction_only=errors,windows=windows,angle_deg=H,common_free_nodes=56,
                  frame_dt_s=20.e-6,end_s=.074,nominal_dt_s=2.e-6,feedback_dt_s=.8e-6,native_step_s=4.e-7,force_bin_s=.0001,
                  source_fine=baseline['fine_path'],reference_history_sha256=baseline['fine_t01_sha256'],old_ten=baseline['training_angles_deg'],
                  old_prediction_hash=oldlock['prediction_sha256'],old_score_sha256=SHA(OLD/'final_score.json'),
                  new_selection_sha256=SHA(ROOT/'selection.json'),new_rollouts={t:SHA(ROOT/t/'rollout.json') for t in variants},
                  external_force_diagnostic=info,scoring_sha256=SHA(Path(__file__))))
if __name__=='__main__':main()
