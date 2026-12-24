"""Run two matched free native C52 solutions on the archived 74 ms initial state."""
from fit import ROOT,OLD,read,SHA,H,HOLD,now,publish,np,Path
from native_eval import active,deploy,mesh,replay,checked
from concurrent.futures import ProcessPoolExecutor
import shutil,sys
def configure():
    model=mesh.configure(H,52,end=.074,wide_angle=False)
    wide=mesh.mesh(H,52,wide_angle=True)
    with np.load(OLD/'starter_groups/model.npz') as r:
        for f in ('initial_m','local_m','top','grid','ground_profile_m','heel_contact_nodes','fore_contact_nodes','quad','master'):
            np.testing.assert_array_equal(r[f],model[f])
            np.testing.assert_array_equal(model[f],wide[f])
    assert replay.STEPS==185000
def prep(folder):
    configure()
    lock=read(folder/'prediction_lock.json')
    checked(ROOT/'selection.json',lock['selection_sha256'])
    s=read(ROOT/'selection.json')
    assert not s['uses_target_fine'] and s['angle_deg']==lock['angle_deg']==H and len(s['train_angles_deg'])==115
    assert not set(s['train_angles_deg']).intersection(HOLD)
    assert not set(lock['force_donors']+lock['event_and_reference_donors']).intersection(HOLD)
    if folder.name=='new':
        assert all(s[k]==lock[k] for k in ('event_length_deg','nominal_model','reference_model'))
    pred=checked(folder/'prediction.npz',lock['prediction_sha256'])
    starter=OLD/deploy.native.STARTER
    rec=read(OLD/'nominal/receipt.json')
    assert rec['status']=='native_completed' and rec['end_s']==.074
    checked(starter/'PADTHR_0000_0001.rst',rec['restart_sha256'])
    checked(starter/'PADTHR_0000.rad',rec['starter_sha256'])
    checked(starter/'PADTHR_0001.rad',SHA(OLD/'nominal/PADTHR_0001.rad'))
    checked(starter/'model.npz',SHA(OLD/'nominal/model.npz'))
    checked(OLD.parent/deploy.DLL,rec['callback_sha256'])
    out=folder/'native'
    if not out.exists():
        out.mkdir()
        shutil.copytree(starter,out/deploy.native.STARTER)
        forces=deploy.prepare_predictions(out,pred)
        np.testing.assert_equal(forces.shape,(37000,115))
        publish(out/'inputs.json',dict(created=now(),lock_sha256=SHA(folder/'prediction_lock.json'),
                 phase_sha256=SHA(out/deploy.common.PHASE_FILE),nominal_sha256=SHA(out/'nominal_bins.f64'),
                 starter_sha256=rec['starter_sha256'],restart_sha256=rec['restart_sha256'],callback_sha256=rec['callback_sha256'],
                 engine_sha256=SHA(starter/'PADTHR_0001.rad'),uses_heldout_fine=False))
    pair=read(out/'inputs.json')
    assert pair['lock_sha256']==SHA(folder/'prediction_lock.json')
    assert pair['nominal_sha256']==lock['nominal_sha256']==SHA(out/'nominal_bins.f64')
    assert pair['phase_sha256']==SHA(out/deploy.common.PHASE_FILE) and (out/deploy.common.PHASE_FILE).stat().st_size==184999*56*6*8
    return pair
def work(job):
    variant,name=job
    configure()
    root=ROOT/variant/'native';lane=root/name
    frozen=read(root/'inputs.json')
    old=OLD/name
    control=read(old/'receipt.json')
    f=checked(root/'nominal_bins.f64',frozen['nominal_sha256'])
    force=np.fromfile(f,dtype='<f8').reshape(37000,115)
    if not lane.exists():
        print(now(),variant,name,'starting engine',flush=True)
        deploy.replay_lane(root,name,checked(OLD.parent/deploy.DLL,frozen['callback_sha256']),force)
    active.completed(lane)
    for x in ('threshold_pd.cfg','PADTHR_0001.rad','model.npz',deploy.DLL):
        checked(lane/x,SHA(old/x))
    r=read(lane/'receipt.json')
    for field in ('starter_sha256','restart_sha256','callback_sha256','method','tilt_deg','elements','dt_s','end_s',
                  'nominal_update_s','feedback_update_s','proportional_damping_gains','artificial_pulse','uses_holdout_fine',
                  'feedback_update_cycles','nominal_prediction_bins','max_native_nominal_delta'):
        assert r[field]==control[field],field
    assert r['nominal_sha256']==frozen['nominal_sha256'] and r['max_native_nominal_delta']==0
    assert not r['uses_holdout_fine'] and not r['artificial_pulse']
    if name=='nominal':
        assert r['phase_sha256'] is None and r['feedback_work_J']==r['max_abs_feedback_N']==0
    else:
        assert r['phase_sha256']==frozen['phase_sha256'] and r['max_abs_feedback_N']>0
        assert r['proportional_damping_gains']==[1.e8,2.e4] and r['feedback_update_s']==8.e-7
    audit=read(lane/'audit.json')
    assert len(audit['checks'])==11 and all(audit['checks'].values())==r['physical_checks_passed']
    print(now(),variant,name,'verified; failed:',[k for k,v in audit['checks'].items() if not v],flush=True)
    return dict(path=str(lane),checks=audit['checks'],history_sha256=SHA(lane/'PADTHRT01'),audit_sha256=SHA(lane/'audit.json'),
                receipt_sha256=SHA(lane/'receipt.json'),receipt=r)
def run():
    assert ROOT.resolve(strict=True)==ROOT and ROOT.drive.lower()=='f:'
    outputs=['new']+(['fixed'] if (ROOT/'fixed/prediction_lock.json').exists() else [])
    jobs=[];inputs={}
    for t in outputs:
        inputs[t]=prep(ROOT/t)
        for n in ('nominal','reference_pd'):
            if t=='fixed' and inputs[t]['nominal_sha256']==inputs['new']['nominal_sha256'] and (n=='nominal' or inputs[t]['phase_sha256']==inputs['new']['phase_sha256']):
                continue
            jobs.append((t,n))
    with ProcessPoolExecutor(max_workers=2) as pool:
        results=dict(zip(jobs,pool.map(work,jobs)))
    for t in outputs:
        lanes={n:results.get((t,n),results['new',n]) for n in ('nominal','reference_pd')}
        a,b=[deploy.native.nominal_trace(Path(s['path'])) for s in lanes.values()]
        assert a.shape==b.shape==(185001,118)
        for start in range(0,len(a),4096):
            np.testing.assert_array_equal(a[start:start+4096,3:],b[start:start+4096,3:])
        publish(ROOT/t/'rollout.json',dict(lanes=lanes,applied_tapes_identical=True,
                  samples_per_lane=len(a),uses_heldout_fine=False,inputs=inputs[t],script_sha256=SHA(Path(__file__))))
        print(now(),'sealed',t,flush=True)
if __name__=='__main__':run()
