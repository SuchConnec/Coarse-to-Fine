"""Independent comparison to measurements kept out of fitting. Only post-seal."""
from fit import *
from native import checked
def parity():
    report=read(ROOT/'comparison.json')
    sel=read(checked(ROOT/'selection.json',report['new_selection_sha256']))
    split=read(checked(ROOT/'split.json',sel['fit_split_sha256']))
    lock=read(ROOT/'new/prediction_lock.json')
    assert H not in split['train_degs'] and H not in sel['train_angles_deg']
    for f in sel['folds']:
        assert H!=f['angle_deg'] and H not in f['donors'] and f['angle_deg'] not in f['donors']
    prev=read(ABC/'selection.json')
    assert sel['nominal_model']==prev['parameters'] and sel['event_length_deg']==2.4
    archive=np.load(ABC/'fold_grid.npz')
    i=int(np.flatnonzero(archive['angles_deg']==H).item()); j=v.PARAMS.index(sel['nominal_model'])
    old=archive['scores'][i,j,1:]
    with np.load(checked(ROOT/'new/prediction.npz',lock['prediction_sha256'])) as z:
        pred=z['impulse_Ns_or_Nms'];dur=z['durations_s']
    info=report['external_force_diagnostic']
    with np.load(checked(Path(info['source']),info['sha256'])) as z:
        truth=z[compact.IMPULSE][:37000]
    assert max(info['max_diff_vs_74ms_F16_SI'].values())==0
    wins={k:report['windows'][k] for k in ('front_touch','shared_support')}
    cum=lambda q:np.vstack((np.zeros((1,115)),np.cumsum(q,axis=0)[49::50]))
    test=v.losses(cum(pred)[None],cum(truth),np.add.reduceat(dur,np.arange(0,len(dur),50)),wins)[0,1:]
    np.testing.assert_allclose(test,old,rtol=1e-8,atol=1.e-10)
    vels=lambda n:report['lanes'][n]['windows']['shared_support']['v_mm_s']
    fractions={}
    for role in ('gp','pd'):
        before,after=vels('old_'+role),vels('new_'+role)
        fractions[role]=100*(after['forefoot']**2-before['forefoot']**2)/(2*(after['rms']**2-before['rms']**2))
    record=dict(held_angle=H,n_training=len(split['train_degs']),inner_folds=len(sel['folds']),
                target_excluded_from_all_inner_folds=True,previous_angle_index=i,previous_candidate_index=j,prior_F_J=old.tolist(),
                front_and_shared_F_J=test.tolist(),max_abs_difference=float(abs(test-old).max()),forefoot_share_of_increase_in_velocity_mse_pct=fractions)
    print(record)
    return record
if __name__=='__main__':print(parity()['max_abs_difference'])
