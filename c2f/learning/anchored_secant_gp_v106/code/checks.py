"""Test joint linear-observation GP against conditioned deployment algebra."""
from experiment import *
import copy
from body_gp import fit_gp
from secant_gp import conditional_blocks,pair_kernel,merged_model
from pair_data import inputs
from threadpoolctl import threadpool_limits
import rollout


def preflight():
    rng=np.random.default_rng(106)
    x=rng.normal(size=(8,5));y=rng.normal(size=(8,3));q=rng.normal(size=(5,5))
    xp=x[:4]+.1*rng.normal(size=(4,5));xm=x[:4]-.1*rng.normal(size=(4,5))
    target=rng.normal(size=(4,3));theta=np.log([2.,2.,1.]);noise0=.02;noiseD=.01
    base,_=fit_gp(x.copy(),y,np.zeros((1,1)),np.zeros(8,dtype=int),theta,noise0)
    k00=pair_kernel(x,x,theta)+noise0*np.eye(8)
    k0d,response,cov,asymmetry=conditional_blocks(base,xp,xm,lambda b:np.linalg.solve(k00,b))
    beta=np.linalg.solve(cov+noiseD*np.eye(4),target)
    model=merged_model(base,xp,xm,response,beta)
    dense=np.block([[k00,k0d],[k0d.T,cov+k0d.T@response+noiseD*np.eye(4)]])
    rhs=np.concatenate((np.zeros_like(y),target))
    cross=np.concatenate((pair_kernel(q,x,theta),pair_kernel(q,xp,theta)-pair_kernel(q,xm,theta)),axis=1)
    parent=base.predict(q,np.zeros((1,1)),np.zeros(5,dtype=int))
    expected=parent+cross@np.linalg.solve(dense,rhs)
    actual=model.predict(q,np.zeros((1,1)),np.zeros(5,dtype=int))
    np.testing.assert_allclose(actual,expected,atol=1e-10,rtol=1e-10)
    identity=merged_model(base,xp,xm,response,np.zeros_like(beta))
    np.testing.assert_allclose(identity.predict(q,np.zeros((1,1)),np.zeros(5,dtype=int)),parent,atol=1e-12,rtol=1e-12)
    swapped=merged_model(base,xm,xp,-response,-beta)
    np.testing.assert_allclose(swapped.predict(q,np.zeros((1,1)),np.zeros(5,dtype=int)),actual,atol=1e-12,rtol=1e-12)
    assert np.linalg.eigvalsh(cov)[0]>0 and asymmetry<1e-12
    correction_at_anchors=model.predict(x,np.zeros((1,1)),np.zeros(8,dtype=int))-base.predict(x,np.zeros((1,1)),np.zeros(8,dtype=int))
    np.testing.assert_allclose(correction_at_anchors,noise0*response@beta,atol=1e-11,rtol=1e-11)
    lineage=read(MATRICES/'training/data.json')['lineage']
    for row in lineage:assert row['case'] in old.TRAIN and row['case'] not in old.DEV+old.TEST
    for name in NEW:
        assert PARENTS[name] in old.TRAIN and name not in old.DEV+old.TEST
        assert read(PERTURB/'data_receipts'/(name+'.json'))['passed']
        value,features,forces=inputs(name)
        assert features.shape==(798,3491) and forces.shape==(798,98)
        assert np.isfinite(features).all() and np.isfinite(forces).all()
        np.testing.assert_allclose(np.diff(value['starts']),TAU,atol=1e-14,rtol=0)
        # The current accepted perturbation dataset uses zero body frame angle.
        assert all(b.angle_deg==0 for b in scene(name).bodies)
    assert MAX_N6==1+len(NEW)+len(CANDIDATES)*len(DYNAMIC_TRAIN)+4+len(old.ANCHORS)+len(old.TEST)
    comparisons={}
    for n in old.DEV:
        a=read(rollout.baseline_folder(n)/'summary.json');b=read(rollout.baseline_folder(n,True)/'summary.json')
        gap=rollout.gap(rollout.baseline_folder(n),rollout.baseline_folder(n,True))
        comparisons[n]=dict(autonomous=copy.deepcopy(a),teacher=copy.deepcopy(b),
            parent_autonomous=a,parent_teacher=b,current_gap=copy.deepcopy(gap),parent_gap=gap)
    assert not rollout.paired_gate(comparisons)['eligible']
    comparisons['E015']['autonomous']['error']['v_rms_m_s']*=.85
    comparisons['E015']['current_gap']['v_gap_m_s']*=.75
    assert rollout.paired_gate(comparisons)['eligible']
    comparisons['E005']['autonomous']['error']['q_rms_mm']*=1.11
    assert not rollout.paired_gate(comparisons)['eligible']
    write(ROOT/'tests/preflight.json',dict(passed=True,seed=106,joint_conditioning_parity=True,
        zero_rhs_identity=True,sign_swap_invariance=True,positive_conditional_covariance=True,
        soft_anchor_formula=True,real_perturbation_receipts=True,split_train_only=True,
        physical_time_grid=True,unchanged_gate_fixtures=True,budget_arithmetic=True))


if __name__=='__main__':
    with threadpool_limits(4):preflight()
