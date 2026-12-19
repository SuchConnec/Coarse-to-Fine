"""Numerical preflight: analytic gradients, full outputs and zero parity."""
from experiment import *
import learning
from threadpoolctl import threadpool_limits
import tempfile
from unittest.mock import patch


def preflight():
    rng=np.random.default_rng(101)
    z=rng.normal(size=(M,11));x=rng.normal(size=(23,11))
    k=learning.kernel(z,z,3.)
    a=dict(Z=z,length=3.,chol=np.linalg.cholesky(k+1e-8*np.eye(M)))
    phi=learning.features(x,a)
    np.testing.assert_allclose(phi@phi.T,
        learning.kernel(x,z,3.)@np.linalg.solve(k+1e-8*np.eye(M),learning.kernel(z,x,3.)),atol=1e-12)
    class Dummy:
        def predict(self,xx,params,index):return np.tile(np.arange(98),(len(xx),1)).astype(float)
    base=Dummy()
    gp=learning.ResidualGP(base,a,np.zeros((M,OUTPUTS)))
    np.testing.assert_array_equal(gp.predict(x,None,None),base.predict(x,None,None))
    u=rng.normal(size=(M,OUTPUTS))
    np.testing.assert_allclose(learning.ResidualGP(base,a,u).predict(x,None,None)-base.predict(x,None,None),phi@u,atol=1e-13)
    assert set(DYNAMIC_TRAIN)<=set(old.TRAIN)
    assert not set(DYNAMIC_TRAIN)&set(old.DEV+old.TEST)
    assert len(FRESH_RECORDS)==6 and not set(FRESH_RECORDS)&set(old.RECORDS)
    import experiment as experiment_module
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        state=dict(started=time.time(),deadline=time.time()+1000,updates=24,n6_calls=200,
                   other_calls=0,calls=[])
        write(root/'state/budget.json',state)
        with patch.object(experiment_module,'ROOT',root),patch.object(
                old.base.r74.V73,'coordinates',return_value=np.zeros((98,2))):
            try:
                experiment_module.execute(root/'new_run','unused',[])
            except BudgetStop:
                pass
            else:
                raise AssertionError('n6 hard cap did not stop native execution')
            state['deadline']=time.time()-1
            write(root/'state/budget.json',state)
            try:
                experiment_module.guard()
            except BudgetStop:
                pass
            else:
                raise AssertionError('Deadline did not stop work')
    write(ROOT/'tests/preflight.json',dict(passed=True,full_outputs=98,coefficients=1568,
        kernel_whitening=True,zero_residual_exact=True,split_isolation=True,
        solver_cap_enforced=True,deadline_enforced=True,
        limits=dict(updates=MAX_UPDATES,n6=MAX_N6,wall_s=HOST_BUDGET_S)))


def runtime():
    rng=np.random.default_rng(102)
    u=rng.normal(size=(M,OUTPUTS))*1e-4
    direction=rng.normal(size=u.shape);direction/=np.linalg.norm(direction)
    eps=1e-6
    analytic=float(np.sum(learning.analytic(u)[1]*direction))
    numeric=(learning.analytic(u+eps*direction)[0]-learning.analytic(u-eps*direction)[0])/(2*eps)
    np.testing.assert_allclose(analytic,numeric,atol=1e-9,rtol=1e-6)
    a=load(ROOT/'training/inducing.npz')
    x=learning.reference_rows('T010',read(SOURCE/'models/circle/normalization.json'))[[40,439]]
    gp=learning.load_model('zero','circle')
    adapted=learning.ResidualGP(gp,a,u)
    params=np.zeros((1,1));index=np.zeros(2,dtype=int)
    error=np.max(abs(adapted.predict(x,params,index)-gp.predict(x,params,index)-learning.features(x,a)@u))
    assert error<1e-10
    elapsed={}
    for model in (gp,adapted):
        model.predict(x,params,index)
    for label,model in [('v93',gp),('residual',adapted)]:
        durations=[]
        for _ in range(30):
            start=time.perf_counter();model.predict(x,params,index);durations.append(time.perf_counter()-start)
        elapsed[label]=float(np.median(durations))
    write(ROOT/'tests/runtime.json',dict(passed=True,analytic_gradient=analytic,numeric_gradient=numeric,
        deployment_max_error=error,median_two_body_query_s=elapsed,
        overhead_ratio=elapsed['residual']/elapsed['v93']-1,
        timing_scope='model.predict only, excluding descriptors, socket, FEM and disk'))


if __name__=='__main__':
    with threadpool_limits(4):preflight()
