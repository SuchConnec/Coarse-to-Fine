"""Frozen v93 mean plus nominally anchored GP conditioning on real force differences."""
from experiment import *
import gc
import joblib
import psutil
from scipy.linalg import cho_factor,cho_solve
from body_gp import matern
from exact_backend import factor_solve
from body_interface import restore_force
from pair_data import inputs,norm,audit
from secant_gp import conditional_blocks,merged_model


def model_root(tag):
    return SOURCE/'models' if tag=='zero' else ROOT/'models'/tag


def prepare():
    path=ROOT/'training/conditioning.json'
    if path.exists():return read(path)
    guard(600)
    if psutil.virtual_memory().available<12*2**30:raise MemoryError('Need 12 GiB for anchored solve')
    for name in NEW:
        if not read(PERTURB/'data_receipts'/(name+'.json'))['passed']:
            raise ValueError('Unaccepted physical perturbation data: '+name)
    xp,xm,target,rows=audit()
    write(ROOT/'training/pair_audit.json',dict(rows=rows,finite_difference_not_derivative=True,
        not_an_oracle_for_arbitrary_nominal_rollout_states=True))
    np.savez_compressed(ROOT/'training/pairs.npz',xplus=xp,xminus=xm,target=target)
    base=joblib.load(SOURCE/'models/circle/model.joblib')
    x0=np.load(MATRICES/'training/x.npy',mmap_mode='r')
    np.testing.assert_allclose(base.centered_x+base.center,x0,atol=1e-13,rtol=1e-13)
    parent=read(SOURCE/'models/circle/fit.json')
    amplitude,length,_=np.exp(base.theta)
    kernel=np.empty((len(x0),len(x0)),dtype=np.float64,order='F')
    status('build_nominal_anchor_covariance',nominal_rows=len(x0),secants=len(xp))
    for start in range(0,len(x0),256):
        kernel[start:start+256]=amplitude*matern(base.centered_distance(base.centered_x[start:start+256]),length)
    kernel[np.diag_indices_from(kernel)]+=parent['noise']
    audit_solve={}
    began=time.perf_counter()
    def solve(rhs):
        result,info=factor_solve(kernel,rhs,lambda stage,**kw:status('anchor_'+stage,**kw))
        audit_solve.update(info)
        return result
    k0d,response,cov,asymmetry=conditional_blocks(base,xp,xm,solve)
    minimum=float(np.linalg.eigvalsh(cov)[0])
    if minimum < -1e-7 or not np.isfinite(cov).all():
        raise ValueError('Invalid conditional covariance; no automatic jitter: '+str(minimum))
    np.save(ROOT/'training/anchor_response.npy',response)
    np.save(ROOT/'training/conditional_covariance.npy',cov)
    np.save(ROOT/'training/k0d.npy',k0d)
    value=dict(anchor_noise=parent['noise'],secants=len(xp),nominal_rows=len(x0),
        source_mean_frozen=True,min_conditional_eigenvalue=minimum,max_covariance_asymmetry=asymmetry,
        solve=audit_solve,conditioning_s=time.perf_counter()-began,extra_jitter=0.)
    write(path,value)
    del base,kernel,x0,xp,xm,response,k0d,cov
    gc.collect()
    return value


def per_trajectory(pred,y,lineage,role):
    offset=0;result=[];normal=norm()
    for r in lineage:
        sl=slice(offset,offset+r['rows'])
        truth=y[sl]*normal['force_std']+np.tile(normal['force_mean'],49)
        error=(pred[sl]-y[sl])*normal['force_std']
        result.append(dict(**r,role=role,relative_l2=float(np.linalg.norm(error)/np.linalg.norm(truth))))
        offset+=r['rows']
    return result


def cross_validation(cov,target,noise):
    results=[]
    truth_diffs=[]
    for pos,neg in [('P010_pos','P010_neg'),('P014_pos','P014_neg')]:
        yp=inputs(pos)[2];ym=inputs(neg)[2];truth_diffs.append(yp-ym)
    for held in (0,1):
        test=np.arange(held*798,(held+1)*798)
        train=np.arange((1-held)*798,(2-held)*798)
        c=cov[np.ix_(train,train)].copy();c[np.diag_indices_from(c)]+=noise
        beta=cho_solve(cho_factor(c,lower=True),target[train])
        delta=cov[np.ix_(test,train)]@beta
        before=np.linalg.norm(target[test])/np.linalg.norm(truth_diffs[held])
        after=np.linalg.norm(target[test]-delta)/np.linalg.norm(truth_diffs[held])
        results.append(dict(held_perturbation_parent=('T010','T014')[held],
            nominal_parent_remains_in_v93=True,baseline_secant_relative_l2=float(before),
            conditioned_secant_relative_l2=float(after),improvement=1-float(after/before)))
    return results


def fit(tag,noise):
    dest=model_root(tag)/'circle'
    if (dest/'fit.json').exists():return read(dest/'fit.json')
    guard(300)
    b=budget()
    if b['fits']>=MAX_FITS:raise BudgetStop('Two conditional candidate fits exhausted')
    b['fits']+=1;write(ROOT/'state/budget.json',b)
    status('fit_secant_conditioning',candidate=tag,difference_noise=noise)
    began=time.perf_counter()
    p=load(ROOT/'training/pairs.npz');xp,xm,target=p['xplus'],p['xminus'],p['target']
    cov=np.load(ROOT/'training/conditional_covariance.npy')
    response=np.load(ROOT/'training/anchor_response.npy')
    base=joblib.load(SOURCE/'models/circle/model.joblib')
    validation=cross_validation(cov,target,noise)
    c=cov.copy();c[np.diag_indices_from(c)]+=noise
    beta=cho_solve(cho_factor(c,lower=True),target)
    residual=float(np.linalg.norm(c@beta-target)/np.linalg.norm(target))
    if residual>1e-6 or not np.isfinite(beta).all():raise ValueError('Secant solve residual failed')
    gp=merged_model(base,xp,xm,response,beta)
    fit_s=time.perf_counter()-began
    x0=np.load(MATRICES/'training/x.npy',mmap_mode='r');y0=np.load(MATRICES/'training/y.npy',mmap_mode='r')
    lineage=read(MATRICES/'training/data.json')['lineage']
    pred0=gp.predict(x0,np.zeros((1,1)),np.zeros(len(x0),dtype=int))
    per=per_trajectory(pred0,y0,lineage,'nominal')
    prediction={};physical=[]
    for name in NEW:
        value,x,y=inputs(name)
        pred=gp.predict(x,np.zeros((1,1)),np.zeros(len(x),dtype=int))
        prediction[name]=pred
        physical+=per_trajectory(pred,y,[dict(case=name,body=i,rows=399) for i in (0,1)],'real_perturbation')
    per+=physical
    delta_pred=np.concatenate((prediction['P010_pos']-prediction['P010_neg'],prediction['P014_pos']-prediction['P014_neg']))
    expected_delta=target+base.predict(xp,np.zeros((1,1)),np.zeros(len(xp),dtype=int))-base.predict(xm,np.zeros((1,1)),np.zeros(len(xm),dtype=int))
    secant_error=float(np.linalg.norm(delta_pred-expected_delta)/np.linalg.norm(expected_delta))
    baseline_secant_error=float(np.linalg.norm(target)/np.linalg.norm(expected_delta))
    analytic_error=float(np.linalg.norm((delta_pred-expected_delta)+noise*beta)/np.linalg.norm(expected_delta))
    if analytic_error>1e-5:raise ValueError('Merged deployment disagrees with conditional observation algebra')
    max_force=max(r['relative_l2'] for r in per)
    nominal_max=max(r['relative_l2'] for r in per if r['role']=='nominal')
    passed=max_force<=.01 and nominal_max<=.0025 and secant_error<=.5*baseline_secant_error
    result=dict(candidate=tag,difference_noise=noise,fit_s=fit_s,total_s=time.perf_counter()-began,
        per_body_trajectory=per,max_train_force_relative_l2=max_force,nominal_max_relative_l2=nominal_max,
        secant_relative_l2=secant_error,baseline_secant_relative_l2=baseline_secant_error,
        secant_algebra_relative_residual=analytic_error,linear_solve_relative_residual=residual,
        held_out_perturbation_parent=validation,passed=passed,rows=16359,features=3491,outputs=98,
        force_penalty=float(np.mean([(r['relative_l2']/.01)**2 for r in per])),
        nominal_anchor_guard=.0025,full_force_guard=.01,source_mean_frozen=True,
        anchor_mode='Soft zero residual observations at nominal TRAIN, variance 1e-6; verified, not exact invariance')
    dest.mkdir(parents=True,exist_ok=True);joblib.dump(gp,dest/'model.joblib')
    write(dest/'normalization.json',norm());write(dest/'fit.json',result)
    write(model_root(tag)/'locked_hashes.json',{str(dest/n):sha(dest/n) for n in ('model.joblib','normalization.json','fit.json')})
    del gp,base,cov,response,x0,y0,pred0,c,beta,xp,xm,target,p
    gc.collect()
    return result


def verify_model(tag):
    if tag=='zero':return
    for path,digest in read(model_root(tag)/'locked_hashes.json').items():
        if sha(path)!=digest:raise ValueError('Candidate changed')


def table(tag,name):
    path=ROOT/'tables'/tag/'predictions'/(name+'.npz')
    if path.exists():return
    value,rows,_=inputs(name);gp=joblib.load(model_root(tag)/'circle/model.joblib')
    pred=restore_force(scene(name),gp.predict(rows,np.zeros((1,1)),np.zeros(len(rows),dtype=int)),norm(),len(value['starts']))
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,starts=value['starts'],prediction=pred,truth=value['force'])
    write(path.with_suffix('.json'),dict(reference_history=True,deployable=False,
        force_relative_l2=float(np.linalg.norm(pred-value['force'])/np.linalg.norm(value['force']))))


def deployment(tag):
    adapter=module('v106_live_'+tag,ROOT/'code/online.py')
    results={}
    for name in ('T010','P010_pos'):
        value,rows,_=inputs(name);observer=adapter.Predictor(name,model_root(tag));maximum=0.
        try:
            for i in (0,4,40,100,200,398):
                live=observer.from_features(value['raw'][i:i+1],value['valid'][i:i+1],value['starts'][i],value['fields'][i:i+1])
                pred=observer.models['circle'].predict(rows[[i,399+i]],np.zeros((1,1)),np.zeros(2,dtype=int))
                expected=restore_force(scene(name),pred,norm(),1)[0]
                np.testing.assert_allclose(live,expected,atol=1e-3,rtol=2e-6)
                maximum=max(maximum,float(np.max(abs(live-expected))))
        finally:observer.close()
        results[name]=maximum
    _,rows,_=inputs('T010')
    current=joblib.load(model_root(tag)/'circle/model.joblib')
    baseline=joblib.load(SOURCE/'models/circle/model.joblib')
    timings={}
    for label,gp in [('v93',baseline),('candidate',current)]:
        samples=[]
        for k in range(44):
            i=(k*37)%399
            begin=time.perf_counter()
            gp.predict(rows[[i,399+i]],np.zeros((1,1)),np.zeros(2,dtype=int))
            if k>=4:samples.append(time.perf_counter()-begin)
        timings[label]=dict(two_body_query_median_s=float(np.median(samples)),
            two_body_query_p95_s=float(np.percentile(samples,95)),
            force_updates=40,excludes_features_transport_and_FEM=True)
    write(ROOT/'tests'/(tag+'_deployment.json'),dict(passed=True,maximum_difference_n=results,
        timings=timings,query_cost_ratio=timings['candidate']['two_body_query_median_s']/timings['v93']['two_body_query_median_s']))
