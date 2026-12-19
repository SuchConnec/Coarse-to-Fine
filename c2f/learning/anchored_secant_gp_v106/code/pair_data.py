"""Read real +/- perturbations; never fabricate a label for a mixed history."""
from experiment import *
import joblib
from body_interface import feature_rows
from body_gp import rotation


def norm():
    return read(SOURCE/'models/circle/normalization.json')


def inputs(name):
    value=load(prepared_path(name))
    geometry=scene(name)
    rows,_=feature_rows(geometry,value['raw'],value['valid'],value['starts'],norm(),value['fields'])
    n=len(value['starts']);normal=norm()
    ys=[]
    for b in (0,1):
        f=value['force'][:,b*49:(b+1)*49] @ rotation(geometry.bodies[b].angle_deg)
        ys.append(((f-normal['force_mean'])/normal['force_std']).reshape(n,98))
    return value,rows,np.concatenate(ys)


def audit():
    baseline=joblib.load(SOURCE/'models/circle/model.joblib')
    plus=[];minus=[];targets=[];result=[]
    for parent,pos,neg in [('T010','P010_pos','P010_neg'),('T014','P014_pos','P014_neg')]:
        vp,xp,yp=inputs(pos);vm,xm,ym=inputs(neg)
        np.testing.assert_array_equal(vp['starts'],vm['starts'])
        pp=baseline.predict(xp,np.zeros((1,1)),np.zeros(len(xp),dtype=int))
        pm=baseline.predict(xm,np.zeros((1,1)),np.zeros(len(xm),dtype=int))
        rp,rm=yp-pp,ym-pm
        odd,even=.5*(rp-rm),.5*(rp+rm)
        total=np.sum(odd*odd)+np.sum(even*even)
        row=dict(parent=parent,positive=pos,negative=neg,
            odd_residual_squared_fraction=float(np.sum(odd*odd)/total),
            positive_baseline_force_relative_l2=float(np.linalg.norm(rp)/np.linalg.norm(yp)),
            negative_baseline_force_relative_l2=float(np.linalg.norm(rm)/np.linalg.norm(ym)),
            even_relative_to_pair_force=float(np.linalg.norm(even)/np.sqrt(.5*(np.sum(yp*yp)+np.sum(ym*ym)))),
            secant_baseline_relative_l2=float(np.linalg.norm(rp-rm)/np.linalg.norm(yp-ym)),
            predicted_to_true_secant_norm=float(np.linalg.norm(pp-pm)/np.linalg.norm(yp-ym)),
            secant_direction_cosine=float(np.sum((pp-pm)*(yp-ym))/(np.linalg.norm(pp-pm)*np.linalg.norm(yp-ym))))
        result.append(row)
        plus.append(xp);minus.append(xm);targets.append(rp-rm)
    return np.concatenate(plus),np.concatenate(minus),np.concatenate(targets),result


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(4):
        _,_,_,rows=audit()
        print(json.dumps(rows,indent=2))
