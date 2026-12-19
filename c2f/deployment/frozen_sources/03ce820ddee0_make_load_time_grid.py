"""Build a load-resolution time grid using a displacement-error bound.

The bound concerns replacing the correction force by its interval average;
it does not bound errors from the coarse model's internal/contact forces.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np

def frame_table(path: Path):
    a=np.loadtxt(path,ndmin=2)
    if not np.isfinite(a).all():raise ValueError("nonfinite table entry")
    a=a[np.lexsort((a[:,2],a[:,1]))]
    times=np.unique(a[:,1]);nodes=np.unique(a[:,2]).astype(int)
    if len(a)!=len(times)*len(nodes):raise ValueError("incomplete time frames")
    b=a.reshape(len(times),len(nodes),-1)
    if not np.all(b[:,:,2]==nodes[None,:]):raise ValueError("duplicate or missing node")
    if not np.all(b[:,:,1]==times[:,None]):raise ValueError("inconsistent frame time")
    if len(times)<2 or not np.all(np.diff(times)>0):raise ValueError("invalid time axis")
    return times,nodes,b[:,:,3:]

def interval_metrics(times,forces,mass,start,end):
    if start<times[0] or end>times[-1] or end<=start:raise ValueError("interval outside force table")
    knots=np.r_[start,times[(times>start)&(times<end)],end]
    i=np.clip(np.searchsorted(times,knots,side='right')-1,0,len(times)-2)
    w=(knots-times[i])/(times[i+1]-times[i])
    f=forces[i]+w[:,None,None]*(forces[i+1]-forces[i])
    h=np.diff(knots)
    jseg=.5*h[:,None,None]*(f[:-1]+f[1:])
    j0=jseg.sum(axis=0)
    j1=((knots[:-1]-start)[:,None,None]*jseg+
        h[:,None,None]**2*(f[:-1]/6+f[1:]/3)).sum(axis=0)
    length=end-start;average=j0/length
    deviation=np.linalg.norm(f-average[None,:,:],axis=2)
    integral_bound=(.5*h[:,None]*(deviation[:-1]+deviation[1:])).sum(axis=0)
    bound=length*integral_bound/mass
    moment=np.linalg.norm(j1-.5*length*j0,axis=1)/mass
    return float(bound.max()),float(moment.max()),j0

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--force',required=True,type=Path)
    ap.add_argument('--mass-force',required=True,type=Path)
    ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--end',type=float,required=True)
    ap.add_argument('--max-step',type=float,default=9e-6)
    ap.add_argument('--displacement-tol',type=float,default=1e-6)
    args=ap.parse_args()
    if args.displacement_tol<=0 or args.max_step<=0:raise ValueError("positive controls required")
    times,nodes,f=frame_table(args.force)
    mt,mn,m=frame_table(args.mass_force)
    if not np.array_equal(mn,nodes):raise ValueError("mass/force node mismatch")
    mass=m[:,:,0].min(axis=0)
    if np.any(mass<=0):raise ValueError("positive masses required")
    if args.end>times[-1]:raise ValueError("insufficient force coverage")
    t=float(times[0]);grid=[t];records=[];prev=args.max_step
    while t<args.end:
        dt=min(args.max_step,prev*1.5,args.end-t)
        for _ in range(80):
            e,moment,j=interval_metrics(times,f,mass,t,t+dt)
            if e<=args.displacement_tol:break
            dt*=.5
        else:raise RuntimeError("load error bound did not converge")
        if t+dt<=t:raise RuntimeError("time failed to advance")
        records.append((t,t+dt,e,moment))
        t+=dt;grid.append(t);prev=dt
    args.out.parent.mkdir(parents=True,exist_ok=True)
    np.savetxt(args.out,np.c_[np.arange(len(grid)),grid,np.ones(len(grid))],
               fmt=['%d','%.16E','%d'],header='cycle time node_id')
    np.savetxt(args.out.with_suffix('.intervals.csv'),records,delimiter=',',
               header='start,end,displacement_bound_m,first_moment_error_m')
    info={'points':len(grid),'displacement_tolerance_m':args.displacement_tol,
          'max_bound_m':max(r[2] for r in records),'max_first_moment_error_m':max(r[3] for r in records),
          'min_step':min(np.diff(grid)),'max_step':max(np.diff(grid))}
    args.out.with_suffix('.json').write_text(json.dumps(info,indent=2))
    print(json.dumps(info))
if __name__=='__main__':main()
