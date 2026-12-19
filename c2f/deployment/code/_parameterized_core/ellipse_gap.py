from __future__ import annotations
from pathlib import Path
import numpy as np
from scipy.optimize import brentq

def placement(row):
    delta=float(row['initial_surface_gap_m']);offset=float(row['offset_m'])
    matrices=[];rotations=[];axes=[]
    for ratio,angle in zip(row['axis_ratios'],row['initial_angles_deg']):
        a=.08*np.sqrt(ratio);b=.08/np.sqrt(ratio);th=np.deg2rad(angle)
        rot=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]])
        matrices.append(rot@np.diag([a*a,b*b])@rot.T);rotations.append(rot);axes.append((a,b))
    def support(phi):
        normal=np.array([np.cos(phi),np.sin(phi)])
        p=[A@normal/np.sqrt(normal@A@normal) for A in matrices]
        return p[0]+p[1]+delta*normal,p,normal
    phi=brentq(lambda v:support(v)[0][1]-offset,-np.pi/2,np.pi/2,xtol=1e-14)
    separation,p,normal=support(phi)
    assert separation[0]>0 and abs(separation[1]-offset)<1e-11
    # Facing supporting planes have gap delta, attained by these two boundary points.
    np.testing.assert_allclose(separation-p[0]-p[1],delta*normal,atol=1e-13,rtol=1e-11)
    parameters=[]
    for i,point in enumerate((p[0],-p[1])):
        local=rotations[i].T@point;ab=np.array(axes[i])
        np.testing.assert_allclose(np.sum((local/ab)**2),1.,atol=1e-13)
        parameters.append(float(np.arctan2(local[1]/ab[1],local[0]/ab[0])))
    centers=np.array([[-separation[0]/2,-offset/2],[separation[0]/2,offset/2]])
    return centers,dict(minimum_distance_m=float(delta),closest_parameters_rad=parameters,
        construction='Supporting points of ellipse Minkowski sum plus gap disk; normal-plane separation certified',
        closest_normal=normal.tolist(),support_gap_residual_m=float(np.linalg.norm(separation-p[0]-p[1]-delta*normal)))
