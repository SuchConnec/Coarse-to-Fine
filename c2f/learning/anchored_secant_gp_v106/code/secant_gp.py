"""Gaussian conditioning on exact finite differences, not invented derivatives."""
import numpy as np
from scipy.spatial.distance import cdist
from body_gp import BodyGP,matern


def pair_kernel(a,b,theta):
    amplitude,length,_=np.exp(theta)
    return amplitude*matern(cdist(a,b),length)


def merged_model(base,xplus,xminus,anchor_response,beta):
    # The conditional residual expands onto the original and +/- kernel centers.
    centered=np.concatenate((base.centered_x,xplus-base.center,xminus-base.center))
    coefficients=np.concatenate((base.coefficient-anchor_response@beta,beta,-beta))
    return BodyGP(centered,base.center.copy(),np.einsum('ij,ij->i',centered,centered),
        np.zeros((1,1)),np.zeros(len(centered),dtype=int),coefficients,base.theta.copy())


def conditional_blocks(base,xplus,xminus,solve):
    amplitude,length,_=np.exp(base.theta)
    k0d=(amplitude*matern(base.distance(xplus),length)
        -amplitude*matern(base.distance(xminus),length)).T
    response=solve(k0d)
    raw=(pair_kernel(xplus,xplus,base.theta)+pair_kernel(xminus,xminus,base.theta)
        -pair_kernel(xplus,xminus,base.theta)-pair_kernel(xminus,xplus,base.theta))
    conditional=raw-k0d.T@response
    asymmetry=float(np.max(abs(conditional-conditional.T)))
    return k0d,response,.5*(conditional+conditional.T),asymmetry
