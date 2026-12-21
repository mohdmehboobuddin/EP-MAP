"""Finite-window spatial simulation and shared empirical/synthetic estimators."""
from __future__ import annotations
import numpy as np

def trajectory_statistics(paths, mask, lag_frames=None):
    """B-like per-locus-centred ACF/MSD on true frame indices.

    paths: (replicate, frame, locus, xyz); mask: (frame, locus) complete-vector mask.
    Missing vectors are excluded without compressing time.
    """
    x=np.asarray(paths,float)
    if x.ndim==3: x=x[None,...]
    m=np.asarray(mask,bool)
    if x.ndim!=4 or m.shape!=x.shape[1:3]: raise ValueError('path/mask shape mismatch')
    if lag_frames is None: lag_frames=np.arange(1,min(16,x.shape[1]))
    good=m[None,:,:,None]
    mean=np.divide(np.where(good,x,0.).sum(axis=1,keepdims=True),good.sum(axis=1,keepdims=True),out=np.zeros((x.shape[0],1,x.shape[2],3)),where=good.sum(axis=1,keepdims=True)>0)
    c=np.where(good,x-mean,np.nan)
    out=[]
    for lag in lag_frames:
        if lag<=0 or lag>=x.shape[1]: continue
        a=c[:,:-lag];b=c[:,lag:];ok=m[None,:-lag,:]&m[None,lag:,:]
        aa=np.where(ok[:,:,:,None],a,0.);bb=np.where(ok[:,:,:,None],b,0.)
        cross=np.sum(aa*bb,axis=(1,2,3));da=np.sum(aa*aa,axis=(1,2,3));db=np.sum(bb*bb,axis=(1,2,3))
        displacement=np.where(ok[:,:,:,None],x[:,lag:]-x[:,:-lag],0.)
        msd=np.sum(displacement*displacement,axis=(1,2,3));support=np.sum(ok,axis=(1,2))
        acf=np.divide(cross,np.sqrt(da*db),out=np.full(x.shape[0],np.nan),where=(da>0)&(db>0))
        msd=np.divide(msd,support,out=np.full(x.shape[0],np.nan),where=support>0)
        out.append({'lag_frames':int(lag),'valid_vector_pairs':support,'acf':acf,'msd_um2':msd})
    return out

def _factor(cov):
    v,u=np.linalg.eigh((np.asarray(cov,float)+np.asarray(cov,float).T)/2)
    return u@np.diag(np.sqrt(np.maximum(v,1e-12)))

def sampled_single_ou(n_rep,n_locus,n_frame,cov,tau_s,dt_s,rng):
    """Exact stationary OU transitions at the sampled grid."""
    cov=np.asarray(cov,float);L=_factor(cov);rho=np.exp(-dt_s/tau_s);scale=np.sqrt(max(0.,1-rho*rho))
    x=np.empty((n_rep,n_frame,n_locus,3),float)
    state=rng.normal(size=(n_rep,n_locus,3))@L.T;x[:,0]=state
    for t in range(1,n_frame):
        state=rho*state+scale*(rng.normal(size=(n_rep,n_locus,3))@L.T);x[:,t]=state
    return x

def sampled_two_ou(n_rep,n_locus,n_frame,cov,weight_fast,tau_fast_s,tau_slow_s,dt_s,rng):
    cov=np.asarray(cov,float);lf=_factor(cov*weight_fast);ls=_factor(cov*(1-weight_fast))
    rf=np.exp(-dt_s/tau_fast_s);rs=np.exp(-dt_s/tau_slow_s);sf=np.sqrt(max(0.,1-rf*rf));ss=np.sqrt(max(0.,1-rs*rs))
    xf=np.empty((n_rep,n_frame,n_locus,3));xs=np.empty_like(xf)
    f=rng.normal(size=(n_rep,n_locus,3))@lf.T;s=rng.normal(size=(n_rep,n_locus,3))@ls.T;xf[:,0]=f;xs[:,0]=s
    for t in range(1,n_frame):
        f=rf*f+sf*(rng.normal(size=(n_rep,n_locus,3))@lf.T)
        s=rs*s+ss*(rng.normal(size=(n_rep,n_locus,3))@ls.T)
        xf[:,t]=f;xs[:,t]=s
    return xf+xs

def slow_ou_plus_observation_noise(n_rep,n_locus,n_frame,cov,tau_s,noise_fraction,dt_s,rng):
    if not 0<=noise_fraction<1: raise ValueError('noise fraction must lie in [0,1)')
    latent=sampled_single_ou(n_rep,n_locus,n_frame,cov*(1-noise_fraction),tau_s,dt_s,rng)
    noise=rng.normal(size=latent.shape)@_factor(cov*noise_fraction).T
    return latent+noise

def theoretical_acf(lag_s,kind,*,tau_s=None,weight_fast=None,tau_fast_s=None,tau_slow_s=None,noise_fraction=None):
    lag=np.asarray(lag_s,float)
    if kind=='single_ou': return np.exp(-lag/float(tau_s))
    if kind=='two_ou': return float(weight_fast)*np.exp(-lag/float(tau_fast_s))+(1-float(weight_fast))*np.exp(-lag/float(tau_slow_s))
    if kind=='slow_plus_noise': return (1-float(noise_fraction))*np.exp(-lag/float(tau_s))
    raise ValueError(kind)

def coupled_downsample(fine_path,base_dt_s,dt_s):
    ratio=round(dt_s/base_dt_s)
    if abs(ratio*base_dt_s-dt_s)>1e-10: raise ValueError('coarse step not aligned to fine path')
    if ratio<1: raise ValueError('dt must be at least base dt')
    x=np.asarray(fine_path)
    return x[:,::ratio] if x.ndim==4 else x[::ratio]
