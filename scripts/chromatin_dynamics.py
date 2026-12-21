"""Shared, data-calibrated relative-chromatin trajectory utilities (units: um, s)."""
from __future__ import annotations
import numpy as np
from scipy.optimize import least_squares

AXES = ["Corrected_X_Distance_um", "Corrected_Y_Distance_um", "Corrected_Z_Distance_um"]

def fit_ou(vectors: np.ndarray, dt: float = 30.0) -> dict:
    """Estimate pooled scalar relaxation time and stationary covariance from trajectories."""
    centered=[]; lag_num=np.zeros(16);lag_den=np.zeros(16); msd=np.zeros(16);counts=np.zeros(16)
    for x in vectors:
        x=np.asarray(x,float)
        if len(x)<3: continue
        mu=np.nanmean(x,axis=0); x=x-mu; centered.append(x[np.isfinite(x).all(axis=1)])
        for lag in range(1,16):
            if len(x)<=lag: continue
            a=x[:-lag];b=x[lag:];ok=np.isfinite(a).all(axis=1)&np.isfinite(b).all(axis=1)
            if not ok.any():continue
            lag_num[lag]+=np.sum(a[ok]*b[ok]);lag_den[lag]+=np.sum(a[ok]*a[ok])
            msd[lag]+=np.sum((b[ok]-a[ok])**2);counts[lag]+=ok.sum()*3
    acf=np.divide(lag_num,lag_den,out=np.full_like(lag_num,np.nan),where=lag_den>0)
    valid=np.isfinite(acf[1:11])&(acf[1:11]>0)&(acf[1:11]<1)
    taus=-np.arange(1,11)[valid]*dt/np.log(acf[1:11][valid]); tau=float(np.median(taus)) if len(taus) else dt
    allc=np.concatenate(centered,axis=0) if centered else np.zeros((0,3)); cov=np.cov(allc,rowvar=False) if len(allc)>3 else np.eye(3)*.01
    two=None
    good=np.isfinite(acf[1:])&(acf[1:]>0); lag_s=np.arange(1,16)*dt
    if good.sum()>=5:
        y=acf[1:][good]; t=lag_s[good]
        def residual(z):
            w=1/(1+np.exp(-z[0])); tf=np.exp(z[1]); ts=np.exp(z[2])
            return w*np.exp(-t/tf)+(1-w)*np.exp(-t/ts)-y
        fit=least_squares(residual,[0,np.log(5),np.log(max(dt,tau))],bounds=([-10,np.log(1),np.log(dt)],[10,np.log(120),np.log(5000)]))
        w=1/(1+np.exp(-fit.x[0]));tf=float(np.exp(fit.x[1]));ts=float(np.exp(fit.x[2]))
        one_rms=float(np.sqrt(np.mean((np.exp(-t/tau)-y)**2)));two_rms=float(np.sqrt(np.mean(fit.fun**2)))
        two={'weight_fast':w,'tau_fast_s':tf,'tau_slow_s':ts,'train_acf_rmse':two_rms,'one_scale_acf_rmse':one_rms,'rmse_improvement_fraction':1-two_rms/one_rms if one_rms else 0.,'cov_fast_um2':(cov*w).tolist(),'cov_slow_um2':(cov*(1-w)).tolist()}
    return {"tau_s":max(dt/10,tau),"stationary_cov_um2":cov.tolist(),"acf":acf.tolist(),"msd_um2":np.divide(msd,counts,out=np.full_like(msd,np.nan),where=counts>0).tolist(),"two_scale_candidate":two}

def exact_ou_step(x, mu, tau_s, cov_um2, dt_s, rng):
    """Exact transition of isotropic-relaxation multivariate stationary OU."""
    rho=np.exp(-dt_s/tau_s); q=max(0.,1-rho*rho)
    return mu+(x-mu)*rho+rng.multivariate_normal(np.zeros(3),cov_um2*q,size=len(x))

def simulate_shared_trajectories(n_loci, n_steps, dt_s, tau_s, cov_um2, mean_cov_um2, rng):
    mu=rng.multivariate_normal(np.zeros(3),mean_cov_um2,size=n_loci)
    x=mu+rng.multivariate_normal(np.zeros(3),cov_um2,size=n_loci)
    out=np.empty((n_steps,n_loci,3),dtype=np.float32)
    for t in range(n_steps):
        x=exact_ou_step(x,mu,tau_s,cov_um2,dt_s,rng);out[t]=x
    return out
