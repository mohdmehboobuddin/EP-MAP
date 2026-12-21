"""Streaming synthetic cohort generation using the Phase 5.3C mechanisms."""
from __future__ import annotations
import hashlib
import numpy as np
from numerical_readiness_coupled import poisson_times, _priming_grid
from hypothetical_models_model_m1 import contact
from numerical_readiness_coupled import stationary_two_scale_path

BASE_DT=.5
BURN=600.
WINDOW=1800.
TAUS=(30.,60.,120.,180.)

def named_seed(label:str,master:int=41769)->int:
    raw=hashlib.sha256(f'{master}|{label}'.encode()).digest()
    return int.from_bytes(raw[:4],'little')

def params_from_registry(model,registry,coupling_scale=1.,basal_scale=1.):
    p=dict(registry['regime_A']['parameters_by_model'][model])
    p['k0_per_s']*=basal_scale
    p['koff_per_s']=p['koff_per_s']
    for key in ('kc_per_s','kh_per_s','q_contact_per_s','km_per_s','kp_per_s'):
        if key in p:p[key]*=coupling_scale
    return p

def params_from_empirical_diagnostic(model,registry):
    src=registry['regime_B']['model_calibration_corrections_diagnostics'][model]['parameters']
    rename={'k0':'k0_per_s','koff':'koff_per_s','lambda_init':'lambda_init_per_s','kc':'kc_per_s','kh':'kh_per_s','q_on':'q_on_per_s','q_off':'q_off_per_s','q_contact':'q_contact_per_s','km':'km_per_s','kp':'kp_per_s','taup':'taup_s','rc':'rc_um','w':'w_um','sigma_locus':'sigma_locus'}
    return {rename[k]:float(v) for k,v in src.items()}

def shared_spatial_path(n_loci,params,registry,rng,base_dt_s=BASE_DT,burnin_s=BURN,window_s=WINDOW):
    sp=registry['empirical_spatial_reference']
    offsets=np.asarray(sp['batch_offsets_um'],float)
    batches=rng.integers(0,len(offsets),n_loci)
    locus=np.zeros((n_loci,3))
    sigma=float(params.get('sigma_locus_lognormal',params.get('sigma_locus',0.)))
    if sigma>0:
        locus=rng.multivariate_normal(np.zeros(3),np.asarray(sp['locus_mean_cov_um2'],float),size=n_loci)
    mean=np.asarray(sp['mean_um'],float)+offsets[batches]+locus
    x=stationary_two_scale_path(n_loci,burnin_s+window_s,base_dt_s,mean,
       np.asarray(sp['within_cov_um2'],float),.16,2.,159.1104380606652,rng)
    return x,batches

def common_streams(n_loci,duration_s,params_by_model,rng,kon_multiplier=None):
    """Common dominating proposals and marks; all family rates are thinned from them."""
    promoter_rates=[];hub_rates=[];lam=max(float(p['lambda_init_per_s']) for p in params_by_model.values())
    for p in params_by_model.values():
        promoter_rates.extend([p['koff_per_s'],p['k0_per_s']+p.get('kc_per_s',0.),p['k0_per_s']+p.get('kh_per_s',0.),p['k0_per_s']+p.get('km_per_s',0.)])
        hub_rates.extend([p.get('q_off_per_s',0.),p.get('q_on_per_s',0.)+p.get('q_contact_per_s',0.)])
    mult=np.ones(n_loci) if kon_multiplier is None else np.asarray(kon_multiplier,float)
    if mult.shape!=(n_loci,) or np.any(mult<=0):raise ValueError('locus multipliers must be positive and match the cohort')
    base_pcap=max(promoter_rates+[1e-12]);hcap=max(hub_rates+[1e-12])
    out=[]
    for _ in range(n_loci):
        pcap=base_pcap*float(mult[_]);pt=poisson_times(pcap,duration_s,rng);ht=poisson_times(hcap,duration_s,rng);it=poisson_times(lam,duration_s,rng)
        out.append({'promoter_t':pt,'promoter_u':rng.random(len(pt)),'hub_t':ht,'hub_u':rng.random(len(ht)),
                    'init_t':it,'init_u':rng.random(len(it)),'promoter_cap':pcap,'hub_cap':hcap,'lambda_cap':lam})
    return out

def simulate_observable(model,params,x_fine,streams,base_dt_s=BASE_DT,dt_s=BASE_DT,
                        burnin_s=BURN,window_s=WINDOW,reporter_taus=TAUS,threshold=.5):
    """Return sampled Tier-2 observables and explicitly separate Tier-1/hidden diagnostics."""
    ratio=int(round(dt_s/base_dt_s))
    if ratio<1 or abs(ratio*base_dt_s-dt_s)>1e-10:raise ValueError('integration step must align to fine path')
    if abs(round(1/base_dt_s)*base_dt_s-1)>1e-10:raise ValueError('1 s observation grid must align to fine path')
    total=burnin_s+window_s;n=x_fine.shape[1];nstep=int(round(total/dt_s));tau=np.asarray(reporter_taus,float)
    locus_mult=np.asarray(params.get('_locus_multipliers',np.ones(n)),float)
    if locus_mult.shape!=(n,) or np.any(locus_mult<=0):raise ValueError('invalid locus activation multipliers')
    if np.any(tau<=0):raise ValueError('reporter persistence must be positive')
    # The common observation grid has one-second actual timestamps, including both boundaries.
    obs_times=burnin_s+np.arange(0,window_s+1,1,dtype=float);nobs=len(obs_times)
    obs_idx=np.rint(obs_times/base_dt_s).astype(int)
    coords=np.asarray(x_fine[obs_idx],np.float32)
    promoter=np.zeros((nobs,n),np.int8);init_count=np.zeros((nobs,n),np.int16)
    reporter={float(t):np.zeros((nobs,n),np.float32) for t in tau}
    contact_grid=np.linalg.norm(x_fine[np.arange(nstep)*ratio],axis=2)
    rc=float(params.get('rc_um',.32));w=float(params.get('w_um',.07))
    c=contact(contact_grid,rc,w) if model in ('M1','M2b','M3') else np.zeros_like(contact_grid)
    if model=='M3':pstart,palpha,psteady,_=_priming_grid(c,dt_s,params['kp_per_s'],params['taup_s'])
    else:pstart=palpha=psteady=None
    obs_map={round(float(t),9):i for i,t in enumerate(obs_times)}
    prom_on_seconds=0.;hub_on_seconds=0.;hub_intervals=[];priming_sample_sum=0.;priming_sample_n=0;accepted_count=0
    hidden_hub=np.zeros((nobs,n),np.int8) if model in ('M2a','M2b') else None
    for j in range(n):
        s=streams[j];ev=[]
        ev.extend((float(t),0,float(u)) for t,u in zip(s['promoter_t'],s['promoter_u']))
        ev.extend((float(t),1,float(u)) for t,u in zip(s['hub_t'],s['hub_u']))
        ev.extend((float(t),2,float(u)) for t,u in zip(s['init_t'],s['init_u']))
        ev.extend((float(t),3,0.) for t in obs_times)
        ev.sort(key=lambda z:(z[0],z[1]));state=0;hub=0;signal=np.zeros(len(tau));last=0.;on_start=None;hub_start=None
        for t,typ,u in ev:
            if state:prom_on_seconds+=max(0.,min(t,total)-max(last,burnin_s))
            if hub:hub_on_seconds+=max(0.,min(t,total)-max(last,burnin_s))
            signal*=np.exp(-max(0.,t-last)/tau);last=t
            step=min(nstep-1,max(0,int(t/dt_s)));cj=float(c[step,j])
            if typ==0:
                if model=='M0':kon=params['k0_per_s']
                elif model=='M1':kon=params['k0_per_s']+params.get('kc_per_s',0.)*cj
                elif model in ('M2a','M2b'):kon=params['k0_per_s']+params.get('kh_per_s',0.)*hub
                else:
                    a=palpha[step,j];steady=psteady[step,j];p0=pstart[step,j]
                    pval=steady+(p0-steady)*np.exp(-a*(t-step*dt_s))
                    kon=params['k0_per_s']+params['km_per_s']*pval
                kon*=locus_mult[j]
                if kon<0 or kon>s['promoter_cap']*(1+1e-9):raise ValueError('promoter dominating rate bound exceeded')
                if state==0 and u<kon/s['promoter_cap']:state=1;on_start=t
                elif state==1 and u<params['koff_per_s']/s['promoter_cap']:
                    state=0
                    if on_start is not None and t>=burnin_s:pass
                    on_start=None
            elif typ==1 and model in ('M2a','M2b'):
                qin=params['q_on_per_s']+(params.get('q_contact_per_s',0.)*cj if model=='M2b' else 0.)
                if qin>s['hub_cap']*(1+1e-9):raise ValueError('hub dominating rate bound exceeded')
                if hub==0 and u<qin/s['hub_cap']:hub=1;hub_start=t
                elif hub==1 and u<params['q_off_per_s']/s['hub_cap']:
                    hub=0
                    if hub_start is not None and t>=burnin_s:hub_intervals.append(max(0.,t-max(hub_start,burnin_s)))
                    hub_start=None
            elif typ==2:
                if state==1 and u<float(params['lambda_init_per_s'])/s['lambda_cap']:
                    for zidx in range(len(tau)):signal[zidx]+=1.
                    if burnin_s<=t<total:
                        accepted_count+=1;ix=int(np.floor(t-burnin_s));init_count[ix,j]+=1
            elif typ==3:
                oi=obs_map[round(t,9)];promoter[oi,j]=state
                if hidden_hub is not None:hidden_hub[oi,j]=hub
                for ti,tval in enumerate(tau):reporter[float(tval)][oi,j]=signal[ti]
        if state:prom_on_seconds+=max(0.,total-max(last,burnin_s))
        if hub:hub_on_seconds+=max(0.,total-max(last,burnin_s))
        if hub and hub_start is not None:hub_intervals.append(max(0.,total-max(hub_start,burnin_s)))
    calls={t:(y>=threshold) for t,y in reporter.items()}
    latent={'promoter_on_fraction':prom_on_seconds/(n*window_s),'initiation_rate_per_locus_s':accepted_count/(n*window_s),
            'hub_on_fraction':hub_on_seconds/(n*window_s),'hub_duration_median_s':float(np.median(hub_intervals)) if hub_intervals else np.nan}
    if model=='M3':
        # The sampled Tier-0 diagnostic is deliberately separate from the classifier observables.
        ps=np.zeros((int(window_s)+1,n),np.float32)
        for j in range(n):
            for i,tm in enumerate(np.arange(0,window_s+1,1)):
                t=burnin_s+tm;st=min(nstep-1,max(0,int(t/dt_s)));a=palpha[st,j];steady=psteady[st,j]
                ps[i,j]=steady+(pstart[st,j]-steady)*np.exp(-a*(t-st*dt_s))
        latent['priming_mean']=float(ps.mean())
    else:latent['priming_mean']=0.
    tier1={'promoter_state':promoter,'initiation_counts_per_second':init_count}
    return {'xyz_um':coords,'reporter':reporter,'calls':calls,'tier1':tier1,'tier0_summary':latent,'hidden_hub':hidden_hub,'timestamps_s':np.arange(0,window_s+1,1,dtype=float),'threshold':threshold}
