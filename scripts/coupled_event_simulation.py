"""Coupled fine-path spatial and exact event-driven regulatory simulation."""
from __future__ import annotations
import numpy as np
from model_calibration_corrections_simulation import seed
from hypothetical_models_model_m1 import contact
from model_calibration_corrections_events import detect_bursts

def poisson_times(rate,duration,rng):
    if rate<=0:return np.empty(0)
    out=[];t=0.
    while True:
        t+=float(rng.exponential(1/rate))
        if t>=duration:break
        out.append(t)
    return np.asarray(out,float)

def retain_initiations_in_on_intervals(candidate_times,on_intervals):
    """Retain Poisson candidates inside half-open, event-derived ON intervals."""
    t=np.asarray(candidate_times,float);keep=np.zeros(len(t),bool)
    for a,b in on_intervals: keep|=(t>=a)&(t<b)
    return t[keep]

def causal_reporter_signal(initiation_times,observation_times,tau_s):
    """Exact causal exponential response, sampled after all events at each time."""
    if tau_s<=0:raise ValueError('tau_s must be positive')
    events=np.sort(np.asarray(initiation_times,float));obs=np.asarray(observation_times,float);out=np.zeros(len(obs));signal=0.;last=0.;i=0
    for j,t in enumerate(obs):
        while i<len(events) and events[i]<=t:
            signal*=np.exp(-(events[i]-last)/tau_s);last=events[i];signal+=1.;i+=1
        signal*=np.exp(-(t-last)/tau_s);last=t;out[j]=signal
    return out

def common_event_streams(n_loci,duration_s,rng,promoter_cap=0.05,hub_cap=0.05,initiation_rate=0.04):
    """Common candidate times/uniform marks reused across every family and dt."""
    out=[]
    for _ in range(n_loci):
        cap=float(np.asarray(promoter_cap).reshape(-1)[_] if np.asarray(promoter_cap).ndim else promoter_cap)
        pt=poisson_times(cap,duration_s,rng);pu=rng.random(len(pt))
        ht=poisson_times(hub_cap,duration_s,rng);hu=rng.random(len(ht))
        it=poisson_times(initiation_rate,duration_s,rng)
        out.append({'promoter':(pt,pu),'promoter_cap':cap,'hub':(ht,hu),'hub_cap':float(hub_cap),'initiation':it})
    return out

def stationary_two_scale_path(n_loci,total_s,base_dt_s,mean_um,within_cov_um2,weight_fast,tau_fast_s,tau_slow_s,rng):
    """Exact stationary transitions on the declared fine grid."""
    steps=int(round(total_s/base_dt_s));mean=np.asarray(mean_um,float);cov=np.asarray(within_cov_um2,float)
    def fac(c):
        v,u=np.linalg.eigh((c+c.T)/2);return u@np.diag(np.sqrt(np.maximum(v,1e-12)))
    lf=fac(cov*weight_fast);ls=fac(cov*(1-weight_fast))
    rf=np.exp(-base_dt_s/tau_fast_s);rs=np.exp(-base_dt_s/tau_slow_s)
    sf=np.sqrt(1-rf*rf);ss=np.sqrt(1-rs*rs)
    f=rng.normal(size=(n_loci,3))@lf.T;s=rng.normal(size=(n_loci,3))@ls.T
    x=np.empty((steps+1,n_loci,3),float);x[0]=mean+f+s
    for k in range(1,steps+1):
        f=rf*f+sf*(rng.normal(size=(n_loci,3))@lf.T)
        s=rs*s+ss*(rng.normal(size=(n_loci,3))@ls.T)
        x[k]=mean+f+s
    return x

def _priming_grid(r_contact,dt,kp,taup):
    nstep,n=r_contact.shape;start=np.zeros((nstep+1,n),float);alpha=kp*r_contact+1/taup;steady=np.divide(kp*r_contact,alpha,out=np.zeros_like(alpha),where=alpha>0)
    integ=np.zeros(nstep,float)
    for k in range(nstep):
        a=alpha[k];p0=start[k];e=np.exp(-a*dt)
        integ[k]=np.sum(steady[k]*dt+(p0-steady[k])*(-np.expm1(-a*dt))/a)
        start[k+1]=steady[k]+(p0-steady[k])*e
    return start,alpha,steady,integ

def _close_metrics(x,base_dt_s,burnin_s,window_s,threshold_um=0.1):
    i0=int(round(burnin_s/base_dt_s));i1=int(round((burnin_s+window_s)/base_dt_s))
    close=np.linalg.norm(x[i0:i1],axis=2)<threshold_um
    durations=[]
    for j in range(close.shape[1]):
        z=close[:,j];starts=np.flatnonzero(z&~np.r_[False,z[:-1]])
        ends=np.flatnonzero(z&~np.r_[z[1:],False])+1
        durations.extend(((ends-starts)*base_dt_s).tolist())
    return float(close.mean()),float(np.median(durations)) if durations else 0.

def _one_trajectory(model,params,x_fine,streams,dt_s,base_dt_s,burnin_s,window_s,reporter_tau_s,threshold,kon_multiplier=None):
    total=burnin_s+window_s;n_loci=x_fine.shape[1];ratio=int(round(dt_s/base_dt_s));nstep=int(round(total/dt_s));
    mult=np.ones(n_loci) if kon_multiplier is None else np.asarray(kon_multiplier,float)
    r=np.linalg.norm(x_fine[np.arange(nstep)*ratio],axis=2);rc=params.get('rc_um',0.32);w=params.get('w_um',0.07)
    c=contact(r,rc,w) if model in ('M1','M2b','M3') else np.zeros_like(r)
    if model=='M3':pstart,palpha,psteady,pinteg=_priming_grid(c,dt_s,params['kp_per_s'],params['taup_s'])
    else:pstart=palpha=psteady=None;pinteg=np.zeros(nstep)
    sample_times=np.arange(30.,total+1e-9,30.);frame_times=burnin_s+np.arange(30.,window_s+1e-9,30.)
    obs_map={round(float(t),9):i for i,t in enumerate(sample_times)}
    distances=np.linalg.norm(x_fine[np.rint(sample_times/base_dt_s).astype(int)],axis=2)
    calls=np.zeros((len(sample_times),n_loci),bool);signals=np.zeros_like(calls,dtype=float)
    latent_on=0.;hub_on=0.;init_count=0;hub_durations=[];z=np.zeros(n_loci,np.int8);hub=np.zeros(n_loci,np.int8);zstart=np.zeros(n_loci);hstart=np.zeros(n_loci);signal=np.zeros(n_loci);last_t=np.zeros(n_loci)
    for j in range(n_loci):
        ev=[]
        pt,pu=streams[j]['promoter'];ht,hu=streams[j]['hub'];it=streams[j]['initiation'];pcap=streams[j]['promoter_cap'];hcap=streams[j]['hub_cap']
        ev.extend((float(t),0,float(u)) for t,u in zip(pt,pu));ev.extend((float(t),1,float(u)) for t,u in zip(ht,hu));ev.extend((float(t),2,0.) for t in it);ev.extend((float(t),3,0.) for t in sample_times)
        ev.sort(key=lambda y:(y[0],y[1]));state=0;hstate=0;p_on_start=0.;h_on_start=0.;sig=0.;last=0.;ninit=0;pon=0.;hon=0.;hdu=[]
        for t,typ,u in ev:
            # Exact ON time is integrated over the interval since the previous event.
            if state: pon+=max(0.,min(t,total)-max(last,burnin_s))
            if hstate: hon+=max(0.,min(t,total)-max(last,burnin_s))
            if reporter_tau_s>0: sig*=np.exp(-max(0.,t-last)/reporter_tau_s)
            last=t;step=min(nstep-1,max(0,int(t/dt_s)));cj=float(c[step,j]);
            if typ==0:
                if model=='M0':kon=params['k0_per_s']
                elif model=='M1':kon=params['k0_per_s']+params['kc_per_s']*cj
                elif model in ('M2a','M2b'):kon=params['k0_per_s']+params['kh_per_s']*hstate
                else:
                    tau=params['taup_s'];a=palpha[step,j];ps=psteady[step,j];p0=pstart[step,j]
                    ptv=ps+(p0-ps)*np.exp(-a*(t-step*dt_s));kon=params['k0_per_s']+params['km_per_s']*ptv
                kon*=mult[j]
                if state==0 and u<kon/pcap:state=1;p_on_start=t
                elif state==1 and u<params['koff_per_s']/pcap:
                    state=0
            elif typ==1 and model in ('M2a','M2b'):
                q01=params['q_on_per_s']+(params.get('q_contact_per_s',0.)*cj if model=='M2b' else 0.)
                if hstate==0 and u<q01/hcap:hstate=1;h_on_start=t
                elif hstate==1 and u<params['q_off_per_s']/hcap:
                    hstate=0;dur=max(0.,min(t,burnin_s+window_s)-max(h_on_start,burnin_s))
                    if dur>0:hdu.append(dur)
            elif typ==2 and state==1:
                sig+=1.;ninit+=int(burnin_s<=t<burnin_s+window_s)
            elif typ==3:
                oi=obs_map[round(t,9)];signals[oi,j]=sig;calls[oi,j]=sig>=threshold
        # close final intervals at the observation boundary.
        if state:pon+=max(0.,min(total,total)-max(last,burnin_s))
        if hstate:
            hon+=max(0.,min(total,total)-max(last,burnin_s));dur=max(0.,total-max(h_on_start,burnin_s))
            if dur>0:hdu.append(dur)
        latent_on+=pon;hub_on+=hon;init_count+=ninit;hub_durations.extend(hdu)
    score_frames=frame_times/burnin_s if False else np.arange(30.,window_s+1e-9,30.)
    # samples after burn-in correspond to tail rows of the all-time observation sequence.
    keep=np.flatnonzero(sample_times>burnin_s);scalls=calls[keep];ssig=signals[keep];sdist=distances[keep]
    active_fraction=float(scalls.any(axis=0).mean());frame_fraction=float(scalls.mean())
    paired=[];lmean=np.nanmean(sdist,axis=0)
    for j in range(n_loci):
        a=sdist[scalls[:,j],j];b=sdist[~scalls[:,j],j]
        if len(a) and len(b):paired.append(float(a.mean()-b.mean()))
    active=scalls.any(axis=0);active_effect=float(np.nanmean(lmean[active])-np.nanmean(lmean[~active])) if active.any() and (~active).any() else np.nan
    burst_d=[]
    for j in range(n_loci):
        ev=detect_bursts(np.arange(1,len(score_frames)+1),score_frames,scalls[:,j],30.)
        burst_d.extend([e['duration_s'] for e in ev if e['onset_detected'] and not e['right_censored']])
    pr_mean=float(pinteg[int(round(burnin_s/dt_s)):].sum()/(n_loci*window_s)) if model=='M3' else 0.
    hubdur=float(np.median(hub_durations)) if hub_durations else 0.
    return {'latent_promoter_occupancy':latent_on/(n_loci*window_s),'initiation_rate_per_locus_second':init_count/(n_loci*window_s),
        'close_encounter_occupancy_100nm':float('nan'),'close_encounter_median_duration_s':float('nan'),
        'hub_occupancy':hub_on/(n_loci*window_s),'hub_duration_median_s':hubdur,'priming_mean':pr_mean,
        'reporter_q50':float(np.quantile(ssig,.5)),'reporter_q90':float(np.quantile(ssig,.9)),
        'observed_active_locus_fraction':active_fraction,'burst_duration_median_s':float(np.median(burst_d)) if burst_d else np.nan,
        'paired_distance_effect_nm':float(np.mean(paired)*1000) if paired else np.nan,
        'active_inactive_distance_effect_nm':active_effect*1000,'frame_positive_fraction':frame_fraction,
        'mean_distance_um':float(np.mean(sdist)),'n_paired_loci':len(paired),'n_bursts':len(burst_d)}

def simulate_coupled_variant(model,params,x_fine,streams,dt_s,base_dt_s,burnin_s,window_s,reporter_tau_s,threshold,close_metrics=None,kon_multiplier=None):
    out=_one_trajectory(model,params,x_fine,streams,dt_s,base_dt_s,burnin_s,window_s,reporter_tau_s,threshold,kon_multiplier)
    close,cdur=close_metrics if close_metrics is not None else _close_metrics(x_fine,base_dt_s,burnin_s,window_s)
    out['close_encounter_occupancy_100nm']=close;out['close_encounter_median_duration_s']=cdur
    return out

def constant_hazard_validation(n_loci,duration_s,k_on,k_off,lambda_init,rng):
    cap=max(k_on,k_off,1e-15);p=[];u=[]
    for _ in range(n_loci):
        t=poisson_times(cap,duration_s,rng);u.append(rng.random(len(t)));p.append(t)
    init=[poisson_times(lambda_init,duration_s,rng) for _ in range(n_loci)]
    on_time=0.;events=0
    for j in range(n_loci):
        ev=[(t,0,float(v)) for t,v in zip(p[j],u[j])]+[(t,1,0.) for t in init[j]];ev.sort();state=0;last=0.
        for t,typ,v in ev:
            if state:on_time+=t-last
            last=t
            if typ==0:
                rate=k_on if state==0 else k_off
                if v<rate/cap:state=1-state
            elif state:events+=1
        if state:on_time+=duration_s-last
    return on_time/(n_loci*duration_s),events/(n_loci*duration_s)
