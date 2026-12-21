"""Phase 5.3B bounded Sobol calibration and coupled stochastic simulator."""
from __future__ import annotations
import hashlib
import numpy as np
from scipy.stats import qmc
from model_calibration_corrections_events import detect_bursts,summarize_bursts
from hypothetical_models_model_m1 import contact
from hypothetical_models_promoter import initiate,promoter_step
from hypothetical_models_model_m2 import hub_step
from hypothetical_models_model_m3 import priming_step

MASTER=41769
def seed(label):return int.from_bytes(hashlib.sha256(f'{MASTER}:{label}'.encode()).digest()[:4],'big')
def sobol_parameters(kind,n=64,seed_value=MASTER):
    names=['k0','koff','lambda_init','sigma_locus']
    names+= {'M0':[],'M1':['kc','rc','w'],'M2a':['kh','q_on','q_off'],'M2b':['kh','q_on','q_off','q_contact','rc','w'],'M3':['km','kp','taup','rc','w']}[kind]
    u=qmc.Sobol(d=len(names),scramble=True,seed=seed_value).random(n)
    bounds={'k0':(5e-6,.01,'log'),'koff':(5e-5,.05,'log'),'lambda_init':(.001,.2,'log'),'sigma_locus':(0,.5,'linear'),
    'kc':(1e-6,.02,'log'),'kh':(1e-6,.02,'log'),'km':(1e-6,.02,'log'),'q_on':(5e-6,.05,'log'),'q_off':(5e-5,.05,'log'),'q_contact':(1e-6,.02,'log'),
    'rc':(.03,.8,'linear'),'w':(.005,.4,'linear'),'kp':(5e-6,.05,'log'),'taup':(1.,1800.,'log')}
    out=[]
    for row in u:
        p={}
        for k,z in zip(names,row):
            if k=='sigma_locus':p[k]=[0.,.25,.5][min(2,int(z*3))];continue
            lo,hi,scale=bounds[k];p[k]=float(np.exp(np.log(lo)+z*(np.log(hi)-np.log(lo)))) if scale=='log' else float(lo+z*(hi-lo))
        out.append(p)
    return out

def exact_step(x,tau,cov,dt,rng):
    rho=np.exp(-dt/tau);return x*rho+rng.multivariate_normal(np.zeros(3),cov*max(0.,1-rho*rho),size=len(x))

def simulate(kind,pars,spatial,n_loci,seed_label,dt=1.,burnin_s=600.,window_s=1800.,cadence_s=30.,reporter_tau_s=60.,frozen_threshold=None,spatial_seed=None,threshold_target=.02,track_fine=False):
    rng=np.random.default_rng(seed(seed_label));srng=np.random.default_rng(seed(spatial_seed or seed_label+':spatial'))
    n=int(n_loci);steps=int(round((burnin_s+window_s)/dt));stride=int(round(cadence_s/dt))
    # Shared hierarchical locus/batch means: batch offsets sampled from training batch centers;
    # within-batch locus means are variance-corrected to avoid adding observed track noise twice.
    mean=np.asarray(spatial['mean_um']);batch_offsets=np.asarray(spatial['batch_offsets_um']);loc_cov=np.asarray(spatial['locus_mean_cov_um2']);within=np.asarray(spatial['within_cov_um2'])
    if len(batch_offsets):
        nb=min(5,max(1,int(np.ceil(n/20))));group=np.arange(n)%nb; sampled=batch_offsets[srng.integers(0,len(batch_offsets),nb)];off=sampled[group]
    else:off=np.zeros((n,3))
    mu=mean+off+srng.multivariate_normal(np.zeros(3),loc_cov,size=n)
    model=spatial['selected_model']; latent_cov=within.copy(); noise_cov=np.asarray(spatial.get('observation_noise_cov_um2',np.zeros((3,3))))
    tau=spatial.get('tau_s',120.); two=spatial.get('two_scale')
    if model=='two_timescale_ou' and two:
        tf=float(two['tau_fast_s']);ts=float(two['tau_slow_s']);w=float(two['weight_fast']);cf=within*w;cs=within*(1-w)
        uf=srng.multivariate_normal(np.zeros(3),cf,size=n);us=srng.multivariate_normal(np.zeros(3),cs,size=n);x=mu+uf+us
    else:
        if model=='ou_plus_iid_nugget':
            frac=float(spatial.get('nugget_fraction',0.));latent_cov=within*(1-frac);noise_cov=within*frac
        x=mu+srng.multivariate_normal(np.zeros(3),latent_cov,size=n)
    z=np.zeros(n,dtype=np.int8);hub=np.zeros(n,dtype=np.int8);prime=np.zeros(n);signal=np.zeros(n);sigma=float(pars.get('sigma_locus',0.));mult=np.exp(srng.normal(-.5*sigma*sigma,sigma,n)) if sigma>0 else np.ones(n)
    frames=[];times=[];latent_coords=[];coords=[];signals=[];on=[];hubobs=[];primeobs=[];iniobs=[];accum=np.zeros(n)
    promoter_ontotal=0;init_total=0;hub_ontotal=0;close_window_hits=0;close_window_total=0;close_runs=np.zeros(n);close_durations=[];hub_runs=np.zeros(n);hub_durations=[];prime_window_sum=0.
    cutoff=.1 # um fluorescent-label separation proxy; not molecular-contact truth
    for it in range(steps):
        if model=='two_timescale_ou' and two:
            uf=exact_step(uf,tf,cf,dt,srng);us=exact_step(us,ts,cs,dt,srng);x=mu+uf+us
        else:x=exact_step(x,tau,latent_cov,dt,srng)
        r=np.linalg.norm(x,axis=1)
        if kind in ('M1','M2b','M3'): c=contact(r,pars['rc'],pars['w'])
        if kind=='M0':kon=np.full(n,pars['k0'])
        elif kind=='M1':kon=pars['k0']+pars['kc']*c
        elif kind=='M2a':
            hub=hub_step(hub,np.full(n,pars['q_on']),pars['q_off'],dt,rng);kon=pars['k0']+pars['kh']*hub
        elif kind=='M2b':
            q01=pars['q_on']+pars['q_contact']*c;hub=hub_step(hub,q01,pars['q_off'],dt,rng);kon=pars['k0']+pars['kh']*hub
        elif kind=='M3':
            prime=priming_step(prime,r,pars['kp'],pars['taup'],dt,pars['rc'],pars['w']);kon=pars['k0']+pars['km']*prime
        else:raise ValueError(kind)
        kon=np.maximum(0,kon*mult)
        # Initiation is integrated conditional on the beginning-of-step state, then exact CTMC transition.
        count=initiate(z,pars['lambda_init'],dt,rng);accum+=count
        signal=signal*np.exp(-dt/reporter_tau_s)+count
        z=promoter_step(z,kon,np.full(n,pars['koff']),dt,rng)
        active=r<cutoff
        for j in range(n):
            if active[j]:close_runs[j]+=dt
            elif close_runs[j]>0:close_durations.append(float(close_runs[j]));close_runs[j]=0.
        for j in range(n):
            if hub[j]:hub_runs[j]+=dt
            elif hub_runs[j]>0:hub_durations.append(float(hub_runs[j]));hub_runs[j]=0.
        if abs((it+1)*dt-burnin_s)<dt*1e-6:
            close_runs.fill(0);close_durations=[];hub_runs.fill(0);hub_durations=[]
        if (it+1)*dt>burnin_s:
            promoter_ontotal+=int(z.sum());hub_ontotal+=int(hub.sum());prime_window_sum+=float(prime.sum());init_total+=int(count.sum());close_window_hits+=int(active.sum());close_window_total+=n
        if (it+1)%stride==0 and (it+1)*dt>burnin_s:
            t=float((it+1)*dt-burnin_s);latent_coords.append(x.copy());coords.append(x.copy());signals.append(signal.copy());on.append(z.copy());hubobs.append(hub.copy());primeobs.append(prime.copy());iniobs.append(accum.copy());frames.append(int(round(t/cadence_s)));times.append(t);accum.fill(0)
    if frozen_threshold is None:
        # Achieved call fraction is a calibration constraint. Threshold is selected on training simulated signal only.
        threshold=_threshold_by_prevalence(np.asarray(signals),threshold_target)
    else:threshold=float(frozen_threshold)
    call=np.asarray(signals)>=threshold;coords=np.asarray(coords);dist=np.linalg.norm(coords,axis=2);durations=[];events=[]
    for j in range(n):
        e=detect_bursts(frames,times,call[:,j],cadence_s);events.extend([{**x,'locus_index':j} for x in e]);durations.append(summarize_bursts(e))
    close_durations += [float(x) for x in close_runs if x>0];hub_durations += [float(x) for x in hub_runs if x>0]
    return {'latent_xyz':np.asarray(latent_coords),'observed_xyz':np.asarray(coords),'distance':dist,'measurement_noise_cov_um2':noise_cov,'reporter_signal':np.asarray(signals),'promoter_state':np.asarray(on),'hub_state':np.asarray(hubobs),'priming_state':np.asarray(primeobs),'initiation_counts':np.asarray(iniobs),'calls':call,'threshold':threshold,'threshold_tied':_threshold_tie(np.asarray(signals),threshold),'frame_positive_fraction':float(call.mean()),'active_locus_fraction':float(call.any(axis=0).mean()),'latent_on_fraction':promoter_ontotal/max(1,n*int(round(window_s/dt))),'initiation_rate_per_locus_second':init_total/max(1,n*int(round(window_s/dt))*dt),'close_occupancy':close_window_hits/max(1,close_window_total),'close_duration_median_s':float(np.median(close_durations)) if close_durations else 0.,'hub_occupancy':hub_ontotal/max(1,n*int(round(window_s/dt))),'hub_duration_median_s':float(np.median(hub_durations)) if hub_durations else 0.,'priming_mean':prime_window_sum/max(1,n*int(round(window_s/dt))),'burst_summaries':durations,'events':events,'times_s':np.asarray(times),'frames':np.asarray(frames),'fine_step_s':dt}

def _threshold_by_prevalence(signal,target):
    x=np.asarray(signal,float).ravel(); unique=np.unique(x)
    if len(unique)==1:return float(np.nextafter(unique[0],np.inf))
    candidates=np.r_[np.nextafter(unique[0],-np.inf),(unique[:-1]+unique[1:])/2,np.nextafter(unique[-1],np.inf)]
    fr=np.array([(x>=t).mean() for t in candidates]);return float(candidates[np.argmin(np.abs(fr-target))])
def _threshold_tie(signal,threshold):
    x=np.asarray(signal);return int(np.sum(x==threshold))
def summarize_sim(sim):
    d=sim['distance'];z=d.ravel();valid=np.isfinite(z);q=np.quantile(z[valid],[.1,.25,.5,.75,.9]);
    return {'n_loci':d.shape[1],'n_frames':d.shape[0],'valid_spatial_n':int(valid.sum()),'distance_mean_um':float(np.mean(z[valid])),'distance_quantiles_um':{'0.1':float(q[0]),'0.25':float(q[1]),'0.5':float(q[2]),'0.75':float(q[3]),'0.9':float(q[4])},'between_locus_mean_distance_sd_um':float(np.nanmean(d,axis=0)[np.isfinite(np.nanmean(d,axis=0))].std(ddof=1)),'active_locus_fraction':sim['active_locus_fraction'],'frame_positive_fraction':sim['frame_positive_fraction'],'threshold':sim['threshold'],'threshold_tie_count':sim['threshold_tied'],'latent_on_fraction':sim['latent_on_fraction'],'initiation_rate_per_locus_second':sim['initiation_rate_per_locus_second'],'close_occupancy':sim['close_occupancy'],'close_duration_median_s':sim['close_duration_median_s'],'hub_occupancy':sim['hub_occupancy'],'hub_duration_median_s':sim['hub_duration_median_s'],'priming_mean':sim['priming_mean'],'reporter_quantiles':{str(k):float(np.quantile(sim['reporter_signal'],k)) for k in [.1,.5,.9]},'burst_duration_quantiles_s':_event_quantiles(sim,'duration_quantiles_s'),'interburst_quantiles_s':_event_quantiles(sim,'interburst_quantiles_s')}
def _event_quantiles(sim,key):
    ev=[e for e in sim['events'] if e['onset_detected'] and not e['right_censored']]
    if key=='duration_quantiles_s':v=[e['duration_s'] for e in ev]
    else:
        starts=sorted((e['locus_index'],e['start_time_s']) for e in sim['events'] if e['onset_detected']);v=[]
        for j in set(x[0] for x in starts):
            t=[x[1] for x in starts if x[0]==j];v.extend(np.diff(t).tolist())
    return {str(q):float(np.quantile(v,q)) for q in [.25,.5,.75]} if v else {}
