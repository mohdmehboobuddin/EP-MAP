"""Phase 5.3B corrected events, timestamp-aware spatial validation and staged calibration."""
from __future__ import annotations
import sys,json,hashlib,platform,subprocess,importlib.metadata
from pathlib import Path
import numpy as np,pandas as pd,scipy,matplotlib,sklearn,statsmodels,requests
ROOT=Path(__file__).resolve().parents[1]; SCRIPTS=ROOT/'scripts';sys.path.insert(0,str(SCRIPTS))
RAW=ROOT/'data/raw/elife-41769-supp6-v1.csv'; OUT=ROOT/'results/model_calibration_corrections'; FIG=ROOT/'figures/model_calibration_corrections'; PRO=ROOT/'protocols/model_calibration_corrections'
TRAIN=['Batch72','Batch73','Batch75','Batch78','Batch80'];DEV=['Batch82','Batch86'];FOCAL='Sox2-MS2_ESC';SEED=41769
from model_calibration_corrections_events import detect_bursts,summarize_bursts,original_interval_summaries
from model_calibration_corrections_spatial import XYZ,batch_summaries,timestamp_dynamics,inner_spatial_cv,profile_spatial_models,fit_shared_distribution
from model_calibration_corrections_simulation import sobol_parameters,simulate,summarize_sim,seed,_threshold_by_prevalence
from model_calibration_corrections_observation import reference_observation,resample_empirical_mask
from hypothetical_models_model_m3 import priming_step
from hypothetical_models_promoter import initiate,promoter_step
from hypothetical_models_model_m2 import hub_step

COLS=['Cell_Line','Batch','Locus_ID','C1_T_Value_frame','C1_T_Value_sec',*XYZ,'Corrected_XYZ_Distance_um','Norm_MS2_Signal','Pass_Filter','Active_Transcribing']
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def hash_files(paths):return {str(p.relative_to(ROOT)):sha(p) for p in paths}
def load():
 d=pd.read_csv(RAW,usecols=COLS);d=d[d.Cell_Line.eq(FOCAL)].copy();d['Pass_Filter']=d.Pass_Filter.astype('boolean');d['Active_Transcribing']=d.Active_Transcribing.astype('boolean');return d
def event_records(frame,batches):
 rows=[];old=[]
 for (cell,b,l),g in frame[frame.Batch.isin(batches)].sort_values('C1_T_Value_sec').groupby(['Cell_Line','Batch','Locus_ID'],sort=False):
  g=g.sort_values('C1_T_Value_sec');f=g.C1_T_Value_frame.to_numpy();t=g.C1_T_Value_sec.to_numpy(float);c=g.Pass_Filter.to_numpy(dtype=object)
  ev=detect_bursts(f,t,c,30.)
  for e in ev:rows.append({'Cell_Line':cell,'Batch':b,'Locus_ID':l,**e})
  for e in original_interval_summaries(f,t,c,30.):old.append({'Cell_Line':cell,'Batch':b,'Locus_ID':l,**e})
 return pd.DataFrame(rows),pd.DataFrame(old)
def burst_targets(events,group='cohort'):
 if events.empty:return {}
 detected=events[events.onset_detected];x=detected[~detected.right_censored];dur=x.duration_s.to_numpy(float)
 ibis=[]
 for _,g in detected.groupby(['Batch','Locus_ID']):
  ibis.extend(np.diff(np.sort(g.start_time_s.to_numpy(float))))
 return {'n_candidate_onsets':int(events.onset_detected.sum()),'n_left_censored':int(events.left_censored.sum()),'n_right_censored':int(events.right_censored.sum()),'n_uncensored_detected':len(dur),'duration_quantiles_s':{str(q):float(np.quantile(dur,q)) for q in [0,.25,.5,.75,1]} if len(dur) else {},'interburst_quantiles_s':{str(q):float(np.quantile(ibis,q)) for q in [.25,.5,.75]} if ibis else {}}
def empirical_targets(d,batches):
 q=d[d.Batch.isin(batches)];events,_=event_records(d,batches);dist=q.Corrected_XYZ_Distance_um.dropna();loc=q.groupby(['Batch','Locus_ID']).agg(active=('Active_Transcribing','max'),any_positive=('Pass_Filter','max'),mean_distance=('Corrected_XYZ_Distance_um','mean'))
 dyn=timestamp_dynamics(q,batches)
 return {'n_loci':int(len(loc)),'n_rows':len(q),'valid_spatial_n':int(len(dist)),'spatial_fraction':float(len(dist)/len(q)),'distance_mean_um':float(dist.mean()),'distance_sd_um':float(dist.std()),'distance_quantiles_um':{str(x):float(dist.quantile(x)) for x in [.1,.25,.5,.75,.9]},'between_locus_mean_distance_sd_um':float(loc.mean_distance.dropna().std()),'active_locus_fraction':float(loc.active.mean()),'any_positive_locus_fraction':float(loc.any_positive.mean()),'frame_positive_fraction':float(q.Pass_Filter.mean()),'events':burst_targets(events),'dynamics':dyn,'max_signal_tie_fraction':None}
def empirical_burst_comparison(d):
 rows=[]
 for label,batches in [('training_innercv',TRAIN),('previous_development_holdout',DEV)]:
  ev,old=event_records(d,batches);s=burst_targets(ev);old_d=old.original_interval_duration_s.to_numpy(float) if len(old) else np.array([]);corrected=ev[ev.onset_detected & ~ev.right_censored].duration_s.to_numpy(float)
  rows.append({'dataset':label,'original_hypothetical_models_median_s':float(np.median(old_d)) if len(old_d) else None,'corrected_uncensored_median_s':float(np.median(corrected)) if len(corrected) else None,'original_n':len(old_d),'corrected_n_uncensored':len(corrected),'mean_inactive_interval_inflation_s':float(old.trailing_inactive_inflation_s.mean()) if len(old) else None,'max_inactive_interval_inflation_s':float(old.trailing_inactive_inflation_s.max()) if len(old) else None,'left_censored':s.get('n_left_censored',0),'right_censored':s.get('n_right_censored',0)})
 return pd.DataFrame(rows)
def apply_operator(sim,spatial,operator_seed,mask=None):
 rng=np.random.default_rng(seed(operator_seed));o=reference_observation(sim['latent_xyz'],sim['reporter_signal'],noise_cov=spatial.get('observation_noise_cov_um2'),rng=rng,missing_mask=mask,threshold=sim['threshold'])
 sim['observed_xyz']=o['reference_observed_coordinates'];sim['distance']=o['distance_um'];sim['spatial_valid']=o['spatial_valid'];sim['calls']=o['derived_transcription_calls'];sim['valid_spatial_n']=o['valid_spatial_count'];sim['valid_transcription_n']=o['valid_transcription_count'];return sim
def array_dynamics(x,cadence=30,maxlag=450):
 x=np.asarray(x,float);out=[]
 for lag_s in range(cadence,maxlag+1,cadence):
  lag=lag_s//cadence;cross=da=db=msd=0.;n=0
  for j in range(x.shape[1]):
   z=x[:,j];good=np.isfinite(z).all(axis=1)
   if not good.any():continue
   mu=np.nanmean(np.where(good[:,None],z,np.nan),axis=0);c=z-mu
   a=c[:-lag];b=c[lag:];ok=np.isfinite(a).all(axis=1)&np.isfinite(b).all(axis=1)
   if ok.any():cross+=np.sum(a[ok]*b[ok]);da+=np.sum(a[ok]**2);db+=np.sum(b[ok]**2);msd+=np.sum(np.sum((z[lag:][ok]-z[:-lag][ok])**2,axis=1));n+=int(ok.sum())
  out.append({'lag_seconds':lag_s,'valid_vector_pairs':n,'acf':cross/np.sqrt(da*db) if da and db else np.nan,'msd_um2':msd/n if n else np.nan})
 return out
def simulated_metrics(sim,target):
 z=summarize_sim(sim);dyn=array_dynamics(sim['observed_xyz']);pairs=[(a,b) for a,b in zip(dyn,target['dynamics']) if a['valid_vector_pairs']>0 and b['valid_vector_pairs']>0 and np.isfinite(a['acf']) and np.isfinite(b['acf']) and np.isfinite(a['msd_um2']) and np.isfinite(b['msd_um2'])]
 z['acf_rmse']=float(np.sqrt(np.mean([(a['acf']-b['acf'])**2 for a,b in pairs]))) if pairs else np.nan;z['msd_rmse_um2']=float(np.sqrt(np.mean([(a['msd_um2']-b['msd_um2'])**2 for a,b in pairs]))) if pairs else np.nan;z['acf_lag_support']=[{'lag_seconds':a['lag_seconds'],'simulation_pairs':a['valid_vector_pairs'],'empirical_pairs':b['valid_vector_pairs']} for a,b in zip(dyn,target['dynamics'])];
 q=target['distance_quantiles_um'];z['distance_quantile_rmse_um']=float(np.sqrt(np.mean([(z['distance_quantiles_um'][str(k)]-q[str(k)])**2 for k in [.1,.25,.5,.75,.9]])));z['distance_mean_bias_um']=z['distance_mean_um']-target['distance_mean_um'];z['activity_abs_error']=abs(z['active_locus_fraction']-target['active_locus_fraction']);z['frame_positive_abs_error']=abs(z['frame_positive_fraction']-target['frame_positive_fraction']);z['between_locus_relative_error']=abs(z['between_locus_mean_distance_sd_um']-target['between_locus_mean_distance_sd_um'])/max(.02,target['between_locus_mean_distance_sd_um'])
 be=z['burst_duration_quantiles_s'];bt=target['events'].get('duration_quantiles_s',{});z['duration_quantile_mean_relative_error']=float(np.mean([abs(be[str(k)]-bt[str(k)])/max(30,bt[str(k)]) for k in [.25,.5,.75]])) if all(str(k) in be and str(k) in bt for k in [.25,.5,.75]) else np.inf
 ie=z['interburst_quantiles_s'];it=target['events'].get('interburst_quantiles_s',{});z['interburst_quantile_mean_relative_error']=float(np.mean([abs(ie[str(k)]-it[str(k)])/max(30,it[str(k)]) for k in [.25,.5,.75]])) if all(str(k) in ie and str(k) in it for k in [.25,.5,.75]) else np.inf
 z['adequacy_gates']={'active_locus_fraction':z['activity_abs_error']<=.05,'frame_positive_constraint':z['frame_positive_abs_error']<=.005,'distance_quantiles':z['distance_quantile_rmse_um']<=.03,'distance_mean':abs(z['distance_mean_bias_um'])<=.02,'between_locus_variation':z['between_locus_relative_error']<=.20,'acf':z['acf_rmse']<=.10,'msd':z['msd_rmse_um2']<=.003,'burst_duration':z['duration_quantile_mean_relative_error']<=.25,'interburst':z['interburst_quantile_mean_relative_error']<=.30}
 z['accepted_adequacy']=all(z['adequacy_gates'].values());return z
def local_perturb(p,kind,rng):
 out=dict(p);logpars={'k0','koff','lambda_init','kc','kh','q_on','q_off','q_contact','kp','taup','km'};bounds={'k0':(5e-6,.01),'koff':(5e-5,.05),'lambda_init':(.001,.2),'sigma_locus':(0,.5),'kc':(1e-6,.02),'kh':(1e-6,.02),'q_on':(5e-6,.05),'q_off':(5e-5,.05),'q_contact':(1e-6,.02),'kp':(5e-6,.05),'taup':(1,1800),'km':(1e-6,.02),'rc':(.03,.8),'w':(.005,.4)}
 for k,v in p.items():
  if k=='sigma_locus':v=v+rng.normal(0,.05)
  elif k in logpars:v=v*np.exp(rng.normal(0,.15))
  else:v=v+rng.normal(0,.08*(bounds[k][1]-bounds[k][0]))
  out[k]=float(np.clip(v,*bounds[k]))
 return out
def calibration_loss(m,target):
 # Equal blocks, standardized by preregistered tolerances; frame prevalence is threshold-constrained only.
 dist=np.mean([(m['distance_quantile_rmse_um']/.03)**2,(m['distance_mean_bias_um']/.02)**2,(m['between_locus_relative_error']/.20)**2])
 dynamics=np.mean([(m['acf_rmse']/.10)**2,(m['msd_rmse_um2']/.003)**2])
 reg=np.mean([(m['activity_abs_error']/.05)**2,(m['duration_quantile_mean_relative_error']/.25)**2,(m['interburst_quantile_mean_relative_error']/.30)**2])
 return float((dist+dynamics+reg)/3)
def select_spatial_model(cv):
    if not set(cv.inner_heldout_batch).issubset(set(TRAIN)):raise ValueError('model-selection folds must use training batches only')
    score=cv[cv.spatial_model.isin(['single','two','nugget'])].groupby('spatial_model').heldout_acf_rmse.mean()
    return {'single':'single_ou','two':'two_timescale_ou','nugget':'ou_plus_iid_nugget'}[score.idxmin()]
def accepted_ensemble(gate_pass_fraction):return bool(gate_pass_fraction and all(float(v)==1. for v in gate_pass_fraction.values()))
def prepare_phase_dirs(outdir=OUT,figdir=FIG):
    Path(outdir).mkdir(parents=True,exist_ok=True);Path(figdir).mkdir(parents=True,exist_ok=True)
def _write_rows_csv(path,rows):
    flat=[]
    for r in rows:
        z={k:v for k,v in r.items() if not isinstance(v,(dict,list,tuple))};
        for k,v in r.items():
            if isinstance(v,(dict,list,tuple)):z[k+'_json']=json.dumps(v,default=lambda x:x.item() if hasattr(x,'item') else str(x))
        flat.append(z)
    pd.DataFrame(flat).to_csv(path,index=False)
def plot_phase53b(d,burst_compare,dyn,cv,batches,adequacy,dtdata,rep,dev):
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    FIG.mkdir(parents=True,exist_ok=True)
    def save(fig,name):fig.savefig(FIG/(name+'.png'),dpi=300,bbox_inches='tight');fig.savefig(FIG/(name+'.svg'),bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4));q=burst_compare;labels=q.dataset.tolist();x=np.arange(len(q));ax.bar(x-.18,q.original_hypothetical_models_median_s,width=.36,label='Phase 5.3 interval duration');ax.bar(x+.18,q.corrected_uncensored_median_s,width=.36,label='Corrected uncensored');ax.set_xticks(x,labels,rotation=15);ax.set_ylabel('Median duration (s)');ax.set_title('Censor-aware burst-duration correction');ax.legend();save(fig,'burst_duration_correction')
    z=pd.DataFrame(dyn);fig,ax=plt.subplots(1,2,figsize=(10,4));ax[0].plot(z.lag_seconds,z.acf,marker='o');ax[0].set(xlabel='Physical lag (s)',ylabel='Within-locus coordinate ACF',title='Timestamp-paired ACF');ax[1].plot(z.lag_seconds,z.msd_um2,marker='o');ax[1].set(xlabel='Physical lag (s)',ylabel='MSD (µm²)',title='Timestamp-paired MSD');
    for aa,counts in zip(ax,[z.valid_vector_pairs,z.valid_vector_pairs]):
        for xx,yy,nn in zip(z.lag_seconds,aa.lines[0].get_ydata(),counts):
            if np.isfinite(yy):aa.annotate(str(int(nn)),(xx,yy),fontsize=6,xytext=(0,4),textcoords='offset points')
    save(fig,'timestamp_acf_msd')
    cvmean=cv.groupby('spatial_model').heldout_acf_rmse.agg(['mean','std']);fig,ax=plt.subplots(figsize=(7,4));ax.bar(cvmean.index,cvmean['mean'],yerr=cvmean['std'],capsize=3);ax.set(ylabel='Inner leave-one-batch-out ACF RMSE',title='Training-batch grouped spatial model comparison');ax.tick_params(axis='x',rotation=20);save(fig,'spatial_model_inner_cv')
    fig,ax=plt.subplots(figsize=(8,4));bb=batches;ax.errorbar(bb.Batch,bb.mean_distance_um,yerr=[bb.mean_distance_um-bb.q10_um,bb.q90_um-bb.mean_distance_um],fmt='o',capsize=3);ax.set(xlabel='Imaging batch',ylabel='Corrected distance (µm)',title='Batch means and q10–q90 range');ax.tick_params(axis='x',rotation=25);save(fig,'batch_distance_distributions')
    metriccols=[c for c in adequacy.columns if c in ['active_locus_fraction','frame_positive_constraint','distance_quantiles','distance_mean','between_locus_variation','acf','msd','burst_duration','interburst']];piv=adequacy.groupby('variant')[metriccols].all();fig,ax=plt.subplots(figsize=(10,4));ax.imshow(piv.to_numpy(dtype=float),aspect='auto',vmin=0,vmax=1,cmap='RdYlGn');ax.set_xticks(range(len(metriccols)),metriccols,rotation=35,ha='right');ax.set_yticks(range(len(piv.index)),piv.index);ax.set_title('Individual adequacy gates across finalist replicates');save(fig,'calibration_adequacy')
    fig,ax=plt.subplots(figsize=(7,4));
    for kind,g in dtdata.groupby('variant'):
        z=g.groupby('dt_seconds').latent_promoter_occupancy.agg(['mean','std']);ax.errorbar(z.index,z['mean'],yerr=z['std'],marker='o',label=kind,capsize=2)
    ax.set(xlabel='Integration step (s)',ylabel='Latent promoter ON fraction',title='Coupled time-step convergence; mean ± replicate SD');ax.legend(ncol=2,fontsize=7);save(fig,'coupled_dt_convergence')
    fig,ax=plt.subplots(figsize=(7,4));
    for kind,g in rep.groupby('variant'):ax.plot(g.tauR_s,g.threshold_recalibrated_active_fraction,marker='o',label=kind)
    ax.set(xlabel='Phenomenological reporter persistence τR (s)',ylabel='Active-locus fraction after threshold recalibration',title='Reporter persistence sensitivity');ax.legend(ncol=2,fontsize=7);save(fig,'reporter_persistence_sensitivity')
    fig,ax=plt.subplots(figsize=(8,4));x=np.arange(len(dev));ax.bar(x-.18,dev.empirical_paired_positive_minus_negative_nm,width=.36,label='Observed development batches');ax.bar(x+.18,dev.synthetic_paired_effect_nm,width=.36,label='Synthetic conditional on selected parameters');ax.axhline(0,color='black',lw=.8);ax.set_xticks(x,dev.variant);ax.set(ylabel='Paired positive-minus-negative distance (nm)',title='Previously consulted batches: development diagnostic');ax.legend();save(fig,'heldout_development_joint')
def joint_effect(sim):
 d=sim['distance'];calls=sim['calls'];diff=[]
 for j in range(d.shape[1]):
  a=d[calls[:,j],j];b=d[~calls[:,j],j];a=a[np.isfinite(a)];b=b[np.isfinite(b)]
  if len(a) and len(b):diff.append(a.mean()-b.mean())
 return float(np.mean(diff)) if diff else np.nan
def empirical_joint_effect(frame,batches):
 q=frame[frame.Batch.isin(batches)].dropna(subset=['Corrected_XYZ_Distance_um']);loc=q.groupby(['Batch','Locus_ID','Pass_Filter']).Corrected_XYZ_Distance_um.mean().unstack('Pass_Filter').dropna();return float((loc[True]-loc[False]).mean()) if len(loc) else np.nan
def conditional_on_empirical(kind,pars,xyz,threshold_target,seedlabel,tauR=60.):
 """Coarse 30 s conditional benchmark using complete empirical trajectories; not generative space."""
 rng=np.random.default_rng(seed(seedlabel));x=np.asarray(xyz,float);nt,n=x.shape[:2];dt=30.;z=np.zeros(n,dtype=np.int8);hub=np.zeros(n,dtype=np.int8);prime=np.zeros(n);signal=np.zeros(n);ss=[];zz=[];hh=[];pp=[];ii=[]
 sigma=pars.get('sigma_locus',0.);mult=np.exp(rng.normal(-.5*sigma*sigma,sigma,n)) if sigma>0 else np.ones(n)
 for t in range(nt):
  r=np.linalg.norm(x[t],axis=1)
  if kind in ('M1','M2b','M3'):c=1/(1+np.exp(np.clip((r-pars['rc'])/pars['w'],-60,60)))
  if kind=='M0':kon=np.full(n,pars['k0'])
  elif kind=='M1':kon=pars['k0']+pars['kc']*c
  elif kind=='M2a':hub=hub_step(hub,np.full(n,pars['q_on']),pars['q_off'],dt,rng);kon=pars['k0']+pars['kh']*hub
  elif kind=='M2b':hub=hub_step(hub,pars['q_on']+pars['q_contact']*c,pars['q_off'],dt,rng);kon=pars['k0']+pars['kh']*hub
  else:
   prime=priming_step(prime,r,pars['kp'],pars['taup'],dt,pars['rc'],pars['w']);kon=pars['k0']+pars['km']*prime
  count=initiate(z,pars['lambda_init'],dt,rng);signal=signal*np.exp(-dt/tauR)+count;z=promoter_step(z,kon*mult,np.full(n,pars['koff']),dt,rng)
  ss.append(signal.copy());zz.append(z.copy());hh.append(hub.copy());pp.append(prime.copy());ii.append(count.copy())
 ss=np.asarray(ss);threshold=_threshold_by_prevalence(ss,threshold_target);calls=ss>=threshold;dist=np.linalg.norm(x,axis=2)
 return {'distance':dist,'calls':calls,'signal':ss,'promoter':np.asarray(zz),'hub':np.asarray(hh),'priming':np.asarray(pp),'initiations':np.asarray(ii),'threshold':threshold,'active_fraction':float(calls.any(axis=0).mean()),'frame_fraction':float(calls.mean()),'distance_mean_um':float(dist.mean()),'paired_effect_um':joint_effect({'distance':dist,'calls':calls})}
def main():
 prepare_phase_dirs()
 d=load();source_before={str(RAW.relative_to(ROOT)):sha(RAW)};script_paths=sorted(list(SCRIPTS.glob('model_calibration_corrections_*.py'))+[SCRIPTS/'run_model_calibration_corrections.py',SCRIPTS/'test_model_calibration_corrections.py']);protocol_paths=[PRO/'FROZEN_PROTOCOL.md',PRO/'expected_outputs.json',ROOT/'protocols/hypothetical_models/frozen_protocol.json',ROOT/'protocols/hypothetical_models/parameter_registry.csv']
 manifest={'phase':'5.3B','status':'running','master_seed':SEED,'protocol_hashes':hash_files(protocol_paths),'analysis_script_hashes':hash_files(script_paths),'source_hashes_before':source_before,'source_hashes_verified_unchanged':None,'python':platform.python_version(),'packages':{k:importlib.metadata.version(k) for k in ['numpy','pandas','scipy','matplotlib','scikit-learn','statsmodels','requests']},'hypothetical_models_prior_validation_batches_reclassified':'previously consulted development diagnostics; not untouched final test set','outer_external_validation':'unavailable','phases_started':['burst_correction','timestamp_audit','grouped_inner_cv']}
 (OUT/'execution_manifest.json').write_text(json.dumps(manifest,indent=2))
 target=empirical_targets(d,TRAIN);prior=empirical_targets(d,DEV)
 (OUT/'empirical_targets.json').write_text(json.dumps({'training_innercv':target,'previous_development_holdout':prior,'training_batches':TRAIN,'previously_consulted_batches':DEV},indent=2,default=lambda x:x.item() if hasattr(x,'item') else str(x)))
 events,old=event_records(d,TRAIN+DEV);events.to_csv(OUT/'burst_event_register.csv',index=False)
 burst_compare=empirical_burst_comparison(d);burst_compare.to_csv(OUT/'burst_duration_comparison.csv',index=False)
 dynamics=timestamp_dynamics(d,TRAIN);pd.DataFrame(dynamics).to_csv(OUT/'empirical_timestamp_dynamics.csv',index=False)
 batch_summaries(d).to_csv(OUT/'batch_distance_summaries.csv',index=False)
 cv=inner_spatial_cv(d);cv.to_csv(OUT/'spatial_model_inner_cv.csv',index=False)
 cvmean=cv.groupby('spatial_model').heldout_acf_rmse.mean().sort_values();winner=select_spatial_model(cv)
 dyn,models,fast=profile_spatial_models(d)
 spatial=fit_shared_distribution(d,TRAIN,winner)
 fitrows=[]
 for modelname in ['single_ou','two_timescale_ou','ou_plus_iid_nugget']:
  z=fit_shared_distribution(d,TRAIN,modelname); rm=cv[cv.spatial_model=={'single_ou':'single','two_timescale_ou':'two','ou_plus_iid_nugget':'nugget'}[modelname]].heldout_acf_rmse.mean();fitrows.append({'candidate':modelname,'mean_inner_LOBO_acf_RMSE':float(rm),'full_training_fit':{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in z.items() if k not in ('effective_track_lengths',)}})
 fitrows.append({'candidate':'hierarchical_batch_locus_extension','interpretation':'two-timescale within-locus dynamics plus shared batch offset and empirically-Bayes corrected locus means','mean_inner_LOBO_batch_mean_error_um':float(cv[cv.spatial_model=='hierarchical_two'].heldout_batch_mean_error_um.abs().mean())})
 profile=[]
 for x in fast:profile.append(x)
 spatial_summary={'selected_by_training_only_grouped_CV':winner,'inner_cv_mean_acf_rmse':cvmean.to_dict(),'full_training_fit':{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in spatial.items() if k!='effective_track_lengths'},'candidate_fits':fitrows,'fast_timescale_profile':profile,'full_supported_lag_diagnostics':dyn,'inner_cv_note':'Leave-one-training-batch-out; batch and locus never split across folds.'}
 (OUT/'spatial_model_summary.json').write_text(json.dumps(spatial_summary,indent=2,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x)))
 # Parameters explored on one shared seed-indexed trajectory path across all regulatory variants.
 parameter_rows=[];records={};screen_n=32
 for kind in ['M0','M1','M2a','M2b','M3']:
  proposals=sobol_parameters(kind,64,SEED);rows=[]
  for i,p in enumerate(proposals):
   sim=simulate(kind,p,spatial,screen_n,f'screen_{i}',dt=1,burnin_s=300,window_s=900,cadence_s=30,threshold_target=target['frame_positive_fraction'],spatial_seed=f'spatial_screen_{i}')
   sim=apply_operator(sim,spatial,f'observation_screen_{i}');m=simulated_metrics(sim,target);loss=calibration_loss(m,target)
   row={'variant':kind,'proposal':i,'search_stage':'sobol_screen','parameters':p,'calibration_loss':loss,'threshold':sim['threshold'],'threshold_achieved_fraction':sim['frame_positive_fraction'],'threshold_target_fraction':target['frame_positive_fraction'],'threshold_max_signal_tie_fraction':float(np.unique(sim['reporter_signal'],return_counts=True)[1].max()/sim['reporter_signal'].size),'threshold_saturation':bool(sim['frame_positive_fraction'] in (0,1)),'screen_metrics':m};rows.append(row);parameter_rows.append(row)
  # Local bounded refinements around four best distinct screening proposals, two per parent.
  top=sorted(rows,key=lambda r:r['calibration_loss'])[:4];refined=[]
  for parent_i,parent in enumerate(top):
   for k in range(2):
    idx=64+parent_i*2+k;rng=np.random.default_rng(seed(f'local_perturb_{idx}'));p=local_perturb(parent['parameters'],kind,rng)
    sim=simulate(kind,p,spatial,screen_n,f'screen_{idx}',dt=1,burnin_s=300,window_s=900,cadence_s=30,threshold_target=target['frame_positive_fraction'],spatial_seed=f'spatial_screen_{idx}')
    sim=apply_operator(sim,spatial,f'observation_screen_{idx}');m=simulated_metrics(sim,target);row={'variant':kind,'proposal':idx,'search_stage':'local_refinement','parent_proposal':parent['proposal'],'parameters':p,'calibration_loss':calibration_loss(m,target),'threshold':sim['threshold'],'threshold_achieved_fraction':sim['frame_positive_fraction'],'threshold_target_fraction':target['frame_positive_fraction'],'threshold_max_signal_tie_fraction':float(np.unique(sim['reporter_signal'],return_counts=True)[1].max()/sim['reporter_signal'].size),'threshold_saturation':bool(sim['frame_positive_fraction'] in (0,1)),'screen_metrics':m};rows.append(row);parameter_rows.append(row);refined.append(row)
  records[kind]=rows
 _write_rows_csv(OUT/'calibration_proposals.csv',parameter_rows)
 # Larger-cohort independent stochastic evaluation of top 3 per family; threshold frozen from screen.
 final_rows=[];ensemble=[];chosen={}
 for kind,rows in records.items():
  finalists=sorted(rows,key=lambda z:z['calibration_loss'])[:3]
  for rank,p0 in enumerate(finalists):
   reps=[]
   for rep in range(3):
    sim=simulate(kind,p0['parameters'],spatial,96,f'final_rank_{rank}_rep_{rep}',dt=1,burnin_s=600,window_s=1800,cadence_s=30,reporter_tau_s=60,frozen_threshold=p0['threshold'],spatial_seed=f'final_spatial_rank_{rank}_rep_{rep}')
    sim=apply_operator(sim,spatial,f'final_observer_rank_{rank}_rep_{rep}');m=simulated_metrics(sim,target);reps.append(m)
    final_rows.append({'variant':kind,'proposal':p0['proposal'],'rank':rank+1,'replicate_seed_label':f'final_rank_{rank}_rep_{rep}','parameters':p0['parameters'],'metrics':m,'threshold':p0['threshold'],'threshold_tie_mass':float(np.unique(sim['reporter_signal'],return_counts=True)[1].max()/sim['reporter_signal'].size),'latent_on_fraction':sim['latent_on_fraction'],'initiation_rate_per_locus_second':sim['initiation_rate_per_locus_second'],'close_encounter_occupancy_at_100nm':sim['close_occupancy'],'close_encounter_median_duration_s':sim['close_duration_median_s'],'hub_occupancy':sim['hub_occupancy'],'hub_median_duration_s':sim['hub_duration_median_s'],'priming_mean':sim['priming_mean'],'latent_vs_observed_fields':'see Phase 5.3B observation schema'})
   # Gate an ensemble member only if replicate-average metrics meet every frozen adequacy gate.
   met={k:np.mean([r['adequacy_gates'][k] for r in reps]) for k in reps[0]['adequacy_gates']};
   meanloss=float(np.mean([calibration_loss({**r,'distance_mean_bias_um':r['distance_mean_bias_um']},target) for r in reps]))
   accepted=accepted_ensemble(met);ensemble.append({'variant':kind,'proposal':p0['proposal'],'parameters':p0['parameters'],'independent_replicates':3,'adequacy_gate_pass_fraction':met,'accepted_ensemble_member':accepted,'mean_loss':meanloss,'screen_loss':p0['calibration_loss']})
  eligible=[x for x in ensemble if x['variant']==kind and x['accepted_ensemble_member']]
  if eligible: chosen[kind]=min(eligible,key=lambda x:x['mean_loss'])
  else:chosen[kind]=min([x for x in ensemble if x['variant']==kind],key=lambda x:x['mean_loss'])
 _write_rows_csv(OUT/'calibration_finalists.csv',final_rows)
 _write_rows_csv(OUT/'parameter_ensemble_registry.csv',ensemble)
 adequacy=[]
 for r in final_rows:
  adequacy.append({'variant':r['variant'],'proposal':r['proposal'],'rank':r['rank'],**{k:v for k,v in r['metrics']['adequacy_gates'].items()},'accepted':all(r['metrics']['adequacy_gates'].values()),'frame_positive_is_threshold_constraint':True,'threshold_achieved':r['metrics']['frame_positive_fraction'],'threshold_tie_mass':r['threshold_tie_mass']})
 pd.DataFrame(adequacy).to_csv(OUT/'observable_adequacy.csv',index=False)
 # Corrected versus old simulated duration summaries on the same final-evaluation signals.
 burst_corr=[]
 for row in final_rows:
  sim=simulate(row['variant'],row['parameters'],spatial,96,row['replicate_seed_label'],dt=1,burnin_s=600,window_s=1800,cadence_s=30,frozen_threshold=row['threshold'],spatial_seed='comparison_spatial_'+row['replicate_seed_label'])
  allold=[];allnew=[]
  for j in range(sim['calls'].shape[1]):
   ev=detect_bursts(sim['frames'],sim['times_s'],sim['calls'][:,j],30);old=original_interval_summaries(sim['frames'],sim['times_s'],sim['calls'][:,j],30);allnew.extend([e['duration_s'] for e in ev if e['onset_detected'] and not e['right_censored']]);allold.extend([e['original_interval_duration_s'] for e in old])
  burst_corr.append({'variant':row['variant'],'proposal':row['proposal'],'replicate_seed_label':row['replicate_seed_label'],'old_median_s':float(np.median(allold)) if allold else None,'corrected_uncensored_median_s':float(np.median(allnew)) if allnew else None,'old_n':len(allold),'corrected_n':len(allnew),'difference_median_s':float(np.median(allnew)-np.median(allold)) if allnew and allold else None})
 pd.DataFrame(burst_corr).to_csv(OUT/'synthetic_burst_correction.csv',index=False)
 # Empirical-mask sensitivity applies only to spatial availability; transcription calls are retained.
 q=d[d.Batch.isin(TRAIN)];masks=[]
 for _,g in q.sort_values('C1_T_Value_sec').groupby(['Batch','Locus_ID'],sort=False):masks.append(g[XYZ].notna().all(axis=1).to_numpy(bool))
 maskmat=np.asarray(masks).T;mask_rows=[]
 for kind,ch in chosen.items():
  if ch['accepted_ensemble_member'] is False: pass
  par=ch['parameters'];sim=simulate(kind,par,spatial,96,'mask_sensitivity_common',dt=1,burnin_s=600,window_s=1800,cadence_s=30,frozen_threshold=next(r['threshold'] for r in final_rows if r['variant']==kind and r['proposal']==ch['proposal']),spatial_seed='mask_spatial_common')
  s0=simulated_metrics(apply_operator(dict(sim),spatial,'mask_no_noise'),target)
  mask=resample_empirical_mask(maskmat,sim['distance'].shape[1],np.random.default_rng(seed('empirical_mask_resample')))
  # Apply identical measurement noise stream and conditional empirical mask as a sensitivity only.
  simmask=apply_operator(dict(sim),spatial,'mask_empirical_sensitivity',mask)
  sm=simulated_metrics(simmask,target)
  mask_rows.append({'variant':kind,'analysis':'no_extra_mask','valid_spatial_n':int(np.isfinite(sim['distance']).sum()),'active_fraction':s0['active_locus_fraction'],'distance_mean_um':s0['distance_mean_um']})
  mask_rows.append({'variant':kind,'analysis':'empirical_training_mask_resampled_conditional','valid_spatial_n':int(np.isfinite(simmask['distance']).sum()),'active_fraction':sm['active_locus_fraction'],'distance_mean_um':sm['distance_mean_um'],'mask_fraction':float(mask.mean())})
 pd.DataFrame(mask_rows).to_csv(OUT/'empirical_missingness_mask_sensitivity.csv',index=False)
 # Reporter persistence: same model, latent trajectories and initiation stream across tauR; both frozen and recalibrated calls.
 rep_rows=[]
 for kind,ch in chosen.items():
  p0=next(r for r in final_rows if r['variant']==kind and r['proposal']==ch['proposal']);threshold=p0['threshold']
  for tauR in [30,60,120,180]:
   sim=simulate(kind,ch['parameters'],spatial,96,'reporter_paired_latent_seed',dt=1,burnin_s=600,window_s=1800,cadence_s=30,reporter_tau_s=tauR,frozen_threshold=threshold,spatial_seed='reporter_paired_spatial_seed',threshold_target=target['frame_positive_fraction'])
   # For every tauR, calculate a fresh train-prevalence threshold and separately retain the base threshold.
   recal_threshold=_threshold_by_prevalence(sim['reporter_signal'],target['frame_positive_fraction']);recal=sim['reporter_signal']>=recal_threshold;frozen=sim['reporter_signal']>=threshold
   rep_rows.append({'variant':kind,'tauR_s':tauR,'latent_path_seed':'shared across tauR within variant','latent_initiations_same_across_tauR':True,'threshold_recalibrated_frame_fraction':float(recal.mean()),'frozen_threshold_frame_fraction':float(frozen.mean()),'threshold_recalibrated_active_fraction':float(recal.any(axis=0).mean()),'frozen_threshold_active_fraction':float(frozen.any(axis=0).mean()),'frozen_threshold':threshold,'recalibrated_threshold':recal_threshold,'max_reporter_signal_tie_mass':float(np.unique(sim['reporter_signal'],return_counts=True)[1].max()/sim['reporter_signal'].size)})
 pd.DataFrame(rep_rows).to_csv(OUT/'reporter_observation_sensitivity.csv',index=False)
 # Conditional-on-empirical-trajectory benchmark on loci with complete observed vectors.
 cond=[];complete=[]
 for (b,l),g in d[d.Batch.isin(TRAIN)].sort_values('C1_T_Value_sec').groupby(['Batch','Locus_ID'],sort=False):
  g=g.sort_values('C1_T_Value_sec');x=g[XYZ].to_numpy(float)
  if len(x)==60 and np.isfinite(x).all():complete.append((b,l,x))
 if complete:
  cx=np.stack([x for _,_,x in complete],axis=1)
  for kind,ch in chosen.items():
   for rep in range(3):
    p0=ch['parameters'];z=conditional_on_empirical(kind,p0,cx,target['frame_positive_fraction'],f'conditional_rep_{rep}')
    cond.append({'variant':kind,'replicate':rep,'cohort':'complete_training_loci','n_loci':cx.shape[1],'cadence_s':30,'analysis_class':'conditional-on-measured-trajectory; not a generative spatial model','distance_mean_um':z['distance_mean_um'],'active_locus_fraction':z['active_fraction'],'frame_positive_fraction':z['frame_fraction'],'paired_distance_effect_um':z['paired_effect_um'],'threshold':z['threshold'],'assumption':'piecewise held-measured-distance per 30s frame; no spatial interpolation'})
 pd.DataFrame(cond).to_csv(OUT/'conditional_trajectory_comparison.csv',index=False)
 # Previously consulted batches are a development diagnostic only; not used to select models/parameters.
 dev_rows=[]
 for kind,ch in chosen.items():
  p0=next(r for r in records[kind] if r['proposal']==ch['proposal']);sim=simulate(kind,ch['parameters'],spatial,prior['n_loci'],f'previous_dev_{kind}',dt=1,burnin_s=600,window_s=1800,cadence_s=30,frozen_threshold=p0['threshold'],spatial_seed='previous_dev_common_spatial')
  sim=apply_operator(sim,spatial,f'previous_dev_obs_{kind}');m=simulated_metrics(sim,prior)
  dev_rows.append({'variant':kind,'batch_set':'Batch82|Batch86','analysis_class':'previously consulted development validation; not untouched external test','empirical_distance_mean_um':prior['distance_mean_um'],'synthetic_distance_mean_um':m['distance_mean_um'],'empirical_active_fraction':prior['active_locus_fraction'],'synthetic_active_fraction':m['active_locus_fraction'],'empirical_paired_positive_minus_negative_nm':float(empirical_joint_effect(d,DEV)*1000),'synthetic_paired_effect_nm':joint_effect(sim)*1000,'acf_rmse':m['acf_rmse'],'distance_q_rmse_um':m['distance_quantile_rmse_um']})
 pd.DataFrame(dev_rows).to_csv(OUT/'heldout_development_diagnostics.csv',index=False)
 # Full coupled dt convergence on common parameter vectors, shared stream labels, small cohort.
 dt_rows=[]; dt_values=[.5,1.,2.]
 for kind,ch in chosen.items():
  p0=next(r for r in records[kind] if r['proposal']==ch['proposal'])
  for dt in dt_values:
   for rep in range(3):
    sim=simulate(kind,ch['parameters'],spatial,24,f'dt_common_rep_{rep}',dt=dt,burnin_s=600,window_s=600,cadence_s=30,reporter_tau_s=60,frozen_threshold=p0['threshold'],spatial_seed=f'dt_spatial_rep_{rep}')
    sim=apply_operator(sim,spatial,f'dt_observation_rep_{rep}')
    z=summarize_sim(sim);dt_rows.append({'variant':kind,'dt_seconds':dt,'replicate':rep,'latent_promoter_occupancy':sim['latent_on_fraction'],'initiation_rate_per_locus_second':sim['initiation_rate_per_locus_second'],'close_encounter_occupancy_100nm':sim['close_occupancy'],'close_encounter_median_duration_s':sim['close_duration_median_s'],'hub_occupancy':sim['hub_occupancy'],'hub_duration_median_s':sim['hub_duration_median_s'],'priming_mean':sim['priming_mean'],'reporter_q50':z['reporter_quantiles']['0.5'],'reporter_q90':z['reporter_quantiles']['0.9'],'observed_active_locus_fraction':sim['active_locus_fraction'],'burst_duration_median_s':z['burst_duration_quantiles_s'].get('0.5',np.nan),'paired_distance_effect_nm':joint_effect(sim)*1000,'threshold':p0['threshold']})
 dtdata=pd.DataFrame(dt_rows);dtdata.to_csv(OUT/'coupled_dt_convergence.csv',index=False)
 dt_summary=[];need_quarter=False
 metrics_dt=['latent_promoter_occupancy','initiation_rate_per_locus_second','close_encounter_occupancy_100nm','close_encounter_median_duration_s','hub_occupancy','hub_duration_median_s','priming_mean','reporter_q50','reporter_q90','observed_active_locus_fraction','burst_duration_median_s','paired_distance_effect_nm']
 tol={'latent_promoter_occupancy':.03,'initiation_rate_per_locus_second':.10,'close_encounter_occupancy_100nm':.03,'close_encounter_median_duration_s':1.,'hub_occupancy':.03,'hub_duration_median_s':1.,'priming_mean':.03,'reporter_q50':.10,'reporter_q90':.10,'observed_active_locus_fraction':.03,'burst_duration_median_s':30.,'paired_distance_effect_nm':20.}
 for kind,g in dtdata.groupby('variant'):
  base=g[g.dt_seconds==1.];half=g[g.dt_seconds==.5]
  for col in metrics_dt:
   means={float(dt):float(z[col].mean()) for dt,z in g.groupby('dt_seconds')};sds={float(dt):float(z[col].std(ddof=1)) for dt,z in g.groupby('dt_seconds')}
   diff=means[.5]-means[1.];criterion=tol[col]*max(1,abs(means[1])) if col in ['initiation_rate_per_locus_second','reporter_q50','reporter_q90'] else tol[col]
   fail=abs(diff)>criterion;need_quarter=need_quarter or fail
   dt_summary.append({'variant':kind,'metric':col,'mean_by_dt':json.dumps(means),'mc_sd_by_dt':json.dumps(sds),'difference_0_5_minus_1':diff,'predeclared_tolerance':criterion,'0_5_vs_1_pass':not fail})
 if need_quarter:
  for kind,ch in chosen.items():
   p0=next(r for r in records[kind] if r['proposal']==ch['proposal'])
   for rep in range(3):
    sim=simulate(kind,ch['parameters'],spatial,16,f'dt_quarter_rep_{rep}',dt=.25,burnin_s=300,window_s=300,cadence_s=30,frozen_threshold=p0['threshold'],spatial_seed=f'dt_spatial_quarter_rep_{rep}');sim=apply_operator(sim,spatial,f'dt_obs_quarter_{rep}');z=summarize_sim(sim)
    dt_rows.append({'variant':kind,'dt_seconds':.25,'replicate':rep,'latent_promoter_occupancy':sim['latent_on_fraction'],'initiation_rate_per_locus_second':sim['initiation_rate_per_locus_second'],'close_encounter_occupancy_100nm':sim['close_occupancy'],'close_encounter_median_duration_s':sim['close_duration_median_s'],'hub_occupancy':sim['hub_occupancy'],'hub_duration_median_s':sim['hub_duration_median_s'],'priming_mean':sim['priming_mean'],'reporter_q50':z['reporter_quantiles']['0.5'],'reporter_q90':z['reporter_quantiles']['0.9'],'observed_active_locus_fraction':sim['active_locus_fraction'],'burst_duration_median_s':z['burst_duration_quantiles_s'].get('0.5',np.nan),'paired_distance_effect_nm':joint_effect(sim)*1000,'threshold':p0['threshold']})
  dtdata=pd.DataFrame(dt_rows);dtdata.to_csv(OUT/'coupled_dt_convergence.csv',index=False)
 pd.DataFrame(dt_summary).to_csv(OUT/'coupled_dt_convergence_summary.csv',index=False)
 # Record selected parameter vectors and common-stream convergence status.
 pd.DataFrame([{'variant':k,'proposal':v['proposal'],'accepted_ensemble_member':v['accepted_ensemble_member'],'selected_for_diagnostics_only':not v['accepted_ensemble_member'],'parameters_json':json.dumps(v['parameters']),'mean_independent_evaluation_loss':v['mean_loss']} for k,v in chosen.items()]).to_csv(OUT/'selected_parameter_vectors.csv',index=False)
 (OUT/'convergence_metadata.json').write_text(json.dumps({'dt_grid_s':[.5,1.,2.,.25] if need_quarter else [.5,1.,2.],'quarter_second_pilot_triggered':need_quarter,'replicates_per_model_step':3,'loci_per_simulation':24,'burnin_s':600,'window_s':600,'comparison_tolerances':tol,'monte_carlo_uncertainty':'SD across three replicate seed labels; numerical differences are reported separately','initiation_discretization':'Poisson(lambda*dt) conditional on state at beginning of each step; exact CTMC promoter transition follows. Compared as dt varies.','close_encounter_proxy_threshold_um':.1,'close_encounter_interpretation':'fluorescent-label separation proxy, not molecular contact'},indent=2))
 # Publication-ready figures from machine-readable tables.
 adf=pd.read_csv(OUT/'observable_adequacy.csv');bdf=pd.read_csv(OUT/'batch_distance_summaries.csv');rpdf=pd.read_csv(OUT/'reporter_observation_sensitivity.csv');dvdf=pd.read_csv(OUT/'heldout_development_diagnostics.csv')
 plot_phase53b(d,burst_compare,dynamics,cv,bdf,adf,dtdata,rpdf,dvdf)
 # Automated tests, clean-output validation and final provenance are separate finalization steps.
 test_run=subprocess.run([sys.executable,'-m','unittest','scripts.test_model_calibration_corrections','-v'],cwd=ROOT,capture_output=True,text=True)
 (OUT/'automated_tests.txt').write_text(test_run.stdout+'\n'+test_run.stderr)
 if test_run.returncode:raise RuntimeError('Phase 5.3B tests failed; see automated_tests.txt')
 source_after={str(RAW.relative_to(ROOT)):sha(RAW)};scripts_after=hash_files(script_paths);protocol_after=hash_files(protocol_paths)
 unchanged=source_before==source_after
 (OUT/'source_hash_verification.json').write_text(json.dumps({'before':source_before,'after':source_after,'unchanged':unchanged},indent=2))
 if not unchanged:raise RuntimeError('Raw source hash changed during Phase 5.3B analysis')
 expected=json.loads((PRO/'expected_outputs.json').read_text());missing=[name for name in expected['required_result_files'] if not (OUT/name).exists() or (OUT/name).stat().st_size==0]
 missing += [f'{name}.{ext}' for name in expected['required_figures'] for ext in expected['formats'] if not (FIG/f'{name}.{ext}').exists() or (FIG/f'{name}.{ext}').stat().st_size==0]
 variants=set(expected['models']);proposals=pd.read_csv(OUT/'calibration_proposals.csv');finalcsv=pd.read_csv(OUT/'calibration_finalists.csv');eventschema=pd.read_csv(OUT/'burst_event_register.csv',nrows=1).columns.tolist()
 schema_ok={'proposal_models':set(proposals.variant)==variants,'proposal_counts':all((proposals.variant==v).sum()>=64 for v in variants),'finalist_models':set(finalcsv.variant)==variants,'event_schema':all(x in eventschema for x in ['Batch','Locus_ID','start_time_s','end_time_s','duration_s','left_censored','right_censored']),'figure_counts':all(len(list(FIG.glob('*.png')))>=expected['minimum_figure_count_per_format'] and len(list(FIG.glob('*.svg')))>=expected['minimum_figure_count_per_format'] for _ in [0])}
 if missing or not all(schema_ok.values()):raise RuntimeError(f'Final output validation failed; missing={missing}; schema={schema_ok}')
 manifest.update({'status':'completed','source_hashes_after':source_after,'source_hashes_verified_unchanged':unchanged,'analysis_script_hashes_after':scripts_after,'protocol_hashes_after':protocol_after,'script_hashes_unchanged':manifest['analysis_script_hashes']==scripts_after,'protocol_hashes_unchanged':manifest['protocol_hashes']==protocol_after,'test_status':'passed','test_output':'automated_tests.txt','required_output_validation':'passed','required_result_files':expected['required_result_files'],'required_figure_names':expected['required_figures'],'figure_counts':{'png':len(list(FIG.glob('*.png'))),'svg':len(list(FIG.glob('*.svg')))},'schema_validation':schema_ok,'selected_spatial_model':winner,'selected_spatial_model_cv_uses_only_training_batches':True,'synthetic_benchmark_preliminary_started':False,'completed_stages':['burst_event_censor_audit','timestamp_pair_spatial_diagnostics','training_only_grouped_spatial_complexity_cv','64_sobol_plus_8_local_proposals_per_family','3_seed_96_locus_finalist_evaluations','adequacy_gating','reporter_threshold_sensitivity','empirical_mask_conditional_sensitivity','conditional_empirical_trajectory_comparison','coupled_dt_convergence','prior_holdout_development_diagnostic','figures','tests','source_hash_finalization']})
 if not manifest['script_hashes_unchanged'] or not manifest['protocol_hashes_unchanged']:raise RuntimeError('Protocol or scripts changed during run; manifest hash mismatch')
 (OUT/'execution_manifest.json').write_text(json.dumps(manifest,indent=2,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x)))
 print('Phase 5.3B complete; sources unchanged; Phase 5.4 not started.')

if __name__ == '__main__':
 main()
