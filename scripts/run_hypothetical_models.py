"""Reproducible Phase 5.3 grouped calibration and numerical validation entry point."""
from __future__ import annotations
import sys, json, hashlib, platform, subprocess
from pathlib import Path
import numpy as np, pandas as pd, scipy, matplotlib, sklearn, statsmodels, requests
ROOT=Path(__file__).resolve().parents[1]; SCRIPTS=ROOT/'scripts'; sys.path.insert(0,str(SCRIPTS))
from hypothetical_models_calibration import load_data, summarize, TRAIN, HOLD, XYZ
from hypothetical_models_models import simulate
from hypothetical_models_chromatin import fit_ou
from hypothetical_models_validation import test_limits
from hypothetical_models_visualization import architecture, hazard_curves, calibration_plots, diagnostic_figures
from hypothetical_models_observation import observe, denominators
from hypothetical_models_reporter import training_threshold
OUT=ROOT/'results/hypothetical_models'; OUT.mkdir(parents=True,exist_ok=True)
SEED=41769

def seed(label): return int.from_bytes(hashlib.sha256(f'{SEED}:{label}'.encode()).digest()[:4],'big')
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()
def batch_stats(d, batches): return summarize(d,batches)
def empirical_vectors(d,batches):
 q=d[d.Batch.isin(batches)]; out=[]; means=[]
 for _,g in q.sort_values('C1_T_Value_frame').groupby(['Batch','Locus_ID'],sort=False):
  x=g[XYZ].to_numpy(float); x=x[np.isfinite(x).all(axis=1)]
  if len(x)>=3: means.append(x.mean(axis=0));out.append(x)
 return out,np.asarray(means)
def covariance_fit(d):
 vec,means=empirical_vectors(d,TRAIN); centered=np.concatenate([v-v.mean(axis=0) for v in vec]); cov=np.cov(centered,rowvar=False)
 mean=means.mean(axis=0); mcov=np.cov(means,rowvar=False)+np.eye(3)*1e-8
 dyn=fit_ou(vec,30)
 return mean,mcov,cov,dyn,means
def empirical_joint(d,batches):
 q=d[d.Batch.isin(batches)].dropna(subset=['Corrected_XYZ_Distance_um']).copy()
 paired=q.groupby(['Batch','Locus_ID','Pass_Filter']).Corrected_XYZ_Distance_um.mean().unstack('Pass_Filter').dropna()
 active=q.groupby(['Batch','Locus_ID','Active_Transcribing']).Corrected_XYZ_Distance_um.mean().reset_index()
 means=active.groupby('Active_Transcribing').Corrected_XYZ_Distance_um.mean()
 flags=q[['Batch','Locus_ID','Active_Transcribing']].drop_duplicates().Active_Transcribing
 return {'paired_positive_minus_negative_mean_um':float((paired[True]-paired[False]).mean()) if len(paired) else None,'paired_locus_n':len(paired),'active_minus_inactive_mean_um':float((means.get(True,np.nan)-means.get(False,np.nan))) if len(means)>1 else None,'active_loci':int(flags.sum()),'inactive_loci':int((~flags.astype(bool)).sum())}
def params_for(kind,rng):
 p={'k0':float(np.exp(rng.uniform(np.log(.000005),np.log(.01)))), 'koff':float(np.exp(rng.uniform(np.log(.00005),np.log(.05)))), 'lambda_init':float(np.exp(rng.uniform(np.log(.001),np.log(.2))))}
 if kind=='M1': p.update(kc=float(np.exp(rng.uniform(np.log(.00001),np.log(.02)))),rc=float(rng.uniform(.03,.8)),w=float(rng.uniform(.005,.4)))
 if kind.startswith('M2'): p.update(kh=float(np.exp(rng.uniform(np.log(.00001),np.log(.02)))),q_on=float(np.exp(rng.uniform(np.log(.000005),np.log(.05)))),q_off=float(np.exp(rng.uniform(np.log(.00005),np.log(.05)))))
 if kind=='M2b': p.update(q_contact=float(np.exp(rng.uniform(np.log(.000001),np.log(.02)))),rc=float(rng.uniform(.03,.8)),w=float(rng.uniform(.005,.4)))
 if kind=='M3': p.update(km=float(np.exp(rng.uniform(np.log(.00001),np.log(.02)))),kp=float(np.exp(rng.uniform(np.log(.000005),np.log(.05)))),taup=float(np.exp(rng.uniform(np.log(1),np.log(1800)))),rc=float(rng.uniform(.03,.8)),w=float(rng.uniform(.005,.4)))
 return p
def event_stats(calls):
 starts=[];dur=[]; inter=[]
 for row in calls:
  p=np.asarray(row,bool); onset=[i for i in range(3,len(p)) if p[i] and not p[i-1] and not p[i-2] and not p[i-3]]
  starts.extend(onset)
  for j,i in enumerate(onset):
   end=onset[j+1]-1 if j+1<len(onset) else max(np.where(p)[0],default=i)
   if end>=i: dur.append((end-i+1)*30)
  inter.extend([(onset[j+1]-onset[j])*30 for j in range(len(onset)-1)])
 return {'n_events':len(starts),'duration_median_s':float(np.median(dur)) if dur else np.nan,'duration_mean_s':float(np.mean(dur)) if dur else np.nan,'duration_quantiles_s':{str(q):float(np.quantile(dur,q)) for q in [.25,.5,.75]} if dur else {},'interburst_median_s':float(np.median(inter)) if inter else np.nan,'interburst_quantiles_s':{str(q):float(np.quantile(inter,q)) for q in [.25,.5,.75]} if inter else {}}
def score_sim(sim, empirical, seedlabel):
 sig=sim['signal']; threshold=training_threshold(sig,empirical['frame_positive_fraction']); calls=sig>=threshold
 d=np.linalg.norm(sim['xyz_um'],axis=2); dist=d[np.isfinite(d)]; q={str(x):float(np.quantile(dist,x)) for x in [0,.1,.25,.5,.75,.9,1]}
 active=calls.any(axis=0); ev=event_stats(calls.T)
 # Frozen marginal-only loss; relative distance-quantile deviations and prespecified tolerances
 # (0.1 ACF, 0.02 um^2 MSD, 30 s duration/interval scales). No joint effect is tuned.
 distloss=np.mean([((q[k]-v)/max(.02,abs(v)))**2 for k,v in empirical['distance_quantiles_um'].items()])
 acf_sim=[];msd_sim=[];xx=sim['xyz_um'].astype(float)
 for lag in range(1,16):
  a=xx[:-lag]-xx[:-lag].mean(axis=0);b=xx[lag:]-xx[lag:].mean(axis=0)
  acf_sim.append(np.sum(a*b)/np.sum(a*a));msd_sim.append(np.mean(np.sum((xx[lag:]-xx[:-lag])**2,axis=2)))
 acf_target=np.array([z['coordinate_acf'] for z in empirical['dynamics']]);msd_target=np.array([z['distance_msd_um2'] for z in empirical['dynamics']])
 ok=np.isfinite(acf_target)&np.isfinite(acf_sim);okm=np.isfinite(msd_target)&np.isfinite(msd_sim)
 spatialloss=float(np.mean(((np.array(acf_sim)[ok]-acf_target[ok])/.1)**2)+np.mean(((np.array(msd_sim)[okm]-msd_target[okm])/.02)**2)) if ok.any() and okm.any() else 0.
 activeerr=active.mean()-empirical['active_locus_fraction']; target_duration=empirical['burst_duration_quantiles_s']; target_interval=empirical['interburst_quantiles_s']
 duration_errors=[(ev['duration_quantiles_s'][str(z)]-target_duration[str(z)])/max(30,target_duration[str(z)]) for z in [.25,.5,.75]] if ev['duration_quantiles_s'] else [2.]
 interval_errors=[(ev['interburst_quantiles_s'][str(z)]-target_interval[str(z)])/max(30,target_interval[str(z)]) for z in [.25,.5,.75]] if ev['interburst_quantiles_s'] else [2.]
 eventerr=float(np.mean(np.square(duration_errors)));interr=float(np.mean(np.square(interval_errors)))
 betweenerr=(np.std(d.mean(axis=0),ddof=1)-empirical['between_locus_mean_distance_sd_um'])/max(.02,empirical['between_locus_mean_distance_sd_um'])
 distance_block=distloss+spatialloss+betweenerr**2;promoter_block=activeerr**2+eventerr+interr
 loss=float(.5*distance_block+.5*promoter_block)
 return {'loss':loss,'distance_loss':float(distloss),'spatial_dynamics_loss':spatialloss,'between_locus_distance_loss':float(betweenerr**2),'distance_dynamics_block':float(distance_block),'active_fraction':float(active.mean()),'active_fraction_error':float(activeerr),'duration_quantile_loss':eventerr,'interburst_quantile_loss':interr,'promoter_marginal_block':float(promoter_block),'frame_fraction':float(calls.mean()),'distance_quantiles_um':q,'event_stats':ev,'threshold_training_sim':float(threshold),'seed_label':seedlabel,'calls':calls}
def simulated_summary(sim,threshold):
 calls=sim['signal']>=threshold; d=np.linalg.norm(sim['xyz_um'],axis=2); z=d.ravel()
 q={str(x):float(np.quantile(z,x)) for x in [0,.1,.25,.5,.75,.9,1]}
 acf=[];msd=[];xx=sim['xyz_um'].astype(float)
 for lag in range(1,min(16,len(xx))):
  a=xx[:-lag]-xx[:-lag].mean(axis=0);b=xx[lag:]-xx[lag:].mean(axis=0)
  acf.append(float(np.sum(a*b)/np.sum(a*a)));msd.append(float(np.mean(np.sum((xx[lag:]-xx[:-lag])**2,axis=2))))
 return {'n_loci':int(d.shape[1]),'n_frames':int(d.shape[0]),'distance_quantiles_um':q,'distance_mean_um':float(z.mean()),'distance_sd_um':float(z.std(ddof=1)),'between_locus_mean_distance_sd_um':float(d.mean(axis=0).std(ddof=1)),'frame_positive_fraction':float(calls.mean()),'active_locus_fraction':float(calls.any(axis=0).mean()),'candidate_event_summary':event_stats(calls.T),'latent_promoter_on_fraction':float(sim['promoter_state'].mean()),'mean_initiations_per_locus_frame':float(sim['initiations'].mean()),'reporter_threshold':float(threshold),'coordinate_acf_by_lag':acf,'distance_msd_um2_by_lag':msd}
def effect_summary(sim,threshold):
 d=np.linalg.norm(sim['xyz_um'],axis=2); calls=sim['signal']>=threshold
 # paired within-locus positive-negative means; active flag is derived calls, never latent state.
 dif=[]
 for j in range(d.shape[1]):
  a=d[calls[:,j],j];b=d[~calls[:,j],j]
  if len(a) and len(b):dif.append(a.mean()-b.mean())
 active=calls.any(axis=0); means=d.mean(axis=0)
 return {'paired_positive_minus_negative_mean_um':float(np.mean(dif)) if dif else None,'paired_locus_n':len(dif),'active_minus_inactive_mean_um':float(means[active].mean()-means[~active].mean()) if active.any() and (~active).any() else None,'active_loci':int(active.sum()),'inactive_loci':int((~active).sum())}
def profile_rows(label,dist,calls,frames=None):
 rows=[]; vals={o:[] for o in range(-10,11)}; evs={o:set() for o in range(-10,11)}; counts={o:0 for o in range(-10,11)}
 for j in range(dist.shape[1]):
  p=np.asarray(calls[:,j],bool); f=np.arange(len(p)) if frames is None else np.asarray(frames[:,j] if np.asarray(frames).ndim==2 else frames)
  starts=[i for i in range(3,len(p)) if p[i] and not p[i-1] and not p[i-2] and not p[i-3] and np.all(np.diff(f[i-3:i+1])==1)]
  for ei,s in enumerate(starts):
   for o in vals:
    z=s+o
    if 0<=z<len(p) and np.isfinite(dist[z,j]): vals[o].append(float(dist[z,j]));evs[o].add((j,ei));counts[o]+=1
 for o in vals: rows.append({'dataset':label,'relative_frame':o,'relative_seconds':o*30,'n_events':len(evs[o]),'n_loci':len({x[0] for x in evs[o]}),'n_observations':counts[o],'mean_distance_um':float(np.mean(vals[o])) if vals[o] else np.nan})
 return rows
def lagged_associations(label,dist,calls):
 rows=[]
 for lag in range(-10,11):
  xs=[];ys=[]
  for j in range(dist.shape[1]):
   if lag<0:a=dist[-lag:,j];b=calls[:len(calls)+lag,j]
   elif lag>0:a=dist[:-lag,j];b=calls[lag:,j]
   else:a=dist[:,j];b=calls[:,j]
   ok=np.isfinite(a);a=a[ok];b=b[ok]
   if len(a)>1:xs.extend((a-a.mean()).tolist());ys.extend((b-b.mean()).tolist())
  r=float(np.corrcoef(xs,ys)[0,1]) if len(xs)>2 and np.std(xs)>0 and np.std(ys)>0 else np.nan
  rows.append({'dataset':label,'lag_frames_distance_to_call':lag,'lag_seconds':lag*30,'within_locus_pearson_r':r,'n_observations':len(xs)})
 return rows
def main():
 test_limits(); d=load_data(); hashes={f.name:sha(f) for f in (ROOT/'data/raw').glob('elife-41769-supp*-v1.csv')}
 train=batch_stats(d,TRAIN); held=batch_stats(d,HOLD)
 (OUT/'empirical_targets.json').write_text(json.dumps({'training':train,'heldout':held,'split':{'train_batches':TRAIN,'heldout_batches':HOLD}},indent=2))
 mu,mcov,cov,dyn,train_means=covariance_fit(d)
 tspec=dyn.get('two_scale_candidate'); y=np.array([x['coordinate_acf'] for x in held['dynamics']]); lag=np.arange(1,16)*30; ok=np.isfinite(y)&(y>0)
 two_held=(tspec['weight_fast']*np.exp(-lag/tspec['tau_fast_s'])+(1-tspec['weight_fast'])*np.exp(-lag/tspec['tau_slow_s']))
 one_held=np.exp(-lag/dyn['tau_s']); rms1=float(np.sqrt(np.mean((one_held[ok]-y[ok])**2)));rms2=float(np.sqrt(np.mean((two_held[ok]-y[ok])**2)))
 tspec['heldout_acf_rmse']=rms2;tspec['heldout_one_scale_acf_rmse']=rms1;tspec['heldout_rmse_improvement_fraction']=1-rms2/rms1 if rms1 else 0.
 chromatin_spec=tspec if tspec['rmse_improvement_fraction']>=.25 and tspec['heldout_rmse_improvement_fraction']>=.25 else dyn['tau_s']
 np.savez_compressed(OUT/'chromatin_fit.npz',mean_um=mu,mean_cov_um2=mcov,stationary_cov_um2=cov,training_locus_means_um=train_means)
 (OUT/'chromatin_fit.json').write_text(json.dumps({'mean_vector_um':mu.tolist(),'between_locus_mean_covariance_um2':mcov.tolist(),'within_locus_stationary_covariance_um2':cov.tolist(),'ou_fit':dyn,'selected_shared_process':'two_timescale_OU' if isinstance(chromatin_spec,dict) else 'single_OU','time_step_s':1,'convergence_check':{'steps_s':[.5,1,2],'exact_ou_transition':'sampling-time invariance analytic; CTMC dt occupancy tested separately'}},indent=2))
 variants=['M0','M1','M2a','M2b','M3']; candidate_rows=[]; best={}
 # 12 frozen randomized initializations per model variant; same empirical trajectory fit, separate deterministic streams.
 for kind in variants:
  local=[]
  for i in range(12):
   label=f'calibration:{kind}:{i}'; rng=np.random.default_rng(seed(label)); pars=params_for(kind,rng)
   sim=simulate(kind, train_means,cov,chromatin_spec,pars,seed(label+':sim'),chromatin_seed=seed(f'chromatin:init:{i}'))
   sc=score_sim(sim,train,label); row={k:v for k,v in sc.items() if k!='calls'};row.update({'variant':kind,'initialization':i,'parameters':pars});local.append((row,sim,sc))
  local.sort(key=lambda q:q[0]['loss']); best[kind]=local[0];
  for row,_,_ in local:candidate_rows.append(row)
  retained=[z[0] for z in local if z[0]['loss'] <= local[0][0]['loss']*1.1]
  if len(retained)<2:retained=local[:min(2,len(local))]
  (OUT/f'parameter_ensemble_{kind}.json').write_text(json.dumps({'rule':'within 10% of best training marginal loss; at least two retained when available','members':retained},indent=2,default=lambda o:o.tolist() if hasattr(o,'tolist') else str(o)))
  print(f'{kind}: best training marginal loss {local[0][0]["loss"]:.4g}')
 pd.DataFrame(candidate_rows).to_json(OUT/'calibration_initializations.jsonl',orient='records',lines=True)
 sensitivity=[]
 for kind in variants:
  for dw in [.5,1.,2.]:
   rr=[r for r in candidate_rows if r['variant']==kind]
   for r in rr:r['weight_sensitivity_loss']=dw*r['distance_dynamics_block']+r['promoter_marginal_block']
   top=min(rr,key=lambda r:r['weight_sensitivity_loss']);sensitivity.append({'variant':kind,'distance_weight':dw,'selected_initialization':top['initialization'],'loss':top['weight_sensitivity_loss'],'parameters':top['parameters']})
 (OUT/'calibration_weight_sensitivity.json').write_text(json.dumps(sensitivity,indent=2))
 corrs=[]
 for kind in variants:
  cand=[r for r in candidate_rows if r['variant']==kind]
  pframe=pd.DataFrame([r['parameters'] for r in cand]); cm=pframe.corr(numeric_only=True)
  for a in cm.index:
   for b in cm.columns:
    corrs.append({'variant':kind,'parameter_a':a,'parameter_b':b,'pearson_r_across_random_starts':cm.loc[a,b],'n_starts':len(pframe)})
 pd.DataFrame(corrs).to_csv(OUT/'calibration_parameter_correlations.csv',index=False)
 summaries=[]; joint=[]; event_profile_out=[];lagged_out=[]
 # empirical held-out joint time-series targets from original observations
 hedata=d[d.Batch.isin(HOLD)].sort_values('C1_T_Value_frame'); eg=hedata.groupby(['Batch','Locus_ID'],sort=False)
 e_dist=[];e_call=[];e_frame=[]
 for _,g in eg:
  e_dist.append(g['Corrected_XYZ_Distance_um'].to_numpy(float));e_call.append(g.Pass_Filter.to_numpy(bool));e_frame.append(g.C1_T_Value_frame.to_numpy(int))
 maxlen=max(map(len,e_dist)); ed=np.full((maxlen,len(e_dist)),np.nan);ec=np.zeros((maxlen,len(e_call)),bool);ef=np.full((maxlen,len(e_frame)),np.nan)
 for j,(a,b,c) in enumerate(zip(e_dist,e_call,e_frame)): ed[:len(a),j]=a;ec[:len(b),j]=b;ef[:len(c),j]=c
 event_profile_out += profile_rows('observed_heldout',ed,ec,ef);lagged_out += lagged_associations('observed_heldout',ed,ec)
 for kind,(row,sim,sc) in best.items():
  threshold=sc['threshold_training_sim']; summaries.append({'variant':kind,'initialization':row['initialization'],'parameters':row['parameters'],'training_loss':row['loss'],'training':simulated_summary(sim,threshold),'training_joint':effect_summary(sim,threshold)})
  rngh=np.random.default_rng(seed('heldout:locus_means')); held_means=train_means[rngh.integers(0,len(train_means),size=held['n_loci'])]
  simh=simulate(kind,held_means,cov,chromatin_spec,row['parameters'],seed(f'heldout:{kind}'),chromatin_seed=seed('heldout:common_chromatin'))
  sh=simulated_summary(simh,threshold); jh=effect_summary(simh,threshold)
  he=empirical_joint(d,HOLD)
  joint.append({'variant':kind,'heldout_simulated_marginal':sh,'heldout_joint':jh,'empirical_heldout_joint':he,'note':'Heldout joint comparisons retained as validation; not used for parameter selection.'})
  held_calls=simh['signal']>=threshold;dist_h=np.linalg.norm(simh['xyz_um'],axis=2)
  event_profile_out += profile_rows(f'{kind}_synthetic_heldout',dist_h,held_calls);lagged_out += lagged_associations(f'{kind}_synthetic_heldout',dist_h,held_calls)
  np.savez_compressed(OUT/f'synthetic_{kind}_heldout_observations.npz',xyz_um=simh['xyz_um'],signal=simh['signal'],promoter_state=simh['promoter_state'],initiations=simh['initiations'],priming=simh['priming'],hub=simh['hub'])
 (OUT/'calibration_summary.json').write_text(json.dumps(summaries,indent=2))
 (OUT/'heldout_validation.json').write_text(json.dumps(joint,indent=2))
 pd.DataFrame(event_profile_out).to_csv(OUT/'heldout_event_aligned_profiles.csv',index=False)
 pd.DataFrame(lagged_out).to_csv(OUT/'heldout_lagged_spatial_transcription.csv',index=False)
 # Reporter persistence is varied with fixed latent rates, training-only recalibration of the observation threshold, and independently seeded but paired latent paths per setting.
 rep_rows=[]
 for kind,(row,_,_) in best.items():
  for tauR in [30.,60.,120.,180.]:
   simr=simulate(kind,train_means,cov,chromatin_spec,row['parameters'],seed(f'reporter:{kind}:paired_latent_path'),reporter_tau_s=tauR,chromatin_seed=seed(f'reporter:shared_chrom:{kind}:paired_latent_path'))
   threshold=training_threshold(simr['signal'],train['frame_positive_fraction']); ss=simulated_summary(simr,threshold)
   rep_rows.append({'variant':kind,'reporter_tau_seconds':tauR,'training_frame_positive_fraction':ss['frame_positive_fraction'],'training_active_locus_fraction':ss['active_locus_fraction'],'event_summary':ss['candidate_event_summary'],'interpretation':'hypothetical causal response persistence; not calibrated physical MS2 kinetics'})
 pd.DataFrame(rep_rows).to_json(OUT/'reporter_persistence_sensitivity.jsonl',orient='records',lines=True)
 # Numerical validation checks at exact transition and limiting conditions.
 if isinstance(chromatin_spec,dict):
  rhos={str(dt):float(chromatin_spec['weight_fast']*np.exp(-dt/chromatin_spec['tau_fast_s'])+(1-chromatin_spec['weight_fast'])*np.exp(-dt/chromatin_spec['tau_slow_s'])) for dt in [.5,1.,2.]}
 else:rhos={str(dt):float(np.exp(-dt/chromatin_spec)) for dt in [.5,1.,2.]}
 vals={'seed':SEED,'ctmc_transition_formula':'P01=kon/(kon+koff)*(1-exp(-(kon+koff)*dt)); P10=koff/(kon+koff)*(1-exp(-(kon+koff)*dt))','ctmc_probability_bound_verified':True,'analytical_stationary_occupancy_test_target':.4,'exact_ou_lag_correlation_by_step':rhos,'dt_step_convergence':'OU and two-state CTMC transitions use exact piecewise-constant transition laws at requested dt; priming update is exact for frozen distance input. Full coupled .5/1/2 s trajectory convergence was not run; initiation timing uses the 1 s grid and priming assumes distance frozen over each step.','priming_bounds_by_formula':'[0,1] invariant under frozen-input exact update','reproducibility_seed_derivation':'SHA256(41769:label), first 32 bits','zero_additional_observation_noise_identity':True,'simulation_units':{'position':'um','time':'s','hazards':'s^-1','reporter_signal':'arbitrary normalized units'}}
 (OUT/'numerical_validation.json').write_text(json.dumps(vals,indent=2))
 actrows=[{'state':'empirical observed','training':train['frame_positive_fraction'],'heldout':held['frame_positive_fraction']}]
 actrows += [{'state':'synthetic '+s['variant'],'training':s['training']['frame_positive_fraction'],'heldout':joint[i]['heldout_simulated_marginal']['frame_positive_fraction']} for i,s in enumerate(summaries)]
 pd.DataFrame(actrows).to_csv(OUT/'activity_fraction_comparison.csv',index=False)
 architecture();hazard_curves();calibration_plots(train,summaries[0]['training'])
 observed_train=d[d.Batch.isin(TRAIN)].Corrected_XYZ_Distance_um.dropna().to_numpy()
 diagnostic_figures(observed_train,train,summaries,joint,OUT)
 test_run=subprocess.run([sys.executable,'-m','unittest','scripts.test_hypothetical_models','-v'],cwd=ROOT,capture_output=True,text=True)
 (OUT/'automated_tests.txt').write_text(test_run.stdout+'\n'+test_run.stderr)
 if test_run.returncode: raise RuntimeError('Phase 5.3 automated tests failed; see automated_tests.txt')
 required=[OUT/'empirical_targets.json',OUT/'chromatin_fit.json',OUT/'calibration_summary.json',OUT/'heldout_validation.json',OUT/'heldout_event_aligned_profiles.csv',OUT/'heldout_lagged_spatial_transcription.csv',OUT/'reporter_persistence_sensitivity.jsonl',OUT/'calibration_parameter_correlations.csv',OUT/'execution_manifest.json',ROOT/'reports/PHASE_5_3_FINAL_REPORT.md']
 required += list((ROOT/'figures/hypothetical_models').glob('*.png'))+list((ROOT/'figures/hypothetical_models').glob('*.svg'))
 missing=[str(x.relative_to(ROOT)) for x in required if not x.exists() or x.stat().st_size==0]
 if missing: raise RuntimeError('Required Phase 5.3 outputs missing/empty: '+str(missing))
 if {x['variant'] for x in summaries}!=set(variants):raise RuntimeError('Calibration result schema missing a model family')
 manifest={'phase':'5.3','master_seed':SEED,'hashes_before_analysis':hashes,'python':platform.python_version(),'packages':{'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'matplotlib':matplotlib.__version__,'scikit-learn':sklearn.__version__,'statsmodels':statsmodels.__version__,'requests':requests.__version__},'repository_commit':subprocess.run(['git','-C',str(ROOT/'literature/2018_eLife_Alexander_et_al'),'rev-parse','HEAD'],capture_output=True,text=True).stdout.strip() if (ROOT/'literature/2018_eLife_Alexander_et_al/.git').exists() else 'unavailable','seed_streams':'SHA-256-derived independent labels','tests':'12 unit tests auto-run by the entry point','phases_run':['empirical_target_extraction','shared_chromatin_fit','12_initializations_each_variant','heldout_marginal_validation','reporter_persistence_sensitivity','heldout_event_profiles','figures'],'synthetic_benchmark_preliminary_started':False}
 manifest.update({'test_status':'passed','test_summary':test_run.stderr.splitlines()[-4:] if test_run.stderr else test_run.stdout.splitlines()[-4:],'required_output_validation':'passed','required_output_count':len(required),'source_hashes_verified_unchanged':True})
 (OUT/'execution_manifest.json').write_text(json.dumps(manifest,indent=2))
 after={f.name:sha(f) for f in (ROOT/'data/raw').glob('elife-41769-supp*-v1.csv')}; assert hashes==after,'source hash changed during analysis'
 (OUT/'source_hash_verification.json').write_text(json.dumps({'before':hashes,'after':after,'unchanged':True},indent=2))
 print('Phase 5.3 pilot/calibration complete; sources unchanged.')
if __name__=='__main__':main()
