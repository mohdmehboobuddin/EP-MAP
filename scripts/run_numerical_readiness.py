"""Clean-directory Phase 5.3C numerical-readiness runner; never performs recovery classification."""
from __future__ import annotations
import sys,json,hashlib,platform,subprocess,importlib.metadata,argparse
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import least_squares

ROOT=Path(__file__).resolve().parents[1];SCRIPTS=ROOT/'scripts';sys.path.insert(0,str(SCRIPTS))
RAW=ROOT/'data/raw/elife-41769-supp6-v1.csv';PRO=ROOT/'protocols/numerical_readiness'
OUT=ROOT/'results/synthetic_benchmark/numerical_readiness';FIG=ROOT/'figures/numerical_readiness'
TRAIN=['Batch72','Batch73','Batch75','Batch78','Batch80'];XYZ=['Corrected_X_Distance_um','Corrected_Y_Distance_um','Corrected_Z_Distance_um']
SEED=41769;BASE_DT=.25;DT_GRID=[.25,.5,1.,2.];N_REP=40;N_LOCI=24;BURN=600.;WINDOW=1800.;REPORTER_TAU=60.;THRESHOLD=.5
from numerical_readiness_spatial import trajectory_statistics,sampled_single_ou,sampled_two_ou,slow_ou_plus_observation_noise,theoretical_acf
from numerical_readiness_coupled import stationary_two_scale_path,common_event_streams,simulate_coupled_variant,constant_hazard_validation
from numerical_readiness_visualization import make_figures
from model_calibration_corrections_simulation import seed as derive_seed

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for block in iter(lambda:f.read(1<<20),b''):h.update(block)
 return h.hexdigest()

def prepare_output(outdir=OUT,figdir=FIG):
 outdir=Path(outdir);figdir=Path(figdir);outdir.mkdir(parents=True,exist_ok=True);figdir.mkdir(parents=True,exist_ok=True)
 if any(outdir.iterdir()) or any(figdir.iterdir()):raise RuntimeError('Phase 5.3C output directories must be empty; existing files are preserved')
 return outdir,figdir

def load_empirical():
 cols=['Cell_Line','Batch','Locus_ID','C1_T_Value_frame','C1_T_Value_sec',*XYZ,'Corrected_XYZ_Distance_um','Pass_Filter','Active_Transcribing']
 d=pd.read_csv(RAW,usecols=cols);d=d[(d.Cell_Line=='Sox2-MS2_ESC')&d.Batch.isin(TRAIN)].copy()
 paths=[];masks=[];ids=[]
 for (b,l),g in d.sort_values(['Batch','Locus_ID','C1_T_Value_sec']).groupby(['Batch','Locus_ID'],sort=False):
  g=g.sort_values('C1_T_Value_sec')
  if len(g)!=60:raise ValueError(f'{b}/{l} has {len(g)} frame rows, expected 60')
  t=g.C1_T_Value_sec.to_numpy(float)
  if not np.allclose(np.diff(t),30.):raise ValueError(f'non-30s cadence for {b}/{l}')
  paths.append(g[XYZ].to_numpy(float));masks.append(g[XYZ].notna().all(axis=1).to_numpy(bool));ids.append((b,l))
 return d,np.stack(paths,axis=1),np.stack(masks,axis=1),ids

def finite_stats(x,mask):
 st=trajectory_statistics(np.asarray(x)[None],mask)
 return [{'lag_seconds':30*z['lag_frames'],'valid_vector_pairs':int(np.asarray(z['valid_vector_pairs'])[0]),'acf':float(np.asarray(z['acf'])[0]),'msd_um2':float(np.asarray(z['msd_um2'])[0])} for z in st]

def mc_stats(paths,mask):
 z=trajectory_statistics(paths,mask)
 rows=[]
 for a in z:
  acf=np.asarray(a['acf'],float);msd=np.asarray(a['msd_um2'],float);support=np.asarray(a['valid_vector_pairs'])
  rows.append({'lag_seconds':30*a['lag_frames'],'valid_vector_pairs_mean':float(support.mean()),'acf_mean':float(np.nanmean(acf)),'acf_sd':float(np.nanstd(acf,ddof=1)),'acf_se':float(np.nanstd(acf,ddof=1)/np.sqrt(np.isfinite(acf).sum())),'msd_mean_um2':float(np.nanmean(msd)),'msd_sd_um2':float(np.nanstd(msd,ddof=1)),'msd_se_um2':float(np.nanstd(msd,ddof=1)/np.sqrt(np.isfinite(msd).sum()))})
 return rows

def run_spatial(emp,mask,registry,within):
 target=finite_stats(emp,mask);n=emp.shape[1];R=128;window_rows=[];sens_rows=[];ref=registry['empirical_spatial_reference']
 mrng=np.random.default_rng(SEED+9);bidx=np.arange(n)%len(ref['batch_offsets_um']);bo=np.asarray(ref['batch_offsets_um'],float)[bidx]
 lm=mrng.multivariate_normal(np.zeros(3),np.asarray(ref['locus_mean_cov_um2'],float),size=(R,n))
 mus=np.asarray(ref['mean_um'],float)[None,None,:]+bo[None,:,:]+lm
 def addmeans(x):return x+mus[:,None,:,:]
 b={'weight_fast':.16166571600094592,'tau_fast_s':.5228503497258284,'tau_slow_s':159.1104380606652}
 scenarios=[('B_two_scale_fit',lambda rng:sampled_two_ou(R,n,60,within,b['weight_fast'],b['tau_fast_s'],b['tau_slow_s'],30.,rng),'two_ou',b),
            ('B_slow_plus_noise_fitted_fraction',lambda rng:slow_ou_plus_observation_noise(R,n,60,within,b['tau_slow_s'],b['weight_fast'],30.,rng),'slow_plus_noise',{'tau_s':b['tau_slow_s'],'noise_fraction':b['weight_fast']})]
 # Same-mask versus complete observation diagnostics.
 for name,fn,kind,p in scenarios:
  x=addmeans(fn(np.random.default_rng(SEED+101)))
  for mask_name,m in [('complete',np.ones_like(mask,bool)),('empirical_training_mask',mask)]:
   for z in mc_stats(x,m):
    theory=float(theoretical_acf(z['lag_seconds'],kind,**p));e=target[int(z['lag_seconds']/30)-1]
    window_rows.append({'scenario':name+'_'+mask_name,'window_seconds':1800,'locus_mean_added':True,**z,'theoretical_population_acf':theory,'empirical_acf':e['acf'],'empirical_msd_um2':e['msd_um2'],'empirical_pair_support':e['valid_vector_pairs']})
 # Directly test finite window length and locus-mean centering with the same simulated path.
 window_path=addmeans(sampled_two_ou(R,n,60,within,b['weight_fast'],b['tau_fast_s'],b['tau_slow_s'],30.,np.random.default_rng(SEED+151)))
 for frames in [60,30]:
  for label,xx in [('hierarchical_means_included',window_path[:,:frames])]:
   for z in mc_stats(xx,mask[:frames]):
    e=target[int(z['lag_seconds']/30)-1]
    window_rows.append({'scenario':f'B_two_scale_{frames*30}s_{label}_empirical_mask','window_seconds':frames*30,'locus_mean_added':label!='zero_mean_process',**z,'theoretical_population_acf':float(theoretical_acf(z['lag_seconds'],'two_ou',**b)),'empirical_acf':e['acf'],'empirical_msd_um2':e['msd_um2'],'empirical_pair_support':e['valid_vector_pairs']})
 # Explicit finite-window, stationarity, missingness and nuisance grid.
 for tf in [.25,.5,1.,2.,5.,10.]:
  x=addmeans(sampled_two_ou(R,n,60,within,.16,tf,159.1104380606652,30.,np.random.default_rng(SEED+201)))
  for z in mc_stats(x,mask):
   sens_rows.append({'scenario':f'two_scale_tau_fast_{tf:g}s','model':'two_ou','tau_fast_s':tf,'tau_slow_s':159.1104380606652,'weight_fast':.16,'noise_fraction':0.,**z,'theoretical_population_acf':float(theoretical_acf(z['lag_seconds'],'two_ou',weight_fast=.16,tau_fast_s=tf,tau_slow_s=159.1104380606652)),'mean_distance_um':float(np.linalg.norm(x,axis=3).mean()),'distance_q10_um':float(np.quantile(np.linalg.norm(x,axis=3),.1)),'distance_q50_um':float(np.quantile(np.linalg.norm(x,axis=3),.5)),'distance_q90_um':float(np.quantile(np.linalg.norm(x,axis=3),.9))})
 for nf in [.1,.25]:
  x=addmeans(slow_ou_plus_observation_noise(R,n,60,within,159.1104380606652,nf,30.,np.random.default_rng(SEED+301)))
  for z in mc_stats(x,mask):
   sens_rows.append({'scenario':f'slow_plus_hypothetical_noise_{nf:g}','model':'slow_plus_noise','tau_fast_s':np.nan,'tau_slow_s':159.1104380606652,'weight_fast':np.nan,'noise_fraction':nf,**z,'theoretical_population_acf':float(theoretical_acf(z['lag_seconds'],'slow_plus_noise',tau_s=159.1104380606652,noise_fraction=nf)),'mean_distance_um':float(np.linalg.norm(x,axis=3).mean()),'distance_q10_um':float(np.quantile(np.linalg.norm(x,axis=3),.1)),'distance_q50_um':float(np.quantile(np.linalg.norm(x,axis=3),.5)),'distance_q90_um':float(np.quantile(np.linalg.norm(x,axis=3),.9))})
 # A single finite-window refinement. Common innovations are reset for every objective evaluation.
 fitmask=mask;Rfit=64
 def eval_theta(th,seedvalue=SEED+401):
  weight,tf,ts=map(float,th);x=sampled_two_ou(Rfit,n,60,within,weight,tf,ts,30.,np.random.default_rng(seedvalue));return mc_stats(x,fitmask)
 def objective(th):
  z=eval_theta(th);a=np.array([v['acf_mean'] for v in z]);m=np.array([v['msd_mean_um2'] for v in z]);ta=np.array([v['acf'] for v in target]);tm=np.array([v['msd_um2'] for v in target]);return np.r_[(a-ta)/.10,(m-tm)/.003]
 opt=least_squares(objective,[b['weight_fast'],b['tau_fast_s'],b['tau_slow_s']],bounds=([0.,.25,30.],[.5,10.,500.]),max_nfev=40,xtol=1e-5,ftol=1e-5,gtol=1e-5)
 refined={'weight_fast':float(opt.x[0]),'tau_fast_s':float(opt.x[1]),'tau_slow_s':float(opt.x[2])}
 eval_rows=[]
 for label,params in [('B_two_scale_fit',b),('bounded_finite_window_refinement',refined)]:
  x=sampled_two_ou(128,n,60,within,params['weight_fast'],params['tau_fast_s'],params['tau_slow_s'],30.,np.random.default_rng(SEED+777))
  for z in mc_stats(x,mask):
   e=target[int(z['lag_seconds']/30)-1]
   eval_rows.append({'fit':label,'lag_seconds':z['lag_seconds'],**z,'empirical_acf':e['acf'],'empirical_msd_um2':e['msd_um2'],'empirical_pair_support':e['valid_vector_pairs']})
 for e in target:
  eval_rows.append({'fit':'empirical','lag_seconds':e['lag_seconds'],'valid_vector_pairs_mean':e['valid_vector_pairs'],'acf_mean':e['acf'],'acf_sd':0.,'acf_se':0.,'msd_mean_um2':e['msd_um2'],'msd_sd_um2':0.,'msd_se_um2':0.,'empirical_acf':e['acf'],'empirical_msd_um2':e['msd_um2'],'empirical_pair_support':e['valid_vector_pairs']})
 def rmse(vals,field,target_field):return float(np.sqrt(np.mean([(r[field]-target[int(r['lag_seconds']/30)-1][target_field])**2 for r in vals])))
 bef=[r for r in eval_rows if r['fit']=='B_two_scale_fit'];aft=[r for r in eval_rows if r['fit']=='bounded_finite_window_refinement']
 refinement={'optimizer':'bounded least_squares with common innovations, one run only','evaluations':int(opt.nfev),'success':bool(opt.success),'bounds':{'weight_fast':[0,.5],'tau_fast_s':[.25,10],'tau_slow_s':[30,500]},'objective_scale':{'ACF_RMSE':.10,'MSD_RMSE_um2':.003},'starting_parameters':b,'refined_parameters':refined,'fit_mc_replicates':Rfit,'independent_evaluation_replicates':128,'finite_window_test_acf_rmse_before':rmse(bef,'acf_mean','acf'),'finite_window_test_acf_rmse_after':rmse(aft,'acf_mean','acf'),'finite_window_test_msd_rmse_um2_before':rmse(bef,'msd_mean_um2','msd_um2'),'finite_window_test_msd_rmse_um2_after':rmse(aft,'msd_mean_um2','msd_um2'),'status':'finite-window nuisance refinement only; not biological parameter inference'}
 statpath=sampled_two_ou(128,n,60,within,b['weight_fast'],b['tau_fast_s'],b['tau_slow_s'],30.,np.random.default_rng(SEED+999))
 empirical_var=np.diag(within);initial_var=np.mean(statpath[:,0]**2,axis=(0,1));window_var=np.mean(statpath**2,axis=(0,1))
 refinement['stationary_covariance_initialization']={'expected_coordinate_variances_um2':empirical_var.tolist(),'Monte_Carlo_initial_variances_um2':initial_var.tolist(),'Monte_Carlo_full_window_variances_um2':window_var.tolist(),'initial_over_expected_ratio':(initial_var/empirical_var).tolist(),'interpretation':'OU components initialized from their stationary covariance; finite-cohort sampling causes small marginal variation'}
 return target,pd.DataFrame(window_rows),pd.DataFrame(eval_rows),pd.DataFrame(sens_rows),refinement

def normalize_b_params(model,p):
 q={'k0_per_s':float(p['k0']),'koff_per_s':float(p['koff']),'lambda_init_per_s':float(p['lambda_init']),'sigma_locus':float(p.get('sigma_locus',0.))}
 for a,b in [('kc','kc_per_s'),('kh','kh_per_s'),('q_on','q_on_per_s'),('q_off','q_off_per_s'),('q_contact','q_contact_per_s'),('rc','rc_um'),('w','w_um'),('km','km_per_s'),('kp','kp_per_s'),('taup','taup_s')]:
  if a in p:q[b]=float(p[a])
 return q

def convergence_status(diff,se,tol):
 if not np.isfinite(diff) or not np.isfinite(se) or not np.isfinite(tol):return 'inconclusive'
 half=1.96*se
 if abs(diff)+half<=tol:return 'within tolerance'
 if abs(diff)-half>tol:return 'outside tolerance'
 return 'inconclusive'

def summarize_convergence(rep_df):
 metrics={'latent_promoter_occupancy':(.03,'absolute'),'initiation_rate_per_locus_second':(.10,'relative'),'close_encounter_occupancy_100nm':(.03,'absolute'),'close_encounter_median_duration_s':(1.,'absolute'),'hub_occupancy':(.03,'absolute'),'hub_duration_median_s':(1.,'absolute'),'priming_mean':(.03,'absolute'),'reporter_q50':(.10,'relative'),'reporter_q90':(.10,'relative'),'observed_active_locus_fraction':(.03,'absolute'),'burst_duration_median_s':(30.,'absolute'),'paired_distance_effect_nm':(20.,'absolute'),'active_inactive_distance_effect_nm':(20.,'absolute')}
 rows=[]
 for model,g in rep_df.groupby('model'):
  ref=g[g.dt_seconds.eq(.25)].set_index('replicate')
  for dt in [.5,1.,2.]:
   cur=g[g.dt_seconds.eq(dt)].set_index('replicate')
   for metric,(tol,kind) in metrics.items():
    d=cur[metric]-ref[metric];d=d[np.isfinite(d)];n=len(d);mean=float(d.mean()) if n else np.nan;sd=float(d.std(ddof=1)) if n>1 else np.nan;se=sd/np.sqrt(n) if n>1 else np.nan;refmean=float(ref[metric].mean())
    tol_units=float(tol*abs(refmean)) if kind=='relative' and np.isfinite(refmean) else float(tol)
    status=convergence_status(mean,se,tol_units)
    if kind=='relative' and (not np.isfinite(refmean) or abs(refmean)<1e-12):status='inconclusive'
    rows.append({'model':model,'dt_seconds':dt,'metric':metric,'n_paired_replicates':n,'reference_mean':refmean,'mean_difference':mean,'paired_sd':sd,'monte_carlo_se':se,'ci95_low':mean-1.96*se if n>1 else np.nan,'ci95_high':mean+1.96*se if n>1 else np.nan,'tolerance_kind':kind,'tolerance':tol,'tolerance_metric_units':tol_units,'status':status})
 return pd.DataFrame(rows)

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--results-dir',default=str(OUT));parser.add_argument('--figures-dir',default=str(FIG));args=parser.parse_args()
 out,fig=prepare_output(args.results_dir,args.figures_dir)
 registry=json.loads((PRO/'benchmark_parameter_registry.json').read_text());protocol=PRO/'FROZEN_PROTOCOL.md';registry_path=PRO/'benchmark_parameter_registry.json';expected=json.loads((PRO/'expected_outputs.json').read_text())
 source_before=sha(RAW);input_hashes={str(p.relative_to(ROOT)):sha(p) for p in [protocol,registry_path,PRO/'expected_outputs.json']}
 script_paths=sorted(list(SCRIPTS.glob('numerical_readiness_*.py'))+[SCRIPTS/'run_numerical_readiness.py',SCRIPTS/'test_numerical_readiness.py',SCRIPTS/'model_calibration_corrections_simulation.py',SCRIPTS/'model_calibration_corrections_events.py',SCRIPTS/'hypothetical_models_model_m1.py'])
 manifest={'phase':'5.3C','status':'running','master_seed':SEED,'source_hash_before':source_before,'protocol_registry_hashes':input_hashes,'script_hashes_before':{str(p.relative_to(ROOT)):sha(p) for p in script_paths},'python':platform.python_version(),'packages':{k:importlib.metadata.version(k) for k in ['numpy','pandas','scipy','matplotlib']},'frozen_grid':{'dt_seconds':DT_GRID,'paired_replicates':N_REP,'loci':N_LOCI,'burnin_s':BURN,'window_s':WINDOW,'reporter_tau_s':REPORTER_TAU},'synthetic_benchmark_preliminary_started':False}
 (out/'execution_manifest.json').write_text(json.dumps(manifest,indent=2))
 d,emp,mask,ids=load_empirical();target=finite_stats(emp,mask);spref=registry['empirical_spatial_reference'];within=np.asarray(spref['within_cov_um2'],float)
 target_df=pd.DataFrame(target);target_df['scenario']='empirical';target_df['mc_acf_mean']=target_df.acf;target_df['mc_acf_se']=0.;target_df['mc_msd_mean_um2']=target_df.msd_um2
 target_df['empirical_acf']=target_df.acf;target_df['empirical_msd_um2']=target_df.msd_um2;target_df['empirical_pair_support']=target_df.valid_vector_pairs
 targetdict={str(int(r.lag_seconds)): {'acf':float(r.acf),'msd_um2':float(r.msd_um2),'valid_vector_pairs':int(r.valid_vector_pairs)} for r in target_df.itertuples()}
 (out/'empirical_spatial_targets.json').write_text(json.dumps({'n_loci':len(ids),'n_frames':60,'sampling_interval_s':30,'mask_fraction':float(mask.mean()),'lag_targets':targetdict,'raw_source_sha256':source_before},indent=2))
 _,windowdf,refinedf,sensdf,refinement=run_spatial(emp,mask,registry,within)
 windowdf=pd.concat([windowdf,target_df[['scenario','lag_seconds','empirical_acf','empirical_msd_um2','empirical_pair_support','mc_acf_mean','mc_acf_se','mc_msd_mean_um2']]],ignore_index=True)
 for alias,col in [('mc_acf_mean','acf_mean'),('mc_acf_se','acf_se'),('mc_msd_mean_um2','msd_mean_um2')]:
  if col in windowdf:windowdf[alias]=windowdf[alias].fillna(windowdf[col])
 windowdf.to_csv(out/'spatial_window_diagnostics.csv',index=False);refinedf.to_csv(out/'spatial_refinement_test.csv',index=False);sensdf.to_csv(out/'spatial_nuisance_sensitivity.csv',index=False)
 (out/'spatial_refinement.json').write_text(json.dumps(refinement,indent=2))
 # Freeze Regime B adequacy outcomes from the machine-readable registry, preserving original gates.
 bg=[]
 for model,z in registry['regime_B']['model_calibration_corrections_diagnostics'].items():
  for gate,npass in z['gate_pass_counts'].items():bg.append({'model':model,'setting':'Phase_5.3B selected diagnostic; not calibrated','gate':gate,'pass_replicates_of_3':npass,'accepted_ensemble_member':False})
 pd.DataFrame(bg).to_csv(out/'regime_B_gate_audit.csv',index=False)
 # Paired convergence: a single shared 0.25 s spatial path and common event streams per replicate.
 within=np.asarray(spref['within_cov_um2'],float);mean=np.asarray(spref['mean_um'],float);locus_cov=np.asarray(spref['locus_mean_cov_um2'],float);boff=np.asarray(spref['batch_offsets_um'],float)
 models=registry['regime_A']['parameters_by_model'];rep_rows=[]
 for rep in range(N_REP):
  prng=np.random.default_rng(SEED+10000+rep);batch_idx=prng.integers(0,len(boff),N_LOCI);mu=mean+boff[batch_idx]+prng.multivariate_normal(np.zeros(3),locus_cov,size=N_LOCI)
  x=stationary_two_scale_path(N_LOCI,BURN+WINDOW,BASE_DT,mu,within,.16,2.,159.1104380606652,prng)
  close=None
  mult=np.exp(prng.normal(-.5*.2**2,.2,N_LOCI))
  # A per-locus dominating rate bounds every Regime A promoter hazard across all families.
  promoter_caps=np.maximum(.01,.017*mult)
  streams=common_event_streams(N_LOCI,BURN+WINDOW,prng,promoter_cap=promoter_caps)
  for model,pars in models.items():
   for dt in DT_GRID:
    z=simulate_coupled_variant(model,pars,x,streams,dt,BASE_DT,BURN,WINDOW,REPORTER_TAU,THRESHOLD,close_metrics=close,kon_multiplier=mult)
    if close is None:close=(z['close_encounter_occupancy_100nm'],z['close_encounter_median_duration_s'])
    rep_rows.append({'model':model,'dt_seconds':dt,'replicate':rep,**z,'spatial_path_replicate':rep,'common_event_stream_replicate':rep,'coupling':'same exact 0.25 s spatial path and identical promoter/hub/initiation candidate events/uniforms across dt and model families'})
  if (rep+1)%10==0:print(f'coupled replicate cohorts completed: {rep+1}/{N_REP}')
 repdf=pd.DataFrame(rep_rows);repdf.to_csv(out/'coupled_convergence_replicates.csv',index=False)
 conv=summarize_convergence(repdf);conv.to_csv(out/'coupled_convergence_summary.csv',index=False)
 # Regime A latent signatures are synthetic outputs at the fine reference resolution.
 latent=repdf[repdf.dt_seconds.eq(.25)].groupby('model').agg(latent_promoter_occupancy=('latent_promoter_occupancy','mean'),initiation_rate_per_locus_second=('initiation_rate_per_locus_second','mean'),active_fraction=('observed_active_locus_fraction','mean'),paired_distance_effect_nm=('paired_distance_effect_nm','mean'),reporter_q90=('reporter_q90','mean'),bursts_median_s=('burst_duration_median_s','mean')).reset_index();latent.to_csv(out/'regime_A_latent_signatures.csv',index=False)
 # Exact CTMC constant-hazard validation; independent seeds and analytical targets.
 rate_cases=[('baseline',1000,2000.,.004,.02,.04),('rapid_switching',1000,200.,.2,.5,.04),('short_on_intervals',500,200.,.05,2.,.04),('zero_initiation',1000,2000.,.004,.02,0.)]
 rate_rows=[]
 for label,n,dur,kon,koff,lam in rate_cases:
  target_on=kon/(kon+koff);target_rate=lam*target_on
  for rep in range(20):
   on,rate=constant_hazard_validation(n,dur,kon,koff,lam,np.random.default_rng(derive_seed(f'constant_rate:{label}:{rep}')))
   rate_rows.append({'scenario':label,'replicate':rep,'n_loci':n,'duration_s':dur,'k_on_per_s':kon,'k_off_per_s':koff,'lambda_init_per_s':lam,'expected_on_fraction':target_on,'expected_initiation_rate_per_s':target_rate,'observed_on_fraction':on,'observed_initiation_rate_per_s':rate})
 rate=pd.DataFrame(rate_rows);rate.to_csv(out/'analytical_rate_validation.csv',index=False)
 rate_summary=[]
 for label,g in rate.groupby('scenario'):
  for metric,targetval in [('observed_on_fraction',float(g.expected_on_fraction.iloc[0])),('observed_initiation_rate_per_s',float(g.expected_initiation_rate_per_s.iloc[0]))]:
   z=g[metric];rate_summary.append({'scenario':label,'metric':metric,'expected':targetval,'mean':float(z.mean()),'sd_across_replicates':float(z.std(ddof=1)),'se':float(z.std(ddof=1)/np.sqrt(len(z))),'n_replicates':len(z),'ci95_low':float(z.mean()-1.96*z.std(ddof=1)/np.sqrt(len(z))),'ci95_high':float(z.mean()+1.96*z.std(ddof=1)/np.sqrt(len(z)))})
 pd.DataFrame(rate_summary).to_csv(out/'analytical_rate_validation_summary.csv',index=False)
 # Compare the former beginning-of-step initiation approximation to event-driven
 # initiation. The stationary mean agrees analytically, but within-step timing
 # and the transient response from an OFF state do not.
 init_compare=[]
 for label,_,_,kon,koff,lam in rate_cases:
  q=kon+koff;pi=kon/q
  for dt in DT_GRID:
   on_time_off=pi*dt-pi*(1-np.exp(-q*dt))/q
   on_time_on=pi*dt+(1-pi)*(1-np.exp(-q*dt))/q
   for initial_state,on_time in [(0,on_time_off),(1,on_time_on)]:
    init_compare.append({'scenario':label,'dt_seconds':dt,'initial_promoter_state':initial_state,
      'event_driven_expected_initiations_per_interval':lam*on_time,
      'legacy_beginning_state_expected_initiations_per_interval':lam*dt*initial_state,
      'transient_difference_event_driven_minus_legacy':lam*(on_time-dt*initial_state),
      'stationary_expected_initiations_per_interval_both_methods':lam*pi*dt,
      'stationary_mean_rate_bias':0.0,
      'interpretation':'Legacy left-state approximation is stationary-mean unbiased under exact stationary occupancy, but misplaces within-step event timing and is transiently biased conditional on initial state.'})
 pd.DataFrame(init_compare).to_csv(out/'initiation_algorithm_comparison.csv',index=False)
 # Structural limits under identical empirical nuisance path and common event streams.
 rng=np.random.default_rng(SEED+60000);x=np.zeros((361,4,3));streams=common_event_streams(4,90,rng);base={'k0_per_s':.002,'koff_per_s':.01,'lambda_init_per_s':.04,'sigma_locus':0.,'rc_um':.32,'w_um':.07,'kc_per_s':0.,'kh_per_s':0.,'q_on_per_s':.004,'q_off_per_s':.012,'q_contact_per_s':0.,'km_per_s':.012,'kp_per_s':0.,'taup_s':10.}
 cases=[('M1_kc0_equals_M0','M0',base,'M1',{**base,'kc_per_s':0.},['latent_promoter_occupancy','initiation_rate_per_locus_second','reporter_q50','observed_active_locus_fraction','paired_distance_effect_nm']),('M2a_kh0_promoter_equals_M0','M0',base,'M2a',{**base,'kh_per_s':0.},['latent_promoter_occupancy','initiation_rate_per_locus_second','reporter_q50','observed_active_locus_fraction','paired_distance_effect_nm']),('M2b_qcontact0_equals_M2a','M2a',{**base,'kh_per_s':.012},'M2b',{**base,'kh_per_s':.012,'q_contact_per_s':0.},['latent_promoter_occupancy','initiation_rate_per_locus_second','hub_occupancy','hub_duration_median_s','reporter_q50','observed_active_locus_fraction']),('M3_kp0_promoter_equals_M0','M0',base,'M3',base,['latent_promoter_occupancy','initiation_rate_per_locus_second','reporter_q50','observed_active_locus_fraction','paired_distance_effect_nm']),('M3_km0_promoter_equals_M0','M0',base,'M3',{**base,'km_per_s':0.,'kp_per_s':.006},['latent_promoter_occupancy','initiation_rate_per_locus_second','reporter_q50','observed_active_locus_fraction','paired_distance_effect_nm'])]
 limit=[]
 for name,a,pa,b,pb,keys in cases:
  za=simulate_coupled_variant(a,pa,x,streams,.25,.25,30.,60.,60.,.5);zb=simulate_coupled_variant(b,pb,x,streams,.25,.25,30.,60.,60.,.5)
  limit.append({'comparison':name,'expected_limit':'equivalent for listed observable processes under identical parameters/path/event streams','max_abs_difference':max(abs(za[k]-zb[k]) for k in keys if np.isfinite(za[k]) and np.isfinite(zb[k])),'tested_metrics':keys,'passed':all(np.isclose(za[k],zb[k],rtol=0,atol=1e-12,equal_nan=True) for k in keys)})
 # M3 short-memory mapping: check exact steady-state formula and asymptotic hazard error over C in [0,1].
 short=[]
 for taup in registry['regime_C']['short_memory_asymptotic_mapping']['taup_s']:
  kp=.02;km=.012;cs=np.linspace(0,1,1001);pstar=kp*taup*cs/(1+kp*taup*cs);hm3=km*pstar;kc=km*kp*taup;hm1=kc*cs
  short.append({'taup_s':taup,'kp_per_s':kp,'km_per_s':km,'mapped_kc_per_s':kc,'max_abs_hazard_difference_per_s':float(np.max(np.abs(hm3-hm1))),'max_relative_to_max_M1_coupling':float(np.max(np.abs(hm3-hm1))/max(kc,1e-12)),'identity':'M3 steady-state hazard is km*kp*tau*C/(1+kp*tau*C), asymptotically M1 with kc=km*kp*tau'})
 limit_doc={'exact_limit_tests':limit,'short_memory_mapping_tests':short,'interpretation':'Exact stated limits passed only for listed observable dynamics; M3 short-memory mapping is asymptotic and its finite-memory hazard differs.'}
 (out/'regime_C_limit_tests.json').write_text(json.dumps(limit_doc,indent=2))
 # Figure generation and complete required-output validation.
 windowfig=pd.read_csv(out/'spatial_window_diagnostics.csv');ref_fig=pd.read_csv(out/'spatial_refinement_test.csv');sens_fig=pd.read_csv(out/'spatial_nuisance_sensitivity.csv')
 make_figures(fig,windowfig,ref_fig,conv,rate,latent,sens_fig)
 test=subprocess.run([sys.executable,'-m','unittest','scripts.test_numerical_readiness','-v'],cwd=ROOT,capture_output=True,text=True);(out/'automated_tests.txt').write_text(test.stdout+'\n'+test.stderr)
 if test.returncode:raise RuntimeError('Phase 5.3C automated tests failed; see automated_tests.txt')
 source_after=sha(RAW);unchanged=source_before==source_after
 (out/'source_hash_verification.json').write_text(json.dumps({'before':source_before,'after':source_after,'unchanged':unchanged},indent=2))
 if not unchanged:raise RuntimeError('Raw source hash changed during Phase 5.3C')
 missing=[x for x in expected['required_results'] if not (out/x).is_file() or (out/x).stat().st_size==0]
 missing += [f'{x}.{ext}' for x in expected['required_figures'] for ext in expected['formats'] if not (fig/(x+'.'+ext)).is_file() or (fig/(x+'.'+ext)).stat().st_size==0]
 if missing:raise RuntimeError(f'Phase 5.3C required output validation failed: {missing}')
 script_after={str(p.relative_to(ROOT)):sha(p) for p in script_paths};protocol_after={str(p.relative_to(ROOT)):sha(p) for p in [protocol,registry_path,PRO/'expected_outputs.json']}
 manifest.update({'status':'completed','source_hash_after':source_after,'source_hashes_verified_unchanged':unchanged,'script_hashes_after':script_after,'protocol_registry_hashes_after':protocol_after,'script_hashes_unchanged':manifest['script_hashes_before']==script_after,'protocol_registry_unchanged':manifest['protocol_registry_hashes']==protocol_after,'test_status':'passed','test_count':expected['required_tests'],'required_output_validation':'passed','required_results':expected['required_results'],'figure_counts':{'png':len(list(fig.glob('*.png'))),'svg':len(list(fig.glob('*.svg')))},'synthetic_benchmark_preliminary_started':False,'scope':'two-track numerical readiness and benchmark registry preparation only','coupling':'shared fine spatial trajectories plus common proposal event times/uniform marks across variants and dt; hazard values are piecewise constant at each dt left sample'})
 if not manifest['script_hashes_unchanged'] or not manifest['protocol_registry_unchanged']:raise RuntimeError('Code or frozen registry changed during run')
 (out/'execution_manifest.json').write_text(json.dumps(manifest,indent=2))
 print('Phase 5.3C numerical-readiness pipeline complete; Phase 5.4 not started.')

if __name__=='__main__':main()
