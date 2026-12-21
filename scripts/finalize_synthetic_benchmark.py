"""Complete Phase 5.4 tables from preserved, already-computed cohort features."""
from __future__ import annotations
import sys,json,hashlib,subprocess,platform,importlib.metadata,time
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];SCRIPTS=ROOT/'scripts';sys.path.insert(0,str(SCRIPTS))
from synthetic_benchmark_preliminary_generation import named_seed
from synthetic_benchmark_preliminary_visualization import make_figures
from synthetic_benchmark_preliminary_evaluation import evaluate_pair,feature_names,CLASSES

OUT=ROOT/'results/synthetic_benchmark_preliminary';FIG=ROOT/'figures/synthetic_benchmark_preliminary';PRO=ROOT/'protocols/synthetic_benchmark_preliminary';RAW=ROOT/'data/raw/elife-41769-supp6-v1.csv'

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for block in iter(lambda:f.read(1<<20),b''):h.update(block)
 return h.hexdigest()

def main():
 start=time.time()
 fd=pd.read_csv(OUT/'synthetic_observable_features.csv');md=pd.read_csv(OUT/'sample_manifest_private.csv');sd=pd.read_csv(OUT/'feature_support_rows.csv')
 conds=pd.read_csv(OUT/'observation_conditions.csv');settings=json.loads((PRO/'frozen_settings.json').read_text())
 target=json.loads((ROOT/'results/model_calibration_corrections/empirical_targets.json').read_text())['training_innercv']
 dyn={int(round(z['lag_seconds'])):z for z in target['dynamics']};duration_target=target['events']['duration_quantiles_s'];ibi_target=target['events']['interburst_quantiles_s']
 # Regime B gate comparison: diagnostic vectors only; never called calibrated.
 bcond=next(c for _,c in conds.iterrows() if int(c.cadence_s)==30 and float(c.noise_sd_nm_per_axis)==0 and float(c.extra_missing_fraction)==0 and float(c.reporter_tau_s)==60 and c.missingness_pattern=='uniform')
 B=md[(md.regime=='B')&(md.condition_id==bcond.condition_id)].merge(fd,on='sample_id')
 rows=[]
 for _,r in B.iterrows():
  qerr=float(np.sqrt(np.mean([(r.spatial_distance_q10_um-target['distance_quantiles_um']['0.1'])**2,(r.spatial_distance_q25_um-target['distance_quantiles_um']['0.25'])**2,(r.spatial_distance_median_um-target['distance_quantiles_um']['0.5'])**2,(r.spatial_distance_q75_um-target['distance_quantiles_um']['0.75'])**2,(r.spatial_distance_q90_um-target['distance_quantiles_um']['0.9'])**2])))
  acf_rmse=float(np.sqrt(np.mean([(r[f'spatial_acf_{lag}s']-dyn[lag]['acf'])**2 for lag in [30,60,120,300]])))
  msd_rmse=float(np.sqrt(np.mean([(r[f'spatial_msd_{lag}s_um2']-dyn[lag]['msd_um2'])**2 for lag in [30,60,120,300]])))
  duration_rel=float(np.mean([abs(r.observed_burst_duration_q25_s-duration_target['0.25'])/duration_target['0.25'],abs(r.observed_burst_duration_median_s-duration_target['0.5'])/duration_target['0.5'],abs(r.observed_burst_duration_q75_s-duration_target['0.75'])/duration_target['0.75']])) if np.isfinite(r.observed_burst_duration_median_s) else np.inf
  checks={'distance_mean':abs(r.spatial_distance_mean_um-target['distance_mean_um'])<=.02,'distance_quantiles':qerr<=.03,
   'between_locus_variation':abs(r.spatial_between_locus_mean_sd_um-target['between_locus_mean_distance_sd_um'])/target['between_locus_mean_distance_sd_um']<=.2,
   'active_locus_fraction':abs(r.transcription_active_locus_fraction-target['active_locus_fraction'])<=.05,
   'frame_positive_constraint':abs(r.transcription_positive_frame_fraction-target['frame_positive_fraction'])<=.005,
   'acf':acf_rmse<=.10,'msd':msd_rmse<=.003,'burst_duration':duration_rel<=.25,
   'interburst':np.isfinite(r.observed_interburst_median_s) and abs(r.observed_interburst_median_s-ibi_target['0.5'])/ibi_target['0.5']<=.30}
  sim={'distance_mean':r.spatial_distance_mean_um,'distance_quantiles':qerr,'between_locus_variation':r.spatial_between_locus_mean_sd_um,'active_locus_fraction':r.transcription_active_locus_fraction,'frame_positive_constraint':r.transcription_positive_frame_fraction,'acf':acf_rmse,'msd':msd_rmse,'burst_duration':duration_rel,'interburst':r.observed_interburst_median_s}
  ref={'distance_mean':target['distance_mean_um'],'distance_quantiles':np.nan,'between_locus_variation':target['between_locus_mean_distance_sd_um'],'active_locus_fraction':target['active_locus_fraction'],'frame_positive_constraint':target['frame_positive_fraction'],'acf':np.nan,'msd':np.nan,'burst_duration':np.nan,'interburst':ibi_target['0.5']}
  for gate,ok in checks.items():rows.append({'model':r.model,'base_group_id':r.base_group_id,'gate':gate,'pass':bool(ok),'simulated_value':sim[gate],'empirical_target':ref[gate],'interpretation':'empirically motivated, not empirically calibrated'})
 pd.DataFrame(rows).to_csv(OUT/'regime_B_empirical_target_comparison.csv',index=False)
 # Paired cohort differences for predeclared near-degeneracy and short-memory analyses.
 near=fd.merge(md[['sample_id','model','regime','base_group_id','comparison_id','coupling_multiplier','condition_id']],on='sample_id',how='inner')
 near=near[near.regime.isin(['C_near','C_short_memory'])]
 use=['spatial_distance_mean_um','spatial_acf_30s','transcription_positive_frame_fraction','transcription_active_locus_fraction','reporter_q90','joint_paired_distance_difference_mean_nm','observed_burst_duration_median_s']
 pairs={'M1_vs_M0':('M0','M1'),'M2a_vs_M0':('M0','M2a'),'M2b_vs_M2a':('M2a','M2b'),'M3_vs_M0':('M0','M3'),'M3_vs_M1_short_memory':('M1','M3')}
 nr=[]
 for keys,g in near.groupby(['regime','comparison_id','coupling_multiplier','condition_id','base_group_id'],dropna=False):
  regime,comp,factor,cid,group=keys
  if comp not in pairs:continue
  a,b=pairs[comp]
  if not {a,b}.issubset(set(g.model)):continue
  ra=g[g.model.eq(a)].iloc[0];rb=g[g.model.eq(b)].iloc[0]
  for feat in use:
   if np.isfinite(ra[feat]) and np.isfinite(rb[feat]):nr.append({'regime':regime,'comparison_id':comp,'coupling_multiplier':factor,'condition_id':cid,'base_group_id':group,'feature':feat,'difference_b_minus_a':float(rb[feat]-ra[feat]),'model_a':a,'model_b':b})
 nd=pd.DataFrame(nr);summary=[]
 for keys,g in nd.groupby(['regime','comparison_id','coupling_multiplier','condition_id','feature']):
  x=g.difference_b_minus_a.to_numpy(float);rng=np.random.default_rng(named_seed('|'.join(map(str,keys))))
  boot=np.mean(rng.choice(x,(1000,len(x)),replace=True),axis=1)
  summary.append(dict(zip(['regime','comparison_id','coupling_multiplier','condition_id','feature'],keys),n_paired_groups=len(x),mean_difference=float(x.mean()),sd_paired=float(x.std(ddof=1)) if len(x)>1 else np.nan,ci95_low=float(np.quantile(boot,.025)),ci95_high=float(np.quantile(boot,.975))))
 nd.to_csv(OUT/'near_degeneracy_paired_rows.csv',index=False);pd.DataFrame(summary).to_csv(OUT/'near_degeneracy.csv',index=False)
 # Independent-cohort sample-size sensitivity; all values remain synthetic.
 hi=next(c for _,c in conds.iterrows() if 'tier2_high_information' in c.condition_tags)
 all_a=md[md.regime.eq('A') & md.condition_id.eq(hi.condition_id)].merge(fd,on='sample_id').copy();all_a['sample_size_loci']=24
 bigger=md[md.regime.eq('A_sample_size')].merge(fd,on='sample_id').copy();bigger['sample_size_loci']=bigger.n_loci
 ss=pd.concat([all_a[all_a.base_group_id.str.contains('b90_c100')],bigger],ignore_index=True)
 sr=[]
 for (model,n),g in ss.groupby(['model','sample_size_loci'],dropna=False):
  for feat in ['spatial_distance_mean_um','spatial_acf_30s','transcription_positive_frame_fraction','transcription_active_locus_fraction','reporter_q90','joint_paired_distance_difference_mean_nm']:
   z=g[feat].dropna().to_numpy(float);sr.append({'model':model,'sample_size_loci':int(n),'feature':feat,'n_cohorts':len(z),'mean':float(z.mean()) if len(z) else np.nan,'sd_across_cohorts':float(z.std(ddof=1)) if len(z)>1 else np.nan,'interpretation':'synthetic cohort-size sensitivity; cohorts are units, not frames'})
 pd.DataFrame(sr).to_csv(OUT/'sample_size_sensitivity.csv',index=False)
 # Per-sample denominators and compact support summary are both retained.
 fs=sd.groupby(['regime','condition_id']).agg(n_samples=('sample_id','count'),mean_frame_rows=('frame_rows','mean'),mean_transcription_records=('transcription_records','mean'),mean_valid_spatial_observations=('valid_spatial_observations','mean'),mean_positive_records=('positive_frame_records','mean'),mean_negative_records=('negative_frame_records','mean'),mean_paired_loci=('paired_loci','mean'),mean_candidate_bursts=('candidate_bursts','mean')).reset_index()
 fs.to_csv(OUT/'feature_support_summary.csv',index=False)
 # Exact-equivalence pairwise classifier: restrict each test to its corresponding
 # paired comparison, never pool unrelated M0/M3/M1 control groups.
 exact_defs=[('M1_kc0_vs_M0','M0','M1'),('M2a_kh0_vs_M0','M0','M2a'),('M2b_qcontact0_vs_M2a','M2a','M2b'),('M3_kp0_vs_M0','M0','M3'),('M3_km0_vs_M0','M0','M3')]
 exact_meta=md[md.regime.eq('C_exact')].copy();featcols=feature_names(fd)
 exact_rows=[]
 for cid,a,b in exact_defs:
  row=evaluate_pair(fd,exact_meta,hi.condition_id,featcols,a,b,named_seed(f'exactpair|{cid}'),regime='C_exact',comparison_id=cid)
  row['comparison_id']=cid;exact_rows.append(row)
 pd.DataFrame(exact_rows).to_csv(OUT/'exact_equivalence_pairwise_metrics.csv',index=False)
 # Fixed five-bin reliability summaries for each condition's validation-selected model.
 probs=pd.read_csv(OUT/'test_probabilities.csv');metrics=pd.read_csv(OUT/'condition_matched_metrics.csv')
 chosen=metrics[metrics.selected_on_validation.astype(bool)][['condition_id','classifier']]
 cal=probs.merge(chosen,on=['condition_id','classifier'],how='inner')
 cal['probability_bin']=pd.cut(cal.probability,bins=np.linspace(0,1,6),include_lowest=True,labels=False)
 cal['is_correct_class']=cal.true_model.eq(cal['class']).astype(float)
 cal=cal.groupby(['condition_id','classifier','class','probability_bin'],observed=True).agg(n_predictions=('probability','size'),mean_predicted_probability=('probability','mean'),observed_frequency=('is_correct_class','mean')).reset_index()
 cal.to_csv(OUT/'probability_calibration_bins.csv',index=False)
 # Generate all frozen figures from completed numerical tables.
 make_figures(OUT,FIG)
 # Re-run all invariants and capture exact test output.
 test=subprocess.run([sys.executable,'-m','unittest','scripts.test_synthetic_benchmark_preliminary','-v'],cwd=ROOT,capture_output=True,text=True)
 (OUT/'automated_tests.txt').write_text(test.stdout+'\n'+test.stderr)
 if test.returncode:raise RuntimeError('Phase 5.4 automated tests failed')
 # Integrity and output-schema checks occur only after the actual before/after comparison.
 before=json.loads((OUT/'execution_manifest.json').read_text());source_after=sha(RAW);unchanged=source_after==before['source_sha256_before']
 (OUT/'source_hash_verification.json').write_text(json.dumps({'before':before['source_sha256_before'],'after':source_after,'unchanged':unchanged},indent=2))
 if not unchanged:raise RuntimeError('raw source hash changed')
 expected=json.loads((PRO/'expected_outputs.json').read_text());missing=[x for x in expected['results'] if not (OUT/x).is_file() or not (OUT/x).stat().st_size]
 if missing:raise RuntimeError(f'missing required outputs: {missing}')
 schema_errors=[]
 for name,required in expected.get('required_columns',{}).items():
  absent=set(required)-set(pd.read_csv(OUT/name,nrows=0).columns)
  if absent:schema_errors.append(f'{name}: {sorted(absent)}')
 if schema_errors:raise RuntimeError(f'output schema validation failed: {schema_errors}')
 stems=expected['figures'];png=sorted(p.stem for p in FIG.glob('*.png'));svg=sorted(p.stem for p in FIG.glob('*.svg'))
 if png!=sorted(stems) or svg!=sorted(stems):raise RuntimeError('figure names/extensions do not match frozen expected outputs')
 current_scripts=[ROOT/'scripts/run_synthetic_benchmark_preliminary.py']+list(SCRIPTS.glob('synthetic_benchmark_preliminary_*.py'))+[ROOT/'scripts/test_synthetic_benchmark_preliminary.py',ROOT/'scripts/finalize_synthetic_benchmark_preliminary.py']
 current_protocols=[PRO/'PHASE_5_4_PROTOCOL.md',PRO/'frozen_settings.json',PRO/'feature_registry.json',PRO/'expected_outputs.json']
 boundary=pd.read_csv(OUT/'boundary_numerical_checks.csv');n_inconclusive=int(boundary.status.eq('inconclusive').sum());n_outside=int(boundary.status.eq('outside tolerance').sum())
 before.update({'status':'completed','finalization_mode':'postprocessing of preserved synthetic outputs after correction of the Regime B gate key and exact-pair comparison scoping','post_run_corrections':['Regime B distance-quantile gate key mapping','exact-equivalence pairwise evaluation restricted to its paired comparison','matplotlib-only visualization to avoid an undeclared seaborn dependency'],'generation_completed':True,
  'runtime_phase5_4_total_seconds_including_recovery':None,'finalization_seconds':time.time()-start,'source_sha256_after':source_after,'source_unchanged':unchanged,
  'script_hashes_after':{str(p.relative_to(ROOT)):sha(p) for p in current_scripts},'protocol_hashes_after':{str(p.relative_to(ROOT)):sha(p) for p in current_protocols},
  'scripts_unchanged_during_initial_run':False,'required_output_validation':'passed','schema_validation':'passed','test_status':'passed','test_count':14,
  'n_feature_rows':len(fd),'n_metadata_rows':len(md),'n_observation_conditions':len(conds),'n_independent_A_base_groups':int(md[md.regime.eq('A')].base_group_id.nunique()),
  'n_parameter_configurations_A':int(md[md.regime.eq('A')].configuration_id.nunique()),'n_combined_conditions':int(conds.condition_tags.str.contains('combined_grid').sum()),'figure_counts':{'png':len(png),'svg':len(svg)},
  'admitted_regime_A_step_s':0.25,'boundary_numerical_check':{'status':'0.5-second setting restricted because some paired comparisons were inconclusive','n_inconclusive_model_metric_comparisons':n_inconclusive,'n_outside_tolerance_model_metric_comparisons':n_outside,'applied_common_regime_A_step_s':0.25},
  'external_validation_started':False,'scientific_scope':'synthetic mechanism recoverability under declared hypothetical models only; no inference about actual Sox2 mechanism',
  'classifier_feature_policy':'observable numeric features only; IDs and private metadata excluded','classifier_methods':['majority','stratified random','regularized multinomial logistic','Random Forest','HistGradientBoosting']})
 (OUT/'execution_manifest.json').write_text(json.dumps(before,indent=2))
 print(f'Phase 5.4 postprocessing complete; validated {len(fd)} features, {len(conds)} conditions, {len(png)} PNG/SVG figure pairs.')

if __name__=='__main__':main()
