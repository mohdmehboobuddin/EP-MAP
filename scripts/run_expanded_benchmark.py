"""Phase 5.4B orchestration: clean reproduction, expanded cohorts, and sensitivity."""
from __future__ import annotations
import argparse,json,hashlib,platform,importlib.metadata,subprocess,sys,time
import re
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import f1_score
ROOT=Path(__file__).resolve().parents[1];SCRIPTS=ROOT/'scripts';sys.path.insert(0,str(SCRIPTS))
from synthetic_benchmark_preliminary_generation import named_seed,params_from_registry
from synthetic_benchmark_preliminary_observation import apply_observation
from synthetic_benchmark_preliminary_features import feature_columns,extract_features
from synthetic_benchmark_preliminary_evaluation import CLASSES,evaluate_condition,evaluate_pair,audit_splits,_pipe,_bootstrap_ci,_fit_validate
from expanded_synthetic_benchmark_analysis import (expanded_conditions,generate_expanded,simulate_group,extract_rows,activity_pilot,activity_overlap,
 choose_activity_candidate,paired_differences,hierarchical_bootstrap,group_bootstrap,evaluate_pair_hierarchical)

PRO=ROOT/'protocols/expanded_synthetic_benchmark';BASE_RESULTS=ROOT/'results/expanded_synthetic_benchmark';BASE_FIG=ROOT/'figures/expanded_synthetic_benchmark';RAW=ROOT/'data/raw/elife-41769-supp6-v1.csv';MASTER=41769
EXPECTED=json.loads((PRO/'expected_outputs.json').read_text())
COMPARE_FILES=['synthetic_observable_features.csv','sample_manifest_private.csv','split_assignments.csv','condition_matched_metrics.csv','degradation_transfer_metrics.csv','pairwise_metrics.csv','modality_ablation.csv','activity_diagnostic.csv','activity_matched_metrics.csv','exact_equivalence_audit.csv','exact_equivalence_pairwise_metrics.csv','near_degeneracy.csv','label_permutation_control.csv','sample_size_sensitivity.csv','probability_calibration_bins.csv','regime_B_empirical_target_comparison.csv']

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for block in iter(lambda:f.read(1<<20),b''):h.update(block)
 return h.hexdigest()

def compare_csv(a,b,tol=1e-12):
 x=pd.read_csv(a);y=pd.read_csv(b)
 if list(x.columns)!=list(y.columns) or len(x)!=len(y):return {'same':False,'reason':'columns or row count differ','rows_a':len(x),'rows_b':len(y)}
 # Sort by stable identifiers so semantically deterministic outputs are compared independent of row order.
 keys=[k for k in ['sample_id','test_sample_id','condition_id','classifier','comparison_id','comparison','model','gate','feature','permutation','configuration_id','true_model','predicted_model','class','probability_bin'] if k in x.columns and k in y.columns]
 if keys:x=x.sort_values(keys,kind='mergesort').reset_index(drop=True);y=y.sort_values(keys,kind='mergesort').reset_index(drop=True)
 wording_differences=[]
 for col in x.columns:
  if pd.api.types.is_numeric_dtype(x[col]) and pd.api.types.is_numeric_dtype(y[col]):
   if not np.allclose(x[col].to_numpy(float),y[col].to_numpy(float),rtol=0,atol=tol,equal_nan=True):return {'same':False,'same_numerical_and_identifier_values':False,'reason':f'numeric mismatch: {col}','rows_a':len(x),'rows_b':len(y)}
  elif not x[col].fillna('<NA>').astype(str).equals(y[col].fillna('<NA>').astype(str)):
   if col=='interpretation':wording_differences.append(col)
   else:return {'same':False,'same_numerical_and_identifier_values':False,'reason':f'value mismatch: {col}','rows_a':len(x),'rows_b':len(y)}
 return {'same':not wording_differences,'same_numerical_and_identifier_values':True,
  'reason':('only documented interpretation wording differs' if wording_differences else 'all fields match within stated tolerance'),
  'wording_only_columns':';'.join(wording_differences),'rows_a':len(x),'rows_b':len(y)}

def clean_reproduction():
 rdir=BASE_RESULTS/'clean_reproduction'/'results';fdir=BASE_FIG/'clean_reproduction'/'figures'
 rdir.mkdir(parents=True,exist_ok=True);fdir.mkdir(parents=True,exist_ok=True)
 if any(rdir.iterdir()) or any(fdir.iterdir()):raise RuntimeError('clean reproduction output folders must be empty')
 before=sha(RAW);cmd=[sys.executable,'-u',str(SCRIPTS/'run_synthetic_benchmark_preliminary.py'),'--results-dir',str(rdir),'--figures-dir',str(fdir)]
 logdir=BASE_RESULTS/'clean_reproduction';logdir.mkdir(parents=True,exist_ok=True)
 with open(logdir/'stdout.log','w',encoding='utf-8') as stdout_log,open(logdir/'stderr.log','w',encoding='utf-8') as stderr_log:
  run=subprocess.run(cmd,cwd=ROOT,text=True,stdout=stdout_log,stderr=stderr_log)
 if run.returncode:raise RuntimeError(f'corrected Phase 5.4 runner failed; see clean_reproduction logs (code {run.returncode})')
 after=sha(RAW);exp=json.loads((ROOT/'protocols/synthetic_benchmark/expected_outputs.json').read_text())
 missing=[x for x in exp['results'] if not (rdir/x).is_file() or not (rdir/x).stat().st_size]
 figs_ok=all((fdir/f'{stem}.{ext}').is_file() for stem in exp['figures'] for ext in exp['extensions'])
 if missing or not figs_ok:raise RuntimeError(f'clean run output validation failed; missing={missing}, figures_ok={figs_ok}')
 diffs=[]
 for fn in COMPARE_FILES:
  old=ROOT/'results/synthetic_benchmark_preliminary'/fn;new=rdir/fn
  diffs.append({'filename':fn,**(compare_csv(old,new) if old.is_file() and new.is_file() else {'same':False,'reason':'comparison file absent','rows_a':None,'rows_b':None})})
 pd.DataFrame(diffs).to_csv(BASE_RESULTS/'clean_reproduction_comparison.csv',index=False)
 split=json.loads((rdir/'split_leakage_audit.json').read_text());exact=pd.read_csv(rdir/'exact_equivalence_audit.csv');exact_pair=pd.read_csv(rdir/'exact_equivalence_pairwise_metrics.csv')
 rec={'command':cmd,'return_code':run.returncode,'source_sha256_before':before,'source_sha256_after':after,'source_unchanged':before==after,
  'all_expected_results_present':not missing,'all_expected_figures_present':bool(figs_ok),'n_results':len(exp['results']),'n_png':len(list(fdir.glob('*.png'))),'n_svg':len(list(fdir.glob('*.svg'))),
  'split_audit_passed':bool(split.get('passed')),'exact_comparison_scope_ids':sorted(exact_pair.comparison_id.astype(str).tolist()) if 'comparison_id' in exact_pair else [],
  'all_exact_observable_matches':bool(exact.exact_observable_match.all()),'comparison_files':diffs,'all_deterministic_comparisons_match':bool(all(z['same'] for z in diffs)),
  'test_status':json.loads((rdir/'execution_manifest.json').read_text()).get('test_status'),'test_count':json.loads((rdir/'execution_manifest.json').read_text()).get('test_count'),
  'protocol_hashes':json.loads((rdir/'execution_manifest.json').read_text()).get('protocol_hashes_after'),'script_hashes':json.loads((rdir/'execution_manifest.json').read_text()).get('script_hashes_after')}
 (BASE_RESULTS/'clean_reproduction'/'clean_reproduction_manifest.json').write_text(json.dumps(rec,indent=2))
 print('Clean Phase 5.4 reproduction complete; deterministic comparison match:',rec['all_deterministic_comparisons_match'])
 return rec

def assign_expanded_splits(md):
 cfg=md.drop_duplicates('configuration_id')[['configuration_id','coupling_scale']]
 for _,r in cfg.iterrows():
  c=float(r.coupling_scale)
  split='train' if c<=1.0 else ('validation' if abs(c-1.05)<1e-9 else 'test')
  md.loc[md.configuration_id.eq(r.configuration_id),'split']=split
 return md

def evaluate_expanded(fd,md,conds,settings,out):
 cols=feature_columns(fd);metr=[];cms=[];probs=[];selected={};hi=next(c for c in conds if c['cadence_s']==1 and c['noise_sd_nm_per_axis']==0 and c['extra_missing_fraction']==0 and c['reporter_tau_s']==60)
 for i,c in enumerate(conds):
  m,cm,p,s=evaluate_condition(fd,md,c['condition_id'],cols,named_seed(f'phase54b-classifier|{c["condition_id"]}'),bootstrap_n=2000)
  selected[c['condition_id']]=s;metr.append(m.assign(cadence_s=c['cadence_s'],noise_sd_nm_per_axis=c['noise_sd_nm_per_axis'],extra_missing_fraction=c['extra_missing_fraction'],reporter_tau_s=c['reporter_tau_s'],condition_tags=c['condition_tags']))
  cms.append(cm);probs.append(p)
  if (i+1)%4==0:print(f'Expanded condition evaluations {i+1}/{len(conds)}')
 metrics=pd.concat(metr,ignore_index=True);conf=pd.concat(cms,ignore_index=True);pr=pd.concat(probs,ignore_index=True)
 metrics.to_csv(out/'expanded_condition_matched_metrics.csv',index=False);conf.to_csv(out/'expanded_confusion_matrices.csv',index=False);pr.to_csv(out/'expanded_test_predictions.csv',index=False)
 # Per-condition probability bins for validation-selected classifiers.
 chosen=metrics[metrics.selected_on_validation.astype(bool)][['condition_id','classifier']]
 cal=pr.merge(chosen,on=['condition_id','classifier']);cal['probability_bin']=pd.cut(cal.probability,np.linspace(0,1,6),include_lowest=True,labels=False);cal['is_correct_class']=cal.true_model.eq(cal['class']).astype(float)
 cal.groupby(['condition_id','classifier','class','probability_bin'],observed=True).agg(n=('probability','size'),mean_probability=('probability','mean'),observed_frequency=('is_correct_class','mean')).reset_index().to_csv(out/'expanded_probability_calibration_bins.csv',index=False)
 # Primary paired degradation contrasts use each condition's validation-selected model and same test cohorts.
 degr,predmap=paired_differences(metrics,pr,md,conds,MASTER);degr.to_csv(out/'paired_degradation_differences.csv',index=False)
 # Pairwise mechanism comparisons on shared test groups at high information and selected degradation settings.
 pairs=[('M1','M3'),('M2b','M3'),('M2a','M2b')];chosen_conds=[hi]
 for cond in conds:
  if cond['cadence_s'] in [30,120,300] and cond['noise_sd_nm_per_axis']==0 and cond['extra_missing_fraction']==0 and cond['reporter_tau_s']==60:chosen_conds.append(cond)
  if cond['cadence_s']==1 and cond['noise_sd_nm_per_axis']==0 and cond['extra_missing_fraction']==0 and cond['reporter_tau_s'] in [120,180]:chosen_conds.append(cond)
 pair_rows=[]
 for c in chosen_conds:
  for a,b in pairs:
   z=evaluate_pair_hierarchical(fd,md,c['condition_id'],cols,a,b,seed=named_seed(f'expanded-pair|{c["condition_id"]}|{a}|{b}'));z.update({'model_a':a,'model_b':b,'cadence_s':c['cadence_s'],'noise_sd_nm_per_axis':c['noise_sd_nm_per_axis'],'missing_fraction':c['extra_missing_fraction'],'reporter_tau_s':c['reporter_tau_s']});pair_rows.append(z)
 pd.DataFrame(pair_rows).to_csv(out/'expanded_pairwise_metrics.csv',index=False)
 # Modality ablation; same validation/test groups. Difference estimates use paired cohort-level correctness.
 subset_map={'spatial_only':[x for x in cols if x.startswith('spatial_')],
  'activity_only':[x for x in cols if x in {'transcription_positive_frame_fraction','transcription_active_locus_fraction','observed_burst_count_per_locus','reporter_mean','reporter_q90'}],
  'transcription_no_direct_activity':[x for x in cols if x.startswith(('transcription_','reporter_','observed_')) and x not in {'transcription_positive_frame_fraction','transcription_active_locus_fraction','observed_burst_count_per_locus','reporter_mean','reporter_q90'}],
  'joint':[x for x in cols if not x.startswith('oracle_')],
  'activity_summary_excluded':[x for x in cols if x not in {'transcription_positive_frame_fraction','transcription_active_locus_fraction','observed_burst_count_per_locus','reporter_mean','reporter_q90'}],
  'joint_temporal':[x for x in cols if x.startswith(('spatial_acf_','spatial_msd_','reporter_acf_','joint_'))]}
 high=hi['condition_id'];ab=[];abpred={}
 for name,sub in subset_map.items():
  m,cm,p,s=evaluate_condition(fd,md,high,sub,named_seed(f'expanded-modality|{name}'),bootstrap_n=2000);m['modality_set']=name;m['selected_on_validation']=m.classifier.eq(s['primary_classifier']);ab.append(m)
  pick=s['primary_classifier'];abpred[name]=_pred_group_frame(p,md,high,pick)
 pd.concat(ab,ignore_index=True).to_csv(out/'expanded_modality_metrics.csv',index=False)
 pairs_mod=[('joint','transcription_no_direct_activity'),('joint','spatial_only'),('joint_temporal','joint')];moddiff=[]
 base=abpred['joint']
 for a,b in pairs_mod:
  qa=abpred[a].groupby('base_group_id').correct.mean();qb=abpred[b].groupby('base_group_id').correct.mean();d=(qa-qb).dropna();cfg=md.drop_duplicates('base_group_id').set_index('base_group_id').configuration_id.reindex(d.index).astype(str).to_numpy()
  g=group_bootstrap(d.to_numpy(),named_seed(f'modality-pair|{a}|{b}'));h=hierarchical_bootstrap(d.to_numpy(),cfg,named_seed(f'modality-hier|{a}|{b}'))
  moddiff.append({'contrast':f'{a} minus {b}','mean_paired_difference_balanced_accuracy':g[0],'group_ci_low':g[1],'group_ci_high':g[2],'hierarchical_ci_low':h['ci_low'],'hierarchical_ci_high':h['ci_high'],'n_groups':h['n_groups'],'n_configurations':h['n_configurations']})
 pd.DataFrame(moddiff).to_csv(out/'paired_modality_differences.csv',index=False)
 # Training-only linear residualization against direct marginal activity summaries.
 activity_cols=['transcription_positive_frame_fraction','transcription_active_locus_fraction'];drop_cols=set(activity_cols+['observed_burst_count_per_locus','reporter_mean','reporter_q90'])
 sub=[x for x in cols if x not in drop_cols];d=md[(md.regime=='A')&(md.condition_id==high)].reset_index(drop=True);x=fd.set_index('sample_id').loc[d.sample_id,sub].replace([np.inf,-np.inf],np.nan);act=fd.set_index('sample_id').loc[d.sample_id,activity_cols].to_numpy(float);tr=d.split.eq('train').to_numpy()
 xr=np.full(x.shape,np.nan,float)
 for j,col in enumerate(sub):
  y=x[col].to_numpy(float);ok=tr&np.isfinite(y)&np.isfinite(act).all(axis=1)
  if ok.sum()<3:continue
  lm=LinearRegression().fit(act[ok],y[ok]);valid=np.isfinite(y)&np.isfinite(act).all(axis=1);xr[valid,j]=y[valid]-lm.predict(act[valid])
 rfd=pd.DataFrame(xr,columns=sub);rfd.insert(0,'sample_id',d.sample_id.to_numpy());rm,_,_,rsel=evaluate_condition(rfd,d,high,sub,named_seed('expanded-activity-residualized'),bootstrap_n=2000)
 rm['analysis']='training-only linear residualization of non-direct-activity features';rm['selected_primary']=rm.classifier.eq(rsel['primary_classifier']);rm.to_csv(out/'residualized_activity_metrics.csv',index=False)
 return metrics,conf,pr,selected,cols,hi

def _pred_group_frame(probs,meta,condition,classifier):
 q=probs[(probs.condition_id==condition)&(probs.classifier==classifier)]
 piv=q.pivot(index='test_sample_id',columns='class',values='probability').reindex(columns=CLASSES)
 pred=piv.idxmax(axis=1).rename('predicted_model').reset_index().rename(columns={'test_sample_id':'sample_id'})
 truth=q.drop_duplicates('test_sample_id')[['test_sample_id','true_model']].rename(columns={'test_sample_id':'sample_id'})
 z=pred.merge(truth,on='sample_id').merge(meta[['sample_id','base_group_id','configuration_id','model']],on='sample_id');z['correct']=(z.predicted_model==z.true_model).astype(float);return z

def matched_activity(registry,settings,pilot,decision,conds,out):
 pilot.to_csv(out/'activity_matching_pilot.csv',index=False);(out/'activity_matching_decision.json').write_text(json.dumps(decision,indent=2));pilot_diag=activity_overlap(pilot);pilot_diag['stage']='design_pilot'
 selected=decision.get('five_family_candidate');pair_dec=decision.get('pairwise_candidates',{})
 if selected:
  designs=[('five_family',selected,CLASSES)]
 else:
  designs=[]
  for pair,cid in pair_dec.items():
   if cid:designs.append((pair,cid,pair.split('_vs_')))
 rows=[];meta=[];supports=[];eval_rows=[];all_features=[];all_meta=[]
 high=next(c for c in conds if c['cadence_s']==1 and c['noise_sd_nm_per_axis']==0 and c['extra_missing_fraction']==0 and c['reporter_tau_s']==60)
 for design_id,cid,models in designs:
  cand=next(z for z in settings['activity_matching']['candidates'] if z['id']==cid);rates={k:cand[k] for k in ['k0_per_s','koff_per_s','lambda_init_per_s']}
  order=np.random.default_rng(named_seed(f'matched-split|{design_id}')).permutation(50);splits={int(i):('train' if rank<30 else ('validation' if rank<40 else 'test')) for rank,i in enumerate(order)}
  for rep in range(50):
   group=f'MATCH_{design_id}_{cid}_r{rep:02d}';bases,_=simulate_group(registry,group,models=models,n_loci=24,coupling=float(cand['coupling_scale']),basal=1.,dt=.25,burn=600.,window=1800.,sigma=.2,shared_rates=rates)
   cfg={'configuration_id':cid,'coupling_scale':float(cand['coupling_scale']),'basal_scale':1.,'activity_candidate':cid,'comparison_id':design_id}
   extract_rows(bases,[high],group,meta,rows,supports,cfg,splits[rep],regime='A')
  print(f'Matched activity generation complete: {design_id} / {cid} / {len(models)} families')
  if len(models)==5:
   fd=pd.DataFrame(rows);md=pd.DataFrame(meta);cols=feature_columns(fd);m,cm,pr,sel=evaluate_condition(fd,md,high['condition_id'],cols,named_seed(f'matched-classifier|{cid}'),bootstrap_n=2000);m['design_id']=design_id;m['selected_primary']=m.classifier.eq(sel['primary_classifier']);eval_rows.extend(m.to_dict('records'))
   all_features.append(fd);all_meta.append(md)
  else:
   fd=pd.DataFrame(rows);md=pd.DataFrame(meta);cols=feature_columns(fd);a,b=models
   z=evaluate_pair_hierarchical(fd,md,high['condition_id'],cols,a,b,comparison_id=design_id,seed=named_seed(f'matched-pair|{design_id}'));z.update({'design_id':design_id,'candidate_id':cid,'interpretation':'matched activity; fixed parameter setting; no parameter generalization'});eval_rows.append(z)
   all_features.append(fd);all_meta.append(md)
 if eval_rows:pd.DataFrame(eval_rows).to_csv(out/'activity_matched_pairwise_metrics.csv',index=False)
 else:pd.DataFrame([{'status':'no five-family or pairwise design met the frozen activity-matching criteria'}]).to_csv(out/'activity_matched_pairwise_metrics.csv',index=False)
 if all_features:
  mfd=pd.concat(all_features,ignore_index=True);mmd=pd.concat(all_meta,ignore_index=True);mfd.to_csv(out/'activity_matched_test_features.csv',index=False);mmd.to_csv(out/'activity_matched_test_manifest_private.csv',index=False)
  held=mfd.merge(mmd[['sample_id','model','base_group_id','split','activity_candidate','comparison_id']],on='sample_id');held=held[held.split.eq('test')];test_rows=[]
  for (design,candidate,var),g in held.melt(id_vars=['model','base_group_id','activity_candidate','comparison_id'],value_vars=['transcription_positive_frame_fraction','transcription_active_locus_fraction'],var_name='activity_variable',value_name='activity_value').groupby(['comparison_id','activity_candidate','activity_variable']):
   by={model:z.activity_value.to_numpy(float) for model,z in g.groupby('model')};lo=max(float(np.nanmin(v)) for v in by.values());hi=float(min(np.nanmax(v) for v in by.values()));bins=np.linspace(0,1,21);hist={m:np.histogram(v,bins=bins)[0]/max(len(v),1) for m,v in by.items()};js=[]
   names=list(by)
   for i,ma in enumerate(names):
    for mb in names[i+1:]:
     x=hist[ma];y=hist[mb];mid=(x+y)/2
     def kl(u,v):
      mask=u>0;return float(np.sum(u[mask]*np.log2(u[mask]/v[mask])))
     js.append(.5*kl(x,mid)+.5*kl(y,mid))
   test_rows.append({'candidate_id':candidate,'design_id':design,'activity_variable':var,'stage':'heldout_test','common_empirical_range_low':lo,'common_empirical_range_high':hi,'has_range_overlap':bool(hi>=lo),'mean_pairwise_js_divergence_bits':float(np.mean(js)) if js else np.nan,'n_test_groups_per_family':int(g.base_group_id.nunique())})
  pd.concat([pilot_diag,pd.DataFrame(test_rows)],ignore_index=True).to_csv(out/'activity_overlap_diagnostics.csv',index=False)
 else:
  pilot_diag.to_csv(out/'activity_overlap_diagnostics.csv',index=False)
  pd.DataFrame(columns=['sample_id']+[]).to_csv(out/'activity_matched_test_features.csv',index=False);pd.DataFrame(columns=['sample_id','model','split']).to_csv(out/'activity_matched_test_manifest_private.csv',index=False)
 return pd.DataFrame(eval_rows)

def exact_controls(registry,high,out):
 # Additional independent paired groups under exact equations; each comparison has its own split.
 pairs=[];features=[];meta=[];audit=[]
 p={m:params_from_registry(m,registry,1.,.9) for m in CLASSES}
 defs=[]
 q={m:dict(z) for m,z in p.items()};q['M1']['kc_per_s']=0.;defs.append(('M1_kc0_vs_M0','M0','M1',q['M0'],q['M1']))
 q={m:dict(z) for m,z in p.items()};q['M2a']['kh_per_s']=0.;defs.append(('M2a_kh0_vs_M0','M0','M2a',q['M0'],q['M2a']))
 q={m:dict(z) for m,z in p.items()};q['M2b']['q_contact_per_s']=0.;defs.append(('M2b_qcontact0_vs_M2a','M2a','M2b',q['M2a'],q['M2b']))
 q={m:dict(z) for m,z in p.items()};q['M3']['kp_per_s']=0.;defs.append(('M3_kp0_vs_M0','M0','M3',q['M0'],q['M3']))
 q={m:dict(z) for m,z in p.items()};q['M3']['km_per_s']=0.;defs.append(('M3_km0_vs_M0','M0','M3',q['M0'],q['M3']))
 for comparison,a,b,pa,pb in defs:
  for rep in range(30):
   group=f'EXACTB_{comparison}_r{rep:02d}'
   # Generate exact paired paths and streams from the frozen model-limit parameters.
   from synthetic_benchmark_preliminary_generation import named_seed as _ns
   rng=np.random.default_rng(_ns(f'{group}|shared_random_stream'));mult=np.exp(rng.normal(-.5*.2**2,.2,24))
   for z in [pa,pb]:z['_locus_multipliers']=mult
   from synthetic_benchmark_preliminary_generation import shared_spatial_path,common_streams,simulate_observable
   x,_=shared_spatial_path(24,pa,registry,rng,.25,600.,1800.);streams=common_streams(24,2400.,{a:pa,b:pb},rng,mult)
   bases={m:simulate_observable(m,z,x,streams,.25,.25,600.,1800.,threshold=.5) for m,z in [(a,pa),(b,pb)]}
   diff=[]
   for model,base in bases.items():
    obs=apply_observation(base,high,group,41769);f,_=extract_features(obs,1.);sid=hashlib.sha256(f'41769|EXACTB|{group}|{model}|{high["condition_id"]}'.encode()).hexdigest()[:24];features.append({'sample_id':sid,**f})
    rep_split='train' if rep<18 else ('validation' if rep<24 else 'test')
    meta.append({'sample_id':sid,'model':model,'regime':'C_exact','base_group_id':group,'configuration_id':comparison,'comparison_id':comparison,'condition_id':high['condition_id'],'split':rep_split})
   ra,rb=[z for z in features[-2:]];cols=[k for k in ra if k!='sample_id' and k in rb and isinstance(ra[k],(int,float,np.number)) and np.isfinite(ra[k]) and np.isfinite(rb[k])]
   audit.append({'comparison_id':comparison,'base_group_id':group,'max_abs_feature_difference':max([abs(float(ra[k])-float(rb[k])) for k in cols],default=np.nan),'n_compared_features':len(cols),'exact_observable_match':bool(cols and max(abs(float(ra[k])-float(rb[k])) for k in cols)<=1e-12)})
  print(f'Expanded exact limit generated: {comparison}')
 fd=pd.DataFrame(features);md=pd.DataFrame(meta);cols=feature_columns(fd);result=[]
 for comparison,a,b,_,_ in defs:
  z=evaluate_pair_hierarchical(fd,md,high['condition_id'],cols,a,b,comparison_id=comparison,seed=named_seed(f'exactb-pair|{comparison}'));z['comparison_id']=comparison;result.append(z)
 pd.DataFrame(audit).to_csv(out/'expanded_exact_equivalence_audit.csv',index=False);pd.DataFrame(result).to_csv(out/'expanded_exact_equivalence_pairwise_metrics.csv',index=False)

def label_permutation(fd,md,high,cols,out):
 d=md[(md.regime=='A')&(md.condition_id==high['condition_id'])].reset_index(drop=True);X=fd.set_index('sample_id').loc[d.sample_id,cols].replace([np.inf,-np.inf],np.nan)
 tr=d.split.eq('train').to_numpy();te=d.split.eq('test').to_numpy();groups=d.base_group_id.to_numpy();rng=np.random.default_rng(named_seed('expanded-label-permutation'));rows=[]
 for i in range(100):
  y=d.model.to_numpy().copy()
  for group in np.unique(groups):
   ix=np.flatnonzero(groups==group);y[ix]=rng.permutation(y[ix])
  model=_pipe('logistic',{'C':1.});model.fit(X.loc[tr],y[tr]);pred=model.predict(X.loc[te]);rows.append({'permutation':i,'balanced_accuracy':float(__import__('sklearn.metrics').metrics.balanced_accuracy_score(y[te],pred)),'chance_baseline':.2,'n_test_groups':int(d.loc[te,'base_group_id'].nunique()),'permutation_unit':'within paired base group'})
 pd.DataFrame(rows).to_csv(out/'expanded_label_permutation_control.csv',index=False)

def empirical_gates(fd,md,conds,out):
 target=json.loads((ROOT/'results/model_calibration_corrections/empirical_targets.json').read_text())['training_innercv'];cand=[c for c in conds if c['cadence_s']==30 and c['noise_sd_nm_per_axis']==0 and c['extra_missing_fraction']==0 and c['reporter_tau_s']==60]
 if not cand:pd.DataFrame().to_csv(out/'expanded_empirical_target_gates.csv',index=False);return
 cid=cand[0]['condition_id'];d=md[(md.regime=='A')&(md.condition_id==cid)&md.split.eq('test')].merge(fd,on='sample_id');rows=[]
 for _,r in d.iterrows():
  vals={'frame_positive_fraction':r.transcription_positive_frame_fraction,'active_locus_fraction':r.transcription_active_locus_fraction,'distance_mean_um':r.spatial_distance_mean_um,'between_locus_sd_um':r.spatial_between_locus_mean_sd_um}
  targets={'frame_positive_fraction':target['frame_positive_fraction'],'active_locus_fraction':target['active_locus_fraction'],'distance_mean_um':target['distance_mean_um'],'between_locus_sd_um':target['between_locus_mean_distance_sd_um']}
  for metric,value in vals.items():rows.append({'sample_id':r.sample_id,'model':r.model,'configuration_id':r.configuration_id,'metric':metric,'synthetic_test_value':value,'empirical_training_target':targets[metric],'interpretation':'reference comparison only; not empirical calibration'})
 pd.DataFrame(rows).to_csv(out/'expanded_empirical_target_gates.csv',index=False)

def finalize_expanded():
 """Resume after persisted feature/evaluation tables; do not regenerate cohorts."""
 print('Finalization: loading persisted Phase 5.4B tables', flush=True)
 out=BASE_RESULTS/'expanded';fig=BASE_FIG/'expanded'
 needed=['expanded_synthetic_features.csv','expanded_sample_manifest_private.csv','expanded_feature_support_rows.csv',
  'expanded_observation_conditions.csv','expanded_condition_matched_metrics.csv','expanded_test_predictions.csv',
  'paired_degradation_differences.csv','expanded_pairwise_metrics.csv','expanded_modality_metrics.csv','paired_modality_differences.csv']
 missing=[n for n in needed if not (out/n).is_file()]
 if missing:raise RuntimeError(f'cannot resume; required persisted intermediate files are absent: {missing}')
 start=time.time();src_before=sha(RAW);fd=pd.read_csv(out/'expanded_synthetic_features.csv');md=pd.read_csv(out/'expanded_sample_manifest_private.csv');sd=pd.read_csv(out/'expanded_feature_support_rows.csv');conds=pd.read_csv(out/'expanded_observation_conditions.csv').to_dict('records')
 cols=feature_columns(fd);high=next(c for c in conds if c['cadence_s']==1 and c['noise_sd_nm_per_axis']==0 and c['extra_missing_fraction']==0 and c['reporter_tau_s']==60)
 # The initial evaluation stopped after all condition and modality tables were written.
 # Recompute only its training-only residualization output, then run downstream stages.
 activity_cols=['transcription_positive_frame_fraction','transcription_active_locus_fraction'];drop_cols=set(activity_cols+['observed_burst_count_per_locus','reporter_mean','reporter_q90'])
 sub=[x for x in cols if x not in drop_cols];d=md[(md.regime=='A')&(md.condition_id==high['condition_id'])].reset_index(drop=True)
 x=fd.set_index('sample_id').loc[d.sample_id,sub].replace([np.inf,-np.inf],np.nan);act=fd.set_index('sample_id').loc[d.sample_id,activity_cols].to_numpy(float);tr=d.split.eq('train').to_numpy();xr=np.full(x.shape,np.nan,float)
 for j,col in enumerate(sub):
  y=x[col].to_numpy(float);ok=tr&np.isfinite(y)&np.isfinite(act).all(axis=1)
  if ok.sum()<3:continue
  lm=LinearRegression().fit(act[ok],y[ok]);valid=np.isfinite(y)&np.isfinite(act).all(axis=1);xr[valid,j]=y[valid]-lm.predict(act[valid])
 rfd=pd.DataFrame(xr,columns=sub);rfd.insert(0,'sample_id',d.sample_id.to_numpy());rm,_,_,rsel=evaluate_condition(rfd,d,high['condition_id'],sub,named_seed(f'expanded-activity-residualized|{high["condition_id"]}'),bootstrap_n=2000)
 rm['analysis']='training-only linear residualization of non-direct-activity features';rm['selected_primary']=rm.classifier.eq(rsel['primary_classifier']);rm.to_csv(out/'residualized_activity_metrics.csv',index=False)
 # Add the explicitly requested transcription-only ablation and paired comparison.
 transcription_cols=[c for c in cols if c.startswith(('transcription_','reporter_','observed_'))]
 joint_cols=[c for c in cols if not c.startswith('oracle_')]
 tm,_,tp,tsel=evaluate_condition(fd,md,high['condition_id'],transcription_cols,named_seed('expanded-modality|transcription_only'),bootstrap_n=2000)
 tm['modality_set']='transcription_only';tm['selected_on_validation']=tm.classifier.eq(tsel['primary_classifier'])
 all_mod=pd.read_csv(out/'expanded_modality_metrics.csv');all_mod=pd.concat([all_mod,tm],ignore_index=True);all_mod.to_csv(out/'expanded_modality_metrics.csv',index=False)
 _,_,jp,jsel=evaluate_condition(fd,md,high['condition_id'],joint_cols,named_seed('expanded-modality|joint'),bootstrap_n=2000)
 tpred=_pred_group_frame(tp,md,high['condition_id'],tsel['primary_classifier']).set_index('base_group_id').correct
 jpred=_pred_group_frame(jp,md,high['condition_id'],jsel['primary_classifier']).set_index('base_group_id').correct
 # Each base group contains one row per mechanism. Aggregate correctness within
 # cohort first so uncertainty resamples the independent cohort, not its five
 # class-specific rows.
 dd=(jpred-tpred).groupby(level=0).mean().dropna();cfg=md.drop_duplicates('base_group_id').set_index('base_group_id').configuration_id.reindex(dd.index).astype(str).to_numpy()
 gg=group_bootstrap(dd.to_numpy(),named_seed('modality-pair|joint|transcription_only'));hh=hierarchical_bootstrap(dd.to_numpy(),cfg,named_seed('modality-hier|joint|transcription_only'))
 mdiff=pd.read_csv(out/'paired_modality_differences.csv');mdiff=mdiff[~mdiff.contrast.eq('joint minus transcription_only')]
 mdiff=pd.concat([mdiff,pd.DataFrame([{'contrast':'joint minus transcription_only','mean_paired_difference_balanced_accuracy':gg[0],'group_ci_low':gg[1],'group_ci_high':gg[2],'hierarchical_ci_low':hh['ci_low'],'hierarchical_ci_high':hh['ci_high'],'n_groups':hh['n_groups'],'n_configurations':hh['n_configurations']}])],ignore_index=True)
 mdiff.to_csv(out/'paired_modality_differences.csv',index=False)
 print('Finalization: paired modality contrasts written', flush=True)
 metrics=pd.read_csv(out/'expanded_condition_matched_metrics.csv');probs=pd.read_csv(out/'expanded_test_predictions.csv')
 print('Finalization: refreshing controls and grouped diagnostics', flush=True)
 empirical_gates(fd,md,conds,out);label_permutation(fd,md,high,cols,out);registry=json.loads((ROOT/'protocols/numerical_readiness/benchmark_parameter_registry.json').read_text())
 if not (out/'expanded_exact_equivalence_audit.csv').is_file() or not (out/'expanded_exact_equivalence_pairwise_metrics.csv').is_file():exact_controls(registry,high,out)
 # Recreate the deterministic validation-selected parameter setting used by the original run.
 dm=md[(md.regime=='A')&(md.condition_id==high['condition_id'])].reset_index(drop=True);X=fd.set_index('sample_id').loc[dm.sample_id,cols].replace([np.inf,-np.inf],np.nan)
 tr=dm.split.eq('train').to_numpy();va=dm.split.eq('validation').to_numpy();te=dm.split.eq('test').to_numpy();seed=named_seed(f'phase54b-classifier|{high["condition_id"]}')
 primary,best=_fit_validate(X.loc[tr],dm.loc[tr,'model'],X.loc[va],dm.loc[va,'model'],seed)
 if primary['kind'] not in set(metrics[(metrics.condition_id==high['condition_id'])&metrics.selected_on_validation.astype(bool)].classifier.astype(str)):
  raise RuntimeError('resumed validation-selected classifier disagrees with saved metric table')
 pp=probs[(probs.condition_id==high['condition_id'])&(probs.classifier==primary['kind'])]
 truth=md[(md.regime=='A')&(md.condition_id==high['condition_id'])][['sample_id','model','configuration_id','base_group_id']]
 pivot=pp.pivot(index='test_sample_id',columns='class',values='probability').reindex(columns=CLASSES);pred=pivot.idxmax(axis=1).rename('predicted').reset_index().rename(columns={'test_sample_id':'sample_id'});q=pred.merge(truth,on='sample_id');q['correct']=q.predicted.eq(q.model)
 gen=q.groupby(['configuration_id','model']).correct.mean().groupby('configuration_id').mean().reset_index(name='accuracy');gen.to_csv(out/'expanded_parameter_generalization.csv',index=False)
 curve=[];train=dm[dm.split.eq('train')];test=dm[dm.split.eq('test')];train_groups=train.base_group_id.unique();rng=np.random.default_rng(named_seed('learning-curve'))
 for frac in [.2,.4,.6,.8,1.]:
  n=max(5,int(np.ceil(len(train_groups)*frac)));gs=rng.choice(train_groups,n,replace=False) if n<len(train_groups) else train_groups;subtrain=train[train.base_group_id.isin(gs)];model=_pipe(primary['kind'],primary['params']);model.fit(X.loc[subtrain.sample_id],subtrain.model);yp=model.predict(X.loc[test.sample_id]);curve.append({'training_fraction':frac,'n_training_groups':int(len(gs)),'n_test_groups':int(test.base_group_id.nunique()),'classifier':primary['kind'],'balanced_accuracy':float(__import__('sklearn.metrics').metrics.balanced_accuracy_score(test.model,yp)),'macro_f1':float(f1_score(test.model,yp,average='macro',zero_division=0))})
 pd.DataFrame(curve).to_csv(out/'expanded_learning_curve.csv',index=False)
 from expanded_synthetic_benchmark_visualization import make_figures
 make_figures(out,fig)
 print('Finalization: figures regenerated; running automated tests', flush=True)
 test_run=subprocess.run([sys.executable,'-m','unittest','scripts.test_synthetic_benchmark_preliminary','scripts.test_expanded_synthetic_benchmark','-v'],cwd=ROOT,capture_output=True,text=True);(out/'automated_tests.txt').write_text(test_run.stdout+'\n'+test_run.stderr)
 if test_run.returncode:raise RuntimeError('Phase 5.4/5.4B automated tests failed')
 src_after=sha(RAW);(out/'source_hash_verification.json').write_text(json.dumps({'before':src_before,'after':src_after,'unchanged':src_before==src_after},indent=2))
 if src_before!=src_after:raise RuntimeError('source data hash changed during finalization')
 tracked_scripts=[SCRIPTS/'run_expanded_synthetic_benchmark.py',SCRIPTS/'expanded_synthetic_benchmark_analysis.py',SCRIPTS/'expanded_synthetic_benchmark_visualization.py',SCRIPTS/'test_expanded_synthetic_benchmark.py',SCRIPTS/'run_synthetic_benchmark_preliminary.py',SCRIPTS/'synthetic_benchmark_preliminary_visualization.py',SCRIPTS/'test_synthetic_benchmark_preliminary.py',SCRIPTS/'compare_expanded_synthetic_benchmark_clean.py']+sorted(SCRIPTS.glob('synthetic_benchmark_preliminary_*.py'))
 tracked_scripts=list(dict.fromkeys(p for p in tracked_scripts if p.is_file()));tracked_protocols=sorted(p for p in PRO.glob('*') if p.is_file())
 sb={str(p.relative_to(ROOT)):sha(p) for p in tracked_scripts};pb={str(p.relative_to(ROOT)):sha(p) for p in tracked_protocols}
 expected=json.loads((PRO/'expected_outputs.json').read_text());missing=[n for n in expected['results'] if not (out/n).is_file() or not (out/n).stat().st_size]
 schema_errors=[]
 for fn,required in expected.get('required_columns',{}).items():
  fp=out/fn
  if fp.is_file() and fp.stat().st_size:
   try:
    absent=[c for c in required if c not in pd.read_csv(fp,nrows=0).columns]
    if absent:schema_errors.append({'file':fn,'missing_columns':absent})
   except Exception as exc:schema_errors.append({'file':fn,'read_error':str(exc)})
 figs_expected=expected['figures'];png=sorted(p.stem for p in fig.glob('*.png'));svg=sorted(p.stem for p in fig.glob('*.svg'));figures_ok=png==sorted(figs_expected) and svg==sorted(figs_expected)
 sa=json.loads((out/'expanded_split_audit.json').read_text());source_hash=sha(RAW)
 manifest={'phase':'5.4B','status':'completed','execution_mode':'resumed_from_persisted_same-run_features_after_missing-import_failure',
  'master_seed':MASTER,'python':platform.python_version(),'packages':{x:importlib.metadata.version(x) for x in ['numpy','pandas','scipy','matplotlib','scikit-learn','statsmodels','requests']},
  'source_sha256_before':src_before,'source_sha256_after':src_after,'source_unchanged':src_before==src_after,
  'protocol_hashes_before':pb,'protocol_hashes_after':{str(p.relative_to(ROOT)):sha(p) for p in tracked_protocols},
  'script_hashes_before':sb,'script_hashes_after':{str(p.relative_to(ROOT)):sha(p) for p in tracked_scripts},
  'expanded_split_audit_passed':sa.get('passed',False),'n_expanded_feature_rows':len(fd),'n_expanded_groups':int(md.base_group_id.nunique()),
  'n_train_groups':int(md[md.split.eq('train')].base_group_id.nunique()),'n_validation_groups':int(md[md.split.eq('validation')].base_group_id.nunique()),
  'n_test_groups':int(md[md.split.eq('test')].base_group_id.nunique()),'n_test_configurations':int(md[md.split.eq('test')].configuration_id.nunique()),
  'n_conditions':len(conds),'activity_match_status':json.loads((out/'activity_matching_decision.json').read_text())['status'],
  'external_validation_started':False,'test_status':'passed','test_count':int(re.search(r'Ran (\d+) tests',test_run.stderr+test_run.stdout).group(1)),'required_output_validation':'pending'}
 manifest['protocol_hashes_unchanged']=manifest['protocol_hashes_before']==manifest['protocol_hashes_after'];manifest['script_hashes_unchanged']=manifest['script_hashes_before']==manifest['script_hashes_after']
 (out/'execution_manifest.json').write_text(json.dumps({'phase':'5.4B','status':'finalization_in_progress','source_sha256_before':src_before,'source_sha256_after':src_after,'script_hashes_before':sb,'protocol_hashes_before':pb},indent=2))
 missing=[n for n in expected['results'] if not (out/n).is_file() or not (out/n).stat().st_size]
 hashes_ok=manifest['source_unchanged'] and manifest['protocol_hashes_unchanged'] and manifest['script_hashes_unchanged']
 if missing or schema_errors or not figures_ok or not hashes_ok or not sa.get('passed',False):manifest.update({'status':'partial','missing_outputs':missing,'schema_errors':schema_errors,'figures_valid':figures_ok,'required_output_validation':'failed'})
 else:manifest.update({'required_output_validation':'passed','schema_validation':'passed','figure_counts':{'png':len(png),'svg':len(svg)}})
 (out/'execution_manifest.json').write_text(json.dumps(manifest,indent=2))
 if manifest['required_output_validation']!='passed':raise RuntimeError(f'final Phase 5.4B validation failed: {manifest}')
 print('Phase 5.4B finalization complete; no Phase 5.5 work started.')

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['clean','analysis','finalize','all'],default='all');a=ap.parse_args()
 if a.stage=='finalize':finalize_expanded();return
 if a.stage in ['clean','all']:
  rec=clean_reproduction()
  if not rec['all_deterministic_comparisons_match']:print('WARNING: clean reproduction discrepancies recorded; continuing diagnostic run')
 if a.stage=='clean':return
 if a.stage=='all' and not rec.get('source_unchanged',False):raise RuntimeError('clean reproduction modified the raw source hash')
 out=BASE_RESULTS/'expanded';fig=BASE_FIG/'expanded';out.mkdir(parents=True,exist_ok=True);fig.mkdir(parents=True,exist_ok=True)
 if any(out.iterdir()) or any(fig.iterdir()):raise RuntimeError('expanded Phase 5.4B output directories must be empty')
 start=time.time();settings=json.loads((PRO/'frozen_settings.json').read_text());registry=json.loads((ROOT/'protocols/numerical_readiness/benchmark_parameter_registry.json').read_text());src_before=sha(RAW)
 tracked_scripts=[SCRIPTS/'run_expanded_synthetic_benchmark.py',SCRIPTS/'expanded_synthetic_benchmark_analysis.py',SCRIPTS/'expanded_synthetic_benchmark_visualization.py',SCRIPTS/'test_expanded_synthetic_benchmark.py',SCRIPTS/'run_synthetic_benchmark_preliminary.py']+sorted(SCRIPTS.glob('synthetic_benchmark_preliminary_*.py'))
 tracked_scripts=list(dict.fromkeys(p for p in tracked_scripts if p.is_file()));tracked_protocols=sorted(p for p in PRO.glob('*') if p.is_file())
 script_hashes_before={str(p.relative_to(ROOT)):sha(p) for p in tracked_scripts};protocol_hashes_before={str(p.relative_to(ROOT)):sha(p) for p in tracked_protocols}
 fd,md,sd,conds,nuisance=generate_expanded(registry,settings);md=assign_expanded_splits(md);aud=audit_splits(md)
 if not aud['passed']:raise RuntimeError(f'expanded split audit failed: {aud["problems"]}')
 # Save cohort features, private labels, and support before activity pilot/test classification.
 fd.to_csv(out/'expanded_synthetic_features.csv',index=False);md.to_csv(out/'expanded_sample_manifest_private.csv',index=False);md[['sample_id','base_group_id','configuration_id','condition_id','split']].to_csv(out/'expanded_split_assignments.csv',index=False);sd.to_csv(out/'expanded_feature_support_rows.csv',index=False);pd.DataFrame(conds).to_csv(out/'expanded_observation_conditions.csv',index=False);nuisance.to_csv(out/'shared_nuisance_audit.csv',index=False)
 cmpfile=BASE_RESULTS/'clean_reproduction_comparison.csv'
 if cmpfile.exists():cmpfile.replace(out/'clean_reproduction_comparison.csv')
 (out/'expanded_split_audit.json').write_text(json.dumps(aud,indent=2))
 high=next(c for c in conds if c['cadence_s']==1 and c['noise_sd_nm_per_axis']==0 and c['extra_missing_fraction']==0 and c['reporter_tau_s']==60)
 pilot,decision=activity_pilot(registry,settings,high)
 # The pilot-based selection is written before test classification; no score is used in the decision.
 pilot.to_csv(out/'activity_matching_pilot.csv',index=False);(out/'activity_matching_decision.json').write_text(json.dumps(decision,indent=2));activity_overlap(pilot).to_csv(out/'activity_overlap_diagnostics.csv',index=False)
 print('Frozen activity design decision:',decision['status'],'candidate=',decision.get('five_family_candidate'))
 matched_activity(registry,settings,pilot,decision,conds,out)
 # Now expose expanded test results to the model evaluation stage.
 metrics,conf,probs,selected,cols,high=evaluate_expanded(fd,md,conds,settings,out)
 empirical_gates(fd,md,conds,out);label_permutation(fd,md,high,cols,out)
 exact_controls(registry,high,out)
 # Hierarchical parameter-generalization summaries and learning curves are represented in per-config/test tables.
 pp=probs[(probs.condition_id==high['condition_id'])&(probs.classifier==selected[high['condition_id']]['primary_classifier'])]
 truth=md[(md.regime=='A')&(md.condition_id==high['condition_id'])][['sample_id','model','configuration_id','base_group_id']]
 pivot=pp.pivot(index='test_sample_id',columns='class',values='probability').reindex(columns=CLASSES);pred=pivot.idxmax(axis=1).rename('predicted').reset_index().rename(columns={'test_sample_id':'sample_id'});q=pred.merge(truth,on='sample_id');q['correct']=q.predicted.eq(q.model)
 gen=q.groupby(['configuration_id','model']).correct.mean().groupby('configuration_id').mean().reset_index(name='accuracy');gen.to_csv(out/'expanded_parameter_generalization.csv',index=False)
 # Learning curve at fixed validation-selected high-information classifier; training groups only are subsampled.
 kind=selected[high['condition_id']]['primary_classifier'];params=selected[high['condition_id']]['primary_params'];d=md[(md.regime=='A')&(md.condition_id==high['condition_id'])].reset_index(drop=True);X=fd.set_index('sample_id').loc[d.sample_id,cols].replace([np.inf,-np.inf],np.nan);train=d[d.split.eq('train')];test=d[d.split.eq('test')];curve=[];train_groups=train.base_group_id.unique();rng=np.random.default_rng(named_seed('learning-curve'))
 for frac in [.2,.4,.6,.8,1.]:
  n=max(5,int(np.ceil(len(train_groups)*frac)));gs=rng.choice(train_groups,n,replace=False) if n<len(train_groups) else train_groups;subtrain=train[train.base_group_id.isin(gs)];model=_pipe(kind,params);model.fit(X.loc[subtrain.sample_id],subtrain.model);yp=model.predict(X.loc[test.sample_id]);curve.append({'training_fraction':frac,'n_training_groups':int(len(gs)),'n_test_groups':int(test.base_group_id.nunique()),'classifier':kind,'balanced_accuracy':float(__import__('sklearn.metrics').metrics.balanced_accuracy_score(test.model,yp)),'macro_f1':float(f1_score(test.model,yp,average='macro',zero_division=0))})
 pd.DataFrame(curve).to_csv(out/'expanded_learning_curve.csv',index=False)
 from expanded_synthetic_benchmark_visualization import make_figures
 make_figures(out,fig)
 # All required outputs/tests/protocol hashes and raw hash comparison.
 test=subprocess.run([sys.executable,'-m','unittest','scripts.test_expanded_synthetic_benchmark','-v'],cwd=ROOT,capture_output=True,text=True);(out/'automated_tests.txt').write_text(test.stdout+'\n'+test.stderr)
 if test.returncode:raise RuntimeError('Phase 5.4B tests failed')
 src_after=sha(RAW);(out/'source_hash_verification.json').write_text(json.dumps({'before':src_before,'after':src_after,'unchanged':src_before==src_after},indent=2))
 if src_before!=src_after:raise RuntimeError('source data hash changed')
 script_hashes_after={str(p.relative_to(ROOT)):sha(p) for p in tracked_scripts};protocol_hashes_after={str(p.relative_to(ROOT)):sha(p) for p in tracked_protocols}
 manifest={'phase':'5.4B','status':'completed','master_seed':MASTER,'python':platform.python_version(),'packages':{x:importlib.metadata.version(x) for x in ['numpy','pandas','scipy','matplotlib','scikit-learn','statsmodels','requests']},
  'protocol_hashes_before':protocol_hashes_before,'protocol_hashes_after':protocol_hashes_after,'protocol_hashes_unchanged':protocol_hashes_before==protocol_hashes_after,
  'script_hashes_before':script_hashes_before,'script_hashes_after':script_hashes_after,'script_hashes_unchanged':script_hashes_before==script_hashes_after,
  'source_sha256_before':src_before,'source_sha256_after':src_after,'source_unchanged':src_before==src_after,'n_expanded_feature_rows':len(fd),'n_expanded_groups':int(md.base_group_id.nunique()),'n_train_groups':int(md[md.split.eq('train')].base_group_id.nunique()),'n_validation_groups':int(md[md.split.eq('validation')].base_group_id.nunique()),'n_test_groups':int(md[md.split.eq('test')].base_group_id.nunique()),'n_test_configurations':int(md[md.split.eq('test')].configuration_id.nunique()),'n_conditions':len(conds),
  'expanded_split_audit_passed':aud['passed'],'activity_match_status':decision['status'],'activity_selected_candidate':decision.get('five_family_candidate'),'external_validation_started':False,'test_status':'passed','test_count':sum(l.strip().startswith('test_') for l in (test.stdout+'\n'+test.stderr).splitlines()),'runtime_seconds':time.time()-start,'required_output_validation':'pending final file validation'}
 (out/'execution_manifest.json').write_text(json.dumps(manifest,indent=2))
 expected=json.loads((PRO/'expected_outputs.json').read_text());missing=[x for x in expected['results'] if not (out/x).is_file() or not (out/x).stat().st_size]
 schema_errors=[]
 for fn,required in expected.get('required_columns',{}).items():
  fp=out/fn
  if fp.is_file() and fp.stat().st_size:
   try:
    actual=list(pd.read_csv(fp,nrows=0).columns);absent=[c for c in required if c not in actual]
    if absent:schema_errors.append({'file':fn,'missing_columns':absent})
   except Exception as exc:schema_errors.append({'file':fn,'read_error':str(exc)})
 fs=expected['figures'];png=sorted(x.stem for x in fig.glob('*.png'));svg=sorted(x.stem for x in fig.glob('*.svg'));figures_ok=png==sorted(fs) and svg==sorted(fs)
 hashes_ok=manifest['source_unchanged'] and manifest['protocol_hashes_unchanged'] and manifest['script_hashes_unchanged']
 if missing or not figures_ok or schema_errors or not hashes_ok:manifest['status']='partial';manifest['missing_outputs']=missing;manifest['figures_valid']=figures_ok;manifest['schema_errors']=schema_errors;manifest['required_output_validation']='failed';(out/'execution_manifest.json').write_text(json.dumps(manifest,indent=2));raise RuntimeError(f'missing outputs={missing}; figures_valid={figures_ok}; schema_errors={schema_errors}; hashes_ok={hashes_ok}')
 manifest['required_output_validation']='passed';manifest['schema_validation']='passed';manifest['figure_counts']={'png':len(png),'svg':len(svg)};(out/'execution_manifest.json').write_text(json.dumps(manifest,indent=2))
 print(f'Phase 5.4B expanded analysis complete: {len(md.base_group_id.unique())} groups; no Phase 5.5 work started.')

if __name__=='__main__':main()
