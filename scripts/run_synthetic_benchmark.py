"""Reproducible Phase 5.4 synthetic-only mechanism-recovery benchmark."""
from __future__ import annotations
import sys,os,json,hashlib,platform,importlib.metadata,subprocess,argparse,time
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];SCRIPTS=ROOT/'scripts';sys.path.insert(0,str(SCRIPTS))
from synthetic_benchmark_preliminary_generation import named_seed,params_from_registry,params_from_empirical_diagnostic,shared_spatial_path,common_streams,simulate_observable
from synthetic_benchmark_preliminary_observation import build_conditions,apply_observation
from synthetic_benchmark_preliminary_features import extract_features,feature_columns
from synthetic_benchmark_preliminary_evaluation import CLASSES,create_split,audit_splits,evaluate_condition,evaluate_pair,_pipe,_metrics,_bootstrap_ci

OUT=ROOT/'results/synthetic_benchmark_preliminary';FIG=ROOT/'figures/synthetic_benchmark_preliminary';PRO=ROOT/'protocols/synthetic_benchmark_preliminary'
RAW=ROOT/'data/raw/elife-41769-supp6-v1.csv';MASTER=41769;BURN=600.;WINDOW=1800.;BASE_DT=.5;N=24
FAMILY_PAIRS=[('M0','M1'),('M0','M2a'),('M1','M2b'),('M1','M3'),('M2a','M2b'),('M2b','M3')]
REGIME_B_SIMULATED_VALUE_KEYS={'distance_quantiles':'distance_quantiles_rmse_um','frame_positive_constraint':'frame_positive_fraction',
 'acf':'acf_rmse','msd':'msd_rmse_um2','burst_duration':'burst_duration_mean_relative_error','interburst':'interburst_median_s'}

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for block in iter(lambda:f.read(1<<20),b''):h.update(block)
 return h.hexdigest()

def prepare(out,fig):
 out=Path(out);fig=Path(fig);out.mkdir(parents=True,exist_ok=True);fig.mkdir(parents=True,exist_ok=True)
 if any(out.iterdir()) or any(fig.iterdir()):raise RuntimeError('Phase 5.4 output folders must be empty; previous artifacts are preserved')
 return out,fig

def parameter_group(registry,model_map,sigma=.2,n_loci=N,base_dt=BASE_DT,burn=BURN,window=WINDOW,seed_label='group'):
 rng=np.random.default_rng(named_seed(f'{seed_label}|shared_random_stream',MASTER))
 mult=np.exp(rng.normal(-.5*sigma*sigma,sigma,n_loci)) if sigma else np.ones(n_loci)
 params={m:dict(p) for m,p in model_map.items()}
 for p in params.values():p['_locus_multipliers']=mult;p['sigma_locus_lognormal']=sigma;p['sigma_locus']=sigma
 x,batches=shared_spatial_path(n_loci,params.get('M0',next(iter(params.values()))),registry,rng,base_dt,burn,window)
 streams=common_streams(n_loci,burn+window,params,rng,mult)
 bases={m:simulate_observable(m,p,x,streams,base_dt,base_dt,burn,window,threshold=.5) for m,p in params.items()}
 return bases,{'batch_assignment':batches.tolist(),'locus_multipliers':mult.tolist(),'spatial_seed':named_seed(f'{seed_label}|shared_random_stream',MASTER)}

def rows_for_dataset(model,base,condition,group,regime,config,meta_common,features,metadata,supports,oracle,tier0):
 obs=apply_observation(base,condition,group,MASTER)
 allf,sup=extract_features(obs,float(condition['cadence_s']),include_oracle=(condition['cadence_s']==1 and condition['noise_sd_nm_per_axis']==0 and condition['extra_missing_fraction']==0 and condition['reporter_tau_s']==60))
 f={k:v for k,v in allf.items() if k.startswith(('spatial_','transcription_','reporter_','observed_','joint_'))}
 sid=hashlib.sha256(f'{MASTER}|{regime}|{group}|{model}|{condition["condition_id"]}'.encode()).hexdigest()[:24]
 features.append({'sample_id':sid,**f})
 metadata.append({'sample_id':sid,'model':model,'regime':regime,'base_group_id':group,'configuration_id':config.get('configuration_id',''),'condition_id':condition['condition_id'],
   'condition_tags':condition.get('condition_tags',''),'coupling_scale':config.get('coupling_scale',np.nan),'basal_scale':config.get('basal_scale',np.nan),
   'comparison_id':config.get('comparison_id',''),'coupling_multiplier':config.get('coupling_multiplier',np.nan),'split':'pending',
   'n_loci':obs['n_loci'],'frame_rows':obs['frame_rows'],'transcription_records':obs['transcription_records'],
   'valid_spatial_observations':obs['valid_spatial_observations'],'realized_additional_missing_fraction':obs['realized_additional_missing_fraction'],
   **meta_common})
 supports.append({'sample_id':sid,'condition_id':condition['condition_id'],'regime':regime,**sup})
 if 'oracle_promoter_on_fraction' in allf:
  oracle.append({'sample_id':sid,'regime':regime,'model':model,'base_group_id':group,**{k:v for k,v in allf.items() if k.startswith('oracle_')}})
 if condition['condition_id']=='COND001':tier0.append({'sample_id':sid,'regime':regime,'model':model,'base_group_id':group,**base['tier0_summary']})
 return f

def common_A_parameters(registry,bscale=1.,cscale=1.):
 return {m:params_from_registry(m,registry,cscale,bscale) for m in CLASSES}

def exact_pairs(registry):
 p=common_A_parameters(registry,.9,1.);out=[]
 a={m:dict(z) for m,z in p.items()};a['M1']['kc_per_s']=0.
 out.append(('M1_kc0_vs_M0','M0','M1',a['M0'],a['M1']))
 a={m:dict(z) for m,z in p.items()};a['M2a']['kh_per_s']=0.
 out.append(('M2a_kh0_vs_M0','M0','M2a',a['M0'],a['M2a']))
 a={m:dict(z) for m,z in p.items()};a['M2b']['q_contact_per_s']=0.
 out.append(('M2b_qcontact0_vs_M2a','M2a','M2b',a['M2a'],a['M2b']))
 a={m:dict(z) for m,z in p.items()};a['M3']['kp_per_s']=0.
 out.append(('M3_kp0_vs_M0','M0','M3',a['M0'],a['M3']))
 a={m:dict(z) for m,z in p.items()};a['M3']['km_per_s']=0.
 out.append(('M3_km0_vs_M0','M0','M3',a['M0'],a['M3']))
 return out

def near_pairs(registry,pair,factor):
 base=common_A_parameters(registry,.9,1.);m0=dict(base['M0'])
 if pair=='M1_vs_M0':
  p=params_from_registry('M1',registry,factor,.9);return {'M0':m0,'M1':p},'M0','M1'
 if pair=='M2a_vs_M0':
  p=params_from_registry('M2a',registry,factor,.9);return {'M0':m0,'M2a':p},'M0','M2a'
 if pair=='M2b_vs_M2a':
  a=dict(base['M2a']);b=dict(base['M2b']);b['q_contact_per_s']*=factor;return {'M2a':a,'M2b':b},'M2a','M2b'
 p=params_from_registry('M3',registry,factor,.9);return {'M0':m0,'M3':p},'M0','M3'

def boundary_checks(registry,high_condition):
    """Paired 0.25 vs 0.5 s check at the strongest Regime A corner before admitting it."""
    accum=[];cfg=common_A_parameters(registry,1.1,1.2)
    for rep in range(6):
        group=f'BOUNDARY_maxcoupling_r{rep:02d}';rng=np.random.default_rng(named_seed(f'{group}|boundary',MASTER));n=N
        mult=np.exp(rng.normal(-.5*.2**2,.2,n))
        for p in cfg.values():p['_locus_multipliers']=mult
        x,_=shared_spatial_path(n,cfg['M0'],registry,rng,.25,BURN,WINDOW)
        streams=common_streams(n,BURN+WINDOW,cfg,rng,mult)
        for model,p in cfg.items():
            fine=simulate_observable(model,p,x,streams,.25,.25,BURN,WINDOW,threshold=.5)
            coarse=simulate_observable(model,p,x,streams,.25,.5,BURN,WINDOW,threshold=.5)
            ff,_=extract_features(apply_observation(fine,high_condition,group,MASTER),1.)
            fc,_=extract_features(apply_observation(coarse,high_condition,group,MASTER),1.)
            vals={'promoter_on_fraction':(fine['tier0_summary']['promoter_on_fraction'],coarse['tier0_summary']['promoter_on_fraction'],.03,'absolute'),
              'initiation_rate_per_locus_s':(fine['tier0_summary']['initiation_rate_per_locus_s'],coarse['tier0_summary']['initiation_rate_per_locus_s'],.10*max(fine['tier0_summary']['initiation_rate_per_locus_s'],1e-8),'relative'),
              'active_locus_fraction':(ff['transcription_active_locus_fraction'],fc['transcription_active_locus_fraction'],.03,'absolute'),
              'positive_frame_fraction':(ff['transcription_positive_frame_fraction'],fc['transcription_positive_frame_fraction'],.005,'absolute'),
              'reporter_q90':(ff['reporter_q90'],fc['reporter_q90'],.10*max(abs(ff['reporter_q90']),1e-8),'relative'),
              'burst_duration_median_s':(ff['observed_burst_duration_median_s'],fc['observed_burst_duration_median_s'],30.,'absolute'),
              'paired_distance_difference_nm':(ff['joint_paired_distance_difference_mean_nm'],fc['joint_paired_distance_difference_mean_nm'],20.,'absolute'),
              'hub_occupancy':(fine['tier0_summary']['hub_on_fraction'],coarse['tier0_summary']['hub_on_fraction'],.03,'absolute'),
              'hub_duration_median_s':(fine['tier0_summary']['hub_duration_median_s'],coarse['tier0_summary']['hub_duration_median_s'],1.,'absolute'),
              'priming_mean':(fine['tier0_summary']['priming_mean'],coarse['tier0_summary']['priming_mean'],.03,'absolute')}
            for metric,(a,b,tol,kind) in vals.items():
                if np.isfinite(a) and np.isfinite(b):accum.append({'model':model,'replicate':rep,'metric':metric,'fine_dt_0_25':a,'coarse_dt_0_5':b,'difference_0_5_minus_0_25':b-a,'tolerance':tol,'tolerance_kind':kind})
    raw=pd.DataFrame(accum);rows=[]
    from scipy.stats import t as student_t
    for (model,metric),g in raw.groupby(['model','metric']):
        d=g.difference_0_5_minus_0_25.to_numpy(float);mean=float(d.mean());se=float(d.std(ddof=1)/np.sqrt(len(d)));crit=float(student_t.ppf(.975,len(d)-1));lo=mean-crit*se;hi=mean+crit*se;tol=float(g.tolerance.iloc[0])
        status='within tolerance' if lo>=-tol and hi<=tol else ('outside tolerance' if lo>tol or hi< -tol else 'inconclusive')
        rows.append({'model':model,'metric':metric,'n_paired_groups':len(d),'mean_0_5_minus_0_25':mean,'ci95_low':lo,'ci95_high':hi,'tolerance':tol,'status':status})
    result=pd.DataFrame(rows);restrict=bool((result.status!='within tolerance').any())
    return result,restrict

def main():
 global OUT,FIG
 ap=argparse.ArgumentParser();ap.add_argument('--results-dir',default=str(OUT));ap.add_argument('--figures-dir',default=str(FIG));args=ap.parse_args()
 OUT=Path(args.results_dir).resolve();FIG=Path(args.figures_dir).resolve()
 out,fig=prepare(OUT,FIG);start=time.time()
 settings=json.loads((PRO/'frozen_settings.json').read_text());registry=json.loads((ROOT/'protocols/numerical_readiness/benchmark_parameter_registry.json').read_text())
 conditions=build_conditions(settings);pd.DataFrame(conditions).to_csv(out/'observation_conditions.csv',index=False)
 hi=next(c for c in conditions if 'tier2_high_information' in c['condition_tags']);cad30=next(c for c in conditions if c['cadence_s']==30 and c['noise_sd_nm_per_axis']==0 and c['extra_missing_fraction']==0 and c['reporter_tau_s']==60)
 # Boundary pilot is run before the main benchmark; if 0.5 s is not supported,
 # every Regime A family uses the same finer step to avoid model-label artifacts.
 boundary,restrict_to_quarter=boundary_checks(registry,hi)
 boundary.to_csv(out/'boundary_numerical_checks.csv',index=False)
 admitted_dt=.25 if restrict_to_quarter else .5
 hash_inputs={str(p.relative_to(ROOT)):sha(p) for p in [RAW,PRO/'PHASE_5_4_PROTOCOL.md',PRO/'frozen_settings.json',PRO/'feature_registry.json',PRO/'expected_outputs.json',ROOT/'protocols/numerical_readiness/benchmark_parameter_registry.json',ROOT/'results/numerical_readiness/source_hash_verification.json']}
 script_paths=[ROOT/'scripts/run_synthetic_benchmark_preliminary.py']+[p for p in SCRIPTS.glob('synthetic_benchmark_preliminary_*.py')]+[ROOT/'scripts/test_synthetic_benchmark_preliminary.py']
 manifest={'phase':'5.4','status':'running','master_seed':MASTER,'created_utc_local_date':'2026-12-15','python':platform.python_version(),'source_sha256_before':sha(RAW),'input_hashes':hash_inputs,
   'package_versions':{name:importlib.metadata.version(name) for name in ['numpy','pandas','scipy','matplotlib','scikit-learn','statsmodels','requests']},
   'script_hashes_before':{str(p.relative_to(ROOT)):sha(p) for p in script_paths},'protocol_hashes_before':{str(p.relative_to(ROOT)):sha(p) for p in [PRO/'PHASE_5_4_PROTOCOL.md',PRO/'frozen_settings.json',PRO/'feature_registry.json',PRO/'expected_outputs.json']},
   'settings':settings,'n_observation_conditions':len(conditions),'expected_combined_conditions':36,'external_validation_started':False,'scientific_scope':'synthetic mechanism recoverability only; no inference about actual Sox2 mechanism'}
 (out/'execution_manifest.json').write_text(json.dumps(manifest,indent=2))
 features=[];metadata=[];supports=[];oracle=[];tier0=[];regime_b_groups=[];near_audit=[];exact_audit=[]
 # Regime A: ten frozen parameter configurations, three independent paired cohorts each.
 for b in settings['regime_A']['basal_scales']:
  for c in settings['regime_A']['coupling_scales']:
   cfg=f'A_b{int(round(b*100)):02d}_c{int(round(c*100)):02d}'
   for rep in range(3):
    group=f'{cfg}_r{rep:02d}';pm=common_A_parameters(registry,b,c)
    bases,meta=parameter_group(registry,pm,.2,N,admitted_dt,BURN,WINDOW,f'{group}')
    for model,base in bases.items():
     for cond in conditions:rows_for_dataset(model,base,cond,group,'A',{'configuration_id':cfg,'coupling_scale':float(c),'basal_scale':float(b)}, {'replicate':rep,'stream_seed':meta['spatial_seed']},features,metadata,supports,oracle,tier0)
    if (rep+1)==3:print(f'Regime A completed {cfg}')
 # Regime B uses selected diagnostic regulatory vectors, common sigma_locus=.2, and no parameter fitting.
 target=json.loads((ROOT/'results/model_calibration_corrections/empirical_targets.json').read_text())['training_innercv']
 condB=cad30
 for rep in range(3):
  group=f'B_diagnostic_r{rep:02d}';pm={m:params_from_empirical_diagnostic(m,registry) for m in CLASSES}
  for p in pm.values():p['sigma_locus']=.2
  bases,meta=parameter_group(registry,pm,.2,N,BASE_DT,BURN,WINDOW,group)
  for model,base in bases.items():rows_for_dataset(model,base,condB,group,'B',{'configuration_id':'phase53B_diagnostic'}, {'replicate':rep,'stream_seed':meta['spatial_seed'],'parameter_provenance':'selected Phase 5.3B diagnostic; sigma_locus standardized to common 0.2'},features,metadata,supports,oracle,tier0)
 # Regime C exact overlap controls use paired paths and proposal streams; separate metadata keeps them outside A splits.
 for comparison,a,b,pa,pb in exact_pairs(registry):
  for rep in range(10):
   group=f'CEX_{comparison}_r{rep:02d}';pm={a:dict(pa),b:dict(pb)}
   bases,meta=parameter_group(registry,pm,.2,N,BASE_DT,BURN,WINDOW,group)
   pair_features={}
   for model,base in bases.items():pair_features[model]=rows_for_dataset(model,base,hi,group,'C_exact',{'comparison_id':comparison}, {'replicate':rep,'stream_seed':meta['spatial_seed']},features,metadata,supports,oracle,tier0)
   cols=sorted(set(pair_features[a])&set(pair_features[b]));diff=[]
   for k in cols:
    va=pair_features[a].get(k,np.nan);vb=pair_features[b].get(k,np.nan)
    if np.isfinite(va) and np.isfinite(vb):diff.append(abs(float(va)-float(vb)))
   exact_audit.append({'comparison_id':comparison,'base_group_id':group,'model_a':a,'model_b':b,'max_abs_feature_difference':max(diff) if diff else np.nan,'n_compared_finite_features':len(diff),'exact_observable_match':bool(diff and max(diff)<=1e-12),'expected_pairwise_chance':.5})
 # Regime C progressively weakening nonzero couplings (five independent paired cohorts per value).
 for pair in ['M1_vs_M0','M2a_vs_M0','M2b_vs_M2a','M3_vs_M0']:
  for factor in [.01,.05,.1,.25,.5,1.]:
   for rep in range(5):
    pm,a,b=near_pairs(registry,pair,factor);group=f'CNEAR_{pair}_f{factor:g}_r{rep:02d}'
    bases,meta=parameter_group(registry,pm,.2,N,BASE_DT,BURN,WINDOW,group)
    for model,base in bases.items():
     for cond in [hi,cad30]:rows_for_dataset(model,base,cond,group,'C_near',{'comparison_id':pair,'coupling_multiplier':factor}, {'replicate':rep,'stream_seed':meta['spatial_seed']},features,metadata,supports,oracle,tier0)
 # Short-memory M3/M1 mapping with dt chosen to provide >=4 steps per priming time constant.
 for taup in [.5,1.,2.,5.]:
  dt=min(.5,taup/4);dt=max(.125,dt)
  for rep in range(5):
   group=f'C_SHORT_tau{taup:g}_r{rep:02d}';base={m:dict(p) for m,p in common_A_parameters(registry,.9,1.).items()}
   kp=.02;km=.012;kc=km*kp*taup
   base['M3'].update({'kp_per_s':kp,'km_per_s':km,'taup_s':taup})
   base['M1'].update({'kc_per_s':kc})
   bases,meta=parameter_group(registry,{'M1':base['M1'],'M3':base['M3']},.2,N,dt,BURN,WINDOW,group)
   for model,ob in bases.items():
    for cond in [hi,cad30]:rows_for_dataset(model,ob,cond,group,'C_short_memory',{'comparison_id':'M3_vs_M1_short_memory','coupling_multiplier':taup,'integration_step_s':dt}, {'replicate':rep,'stream_seed':meta['spatial_seed']},features,metadata,supports,oracle,tier0)
 # Sample-size sensitivity at one fixed hypothetical setting; features only, no size-based classification.
 for nloc in [96,347]:
  for rep in range(3):
   group=f'SIZE_n{nloc}_r{rep:02d}';pm=common_A_parameters(registry,.9,1.)
   bases,meta=parameter_group(registry,pm,.2,nloc,BASE_DT,BURN,WINDOW,group)
   for model,base in bases.items():rows_for_dataset(model,base,hi,group,'A_sample_size',{'configuration_id':'fixed_b09_c10','coupling_scale':1.,'basal_scale':.9}, {'replicate':rep,'stream_seed':meta['spatial_seed']},features,metadata,supports,oracle,tier0)
  print(f'Sample-size sensitivity completed at n={nloc}')
 # Freeze private label/condition metadata separately from the observable numeric matrix.
 fd=pd.DataFrame(features).drop_duplicates(['sample_id']);md=pd.DataFrame(metadata).drop_duplicates(['sample_id','condition_id']);sd=pd.DataFrame(supports).drop_duplicates(['sample_id','condition_id'])
 md=create_split(md);audit=audit_splits(md)
 if not audit['passed']:raise RuntimeError(f'group split leakage audit failed: {audit["problems"]}')
 fd.to_csv(out/'synthetic_observable_features.csv',index=False);md.to_csv(out/'sample_manifest_private.csv',index=False);sd.to_csv(out/'feature_support.csv',index=False)
 sd.to_csv(out/'feature_support_rows.csv',index=False)
 md[['sample_id','base_group_id','configuration_id','condition_id','split','regime']].to_csv(out/'split_assignments.csv',index=False)
 pd.DataFrame(conditions).to_csv(out/'observation_conditions.csv',index=False)
 (out/'split_leakage_audit.json').write_text(json.dumps(audit,indent=2))
 pd.DataFrame(oracle).drop_duplicates('sample_id').to_csv(out/'oracle_tier1_diagnostics.csv',index=False)
 pd.DataFrame(tier0).drop_duplicates('sample_id').to_csv(out/'tier0_implementation_diagnostics.csv',index=False)
 pd.DataFrame(exact_audit).to_csv(out/'exact_equivalence_audit.csv',index=False)
 print(f'Generated {len(fd)} observable dataset-condition rows across {len(conditions)} observation conditions.')
 # The evaluation functions consume only the numeric feature matrix; no metadata are joined into X.
 cols=feature_columns(fd);tier2=fd[['sample_id']+cols]
 all_metrics=[];all_conf=[];all_proba=[];selected={};condition_map={x['condition_id']:x for x in conditions}
 for i,cond in enumerate(conditions):
  metr,cm,pr,sel=evaluate_condition(tier2,md,cond['condition_id'],cols,named_seed(f'classifier|{cond["condition_id"]}'))
  selected[cond['condition_id']]=sel;all_metrics.append(metr.assign(condition_tags=cond['condition_tags'],cadence_s=cond['cadence_s'],noise_sd_nm_per_axis=cond['noise_sd_nm_per_axis'],extra_missing_fraction=cond['extra_missing_fraction'],reporter_tau_s=cond['reporter_tau_s']))
  all_conf.append(cm);all_proba.append(pr)
  if (i+1)%10==0:print(f'Condition-matched evaluations completed {i+1}/{len(conditions)}')
 metrics=pd.concat(all_metrics,ignore_index=True);conf=pd.concat(all_conf,ignore_index=True);proba=pd.concat(all_proba,ignore_index=True)
 metrics.to_csv(out/'condition_matched_metrics.csv',index=False);conf.to_csv(out/'confusion_matrices.csv',index=False);proba.to_csv(out/'test_probabilities.csv',index=False)
 chosen=metrics[metrics.selected_on_validation.astype(bool)][['condition_id','classifier']]
 cal=proba.merge(chosen,on=['condition_id','classifier'],how='inner');cal['probability_bin']=pd.cut(cal.probability,bins=np.linspace(0,1,6),include_lowest=True,labels=False)
 cal['is_correct_class']=cal.true_model.eq(cal['class']).astype(float)
 cal=cal.groupby(['condition_id','classifier','class','probability_bin'],observed=True).agg(n_predictions=('probability','size'),mean_predicted_probability=('probability','mean'),observed_frequency=('is_correct_class','mean')).reset_index()
 cal.to_csv(out/'probability_calibration_bins.csv',index=False)
 oracle_df=pd.DataFrame(oracle).drop_duplicates('sample_id')
 oracle_cols=[c for c in oracle_df.columns if c.startswith('oracle_')]
 om,_,_,osel=evaluate_condition(oracle_df,md,hi['condition_id'],oracle_cols,named_seed('tier1_oracle_classifier'))
 om['information_tier']='Tier 1 oracle diagnostic; excluded from primary Tier 2/3 classifier';om['selected_validation_model']=osel['primary_classifier'];om.to_csv(out/'oracle_tier1_metrics.csv',index=False)
 hi_model=selected[hi['condition_id']]
 primary_name=hi_model['primary_classifier'];truthmeta=md[(md.regime=='A')&(md.condition_id==hi['condition_id'])][['sample_id','model','configuration_id','base_group_id','coupling_scale','basal_scale']]
 pp=proba[(proba.condition_id==hi['condition_id'])&(proba.classifier==primary_name)].merge(truthmeta,left_on='test_sample_id',right_on='sample_id')
 general=[]
 for (cfg,cscale,bscale),g in pp.groupby(['configuration_id','coupling_scale','basal_scale']):
  probmat=g.pivot(index='sample_id',columns='class',values='probability')[CLASSES];pred=probmat.idxmax(axis=1);y=g.drop_duplicates('sample_id').set_index('sample_id').loc[probmat.index,'model']
  general.append({'configuration_id':cfg,'coupling_scale':cscale,'basal_scale':bscale,'classifier':primary_name,'balanced_accuracy':float(__import__('sklearn.metrics').metrics.balanced_accuracy_score(y,pred)),'macro_f1':float(__import__('sklearn.metrics').metrics.f1_score(y,pred,average='macro',zero_division=0)),'n_test_datasets':len(y),'n_test_base_groups':g.base_group_id.nunique(),'status':'held-out parameter configuration; within declared grid'})
 pd.DataFrame(general).to_csv(out/'parameter_generalization_diagnostics.csv',index=False)
 # Refit selected high-information model on train only; validate only selects settings; never touch test for fit.
 from synthetic_benchmark_preliminary_evaluation import _fit_validate,_bootstrap_ci
 meta_hi=md[(md.regime=='A')&(md.condition_id==hi['condition_id'])].reset_index(drop=True);Xhi=tier2.set_index('sample_id').loc[meta_hi.sample_id,cols].replace([np.inf,-np.inf],np.nan)
 tr=meta_hi.split.eq('train').to_numpy();va=meta_hi.split.eq('validation').to_numpy();te=meta_hi.split.eq('test').to_numpy()
 primary,fbest=_fit_validate(Xhi.loc[tr],meta_hi.loc[tr,'model'],Xhi.loc[va],meta_hi.loc[va,'model'],named_seed('transfer_primary_model'))
 model=primary['model'];transfer=[]
 for cond in conditions:
  if cond['condition_id']==hi['condition_id']:continue
  dm=md[(md.regime=='A')&(md.condition_id==cond['condition_id'])].reset_index(drop=True);xt=tier2.set_index('sample_id').loc[dm.sample_id,cols].replace([np.inf,-np.inf],np.nan);test=dm.split.eq('test').to_numpy()
  pred=model.predict(xt.loc[test]);raw=model.predict_proba(xt.loc[test]);mclasses=list(model.named_steps['model'].classes_);p=np.zeros((len(pred),len(CLASSES)))
  for j,z in enumerate(mclasses):p[:,CLASSES.index(z)]=raw[:,j]
  y=dm.loc[test,'model'].to_numpy();g=dm.loc[test,'base_group_id'].to_numpy();sc=_metrics(y,pred,p);lo,hiCI,flo,fhi=_bootstrap_ci(y,pred,p,g,named_seed(f'transfer|{cond["condition_id"]}'))
  transfer.append({'condition_id':cond['condition_id'],'trained_condition_id':hi['condition_id'],'classifier':primary['kind'],'transfer_mode':'train on Tier2 high-info; test degraded cohort without refit',**sc,'balanced_accuracy_ci_low':lo,'balanced_accuracy_ci_high':hiCI,'macro_f1_ci_low':flo,'macro_f1_ci_high':fhi,'n_test_base_groups':int(dm.loc[test,'base_group_id'].nunique()),'condition_tags':cond['condition_tags']})
 pd.DataFrame(transfer).to_csv(out/'degradation_transfer_metrics.csv',index=False)
 # Six prespecified mechanism pairs, under high information plus representative degradation.
 pairconds=[hi,cad30,next(c for c in conditions if c['cadence_s']==1 and c['noise_sd_nm_per_axis']==100 and c['extra_missing_fraction']==0 and c['reporter_tau_s']==60),next(c for c in conditions if c['cadence_s']==1 and c['noise_sd_nm_per_axis']==0 and c['extra_missing_fraction']==.4 and c['reporter_tau_s']==60),next(c for c in conditions if c['cadence_s']==1 and c['noise_sd_nm_per_axis']==0 and c['extra_missing_fraction']==0 and c['reporter_tau_s']==180)]
 pairrows=[]
 for ci,cond in enumerate(pairconds):
  for pi,(a,b) in enumerate(FAMILY_PAIRS):pairrows.append(evaluate_pair(tier2,md,cond['condition_id'],cols,a,b,named_seed(f'pair|{cond["condition_id"]}|{a}|{b}'),regime='A'))
 pd.DataFrame(pairrows).assign(condition_tags=[condition_map[x]['condition_tags'] for x in pd.DataFrame(pairrows).condition_id]).to_csv(out/'pairwise_metrics.csv',index=False)
 # Same held-out groups for modality ablations and activity-only diagnostics.
 subsets={
  'spatial_only':[c for c in cols if c.startswith('spatial_')],
  'transcription_only':[c for c in cols if c.startswith(('transcription_','reporter_','observed_'))],
  'joint':[c for c in cols if not c.startswith('oracle_')],
  'joint_temporal':[c for c in cols if c.startswith(('spatial_acf_','spatial_msd_','reporter_acf_','joint_'))],
  'activity_only':[c for c in cols if c in {'transcription_positive_frame_fraction','transcription_active_locus_fraction','observed_burst_count_per_locus','reporter_mean','reporter_q90'}],
  'activity_excluded':[c for c in cols if c not in {'transcription_positive_frame_fraction','transcription_active_locus_fraction','observed_burst_count_per_locus','reporter_mean','reporter_q90'}]}
 ablation=[]
 for name,cc in subsets.items():
  if not cc:continue
  metr,_,_,sel=evaluate_condition(tier2,md,hi['condition_id'],cc,named_seed(f'ablation|{name}'))
  metr['modality_set']=name;metr['selected_validation_model']=sel['primary_classifier'];ablation.append(metr)
 pd.concat(ablation,ignore_index=True).to_csv(out/'modality_ablation.csv',index=False)
 pd.concat([pd.concat(ablation[i:i+1]) for i in range(len(ablation)) if ablation[i].modality_set.iloc[0] in ['activity_only','activity_excluded']],ignore_index=True).to_csv(out/'activity_diagnostic.csv',index=False)
 # Activity matching is fixed to 0.05 bins and only retains bins with all five families in each split.
 activity_rows=[];hi_meta=md[(md.regime=='A')&(md.condition_id==hi['condition_id'])].merge(tier2[['sample_id','transcription_positive_frame_fraction']],on='sample_id')
 hi_meta['activity_bin']=np.floor(hi_meta.transcription_positive_frame_fraction/.05).clip(upper=19).astype(int)
 shared=set.intersection(*[set(hi_meta.loc[hi_meta.model.eq(m),'activity_bin']) for m in CLASSES])
 for split in ['train','validation','test']:
  q=hi_meta[hi_meta.split.eq(split)];bins=[]
  for bi in sorted(shared):
   z=q[q.activity_bin.eq(bi)];counts=z.groupby('model').base_group_id.nunique()
   if all(counts.get(m,0)>=3 for m in CLASSES):bins.append(bi)
  activity_rows.append({'split':split,'common_activity_bins':'|'.join(map(str,bins)),'n_bins':len(bins),'n_groups_per_class_min':int(q[q.activity_bin.isin(bins)].groupby('model').base_group_id.nunique().min()) if bins else 0,'status':'estimable' if bins else 'not estimable under frozen support rule'})
 pd.DataFrame(activity_rows).to_csv(out/'activity_match_support.csv',index=False)
 eligible_sets=[]
 for split in ['train','validation','test']:
  q=hi_meta[hi_meta.split.eq(split)];ok=[]
  for bi in sorted(shared):
   z=q[q.activity_bin.eq(bi)];counts=z.groupby('model').base_group_id.nunique()
   if all(counts.get(m,0)>=3 for m in CLASSES):ok.append(bi)
  eligible_sets.append(set(ok))
 eligible_bins=set.intersection(*eligible_sets) if eligible_sets else set()
 if eligible_bins:
  matched_ids=hi_meta.loc[hi_meta.activity_bin.isin(eligible_bins),'sample_id'].tolist()
  am,_,_,asel=evaluate_condition(tier2,md,hi['condition_id'],cols,named_seed('activity_matched'),sample_ids=matched_ids)
  am['activity_matching']='observed positive-frame fraction; fixed 0.05 bins with common support';am['matched_bins']='|'.join(map(str,sorted(eligible_bins)));am['selected_validation_model']=asel['primary_classifier'];am.to_csv(out/'activity_matched_metrics.csv',index=False)
 else:
  pd.DataFrame([{'status':'not estimable under frozen support rule','required':'common 0.05-wide frame-positive bins with >=3 base groups per class in train/validation/test'}]).to_csv(out/'activity_matched_metrics.csv',index=False)
 # Label permutation: groupwise label permutations preserve the balanced five-family cohort composition.
 d=meta_hi;X=Xhi;tr=d.split.eq('train').to_numpy();te=d.split.eq('test').to_numpy();groups=d.base_group_id.to_numpy();rng=np.random.default_rng(named_seed('label_permutation',MASTER));permrows=[]
 for r in range(100):
  yperm=d.model.to_numpy().copy()
  for g in np.unique(groups):
   ix=np.flatnonzero(groups==g);yperm[ix]=rng.permutation(yperm[ix])
  modelp=_pipe('logistic',{'C':1.});modelp.fit(X.loc[tr],yperm[tr]);pred=modelp.predict(X.loc[te])
  permrows.append({'permutation':r,'balanced_accuracy':float(__import__('sklearn.metrics').metrics.balanced_accuracy_score(yperm[te],pred)),'chance_baseline':.2,'test_base_groups':int(d.loc[te,'base_group_id'].nunique()),'permutation_unit':'within base group; all derived conditions stay grouped'})
 pd.DataFrame(permrows).to_csv(out/'label_permutation_control.csv',index=False)
 # Exact-equivalence binary tests. Exact observable identity was already audited independently.
 exact_meta=md[md.regime.eq('C_exact')].copy();exact_pair_rows=[]
 for comparison,a,b,_,_ in exact_pairs(registry):
  q=evaluate_pair(tier2,exact_meta,hi['condition_id'],cols,a,b,named_seed(f'exactpair|{comparison}'),regime='C_exact',comparison_id=comparison);q['comparison_id']=comparison
  exact_pair_rows.append(q)
 pd.DataFrame(exact_pair_rows).to_csv(out/'exact_equivalence_pairwise_metrics.csv',index=False)
 # Regime B: quantify original marginal gates per simulated cohort; these vectors remain uncalibrated.
 B=md[(md.regime=='B')&(md.condition_id==condB['condition_id'])].merge(tier2,on='sample_id',suffixes=('','_feature'))
 targets=target;dyn={int(round(z['lag_seconds'])):z for z in targets['dynamics']};event=targets['events'];duration_target=event['duration_quantiles_s'];ibi_target=event['interburst_quantiles_s']
 gate_rows=[]
 for modelname,g in B.groupby('model'):
  for _,row in g.iterrows():
   qerr=np.sqrt(np.mean([(row.spatial_distance_q10_um-targets['distance_quantiles_um']['0.1'])**2,(row.spatial_distance_q25_um-targets['distance_quantiles_um']['0.25'])**2,(row.spatial_distance_median_um-targets['distance_quantiles_um']['0.5'])**2,(row.spatial_distance_q75_um-targets['distance_quantiles_um']['0.75'])**2,(row.spatial_distance_q90_um-targets['distance_quantiles_um']['0.9'])**2]))
   ae=[];me=[]
   for lag in [30,60,120,300]:ae.append((row[f'spatial_acf_{lag}s']-dyn[lag]['acf'])**2);me.append((row[f'spatial_msd_{lag}s_um2']-dyn[lag]['msd_um2'])**2)
   durrel=np.mean([abs(row.observed_burst_duration_q25_s-duration_target['0.25'])/duration_target['0.25'],abs(row.observed_burst_duration_median_s-duration_target['0.5'])/duration_target['0.5'],abs(row.observed_burst_duration_q75_s-duration_target['0.75'])/duration_target['0.75']]) if np.isfinite(row.observed_burst_duration_median_s) else np.inf
   checks={'distance_mean':abs(row.spatial_distance_mean_um-targets['distance_mean_um'])<=.02,'distance_quantiles':qerr<=.03,'between_locus_variation':abs(row.spatial_between_locus_mean_sd_um-targets['between_locus_mean_distance_sd_um'])/targets['between_locus_mean_distance_sd_um']<=.2,
     'active_locus_fraction':abs(row.transcription_active_locus_fraction-targets['active_locus_fraction'])<=.05,'frame_positive_constraint':abs(row.transcription_positive_frame_fraction-targets['frame_positive_fraction'])<=.005,
     'acf':np.sqrt(np.mean(ae))<=.10,'msd':np.sqrt(np.mean(me))<=.003,'burst_duration':durrel<=.25,
     'interburst':np.isfinite(row.observed_interburst_median_s) and abs(row.observed_interburst_median_s-ibi_target['0.5'])/ibi_target['0.5']<=.30}
   vals={'distance_mean':row.spatial_distance_mean_um,'distance_quantiles_rmse_um':qerr,'between_locus_variation':row.spatial_between_locus_mean_sd_um,'active_locus_fraction':row.transcription_active_locus_fraction,'frame_positive_fraction':row.transcription_positive_frame_fraction,'acf_rmse':np.sqrt(np.mean(ae)),'msd_rmse_um2':np.sqrt(np.mean(me)),'burst_duration_mean_relative_error':durrel,'interburst_median_s':row.observed_interburst_median_s}
   target_values={'distance_mean':targets['distance_mean_um'],'distance_quantiles':np.nan,'between_locus_variation':targets['between_locus_mean_distance_sd_um'],'active_locus_fraction':targets['active_locus_fraction'],'frame_positive_constraint':targets['frame_positive_fraction'],'acf':np.nan,'msd':np.nan,'burst_duration':np.nan,'interburst':ibi_target['0.5']}
   for gate,ok in checks.items():
    sim_key=REGIME_B_SIMULATED_VALUE_KEYS.get(gate,gate)
    gate_rows.append({'model':modelname,'base_group_id':row.base_group_id,'gate':gate,'pass':bool(ok),'simulated_value':vals[sim_key],'empirical_target':target_values[gate],'interpretation':'empirically motivated, not empirically calibrated'})
 gates=pd.DataFrame(gate_rows);gates.to_csv(out/'regime_B_empirical_target_comparison.csv',index=False)
 # Paired feature differences and grouped uncertainty for Regime C near-degeneracy.
 near=pd.DataFrame(features).merge(md[['sample_id','model','regime','base_group_id','comparison_id','coupling_multiplier','condition_id']],on='sample_id',how='left',suffixes=('','_meta'))
 near=near[near.regime.isin(['C_near','C_short_memory'])]
 near_rows=[];selected_features=['spatial_distance_mean_um','spatial_acf_30s','transcription_positive_frame_fraction','transcription_active_locus_fraction','reporter_q90','joint_paired_distance_difference_mean_nm','observed_burst_duration_median_s']
 for (regime,comp,factor,condid,group),g in near.groupby(['regime','comparison_id','coupling_multiplier','condition_id','base_group_id'],dropna=False):
  if regime=='C_short_memory':a,b='M1','M3'
  elif comp=='M1_vs_M0':a,b='M0','M1'
  elif comp=='M2a_vs_M0':a,b='M0','M2a'
  elif comp=='M2b_vs_M2a':a,b='M2a','M2b'
  else:a,b='M0','M3'
  if not {a,b}.issubset(set(g.model)):continue
  ra=g[g.model.eq(a)].iloc[0];rb=g[g.model.eq(b)].iloc[0]
  for feat in selected_features:
   if feat in ra and feat in rb and np.isfinite(ra[feat]) and np.isfinite(rb[feat]):near_rows.append({'regime':regime,'comparison_id':comp,'coupling_multiplier':factor,'condition_id':condid,'base_group_id':group,'feature':feat,'difference_b_minus_a':float(rb[feat]-ra[feat]),'model_a':a,'model_b':b})
 near_df=pd.DataFrame(near_rows);near_summary=[]
 for keys,g in near_df.groupby(['regime','comparison_id','coupling_multiplier','condition_id','feature']):
  x=g.difference_b_minus_a.to_numpy(float);rng=np.random.default_rng(named_seed('|'.join(map(str,keys)),MASTER));boot=np.mean(rng.choice(x,(1000,len(x)),replace=True),axis=1)
  near_summary.append(dict(zip(['regime','comparison_id','coupling_multiplier','condition_id','feature'],keys),n_paired_groups=len(x),mean_difference=float(x.mean()),sd_paired=float(x.std(ddof=1)) if len(x)>1 else np.nan,ci95_low=float(np.quantile(boot,.025)),ci95_high=float(np.quantile(boot,.975))))
 pd.DataFrame(near_summary).to_csv(out/'near_degeneracy.csv',index=False)
 # Sample-size precision; raw per-locus observations remain in memory only.
 size_rows=[]
 size_meta=md[md.regime.eq('A')].merge(tier2[['sample_id']+cols],on='sample_id')
 for nloc,g in pd.concat([size_meta[size_meta.base_group_id.str.contains('b90_c100')&size_meta.condition_id.eq(hi['condition_id'])].assign(sample_size=24),md[md.regime.eq('A_sample_size')].merge(tier2,on='sample_id').assign(sample_size=lambda x:x.n_loci)],ignore_index=True).groupby(['model','sample_size']):
  for feat in ['spatial_distance_mean_um','spatial_acf_30s','transcription_positive_frame_fraction','transcription_active_locus_fraction','reporter_q90','joint_paired_distance_difference_mean_nm']:
   z=g[feat].dropna().to_numpy(float)
   size_rows.append({'model':nloc[0],'sample_size_loci':nloc[1],'feature':feat,'n_cohorts':len(z),'mean':float(np.mean(z)) if len(z) else np.nan,'sd_across_cohorts':float(np.std(z,ddof=1)) if len(z)>1 else np.nan,'interpretation':'synthetic cohort-size sensitivity; no frame-level pseudoreplication'})
 pd.DataFrame(size_rows).to_csv(out/'sample_size_sensitivity.csv',index=False)
 # Feature support & required execution tests.
 feature_summary=sd.groupby(['regime','condition_id']).agg(n_samples=('sample_id','count'),mean_frame_rows=('frame_rows','mean'),mean_transcription_records=('transcription_records','mean'),mean_valid_spatial_observations=('valid_spatial_observations','mean'),mean_positive_records=('positive_frame_records','mean'),mean_negative_records=('negative_frame_records','mean'),mean_paired_loci=('paired_loci','mean'),mean_candidate_bursts=('candidate_bursts','mean')).reset_index()
 feature_summary.to_csv(out/'feature_support_summary.csv',index=False)
 # Existing requested filename alias for compact supports.
 feature_summary.to_csv(out/'feature_support_summary.csv',index=False)
 pd.DataFrame(exact_audit).to_csv(out/'exact_equivalence_audit.csv',index=False)
 # Figures are generated only from the completed result tables.
 from synthetic_benchmark_preliminary_visualization import make_figures
 make_figures(OUT,FIG)
 # Automated invariant/split/output tests.
 test=subprocess.run([sys.executable,'-m','unittest','scripts.test_synthetic_benchmark_preliminary','-v'],cwd=ROOT,capture_output=True,text=True)
 (out/'automated_tests.txt').write_text(test.stdout+'\n'+test.stderr)
 if test.returncode:raise RuntimeError('Phase 5.4 tests failed; see automated_tests.txt')
 source_after=sha(RAW);source_unchanged=source_after==manifest['source_sha256_before']
 (out/'source_hash_verification.json').write_text(json.dumps({'before':manifest['source_sha256_before'],'after':source_after,'unchanged':source_unchanged},indent=2))
 if not source_unchanged:raise RuntimeError('Raw source changed during Phase 5.4')
 expected=json.loads((PRO/'expected_outputs.json').read_text());missing=[p for p in expected['results'] if not (out/p).is_file() or (out/p).stat().st_size==0]
 if missing:raise RuntimeError(f'missing required result files: {missing}')
 schemas=expected.get('required_columns',{})
 schema_errors=[]
 for filename,required in schemas.items():
  got=set(pd.read_csv(out/filename,nrows=0).columns);absent=sorted(set(required)-got)
  if absent:schema_errors.append(f'{filename}: missing columns {absent}')
 if schema_errors:raise RuntimeError(f'required output schema validation failed: {schema_errors}')
 png=list(fig.glob('*.png'));svg=list(fig.glob('*.svg'))
 expected_stems=expected['figures']
 if sorted(p.stem for p in png)!=sorted(expected_stems) or sorted(p.stem for p in svg)!=sorted(expected_stems):raise RuntimeError('PNG/SVG figure filenames do not match frozen expected stems')
 scripts_after={str(p.relative_to(ROOT)):sha(p) for p in script_paths};protocol_after={str(p.relative_to(ROOT)):sha(p) for p in [PRO/'PHASE_5_4_PROTOCOL.md',PRO/'frozen_settings.json',PRO/'feature_registry.json',PRO/'expected_outputs.json']}
 manifest.update({'status':'completed','runtime_seconds':time.time()-start,'source_sha256_after':source_after,'source_unchanged':source_unchanged,'script_hashes_after':scripts_after,'protocol_hashes_after':protocol_after,
   'scripts_unchanged_during_run':manifest['script_hashes_before']==scripts_after,'protocol_unchanged_during_run':manifest['protocol_hashes_before']==protocol_after,'test_status':'passed','test_count':sum(line.strip().startswith('test_') for line in (test.stdout+'\n'+test.stderr).splitlines()),'required_output_validation':'passed',
   'n_feature_rows':len(fd),'n_metadata_rows':len(md),'n_independent_A_base_groups':int(md[md.regime.eq('A')].base_group_id.nunique()),'n_parameter_configurations_A':int(md[md.regime.eq('A')].configuration_id.nunique()),
   'n_conditions':len(conditions),'n_combined_conditions':sum('combined_grid' in c['condition_tags'] for c in conditions),'figure_counts':{'png':len(png),'svg':len(svg)},'boundary_numerical_check':'passed at 0.5 s for all metrics' if not restrict_to_quarter else '0.5 s failed or inconclusive; all Regime A families restricted to 0.25 s','admitted_regime_A_step_s':admitted_dt,'external_validation_started':False,
   'classifier_feature_policy':'only numeric permitted observable features from feature_registry.json; IDs and all private metadata excluded','classifier_methods':['majority','stratified random','regularized multinomial logistic','Random Forest','HistGradientBoosting'],
   'interpretation':'synthetic mechanism recoverability under declared hypotheses only; not empirical mechanism identification'})
 (out/'execution_manifest.json').write_text(json.dumps(manifest,indent=2))
 print('Phase 5.4 synthetic benchmark complete; no Phase 5.5 work started.')

if __name__=='__main__':main()
