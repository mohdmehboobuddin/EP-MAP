"""Cohort generation and dependence-aware analyses for Phase 5.4B."""
from __future__ import annotations
import sys,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import balanced_accuracy_score, f1_score,precision_recall_fscore_support,confusion_matrix
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from synthetic_benchmark_preliminary_generation import named_seed,params_from_registry,shared_spatial_path,common_streams,simulate_observable
from synthetic_benchmark_preliminary_observation import build_conditions,apply_observation
from synthetic_benchmark_preliminary_features import extract_features,feature_columns
from synthetic_benchmark_preliminary_evaluation import CLASSES,evaluate_condition,evaluate_pair,audit_splits,_pipe,_metrics

def expanded_conditions():
 old=json.loads((ROOT/'protocols/synthetic_benchmark/frozen_settings.json').read_text());allc=build_conditions(old);out=[]
 for c in allc:
  cad=int(c['cadence_s']);noise=float(c['noise_sd_nm_per_axis']);miss=float(c['extra_missing_fraction']);tau=float(c['reporter_tau_s']);pat=c['missingness_pattern']
  base=(cad==1 and noise==0 and miss==0 and tau==60 and pat=='uniform')
  inc=(noise==0 and miss==0 and tau==60 and cad in [1,30,120,300])
  inn=(cad==1 and miss==0 and tau==60 and noise in [0,50,100,200] and pat=='uniform')
  inm=(cad==1 and noise==0 and tau==60 and miss in [0,.2,.4] and pat=='uniform')
  intau=(cad==1 and noise==0 and miss==0 and tau in [30,60,120,180] and pat=='uniform')
  comb=(tau==60 and pat=='uniform' and (cad,noise,miss) in [(30,100.,.4),(120,100.,.4),(300,100.,.4)])
  if base or inc or inn or inm or intau or comb:out.append(c)
 return out

def _model_params(registry,coupling,basal):
 return {m:params_from_registry(m,registry,coupling,basal) for m in CLASSES}

def simulate_group(registry,group,models=None,n_loci=24,coupling=1.,basal=1.,dt=.25,burn=600.,window=1800.,sigma=.2,shared_rates=None):
 models=CLASSES if models is None else list(models);p={m:params_from_registry(m,registry,coupling,basal) for m in models}
 if shared_rates:
  for z in p.values():z.update({'k0_per_s':shared_rates['k0_per_s'],'koff_per_s':shared_rates['koff_per_s'],'lambda_init_per_s':shared_rates['lambda_init_per_s']})
 rng=np.random.default_rng(named_seed(f'{group}|shared_random_stream'))
 mult=np.exp(rng.normal(-.5*sigma*sigma,sigma,n_loci)) if sigma else np.ones(n_loci)
 for z in p.values():z['_locus_multipliers']=mult;z['sigma_locus_lognormal']=sigma;z['sigma_locus']=sigma
 x,batches=shared_spatial_path(n_loci,p.get('M0',next(iter(p.values()))),registry,rng,dt,burn,window)
 streams=common_streams(n_loci,burn+window,p,rng,mult)
 spatial_hash=hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()
 stream_hash=hashlib.sha256(b''.join(np.ascontiguousarray(s[k]).view(np.uint8).tobytes() for s in streams for k in ['promoter_t','promoter_u','hub_t','hub_u','init_t','init_u'])).hexdigest()
 bases={m:simulate_observable(m,z,x,streams,dt,dt,burn,window,threshold=.5) for m,z in p.items()}
 return bases,{'batch_assignments':batches,'locus_multipliers':mult,'parameters':p,'spatial_path_sha256':spatial_hash,'common_event_stream_sha256':stream_hash}

def extract_rows(bases,conditions,group,metadata,features,supports,configuration,split,regime='A_expanded'):
 for model,base in bases.items():
  for cond in conditions:
   obs=apply_observation(base,cond,group,41769);f,s=extract_features(obs,float(cond['cadence_s']))
   sid=hashlib.sha256(f'41769|{regime}|{group}|{model}|{cond["condition_id"]}'.encode()).hexdigest()[:24]
   features.append({'sample_id':sid,**f})
   metadata.append({'sample_id':sid,'model':model,'regime':regime,'base_group_id':group,'configuration_id':configuration['configuration_id'],'condition_id':cond['condition_id'],'split':split,
      'coupling_scale':configuration.get('coupling_scale',np.nan),'basal_scale':configuration.get('basal_scale',np.nan),'comparison_id':configuration.get('comparison_id',''),
      'activity_candidate':configuration.get('activity_candidate',''),'n_loci':obs['n_loci'],'frame_rows':obs['frame_rows'],'transcription_records':obs['transcription_records'],
      'valid_spatial_observations':obs['valid_spatial_observations'],'realized_additional_missing_fraction':obs['realized_additional_missing_fraction']})
   supports.append({'sample_id':sid,'regime':regime,'condition_id':cond['condition_id'],**s})

def generate_expanded(registry,settings):
 conditions=expanded_conditions();features=[];meta=[];supports=[];nuisance=[]
 cfgs=[]
 for c in settings['expanded_regime_A']['coupling_scales']:
  for b in settings['expanded_regime_A']['basal_scales']:cfgs.append((float(c),float(b),f'X_c{int(round(c*100)):03d}_b{int(round(b*100)):03d}'))
 for c,b,cid in cfgs:
  if c in settings['expanded_regime_A']['train_coupling_scales']:split='train';nrep=settings['expanded_regime_A']['train_replicates_per_configuration']
  elif c in settings['expanded_regime_A']['validation_coupling_scales']:split='validation';nrep=settings['expanded_regime_A']['validation_replicates_per_configuration']
  else:split='test';nrep=settings['expanded_regime_A']['test_replicates_per_configuration']
  for rep in range(nrep):
   group=f'{cid}_r{rep:02d}';bases,simmeta=simulate_group(registry,group,coupling=c,basal=b,n_loci=settings['expanded_regime_A']['loci_per_cohort'],dt=settings['expanded_regime_A']['dt_s'],burn=settings['expanded_regime_A']['burnin_s'],window=settings['expanded_regime_A']['window_s'],sigma=settings['expanded_regime_A']['sigma_locus_lognormal'])
   nuisance.append({'base_group_id':group,'configuration_id':cid,'coupling_scale':c,'basal_scale':b,'shared_spatial_path_sha256':simmeta['spatial_path_sha256'],'shared_common_event_stream_sha256':simmeta['common_event_stream_sha256'],'same_path_and_streams_for_all_families':True,'integration_step_s':.25})
   extract_rows(bases,conditions,group,meta,features,supports,{'configuration_id':cid,'coupling_scale':c,'basal_scale':b},split)
   if rep==nrep-1:print(f'Expanded config completed {cid} ({split}; {nrep} cohorts)')
 fd=pd.DataFrame(features);md=pd.DataFrame(meta);sd=pd.DataFrame(supports);nd=pd.DataFrame(nuisance)
 md['regime']='A'
 return fd,md,sd,conditions,nd

def hierarchical_bootstrap(diffs,configs,seed,nboot=2000):
 """Resample test parameter configurations, then paired cohort groups within each."""
 x=np.asarray(diffs,float);cfg=np.asarray(configs).astype(str);ok=np.isfinite(x);x=x[ok];cfg=cfg[ok]
 u=np.unique(cfg)
 if len(u)<2:return {'estimate':float(np.mean(x)) if len(x) else np.nan,'ci_low':np.nan,'ci_high':np.nan,'n_configurations':len(u),'n_groups':len(x),'status':'configuration bootstrap not estimable (<2 configs)'}
 ix={c:np.flatnonzero(cfg==c) for c in u};rng=np.random.default_rng(seed);out=[]
 for _ in range(nboot):
  cs=rng.choice(u,len(u),replace=True);vals=[]
  for c in cs:
   gi=ix[c];vals.extend(x[rng.choice(gi,len(gi),replace=True)])
  out.append(float(np.mean(vals)))
 return {'estimate':float(np.mean(x)),'ci_low':float(np.quantile(out,.025)),'ci_high':float(np.quantile(out,.975)),'n_configurations':len(u),'n_groups':len(x),'status':'hierarchical bootstrap'}

def group_bootstrap(x,seed,nboot=2000):
 x=np.asarray(x,float);x=x[np.isfinite(x)]
 if not len(x):return (np.nan,np.nan,np.nan)
 rng=np.random.default_rng(seed);v=np.mean(rng.choice(x,(nboot,len(x)),replace=True),axis=1)
 return (float(x.mean()),float(np.quantile(v,.025)),float(np.quantile(v,.975)))

def evaluate_pair_hierarchical(features,meta,condition_id,cols,a,b,comparison_id=None,seed=41769,nboot=2000):
 d=meta[(meta.regime.isin(['A','C_exact']))&(meta.condition_id==condition_id)&meta.model.isin([a,b])].copy().reset_index(drop=True)
 if comparison_id is not None:d=d[d.comparison_id.eq(comparison_id)].copy().reset_index(drop=True)
 x=features.set_index('sample_id').loc[d.sample_id,cols].replace([np.inf,-np.inf],np.nan);tr=d.split.eq('train').to_numpy();va=d.split.eq('validation').to_numpy();te=d.split.eq('test').to_numpy();labs=[a,b]
 candidates=[]
 for c in [.1,1.,10.]:
  model=Pipeline([('imputer',SimpleImputer(strategy='median',keep_empty_features=True)),('scale',StandardScaler()),('model',LogisticRegression(C=c,max_iter=2000))]);model.fit(x.loc[tr],d.loc[tr,'model']);vp=model.predict(x.loc[va]);score=f1_score(d.loc[va,'model'],vp,labels=labs,average='macro',zero_division=0);candidates.append((score,c,model))
 _,c,model=max(candidates,key=lambda z:z[0]);pred=model.predict(x.loc[te]);truth=d.loc[te,'model'].to_numpy();test=d.loc[te].copy();test['correct']=pred==truth
 per=test.groupby('base_group_id').correct.mean();cfg=test.drop_duplicates('base_group_id').set_index('base_group_id').configuration_id.astype(str).reindex(per.index).to_numpy()
 gb=group_bootstrap(per.to_numpy(),seed,nboot);hb=hierarchical_bootstrap(per.to_numpy(),cfg,seed+1,nboot)
 pr,re,f1,_=precision_recall_fscore_support(truth,pred,labels=labs,zero_division=0);cm=confusion_matrix(truth,pred,labels=labs)
 return {'condition_id':condition_id,'comparison':f'{a}_vs_{b}','comparison_id':comparison_id or '', 'classifier':'regularized_logistic','C':c,'validation_macro_f1':max(z[0] for z in candidates),
  'balanced_accuracy':float(balanced_accuracy_score(truth,pred)),'macro_f1':float(f1_score(truth,pred,labels=labs,average='macro',zero_division=0)),
  'precision_a':float(pr[0]),'precision_b':float(pr[1]),'recall_a':float(re[0]),'recall_b':float(re[1]),'confusion_a_a':int(cm[0,0]),'confusion_a_b':int(cm[0,1]),'confusion_b_a':int(cm[1,0]),'confusion_b_b':int(cm[1,1]),
  'group_ci_low':gb[1],'group_ci_high':gb[2],'hierarchical_ci_low':hb['ci_low'],'hierarchical_ci_high':hb['ci_high'],'n_test_groups':len(per),'n_test_configurations':hb['n_configurations'],'n_test_datasets':len(truth),'chance_baseline':.5}

def _pred_group_frame(probs,meta,condition,classifier):
 q=probs[(probs.condition_id==condition)&(probs.classifier==classifier)].copy()
 piv=q.pivot(index='test_sample_id',columns='class',values='probability').reindex(columns=CLASSES)
 pred=piv.idxmax(axis=1).rename('predicted_model').reset_index().rename(columns={'test_sample_id':'sample_id'})
 truth=q.drop_duplicates('test_sample_id')[['test_sample_id','true_model']].rename(columns={'test_sample_id':'sample_id'})
 z=pred.merge(truth,on='sample_id').merge(meta[['sample_id','base_group_id','configuration_id','model']],on='sample_id')
 z['correct']=(z.predicted_model==z.true_model).astype(float)
 return z

def paired_differences(metrics,probs,meta,conditions,seed=41769):
 chosen=metrics[metrics.selected_on_validation.astype(bool)][['condition_id','classifier']]
 res=[];bycond={c['condition_id']:c for c in conditions}
 high=next(c['condition_id'] for c in conditions if c['cadence_s']==1 and c['noise_sd_nm_per_axis']==0 and c['extra_missing_fraction']==0 and c['reporter_tau_s']==60)
 predmap={}
 for _,r in chosen.iterrows():predmap[r.condition_id]=_pred_group_frame(probs,meta,r.condition_id,r.classifier)
 h=predmap[high].groupby('base_group_id').correct.mean()
 for cid,p in predmap.items():
  if cid==high:continue
  d=p.groupby('base_group_id').correct.mean().subtract(h,fill_value=np.nan).dropna()
  cfg=meta.drop_duplicates('base_group_id').set_index('base_group_id').configuration_id
  cids=cfg.reindex(d.index).astype(str).to_numpy();mean,lo,hi=group_bootstrap(d.to_numpy(),named_seed(f'paired-deg|{cid}',seed));hier=hierarchical_bootstrap(d.to_numpy(),cids,named_seed(f'hier-deg|{cid}',seed))
  c=bycond[cid]
  res.append({'condition_id':cid,'cadence_s':c['cadence_s'],'noise_sd_nm_per_axis':c['noise_sd_nm_per_axis'],'additional_missing_fraction':c['extra_missing_fraction'],'reporter_tau_s':c['reporter_tau_s'],
   'contrast':'condition matched minus high-information','mean_difference_balanced_accuracy':mean,'group_boot_ci_low':lo,'group_boot_ci_high':hi,'hier_boot_ci_low':hier['ci_low'],'hier_boot_ci_high':hier['ci_high'],'n_test_groups':hier['n_groups'],'n_test_configurations':hier['n_configurations'],
   'classifier_condition':cid,'bootstrap_replicates':2000})
 return pd.DataFrame(res),predmap

def activity_pilot(registry,settings,high_condition):
 rows=[];cands=settings['activity_matching']['candidates'];n=settings['activity_matching']['pilot_loci']
 for cand in cands:
  rates={k:cand[k] for k in ['k0_per_s','koff_per_s','lambda_init_per_s']};scale=float(cand['coupling_scale'])
  for rep in range(settings['activity_matching']['pilot_replicates_per_candidate']):
   group=f'PILOT_{cand["id"]}_r{rep:02d}';bases,_=simulate_group(registry,group,n_loci=n,coupling=scale,basal=1.,dt=.25,burn=600.,window=1800.,sigma=.2,shared_rates=rates)
   for model,base in bases.items():
    obs=apply_observation(base,high_condition,group,41769);f,_=extract_features(obs,1.)
    rows.append({'candidate_id':cand['id'],'replicate':rep,'base_group_id':group,'model':model,'coupling_scale':scale,'k0_per_s':rates['k0_per_s'],'koff_per_s':rates['koff_per_s'],'lambda_init_per_s':rates['lambda_init_per_s'],
      'frame_positive_fraction':f['transcription_positive_frame_fraction'],'active_locus_fraction':f['transcription_active_locus_fraction'],'mechanism_coupling_nonzero':scale>0})
  print(f'Activity-matching pilot completed {cand["id"]}')
 pilot=pd.DataFrame(rows);decision=choose_activity_candidate(pilot,settings['activity_matching']);return pilot,decision

def choose_activity_candidate(pilot,design):
 summary=pilot.groupby(['candidate_id','model']).agg(frame_mean=('frame_positive_fraction','mean'),active_mean=('active_locus_fraction','mean'),frame_sd=('frame_positive_fraction','std'),active_sd=('active_locus_fraction','std')).reset_index()
 cand=[]
 for cid,g in summary.groupby('candidate_id'):
  frange=float(g.frame_mean.max()-g.frame_mean.min());arange=float(g.active_mean.max()-g.active_mean.min())
  ok=(frange<=design['frame_positive_range_max'] and arange<=design['active_locus_range_max'] and g.frame_mean.between(*design['frame_positive_mean_range']).all() and g.active_mean.between(*design['active_locus_mean_range']).all())
  score=frange/design['frame_positive_range_max']+arange/design['active_locus_range_max']
  cand.append({'candidate_id':cid,'frame_range':frange,'active_locus_range':arange,'eligibility_score':score,'five_family_eligible':bool(ok),'mean_frame_min':float(g.frame_mean.min()),'mean_frame_max':float(g.frame_mean.max()),'mean_active_min':float(g.active_mean.min()),'mean_active_max':float(g.active_mean.max())})
 eligible=[c for c in cand if c['five_family_eligible']]
 selected=sorted(eligible,key=lambda c:(c['eligibility_score'],int(c['candidate_id'][2:])))[0]['candidate_id'] if eligible else None
 pair_rows=[]
 for pair in [('M1','M3'),('M2b','M3')]:
  for cid,g in summary.groupby('candidate_id'):
   z=g[g.model.isin(pair)].set_index('model');fr=abs(float(z.loc[pair[0],'frame_mean']-z.loc[pair[1],'frame_mean']));ar=abs(float(z.loc[pair[0],'active_mean']-z.loc[pair[1],'active_mean']))
   pair_rows.append({'pair':f'{pair[0]}_vs_{pair[1]}','candidate_id':cid,'frame_difference':fr,'active_difference':ar,'eligible':bool(fr<=design['frame_positive_range_max'] and ar<=design['active_locus_range_max'] and z.frame_mean.between(*design['frame_positive_mean_range']).all() and z.active_mean.between(*design['active_locus_mean_range']).all())})
 pairs=pd.DataFrame(pair_rows);pair_decisions={}
 for pair,g in pairs.groupby('pair'):
  q=g[g.eligible].sort_values(['frame_difference','active_difference','candidate_id']);pair_decisions[pair]=None if q.empty else q.iloc[0].candidate_id
 return {'summary_rows':summary.to_dict('records'),'candidate_diagnostics':cand,'five_family_candidate':selected,'pairwise_candidates':pair_decisions,'pairwise_diagnostics':pair_rows,'selection_rule':'pilot activity means only; no classifier or joint spatial-transcription metrics examined','status':'five-family match selected' if selected else ('pairwise matches available' if any(pair_decisions.values()) else 'no prespecified activity-matched candidate qualifies')}

def activity_overlap(pilot):
 rows=[]
 for cand,g in pilot.groupby('candidate_id'):
  for var in ['frame_positive_fraction','active_locus_fraction']:
   by={m:g.loc[g.model.eq(m),var].to_numpy(float) for m in CLASSES}
   lo=max(float(np.min(v)) for v in by.values());hi=min(float(np.max(v)) for v in by.values())
   bins=np.linspace(0,1,21);hist={m:np.histogram(v,bins=bins)[0]/max(len(v),1) for m,v in by.items()}
   # Mean pairwise Jensen-Shannon divergence on fixed 0.05 bins.
   js=[]
   for i,a in enumerate(CLASSES):
    for b in CLASSES[i+1:]:
     x=hist[a];y=hist[b];mid=(x+y)/2
     def kl(u,v):
      mask=u>0;return float(np.sum(u[mask]*np.log2(u[mask]/v[mask])))
     js.append(.5*kl(x,mid)+.5*kl(y,mid))
   rows.append({'candidate_id':cand,'activity_variable':var,'common_empirical_range_low':lo,'common_empirical_range_high':hi,'has_range_overlap':bool(hi>=lo),'mean_pairwise_js_divergence_bits':float(np.mean(js)),
     'mean_min':float(g.groupby('model')[var].mean().min()),'mean_max':float(g.groupby('model')[var].mean().max()),'n_pilot_groups_per_family':int(g.base_group_id.nunique())})
 return pd.DataFrame(rows)
