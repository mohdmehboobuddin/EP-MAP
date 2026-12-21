"""Grouped, training-only preprocessing and dataset-level classifier evaluation."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (balanced_accuracy_score, f1_score, precision_recall_fscore_support,
                             confusion_matrix, log_loss, roc_auc_score)

CLASSES=['M0','M1','M2a','M2b','M3']
FAMILY_ORDER=['logistic','random_forest','hist_gradient_boosting']

def create_split(meta):
    m=meta.copy();m['split']='descriptive'
    a=m.regime.eq('A')
    m.loc[a&m.coupling_scale.isin([.8,1.,1.2]),'split']='train'
    m.loc[a&m.coupling_scale.eq(.9),'split']='validation'
    m.loc[a&m.coupling_scale.eq(1.1),'split']='test'
    c=m.regime.eq('C_exact')
    if c.any() and 'comparison_id' in m.columns:
        for comp,g in m[c].groupby('comparison_id'):
            groups=sorted(g.base_group_id.unique())
            assign={**{x:'train' for x in groups[:6]},**{x:'validation' for x in groups[6:8]},**{x:'test' for x in groups[8:10]}}
            m.loc[g.index,'split']=g.base_group_id.map(assign)
    # Near-degeneracy is descriptive by predeclared coupling factor; not used to tune classifiers.
    return m

def audit_splits(meta):
    problems=[]
    for k,g in meta.groupby('base_group_id'):
        if g.split.nunique()!=1:problems.append(f'base_group_id crosses partitions: {k}')
    a=meta[meta.regime.eq('A')]
    for k,g in a.groupby('configuration_id'):
        if g.split.nunique()!=1:problems.append(f'parameter configuration crosses partitions: {k}')
    # Related model labels and every observation version must remain in one base group.
    if meta.duplicated(['sample_id','condition_id']).any():problems.append('duplicate sample/condition metadata key')
    counts=meta.drop_duplicates('base_group_id').groupby(['regime','split']).size()
    # JSON object keys cannot be tuples; encode the pair explicitly for stable manifests.
    group_partition_counts={f'{regime}|{split}':int(n) for (regime,split),n in counts.items()}
    return {'passed':not problems,'problems':problems,'n_groups':int(meta.base_group_id.nunique()),
            'group_partition_counts':group_partition_counts}

def feature_names(df):
    return [c for c in df.columns if c not in {'sample_id'} and pd.api.types.is_numeric_dtype(df[c])]

def _pipe(kind,params):
    imp=SimpleImputer(strategy='median',keep_empty_features=True)
    if kind=='logistic':return Pipeline([('imputer',imp),('scale',StandardScaler()),('model',LogisticRegression(C=params['C'],max_iter=2000,solver='lbfgs'))])
    if kind=='random_forest':return Pipeline([('imputer',imp),('model',RandomForestClassifier(n_estimators=200,max_depth=params['max_depth'],min_samples_leaf=params['min_samples_leaf'],class_weight=None,n_jobs=1,random_state=params['seed']))])
    return Pipeline([('imputer',imp),('model',HistGradientBoostingClassifier(max_iter=100,learning_rate=params['learning_rate'],max_leaf_nodes=params['max_leaf_nodes'],l2_regularization=1.,random_state=params['seed']))])

def _candidates(seed):
    out=[('logistic',{'C':c}) for c in [.1,1.,10.]]
    out += [('random_forest',{'max_depth':d,'min_samples_leaf':l,'seed':seed}) for d,l in [(4,2),(None,2),(None,4)]]
    out += [('hist_gradient_boosting',{'learning_rate':lr,'max_leaf_nodes':nodes,'seed':seed}) for lr,nodes in [(.05,7),(.1,15)]]
    return out

def _metrics(y,pred,proba,classes=CLASSES):
    pr,re,f1,_=precision_recall_fscore_support(y,pred,labels=classes,zero_division=0)
    d={'balanced_accuracy':float(balanced_accuracy_score(y,pred)),'macro_f1':float(f1_score(y,pred,labels=classes,average='macro',zero_division=0)),
       'log_loss':float(log_loss(y,proba,labels=classes)) if proba is not None else np.nan,
       'multiclass_brier':float(np.mean(np.sum((proba-np.eye(len(classes))[pd.Categorical(y,categories=classes).codes])**2,axis=1))) if proba is not None else np.nan,
       'n_test_datasets':len(y)}
    for i,c in enumerate(classes):d[f'precision_{c}']=float(pr[i]);d[f'recall_{c}']=float(re[i]);d[f'f1_{c}']=float(f1[i])
    if proba is not None:
        for a,b in [('M0','M1'),('M0','M2a'),('M1','M2b'),('M1','M3'),('M2a','M2b'),('M2b','M3')]:
            ix=np.isin(y,[a,b]);
            if ix.sum() and set(y[ix])=={a,b}:
                ci=classes.index(b);d[f'auroc_{a}_vs_{b}']=float(roc_auc_score((np.asarray(y)[ix]==b).astype(int),proba[ix,ci]))
    return d

def _fit_validate(Xtr,ytr,Xv,yv,seed,classes=CLASSES):
    candidates=[]
    for kind,params in _candidates(seed):
        model=_pipe(kind,params);model.fit(Xtr,ytr);pred=model.predict(Xv)
        candidates.append({'kind':kind,'params':params,'val_macro_f1':float(f1_score(yv,pred,labels=classes,average='macro',zero_division=0)),'model':model})
    # Candidate winner within family, selected only on validation; explicit tie order.
    family_best={}
    for c in candidates:
        if c['kind'] not in family_best or c['val_macro_f1']>family_best[c['kind']]['val_macro_f1']:
            family_best[c['kind']]=c
    primary=max(family_best.values(),key=lambda c:(c['val_macro_f1'],-FAMILY_ORDER.index(c['kind'])))
    return primary,family_best

def _bootstrap_ci(y,pred,proba,groups,seed,nboot=1000):
    groups=np.asarray(groups);uniq=np.unique(groups);rng=np.random.default_rng(seed);vals=[]
    gy=np.asarray(y);gp=np.asarray(pred);gpr=None if proba is None else np.asarray(proba)
    idx_by={u:np.flatnonzero(groups==u) for u in uniq}
    for _ in range(nboot):
        samp=rng.choice(uniq,len(uniq),replace=True);ix=np.concatenate([idx_by[u] for u in samp])
        if len(set(gy[ix]))<len(np.unique(gy)):continue
        vals.append([balanced_accuracy_score(gy[ix],gp[ix]),f1_score(gy[ix],gp[ix],average='macro',zero_division=0)])
    if not vals:return (np.nan,np.nan,np.nan,np.nan)
    z=np.asarray(vals);return (float(np.quantile(z[:,0],.025)),float(np.quantile(z[:,0],.975)),float(np.quantile(z[:,1],.025)),float(np.quantile(z[:,1],.975)))

def evaluate_condition(features,meta,condition_id,cols,seed=41769,bootstrap_n=1000,sample_ids=None):
    d=meta[(meta.regime=='A')&(meta.condition_id==condition_id)].copy().reset_index(drop=True)
    if sample_ids is not None:d=d[d.sample_id.isin(set(sample_ids))].copy().reset_index(drop=True)
    x=features.set_index('sample_id').loc[d.sample_id,cols].replace([np.inf,-np.inf],np.nan)
    tr=d.split.eq('train').to_numpy();va=d.split.eq('validation').to_numpy();te=d.split.eq('test').to_numpy()
    if not all([tr.any(),va.any(),te.any()]) or len(set(d.loc[te,'model']))<5:raise ValueError(f'incomplete grouped split for {condition_id}')
    primary,best=_fit_validate(x.loc[tr],d.loc[tr,'model'],x.loc[va],d.loc[va,'model'],seed)
    rows=[];confs=[];probrows=[]
    def record(name,model,y,pred,proba,groups):
        met=_metrics(y,pred,proba);lo,hi,flo,fhi=_bootstrap_ci(y,pred,proba,groups,seed+31,bootstrap_n)
        rows.append({'condition_id':condition_id,'classifier':name,'selected_on_validation':name==primary['kind'],'validation_macro_f1':primary['val_macro_f1'] if name==primary['kind'] else best.get(name,{}).get('val_macro_f1',np.nan),
           **met,'balanced_accuracy_ci_low':lo,'balanced_accuracy_ci_high':hi,'macro_f1_ci_low':flo,'macro_f1_ci_high':fhi,
           'bootstrap_unit':'base_group_id','n_test_base_groups':int(d.loc[te,'base_group_id'].nunique())})
        cm=confusion_matrix(y,pred,labels=CLASSES)
        for i,a in enumerate(CLASSES):
            for j,b in enumerate(CLASSES):confs.append({'condition_id':condition_id,'classifier':name,'true_model':a,'predicted_model':b,'count':int(cm[i,j])})
        if proba is not None:
            for ii,row in enumerate(proba):
                for jj,c in enumerate(CLASSES):probrows.append({'condition_id':condition_id,'classifier':name,'test_sample_id':d.loc[te,'sample_id'].iloc[ii],'true_model':y[ii],'class':c,'probability':float(row[jj])})
    ytest=d.loc[te,'model'].to_numpy();gtest=d.loc[te,'base_group_id'].to_numpy()
    for name,c in best.items():
        model=c['model'];pred=model.predict(x.loc[te]);pr=model.predict_proba(x.loc[te]);classes=list(model.named_steps['model'].classes_)
        proba=np.zeros((len(pred),len(CLASSES)))
        for jj,z in enumerate(classes):proba[:,CLASSES.index(z)]=pr[:,jj]
        record(name,model,ytest,pred,proba,gtest)
    # Primary validation-selected model is already in family results; mark is in table.
    maj=max(CLASSES,key=lambda c:int(np.sum(d.loc[tr,'model']==c)));record('majority_baseline',None,ytest,np.repeat(maj,len(ytest)),None,gtest)
    rng=np.random.default_rng(seed+97);rand=rng.choice(CLASSES,len(ytest));record('stratified_random_baseline',None,ytest,rand,None,gtest)
    return pd.DataFrame(rows),pd.DataFrame(confs),pd.DataFrame(probrows),{'primary_classifier':primary['kind'],'primary_params':primary['params'],'validation_macro_f1':primary['val_macro_f1']}

def evaluate_pair(features,meta,condition_id,cols,a,b,seed=41769,regime='A',comparison_id=None):
    d=meta[(meta.regime==regime)&(meta.condition_id==condition_id)&meta.model.isin([a,b])].copy().reset_index(drop=True)
    if comparison_id is not None:
        if 'comparison_id' not in d:raise ValueError('comparison_id filter requested but metadata has no comparison_id')
        d=d[d.comparison_id.eq(comparison_id)].copy().reset_index(drop=True)
    x=features.set_index('sample_id').loc[d.sample_id,cols].replace([np.inf,-np.inf],np.nan)
    tr=d.split.eq('train').to_numpy();va=d.split.eq('validation').to_numpy();te=d.split.eq('test').to_numpy();cls=[a,b]
    params=[{'C':.1},{'C':1.},{'C':10.}];opts=[]
    for p in params:
        model=Pipeline([('imputer',SimpleImputer(strategy='median',keep_empty_features=True)),('scale',StandardScaler()),('model',LogisticRegression(C=p['C'],max_iter=2000))]);model.fit(x.loc[tr],d.loc[tr,'model']);v=model.predict(x.loc[va]);opts.append((f1_score(d.loc[va,'model'],v,labels=cls,average='macro'),model,p))
    bestopt=max(opts,key=lambda z:z[0]);_,model,p=bestopt;pred=model.predict(x.loc[te]);q=model.predict_proba(x.loc[te]);rawclasses=list(model.named_steps['model'].classes_);pro=np.zeros((len(pred),2))
    for i,z in enumerate(rawclasses):pro[:,cls.index(z)]=q[:,i]
    y=d.loc[te,'model'].to_numpy();met=_metrics(y,pred,pro,classes=cls);lo,hi,flo,fhi=_bootstrap_ci(y,pred,pro,d.loc[te,'base_group_id'].to_numpy(),seed+8,1000)
    return {'condition_id':condition_id,'comparison':f'{a}_vs_{b}','classifier':'regularized_logistic','C':p['C'],'validation_macro_f1':bestopt[0],**met,'balanced_accuracy_ci_low':lo,'balanced_accuracy_ci_high':hi,'chance_baseline':.5,'n_test_datasets':len(y),'n_test_base_groups':int(d.loc[te,'base_group_id'].nunique())}
