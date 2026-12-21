"""Timestamp-preserving spatial summaries and grouped inner batch CV."""
from __future__ import annotations
import numpy as np,pandas as pd
from scipy.optimize import least_squares
XYZ=['Corrected_X_Distance_um','Corrected_Y_Distance_um','Corrected_Z_Distance_um']
TRAIN=['Batch72','Batch73','Batch75','Batch78','Batch80']; PRIOR_DEV=['Batch82','Batch86']
def trajectory_table(frame):
    rows=[]
    for (batch,locus),g in frame.sort_values('C1_T_Value_sec').groupby(['Batch','Locus_ID'],sort=False):
        rows.append((batch,locus,g.C1_T_Value_sec.to_numpy(float),g[XYZ].to_numpy(float)))
    return rows
def timestamp_dynamics(frame,batches=None,cadence_s=30.,max_lag_s=450.):
    q=frame if batches is None else frame[frame.Batch.isin(batches)]; tr=trajectory_table(q);out=[]
    for lag in np.arange(cadence_s,max_lag_s+1e-8,cadence_s):
        cross=dena=denb=msd=0.;pairs=0
        for _,_,times,x in tr:
            ok=np.isfinite(x).all(axis=1);mu=np.nanmean(np.where(ok[:,None],x,np.nan),axis=0);center=x-mu
            lookup={round(float(t),6):i for i,t in enumerate(times)}
            for i,t in enumerate(times):
                j=lookup.get(round(float(t+lag),6))
                if j is None or not(ok[i] and ok[j]):continue
                a=center[i];b=center[j];cross+=float(a@b);dena+=float(a@a);denb+=float(b@b);msd+=float((x[j]-x[i])@(x[j]-x[i]));pairs+=1
        out.append({'lag_seconds':float(lag),'valid_vector_pairs':pairs,'valid_coordinate_pairs':pairs*3,'acf':cross/np.sqrt(dena*denb) if dena>0 and denb>0 else np.nan,'msd_um2':msd/pairs if pairs else np.nan})
    return out
def _fit_curve(kind,lags,y,weights,fast_fixed=None):
    l=np.asarray(lags,float);y=np.asarray(y,float);w=np.sqrt(np.maximum(np.asarray(weights,float),1))
    if kind=='single':
        f=lambda z:(np.exp(-l/np.exp(z[0]))-y)*w;z0=[np.log(120.)];bounds=([np.log(.25)],[np.log(5000.)])
    elif kind=='two':
        def pred(z):
            a=1/(1+np.exp(-z[0]));tf=np.exp(z[1]);ts=np.exp(z[2]);return a*np.exp(-l/tf)+(1-a)*np.exp(-l/ts)
        f=lambda z:(pred(z)-y)*w;z0=[0,np.log(5),np.log(160)];bounds=([-10,np.log(.25),np.log(30)],[10,np.log(120),np.log(5000)])
    elif kind=='two_fast_fixed':
        def pred(z):
            a=1/(1+np.exp(-z[0]));ts=np.exp(z[1]);return a*np.exp(-l/fast_fixed)+(1-a)*np.exp(-l/ts)
        f=lambda z:(pred(z)-y)*w;z0=[0,np.log(160)];bounds=([-10,np.log(30)],[10,np.log(5000)])
    elif kind=='nugget':
        def pred(z):
            frac=1/(1+np.exp(-z[0]));tau=np.exp(z[1]);return (1-frac)*np.exp(-l/tau)
        f=lambda z:(pred(z)-y)*w;z0=[-2,np.log(120)];bounds=([-12,np.log(.25)],[5,np.log(5000)])
    else:raise ValueError(kind)
    opt=least_squares(f,z0,bounds=bounds);predicted=y+opt.fun/w; return predicted,float(np.sqrt(np.average((predicted-y)**2,weights=np.maximum(weights,1))))
def spatial_parameter_fit(frame,batches,model):
    dyn=timestamp_dynamics(frame,batches);lags=np.array([x['lag_seconds'] for x in dyn]);y=np.array([x['acf'] for x in dyn]);sup=np.array([x['valid_vector_pairs'] for x in dyn]);ok=np.isfinite(y)&(sup>0);l=lags[ok];yy=y[ok];ww=np.sqrt(np.maximum(sup[ok],1))
    if model=='single_ou':
        opt=least_squares(lambda z:(np.exp(-l/np.exp(z[0]))-yy)*ww,[np.log(120)],bounds=([np.log(.25)],[np.log(5000)]));return {'tau_s':float(np.exp(opt.x[0]))}
    if model in ('two_timescale_ou','hierarchical_two_scale'):
        def pred(z):
            a=1/(1+np.exp(-z[0]));tf=np.exp(z[1]);ts=np.exp(z[2]);return a*np.exp(-l/tf)+(1-a)*np.exp(-l/ts)
        opt=least_squares(lambda z:(pred(z)-yy)*ww,[0,np.log(5),np.log(160)],bounds=([-10,np.log(.25),np.log(30)],[10,np.log(120),np.log(5000)]))
        return {'two_scale':{'weight_fast':float(1/(1+np.exp(-opt.x[0]))),'tau_fast_s':float(np.exp(opt.x[1])),'tau_slow_s':float(np.exp(opt.x[2]))}}
    if model=='ou_plus_iid_nugget':
        def pred(z):return (1-1/(1+np.exp(-z[0])))*np.exp(-l/np.exp(z[1]))
        opt=least_squares(lambda z:(pred(z)-yy)*ww,[-2,np.log(120)],bounds=([-12,np.log(.25)],[5,np.log(5000)]));return {'nugget_fraction':float(1/(1+np.exp(-opt.x[0]))),'tau_s':float(np.exp(opt.x[1]))}
    raise ValueError(model)
def fit_shared_distribution(frame,batches,model):
    q=frame[frame.Batch.isin(batches)];valid=q[XYZ].notna().all(axis=1);xall=q.loc[valid,XYZ].to_numpy(float);mean=xall.mean(axis=0)
    by_locus=[];res=[];n_eff=[];batch_means=[];batch_locus_means=[]
    for (batch,locus),g in q.sort_values('C1_T_Value_sec').groupby(['Batch','Locus_ID'],sort=False):
        x=g[XYZ].to_numpy(float);times=g.C1_T_Value_sec.to_numpy(float);ok=np.isfinite(x).all(axis=1);xv=x[ok]
        if not len(xv):continue
        lm=xv.mean(axis=0);by_locus.append(lm);batch_locus_means.append((batch,locus,lm));center=x-lm;res.extend(center[ok].tolist())
        rho=0.
        if len(x)>1:
            lookup={round(float(t),6):i for i,t in enumerate(times)};pairs=[]
            for i,t in enumerate(times):
                j=lookup.get(round(float(t+30.),6))
                if j is not None and ok[i] and ok[j]:pairs.append((center[i],center[j]))
            if pairs:
                aa=np.asarray([p[0] for p in pairs]);bb=np.asarray([p[1] for p in pairs]);den=np.sum(aa*aa);rho=float(np.sum(aa*bb)/den) if den>0 else 0.;rho=np.clip(rho,0,.95)
        ne=max(1.,len(xv)*(1-rho)/(1+rho));n_eff.append(ne)
    within=np.cov(np.asarray(res).T) if len(res)>3 else np.eye(3)*1e-4
    centers={}
    for b in sorted(q.Batch.unique()):
        bm=[v for bb,ll,v in batch_locus_means if bb==b]
        if bm: centers[b]=np.mean(bm,axis=0);batch_means.append(centers[b])
    batch_locus_res=np.asarray([v-centers[b] for b,locus,v in batch_locus_means if b in centers])
    mean_cov=np.cov(batch_locus_res,rowvar=False) if len(batch_locus_res)>3 else np.eye(3)*1e-4
    corr=mean_cov-within*np.mean(1/np.asarray(n_eff))
    ev,vec=np.linalg.eigh((corr+corr.T)/2);corr=vec@np.diag(np.maximum(ev,1e-8))@vec.T
    offsets=np.asarray(batch_means)-np.mean(batch_means,axis=0) if len(batch_means) else np.zeros((1,3))
    params=spatial_parameter_fit(frame,batches,model)
    if model=='two_timescale_ou' or model=='hierarchical_two_scale':sel='two_timescale_ou'
    else:sel=model
    noise=np.zeros((3,3));nugget=params.get('nugget_fraction',0.);noise=within*nugget
    return {'selected_model':sel,'tau_s':params.get('tau_s',120.),'two_scale':params.get('two_scale'),'nugget_fraction':nugget,'mean_um':mean,'batch_offsets_um':offsets,'locus_mean_cov_um2':corr,'within_cov_um2':within,'observation_noise_cov_um2':noise,'n_complete_locus_means':len(by_locus),'effective_track_lengths':n_eff,'model_parameters':params}
def batch_summaries(frame):
    rows=[]
    for batch,g in frame.groupby('Batch',sort=True):
        dist=g.Corrected_XYZ_Distance_um.dropna();loci=g.groupby('Locus_ID').agg(active=('Active_Transcribing','max'),pos=('Pass_Filter','mean'))
        rows.append({'Batch':batch,'frame_rows':len(g),'loci':len(loci),'valid_spatial_n':len(dist),'spatial_fraction':len(dist)/len(g),'mean_distance_um':float(dist.mean()),'median_distance_um':float(dist.median()),'distance_sd_um':float(dist.std()),'q10_um':float(dist.quantile(.1)),'q90_um':float(dist.quantile(.9)),'active_fraction':float(loci.active.mean()),'frame_positive_fraction':float(g.Pass_Filter.mean())})
    return pd.DataFrame(rows)
def _fit_training_curve(frame,batches):
    z=timestamp_dynamics(frame,batches);return z
def inner_spatial_cv(frame):
    rows=[]; candidates=['single','two','nugget','hierarchical_two']
    for held in TRAIN:
        fit_batches=[b for b in TRAIN if b!=held]
        train_dyn=_fit_training_curve(frame,fit_batches);test_dyn=_fit_training_curve(frame,[held])
        y=np.array([x['acf'] for x in train_dyn]);lags=np.array([x['lag_seconds'] for x in train_dyn]);sup=np.array([x['valid_vector_pairs'] for x in train_dyn]);ok=np.isfinite(y)&(sup>0)
        yt=np.array([x['acf'] for x in test_dyn]);wt=np.array([x['valid_vector_pairs'] for x in test_dyn]);valid=np.isfinite(yt)&(wt>0)
        for model in candidates:
            fit_kind='two' if model=='hierarchical_two' else model
            _,_= _fit_curve(fit_kind,lags[ok],y[ok],sup[ok])
            pred,train_rmse=_fit_curve(fit_kind,lags[ok],y[ok],sup[ok]);rmse=float(np.sqrt(np.average((pred[valid]-yt[valid])**2,weights=np.maximum(wt[valid],1)))) if valid.any() else np.nan
            # Held-out batch-scale prediction: training mean and batch-level empirical SD.
            bstats=batch_summaries(frame[frame.Batch.isin(fit_batches)]); heldstat=batch_summaries(frame[frame.Batch.eq(held)]).iloc[0]
            mean_pred=float(bstats.mean_distance_um.mean());mean_sd=float(bstats.mean_distance_um.std(ddof=1));distance_bias=float(heldstat.mean_distance_um-mean_pred)
            if model!='hierarchical_two': hierarchical_penalty=0.
            else: hierarchical_penalty=(distance_bias/max(.02,mean_sd))**2
            rows.append({'inner_heldout_batch':held,'fit_batches':'|'.join(fit_batches),'spatial_model':model,'train_acf_rmse':train_rmse,'heldout_acf_rmse':rmse,'heldout_mean_distance_um':float(heldstat.mean_distance_um),'training_batch_mean_distance_prediction_um':mean_pred,'heldout_batch_mean_error_um':distance_bias,'training_batch_mean_sd_um':mean_sd,'hierarchical_batch_mean_scaled_error2':hierarchical_penalty,'heldout_supported_lags':int(valid.sum()),'used_nonpositive_acf_lags':bool(np.any(yt[valid]<=0))})
    return pd.DataFrame(rows)
def profile_spatial_models(frame):
    dynamics=timestamp_dynamics(frame,TRAIN);lags=np.array([x['lag_seconds'] for x in dynamics]);y=np.array([x['acf'] for x in dynamics]);support=np.array([x['valid_vector_pairs'] for x in dynamics]);ok=np.isfinite(y)&(support>0)
    rows=[]
    for model,kind in [('single_ou','single'),('two_timescale_ou','two'),('ou_plus_iid_nugget','nugget')]:
        pred,rmse=_fit_curve(kind,lags[ok],y[ok],support[ok]);rows.append({'candidate':model,'train_acf_weighted_rmse':rmse,'parameters_model_curve':pred.tolist(),'included_lags_s':lags[ok].tolist(),'included_acf_values':y[ok].tolist(),'included_support':support[ok].tolist()})
    fast=[]
    for tf in [.25,.5,1.,2.,5.,10.,15.,30.]:
        _,rmse=_fit_curve('two_fast_fixed',lags[ok],y[ok],support[ok],fast_fixed=tf);fast.append({'tau_fast_fixed_s':tf,'weighted_acf_rmse':rmse,'n_lags':int(ok.sum())})
    return dynamics,rows,fast
