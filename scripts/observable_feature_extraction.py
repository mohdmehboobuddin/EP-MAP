"""Observable-only feature extraction with explicit physical-time support."""
from __future__ import annotations
import numpy as np
from scipy.stats import rankdata

LAGS=(30,60,120,300)
EVENT_OFFSETS=(-60,-30,0,30,60)

def _corr(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float);ok=np.isfinite(a)&np.isfinite(b)
    if ok.sum()<3 or np.nanstd(a[ok])==0 or np.nanstd(b[ok])==0:return np.nan
    return float(np.corrcoef(a[ok],b[ok])[0,1])

def _burst_events(times,calls,cadence):
    pos=np.flatnonzero(calls);onsets=[];left_flags={}
    for ix in pos:
        prior=pos[(times[pos]<times[ix])&(times[pos]>=times[ix]-90.)]
        if len(prior)==0:
            onsets.append(int(ix));left_flags[int(ix)]=bool(times[ix]-90.<times[0])
    events=[]
    for k,on in enumerate(onsets):
        stop=onsets[k+1] if k+1<len(onsets) else len(times)
        p=pos[(pos>=on)&(pos<stop)]
        if len(p)==0:continue
        right_censored=times[-1]-times[p[-1]]<90.
        left_censored=False
        events.append({'onset_index':on,'first_positive_index':int(p[0]),'last_positive_index':int(p[-1]),
           'onset_s':float(times[on]),'last_positive_s':float(times[p[-1]]),
           'duration_s':float(times[p[-1]]-times[on]+cadence),'left_censored':bool(left_flags.get(on,False)),'right_censored':bool(right_censored)})
    return events

def extract_features(observed,cadence_s,include_oracle=False):
    xyz=np.asarray(observed['xyz_um'],float);sig=np.asarray(observed['signal'],float);calls=np.asarray(observed['calls'],bool)
    t=np.asarray(observed['timestamps_s'],float);cad=float(cadence_s);nframe,nloc=calls.shape
    dist=np.linalg.norm(xyz,axis=2);valid=np.isfinite(dist);vals=dist[valid]
    f={};support={'frame_rows':int(nframe*nloc),'transcription_records':int(calls.size),'valid_spatial_observations':int(valid.sum()),
       'positive_frame_records':int(calls.sum()),'negative_frame_records':int((~calls).sum()),'active_loci':int(calls.any(axis=0).sum()),
       'inactive_loci':int((~calls.any(axis=0)).sum()),'cadence_s':cad,'n_loci':nloc}
    def stat(name,fun):f[name]=float(fun(vals)) if len(vals) else np.nan
    stat('spatial_distance_mean_um',np.mean);stat('spatial_distance_median_um',np.median);stat('spatial_distance_sd_um',lambda x:np.std(x,ddof=1) if len(x)>1 else np.nan)
    stat('spatial_distance_q10_um',lambda x:np.quantile(x,.1));stat('spatial_distance_q25_um',lambda x:np.quantile(x,.25));stat('spatial_distance_q75_um',lambda x:np.quantile(x,.75));stat('spatial_distance_q90_um',lambda x:np.quantile(x,.9))
    locus_means=np.array([np.nanmean(dist[:,j]) if valid[:,j].any() else np.nan for j in range(nloc)])
    f['spatial_between_locus_mean_sd_um']=float(np.nanstd(locus_means,ddof=1)) if np.isfinite(locus_means).sum()>1 else np.nan
    within=[np.nanstd(dist[:,j],ddof=1) for j in range(nloc) if valid[:,j].sum()>1]
    f['spatial_within_locus_sd_mean_um']=float(np.mean(within)) if within else np.nan
    for nm,nmval in [(25,.025),(50,.05),(100,.1),(150,.15),(200,.2)]:f[f'spatial_fraction_le_{nm}nm']=float(np.mean(vals<=nmval)) if len(vals) else np.nan
    coord=np.asarray(xyz,float);finite_coord=np.isfinite(coord);coord_count=finite_coord.sum(axis=0,keepdims=True)
    coord_total=np.nansum(coord,axis=0,keepdims=True);mean=np.divide(coord_total,coord_count,out=np.full_like(coord_total,np.nan),where=coord_count>0)
    center=coord-mean
    for lag in LAGS:
        key=f'{lag}s';k=int(round(lag/cad)) if cad>0 and abs(lag/cad-round(lag/cad))<1e-8 else None
        if k is None or k<=0 or k>=nframe:
            f[f'spatial_acf_{key}']=np.nan;f[f'spatial_msd_{key}_um2']=np.nan
            support[f'spatial_pairs_{key}']=0
        else:
            m=valid[:-k]&valid[k:];support[f'spatial_pairs_{key}']=int(m.sum())
            a=np.where(m[:,:,None],center[:-k],0.);b=np.where(m[:,:,None],center[k:],0.)
            den=np.sqrt(float((a*a).sum())*float((b*b).sum()))
            f[f'spatial_acf_{key}']=float((a*b).sum()/den) if den>0 else np.nan
            delta=np.where(m[:,:,None],coord[k:]-coord[:-k],0.)
            f[f'spatial_msd_{key}_um2']=float((delta*delta).sum()/m.sum()) if m.sum() else np.nan
    # Close-separation durations only use consecutive observed frames; no bridging missing values.
    close=valid&(dist<.1);durs=[]
    for j in range(nloc):
        z=close[:,j];starts=np.flatnonzero(z&~np.r_[False,z[:-1]]);ends=np.flatnonzero(z&~np.r_[z[1:],False])+1
        durs.extend(((ends-starts)*cad).tolist())
    f['spatial_close100_median_duration_s']=float(np.median(durs)) if durs else np.nan;support['n_close100_intervals']=len(durs)
    f['transcription_positive_frame_fraction']=float(calls.mean()) if calls.size else np.nan
    active=calls.any(axis=0);f['transcription_active_locus_fraction']=float(active.mean()) if nloc else np.nan
    sigv=sig[np.isfinite(sig)]
    for name,fun in [('mean',np.mean),('median',np.median),('q90',lambda x:np.quantile(x,.9)),('sd',lambda x:np.std(x,ddof=1) if len(x)>1 else np.nan)]:f[f'reporter_{name}']=float(fun(sigv)) if len(sigv) else np.nan
    for lag in (30,60,120):
        k=int(lag/cad) if abs(lag/cad-round(lag/cad))<1e-8 else 0
        f[f'reporter_acf_{lag}s']=_corr(sig[:-k,:].ravel(),sig[k:,:].ravel()) if k and k<nframe else np.nan
    all_events=[];ibi=[];dur=[]
    for j in range(nloc):
        ev=_burst_events(t,calls[:,j],cad);all_events.extend(ev)
        good=[z for z in ev if not z['left_censored'] and not z['right_censored']]
        dur.extend([z['duration_s'] for z in good])
        ibi.extend([max(0.,good[ii+1]['onset_s']-good[ii]['last_positive_s']) for ii in range(len(good)-1)])
    f['observed_burst_count_per_locus']=float(sum(not e['left_censored'] for e in all_events)/nloc)
    f['observed_burst_duration_q25_s']=float(np.quantile(dur,.25)) if dur else np.nan
    f['observed_burst_duration_median_s']=float(np.median(dur)) if dur else np.nan
    f['observed_burst_duration_q75_s']=float(np.quantile(dur,.75)) if dur else np.nan
    f['observed_burst_duration_q90_s']=float(np.quantile(dur,.9)) if dur else np.nan
    f['observed_interburst_median_s']=float(np.median(ibi)) if ibi else np.nan
    support['candidate_bursts']=len(all_events);support['uncensored_bursts']=len(dur);support['interburst_intervals']=len(ibi)
    pos=valid&calls;neg=valid&(~calls);paired=[]
    for j in range(nloc):
        a=dist[pos[:,j],j];b=dist[neg[:,j],j]
        if len(a)>0 and len(b)>0:paired.append(float(a.mean()-b.mean()))
    support['paired_loci']=len(paired);f['joint_paired_distance_difference_mean_nm']=float(np.mean(paired)*1000) if paired else np.nan
    dmean=np.array([np.nanmean(dist[:,j]) if valid[:,j].any() else np.nan for j in range(nloc)])
    support['active_loci_with_distance']=int((active&np.isfinite(dmean)).sum());support['inactive_loci_with_distance']=int(((~active)&np.isfinite(dmean)).sum())
    if active.any() and (~active).any() and np.isfinite(dmean[active]).any() and np.isfinite(dmean[~active]).any():
        f['joint_active_inactive_distance_difference_nm']=float((np.nanmean(dmean[active])-np.nanmean(dmean[~active]))*1000)
    else:f['joint_active_inactive_distance_difference_nm']=np.nan
    for lag in (-60,-30,30,60):
        k=int(abs(lag)/cad) if abs(lag/cad-round(lag/cad))<1e-8 else 0
        if not k or k>=nframe:val=np.nan;ns=0
        elif lag>0:
            m=valid[:-k];dv=dist[:-k][m];cv=calls[k:][m];ns=int(m.sum());val=_corr(dv,cv)
        else:
            m=valid[k:];dv=dist[k:][m];cv=calls[:-k][m];ns=int(m.sum());val=_corr(dv,cv)
        f[f'joint_distance_call_lag_{"p" if lag>0 else "m"}{abs(lag)}s']=val;support[f'joint_pairs_lag_{lag}s']=ns
    y=calls[valid];dv=dist[valid]
    if len(np.unique(y))==2:
        ranks=rankdata(dv);n1=int(y.sum());n0=len(y)-n1
        f['joint_distance_threshold_call_auc']=float((ranks[y].sum()-n1*(n1+1)/2)/(n1*n0))
    else:f['joint_distance_threshold_call_auc']=np.nan
    bins=[('le_50nm',-np.inf,.05),('50_100nm',.05,.1),('100_200nm',.1,.2),('gt_200nm',.2,np.inf)]
    for name,lo,hi in bins:
        z=valid&(dist>lo)&(dist<=hi);count=int(z.sum());support[f'joint_distance_bin_n_{name}']=count
        f[f'joint_positive_fraction_{name}']=float(calls[z].mean()) if count>=10 else np.nan
    for offset in EVENT_OFFSETS:
        vals_event=[]
        for ev in all_events:
            if ev['left_censored']:continue
            target=ev['onset_s']+offset
            ix=np.flatnonzero(np.isclose(t,target,atol=1e-8))
            if len(ix):vals_event.extend(dist[ix[0]][valid[ix[0]]].tolist())
        nm=f'joint_event_distance_{"m" if offset<0 else ("p" if offset>0 else "")}{abs(offset)}s_nm'
        f[nm]=float(np.mean(vals_event)*1000) if len(vals_event)>=3 else np.nan
        support[f'event_observations_{offset}s']=len(vals_event)
    if include_oracle:
        prom=np.asarray(observed['promoter'],float);ic=np.asarray(observed['init_counts'],float)
        f['oracle_promoter_on_fraction']=float(prom.mean());f['oracle_initiation_rate_per_locus_s']=float(ic.sum()/(nloc*max(t[-1]-t[0],1)))
        f['oracle_distance_initiation_association']=_corr(dist.ravel(),ic.ravel())
    return f,support

def feature_columns(frame):
    return [c for c in frame.columns if c.startswith(('spatial_','transcription_','reporter_','observed_','joint_'))]
