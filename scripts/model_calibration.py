"""Training-only extraction of calibration targets and grouped held-out split."""
from pathlib import Path
import numpy as np, pandas as pd
ROOT=Path(__file__).resolve().parents[1]; RAW=ROOT/'data/raw'
TRAIN=['Batch72','Batch73','Batch75','Batch78','Batch80']; HOLD=['Batch82','Batch86']; FOCAL='Sox2-MS2_ESC'
XYZ=['Corrected_X_Distance_um','Corrected_Y_Distance_um','Corrected_Z_Distance_um']
def load_data():
    d=pd.read_csv(RAW/'elife-41769-supp6-v1.csv',usecols=['Cell_Line','Batch','Locus_ID','C1_T_Value_frame','C1_T_Value_sec',*XYZ,'Corrected_XYZ_Distance_um','Norm_MS2_Signal','Pass_Filter','Active_Transcribing'])
    return d[d.Cell_Line.eq(FOCAL)].copy()
def trajectory_vectors(d):
    result={}
    for (batch,locus),g in d.sort_values('C1_T_Value_frame').groupby(['Batch','Locus_ID'],sort=False):
        x=g[XYZ].to_numpy(float); result[(batch,locus)]=x
    return result
def autocov_targets(d,batches):
    rows=[]
    for lag in range(1,16):
        aa=[];bb=[];ds=[]
        for _,g in d[d.Batch.isin(batches)].sort_values('C1_T_Value_frame').groupby(['Batch','Locus_ID'],sort=False):
            x=g[XYZ].to_numpy(float); dist=g.Corrected_XYZ_Distance_um.to_numpy(float)
            if len(x)<=lag: continue
            ok=np.isfinite(x[:-lag]).all(axis=1)&np.isfinite(x[lag:]).all(axis=1)&np.isfinite(dist[:-lag])&np.isfinite(dist[lag:])
            if not ok.any():continue
            centered=x-np.nanmean(x,axis=0); aa.append(centered[:-lag][ok].ravel());bb.append(centered[lag:][ok].ravel());ds.extend((dist[lag:][ok]-dist[:-lag][ok])**2)
        ac=float(np.dot(np.concatenate(aa),np.concatenate(bb))/np.dot(np.concatenate(aa),np.concatenate(aa))) if aa else np.nan
        rows.append({'lag_frames':lag,'lag_seconds':30*lag,'coordinate_acf':ac,'distance_msd_um2':float(np.mean(ds)) if ds else np.nan})
    return rows
def summarize(d,batches):
    q=d[d.Batch.isin(batches)].copy(); dist=q.Corrected_XYZ_Distance_um.dropna(); loc=q.groupby(['Batch','Locus_ID']).agg(active=('Active_Transcribing','max'), any_positive=('Pass_Filter','max'), positive_fraction=('Pass_Filter','mean'))
    durations=[];intervals=[]
    for _,g in q.sort_values('C1_T_Value_frame').groupby(['Batch','Locus_ID'],sort=False):
        f=g.C1_T_Value_frame.to_numpy(); p=g.Pass_Filter.to_numpy(bool); starts=[]
        for i in range(3,len(p)):
            if p[i] and np.all(~p[i-3:i]) and np.all(np.diff(f[i-3:i+1])==1): starts.append(i)
        ends=[]
        for j,ix in enumerate(starts):
            nxt=starts[j+1] if j+1<len(starts) else len(p)
            positives=np.where(p[ix:nxt])[0]
            if len(positives): ends.append(ix+int(positives[-1]))
        for ix,e in zip(starts,ends): durations.append((e-ix+1)*30)
        intervals.extend((starts[j+1]-starts[j])*30 for j in range(len(starts)-1))
    locus_distance=q.groupby(['Batch','Locus_ID']).Corrected_XYZ_Distance_um.mean().dropna()
    return {'n_loci':int(len(loc)),'n_rows':int(len(q)),'n_valid_distances':int(dist.size),'distance_quantiles_um':{str(x):float(dist.quantile(x)) for x in [0,.1,.25,.5,.75,.9,1]},'distance_mean_um':float(dist.mean()),'distance_sd_um':float(dist.std()),'between_locus_mean_distance_sd_um':float(locus_distance.std()),'active_locus_fraction':float(loc.active.mean()),'any_positive_locus_fraction':float(loc.any_positive.mean()),'frame_positive_fraction':float(q.Pass_Filter.mean()),'burst_duration_quantiles_s':{str(x):float(np.quantile(durations,x)) for x in [0,.25,.5,.75,1]} if durations else {},'interburst_quantiles_s':{str(x):float(np.quantile(intervals,x)) for x in [0,.25,.5,.75,1]} if intervals else {},'norm_signal_negative_mean':float(q.loc[~q.Pass_Filter,'Norm_MS2_Signal'].mean()),'norm_signal_positive_mean':float(q.loc[q.Pass_Filter,'Norm_MS2_Signal'].mean()),'dynamics':autocov_targets(q,batches)}
