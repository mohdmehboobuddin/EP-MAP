import hashlib, json
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];RAW=ROOT/'data/raw';OUT=ROOT/'results/observation_sensitivity';OUT.mkdir(parents=True,exist_ok=True)
SEED=41769;KEY=['Batch','Locus_ID'];FRAME='C1_T_Value_frame';DIST='Corrected_XYZ_Distance_um'
def stable_seed(label):
 return int.from_bytes(hashlib.sha256(f'{SEED}:{label}'.encode()).digest()[:4],'little')
def detect_starts(frames,positive):
 order=np.argsort(frames);f=np.asarray(frames)[order];p=pd.Series(np.asarray(positive)[order]).fillna(False).astype(bool).to_numpy();return [int(f[i]) for i in range(3,len(f)) if p[i] and f[i]-f[i-1]==1 and f[i]-f[i-2]==2 and f[i]-f[i-3]==3 and not p[i-3:i].any()]
def sample_phase(df,factor,phase):
 # phase is a residue class on the source frame index; keeps order and locus strata intact.
 z=df.copy(); z['_source_index']=z[FRAME]-1; return z[(z._source_index-phase)%factor==0].drop(columns='_source_index')
def euclidean_from_relative(x,y,z): return np.sqrt(np.asarray(x)**2+np.asarray(y)**2+np.asarray(z)**2)
def paired_effect(df,distance_col=DIST):
 q=df.dropna(subset=[distance_col]).copy();q['positive']=q.Pass_Filter.astype(bool)
 t=q[q.positive].groupby(KEY)[distance_col].mean();n=q[~q.positive].groupby(KEY)[distance_col].mean();v=pd.concat([t.rename('burst'),n.rename('nonburst')],axis=1).dropna();v['difference']=v.burst-v.nonburst;return v

def active_effect(df,distance_col=DIST):
 q=df.dropna(subset=[distance_col]);v=q.groupby(KEY).agg(distance=(distance_col,'mean'),active=('Active_Transcribing','max')).reset_index();return v.groupby('active').distance.mean()
def boot_ci(values,label,n=1000):
 a=np.asarray(values,float);a=a[np.isfinite(a)]
 if not len(a):return [float('nan'),float('nan')]
 rng=np.random.default_rng(stable_seed(label));idx=rng.integers(0,len(a),(n,len(a)));means=a[idx].mean(axis=1);return [float(np.quantile(means,.025)),float(np.quantile(means,.975))]
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def load_focal():
 d=pd.read_csv(RAW/'elife-41769-supp6-v1.csv',na_values=['NA']);return d[d.Cell_Line=='Sox2-MS2_ESC'].copy()
def reference():
 d=load_focal();d['Pass_Filter']=d.Pass_Filter.fillna(False).astype(bool);d['Active_Transcribing']=d.Active_Transcribing.fillna(False).astype(bool)
 vectors=['Corrected_X_Distance_um','Corrected_Y_Distance_um','Corrected_Z_Distance_um'];vv=d[vectors].notna().all(axis=1);calc=euclidean_from_relative(*(d[c] for c in vectors)); err=np.abs(calc-d[DIST]);
 loci=d.groupby(KEY).agg(active=('Active_Transcribing','max'),rows=(FRAME,'size'),positive_frames=('Pass_Filter','sum'),distance_valid=(DIST,'count'))
 paired=paired_effect(d); active=active_effect(d); events=sum(len(detect_starts(g[FRAME].to_numpy(),g.Pass_Filter.to_numpy())) for _,g in d.sort_values(FRAME).groupby(KEY))
 frames=sorted(d[FRAME].dropna().unique()); intervals=[(b-a)*30 for a,b in zip(frames,frames[1:])]
 result={'condition':'Sox2-MS2_ESC','loci':len(loci),'active_loci':int(loci.active.sum()),'inactive_loci':int((~loci.active).sum()),'loci_paired_states':len(paired),'candidate_burst_starts':events,'frame_rows':len(d),'distance_observed':int(d[DIST].notna().sum()),'positive_frame_fraction':float(d.Pass_Filter.mean()),'sampling_cadence_sec':30,'sampling_intervals_observed':sorted(set(intervals)),'paired_mean_difference_um':float(paired.difference.mean()),'paired_mean_difference_nm':float(paired.difference.mean()*1000),'active_minus_inactive_mean_um':float(active.loc[True]-active.loc[False]),'active_minus_inactive_mean_nm':float((active.loc[True]-active.loc[False])*1000),'active_effect_loci':int(loci.active.sum()),'vector_distance_rows':int(vv.sum()),'vector_distance_max_abs_discrepancy_um':float(err[vv].max()),'vector_distance_rmse_um':float(np.sqrt(np.mean(err[vv]**2))),'source_sha256':sha(RAW/'elife-41769-supp6-v1.csv')}
 (OUT/'reference_baseline.json').write_text(json.dumps(result,indent=2,default=lambda x:x.item() if hasattr(x,"item") else str(x)));loci.to_csv(OUT/'reference_locus_table.csv');paired.to_csv(OUT/'reference_paired_locus_effects.csv');active.rename('active_minus_inactive_um').to_csv(OUT/'reference_active_effects.csv');return d,result




