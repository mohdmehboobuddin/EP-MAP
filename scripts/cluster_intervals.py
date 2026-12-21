from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];RAW=ROOT/'data/raw';OUT=ROOT/'results/paired_spatial_transcription'; SEED=41769; B=1000
b=pd.read_csv(RAW/'elife-41769-supp6-v1.csv',na_values=['NA']); b=b[b.Cell_Line=='Sox2-MS2_ESC'].copy();ev=pd.read_csv(OUT/'candidate_event_register.csv');ev=ev[ev.Batch.isin(b.Batch.unique())]
idx=b.set_index(['Batch','Locus_ID','C1_T_Value_frame']); offs=np.arange(-24,26);rng=np.random.default_rng(SEED)
# average multiple events within each locus first, then resample loci as clusters
cluster={}
for e in ev.itertuples():
 vals=[]
 for o in offs:
  try:v=idx.loc[(e.Batch,e.Locus_ID,e.start_frame+int(o)),'Corrected_XYZ_Distance_um']
  except KeyError:v=np.nan
  vals.append(v)
 cluster.setdefault((e.Batch,e.Locus_ID),[]).append(vals)
keys=list(cluster); mat=np.array([np.nanmean(cluster[k],axis=0) for k in keys]);
controls={s:np.full_like(mat,np.nan) for s in ['within_locus_random','time_matched','circular_shift']}
for ri,k in enumerate(keys):
 batch,locus=k; frames=b[(b.Batch==batch)&(b.Locus_ID==locus)].C1_T_Value_frame.to_numpy(); starts=ev[(ev.Batch==batch)&(ev.Locus_ID==locus)].start_frame.to_numpy()
 for scheme in controls:
  z=[]
  for st in starts:
   if scheme=='within_locus_random': anchor=int(rng.choice(frames))
   elif scheme=='time_matched':
    c=frames[(frames>=st-3)&(frames<=st+3)]; anchor=int(rng.choice(c)) if len(c) else st
   else:
    ix=np.where(frames==st)[0]; anchor=int(frames[(ix[0]+rng.integers(4,len(frames)-4))%len(frames)]) if len(ix) and len(frames)>8 else st
   z.append([idx.loc[(batch,locus,anchor+int(o)),'Corrected_XYZ_Distance_um'] if (batch,locus,anchor+int(o)) in idx.index else np.nan for o in offs])
  controls[scheme][ri]=np.nanmean(z,axis=0)
rows=[]
for name,arr in [('burst',mat),*controls.items()]:
 n=len(keys); boot=np.full((B,len(offs)),np.nan)
 for j in range(B):
  sel=rng.integers(0,n,n);boot[j]=np.nanmean(arr[sel],axis=0)
 for q,o in enumerate(offs): rows.append({'scheme':name,'offset':o,'loci':int(np.isfinite(arr[:,q]).sum()),'mean_um':float(np.nanmean(arr[:,q])),'ci_low_um':float(np.nanquantile(boot[:,q],.025)),'ci_high_um':float(np.nanquantile(boot[:,q],.975))})
pd.DataFrame(rows).to_csv(OUT/'6e_cluster_bootstrap_profiles.csv',index=False)
