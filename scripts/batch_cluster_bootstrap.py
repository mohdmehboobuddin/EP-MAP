import pandas as pd, numpy as np
from pathlib import Path
from scipy.stats import mannwhitneyu
root=Path(__file__).resolve().parents[1];out=root/'results/paired_spatial_transcription';g=pd.read_csv(root/'data/raw/elife-41769-supp6-v1.csv');g=g[g.Cell_Line=='Sox2-MS2_ESC'].copy();g['Active_Transcribing']=g.Active_Transcribing.astype(bool)
loc=g.groupby(['Batch','Locus_ID','Active_Transcribing']).Corrected_XYZ_Distance_um.mean().dropna().reset_index(); batches=loc.Batch.unique();rng=np.random.default_rng(41769);vals=[]
for _ in range(10000):
 samp=rng.choice(batches,len(batches),replace=True); parts=[loc[loc.Batch==x] for x in samp];z=pd.concat(parts,ignore_index=True);a=z[z.Active_Transcribing].Corrected_XYZ_Distance_um;b=z[~z.Active_Transcribing].Corrected_XYZ_Distance_um
 if len(a) and len(b):vals.append(a.mean()-b.mean())
a=loc[loc.Active_Transcribing].Corrected_XYZ_Distance_um;b=loc[~loc.Active_Transcribing].Corrected_XYZ_Distance_um
pd.DataFrame([{'batches':len(batches),'resamples':len(vals),'seed':41769,'effect_um':a.mean()-b.mean(),'cluster_ci_low_um':np.quantile(vals,.025),'cluster_ci_high_um':np.quantile(vals,.975),'interpretation':'batch-cluster sensitivity; batches are not asserted to be independent biological replicates'}]).to_csv(out/'6g_batch_cluster_bootstrap.csv',index=False)
