from pathlib import Path
import numpy as np,pandas as pd
root=Path(__file__).resolve().parents[1];raw=root/'data/raw';out=root/'results/paired_spatial_transcription'; b=pd.read_csv(raw/'elife-41769-supp6-v1.csv',na_values=['NA']);b=b[b.Cell_Line=='Sox2-MS2_ESC'];rng=np.random.default_rng(41769);offs=np.arange(-24,26); rows=[]; groups=[]
for (batch,locus),g in b.groupby(['Batch','Locus_ID']):
 g=g.sort_values('C1_T_Value_frame');fr=g.C1_T_Value_frame.to_numpy(); y=g.Pass_Filter.fillna(False).astype(bool).to_numpy(); dist=g.Corrected_XYZ_Distance_um.to_numpy()
 if len(g)!=60 or not np.array_equal(fr,np.arange(1,61)):continue
 k=int(rng.integers(4,57)); shifted=np.roll(y,k); starts=[i for i in range(3,60) if shifted[i] and not shifted[i-3:i].any()]
 if not starts:continue
 mat=np.array([[dist[i+o] if 0<=i+o<60 else np.nan for o in offs] for i in starts]); groups.append(np.nanmean(mat,axis=0))
arr=np.array(groups);boot=np.full((1000,50),np.nan)
for j in range(1000):
 sel=rng.integers(0,len(arr),len(arr));boot[j]=np.nanmean(arr[sel],axis=0)
for j,o in enumerate(offs):rows.append({'scheme':'circular_shifted_Pass_Filter','offset':o,'loci':int(np.isfinite(arr[:,j]).sum()),'mean_um':np.nanmean(arr[:,j]),'ci_low_um':np.nanquantile(boot[:,j],.025),'ci_high_um':np.nanquantile(boot[:,j],.975)})
pd.DataFrame(rows).to_csv(out/'6e_circular_shift_classification_control.csv',index=False)
