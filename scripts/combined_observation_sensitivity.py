import numpy as np,pandas as pd
from observation_sensitivity_metrics import load_focal,OUT,stable_seed,paired_effect,active_effect

def main():
 d=load_focal();d.Pass_Filter=d.Pass_Filter.fillna(False).astype(bool);d.Active_Transcribing=d.Active_Transcribing.fillna(False).astype(bool); rows=[]
 for sec in [30,60,120,300]:
  factor=sec//30
  for noise in [0,50,100]:
   for miss in [0,.2,.4]:
    vals=[]
    for rep in range(100):
     rng=np.random.default_rng(stable_seed(f'combined:{sec}:{noise}:{miss}:{rep}'));phase=int(rng.integers(factor));z=d[(d.C1_T_Value_frame-1-phase)%factor==0].copy()
     xyz=['Corrected_X_Distance_um','Corrected_Y_Distance_um','Corrected_Z_Distance_um'];ok=z[xyz].notna().all(axis=1);mat=z.loc[ok,xyz].to_numpy()+rng.normal(0,noise/1000,size=(ok.sum(),3));z.loc[ok,'Corrected_XYZ_Distance_um']=np.linalg.norm(mat,axis=1)
     available=z[z.Corrected_XYZ_Distance_um.notna()];k=round(miss*len(available));drop=rng.choice(available.index,k,replace=False) if k else [] ;z.loc[drop,'Corrected_XYZ_Distance_um']=np.nan
     p=paired_effect(z);a=active_effect(z)
     vals.append({'rep':rep,'phase':phase,'obs_retention':len(z)/len(d),'valid_distance_rows':int(z.Corrected_XYZ_Distance_um.notna().sum()),'paired_effect_nm':p.difference.mean()*1000 if len(p) else np.nan,'paired_loci':len(p),'active_effect_nm':(a.loc[True]-a.loc[False])*1000 if True in a.index and False in a.index else np.nan})
    v=pd.DataFrame(vals);row={'interval_seconds':sec,'noise_sd_nm':noise,'extra_random_missing':miss,'reps':len(v),'phase_offsets_observed':int(v.phase.nunique())}
    for c in ['obs_retention','valid_distance_rows','paired_effect_nm','paired_loci','active_effect_nm']:
     row[c+'_mean']=v[c].mean();row[c+'_mc_sd']=v[c].std(ddof=1);row[c+'_first50_mean']=v[c].iloc[:50].mean();row[c+'_last50_mean']=v[c].iloc[50:].mean()
    rows.append(row)
 pd.DataFrame(rows).to_csv(OUT/'combined_factorial_summary.csv',index=False)
if __name__=='__main__':main()
