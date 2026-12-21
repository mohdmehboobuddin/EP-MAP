import numpy as np,pandas as pd
from observation_sensitivity_metrics import load_focal,OUT,SEED,paired_effect,active_effect,euclidean_from_relative,stable_seed

def main():
 d=load_focal();cols=['Corrected_X_Distance_um','Corrected_Y_Distance_um','Corrected_Z_Distance_um'];valid=d[cols].notna().all(axis=1)&d.Corrected_XYZ_Distance_um.notna();base=d.loc[valid].copy();orig=base.Corrected_XYZ_Distance_um.to_numpy();vec=base[cols].to_numpy(); rows=[]
 thresholds=np.array([25,50,100,150,200])/1000
 for sd_nm in [0,10,25,50,75,100,150,200]:
  rng=np.random.default_rng(stable_seed(f'spatial:{sd_nm}')); reps=[]
  for rep in range(100):
   noise=rng.normal(0,sd_nm/1000,size=vec.shape);dist=np.linalg.norm(vec+noise,axis=1);z=base.copy();z['noisy_distance']=dist
   p=paired_effect(z,'noisy_distance');a=active_effect(z,'noisy_distance'); eff=p.difference.mean() if len(p) else np.nan; ag=(a.loc[True]-a.loc[False]) if True in a.index and False in a.index else np.nan
   reps.append({'realization':rep,'mean_abs_error_um':np.mean(abs(dist-orig)),'rms_deviation_um':np.sqrt(np.mean((dist-orig)**2)),'mean_distance_um':dist.mean(),'median_distance_um':np.median(dist),'paired_effect_um':eff,'active_effect_um':ag,'paired_effect_delta_nm':(eff-paired_effect(base).difference.mean())*1000,'active_effect_delta_nm':(ag-(active_effect(base).loc[True]-active_effect(base).loc[False]))*1000,**{f'threshold_{int(t*1000)}_discordance':np.mean((dist<t)!=(orig<t)) for t in thresholds}})
  x=pd.DataFrame(reps);x.insert(0,'added_sd_nm_per_axis',sd_nm);x.to_csv(OUT/f'spatial_noise_realizations_{sd_nm}nm.csv',index=False)
  row={'added_sd_nm_per_axis':sd_nm,'realizations':len(x)}
  for c in x.columns:
   if c in ['realization','added_sd_nm_per_axis']:continue
   row[c+'_mean']=x[c].mean();row[c+'_mc_sd']=x[c].std(ddof=1);row[c+'_q025']=x[c].quantile(.025);row[c+'_q975']=x[c].quantile(.975)
  rows.append(row)
 pd.DataFrame(rows).to_csv(OUT/'spatial_noise_summary.csv',index=False)
if __name__=='__main__':main()
