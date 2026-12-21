from _empirical_baseline_common import R
import pandas as pd, numpy as np

def main():
 x=pd.read_csv(R/'file5_file6_matched_frames.csv'); rng=np.random.default_rng(41769); out=[]
 if len(x):
  x=x[(x.Cell_Line=='Sox2-SCR_ESC') & x.Corrected_XYZ_Distance_um.notna()]
  loc=x.groupby(['Batch','Locus_ID']).agg(active=('Pass_Filter_5','max'),distance=('Corrected_XYZ_Distance_um','mean')).reset_index()
  a=loc[loc.active].distance.to_numpy(); b=loc[~loc.active].distance.to_numpy(); obs=float(a.mean()-b.mean()) if len(a) and len(b) else np.nan
  boot=[]
  for _ in range(1000):
   if len(a) and len(b):boot.append(rng.choice(a,len(a),replace=True).mean()-rng.choice(b,len(b),replace=True).mean())
  out=[{'analysis':'locus bootstrap difference active-inactive mean corrected distance','n_active_loci':len(a),'n_inactive_loci':len(b),'effect_um':obs,'ci2.5':float(np.quantile(boot,.025)) if boot else np.nan,'ci97.5':float(np.quantile(boot,.975)) if boot else np.nan,'seed':41769,'resamples':1000}]
 pd.DataFrame(out).to_csv(R/'dependence_aware_preliminary.csv',index=False)
if __name__=='__main__':main()
