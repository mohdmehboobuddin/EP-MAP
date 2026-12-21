import numpy as np,pandas as pd
from observation_sensitivity_metrics import load_focal,OUT

def main():
 d=load_focal();d.Pass_Filter=d.Pass_Filter.fillna(False).astype(bool); rows=[]
 for tau in [0,30,60,120,180]:
  q=d.sort_values(['Batch','Locus_ID','C1_T_Value_frame']).copy()
  q['smoothed_signal']=q.groupby(['Batch','Locus_ID']).Norm_MS2_Signal.transform(lambda x:x if tau==0 else x.ewm(alpha=1-np.exp(-30/tau),adjust=False).mean())
  # causal transformation only; original Pass_Filter preserved and never replaced
  for lag in [-3,-2,-1,0,1,2,3]:
   corrs=[]
   for _,g in q.groupby(['Batch','Locus_ID']):
    x=g.Corrected_XYZ_Distance_um.to_numpy();y=g.smoothed_signal.to_numpy();
    if lag<0:x=x[-lag:];y=y[:lag]
    elif lag>0:x=x[:-lag];y=y[lag:]
    ok=np.isfinite(x)&np.isfinite(y)
    if ok.sum()>4 and np.std(x[ok])>0 and np.std(y[ok])>0:corrs.append(np.corrcoef(x[ok],y[ok])[0,1])
   rows.append({'tau_seconds':tau,'lag_frames_distance_minus_signal':lag,'loci_with_valid_corr':len(corrs),'mean_locus_pearson_r':np.mean(corrs) if corrs else np.nan,'median_locus_pearson_r':np.median(corrs) if corrs else np.nan,'experimental_Pass_Filter_modified':False})
 pd.DataFrame(rows).to_csv(OUT/'reporter_persistence_lagged_correlations.csv',index=False)
if __name__=='__main__':main()
