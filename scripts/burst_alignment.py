from _empirical_baseline_common import cohort,load,R
import pandas as pd, numpy as np

def main():
 a,b,m,e=cohort(); keys=['Cell_Line','Batch','Locus_ID']; dist='Corrected_XYZ_Distance_um'; rows=[]
 for cond,g in b.groupby('Cell_Line'):
  events=e[e.Cell_Line==cond]
  profiles=[]
  for _,ev in events.iterrows():
   q=g[(g.Batch==ev.Batch)&(g.Locus_ID==ev.Locus_ID)].set_index('C1_T_Value_frame')[dist]
   f=int(ev.C1_T_Value_frame); vals=[q.get(f+k,np.nan) for k in range(-25,25)]
   profiles.append(vals)
  if profiles:
   z=np.array(profiles,float); rows.append(pd.DataFrame({'condition':cond,'relative_frame':np.arange(-25,25),'n_events':np.isfinite(z).sum(0),'mean_distance_um':np.nanmean(z,axis=0)}))
 if rows:pd.concat(rows).to_csv(R/'burst_aligned_candidate_profiles.csv',index=False)
 # Published summary replot is explicitly separate
 pub=load(7); pub.to_csv(R/'figure6e_published_summary.csv',index=False)
if __name__=='__main__':main()
