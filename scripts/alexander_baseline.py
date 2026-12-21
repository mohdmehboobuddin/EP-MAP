from _empirical_baseline_common import cohort,load,R
import pandas as pd
from scipy.stats import mannwhitneyu

def main():
 a,b,m,e=cohort(); b=b.copy(); b['distance']=b.Corrected_XYZ_Distance_um
 rows=[]
 for cond,g in b.groupby('Cell_Line'):
  g=g.dropna(subset=['distance'])
  active=g[g.Pass_Filter.astype(bool)].groupby('Locus_ID').distance.mean()
  inactive=g[~g.Pass_Filter.astype(bool)].groupby('Locus_ID').distance.mean()
  if len(active) and len(inactive):
   rows.append({'panel':'6D_proxy','condition':cond,'active_loci_n':len(active),'inactive_loci_n':len(inactive),'active_mean_um':active.mean(),'inactive_mean_um':inactive.mean(),'mean_difference_um':active.mean()-inactive.mean(),'mann_whitney_p_locus_means':mannwhitneyu(active,inactive).pvalue})
 pd.DataFrame(rows).to_csv(R/'baseline_6d_locus_proxy.csv',index=False)
 # 6G group by locus-level Active_Transcribing within conditions, not frame independence
 loc=b.groupby(['Cell_Line','Batch','Locus_ID']).agg(active=('Active_Transcribing','max'),distance=('Corrected_XYZ_Distance_um','mean')).dropna()
 rows=[]
 for cond,g in loc.groupby(level=0):
  v=g.reset_index(); t=v[v.active].distance; c=v[~v.active].distance
  if len(t) and len(c):rows.append({'panel':'6G_proxy','condition':cond,'transcribing_loci_n':len(t),'nontranscribing_loci_n':len(c),'difference_um':t.mean()-c.mean(),'p_locus_mw':mannwhitneyu(t,c).pvalue})
 pd.DataFrame(rows).to_csv(R/'baseline_6g_locus_proxy.csv',index=False)
if __name__=='__main__':main()
