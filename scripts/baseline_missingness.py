from _empirical_baseline_common import load,R
import pandas as pd

def main():
 d=load(6);d['loc_missing']=d.Corrected_XYZ_Distance_um.isna();d['relative_frame']=d.C1_T_Value_frame
 for g in [['Active_Transcribing','Pass_Filter'],['Cell_Line'],['Batch'],['relative_frame']]:
  d.groupby(g).loc_missing.agg(['size','sum','mean']).to_csv(R/('missingness_'+'_'.join(g)+'.csv'))
 # complete case vs all-locus flags; no imputation
 cc=d.dropna(subset=['Corrected_XYZ_Distance_um']).groupby(['Cell_Line','Locus_ID']).agg(active=('Active_Transcribing','max'),mean_distance=('Corrected_XYZ_Distance_um','mean')).reset_index()
 cc.to_csv(R/'missingness_complete_case_locus.csv',index=False)
if __name__=='__main__':main()
