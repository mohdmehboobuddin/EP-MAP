from __future__ import annotations
import hashlib, json, platform
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'data'/'raw'; RESULTS=ROOT/'results'; FIG=ROOT/'figures'
RESULTS.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
FILES=[f'elife-41769-supp{i}-v1.csv' for i in (4,5,6,7)]
DOC={
'Cell_Line':('categorical','—','Experimental cell-line/condition label.'),'Batch':('categorical','—','Microscopy session/batch identifier.'),'Locus_ID':('categorical','—','Image/locus identifier; verify uniqueness within and across conditions.'),
'C1_T_Step_sec':('numeric','s','Channel 1 frame interval.'),'C1_TrackID':('categorical/integer','—','TrackMate track identifier, channel 1.'),'C2_TrackID':('categorical/integer','—','TrackMate track identifier, channel 2.'),'C1_Track_Length':('integer','frames','TrackMate track length, channel 1.'),'C2_Track_Length':('integer','frames','TrackMate track length, channel 2.'),'C1_SpotID':('categorical','—','TrackMate spot identifier, channel 1.'),'C2_SpotID':('categorical','—','TrackMate spot identifier, channel 2.'),
'Pass_Filter':('boolean','—','Per-frame MS2 signal passes the pipeline filters; frame-level burst/activity call.'),'Gauss_Filter':('boolean','—','Per-frame Gaussian fit passes KNN filter.'),'Noise_Filter':('boolean','—','Per-frame signal passes high-frequency noise filter.'),'Active_Transcribing':('boolean','—','Locus-level flag: any MS2 signal passed filter during that imaging session; not a frame-level burst call.'),'Norm_MS2_Signal':('numeric','relative a.u.','MS2 signal height normalized to background.'),'Relative Frame':('integer','frames','Frame offset relative to burst initiation in published summary.'),'Mann-Whitney P-Value':('numeric','p-value','Reported pairwise Mann–Whitney test p-value.'),
'Gaussian_Height_Threshold':('numeric','relative intensity','Minimum relative Gaussian height threshold.'),'Gaussian_Width_Threshold':('numeric','pixel variance/fit units','Maximum Gaussian width/variance threshold.'),'Background':('numeric','intensity units','Fitted local background offset.'),'Gaussian_Height':('numeric','intensity units','Fitted Gaussian amplitude.'),'Gaussian_Volume':('numeric','intensity×pixel²','Volume under fitted 2D Gaussian.'),'Local_Median':('numeric','intensity units','Median ROI pixel intensity.'),'R_Squared':('numeric','—','R² goodness of fit for Gaussian and image data.'),'T_Value_frame':('integer','frames','Imaging frame index.'),'C1_T_Value_frame':('integer','frames','Channel 1 frame index.'),'C2_T_Value_frame':('integer','frames','Channel 2 frame index.'),'C1_T_Value_sec':('numeric','s','Channel 1 elapsed imaging time.'),'C2_T_Value_sec':('numeric','s','Channel 2 elapsed imaging time.'),'X_Value_pixel':('numeric','pixels','MS2/locus X coordinate in image.'),'Y_Value_pixel':('numeric','pixels','MS2/locus Y coordinate in image.'),'X_Location':('numeric','pixels','Fitted Gaussian peak X coordinate.'),'Y_Location':('numeric','pixels','Fitted Gaussian peak Y coordinate.'),'Y_Sigma':('numeric','pixels/fit units','Fitted Gaussian Y width.'),'Z_Value_slice':('numeric','z slices','Z image slice index.'),
}
def description(c):
 if c in DOC:return DOC[c]
 if 'pixel' in c.lower():return ('numeric','pixels','Image-space coordinate or displacement; see field name/channel.')
 if 'slice' in c.lower():return ('numeric','z slices','Image stack slice coordinate.')
 if 'frame' in c.lower():return ('numeric','frames','Imaging frame/index or frame displacement.')
 if 'sec' in c.lower() or 'time' in c.lower():return ('numeric','s','Elapsed imaging time or frame interval.')
 if 'radians' in c.lower():return ('numeric','radians','Angular displacement/orientation field.')
 if 'distance' in c.lower() or 'displacement' in c.lower() or 'um' in c.lower():return ('numeric','µm','Spatial coordinate, distance, displacement, or interval in microns; infer precise meaning from field name.')
 if 'confidence' in c.lower():return ('numeric','µm','Published 95% confidence bound for mean distance.')
 if 'filter' in c.lower() or c=='Active_Transcribing':return ('boolean','—','Quality/activity classification; see article supplement documentation.')
 return ('numeric/text','not specified','Field description/unit not explicitly available in source notes; requires cautious interpretation.')

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def main():
 manifest=[]; dictrows=[]; loaded={}
 for name in FILES:
  p=RAW/name
  if not p.exists():
   manifest.append({'file':name,'available':False});continue
  df=pd.read_csv(p,na_values=['NA'],low_memory=False);loaded[name]=df
  manifest.append({'file':name,'available':True,'bytes':p.stat().st_size,'sha256':sha(p),'rows':len(df),'columns':len(df.columns),'numeric_columns':int(df.select_dtypes('number').shape[1]),'column_names':list(df.columns)})
  for c in df.columns:
   unit,doc,interp=description(c)
   dictrows.append({'dataset':name,'column':c,'dtype':str(df[c].dtype),'documented_unit':unit,'interpretation':interp,'missing_n':int(df[c].isna().sum()),'missing_pct':100*float(df[c].isna().mean())})
  if {'Cell_Line','Batch','Locus_ID'}<=set(df):
   ids=df[['Cell_Line','Batch','Locus_ID']].drop_duplicates()
   print(name,'ids raw distinct',df.Locus_ID.nunique(),'cell',df.Cell_Line.nunique(),'batch',df.Batch.nunique(),'hierarchy',len(ids))
   print('Locus_ID maps multiple cell/batch',int(ids.groupby('Locus_ID').size().gt(1).sum()))
   print('frames per locus describe',df.groupby(['Cell_Line','Batch','Locus_ID']).size().describe().to_dict())
  if {'Pass_Filter','Active_Transcribing','Locus_ID'}<=set(df):
   frame=df.groupby('Cell_Line',dropna=False).agg(frames=('Pass_Filter','size'),pass_filter_frames=('Pass_Filter','sum'),active_flag_true_rows=('Active_Transcribing','sum'))
   frame.to_csv(RESULTS/(name.replace('.csv','')+'_activity_by_cell_line.csv'))
   loc=df.groupby(['Cell_Line','Batch','Locus_ID'],dropna=False).agg(active_flag=('Active_Transcribing','max'),pass_filter_frames=('Pass_Filter','sum'),frames=('Pass_Filter','size'))
   loc.groupby(['Cell_Line','active_flag']).agg(loci=('frames','size'),frames=('frames','sum'),pass_filter_frames=('pass_filter_frames','sum')).to_csv(RESULTS/(name.replace('.csv','')+'_locus_activity.csv'))
  # Numeric summary is long-form, tractable at these file sizes.
  num=df.select_dtypes('number').describe().T.reset_index(names='column')
  num.insert(0,'dataset',name);num.to_csv(RESULTS/(name.replace('.csv','')+'_numeric_descriptives.csv'),index=False)
  # Sampling cadence/duration from elapsed time within locus, condition and batch.
  timecols=[c for c in df if c.endswith('_T_Value_sec')]
  for t in timecols:
   groups=[c for c in ['Cell_Line','Batch','Locus_ID'] if c in df]
   q=df[groups+[t]].dropna().drop_duplicates().sort_values(groups+[t])
   cad=q.groupby(groups)[t].diff().dropna()
   durations=q.groupby(groups)[t].agg(lambda x: x.max()-x.min())
   pd.DataFrame({'metric':['interval_median_sec','duration_median_sec','duration_min_sec','duration_max_sec'],'value':[cad.median(),durations.median(),durations.min(),durations.max()]}).to_csv(RESULTS/(name.replace('.csv','')+'_'+t+'_timing.csv'),index=False)
   condition='Cell_Line' if 'Cell_Line' in q else groups[0]
   rows=[]
   for cond, sub in q.groupby(condition):
    subgroups=[g for g in groups if g != condition]
    diffs=sub.groupby(subgroups)[t].diff().dropna() if subgroups else sub[t].diff().dropna()
    spans=sub.groupby(subgroups)[t].agg(lambda x:x.max()-x.min()) if subgroups else pd.Series([sub[t].max()-sub[t].min()])
    rows.append({'condition':cond,'n_locus_tracks':len(spans),'median_sampling_interval_sec':diffs.median(),'median_duration_sec':spans.median(),'min_duration_sec':spans.min(),'max_duration_sec':spans.max()})
   pd.DataFrame(rows).to_csv(RESULTS/(name.replace('.csv','')+'_'+t+'_timing_by_condition.csv'),index=False)
 pd.DataFrame(manifest).to_json(RESULTS/'source_data_audit_manifest.json',orient='records',indent=2)
 pd.DataFrame(dictrows).to_csv(RESULTS/'source_data_audit_column_dictionary.csv',index=False)
 # Missing paired localization pattern in supp6, by activity, batch, cell line, frame.
 s6=loaded.get('elife-41769-supp6-v1.csv')
 if s6 is not None:
  loccols=['Corrected_XYZ_Distance_um','XYZ_Distance_um','C1_X_Value_um','C2_X_Value_um']
  s6=s6.copy();s6['Localization_Missing']=s6[loccols].isna().any(axis=1)
  for group in [['Active_Transcribing','Pass_Filter'],['Cell_Line'],['Batch'],['C1_T_Value_frame']]:
   s6.groupby(group,dropna=False).agg(rows=('Localization_Missing','size'),missing=('Localization_Missing','sum'),missing_pct=('Localization_Missing','mean')).assign(missing_pct=lambda x:100*x.missing_pct).to_csv(RESULTS/('supp6_missing_by_'+'_'.join(group)+'.csv'))
  # diagnostic: missing percent by frame activity state
  tab=s6.groupby(['Active_Transcribing','Pass_Filter']).Localization_Missing.mean().unstack(fill_value=0)*100
  ax=tab.plot(kind='bar',figsize=(7,4));ax.set_ylabel('Rows with missing paired localization (%)');ax.set_title('Supp. 6 localization missingness by transcription flags');plt.tight_layout();plt.savefig(FIG/'supp6_missingness_by_activity.png',dpi=160);plt.close()
  # cadence/duration figure per locus record summarized by cell line
  if 'C1_T_Value_sec' in s6:
   d=s6.dropna(subset=['C1_T_Value_sec']).groupby(['Cell_Line','Batch','Locus_ID']).C1_T_Value_sec.agg(lambda x:x.max()-x.min()).reset_index(name='duration_sec')
   d.boxplot(column='duration_sec',by='Cell_Line',rot=45,figsize=(10,5));plt.suptitle('');plt.ylabel('Observed span per locus (s)');plt.tight_layout();plt.savefig(FIG/'supp6_observation_span_by_condition.png',dpi=160);plt.close()
 print('Wrote audit outputs under results/ and figures/.')
 print('VERSIONS',json.dumps({'python':platform.python_version(),**{k:__import__(k).__version__ for k in ['numpy','pandas','scipy','matplotlib','sklearn','statsmodels','requests']}},sort_keys=True))
if __name__=='__main__':main()




