import pandas as pd,numpy as np
from observation_sensitivity_metrics import load_focal,paired_effect,active_effect,detect_starts,boot_ci,OUT,SEED

def main():
 d=load_focal();d.Pass_Filter=d.Pass_Filter.fillna(False).astype(bool);d.Active_Transcribing=d.Active_Transcribing.fillna(False).astype(bool); rows=[]; phases=[]; baseline_events={k:detect_starts(g.C1_T_Value_frame,g.Pass_Filter) for k,g in d.groupby(['Batch','Locus_ID'])}
 base_active=set(d.groupby(['Batch','Locus_ID']).Active_Transcribing.max().loc[lambda x:x].index)
 basepaired=paired_effect(d);base6d=basepaired.difference.mean(); baseact=active_effect(d);base6g=baseact.loc[True]-baseact.loc[False]
 for sec in [30,60,90,120,150,180,240,300]:
  factor=sec//30
  for phase in range(factor):
   sampled=[]
   for _,g in d.groupby(['Batch','Locus_ID'],sort=False):sampled.append(g[(g.C1_T_Value_frame-1-phase)%factor==0])
   z=pd.concat(sampled,ignore_index=True); per=paired_effect(z); ae=active_effect(z)
   active_loci=set(z.groupby(['Batch','Locus_ID']).Active_Transcribing.max().loc[lambda x:x].index); detected=set(z[z.Pass_Filter].groupby(['Batch','Locus_ID']).size().index)
   # retain reference starts that are observed at a sampled positive timestamp
   event_keep=0;redetect=0
   for key,starts in baseline_events.items():
    q=z[(z.Batch==key[0])&(z.Locus_ID==key[1])].set_index('C1_T_Value_frame')
    for st in starts:
     if st in q.index and bool(q.loc[st,'Pass_Filter']):event_keep+=1
    redetect+=len(detect_starts(q.index.to_numpy(),q.Pass_Filter.to_numpy())) if len(q) else 0
   posfrac=float(z.Pass_Filter.mean()) if len(z) else np.nan
   common=per.index.intersection(basepaired.index)
   paired_delta=(per.loc[common,'difference'].to_numpy()-basepaired.loc[common,'difference'].to_numpy()) if len(common) else np.array([])
   paired_delta_ci=boot_ci(paired_delta,f'temporal-delta:{sec}:{phase}',n=2000) if len(paired_delta) else [np.nan,np.nan]
   for mode in ['joint','spatial_only_original_transcription']:
    # spatial-only uses spatially sampled rows but original call at those timestamps; same pair states by construction.
    out={'interval_seconds':sec,'factor':factor,'phase_offset':phase,'mode':mode,'rows':len(z),'distance_observed':int(z.Corrected_XYZ_Distance_um.notna().sum()),'observation_retention':len(z)/len(d),'positive_frame_fraction':posfrac,'active_loci_detected':len(detected&base_active),'active_locus_retention':len(detected&base_active)/len(base_active),'reference_events_retained':event_keep,'reference_event_retention':event_keep/max(1,sum(map(len,baseline_events.values()))),'re_detected_candidate_events_fixed_sampled_frame_rule':redetect,'eligible_6d_loci':len(per),'paired_effect_nm':float(per.difference.mean()*1000) if len(per) else np.nan,'paired_effect_deviation_nm':float((per.difference.mean()-base6d)*1000) if len(per) else np.nan,'paired_effect_change_paired_locus_ci_low_nm':paired_delta_ci[0]*1000,'paired_effect_change_paired_locus_ci_high_nm':paired_delta_ci[1]*1000,'paired_effect_change_ci_width_nm':(paired_delta_ci[1]-paired_delta_ci[0])*1000,'active_inactive_effect_nm':float((ae.loc[True]-ae.loc[False])*1000) if True in ae.index and False in ae.index else np.nan,'active_effect_deviation_nm':float(((ae.loc[True]-ae.loc[False])-base6g)*1000) if True in ae.index and False in ae.index else np.nan}
    rows.append(out)
   phases.append({'interval_seconds':sec,'factor':factor,'phase_offset':phase,'paired_effect_nm':float(per.difference.mean()*1000) if len(per) else np.nan})
 pd.DataFrame(rows).to_csv(OUT/'temporal_all_phases.csv',index=False)
 x=pd.DataFrame(rows);summ=x.groupby(['interval_seconds','mode']).agg(offsets=('phase_offset','nunique'),mean_obs_retention=('observation_retention','mean'),min_obs_retention=('observation_retention','min'),mean_active_retention=('active_locus_retention','mean'),mean_event_retention=('reference_event_retention','mean'),mean_paired_effect_nm=('paired_effect_nm','mean'),offset_sd_paired_effect_nm=('paired_effect_nm','std'),mean_paired_change_ci_width_nm=('paired_effect_change_ci_width_nm','mean'),mean_active_effect_nm=('active_inactive_effect_nm','mean'),offset_sd_active_effect_nm=('active_inactive_effect_nm','std')).reset_index();summ.to_csv(OUT/'temporal_summary.csv',index=False)
if __name__=='__main__':main()
