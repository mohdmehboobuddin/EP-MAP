from pathlib import Path
import hashlib, json
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, mannwhitneyu, rankdata, spearmanr
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]; RAW=ROOT/'data/raw'; OUT=ROOT/'results/paired_spatial_transcription'; FIG=ROOT/'figures/paired_spatial_transcription'; SEED=41769; B=10000; FOCAL='Sox2-MS2_ESC'; DIST='Corrected_XYZ_Distance_um'; KEY=['Cell_Line','Batch','Locus_ID','C1_T_Value_frame']
OUT.mkdir(parents=True,exist_ok=True); FIG.mkdir(parents=True,exist_ok=True)
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for z in iter(lambda:f.read(1<<20),b''):h.update(z)
 return h.hexdigest()
def bootstrap_diff(a,b,n=B):
 rng=np.random.default_rng(SEED);a=np.asarray(a,float);b=np.asarray(b,float)
 if len(a)==0 or len(b)==0:return (np.nan,np.nan)
 vals=np.empty(n)
 for i in range(n): vals[i]=rng.choice(a,len(a),replace=True).mean()-rng.choice(b,len(b),replace=True).mean()
 return tuple(np.quantile(vals,[.025,.975]))
def detect_starts(frames,positive):
 order=np.argsort(frames); fr=np.asarray(frames)[order]; pos=pd.Series(positive).iloc[order].fillna(False).astype(bool).to_numpy(); starts=[]
 for i in range(3,len(fr)):
  if pos[i] and fr[i-1]==fr[i]-1 and fr[i-2]==fr[i]-2 and fr[i-3]==fr[i]-3 and not pos[i-1:i].any() and not pos[i-3:i].any():starts.append(int(fr[i]))
 return starts
def load():
 a=pd.read_csv(RAW/'elife-41769-supp5-v1.csv',na_values=['NA']);b=pd.read_csv(RAW/'elife-41769-supp6-v1.csv',na_values=['NA']);a=a[a.Cell_Line==FOCAL].copy();b=b[b.Cell_Line==FOCAL].copy();return a,b
def savefig(fig,name):
 fig.savefig(FIG/(name+'.png'),dpi=300,bbox_inches='tight');fig.savefig(FIG/(name+'.svg'),bbox_inches='tight');plt.close(fig)
def main():
 before={str(i):sha(RAW/f'elife-41769-supp{i}-v1.csv') for i in [4,5,6,7]}
 a,b=load(); a['Pass_Filter']=a.Pass_Filter.fillna(False).astype(bool);b['Pass_Filter']=b.Pass_Filter.fillna(False).astype(bool);b['Active_Transcribing']=b.Active_Transcribing.fillna(False).astype(bool)
 # join audit across full data
 af=pd.read_csv(RAW/'elife-41769-supp5-v1.csv',na_values=['NA']);bf=pd.read_csv(RAW/'elife-41769-supp6-v1.csv',na_values=['NA'])
 m=af.merge(bf[KEY+['Pass_Filter']],on=KEY,how='outer',indicator=True,suffixes=('_5','_6'),validate='one_to_one')
 both=m[m._merge=='both'].copy();both['direction']=np.select([both.Pass_Filter_5.astype(bool)&~both.Pass_Filter_6.astype(bool),~both.Pass_Filter_5.astype(bool)&both.Pass_Filter_6.astype(bool)],['file5_only_positive','file6_only_positive'],'agree')
 conf=both[both.direction!='agree']; conf.to_csv(OUT/'all_53_disagreements.csv',index=False)
 conf.groupby(['Cell_Line','Batch','Locus_ID','C1_T_Value_frame','direction']).size().reset_index(name='n').to_csv(OUT/'disagreement_register.csv',index=False)
 unmatched=m[m._merge!='both'].copy(); unmatched.to_csv(OUT/'unmatched_file6_file5.csv',index=False)
 # focal paired frame-level distance by locus/state
 d=b.dropna(subset=[DIST]).copy(); d['burst']=d.Pass_Filter
 loc=d.groupby(['Batch','Locus_ID','Active_Transcribing','burst'])[DIST].mean().unstack('burst')
 loc=loc.dropna(subset=[False,True]); loc['paired_diff_burst_minus_nonburst']=loc[True]-loc[False];loc.to_csv(OUT/'6d_paired_locus.csv')
 dif=loc.paired_diff_burst_minus_nonburst.to_numpy(); ci=bootstrap_diff(dif,np.zeros_like(dif))
 dz=dif.mean()/dif.std(ddof=1) if len(dif)>1 else np.nan
 w=wilcoxon(dif) if len(dif) else None
 summary={'focal_condition':FOCAL,'eligible_loci_6d':len(dif),'mean_paired_difference_um':float(np.mean(dif)) if len(dif) else None,'median_paired_difference_um':float(np.median(dif)) if len(dif) else None,'sd_paired_difference_um':float(np.std(dif,ddof=1)) if len(dif)>1 else None,'cohen_dz':float(dz),'wilcoxon_p':float(w.pvalue) if w else None,'bootstrap_ci95_um':ci,'bootstrap_resamples':B,'seed':SEED}
 (OUT/'6d_paired_summary.json').write_text(json.dumps(summary,indent=2))
 per=[]
 for batch,g in loc.reset_index().groupby('Batch'):
  z=g.paired_diff_burst_minus_nonburst;per.append({'Batch':batch,'loci':len(z),'mean_diff_um':z.mean(),'median_diff_um':z.median()})
 pd.DataFrame(per).to_csv(OUT/'6d_per_batch.csv',index=False)
 # original-style locus average by state compared independent rank test per-cell summaries
 cells=loc.reset_index(); mw=mannwhitneyu(cells[True],cells[False],alternative='two-sided') if False else None
 raw=d.groupby(['Locus_ID','burst'])[DIST].mean().unstack().dropna(); mw=mannwhitneyu(raw[True],raw[False]);ci_orig=bootstrap_diff(raw[True],raw[False])
 pd.DataFrame([{'n_loci_both_states':len(raw),'mean_burst_um':raw[True].mean(),'mean_nonburst_um':raw[False].mean(),'difference_um':raw[True].mean()-raw[False].mean(),'mann_whitney_p':mw.pvalue,'bootstrap_ci_low':ci_orig[0],'bootstrap_ci_high':ci_orig[1]}]).to_csv(OUT/'6d_original_style_proxy.csv',index=False)
 # 6G locus mean by Active_Transcribing
 g=d.groupby(['Batch','Locus_ID','Active_Transcribing'])[DIST].mean().reset_index(); act=g[g.Active_Transcribing][DIST].to_numpy(); ina=g[~g.Active_Transcribing][DIST].to_numpy();ci_g=bootstrap_diff(act,ina)
 pooled=np.sqrt(((len(act)-1)*act.var(ddof=1)+(len(ina)-1)*ina.var(ddof=1))/(len(act)+len(ina)-2)); rbc=2*mannwhitneyu(act,ina).statistic/(len(act)*len(ina))-1
 gsum={'active_loci':len(act),'inactive_loci':len(ina),'active_mean_um':float(act.mean()),'active_median_um':float(np.median(act)),'inactive_mean_um':float(ina.mean()),'inactive_median_um':float(np.median(ina)),'mean_diff_active_minus_inactive_um':float(act.mean()-ina.mean()),'standardized_mean_difference':float((act.mean()-ina.mean())/pooled),'rank_biserial_active_vs_inactive':float(rbc),'mann_whitney_p':float(mannwhitneyu(act,ina).pvalue),'bootstrap_ci95_um':ci_g,'resamples':B,'seed':SEED}
 (OUT/'6g_summary.json').write_text(json.dumps(gsum,indent=2))
 loo=[]
 for batch in sorted(g.Batch.unique()):
  z=g[g.Batch!=batch];aa=z[z.Active_Transcribing][DIST];ii=z[~z.Active_Transcribing][DIST];loo.append({'omitted_batch':batch,'n_active':len(aa),'n_inactive':len(ii),'difference_um':aa.mean()-ii.mean()})
 pd.DataFrame(loo).to_csv(OUT/'6g_leave_one_batch_out.csv',index=False)
 # events / burst intervals focal file6; exclude no onset based edge; keep eligibility separate
 events=[];burst_frames=[]
 for (batch,locus),q in b.sort_values('C1_T_Value_frame').groupby(['Batch','Locus_ID']):
  q=q.sort_values('C1_T_Value_frame'); fr=q.C1_T_Value_frame.to_numpy(); pos=q.Pass_Filter.to_numpy(); starts=detect_starts(fr,pos)
  for ix,s in enumerate(starts):
   events.append({'Batch':batch,'Locus_ID':locus,'start_frame':s,'full_window_eligible':bool(s>=25 and s<=35),'at_boundary':bool(s<25 or s>35)})
   end=starts[ix+1]-1 if ix+1<len(starts) else int(max(fr[pos])) if pos.any() else s
   for f in range(s,end+1):burst_frames.append((batch,locus,f))
 ev=pd.DataFrame(events)
 # candidate event boundaries: full window requires offsets -24..+25 within frames 1..60
 ev.to_csv(OUT/'candidate_event_register.csv',index=False)
 ev[ev.full_window_eligible].to_csv(OUT/'candidate_events_full_window.csv',index=False)
 # conflict proximity to nearest focal onset, report only and never harmonize calls
 fc=conf[conf.Cell_Line==FOCAL].copy(); starts=ev[['Batch','Locus_ID','start_frame']]
 if len(fc) and len(starts):
  near=fc.merge(starts,on=['Batch','Locus_ID'],how='left');near['frames_from_nearest_candidate']=abs(near.C1_T_Value_frame-near.start_frame)
  near.to_csv(OUT/'focal_disagreements_vs_candidate_onsets.csv',index=False)
 # Unmatched file6 rows classified by how far the exact-key mismatch extends
 um=m[m._merge=='right_only'].copy(); keybase=['Cell_Line','Batch','Locus_ID']
 ids5=set(map(tuple,af[keybase].drop_duplicates().to_numpy()))
 ids5l=set(af.Locus_ID.unique()); ids5cb=set(map(tuple,af[['Cell_Line','Batch']].drop_duplicates().to_numpy()))
 um['unmatched_reason']=um.apply(lambda r:'same_locus_condition_batch_frame_absent' if tuple(r[k] for k in keybase) in ids5 else ('same_locus_id_other_condition_or_batch' if r.Locus_ID in ids5l else ('same_condition_batch_other_locus' if (r.Cell_Line,r.Batch) in ids5cb else 'condition_batch_not_in_file5')),axis=1)
 um.groupby(['Cell_Line','Batch','unmatched_reason']).size().reset_index(name='rows').to_csv(OUT/'unmatched_file6_reasons.csv',index=False)
 pd.DataFrame(burst_frames,columns=['Batch','Locus_ID','frame']).drop_duplicates().to_csv(OUT/'reconstructed_burst_intervals.csv',index=False)
 # event offsets -24..25, profiles and alternatives controls per locus
 bidx=b.set_index(['Batch','Locus_ID','C1_T_Value_frame']); offs=np.arange(-24,26); profile=[]; control=[]
 ev=ev.copy()
 for offset in offs:
  vals=[]; unique=set()
  for e in ev.itertuples():
   k=(e.Batch,e.Locus_ID,e.start_frame+offset)
   try:v=bidx.loc[k,DIST]
   except KeyError:continue
   if pd.notna(v): vals.append(float(v));unique.add((e.Batch,e.Locus_ID))
  profile.append({'offset':offset,'n_observations':len(vals),'n_loci':len(unique),'mean_um':np.mean(vals) if vals else np.nan})
 pd.DataFrame(profile).to_csv(OUT/'6e_event_profile.csv',index=False)
 pub=pd.read_csv(RAW/'elife-41769-supp7-v1.csv');pub.to_csv(OUT/'6e_published_reference.csv',index=False)
 # controls: sample eligible within-locus times using fixed rng, preserve locus source; alternatives clearly labeled
 rng=np.random.default_rng(SEED); validframes={k: q.C1_T_Value_frame.to_numpy() for k,q in b.groupby(['Batch','Locus_ID'])}
 for scheme in ['within_locus_random','time_matched','circular_shift']:
  valsby={int(o):[] for o in offs}
  for e in ev.itertuples():
   frames=validframes[(e.Batch,e.Locus_ID)]
   if scheme=='within_locus_random': anchor=int(rng.choice(frames))
   elif scheme=='time_matched': anchor=int(rng.choice(frames[(frames>=e.start_frame-3)&(frames<=e.start_frame+3)])) if np.any((frames>=e.start_frame-3)&(frames<=e.start_frame+3)) else None
   else: anchor=int(frames[(np.where(frames==e.start_frame)[0][0]+int(rng.integers(4,len(frames)-4)))%len(frames)]) if len(frames)>8 and e.start_frame in frames else None
   if anchor is None:continue
   for o in offs:
    k=(e.Batch,e.Locus_ID,anchor+int(o))
    try:v=bidx.loc[k,DIST]
    except KeyError:continue
    if pd.notna(v):valsby[int(o)].append(float(v))
  for o in offs:control.append({'scheme':scheme,'offset':int(o),'n_observations':len(valsby[int(o)]),'mean_um':np.mean(valsby[int(o)]) if valsby[int(o)] else np.nan})
 pd.DataFrame(control).to_csv(OUT/'6e_random_controls.csv',index=False)
 # compare published means to candidate; alignment frames differ window indexing so exact only intersect offsets
 our=pd.DataFrame(profile); merged=pub.merge(our,left_on='Relative Frame',right_on='offset',how='inner'); x=merged['Mean Distance for Burst Set (um)']; y=merged.mean_um; dd=(y-x)*1000
 comp={'n_offsets':len(merged),'RMSE_nm':float(np.sqrt(np.nanmean(dd**2))),'MAE_nm':float(np.nanmean(abs(dd))),'mean_signed_difference_nm':float(np.nanmean(dd))};(OUT/'6e_comparison_metrics.json').write_text(json.dumps(comp,indent=2))
 # F raster raw calls with rank by number positives
 raster=b.pivot_table(index='Locus_ID',columns='C1_T_Value_frame',values='Pass_Filter',aggfunc='max',fill_value=False); order=raster.sum(axis=1).sort_values(ascending=False).index; arr=raster.loc[order].astype(int).to_numpy()
 fsum=b.groupby('Locus_ID').agg(burst_frames=('Pass_Filter','sum'),mean_distance=(DIST,'mean'),transcribing=('Active_Transcribing','max')).reindex(order).reset_index()
 fsum.to_csv(OUT/'6f_ranked_locus_trajectories.csv',index=False)
 cor=[]
 for state,gg in fsum.groupby('transcribing'):
  rho,pv=spearmanr(gg.burst_frames,gg.mean_distance,nan_policy='omit');cor.append({'Active_Transcribing':bool(state),'loci':len(gg),'spearman_rho':rho,'p_value':pv})
 pd.DataFrame(cor).to_csv(OUT/'6f_rank_distance_correlations.csv',index=False)
 fig,ax=plt.subplots(figsize=(12,7));ax.imshow(arr,aspect='auto',interpolation='nearest',cmap='Blues');ax.set(title='Approximate Figure 6F raster: focal Sox2-MS2_ESC',xlabel='Frame (30 s interval)',ylabel='Loci ranked by positive Pass_Filter frames');savefig(fig,'6f_raster_approx')
 # plots D, paired, E, obs, G, forest, missingness, discord
 fig,ax=plt.subplots(figsize=(5,4));ax.boxplot([raw[False],raw[True]],tick_labels=['Non-burst frames','Burst frames']);ax.set_ylabel('Mean corrected XYZ distance per locus (µm)');ax.set_title('6D focal condition: locus summaries');savefig(fig,'6d_original_style_proxy')
 fig,ax=plt.subplots(figsize=(5,4));ax.hist(dif,bins=20);ax.axvline(0,color='black',lw=1);ax.set(xlabel='Burst − non-burst mean distance (µm)',ylabel='Loci',title=f'6D paired differences (n={len(dif)})');savefig(fig,'6d_paired_differences')
 fig,ax=plt.subplots(figsize=(7,4));ax.plot(pub['Relative Frame'],pub['Mean Distance for Burst Set (um)'],label='Published burst mean');ax.fill_between(pub['Relative Frame'],pub['Burst Set 95% Confidence Lower Limit'],pub['Burst Set 95% Confidence Upper Limit'],alpha=.2);ax.plot(our.offset,our.mean_um,label='Reconstructed candidate');ax.set(xlabel='Relative frame',ylabel='Distance (µm)',title='6E published summary vs candidate');ax.legend();savefig(fig,'6e_published_vs_reconstructed')
 fig,ax=plt.subplots(figsize=(7,4));ax.plot(our.offset,our.n_observations);ax.set(xlabel='Relative frame',ylabel='Valid distance observations',title='6E contributing observations');savefig(fig,'6e_contributing_observations')
 fig,ax=plt.subplots(figsize=(5,4));ax.boxplot([ina,act],tick_labels=[f'Inactive (n={len(ina)})',f'Active (n={len(act)})']);ax.set_ylabel('Mean corrected XYZ distance (µm)');ax.set_title('6G focal condition');savefig(fig,'6g_focal_comparison')
 fig,ax=plt.subplots(figsize=(6,4));ax.errorbar([0],[gsum['mean_diff_active_minus_inactive_um']],yerr=[[gsum['mean_diff_active_minus_inactive_um']-ci_g[0]],[ci_g[1]-gsum['mean_diff_active_minus_inactive_um']]],fmt='o');ax.axhline(0,color='black');ax.set(xticks=[0],xticklabels=['6G active − inactive'],ylabel='Difference in mean distance (µm)');savefig(fig,'bootstrap_effect_forest')
 # coverage sensitivity
 sens=[]
 for tail in [0,5,10]:
  z=b[b.C1_T_Value_frame<=60-tail] if tail else b
  cov=z.groupby(['Batch','Locus_ID']).agg(coverage=(DIST,lambda x:x.notna().mean()),active=('Active_Transcribing','max'),distance=(DIST,'mean')).reset_index()
  for threshold in [0,.7,.8,.9]:
   w=cov[cov.coverage>=threshold] if threshold else cov
   aa=w[w.active].distance.dropna();ii=w[~w.active].distance.dropna(); ci=bootstrap_diff(aa,ii)
   sens.append({'final_frames_excluded':tail,'min_coverage':threshold,'active_loci':len(aa),'inactive_loci':len(ii),'retention':len(w)/len(cov),'difference_um':aa.mean()-ii.mean() if len(aa) and len(ii) else np.nan,'ci_low':ci[0],'ci_high':ci[1],'mw_p':mannwhitneyu(aa,ii).pvalue if len(aa) and len(ii) else np.nan})
 ss=pd.DataFrame(sens);ss.to_csv(OUT/'missingness_sensitivity.csv',index=False)
 fig,ax=plt.subplots(figsize=(8,5));q=ss[ss.final_frames_excluded==0];ax.errorbar(q.difference_um,q.min_coverage,xerr=[q.difference_um-q.ci_low,q.ci_high-q.difference_um],fmt='o');ax.axvline(0,color='black');ax.set(xlabel='Active − inactive mean distance (µm), 95% locus bootstrap CI',ylabel='Minimum localization coverage');savefig(fig,'missingness_sensitivity_forest')
 fig,ax=plt.subplots(figsize=(7,4));conf.groupby('Cell_Line').size().plot(kind='bar',ax=ax);ax.set(ylabel='Conflicting matched frames',title='File 5 vs file 6 transcription calls');savefig(fig,'transcription_call_discrepancies')
 after={str(i):sha(RAW/f'elife-41769-supp{i}-v1.csv') for i in [4,5,6,7]}
 (OUT/'hash_verification.json').write_text(json.dumps({'before':before,'after':after,'unchanged':before==after},indent=2))
 print(json.dumps({'6D':summary,'6G':gsum,'join':{'matched':len(both),'disagreements':len(conf),'unmatched_file6':int((m._merge=='right_only').sum())},'events':len(events),'candidate_events':len(ev),'full_window_events':int(ev.full_window_eligible.sum()),'6E':comp},indent=2))
if __name__=='__main__':main()






