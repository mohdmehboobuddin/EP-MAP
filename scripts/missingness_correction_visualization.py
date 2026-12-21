import json, numpy as np, pandas as pd
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];R=ROOT/'results/missingness_corrections';F=ROOT/'figures/missingness_corrections';F.mkdir(parents=True,exist_ok=True)
def save(fig,name):
 fig.savefig(F/(name+'.png'),dpi=300,bbox_inches='tight')
 fig.savefig(F/(name+'.svg'),bbox_inches='tight')
 plt.close(fig)
def main():
 c=pd.read_csv(R/'combined_factorial_summary.csv')
 # Combined metrics use separate denominators.
 g=c.groupby('interval_seconds').agg(frame=('frame_row_retention_mean','mean'),transcription=('transcription_observation_retention_mean','mean'),spatial=('spatial_retention_vs_undegraded_reference_mean','mean'))
 fig,ax=plt.subplots(figsize=(7,4))
 for col,label in [('frame','Frame rows'),('transcription','Transcription observations'),('spatial','Valid spatial observations / full reference')]:ax.plot(g.index,g[col],marker='o',label=label)
 ax.set(xlabel='Sampling interval (s)',ylabel='Retention fraction',ylim=(0,1.03),title='Retention uses separate observation denominators');ax.legend(fontsize=8);save(fig,'corrected_retention_denominators')
 t=pd.read_csv(R/'temporal_retention_events.csv');tg=t.groupby('interval_seconds').agg(exact=('exact_onset_retention','mean'),detect=('reference_burst_detectability','mean'),independent=('independent_redetected_events','mean'),delay=('mean_delay_s_detectable_bursts','mean'))
 fig,ax=plt.subplots(figsize=(7,4));ax.plot(tg.index,tg.exact,marker='o',label='A. Exact onset frame');ax.plot(tg.index,tg.detect,marker='o',label='B. Burst interval detectable');ax.set(xlabel='Sampling interval (s)',ylabel='Fraction of 95 reference events',ylim=(0,1.03),title='Reference burst visibility');ax.legend();save(fig,'event_exact_and_interval_retention')
 fig,ax=plt.subplots(figsize=(7,4));ax.plot(tg.index,tg.independent/95,marker='o');ax.set(xlabel='Sampling interval (s)',ylabel='Redetected candidate events / 95 reference events',title='C. Independently redetected candidates');save(fig,'event_redetected_counts')
 fig,ax=plt.subplots(figsize=(7,4));ax.plot(tg.index,tg.delay,marker='o');ax.set(xlabel='Sampling interval (s)',ylabel='Delay from reference onset to first retained positive (s)',title='Observed onset visibility delay');save(fig,'event_first_positive_delay')
 prof=pd.read_csv(R/'event_aligned_profiles.csv')
 q=prof[prof.alignment.eq('reference_onsets')].groupby(['interval_seconds','offset_seconds']).agg(mean=('mean_distance_nm','mean'),events=('n_events','mean'),loci=('n_loci','mean'),observations=('n_observations','mean')).reset_index()
 fig,ax=plt.subplots(figsize=(8,5))
 for sec in [30,60,120,300]:
  z=q[q.interval_seconds.eq(sec)];ax.plot(z.offset_seconds,z['mean'],marker='.',label=f'{sec}s')
 ax.set(xlabel='Offset from reference onset (s)',ylabel='Mean corrected distance (nm)',title='Reference-onset aligned profiles (observed offsets only)');ax.legend(title='Sampling');save(fig,'event_aligned_reference_profiles')
 pc=pd.read_csv(R/'event_profile_comparison.csv')
 ps=pc.groupby(['interval_seconds','alignment']).agg(rmse=('rmse_nm','mean'),mae=('mae_nm','mean'),support=('supported_offsets','mean')).reset_index()
 fig,ax=plt.subplots(figsize=(7,4))
 for a,z in ps.groupby('alignment'):ax.plot(z.interval_seconds,z.rmse,marker='o',label=a)
 ax.set(xlabel='Sampling interval (s)',ylabel='Profile RMSE (nm)',title='RMSE at mutually supported offsets');ax.legend(fontsize=8);save(fig,'event_profile_rmse')
 m=pd.read_csv(R/'missingness_summary.csv')
 fig,ax=plt.subplots(figsize=(7,4))
 for scheme,z in m.groupby('scheme'):ax.plot(z.target_extra_fraction*100,z.positive_state_retention,marker='o',label=f'{scheme}: positive')
 ax.set(xlabel='Additional removal target (% of observed spatial records)',ylabel='Positive-frame spatial retention',ylim=(0,1.03),title='State-specific localization retention');ax.legend(fontsize=6);save(fig,'missingness_positive_retention')
 fig,ax=plt.subplots(figsize=(7,4))
 for scheme,z in m.groupby('scheme'):ax.plot(z.target_extra_fraction*100,z.probability_paired_effect_positive,marker='o',label=scheme)
 ax.axhline(.5,color='black',lw=.7);ax.set(xlabel='Additional removal target (%)',ylabel='Realizations with positive paired effect',ylim=(0,1),title='Paired-effect sign frequency across 100 runs');ax.legend(fontsize=6);save(fig,'missingness_sign_probability')
 ds=pd.read_csv(R/'distance_missingness_direction_strength_summary.csv')
 fig,ax=plt.subplots(figsize=(7,4));ax.errorbar(ds.beta_per_zscore,ds.mean_paired_effect_nm,yerr=1.96*ds.mc_se_paired_effect_nm,marker='o',capsize=3);ax.axhline(0,color='black',lw=.7);ax.set(xlabel='Distance selection weight exponent (per SD)',ylabel='Paired effect after removal (nm)',title='Hypothetical distance-dependent missingness');save(fig,'distance_missingness_direction_sensitivity')
 conv=pd.read_csv(R/'missingness_convergence.csv')
 fig,ax=plt.subplots(figsize=(7,4))
 for (s,b),z in conv.groupby(['scheme','beta']):ax.plot(z.N,z.mean_paired_effect_delta_nm,marker='o',label=f'{s}, beta={b}')
 ax.set(xlabel='Monte Carlo realizations',ylabel='Mean paired-effect change (nm)',title='Monte Carlo running-mean convergence');ax.legend(fontsize=7);save(fig,'missingness_mc_convergence')
 u=pd.read_csv(R/'dependence_aware_uncertainty.csv');fig,ax=plt.subplots(figsize=(8,5));yy=np.arange(len(u))
 for off,(label,lo,hi,color) in zip([-.12,.12],[('Locus bootstrap','locus_bootstrap_ci_low_nm','locus_bootstrap_ci_high_nm','C0'),('Batch-cluster sensitivity','batch_cluster_bootstrap_ci_low_nm','batch_cluster_bootstrap_ci_high_nm','C1')]):
  ax.errorbar(u.paired_effect_change_nm,yy+off,xerr=[(u.paired_effect_change_nm-u[lo]).to_numpy(),(u[hi]-u.paired_effect_change_nm).to_numpy()],fmt='o',label=label,color=color,capsize=3)
 ax.axvline(0,color='black',lw=.7);ax.set_yticks(yy,u.scenario);ax.set(xlabel='Paired-effect change vs reference (nm)',title='Dependence-aware uncertainty sensitivity');save(fig,'dependence_aware_uncertainty')
 # Main factorial heatmap: pair effect by cadence and noise for each missingness level.
 for outcome,name,title,cmap in [('paired_effect_nm_mean','factorial_paired_effect','Combined degradation: paired effect (nm)','coolwarm'),('spatial_retention_vs_undegraded_reference_mean','factorial_spatial_retention','Combined degradation: spatial retention fraction','viridis')]:
  fig,axs=plt.subplots(1,3,figsize=(12,4),sharey=True)
  for ax,miss in zip(axs,[0,.2,.4]):
   z=c[c.target_conditional_extra_missing_fraction.eq(miss)].pivot(index='interval_seconds',columns='coordinate_noise_sd_nm_per_axis',values=outcome)
   im=ax.imshow(z.to_numpy(),aspect='auto',cmap=cmap);ax.set_xticks(range(len(z.columns)),z.columns);ax.set_yticks(range(len(z.index)),z.index);ax.set_title(f'additional missing={miss:.0%}');ax.set_xlabel('Noise SD (nm/axis)')
  axs[0].set_ylabel('Cadence (s)');fig.colorbar(im,ax=axs.ravel().tolist(),label=title);fig.suptitle(title);save(fig,name)
 # interactions: marginal main effects on corrected spatial retention and paired effect.
 x=pd.read_csv(R/'combined_factorial_marginal_effects.csv')
 fig,ax=plt.subplots(figsize=(8,4));z=x[x.outcome.eq('spatial_retention_vs_undegraded_reference_mean')]
 for factor,gp in z.groupby('factor'):ax.plot(range(len(gp)),gp.difference_from_lowest_level,marker='o',label=factor)
 ax.axhline(0,color='black',lw=.7);ax.set(xlabel='Factor level order in table',ylabel='Marginal retention difference',title='Descriptive factorial main effects');ax.legend();save(fig,'factorial_main_effects')
 print('figures',len(list(F.glob('*.png'))))
if __name__=='__main__':main()
