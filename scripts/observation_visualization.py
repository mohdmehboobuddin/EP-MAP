import json, numpy as np, pandas as pd, matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];R=ROOT/'results/observation_sensitivity';F=ROOT/'figures/observation_sensitivity';F.mkdir(parents=True,exist_ok=True)
def save(fig,n):fig.savefig(F/(n+'.png'),dpi=300,bbox_inches='tight');fig.savefig(F/(n+'.svg'),bbox_inches='tight');plt.close(fig)
def main():
 t=pd.read_csv(R/'temporal_summary.csv');fig,ax=plt.subplots();
 for m,g in t.groupby('mode'):ax.plot(g.interval_seconds,g.mean_obs_retention,marker='o',label=m)
 ax.set(xlabel='Sampling interval (s)',ylabel='Retained frame records fraction',title='Temporal sampling: observation retention');ax.legend();save(fig,'temporal_observation_retention')
 for col,title,ylabel,name in [('mean_active_retention','Temporal sampling: active locus detection','Active loci retained','temporal_active_retention'),('mean_event_retention','Temporal sampling: reference event retention','Observed reference starts retained','temporal_event_retention')]:
  fig,ax=plt.subplots();g=t[t['mode']=='joint'];ax.plot(g.interval_seconds,g[col],marker='o');ax.set(xlabel='Sampling interval (s)',ylabel=ylabel,title=title);save(fig,name)
 n=pd.read_csv(R/'spatial_noise_summary.csv');fig,ax=plt.subplots();ax.errorbar(n.added_sd_nm_per_axis,n.mean_abs_error_um_mean*1000,yerr=n.mean_abs_error_um_mc_sd*1000,marker='o');ax.set(xlabel='Added coordinate noise SD (nm/axis)',ylabel='Distance MAE vs observed (nm)',title='Relative-coordinate uncertainty');save(fig,'spatial_noise_distance_distortion')
 fig,ax=plt.subplots();ax.plot(n.added_sd_nm_per_axis,n.paired_effect_delta_nm_mean,marker='o',label='6D paired');ax.plot(n.added_sd_nm_per_axis,n.active_effect_delta_nm_mean,marker='o',label='6G active−inactive');ax.axhline(0,color='black');ax.set(xlabel='Added coordinate noise SD (nm/axis)',ylabel='Effect deviation from empirical reference (nm)',title='Distance effect distortion');ax.legend();save(fig,'spatial_noise_effect_distortion')
 # Uncertainty labels distinguish perturbation Monte Carlo variation from biological sampling uncertainty.
 fig,ax=plt.subplots();ax.plot(n.added_sd_nm_per_axis,n.mean_distance_um_mean*1000,marker='o',label='Mean');ax.plot(n.added_sd_nm_per_axis,n.median_distance_um_mean*1000,marker='s',label='Median');ax.set(xlabel='Added coordinate noise SD (nm/axis)',ylabel='Distance (nm)',title='Distance distribution summaries');ax.legend();save(fig,'spatial_distance_distribution')
 fig,ax=plt.subplots();
 for threshold in [25,50,100,150,200]:ax.plot(n.added_sd_nm_per_axis,n[f'threshold_{threshold}_discordance_mean'],marker='o',label=f'{threshold} nm')
 ax.set(xlabel='Added coordinate noise SD (nm/axis)',ylabel='Threshold proxy discordance fraction',title='Distance-threshold sensitivity');ax.legend(title='Threshold');save(fig,'spatial_threshold_discordance')
 fig,ax=plt.subplots();ax.plot(n.added_sd_nm_per_axis,n.paired_effect_delta_nm_q975-n.paired_effect_delta_nm_q025,marker='o');ax.set(xlabel='Added coordinate noise SD (nm/axis)',ylabel='95% Monte Carlo interval width (nm)',title='Spatial perturbation: effect-deviation interval');save(fig,'spatial_effect_mc_interval_width')
 m=pd.read_csv(R/'missingness_summary.csv');fig,ax=plt.subplots();
 for scheme,g in m.groupby('scheme'):ax.plot(g.target_extra_fraction*100,g.paired_delta_mean,marker='o',label=scheme)
 ax.axhline(0,color='black');ax.set(xlabel='Additional missingness target (%)',ylabel='Paired effect deviation (nm)',title='Missingness scheme sensitivity');ax.legend(fontsize=6);save(fig,'missingness_sensitivity')
 fig,ax=plt.subplots();
 for scheme,g in m.groupby('scheme'):ax.plot(g.target_extra_fraction*100,g.paired_delta_mc_sd,marker='o',label=scheme)
 ax.set(xlabel='Additional missingness target (%)',ylabel='Monte Carlo SD of paired effect deviation (nm)',title='Missingness-induced uncertainty');ax.legend(fontsize=6);save(fig,'missingness_uncertainty')
 fig,ax=plt.subplots();
 for scheme,g in m.groupby('scheme'):ax.plot(g.target_extra_fraction*100,g.paired_delta_q975-g.paired_delta_q025,marker='o',label=scheme)
 ax.set(xlabel='Additional spatial missingness target (%)',ylabel='95% Monte Carlo interval width (nm)',title='Missingness effect-deviation interval');ax.legend(fontsize=6);save(fig,'missingness_effect_interval_width')
 c=pd.read_csv(R/'combined_factorial_summary.csv');q=c.copy();p=q.pivot_table(index='interval_seconds',columns=['noise_sd_nm','extra_random_missing'],values='paired_effect_nm_mean');fig,ax=plt.subplots(figsize=(12,5));im=ax.imshow(p.to_numpy(),aspect='auto',cmap='coolwarm');ax.set_yticks(range(len(p.index)),p.index);ax.set_xticks(range(len(p.columns)),[f'{a}nm/{b:.0%}' for a,b in p.columns],rotation=45,ha='right');ax.set(ylabel='Cadence (s)',title='Combined degradation heatmap: paired effect (nm)');fig.colorbar(im,ax=ax,label='Paired distance effect (nm)');save(fig,'combined_paired_effect_heatmap')
 fig,ax=plt.subplots(figsize=(12,5));im=ax.imshow(q.pivot_table(index='interval_seconds',columns=['noise_sd_nm','extra_random_missing'],values='paired_effect_nm_mc_sd').to_numpy(),aspect='auto',cmap='viridis');ax.set_yticks(range(4),[30,60,120,300]);ax.set_xticks(range(len(p.columns)),[f'{a}nm/{b:.0%}' for a,b in p.columns],rotation=45,ha='right');ax.set(ylabel='Cadence (s)',title='Combined degradation: Monte Carlo SD');fig.colorbar(im,ax=ax,label='SD (nm)');save(fig,'combined_mc_uncertainty_heatmap')
 # reporter persistence curve
 if (R/'reporter_persistence_lagged_correlations.csv').exists():
  x=pd.read_csv(R/'reporter_persistence_lagged_correlations.csv');fig,ax=plt.subplots();
  for tau,g in x.groupby('tau_seconds'):ax.plot(g.lag_frames_distance_minus_signal*30,g.mean_locus_pearson_r,marker='o',label=f'{tau}s')
  ax.set(xlabel='Lag (s)',ylabel='Mean within-locus Pearson r',title='Causal reporter-signal persistence sensitivity');ax.legend();save(fig,'reporter_persistence_lagged_signal')
 # metrics atlas (not a composite score)
 fig,ax=plt.subplots(figsize=(10,5));ax.axis('off');ax.text(.02,.96,'Information-loss atlas — metrics remain separate',va='top',fontsize=14);ax.text(.02,.80,'Temporal: observation/activity/event retention; offset variability\nSpatial: distance MAE/RMS deviation, threshold disagreement, effect shifts\nMissingness: locus retention, effect shifts, Monte Carlo spread\nCombined: paired effect, active effect, retained observations\nAll digital perturbations are sensitivity analyses; no mechanism inferred.',va='top',fontsize=11);save(fig,'information_loss_atlas')
if __name__=='__main__':main()


