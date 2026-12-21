"""Publication-ready Phase 5.3C diagnostics."""
from __future__ import annotations
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

def _save(fig,out,name):
    fig.savefig(Path(out)/(name+'.png'),dpi=300,bbox_inches='tight')
    fig.savefig(Path(out)/(name+'.svg'),bbox_inches='tight');plt.close(fig)

def make_figures(out,window,refinement,conv,rate,latent,sensitivity):
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(7,4))
    if 'mc_acf_mean' not in window:window=window.assign(mc_acf_mean=window.get('acf_mean',window.get('acf')),mc_acf_se=window.get('acf_se',0.))
    for name,g in window.groupby('scenario'):
        ax.plot(g.lag_seconds,g.mc_acf_mean,marker='o',ms=3,label=name)
        ax.fill_between(g.lag_seconds,g.mc_acf_mean-1.96*g.mc_acf_se,g.mc_acf_mean+1.96*g.mc_acf_se,alpha=.12)
    e=window[window.scenario.eq('empirical')];ax.plot(e.lag_seconds,e.empirical_acf,'k--',lw=1,label='Empirical training cohort')
    ax.set(xlabel='Physical lag (s)',ylabel='Per-locus centred ACF',title='Finite-window ACF: same sampled estimator and missingness');ax.legend(fontsize=7);_save(fig,out,'finite_window_acf_diagnostic')
    fig,ax=plt.subplots(1,2,figsize=(9,3.5))
    if 'mc_acf_mean' not in refinement:refinement=refinement.assign(mc_acf_mean=refinement.acf_mean,mc_msd_mean=refinement.msd_mean_um2)
    for gname,g in refinement.groupby('fit'):
        ax[0].plot(g.lag_seconds,g.mc_acf_mean,marker='o',ms=3,label=gname)
        ax[1].plot(g.lag_seconds,g.mc_msd_mean,marker='o',ms=3,label=gname)
    e=refinement[refinement.fit.eq('empirical')];ax[0].plot(e.lag_seconds,e.empirical_acf,'k--',label='Empirical');ax[1].plot(e.lag_seconds,e.empirical_msd_um2,'k--',label='Empirical')
    ax[0].set(xlabel='Lag (s)',ylabel='ACF',title='ACF');ax[1].set(xlabel='Lag (s)',ylabel='MSD (µm²)',title='MSD');ax[0].legend(fontsize=7);_save(fig,out,'spatial_refinement')
    q=conv[conv.dt_seconds>0.25].copy();metrics=['latent_promoter_occupancy','initiation_rate_per_locus_second','observed_active_locus_fraction','burst_duration_median_s','paired_distance_effect_nm']
    fig,axs=plt.subplots(len(metrics),1,figsize=(8,9),sharex=True)
    for ax,m in zip(axs,metrics):
        z=q[q.metric.eq(m)];y=np.arange(len(z));ax.errorbar(z.mean_difference,y,xerr=1.96*z.monte_carlo_se,fmt='o',capsize=2);ax.axvline(z.tolerance_metric_units.iloc[0],color='r',ls=':');ax.axvline(-z.tolerance_metric_units.iloc[0],color='r',ls=':');ax.axvline(0,color='k',lw=.7);ax.set_yticks(y,z.model+' '+z.dt_seconds.astype(str)+'s');ax.set_ylabel(m.replace('_',' '),fontsize=7)
    axs[-1].set_xlabel('Paired difference from 0.25 s reference (metric units; red = frozen tolerance)');fig.suptitle('Coupled integration-step differences: mean ± 95% Monte Carlo CI');_save(fig,out,'coupled_step_differences')
    fig,ax=plt.subplots(figsize=(5,4));rg=rate.groupby('scenario').agg(expected=('expected_initiation_rate_per_s','first'),observed=('observed_initiation_rate_per_s','mean'));ax.scatter(rg.expected,rg.observed,label='Event-driven estimate');lo=min(rg.expected.min(),rg.observed.min());hi=max(rg.expected.max(),rg.observed.max());ax.plot([lo,hi],[lo,hi],'k--');ax.set(xlabel='Analytical intensity (events/locus/s)',ylabel='Simulated intensity',title='Within-step event-driven initiation');_save(fig,out,'initiation_occupancy_validation')
    fig,ax=plt.subplots(figsize=(7,4));x=np.arange(len(latent));w=.24
    for i,col in enumerate(['latent_promoter_occupancy','initiation_rate_per_locus_second','active_fraction']):
        vals=latent.groupby('model')[col].mean().reindex(latent.model.drop_duplicates()).to_numpy();ax.bar(x+(i-1)*w,vals,w,label=col.replace('_',' '))
    ax.set_xticks(x,latent.model.drop_duplicates());ax.set(ylabel='Fraction or events/locus/s',title='Regime A hypothetical latent signatures');ax.legend(fontsize=7);_save(fig,out,'regime_A_latent_signatures')
    fig,ax=plt.subplots(figsize=(8,4))
    if 'mc_acf_mean' not in sensitivity:sensitivity=sensitivity.assign(mc_acf_mean=sensitivity.acf_mean)
    for name,g in sensitivity.groupby('scenario'):
        ax.plot(g.lag_seconds,g.mc_acf_mean,marker='o',ms=3,label=name)
    ax.set(xlabel='Sampled lag (s)',ylabel='Finite-window ACF',title='Sub-cadence dynamics and observation-noise aliasing');ax.legend(fontsize=7);_save(fig,out,'spatial_nuisance_aliasing')
