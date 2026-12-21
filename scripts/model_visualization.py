"""Phase 5.3 plots with empirical/synthetic labels and vector exports."""
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; FIG=ROOT/'figures/hypothetical_models'; FIG.mkdir(parents=True,exist_ok=True)
def save(fig,name):
    fig.savefig(FIG/(name+'.png'),dpi=300,bbox_inches='tight');fig.savefig(FIG/(name+'.svg'),bbox_inches='tight');plt.close(fig)
def architecture():
    fig,ax=plt.subplots(figsize=(10,4));ax.axis('off')
    labels=[('Shared latent\nchromatin X(t)','3D relative vector\nOU / extension'),('Mechanism-specific\nregulator','M0 distance-free\nM1 contact\nM2 hub\nM3 priming'),('Promoter CTMC','OFF ⇄ ON\ninitiations'),('Reporter','causal signal\nresponse'),('Observation\noperator','sampling • noise\nmissingness • calls')]
    xs=np.linspace(.1,.9,len(labels))
    for i,(title,sub) in enumerate(labels):
        ax.text(xs[i],.58,title+'\n'+sub,ha='center',va='center',fontsize=9,bbox=dict(boxstyle='round,pad=.5',fc='#edf3f8',ec='#24608a'),transform=ax.transAxes)
        if i<len(labels)-1: ax.annotate('',xy=(xs[i+1]-.08,.58),xytext=(xs[i]+.08,.58),xycoords=ax.transAxes,arrowprops=dict(arrowstyle='->',lw=1.5))
    save(fig,'architecture')
def hazard_curves():
    from hypothetical_models_model_m1 import hazard
    from hypothetical_models_model_m2 import hazard as h2
    from hypothetical_models_model_m3 import hazard as h3
    r=np.linspace(0,.8,300);fig,ax=plt.subplots(figsize=(7,4))
    ax.plot(r,np.full_like(r,.01),label='M0');ax.plot(r,hazard(.01,.08,r,.3,.06),label='M1');ax.plot(r,np.full_like(r,.055),label='M2 hub ON');ax.plot(r,h3(.01,.12,np.linspace(1,0,len(r))),label='M3 priming state 1→0')
    ax.set(xlabel='Corrected fluorescent-label separation (µm)',ylabel='Activation hazard (s⁻¹)',title='Illustrative hypothetical parameter settings');ax.legend();save(fig,'activation_hazards')
def calibration_plots(emp, sim):
    fig,ax=plt.subplots(figsize=(6,4));keys=sorted(emp['distance_quantiles_um'],key=float); x=[float(k) for k in keys];ax.plot(x,[emp['distance_quantiles_um'][k] for k in keys],marker='o',label='Observed training cohort');ax.plot(x,[sim['distance_quantiles_um'][k] for k in keys],marker='s',label='Synthetic output')
    ax.set(xlabel='Quantile',ylabel='Distance (µm)',title='Marginal distance calibration');ax.legend();save(fig,'distance_quantiles')

def diagnostic_figures(empirical_rows, raw_target, sim_summaries, heldout, outdir):
    import json
    from pathlib import Path
    # 2. Synthetic relative-vector trajectory and distance, one held-out synthetic locus.
    first=next(iter(sorted(Path(outdir).glob('synthetic_*_heldout_observations.npz'))))
    data=np.load(first); xyz=data['xyz_um'][:,0,:]; tt=np.arange(len(xyz))*30
    fig,ax=plt.subplots(2,1,figsize=(8,6),sharex=True)
    for j,label in enumerate(['X','Y','Z']): ax[0].plot(tt,xyz[:,j],label=label)
    ax[0].set_ylabel('Relative coordinate (µm)');ax[0].legend();ax[1].plot(tt,np.linalg.norm(xyz,axis=1));ax[1].set(xlabel='Time (s)',ylabel='Distance (µm)',title='Synthetic example trajectory');save(fig,'example_latent_chromatin')
    # 4. Hub and priming paths are latent synthetic states, displayed separately by variant.
    fig,ax=plt.subplots(2,1,figsize=(8,5),sharex=True)
    for kind in ['M2a','M2b']:
        z=np.load(Path(outdir)/f'synthetic_{kind}_heldout_observations.npz');ax[0].step(tt,z['hub'][:,0],where='post',label=kind)
    ax[0].set_ylabel('Latent hub H');ax[0].legend()
    z=np.load(Path(outdir)/'synthetic_M3_heldout_observations.npz');ax[1].plot(tt,z['priming'][:,0],color='#8c2d70');ax[1].set(xlabel='Time (s)',ylabel='Priming P (0–1)');save(fig,'hub_and_priming_states')
    # 5. Initiation counts and causal fluorescence response.
    z=np.load(Path(outdir)/'synthetic_M1_heldout_observations.npz');fig,ax=plt.subplots(figsize=(8,4));ax.bar(tt,z['initiations'][:,0],width=24,label='Initiations per sampled interval');ax2=ax.twinx();ax2.plot(tt,z['signal'][:,0],color='#b2182b',label='Reporter signal');ax.set(xlabel='Time (s)',ylabel='Initiations / 30 s');ax2.set_ylabel('Phenomenological signal (a.u.)');ax.set_title('Synthetic latent initiations and causal reporter output');save(fig,'initiations_reporter')
    # 6. Distance distributions, empirically observed training data vs synthetic marginal outputs.
    fig,ax=plt.subplots(figsize=(7,4));ax.hist(empirical_rows,bins=35,density=True,histtype='step',lw=2,label='Observed training distances')
    for kind in ['M0','M1','M2a','M2b','M3']:
        z=np.load(Path(outdir)/f'synthetic_{kind}_heldout_observations.npz');dist=np.linalg.norm(z['xyz_um'],axis=2).ravel();ax.hist(dist,bins=35,density=True,histtype='step',alpha=.7,label=f'{kind} synthetic held-out')
    ax.set(xlabel='Corrected distance (µm)',ylabel='Density',title='Observed and synthetic distance distributions');ax.legend(fontsize=7);save(fig,'distance_distributions')
    # 7. ACF and MSD comparison using empirical targets and synthetic M0/M1 summaries.
    fit=json.loads((Path(outdir)/'chromatin_fit.json').read_text())['ou_fit'];fig,ax=plt.subplots(1,2,figsize=(10,4));lags=np.arange(1,16)
    ax[0].plot(lags,fit['acf'][1:],marker='o',label='Observed train, coordinate ACF')
    ax[1].plot(lags,np.array(fit['msd_um2'][1:]),marker='o',label='Observed train, coordinate MSD')
    for kind in ['M0','M1']:
        z=np.load(Path(outdir)/f'synthetic_{kind}_heldout_observations.npz');x=z['xyz_um'].astype(float); ac=[];ms=[]
        for lag in lags:
            a=x[:-lag]-x[:-lag].mean(axis=0);b=x[lag:]-x[lag:].mean(axis=0);ac.append(np.sum(a*b)/np.sum(a*a));ms.append(np.mean(np.sum((x[lag:]-x[:-lag])**2,axis=2)))
        ax[0].plot(lags,ac,ls='--',label=f'{kind} synthetic heldout');ax[1].plot(lags,ms,ls='--',label=f'{kind} synthetic heldout')
    ax[0].set(xlabel='Lag (30 s frames)',ylabel='ACF');ax[1].set(xlabel='Lag (30 s frames)',ylabel='MSD (µm²)');ax[0].legend(fontsize=7);ax[1].legend(fontsize=7);save(fig,'spatial_dynamics_empirical')
    # 8. Observed versus simulated activity fractions.
    fig,ax=plt.subplots(figsize=(7,4)); names=['Observed']+[s['variant'] for s in sim_summaries]; vals=[raw_target['active_locus_fraction']]+[s['training']['active_locus_fraction'] for s in sim_summaries];ax.bar(names,vals,color=['#333333']+['#4c78a8']*len(sim_summaries));ax.set(ylabel='Active locus fraction',title='Training cohort and synthetic outputs');save(fig,'activity_fractions')
    # 9. Observed burst-duration distribution and model median summaries.
    fig,ax=plt.subplots(1,2,figsize=(10,4));names=['Observed']+[s['variant'] for s in sim_summaries]
    for axis,field,target,title in [(ax[0],'duration_quantiles_s',raw_target['burst_duration_quantiles_s'],'Candidate burst duration'),(ax[1],'interburst_quantiles_s',raw_target['interburst_quantiles_s'],'Candidate inter-burst interval')]:
        med=[target.get('0.5',np.nan)]+[s['training']['candidate_event_summary'].get(field,{}).get('0.5',np.nan) for s in sim_summaries]
        lo=[target.get('0.25',np.nan)]+[s['training']['candidate_event_summary'].get(field,{}).get('0.25',np.nan) for s in sim_summaries]
        hi=[target.get('0.75',np.nan)]+[s['training']['candidate_event_summary'].get(field,{}).get('0.75',np.nan) for s in sim_summaries]
        axis.errorbar(np.arange(len(names)),med,yerr=[np.array(med)-lo,np.array(hi)-med],fmt='o',capsize=3);axis.set_xticks(np.arange(len(names)),names,rotation=25);axis.set_ylabel('Seconds');axis.set_title(title)
    fig.suptitle('Median and interquartile range; observed calls versus synthetic outputs');save(fig,'burst_duration_summaries')
    # 10. Held-out joint effect comparisons. No model ranking claim is encoded.
    fig,ax=plt.subplots(figsize=(8,4)); labels=[x['variant'] for x in heldout]; emp=heldout[0]['empirical_heldout_joint']; e=emp['paired_positive_minus_negative_mean_um']*1000
    ax.axhline(e,color='black',ls='--',label=f'Observed held-out paired effect {e:.1f} nm')
    ax.scatter(labels,[x['heldout_joint']['paired_positive_minus_negative_mean_um']*1000 if x['heldout_joint']['paired_positive_minus_negative_mean_um'] is not None else np.nan for x in heldout],label='Synthetic held-out');ax.set(ylabel='Positive − negative distance (nm)',title='Held-out joint validation (simulated)');ax.legend();save(fig,'heldout_joint_validation')
    # Held-out event-aligned curves and support counts; no interpolation is used.
    prof=__import__('pandas').read_csv(Path(outdir)/'heldout_event_aligned_profiles.csv');fig,ax=plt.subplots(figsize=(8,4))
    for lab,g in prof.groupby('dataset'):
        ax.plot(g.relative_seconds,g.mean_distance_um,marker='.',label=lab)
    ax.set(xlabel='Time from candidate onset (s)',ylabel='Mean distance (µm)',title='Held-out event-aligned profiles');ax.legend(fontsize=6,ncol=2);save(fig,'heldout_event_aligned_profiles')
    fig,ax=plt.subplots(figsize=(8,3.5));g=prof[prof.dataset.eq('observed_heldout')];ax.bar(g.relative_seconds,g.n_observations,width=20);ax.set(xlabel='Time from candidate onset (s)',ylabel='Observed valid distances',title='Empirical held-out support by event offset');save(fig,'heldout_event_profile_support')
    # Lagged within-locus associations.
    lag=__import__('pandas').read_csv(Path(outdir)/'heldout_lagged_spatial_transcription.csv');fig,ax=plt.subplots(figsize=(8,4))
    for lab,g in lag.groupby('dataset'):ax.plot(g.lag_seconds,g.within_locus_pearson_r,marker='.',label=lab)
    ax.axhline(0,color='gray',lw=.8);ax.set(xlabel='Distance-to-call lag (s)',ylabel='Within-locus correlation',title='Held-out lagged spatial-transcription diagnostic');ax.legend(fontsize=6,ncol=2);save(fig,'heldout_lagged_associations')
    # Reporter persistence sensitivity uses hypothetical tauR values and a training-only call threshold.
    rep=[json.loads(x) for x in (Path(outdir)/'reporter_persistence_sensitivity.jsonl').read_text().splitlines()];fig,ax=plt.subplots(figsize=(7,4))
    for variant in sorted({x['variant'] for x in rep}):
        z=[x for x in rep if x['variant']==variant];ax.plot([x['reporter_tau_seconds'] for x in z],[x['training_active_locus_fraction'] for x in z],marker='o',label=variant)
    ax.set(xlabel='Phenomenological reporter persistence τR (s)',ylabel='Simulated active-locus fraction',title='Reporter persistence sensitivity');ax.legend();save(fig,'reporter_persistence_sensitivity')
    # 11. Initialization losses summarize start-to-start calibration variability.
    lossfile=Path(outdir)/'calibration_initializations.jsonl'; rows=[json.loads(x) for x in lossfile.read_text().splitlines()];fig,ax=plt.subplots(figsize=(8,4))
    for kind in ['M0','M1','M2a','M2b','M3']: ax.scatter([kind]*sum(r['variant']==kind for r in rows),[r['loss'] for r in rows if r['variant']==kind],s=18)
    ax.set(ylabel='Frozen marginal calibration loss (a.u.)',title='Randomized initialization loss spread');save(fig,'calibration_initialization_losses')
    # 12. Numerical process check: exact OU correlation by interval and continuous-time expectation.
    tau=fit['tau_s']; dt=np.array([.5,1.,2.]);fig,ax=plt.subplots(figsize=(6,4));ax.plot(dt,np.exp(-dt/tau),marker='o',label='Exact OU transition')
    ax.plot(dt,1-dt/tau,marker='x',label='Euler one-step correlation');ax.set(xlabel='Integration step (s)',ylabel='One-step correlation',title='OU time-step diagnostic');ax.legend();save(fig,'numerical_convergence')
