"""Publication-style Phase 5.4 synthetic benchmark plots."""
from __future__ import annotations
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib.pyplot as plt

def _heatmap(ax,frame,vmin=0.,vmax=1.,cmap='viridis',cbar=False):
    a=frame.to_numpy(float);im=ax.imshow(a,aspect='auto',vmin=vmin,vmax=vmax,cmap=cmap)
    ax.set_xticks(range(len(frame.columns)),labels=[str(x) for x in frame.columns]);ax.set_yticks(range(len(frame.index)),labels=[str(x) for x in frame.index])
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            if np.isfinite(a[i,j]):ax.text(j,i,f'{a[i,j]:.2f}',ha='center',va='center',fontsize=9,color='black')
    if cbar:ax.figure.colorbar(im,ax=ax,fraction=.046,pad=.04)
    return im

def _save(fig,out,name):
    fig.tight_layout();fig.savefig(Path(out)/(name+'.png'),dpi=300,bbox_inches='tight');fig.savefig(Path(out)/(name+'.svg'),bbox_inches='tight');plt.close(fig)

def make_figures(result_dir,figure_dir):
    r=Path(result_dir);o=Path(figure_dir);plt.rcParams.update({'axes.grid':True,'grid.alpha':.2,'font.size':10})
    m=pd.read_csv(r/'condition_matched_metrics.csv');conditions=pd.read_csv(r/'observation_conditions.csv');pair=pd.read_csv(r/'pairwise_metrics.csv')
    hi=conditions[conditions.condition_tags.str.contains('tier2_high_information')].iloc[0].condition_id
    selected=m[(m.condition_id==hi)&m.selected_on_validation.astype(bool)].iloc[0]
    # 1. High-information baseline.
    z=m[(m.condition_id==hi)&m.classifier.isin(['majority_baseline','stratified_random_baseline','logistic','random_forest','hist_gradient_boosting'])]
    fig,ax=plt.subplots(figsize=(9,5));ax.bar(z.classifier,z.balanced_accuracy,color=['.55','.65','#3478a8','#e1812c','#3a923a'][:len(z)])
    for i,(_,q) in enumerate(z.iterrows()):
        if np.isfinite(q.balanced_accuracy_ci_low):ax.errorbar(i,q.balanced_accuracy,yerr=[[q.balanced_accuracy-q.balanced_accuracy_ci_low],[q.balanced_accuracy_ci_high-q.balanced_accuracy]],fmt='none',ecolor='black',capsize=4)
    ax.axhline(.2,color='black',ls='--',label='Balanced five-class chance = 0.20');ax.set(ylabel='Held-out balanced accuracy',title='Synthetic high-information condition; cohort is the unit');ax.tick_params(axis='x',rotation=20);ax.legend(fontsize=9);_save(fig,o,'high_information_baseline')
    # 2. Confusion matrix for validation-selected classifier.
    cm=pd.read_csv(r/'confusion_matrices.csv');q=cm[(cm.condition_id==hi)&(cm.classifier==selected.classifier)].pivot(index='true_model',columns='predicted_model',values='count').reindex(index=['M0','M1','M2a','M2b','M3'],columns=['M0','M1','M2a','M2b','M3']).fillna(0)
    q=q.div(q.sum(axis=1).replace(0,np.nan),axis=0);fig,ax=plt.subplots(figsize=(8,6));_heatmap(ax,q,vmin=0,vmax=1,cmap='Blues',cbar=True);ax.set(title=f'High-information test confusion; {selected.classifier}',xlabel='Predicted family',ylabel='Generating family');_save(fig,o,'confusion_matrix')
    # Recovery vs single degradation axes.
    data=m[m.selected_on_validation.astype(bool)].copy()
    def lineplot(tag,xcol,stem,title,xlabel):
        q=data[data.condition_tags.str.contains(tag)].groupby(xcol).agg(mean=('balanced_accuracy','mean'),lo=('balanced_accuracy_ci_low','mean'),hi=('balanced_accuracy_ci_high','mean')).reset_index()
        fig,ax=plt.subplots(figsize=(8,5));ax.errorbar(q[xcol],q['mean'],yerr=[q['mean']-q.lo,q.hi-q['mean']],marker='o',capsize=3);ax.axhline(.2,c='k',ls='--');ax.set(xlabel=xlabel,ylabel='Condition-matched held-out balanced accuracy',title=title);_save(fig,o,stem)
    lineplot('cadence_axis','cadence_s','cadence_recovery','Cadence sensitivity','Sampling cadence (s)')
    lineplot('coordinate_noise_axis','noise_sd_nm_per_axis','noise_recovery','Coordinate-noise sensitivity','Added relative-coordinate SD per axis (nm)')
    lineplot('missingness_axis','extra_missing_fraction','missingness_recovery','Additional spatial missingness','Additional spatial removal fraction')
    lineplot('reporter_persistence_axis','reporter_tau_s','reporter_persistence','Phenomenological reporter persistence','Reporter response timescale (s)')
    # Pairwise atlas, condition matched.
    piv=pair.pivot(index='comparison',columns='condition_id',values='balanced_accuracy');fig,ax=plt.subplots(figsize=(11,6));_heatmap(ax,piv,vmin=.5,vmax=1,cmap='viridis',cbar=True);ax.set(title='Pairwise synthetic family recovery (chance = 0.50)',xlabel='Observation condition',ylabel='Pair');_save(fig,o,'pairwise_atlas')
    # Combined grid; separate panels for conditional missingness.
    q=data[data.condition_tags.str.contains('combined_grid')]
    fig,axs=plt.subplots(1,3,figsize=(17,5),sharey=True)
    for ax,miss in zip(axs,[0,.2,.4]):
        g=q[np.isclose(q.extra_missing_fraction,miss)];p=g.pivot_table(index='noise_sd_nm_per_axis',columns='cadence_s',values='balanced_accuracy',aggfunc='mean')
        _heatmap(ax,p,vmin=.2,vmax=1,cmap='magma',cbar=(miss==.4));ax.set_title(f'Extra removal {miss:.0%}');ax.set_xlabel('Cadence (s)');ax.set_ylabel('Added coordinate SD per axis (nm)')
    fig.suptitle('Combined degradation; condition-matched, synthetic');_save(fig,o,'combined_grid')
    # Modality ablation and activity diagnostic.
    ab=pd.read_csv(r/'modality_ablation.csv');ab=ab[ab.selected_on_validation.astype(bool)]
    fig,ax=plt.subplots(figsize=(9,5));ax.bar(ab.modality_set,ab.balanced_accuracy,color='#4c78a8');ax.axhline(.2,c='k',ls='--');ax.set(ylabel='Held-out balanced accuracy',title='Same held-out groups; Tier 2 feature ablation');ax.tick_params(axis='x',rotation=25);_save(fig,o,'modality_ablation')
    # Held-out parameter configurations.
    pg=pd.read_csv(r/'parameter_generalization_diagnostics.csv');fig,ax=plt.subplots(figsize=(8,5));ax.bar(pg.configuration_id,pg.balanced_accuracy,color='#72b7b2');ax.axhline(.2,c='k',ls='--');ax.set(ylabel='Balanced accuracy',title='Unseen configuration performance within frozen grid');ax.tick_params(axis='x',rotation=30);_save(fig,o,'parameter_generalization')
    # Transfer vs matched inference.
    tr=pd.read_csv(r/'degradation_transfer_metrics.csv');mat=data[['condition_id','balanced_accuracy']].rename(columns={'balanced_accuracy':'condition_matched'});q=tr.merge(mat,on='condition_id');fig,ax=plt.subplots(figsize=(8,5));ax.scatter(q.condition_matched,q.balanced_accuracy,alpha=.8);ax.plot([.2,1],[.2,1],c='k',ls='--');ax.set(xlabel='Condition-matched balanced accuracy',ylabel='High-information-trained transfer accuracy',title='Domain shift versus condition-matched inference');_save(fig,o,'transfer_vs_matched')
    # Structural exact controls plus near-degeneracy feature-difference curve.
    ex=pd.read_csv(r/'exact_equivalence_pairwise_metrics.csv');nd=pd.read_csv(r/'near_degeneracy.csv');fig,axs=plt.subplots(1,2,figsize=(14,5));axs[0].bar(ex.comparison_id,ex.balanced_accuracy,color='#f2cf5b');axs[0].axhline(.5,c='k',ls='--');axs[0].set_title('Exact limits; pairwise chance 0.50');axs[0].tick_params(axis='x',rotation=70)
    nd=nd[(nd.feature=='transcription_positive_frame_fraction')&(nd.regime=='C_near')];
    for comp,g in nd.groupby('comparison_id'):axs[1].errorbar(g.coupling_multiplier,g.mean_difference,yerr=[g.mean_difference-g.ci95_low,g.ci95_high-g.mean_difference],marker='o',label=comp)
    axs[1].set_xscale('log');axs[1].set(xlabel='Nonzero coupling multiplier (hypothetical)',ylabel='Paired positive-frame fraction difference',title='Near-degenerate settings; not equivalence tests');axs[1].legend(fontsize=8);_save(fig,o,'structural_overlap')
    # Leakage negative control.
    perm=pd.read_csv(r/'label_permutation_control.csv');ex=pd.read_csv(r/'exact_equivalence_audit.csv');fig,axs=plt.subplots(1,2,figsize=(12,5));axs[0].hist(perm.balanced_accuracy,bins=12,color='#9d755d');axs[0].axvline(.2,c='k',ls='--');axs[0].set(xlabel='Balanced accuracy after groupwise label permutation',ylabel='Permutation count',title='Five-class label-permutation control');axs[1].scatter(np.arange(len(ex)),ex.max_abs_feature_difference);axs[1].axhline(1e-12,c='r',ls='--');axs[1].set(xlabel='Exact comparison index',ylabel='Maximum allowed-feature difference',title='Paired exact-observable audit');_save(fig,o,'leakage_controls')
    # Test uncertainty across condition axes.
    fig,ax=plt.subplots(figsize=(10,5));q=data[data.condition_tags.str.contains('cadence_axis|coordinate_noise_axis|missingness_axis|reporter_persistence_axis')];
    for tag,label in [('cadence_axis','Cadence'),('coordinate_noise_axis','Coordinate noise'),('missingness_axis','Missingness'),('reporter_persistence_axis','Reporter persistence')]:
        z=q[q.condition_tags.str.contains(tag)];ax.plot(range(len(z)),z.balanced_accuracy,marker='o',label=label)
    ax.axhline(.2,c='k',ls='--');ax.set(ylabel='Held-out balanced accuracy',xlabel='Condition index (see observation_conditions.csv)',title='Recovery estimates with group-bootstrap intervals stored in tables');ax.legend();_save(fig,o,'recovery_uncertainty')
    # Selected sample-size sensitivity.
    ss=pd.read_csv(r/'sample_size_sensitivity.csv');g=ss[ss.feature=='transcription_positive_frame_fraction'];fig,ax=plt.subplots(figsize=(9,5))
    for model,z in g.groupby('model'):ax.plot(z.sample_size_loci,z.sd_across_cohorts,marker='o',label=model)
    ax.set(xlabel='Loci per synthetic cohort',ylabel='Across-cohort SD of positive-frame fraction',title='Synthetic sample-size sensitivity');ax.legend();_save(fig,o,'sample_size_sensitivity')
