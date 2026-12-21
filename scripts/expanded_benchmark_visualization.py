"""Figures for Phase 5.4B; synthetic results are not empirical mechanism tests."""
from pathlib import Path
import numpy as np,pandas as pd,matplotlib.pyplot as plt

def save(fig,out,name):
 fig.tight_layout();fig.savefig(Path(out)/(name+'.png'),dpi=300,bbox_inches='tight');fig.savefig(Path(out)/(name+'.svg'),bbox_inches='tight');plt.close(fig)

def make_figures(results,figures):
 r=Path(results);f=Path(figures);f.mkdir(parents=True,exist_ok=True);plt.rcParams.update({'font.size':10,'axes.grid':True,'grid.alpha':.2})
 old=r/'../..'/'synthetic_benchmark_preliminary' # results is results/expanded_synthetic_benchmark/expanded
 old=Path(r).parents[1]/'synthetic_benchmark_preliminary'
 # Clean reproduction comparison
 c=pd.read_csv(r/'clean_reproduction_comparison.csv');fig,ax=plt.subplots(figsize=(9,4));ax.bar(np.arange(len(c)),c.same.astype(int),color=['#4c9f70' if x else '#c44e52' for x in c.same]);ax.set_xticks(np.arange(len(c)),labels=c.filename,rotation=70,ha='right');ax.set_ylim(0,1.1);ax.set_yticks([0,1],labels=['Mismatch','Match']);ax.set_title('Clean Phase 5.4 deterministic-output comparison');save(fig,f,'reproduction_comparison')
 # Original versus expanded high-information selected validation classifier.
 om=pd.read_csv(old/'condition_matched_metrics.csv');em=pd.read_csv(r/'expanded_condition_matched_metrics.csv');oh=om[om.condition_id.eq('COND001')&om.selected_on_validation.astype(bool)];eh=em[em.condition_id.eq('COND001')&em.selected_on_validation.astype(bool)]
 fig,ax=plt.subplots(figsize=(8,5));labels=[];vals=[];los=[];his=[]
 for name,df in [('Original',oh),('Expanded',eh)]:
  if len(df):z=df.iloc[0];labels.append(f'{name}\n{z.classifier}');vals.append(z.balanced_accuracy);los.append(z.balanced_accuracy_ci_low);his.append(z.balanced_accuracy_ci_high)
 ax.bar(labels,vals,color=['#8da0cb','#66c2a5'][:len(vals)]);ax.errorbar(range(len(vals)),vals,yerr=[np.array(vals)-los,np.array(his)-vals],fmt='none',capsize=5,color='black');ax.axhline(.2,color='black',ls='--');ax.set_ylim(0,1);ax.set_ylabel('Held-out balanced accuracy');ax.set_title('Synthetic high-information recovery; uncertainty resamples cohorts');save(fig,f,'original_expanded_recovery')
 # Pilot activity overlap
 a=pd.read_csv(r/'activity_overlap_diagnostics.csv');fig,ax=plt.subplots(figsize=(9,5));p=a.pivot(index='candidate_id',columns='activity_variable',values='mean_pairwise_js_divergence_bits');p.plot(kind='bar',ax=ax);ax.set_ylabel('Mean pairwise Jensen-Shannon divergence (bits)');ax.set_title('Pilot marginal activity overlap; lower divergence indicates greater overlap');ax.tick_params(axis='x',rotation=0);save(fig,f,'activity_distribution_overlap')
 # Activity-only, excluded, joint and temporal recovery.
 ab=pd.read_csv(r/'expanded_modality_metrics.csv');ab=ab[ab.selected_on_validation.astype(bool)];act=pd.read_csv(old/'activity_diagnostic.csv');act=act[(act.modality_set=='activity_only')&act.classifier.isin(['logistic','random_forest','hist_gradient_boosting'])]
 z=pd.concat([ab[['modality_set','balanced_accuracy']].rename(columns={'modality_set':'modality'}),act[['modality_set','balanced_accuracy']].rename(columns={'modality_set':'modality'})],ignore_index=True)
 fig,ax=plt.subplots(figsize=(10,5));ax.bar(z.modality,z.balanced_accuracy,color='#4c78a8');ax.axhline(.2,color='black',ls='--');ax.set_ylabel('Held-out balanced accuracy');ax.set_title('Activity and joint features; activity-only original benchmark shown separately');ax.tick_params(axis='x',rotation=25);save(fig,f,'activity_vs_joint_recovery')
 # Matched recovery, including explicit no-match result.
 mt=pd.read_csv(r/'activity_matched_pairwise_metrics.csv');fig,ax=plt.subplots(figsize=(8,5))
 if 'balanced_accuracy' in mt and mt.balanced_accuracy.notna().any():ax.bar(mt.get('design_id',mt.get('comparison',pd.Series(range(len(mt))))).astype(str),mt.balanced_accuracy,color='#e6ab02');ax.axhline(.5,color='black',ls='--')
 else:ax.text(.5,.52,'No activity-matched setting met the frozen support rule',ha='center',va='center',wrap=True,transform=ax.transAxes)
 ax.set_ylim(0,1);ax.set_ylabel('Held-out balanced accuracy');ax.set_title('Prospective activity-matched synthetic evaluation');save(fig,f,'activity_matched_recovery')
 # Paired degradation effects relative to high information
 d=pd.read_csv(r/'paired_degradation_differences.csv');fig,ax=plt.subplots(figsize=(10,6));labels=d.condition_id.astype(str);y=d.mean_difference_balanced_accuracy.to_numpy(float);lo=d.hier_boot_ci_low.to_numpy(float);hi=d.hier_boot_ci_high.to_numpy(float);ax.errorbar(y,np.arange(len(y)),xerr=[y-lo,hi-y],fmt='o',capsize=2);ax.axvline(0,color='black',ls='--');ax.set_yticks(np.arange(len(y)),labels=labels);ax.set_xlabel('Paired change in balanced accuracy vs high-information condition');ax.set_title('Hierarchical bootstrap over held-out configurations then cohorts');save(fig,f,'paired_degradation_effects')
 # paired modality contrasts
 d=pd.read_csv(r/'paired_modality_differences.csv');fig,ax=plt.subplots(figsize=(8,5));y=d.mean_paired_difference_balanced_accuracy.to_numpy(float);lo=d.hierarchical_ci_low.to_numpy(float);hi=d.hierarchical_ci_high.to_numpy(float);ax.errorbar(y,np.arange(len(y)),xerr=[y-lo,hi-y],fmt='o',capsize=4);ax.axvline(0,color='black',ls='--');ax.set_yticks(np.arange(len(y)),labels=d.contrast);ax.set_xlabel('Paired balanced-accuracy difference');ax.set_title('Same held-out cohorts; configuration-level uncertainty');save(fig,f,'paired_modality_effects')
 # Pairwise model confusion by condition
 p=pd.read_csv(r/'expanded_pairwise_metrics.csv');fig,ax=plt.subplots(figsize=(11,6));pairs=sorted(p.comparison.unique());conds=sorted(p.condition_id.unique());grid=np.full((len(pairs),len(conds)),np.nan)
 for i,pair in enumerate(pairs):
  for j,cond in enumerate(conds):
   z=p[(p.comparison==pair)&(p.condition_id==cond)]
   if len(z):grid[i,j]=float(z.balanced_accuracy.iloc[0])
 im=ax.imshow(grid,vmin=.5,vmax=1,cmap='viridis',aspect='auto');ax.set_yticks(range(len(pairs)),labels=pairs);ax.set_xticks(range(len(conds)),labels=conds,rotation=45,ha='right');ax.set_title('Synthetic pairwise recovery (chance = 0.50)');fig.colorbar(im,ax=ax);save(fig,f,'key_pairwise_confusion')
 # Exact overlap audits + classifier outcomes
 ex=pd.read_csv(r/'expanded_exact_equivalence_audit.csv');ep=pd.read_csv(r/'expanded_exact_equivalence_pairwise_metrics.csv');fig,axs=plt.subplots(1,2,figsize=(12,5));axs[0].scatter(np.arange(len(ex)),ex.max_abs_feature_difference);axs[0].axhline(1e-12,color='red',ls='--');axs[0].set(title='Exact observable-feature identity',xlabel='Paired cohort index',ylabel='Maximum absolute feature difference');axs[1].bar(ep.comparison_id,ep.balanced_accuracy);axs[1].axhline(.5,color='black',ls='--');axs[1].set(title='Exact-limit pairwise tests',ylabel='Balanced accuracy; chance=0.50');axs[1].tick_params(axis='x',rotation=70);save(fig,f,'expanded_exact_controls')
 # learning curve
 lc=pd.read_csv(r/'expanded_learning_curve.csv');fig,ax=plt.subplots(figsize=(8,5));ax.plot(lc.training_fraction,lc.balanced_accuracy,marker='o');ax.axhline(.2,color='black',ls='--');ax.set(xlabel='Fraction of training cohort groups',ylabel='Held-out balanced accuracy',title='Learning curve; held-out groups fixed');save(fig,f,'learning_curve')
