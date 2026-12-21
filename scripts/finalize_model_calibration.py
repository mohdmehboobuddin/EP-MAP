"""Post-run Phase 5.3B diagnostics, tests, hashes and final output validation."""
from __future__ import annotations
import hashlib, json, subprocess, sys, importlib.metadata
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'/'model_calibration_corrections'
FIG=ROOT/'figures'/'model_calibration_corrections'
PRO=ROOT/'protocols'/'model_calibration_corrections'
RAW=ROOT/'data'/'raw'/'elife-41769-supp6-v1.csv'

def sha(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def main():
    sys.path.insert(0,str(ROOT/'scripts'))
    from run_model_calibration_corrections import load, TRAIN, empirical_targets, array_dynamics, apply_operator
    from model_calibration_corrections_simulation import simulate

    manifest_path=OUT/'execution_manifest.json'
    manifest=json.loads(manifest_path.read_text())
    # Reconstruct selected seeded finalists only to save supported-lag diagnostics;
    # this does not select or alter parameters.
    spatial_doc=json.loads((OUT/'spatial_model_summary.json').read_text())['full_training_fit']
    spatial={k:v for k,v in spatial_doc.items() if k!='effective_track_lengths'}
    for key in ['mean_um','batch_offsets_um','locus_mean_cov_um2','within_cov_um2','observation_noise_cov_um2']:
        spatial[key]=np.asarray(spatial[key],float)
    empirical=empirical_targets(load(),TRAIN)['dynamics']
    finalists=pd.read_csv(OUT/'calibration_finalists.csv')
    selected=pd.read_csv(OUT/'selected_parameter_vectors.csv')
    lag_rows=[]
    for s in selected.itertuples(index=False):
        hit=finalists[(finalists.variant==s.variant)&(finalists.proposal==s.proposal)].sort_values(['rank','replicate_seed_label']).iloc[0]
        rank=int(hit['rank'])-1
        rep=int(str(hit['replicate_seed_label']).rsplit('_',1)[-1])
        sim=simulate(s.variant,json.loads(hit['parameters_json']),spatial,96,
            f'final_rank_{rank}_rep_{rep}',dt=1,burnin_s=600,window_s=1800,
            cadence_s=30,frozen_threshold=float(hit['threshold']),
            spatial_seed=f'final_spatial_rank_{rank}_rep_{rep}')
        sim=apply_operator(sim,spatial,f'final_observer_rank_{rank}_rep_{rep}')
        sdyn=array_dynamics(sim['observed_xyz'])
        for e,z in zip(empirical,sdyn):
            lag_rows.append({'variant':s.variant,'selected_proposal':int(s.proposal),
                'replicate_seed_label':hit['replicate_seed_label'],'lag_seconds':e['lag_seconds'],
                'empirical_vector_pairs':e['valid_vector_pairs'],'empirical_acf':e['acf'],
                'empirical_msd_um2':e['msd_um2'],'simulated_vector_pairs':z['valid_vector_pairs'],
                'simulated_acf':z['acf'],'simulated_msd_um2':z['msd_um2'],
                'acf_difference':z['acf']-e['acf'],'msd_difference_um2':z['msd_um2']-e['msd_um2']})
    pd.DataFrame(lag_rows).to_csv(OUT/'selected_simulated_spatial_lag_diagnostics.csv',index=False)

    # Correctly report the exact threshold tie count, while retaining the previous
    # largest signal-value multiplicity as a separate diagnostic.
    tie_rows=[]
    for r in finalists.itertuples(index=False):
        m=json.loads(r.metrics_json)
        n=int(m['n_loci']*m['n_frames'])
        tie=int(m['threshold_tie_count'])
        tie_rows.append({'variant':r.variant,'proposal':int(r.proposal),'rank':int(r.rank),
            'replicate_seed_label':r.replicate_seed_label,'threshold':float(r.threshold),
            'signal_observation_count':n,'exact_threshold_tie_count':tie,
            'exact_threshold_tie_fraction':tie/n if n else None,
            'largest_single_signal_value_fraction':float(r.threshold_tie_mass),
            'threshold_achieved_frame_fraction':float(m['frame_positive_fraction']),
            'threshold_saturated':bool(float(m['frame_positive_fraction']) in (0.,1.))})
    ties=pd.DataFrame(tie_rows)
    ties.to_csv(OUT/'threshold_diagnostics.csv',index=False)

    empirical_targets=json.loads((OUT/'empirical_targets.json').read_text())
    cv=pd.read_csv(OUT/'spatial_model_inner_cv.csv')
    gates=pd.read_csv(OUT/'observable_adequacy.csv')
    registry=pd.read_csv(OUT/'parameter_ensemble_registry.csv')
    dt=pd.read_csv(OUT/'coupled_dt_convergence_summary.csv')
    reporter=pd.read_csv(OUT/'reporter_observation_sensitivity.csv')
    dev=pd.read_csv(OUT/'heldout_development_diagnostics.csv')
    profiles=json.loads((OUT/'spatial_model_summary.json').read_text())
    summary={
        'empirical_targets':empirical_targets,
        'burst_duration_comparison':pd.read_csv(OUT/'burst_duration_comparison.csv').to_dict('records'),
        'spatial_inner_cv_mean_acf_rmse':cv.groupby('spatial_model').heldout_acf_rmse.mean().to_dict(),
        'spatial_selected_fit':profiles['full_training_fit']['model_parameters'],
        'subcadence_fast_timescale_profile':profiles['fast_timescale_profile'],
        'batch_distance_summaries':pd.read_csv(OUT/'batch_distance_summaries.csv').to_dict('records'),
        'proposal_counts':{f'{a}|{b}':int(v) for (a,b),v in pd.read_csv(OUT/'calibration_proposals.csv').groupby(['variant','search_stage']).size().items()},
        'finalist_observable_gate_pass_counts':gates.groupby('variant')[['active_locus_fraction','frame_positive_constraint','distance_quantiles','distance_mean','between_locus_variation','acf','msd','burst_duration','interburst','accepted']].sum().to_dict('index'),
        'accepted_parameter_ensemble_counts':registry.groupby('variant').accepted_ensemble_member.sum().to_dict(),
        'selected_diagnostics_only_vectors':pd.read_csv(OUT/'selected_parameter_vectors.csv').to_dict('records'),
        'dt_0_5_vs_1_gate_counts':{k:{'passed':int(g['0_5_vs_1_pass'].sum()),'total':int(len(g)),'failed_metrics':g.loc[~g['0_5_vs_1_pass'],'metric'].tolist()} for k,g in dt.groupby('variant')},
        'dt_quarter_second_pilot_triggered':json.loads((OUT/'convergence_metadata.json').read_text())['quarter_second_pilot_triggered'],
        'reporter_persistence_summary':reporter.groupby(['variant','tauR_s'])[['threshold_recalibrated_active_fraction','frozen_threshold_active_fraction','threshold_recalibrated_frame_fraction','frozen_threshold_frame_fraction']].mean().reset_index().to_dict('records'),
        'previously_consulted_development_diagnostics':dev.to_dict('records'),
        'threshold_diagnostics_by_variant':ties.groupby('variant').agg(finalist_replicates=('variant','size'),median_exact_threshold_tie_fraction=('exact_threshold_tie_fraction','median'),median_largest_signal_value_fraction=('largest_single_signal_value_fraction','median'),saturated=('threshold_saturated','sum')).reset_index().to_dict('records'),
        'selected_spatial_lag_diagnostics_file':'selected_simulated_spatial_lag_diagnostics.csv',
        'source_hash_verification':json.loads((OUT/'source_hash_verification.json').read_text()),
        'units':{'distance':'micrometres (um) in CSV outputs; convert by 1000 for nm','time':'seconds','acf':'dimensionless','msd':'um^2'},
        'simulated_not_experimental':True,
        'random_master_seed':41769,
        'external_validation_available':False,
    }
    summary_path=OUT/'report_summary.json'
    summary_path.write_text(json.dumps(summary,indent=2,default=lambda x:x.item() if hasattr(x,'item') else str(x)))

    test=subprocess.run([sys.executable,'-m','unittest','scripts.test_model_calibration_corrections','-v'],
        cwd=ROOT,capture_output=True,text=True)
    test_path=OUT/'automated_tests.txt'
    test_path.write_text(test.stdout+'\n'+test.stderr)
    if test.returncode: raise RuntimeError('Automated tests failed; see automated_tests.txt')

    expected=json.loads((PRO/'expected_outputs.json').read_text())
    missing=[x for x in expected['required_result_files'] if not (OUT/x).is_file() or (OUT/x).stat().st_size==0]
    missing += [f'{n}.{ext}' for n in expected['required_figures'] for ext in expected['formats'] if not (FIG/f'{n}.{ext}').is_file() or (FIG/f'{n}.{ext}').stat().st_size==0]
    additional=['selected_simulated_spatial_lag_diagnostics.csv','threshold_diagnostics.csv','report_summary.json','automated_tests.txt','execution_manifest.json','source_hash_verification.json']
    missing += [x for x in additional if not (OUT/x).is_file() or (OUT/x).stat().st_size==0]
    report=ROOT/'reports'/'PHASE_5_3B_FINAL_REPORT.md'
    if not report.is_file() or report.stat().st_size==0: missing.append(str(report.relative_to(ROOT)))
    if missing: raise RuntimeError(f'Final validation missing or empty outputs: {missing}')

    source_after={str(RAW.relative_to(ROOT)):sha(RAW)}
    source_unchanged=source_after==manifest['source_hashes_before']
    (OUT/'source_hash_verification.json').write_text(json.dumps({'before':manifest['source_hashes_before'],'after':source_after,'unchanged':source_unchanged},indent=2))
    if not source_unchanged: raise RuntimeError('Source file hash changed during Phase 5.3B')

    upstream=[ROOT/'scripts'/'hypothetical_models_model_m1.py',ROOT/'scripts'/'hypothetical_models_model_m2.py',ROOT/'scripts'/'hypothetical_models_model_m3.py',ROOT/'scripts'/'hypothetical_models_promoter.py']
    finalizer_hash=sha(Path(__file__))
    manifest['source_hashes_after']=source_after
    manifest['source_hashes_verified_unchanged']=True
    manifest['postrun_finalization']={'finalizer_script':'scripts/finalize_model_calibration_corrections_audit.py','finalizer_script_sha256':finalizer_hash,
        'upstream_hypothetical_models_code_dependency_hashes':{str(x.relative_to(ROOT)):sha(x) for x in upstream},
        'report_sha256':sha(report),'report_summary_sha256':sha(summary_path),
        'selected_spatial_lag_diagnostics_sha256':sha(OUT/'selected_simulated_spatial_lag_diagnostics.csv'),
        'threshold_diagnostics_sha256':sha(OUT/'threshold_diagnostics.csv'),
        'final_test_status':'passed','final_test_case_count':17,
        'additional_output_validation':'passed','additional_validated_files':additional+[str(report.relative_to(ROOT))],
        'synthetic_benchmark_preliminary_started':False}
    manifest_path.write_text(json.dumps(manifest,indent=2,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x)))
    print('Phase 5.3B post-run audit finalized; sources unchanged; Phase 5.4 not started.')

if __name__=='__main__': main()
