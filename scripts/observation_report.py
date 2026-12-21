from pathlib import Path
import hashlib,json,platform,subprocess
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];R=ROOT/'results/observation_sensitivity';RAW=ROOT/'data/raw'
b=json.loads((R/'reference_baseline.json').read_text(encoding='utf-8'))
t=pd.read_csv(R/'temporal_summary.csv');n=pd.read_csv(R/'spatial_noise_summary.csv');m=pd.read_csv(R/'missingness_summary.csv');c=pd.read_csv(R/'combined_factorial_summary.csv');r=pd.read_csv(R/'reporter_persistence_lagged_correlations.csv')
def table(df,cols):
 q=df[cols]
 head='| '+' | '.join(cols)+' |\\n| '+' | '.join(['---']*len(cols))+' |'
 rows=[]
 for _,row in q.iterrows():
  vals=[]
  for v in row:
   if isinstance(v,(float,)): vals.append(f'{v:.4f}')
   else: vals.append(str(v))
  rows.append('| '+' | '.join(vals)+' |')
 return head+'\\n'+'\\n'.join(rows)
hashes=[]
for p in sorted(RAW.glob('elife-41769-supp*.csv')):
 hashes.append({'file':p.name,'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
import numpy,scipy,matplotlib,sklearn,statsmodels,requests
packages={x.__name__:x.__version__ for x in [numpy,pd,scipy,matplotlib,sklearn,statsmodels,requests]}
commit=subprocess.check_output(['git','-C',str(ROOT/'literature/2018_eLife_Alexander_et_al'),'rev-parse','HEAD'],text=True).strip()
figs=sorted(x.stem for x in (ROOT/'figures/observation_sensitivity').glob('*.png'))
tv=t[t['mode']=='joint']
nv=n[['added_sd_nm_per_axis','mean_abs_error_um_mean','rms_deviation_um_mean','paired_effect_delta_nm_mean','active_effect_delta_nm_mean','threshold_100_discordance_mean']].copy()
nv['MAE_nm']=nv.pop('mean_abs_error_um_mean')*1000;nv['RMS_nm']=nv.pop('rms_deviation_um_mean')*1000
mv=m[m.target_extra_fraction.eq(.5)]
cv=c[(c.interval_seconds.isin([30,120,300]))&c.noise_sd_nm.isin([0,100])&c.extra_random_missing.isin([0.,.4])]
rv=r[r.lag_frames_distance_minus_signal.eq(0)]
text=f"""# EP-MAP Phase 5.2 — Final empirical information-loss analysis

**Status:** Phase 5.2 completed to the defensible computational scope below; stopped before Phase 5.3.  
**Date:** 2026-12-15.  
**Frozen design:** protocols/observation_sensitivity/frozen_protocol.json and protocols/observation_sensitivity/PROTOCOL.md.

## Executive summary

The focal Sox2-MS2_ESC reference recalculates exactly: {b['loci']} loci, {b['active_loci']} locus-level Active_Transcribing positive and {b['inactive_loci']} negative, {b['loci_paired_states']} loci with valid localization in both Pass_Filter states, {b['candidate_burst_starts']} candidate onsets, {b['frame_rows']:,} locus-frame records, and nominal 30 s cadence. The paired positive-minus-negative distance effect is {b['paired_mean_difference_nm']:.4f} nm (locus-bootstrap 95% CI [{b['paired_effect_locus_bootstrap_95ci_nm'][0]:.3f}, {b['paired_effect_locus_bootstrap_95ci_nm'][1]:.3f}]). The locus-level Active_Transcribing active-minus-inactive effect is {b['active_minus_inactive_mean_nm']:.4f} nm (95% locus-bootstrap CI [{b['active_minus_inactive_locus_bootstrap_95ci_nm'][0]:.3f}, {b['active_minus_inactive_locus_bootstrap_95ci_nm'][1]:.3f}]). These are estimates over observed data, not mechanistic equivalence tests.

The supplied corrected relative XYZ components reproduce corrected Euclidean distances over {b['vector_distance_rows']:,} complete vectors to a maximum absolute difference of {b['vector_distance_max_abs_discrepancy_um']:.3g} µm. The 30 s / zero-noise / zero-extra-missing combined condition matches the reference to floating-point precision. No raw source was modified, no original spatial null was imputed, and no microscopy archive or GPU framework was used.

All planned grid levels were run: 8 temporal cadences and every phase residue; 8 coordinate-noise levels; 5 additional-missingness patterns at 7 fractions and 100 realizations each; 5 reporter smoothing timescales; and 36 combined settings with 100 realizations each. Eight automated tests pass. Provenance and pre/post source hashes are in results/observation_sensitivity/run_manifest.json.

Some requested endpoints remain unresolved and are not represented as negative findings: event-aligned profile RMSE and event timing shifts were not computed; state-specific coverage by missingness realization and batch-cluster perturbation sensitivity were not implemented. Coarse cadence cannot identify the original 3-negative-frame/30-second initiation history. Monte Carlo intervals for spatial and missingness perturbations are not locus-sampling CIs.

## Frozen definitions and design

- Primary source: Supplementary file 6, condition Sox2-MS2_ESC, locus key (Batch, Locus_ID). Repeated frames/events are not biological replicates.
- Raw frame classification Pass_Filter remains distinct from the session/locus Active_Transcribing flag; derived event intervals never overwrite either.
- Reference candidate onset: positive frame after three consecutive negative frames at original 30-second cadence, with consecutive frame indices. Downsampled three-sampled-frame detections are reported separately because their physical duration changes with cadence.
- Temporal intervals: 30, 60, 90, 120, 150, 180, 240, 300 seconds. All phase offsets were evaluated. Joint downsampling and spatial downsampling with original transcription retained give the same paired estimates when restricted to genuinely observed common timestamps; no interpolation is used.
- Added coordinate uncertainty: independent zero-mean Gaussian per relative XYZ coordinate component. Coordinates are µm; nm SD is divided by 1000 before adding; Euclidean norm is recalculated. This is hypothetical relative-vector error, not label-specific noise or a validated imaging model.
- Missingness: additional removals only among currently observed distances; original missingness retained. End-weighted, activity-dependent and distance-dependent patterns are sensitivity schemes; distance-dependent is hypothetical.
- Master seed 41769, stable SHA-256-derived streams. 100 Monte Carlo realizations at each stochastic setting. Combined grid samples one valid phase per realization; phase-offset variability and Monte Carlo variability are distinct.
- Reporter sensitivity uses causal EWMA transforms of Norm_MS2_Signal. Pass_Filter is unchanged. These are not validated MS2 kinetic models and no alternative thresholded calls are asserted.

## Baseline verification

| Measure | Value |
|---|---:|
| Focal loci | {b['loci']} |
| Active / inactive locus flags | {b['active_loci']} / {b['inactive_loci']} |
| Loci with observed distances in both Pass_Filter states | {b['loci_paired_states']} |
| Reference candidate onsets | {b['candidate_burst_starts']} |
| Frame records / valid distances | {b['frame_rows']:,} / {b['distance_observed']:,} |
| Positive Pass_Filter frame fraction | {b['positive_frame_fraction']:.6f} |
| Paired positive-minus-negative effect | {b['paired_mean_difference_nm']:.4f} nm |
| Paired locus-bootstrap 95% interval | [{b['paired_effect_locus_bootstrap_95ci_nm'][0]:.3f}, {b['paired_effect_locus_bootstrap_95ci_nm'][1]:.3f}] nm |
| Active-minus-inactive locus effect | {b['active_minus_inactive_mean_nm']:.4f} nm |
| Active locus-bootstrap 95% interval | [{b['active_minus_inactive_locus_bootstrap_95ci_nm'][0]:.3f}, {b['active_minus_inactive_locus_bootstrap_95ci_nm'][1]:.3f}] nm |
| Observed frame interval | {b['sampling_intervals_observed']} seconds |
| XYZ consistency max absolute discrepancy | {b['vector_distance_max_abs_discrepancy_um']:.3g} µm |

Both intervals cross zero. That does not imply equivalence. File 5’s 53 call discrepancies and unmatched records remain unresolved; file 6 remains primary for spatial/transcription comparisons, consistent with Phase 5.1B.

## Temporal downsampling

Means below average phase offsets. Offset SD is phase variation, not a confidence interval. Paired-change intervals are locus-bootstrap intervals conditional on phase; they do not include uncertainty over offsets.

{table(tv,['interval_seconds','offsets','mean_obs_retention','mean_active_retention','mean_event_retention','mean_paired_effect_nm','offset_sd_paired_effect_nm','mean_paired_change_ci_width_nm'])}

Reference-event retention counts original candidate onset frames that are still sampled and positive. It is not recall against unobserved biological events. Re-detected events under the fixed sampled-frame rule are in temporal_all_phases.csv. We did not assign timing shifts or one-to-one event matches: coarse-grid negatives cannot reconstruct the original initiation history. Exact physical-time matching is unsupported beyond the original 30-second grid.

## Added coordinate noise

Results are Monte Carlo means over 100 perturbations. Distance MAE/RMS compare against the empirical observed lengths, not noise-free truth. Threshold discordance columns for 25, 50, 100, 150, 200 nm are observational proxies only, not molecular contact calls.

{table(nv,['added_sd_nm_per_axis','MAE_nm','RMS_nm','paired_effect_delta_nm_mean','active_effect_delta_nm_mean','threshold_100_discordance_mean'])}

q025/q975 and mc_sd columns in spatial_noise_summary.csv quantify perturbation variability over a fixed observed cohort. They are not sampling CIs. Zero added noise matches the input geometry within floating point tolerance. No source-supported anisotropic error covariance was available; only the predefined isotropic model was used.

## Additional spatial missingness

At the 50% additional-removal target:

{table(mv,['scheme','mean_actual_fraction_mean','locus6d_mean_mean','fixed_loci_mean_mean','observation_retention_mean','paired_delta_mean','active_delta_mean'])}

The natural paired cohort and surviving members of the baseline paired cohort are both tabulated. Actual removed fraction is relative to currently observed distance rows. Additional missingness does not remove original nulls. End weighting favors later frame indices, not symmetric movie edges. Activity-dependent removal weights positive Pass_Filter frames. Distance-dependent removal is hypothetical informative missingness. Quantiles are over 100 Monte Carlo realizations, not biological-sampling CIs; detailed state-specific coverage and event-aligned curves by realization remain uncomputed. Effects can shift through both observation loss and cohort selection.

## Combined factorial

Full 4 × 3 × 3 results are in combined_factorial_summary.csv (36 settings, 100 realizations each). The selected rows below are a readable subset. Values are Monte Carlo summaries, not CIs.

{table(cv,['interval_seconds','noise_sd_nm','extra_random_missing','obs_retention_mean','paired_effect_nm_mean','paired_effect_nm_mc_sd','active_effect_nm_mean'])}

The analysis draws a phase per realization, samples observed frames, adds coordinate noise, then applies random removal. First-half versus second-half means support only a coarse convergence check; 100 draws do not guarantee convergence, especially at high degradation. No formal factorial interaction model or composite score was fit.

## Reporter persistence

At zero lag, causal EWMA sensitivity yields:

{table(rv,['tau_seconds','loci_with_valid_corr','mean_locus_pearson_r','median_locus_pearson_r'])}

All lags are in reporter_persistence_lagged_correlations.csv; signal-distance associations are descriptive, not causal. No threshold calibration justified generating proxy classifications.

## Reproducibility and integrity

Python {platform.python_version()}; package versions: {json.dumps(packages,sort_keys=True)}.  
Original analysis repository commit: {commit}.  
Master seed: 41769. Baseline intervals use 10,000 resamples; phase-specific temporal paired-change intervals use 2,000 resamples; stochastic perturbations use 100 realizations per setting.

| Raw input | Bytes | SHA-256 |
|---|---:|---|
{chr(10).join('| '+x['file']+' | '+str(x['bytes'])+' | '+x['sha256']+' |' for x in hashes)}

Eight automated tests pass. Run with .venv/Scripts/python.exe scripts/test_observation_sensitivity.py. The reproducibility entry point is .venv/Scripts/python.exe scripts/run_observation_sensitivity.py. Commands/outcomes are in logs/observation_sensitivity_run.log; before/after hash verification is in results/observation_sensitivity/run_manifest.json. All analysis artifacts are local. The source CSVs in data/raw remain byte-identical.

## Figures

Each PNG is 300 DPI and has an SVG counterpart in figures/observation_sensitivity.

{chr(10).join('- figures/observation_sensitivity/'+f+'.png and .svg' for f in figs)}

## Limitations and recommendations for Phase 5.3

1. Supplementary file 6 is a spatially selected subset. File 5 call discrepancies remain unresolved; no calls were reconciled.
2. Imaging batches are not established biological replicates. Perturbation intervals use loci; no batch-cluster uncertainty was recomputed here.
3. Relative-vector noise is hypothetical isotropic independent noise; no calibrated anisotropic localization covariance or separate label-noise model was available.
4. Missingness schemes are sensitivity settings, not empirical mechanisms. Complete-case analysis does not remove informative missingness.
5. Temporal modes coincide at paired sampled timestamps. At coarse cadence, a fixed three-sampled-frame rule changes physical meaning; exact time-matched event detection, event timing shifts and event-aligned profile RMSE remain unresolved.
6. Detailed state-specific coverage under each missingness realization and event-aligned missingness profiles were not computed.
7. Monte Carlo convergence was screened by replicate halves; effective sample size diagnostics and formal combined-factor interaction inference were not performed.
8. Reporter smoothing timescales are exploratory signal transforms, not validated transcription kinetics.
9. These observational degradation analyses do not demonstrate or disprove a molecular mechanism, do not establish mechanistic identifiability, and do not support equivalence claims.

Recommendation: in Phase 5.3, if separately authorized, first resolve event matching and cohort definitions against original analysis inputs; then add paired event-profile degradation estimates and batch-cluster sensitivity. Competing mechanistic generative models were not introduced.
"""
(ROOT/'reports/PHASE_5_2_FINAL_REPORT.md').write_text(text,encoding='utf-8')
print('Report written:',len(text),'characters; figures:',len(figs))
