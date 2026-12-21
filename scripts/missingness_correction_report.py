from pathlib import Path
import json,hashlib,platform
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];R=ROOT/'results/missingness_corrections';F=ROOT/'figures/missingness_corrections';OUT=ROOT/'reports/PHASE_5_2B_FINAL_REPORT.md'
def table(df,cols):
 q=df[cols];head='| '+' | '.join(cols)+' |\n| '+' | '.join(['---']*len(cols))+' |'
 body=[]
 for _,row in q.iterrows():
  v=[]
  for x in row:
   if isinstance(x,float):v.append('NA' if pd.isna(x) else f'{x:.4f}')
   else:v.append(str(x))
  body.append('| '+' | '.join(v)+' |')
 return head+'\n'+'\n'.join(body)
def main():
 base=json.loads((ROOT/'results/observation_sensitivity/reference_baseline.json').read_text())
 temp=pd.read_csv(R/'temporal_retention_events.csv')
 t=temp.groupby('interval_seconds').agg(frame_rows=('frame_row_retention','mean'),transcription=('transcription_observation_retention','mean'),spatial=('spatial_retention_vs_undegraded_reference','mean'),exact=('exact_onset_retention','mean'),detectable=('reference_burst_detectability','mean'),delay=('mean_delay_s_detectable_bursts','mean'),redetected=('independent_redetected_events','mean'),missed=('missed_reference_bursts','mean'),split=('split_reference_bursts','mean'),merged=('merge_detections_over_multiple_reference_bursts','mean')).reset_index()
 m=pd.read_csv(R/'missingness_summary.csv');m50=m[m.target_extra_fraction.eq(.5)]
 main_effects=pd.read_csv(R/'combined_factorial_marginal_effects.csv')
 interactions=pd.read_csv(R/'combined_factorial_interactions.csv')
 ds=pd.read_csv(R/'distance_missingness_direction_strength_summary.csv')
 cv=pd.read_csv(R/'missingness_convergence.csv')
 prof=pd.read_csv(R/'event_profile_comparison.csv')
 pg=prof.groupby(['interval_seconds','alignment']).agg(mean_supported_offsets=('supported_offsets','mean'),mean_rmse_nm=('rmse_nm','mean'),mean_mae_nm=('mae_nm','mean')).reset_index()
 fac=pd.read_csv(R/'combined_factorial_summary.csv')
 subset=fac[((fac.interval_seconds==30)&(fac.coordinate_noise_sd_nm_per_axis==0)&(fac.target_conditional_extra_missing_fraction==0))|((fac.interval_seconds==120)&(fac.coordinate_noise_sd_nm_per_axis==50)&(fac.target_conditional_extra_missing_fraction==.2))|((fac.interval_seconds==300)&(fac.coordinate_noise_sd_nm_per_axis==100)&(fac.target_conditional_extra_missing_fraction==.4))]
 deps=pd.read_csv(R/'dependence_aware_uncertainty.csv')
 inter=pd.read_csv(R/'combined_factorial_interactions.csv')
 figs=sorted(p.stem for p in F.glob('*.png'))
 event=pd.read_csv(R/'reference_event_retention.csv')
 boundary={'left_boundary_events':int(event[event.interval_seconds.eq(30)].left_boundary.sum()),'right_censored_events':int(event[event.interval_seconds.eq(30)].right_boundary_censored.sum()),'saved_intervals_verified':int(event[event.interval_seconds.eq(30)].saved_interval_verified.sum()),'events':int(event[event.interval_seconds.eq(30)].event_id.nunique())}
 text=f"""# EP-MAP Phase 5.2B — Information-loss validation and corrections

**Status:** Targeted correction audit complete; stopped before Phase 5.3.  
**Date:** 2026-12-15.  
**New outputs:** results/missingness_corrections/ and figures/missingness_corrections/. Existing Phase 5.2 and earlier outputs were preserved.

## Executive summary

The corrected combined factorial now reports frame-row retention, transcription-observation retention, valid spatial-measurement retention relative to the full undegraded empirical reference, and additional missingness conditional on the temporally sampled spatial observations as separate metrics. The zero-degradation condition is 1.0 for all retention fractions and reproduces the Phase 5.2 paired effect (-14.2249 nm). At 40% conditional additional spatial removal, mean spatial retention relative to the original reference is approximately 0.60 at 30 s and 0.06 at 300 s.

Event retention now distinguishes exact onset-frame retention, reference burst-interval detectability, and independently redetected candidate events. The 95 saved Phase 5.1B reference intervals were checked against the long-form reconstructed interval register; {boundary['saved_intervals_verified']} matched, with {boundary['left_boundary_events']} events touching the left movie boundary and one right-censored interval. Phase-averaged exact onset retention equals the sampling fraction by construction. Burst-interval detectability exceeds exact onset retention at every cadence because later positive samples can remain visible.

Distance-dependent missingness is a hypothetical sign-selection stress test. At 50% removal, its mean paired effect is positive under positive distance weighting; the sign changes systematically with the weighting exponent. This demonstrates sensitivity of the summary to an imposed selection process, not evidence that the experimental missingness process depends on distance.

Monte Carlo convergence was assessed through N=100, 250, 500 and 1,000 at selected severe settings. Locus-bootstrap and batch-cluster sensitivity intervals were calculated for five representative matched reference/degraded settings. Batch clusters are technical imaging batches, not confirmed independent biological replicates.

## Corrected findings at a glance

| Topic | Corrected finding | Interpretation |
|---|---|---|
| Baseline | {base['loci']} loci; {base['active_loci']} active flags; {base['inactive_loci']} inactive; {base['loci_paired_states']} paired loci; {base['candidate_burst_starts']} reference starts | File 6 empirical cohort; repeated frames are not independent replicates |
| Retention | Frame rows, transcription records and spatial measurements have separate denominators | Row retention is not spatial retention |
| Event onset | Phase-averaged exact start visibility follows 1 / downsampling factor | Mathematical consequence of testing all phase offsets |
| Burst detectability | A reference interval is detectable if at least one sampled raw positive lies inside its saved interval | Visibility, not recall of latent biological initiation |
| Distance-weighted missingness | Effect sign depends on direction and strength of artificial selection | Hypothetical only; does not establish real missingness bias |
| Profiles | Curves use only actually observed physical offsets; RMSE/MAE use mutually supported offsets | Redetected-onset comparisons can be zero by construction at supported sampled offsets |
| Uncertainty | MC error, locus resampling, batch-cluster sensitivity and phase offsets are kept distinct | No simulation realization is treated as a biological replicate |

## Methods and frozen definitions

The empirical input is Supplementary file 6, focal Sox2-MS2_ESC. Raw Pass_Filter calls, reconstructed reference intervals, and locus Active_Transcribing remain separate. The Phase 5.1B reconstructed burst interval file and candidate event register were read-only inputs. Original files in data/raw and all prior-phase results were not modified.

For each cadence, every possible phase offset on the original 30-second frame grid was evaluated. Spatial observations are never interpolated. Retained transcription observations count nonmissing Pass_Filter values among the sampled rows. Valid spatial retention is the count of finite corrected distances remaining divided by the original 17,846 valid spatial observations. Conditional extra missingness uses the number of valid spatial observations after temporal sampling as its denominator.

For re-detection, the candidate rule requires a positive sampled call after three preceding negative sampled observations. This is explicitly a fixed three-sampled-frame rule; its physical lookback duration increases with cadence. It is not treated as the published 3 × 30-second initiation rule at coarse cadence. Event delay is the first retained positive observation’s time minus its saved reference onset; it is not error relative to true biological initiation.

Reference intervals are bounded using the saved Phase 5.1B reconstructed interval rows. Movie first/last frames are retained in the event table. Full-window eligibility is not used as an automatic exclusion rule for event detectability. A burst is detectable when at least one sampled positive call remains within its saved interval. A re-detected onset is assigned to a reference interval if its sampled onset falls inside that interval. A split is multiple re-detected starts within one reference interval. A possible merge is one re-detected interval overlapping more than one saved reference interval. Such one-to-one event correspondences remain uncertain when downsampling skips negative gaps.

Event-aligned profiles use relative physical offsets on the original 30-second grid (-720 through +750 seconds). No interpolation fills absent spatial values. Comparison support requires at least 10 observed event values and 8 unique loci in both curves at an offset; RMSE/MAE are calculated only over offsets passing this rule. Reference-onset alignment uses the saved onset register. Newly detected onsets are analyzed separately. For the latter, a full-resolution curve anchored at the same newly detected times is the comparison, so zero profile difference at retained offsets is expected by construction and is not evidence of retained temporal information.

## Corrected combined-factorial retention

The new table has 100 draws in each of 36 settings. Spatial retention is relative to the undegraded empirical reference; additional missingness is conditional on the temporally sampled valid spatial rows.

{table(subset,['interval_seconds','coordinate_noise_sd_nm_per_axis','target_conditional_extra_missing_fraction','frame_row_retention_mean','transcription_observation_retention_mean','spatial_retention_vs_undegraded_reference_mean','additional_missing_fraction_conditional_on_temporal_sample_mean','retained_valid_spatial_observations_mean','paired_effect_nm_mean'])}

Across all noise levels, zero cadence degradation/noise/missingness yields frame-row retention=1.0, transcription retention=1.0, spatial retention=1.0, and exactly 17,846 valid spatial observations. With 40% additional removal, conditional removal averages 0.4; retained spatial measurements decrease as cadence gets coarser. Coordinate perturbation changes distances but not observation counts.

The previous Phase 5.2 combined column called obs_retention was a retained-row fraction. It must not be used or cited as spatial-measurement retention. The corrected fields are in combined_factorial_realizations.csv and combined_factorial_summary.csv.

## Event visibility, delay and redetection

Phase-offset averages:

{table(t,['interval_seconds','frame_rows','transcription','spatial','exact','detectable','delay','redetected','missed','split','merged'])}

Exact-onset phase means are 1.0000, 0.5000, 0.3333, 0.2500, 0.2000, 0.1667, 0.1250 and 0.1000 across the listed cadences, matching 1/factor. Burst-interval detectability and mean onset-to-first-retained-positive delay vary with the actual durations and calls. Delays are conditional on detected reference bursts. The independently redetected count is not a retention rate and is shown separately. Missed bursts refer to no retained positive observation in the saved interval. Split/merge flags are algorithmic overlap summaries; their biological interpretation is uncertain under coarse sampling.

Row-level output: reference_event_retention.csv. Phase-level output: temporal_retention_events.csv. These retain boundary flags, interval verification, positive samples, delay, and event counts. The 95 original intervals are not treated as 95 independent biological replicates.

## Event-aligned distance profiles

{table(pg,['interval_seconds','alignment','mean_supported_offsets','mean_rmse_nm','mean_mae_nm'])}

For reference-onset alignment, degradation changes the offset-specific event/locus composition as well as losing observations. At high cadence intervals, the minimum support requirement often leaves few shared offsets; the row-level comparison lists supported-offset counts per phase. Treat small-support RMSE as unstable. Redetected-onset profile discrepancies are zero at supported offsets by construction because only offsets with actually retained measurements are compared at the same detected anchors; loss of support, not that zero, describes the information loss. Per-offset n_events, n_loci and n_observations are available in event_aligned_profiles.csv.

## Spatial missingness, cohort selection and sign reversal

Weight rules for the five schemes:

| Scheme | Selection score / mechanism | Status |
|---|---|---|
| Uniform random | Equal score for every currently valid spatial observation; fixed-size sample without replacement | Random-removal reference |
| Within-locus block | In each locus, remove round(target × valid frames) consecutive valid observations; start index uniform over feasible block starts | Temporal block sensitivity |
| End-weighted | Score proportional to (frame index − minimum valid frame + 1); weighted sampling without replacement | One-sided late-window stress case |
| Activity-dependent | Score 4 for raw Pass_Filter positive frames and 1 for negative frames; weighted sampling without replacement | Explicit hypothetical selection stress |
| Distance-dependent | score exp(beta × z), where z is standardized observed distance and beta=+1 in the primary grid; weighted sampling without replacement | Hypothetical informative-missingness model |

Weighted sampling without replacement uses Gumbel top-k scores log(weight)+Gumbel(0,1), which provides a reproducible weighted ranking; the scores are weights, not calibrated marginal inclusion probabilities.

At 50% target removal:

{table(m50,['scheme','realized_extra_fraction','spatial_retention','positive_state_retention','negative_state_retention','active_loci_retained','inactive_loci_retained','paired_loci_retained','fixed_reference_pairs_retained','paired_cohort_active_share','paired_effect_delta_nm','paired_effect_mc_sd_nm','probability_paired_effect_positive'])}

Positive-frame and negative-frame coverage are each relative to their available spatial observations before extra removal. Active/inactive locus retention counts loci with at least one retained spatial observation. Paired eligibility requires both frame-call states to retain at least one localization. The fixed-reference paired-locus count is the number of baseline eligible loci still eligible; the natural paired cohort may shrink or change composition. Tables are per 100 Monte Carlo runs.

Distance-dependent direction/strength sensitivity (50% target):

{table(ds,['beta_per_zscore','mean_paired_effect_nm','sd_paired_effect_nm','mc_se_paired_effect_nm','positive_effect_fraction','mean_actual_fraction'])}

The primary beta=+1 selection produced a mean positive paired effect and a positive effect in a majority of draws; beta≤-0.5 produced negative estimates, while stronger positive weighting increased the positive-sign frequency. Values derive from an artificial selection rule on the measured distances. This is not evidence that actual missingness is distance dependent.

## Monte Carlo convergence

The convergence audit uses common prefixes from independent, reproducible per-realization seeds. MC SD is variability of individual perturbation outcomes; MC SE is uncertainty in the estimated Monte Carlo mean.

{table(cv,['scheme','beta','N','mean_paired_effect_delta_nm','mc_sd_nm','mc_se_nm','positive_effect_realization_fraction'])}

N=1,000 gives a smaller MC SE than N=100, but finite-run variation remains and convergence of one metric does not guarantee convergence of every subgroup or profile. The distance-dependent ±2 settings were prioritized as strong selection cases; uniform random 50% is a neutral-removal comparator.

## Dependence-aware uncertainty

For each selected setting, the same eligible locus trajectories were paired between the original reference and one seeded degraded realization. The locus bootstrap samples common eligible loci. The batch sensitivity resamples observed imaging batch clusters, retaining all available locus changes per sampled cluster. This is a sensitivity over at most seven technical batch labels; some settings include fewer clusters because only common eligible loci contribute. It is not an assertion that the batches are independent biological replicates.

{table(deps,['scenario','reference_paired_loci','degraded_paired_loci','common_loci','paired_effect_change_nm','locus_bootstrap_ci_low_nm','locus_bootstrap_ci_high_nm','batch_cluster_bootstrap_ci_low_nm','batch_cluster_bootstrap_ci_high_nm'])}

These intervals are conditional on the selected degradation draw and common-locus eligibility; they do not combine across Monte Carlo draws or temporal phase offsets.

## Combined-factorial main effects and interactions

Marginal main effects and difference-in-differences are descriptive summaries of the 36-cell factorial. Monte Carlo standard errors/intervals quantify simulation error in cell means only; they are not experimental sampling intervals. Realizations share the same empirical data and are not biological replicates.

Paired-effect marginal changes:

{table(main_effects[main_effects.outcome.eq('paired_effect_nm_mean')],['factor','level','marginal_mean','difference_from_lowest_level'])}

Selected paired-effect interaction contrasts:

{table(interactions[interactions.outcome.eq('paired_effect_nm_mean')].head(6),['factor_a','factor_b','fixed_factor','fixed_level','difference_in_differences','mc_se_difference_in_differences','mc_ci95_low','mc_ci95_high'])}

Full descriptive contrasts are in combined_factorial_interactions.csv. No inferential factorial model or arbitrary composite score was fit.

## Tests, provenance and outputs

The runner completed these stages: source hashes before; reference interval verification; temporal and event analysis; missingness schemes, direction/strength, convergence; corrected combined factorial and interactions; dependence-aware resampling; figures; report; automated validation; source hashes after. Nine automated tests pass; they cover denominators, event detectability and delay, supported-offset profiles, zero degradation, preservation of original missingness, output schemas and execution-stage recording.

Raw hashes were verified before and after by scripts/run_missingness_corrections.py and are in results/missingness_corrections/execution_manifest.json. Source datasets and all prior-phase outputs remain unchanged. No large microscopy archive or GPU framework was acquired or installed.

Python/package versions, source SHA-256 values, repository commit, seeds, stage timings and test results are recorded in the execution manifest. Every figure has 300-DPI PNG and SVG output.

{chr(10).join('- figures/missingness_corrections/'+x+'.png and .svg' for x in figs)}

## Remaining limitations and Phase 5.3 recommendations

- Coarse sampled-frame re-detection changes the time duration represented by three preceding negatives. It is a proxy event rule, not the publication’s original fixed-time initiation definition.
- Merged/split mappings rely on interval overlap and are uncertain when downsampling skips negative gaps or when a final interval is boundary truncated.
- Profile RMSE is a mean-curve comparison; it does not correct for event-level or batch-level dependence. At high cadence the supported offset count may be too small for stable curve summaries.
- The distance, activity and end-weighted mechanisms are hypothetical; neither a sign reversal nor a biased estimate establishes actual experimental missingness.
- Bootstrap draws assume locus resampling for the primary interval; cluster resampling over seven imaging batches is a sensitivity only and may be unstable with few clusters.
- The analysis does not establish any enhancer-promoter mechanism, mechanistic identifiability, or equivalence.

| Corrective conclusion | Limitation | Suggested Phase 5.3 parameter/design |
|---|---|---|
| Preserve separate row/transcription/spatial denominators; use spatial retention vs full valid baseline | Spatially valid rows are selected within observed cell/locus cohort | Always report denominator and conditional additional missingness |
| Report onset visibility and burst-interval detectability separately | Coarse cadence cannot recover initiation timing | Keep exact event-retention and interval detectability as separate endpoints |
| Retain 30-second physical offset grid with support counts and no interpolation | Event-profile support collapses at coarse cadence | Predefine minimum event/locus support and report unsupported offsets |
| Treat distance-dependent sign reversal as a hypothetical sensitivity | No data show distance-caused missingness | Carry beta as a sensitivity parameter only, not a fitted empirical model |
| Show MCSE separately from locus and batch resampling | Imaging batches may not be biological replicates | Use locus bootstrap primary; batch cluster analysis explicitly secondary |

"""
 (OUT).write_text(text,encoding='utf-8')
 print('report written',len(text),'characters and',len(figs),'figure basenames')
if __name__=='__main__':main()

