# EP-MAP Phase 5.4 protocol — frozen before classifier evaluation

**Version:** 1.0. **Master seed:** 41769. **Date:** 2026-12-15. **Scope:** synthetic mechanism recoverability under declared model families only. The empirical Sox2 mechanism is not inferred. No Phase 5.3D, Phase 5.5 or external validation is included.

## Hypotheses

H1: Under the shared Regime A observation model and substantial nonzero couplings, some observable feature sets may recover generating family above the balanced five-class 20% chance baseline. Activity-only prediction is evaluated separately so overall activity is not mistaken for a mechanism-specific signature.

H2: Recovery can decline as cadence is coarsened, coordinate uncertainty or missingness increases, or reporter persistence changes. The study estimates performance under specified synthetic settings; it does not establish a universal information limit.

H3: Exact structural limits produce identical permitted observables under paired common stochastic inputs. Pairwise recovery there should be at the balanced 50% chance level. Near-degenerate, nonzero settings are not asserted to be mathematically equivalent.

H4: Reporter persistence may change M1/M3 observable confusion even when latent biology and initiation events are held fixed. Reporter times are phenomenological, not measured MS2 kinetics.

## Generators and numerical eligibility

Use the five families M0, M1, M2a, M2b and M3, shared two-timescale OU chromatin nuisance, shared locus/batch mean distribution, common reporter response, and Phase 5.3C event-driven promoter/within-ON initiation implementation. Use a common 0.5-second numerical integration step for the Phase 5.3C tested parameter ranges. M2b is restricted to `dt <= 0.5 s`. Each new extreme/near-zero coupling boundary receives targeted rate-bound, transition, path-alignment and finite/nonnegative output checks before inclusion. The 0.25-second spatial nuisance is shared where sub-cadence sensitivity is needed. The high-information observation grid is 1 second; the fast chromatin component remains hypothetical with tau=2 seconds in the primary Regime A pilot.

Hazard envelopes are constructed from the maximum admissible hazard for each paired configuration and shared across families. If a configuration exceeds its envelope or fails boundary checks, exclude it before feature evaluation and record the reason. Do not silently clip invalid hazards.

### Regimes

**A — well-separated hypothetical:** use the frozen nonzero Phase 5.3C registry couplings. Predeclared configuration grid: common basal activation scale `{0.9,1.1}` crossed with mechanism-coupling scale `{0.8,0.9,1.0,1.1,1.2}`. Every configuration and replicate is paired across all five families with shared spatial paths and candidate event streams. This varies parameter values prospectively; no classifier is used to choose values. These values remain hypothetical, not biological estimates.

**B — empirically motivated, not empirically calibrated:** use the five selected Phase 5.3B diagnostic regulatory vectors, frozen without further fitting. To avoid model-label information through selected nuisance values, set locus-activation heterogeneity to the common Regime A value (lognormal SD 0.2) for every family; the original family-specific heterogeneity entries remain recorded as provenance but are not applied in this sensitivity. Simulate three independent paired cohorts per family at 24 loci, 1,800 seconds, 30-second cadence and 60-second phenomenological reporter persistence. Compare spatial distance/quantile, ACF/MSD, transcription fraction, active-locus fraction and event-summary marginals to the original Phase 5.0/5.3B experimental targets when definitions align. A target mismatch remains a mismatch; these settings are not accepted calibration. Activity matching is descriptive only; no joint signature is tuned.

**C — structural overlap and near-degeneracy:** exact paired controls use ten paired independent base cohorts per limit and the Phase 5.3C exact limits. Under common inputs, the pair’s allowed observable feature vectors must agree to numerical tolerance before classifier testing. Binary model labels are balanced within paired group. Near-degeneracy uses coupling multipliers `{0,0.01,0.05,0.1,0.25,0.5,1}` with five paired cohorts per nonzero factor, for M1 vs M0, M2a vs M0, M2b vs M2a, and M3 vs M0. Exact and approximate overlap are reported separately. For M3/M1 also assess the steady-state mapping `kc=km*kp*tau_p`; it is only an approximation when `kp*tau_p*C` is small and priming tracks changes in C rapidly.

## Independent units and splits

Regime A contains ten parameter configurations and three independent stochastic replicate groups per configuration. Configurations with coupling multipliers 0.8, 1.0 and 1.2 (six configurations across basal scales) are training; multiplier 0.9 (two configurations) is validation; multiplier 1.1 (two configurations) is held-out parameter test. This estimates interpolation across the declared grid, not arbitrary parameter generalization. There are 30 paired base groups and 150 labelled family/cohort datasets. Each base group has all five families with common nuisance paths/events. Every derived degradation and reporter-persistence version inherits that base group and split. No frame or locus is an independent classifier row.

Regime B is descriptive and is not included in the primary five-class accuracy estimate. Regime C exact controls split by paired base group, never by individual pair members. Group-overlap assertions run before training and after all condition expansion.

## Information tiers and forbidden inputs

- **Tier 0:** hub and priming latent state, generator parameters and true mechanism are implementation diagnostics only; never classifier features.
- **Tier 1 oracle:** shared spatial path, promoter state and initiation events, consistently available for all families; diagnostic only.
- **Tier 2:** sampled relative fluorescent-label XYZ coordinates, reporter fluorescence and calls derived from that reporter.
- **Tier 3:** Tier 2 after declared cadence, relative-coordinate Gaussian noise and missingness.

Primary classifiers use Tier 2/3 numeric observable features only. No family, configuration, seed, opaque ID, split, event-generator metadata, or row counts are features. Opaque IDs and labels are held in separate files. Feature counts are not included as predictors. Missing feature values remain explicit until imputation within the training-only pipeline.

## Observation design

Tier 2 high-information reference: 1-second observation grid, no additional coordinate noise or missingness, reporter persistence 60 seconds. Individual axes: cadence `{1,5,10,30,60,120,300}` seconds; added isotropic relative-coordinate SD `{0,25,50,100,200}` nm per axis; additional random spatial removal `{0,0.1,0.2,0.4,0.5}`; reporter persistence `{30,60,120,180}` seconds with latent path and initiation events held fixed. Cadences must divide the simulated 1,800-second observation window and align to available 1-second timestamps. No interpolation is allowed.

Combined grid: cadence `{30,60,120,300}` seconds × added coordinate noise `{0,50,100}` nm per axis × additional spatial removal `{0,0.2,0.4}`, for 36 conditions. Run this grid on Regime A pilot cohorts after individual-axis and split checks pass. Secondary structured missingness (within-locus contiguous blocks and observation-window ends) is limited to selected settings. Use the same noise realization and missingness mask for all families within each paired base group/condition. Frame-row, transcription-observation and valid spatial denominators are reported separately.

The relative-coordinate perturbation acts on XYZ vectors before Euclidean distance. It is not independent label-noise and is not measured absolute localization precision. Reporter tau values are phenomenological. Any simulated observation with missing spatial XYZ remains missing; no interpolation or imputation is performed before feature calculation.

## Feature definitions and availability

Feature table definitions and required supports are machine-readable in `feature_registry.json`. Feature families: spatial marginals/threshold occupancies, physical-lag ACF and MSD, locus variation, reporter signal/calls, observed burst summaries, within-locus paired distance contrasts, active/inactive contrasts, lagged associations and event-aligned summaries. Distances use µm internally and are converted to nm only for reported effects. Close-separation thresholds are the predefined 25, 50, 100, 150 and 200 nm observational proxies. Temporal lags are physical seconds; unsupported lags are missing with a support count, not interpolated. For lag features, `distance(t)` is associated with the call at `t+lag`; negative lag means the call precedes the distance measurement. Distance-bin positive fractions require at least 10 valid paired observations per bin. Event-aligned offsets require exact sampled timestamps and at least three valid distances per offset. Activity-conditioned contrasts are undefined when a cohort lacks both classes. Missing numerical features are not replaced by zero.

Burst features use observed calls only. Candidate onset is a positive sampled call with no positive observed call in the preceding 90 physical seconds; burst intervals end at the last positive observation before the next candidate onset, retaining internal gaps shorter than 90 seconds and treating boundary events as censored. This is a fixed physical-time operational rule, not direct access to true initiation or the original 30-second frame labels.

## Classifiers and model selection

Baseline: majority class and a stratified random predictor. Main candidates: standardized/imputed regularized multinomial logistic regression, Random Forest, and HistGradientBoosting. All preprocessing and feature transformations fit on training rows only. A small prespecified candidate set is in `frozen_settings.json`. Choose the primary model using validation macro-F1 (ties choose logistic regression); report every candidate on the held-out test set. No test result changes hyperparameters or features. Pairwise logistic and Random Forest analyses use the six prespecified comparisons. Report balanced accuracy, macro-F1, per-class precision/recall, confusion matrices, log loss, pairwise AUROC and probability calibration (multiclass Brier/reliability bins) when supported.

Bootstrap the held-out base groups, retaining all five family rows and all condition versions in the sampled group. Use 1,000 deterministic group-bootstrap replicates where the test group count permits; clearly flag wide/unstable intervals. Regime C pair bootstrap resamples paired base groups. No frames, loci or degradation versions are resampled as independent datasets.

Label-permutation negative control: 100 permutations independently shuffle family labels within each paired base group, preserving the five-label balance; rerun the training-only pipeline on permuted train labels and evaluate against independently permuted held-out labels. Group IDs are kept whole. The null is absence of recoverable association between features and family, with expected balanced accuracy 20%; pairwise exact controls use 50%.

Modality ablation uses identical splits for spatial-only, transcription-only, joint, and joint-temporal features. A separate activity-only model and an activity-excluded mechanism-feature set quantify whether recovery is driven by overall activity. The activity-matched sensitivity uses fixed 0.05-wide bins of the observed positive-frame fraction and keeps only bins represented by all five families; require at least three independent paired base groups per family in each partition. Do not choose bins or calipers after seeing classification performance. If this common support is unavailable, report the matched analysis as not estimable rather than forcing matching.

Condition-matched evaluation trains/selects on each observation condition's training and validation groups and tests on independent groups of that same condition. Degradation-transfer evaluation trains on Tier 2 high-information data and evaluates the same independent test cohorts after degradation without refitting or test-time recalibration. A transfer failure alone is treated as domain shift, not fundamental loss of information.

## Pilot, scale-up and stopping rules

Run in this order: (1) unit/invariant tests, (2) small five-family generation pilot, (3) exact-equivalence paired artifact and label-leak audit, (4) split and feature schema validation, (5) Regime A high-information classification, (6) individual degradation axes, (7) the 36-condition grid, (8) Regime C and selected pairwise/ablation studies, (9) selected sample-size check at 96 and 347 loci if runtime permits. Do not start the next stage if an earlier stage fails assertions. Chunk one paired base group at a time; retain feature tables and metadata, not all 0.5-second trajectories.

Stop scaling if peak working memory exceeds 2.4 GB, the designated pilot exceeds 2 CPU-hours, numerical bounds/tests fail, or no leakage-free split with at least six independent test base groups per class can be formed. Report the feasible subset and all deferred axes. The benchmark is exploratory and does not establish universal identifiability, biological mechanism, or novelty.

## Frozen file and execution rules

The protocol, registry, feature registry, settings and expected schemas are hashed before classifier execution. Master seed 41769 is transformed into independent named deterministic streams. Source file6 SHA must match the Phase 5.3C frozen hash before and after. Never write to `data/raw/` or prior-phase result directories. All outputs identify synthetic versus empirical target summaries. Runner validates output schemas, split overlap, exact controls, chance baselines and required file existence before marking execution complete.
