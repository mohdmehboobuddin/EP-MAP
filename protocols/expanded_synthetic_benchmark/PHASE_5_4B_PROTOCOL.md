# EP-MAP Phase 5.4B — Frozen validation protocol

**Version:** 1.0, frozen before Phase 5.4B pilot and test evaluation. **Master seed:** 41769. **Scope:** synthetic recoverability only; no inference about the actual Sox2 mechanism. Preserve all prior phase artifacts. No Phase 5.5 work.

## Questions and evidence targets

1. Can the corrected Phase 5.4 runner reproduce accepted numerical outputs in an empty, separate output directory without using Phase 5.4 feature or score files as inputs?
2. Do Phase 5.4 high-information and degradation results persist with 30 or more independent paired held-out cohorts drawn from multiple held-out parameter configurations?
3. Does apparent recovery persist under a prospectively chosen synthetic parameter setting whose marginal frame-positive and active-locus distributions overlap across families?
4. Which portions of joint-feature recovery add information beyond explicit activity summaries, and how do paired degradation and modality differences vary across cohorts/configurations?

These are controlled synthetic questions. Neither the original nor matched settings are empirical calibrations.

## A. Clean-run reproduction protocol

Run `scripts/run_synthetic_benchmark_preliminary.py` with `--results-dir results/expanded_synthetic_benchmark/clean_reproduction/results` and `--figures-dir figures/expanded_synthetic_benchmark/clean_reproduction/figures`. Both output directories must be empty. The runner must generate all stages and frozen outputs without loading any prior Phase 5.4 features, score tables, report, or manifest. It may read the frozen Phase 5.3C parameter registry, Phase 5.3B empirical target summaries, and original Supplementary file 6 only for source-integrity comparison / Regime B descriptive checks.

Compare deterministic data outputs to the accepted `results/synthetic_benchmark_preliminary/` tables with sorted identifiers and numerical tolerance 1e-12; compare row counts, column schemas, source hashes, split audit, exact-feature audit, and expected figure names. Exact-pair tests must be scoped to their own comparison ID. Differences are reported, not overwritten. Manifest, timestamp, and vector-file metadata are excluded from byte-identical comparison.

## B. Expanded unmatched Regime A

Use the same five Phase 5.3C model families, common relative chromatin path, common thinning proposals, locus heterogeneity distribution, reporter, thresholds, observation operator and 0.25 s integration step. Duration remains 600 s burn-in plus 1,800 s observation; 24 loci per cohort. The expanded grid is inside the previously explored numerical envelope, with additional interpolation points:

- Basal scales: 0.90, 1.00, 1.10.
- Coupling scales: 0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20.
- Total configurations: 27.
- Train: coupling 0.80–1.00, 15 configurations, 3 independent paired cohorts/configuration (45 groups).
- Validation: coupling 1.05, 3 configurations, 4 cohorts/configuration (12 groups).
- Test: coupling 1.10, 1.15 and 1.20, 9 configurations, 4 cohorts/configuration (36 independent paired groups).

The test set targets 36 independent paired groups and nine held-out parameter configurations. This is interpolation within the previously tested parameter envelope, not unrestricted parameter generalization. Every family and every degradation of a cohort stays in the same split. No degradation version is an independent test unit. No test performance selects parameter settings.

The complete existing Phase 5.3C/5.4 boundary checks cover the 0.25 s integration step through the original maximal coupling setting. The expanded design does not exceed basal 1.1 or coupling 1.2. Any numerical bound violation, non-finite latent output, or incompatible observation timestamp excludes that group and is logged before classification.

## C. Prospective activity-matched pilot and test

The pilot uses only a separate design partition: 48 loci/cohort, 600 s burn-in, 1,800 s window, 0.25 s integration, 3 independent paired groups per candidate. All five families share `k0`, `koff`, `lambda_init`, lognormal locus multiplier SD 0.2, chromatin nuisance settings, and observation model. Only mechanism-specific couplings are scaled jointly; no joint distance-transcription target or classifier score is used to select a candidate.

Frozen pilot candidates:

| Candidate | Shared k0 (s^-1) | Shared koff (s^-1) | Shared lambda_init (s^-1) | Mechanism-coupling multiplier |
|---|---:|---:|---:|---:|
| AM1 | 0.00018 | 0.00056 | 0.057 | 0.05 |
| AM2 | 0.00018 | 0.00056 | 0.057 | 0.10 |
| AM3 | 0.00018 | 0.00056 | 0.057 | 0.20 |
| AM4 | 0.00030 | 0.00100 | 0.040 | 0.10 |
| AM5 | 0.00010 | 0.00056 | 0.040 | 0.10 |

Candidate eligibility is based only on pilot marginal activity: across-family range of mean frame-positive fraction <=0.03; range of mean detected-active-locus fraction <=0.15; each family mean frame-positive fraction in [0.002, 0.10] and active-locus fraction in [0.10, 0.80]. If multiple candidates qualify, select the one with the smallest sum of range/tolerance ratios; ties use the lower AM number. If none qualify, do not force five-family matching. Attempt the predeclared M1/M3 and M2b/M3 pairwise shared-parameter support with the same thresholds applied to each pair. Activity is matched only if candidate means meet criteria; empirical targets are not used as selection thresholds.

For any qualified design, generate 50 independent paired stochastic cohort groups at the selected common setting, split 30 train / 10 validation / 10 test by group. This estimates fixed-parameter matched-setting recoverability only; it is not parameter-generalization. The full five-family comparison is run only if all five satisfy criteria. Otherwise, only qualified pairwise designs run, with pair labels balanced and 50 groups per pair. Pilot groups never enter this test. Keep coupling nonzero and report its magnitude; if this makes matching fail, report failure.

## D. Conditions, features, inference and uncertainty

Expanded unmatched condition subset: high-information baseline; cadence 30/120/300 s; added relative-coordinate SD 50/100/200 nm/axis; additional spatial removal 20%/40%; reporter tau 30/120/180 s; and combined (30 s,100 nm,40%), (120 s,100 nm,40%), and (300 s,100 nm,40%). Each is paired within the same latent cohort. No interpolation. Tier 2/3 observable numeric features only.

Retain logistic regression, Random Forest and HistGradientBoosting with the existing prespecified candidate grids. Choose classifier/hyperparameters by validation macro-F1 only; all candidate scores are reported. Primary measures: balanced accuracy, macro-F1, per-class recall, confusion matrix, log loss, Brier score and calibration bins. Chance baselines are 0.20 five-class and 0.50 binary balanced accuracy.

Paired degradation differences use the same test group under each condition and the same selected-model policy within condition. Report group bootstrap and a hierarchical bootstrap that first samples held-out parameter configurations and then groups within sampled configuration. Paired modality comparisons are formed within the same held-out group. Report both condition-matched classifiers and high-information-trained transfer; transfer failure alone is not fundamental information loss.

Activity diagnostics: (i) activity-only, (ii) transcriptional features excluding direct positive-frame/active-locus/event-count/reporter mean and q90 summaries, (iii) spatial-only, (iv) joint, (v) joint-temporal. Also fit a training-only residualizer predicting each non-activity feature from positive-frame and active-locus fractions, then classify residualized features. Residualization does not guarantee removal of nonlinear/mediated activity information. Matched activity bins and pairwise common support are computed without classifier optimization; absent common support is reported as not estimable.

Pairwise priorities are M1/M3, M2b/M3 and M2a/M2b. Exact controls use 30 independently generated paired groups per exact limit; split 18/6/6, evaluate each comparison only within its own groups. Mathematical feature identity and finite-sample classifier accuracy are distinct outputs. Label-permutation control uses 100 groupwise training-label permutations; no test labels are used in model selection.

## Staging, exclusions and stopping

Stages: (1) source/test/integrity checks; (2) clean reproduction; (3) expanded numerical/grouped pilot; (4) activity-matching pilot; (5) freeze any qualified matched candidate using only its pilot; (6) expanded cohort generation; (7) grouped evaluation; (8) paired uncertainty, figures and final validation. Do not inspect final test outcomes before candidate and split freeze. Preserve all partial outputs in the Phase 5.4B directories. Stop a design for failed numerical bounds, output corruption, source hash change, split overlap, or memory exceeding the safe available limit. If the 2-hour practical benchmark budget is exceeded, finish the highest-priority independent-cohort and activity-matching subset and list unrun analyses.

## Hypotheses and interpretation rules

- Expanded synthetic high-information recovery may persist above chance; support requires the untouched test estimate and grouped uncertainty, not a single split point estimate.
- Matched marginal activity may reduce or preserve family recovery; a failed matching feasibility gate is inconclusive for activity-independent recovery.
- Joint-vs-modality effects are supported only by paired group/configuration intervals that exclude zero under the stated bootstrap; point-estimate changes alone are inconclusive.
- Exact generator limits are mathematically identical only where equations and shared random operators imply equality. Classification at chance is not proof of structural equivalence.
- Every finding is conditional on the five hypothetical generators, parameter distribution, observation operator and finite data design. No result identifies Sox2 biology.
