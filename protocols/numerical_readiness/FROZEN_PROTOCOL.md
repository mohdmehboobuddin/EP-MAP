# Phase 5.3C frozen numerical-readiness protocol

Protocol version 1.0. Frozen before new Phase 5.3C comparisons. Master seed 41769. The two tracks are (A) empirical observation sensitivity, using the source experimental cohort and explicitly matched synthetic observation procedures, and (B) controlled recovery-ready hypothetical generators. Phase 5.3C does not train or evaluate a classifier and does not start Phase 5.4.

## Data, scope, and integrity

- Read only `data/raw/elife-41769-supp6-v1.csv`, focal `Sox2-MS2_ESC`; do not modify the source. Record its hash before and after.
- Use the five Phase 5.3B training batches for empirical spatial targets. Batch82/86 remain previously consulted development data, not a final test set.
- Do not weaken the Phase 5.3B marginal adequacy gates. A failed gate remains failed; a hypothetical generator is not an empirically calibrated Sox2 model.
- Do not use a classifier or classification accuracy to choose any parameter regime.
- Keep all synthetic outputs explicitly labeled and keep all Phase 5.0–5.3B files unchanged.

## Spatial estimator diagnosis and one bounded refinement

Use 30 s sampled trajectories with the same per-locus centering, pair selection, ACF normalization, MSD, window length and missingness mask for observed and synthetic coordinates. Compare:

1. Analytic population ACF to finite-window Monte Carlo ACF for known OU parameters.
2. Complete synthetic tracks to synthetic tracks masked by the observed 251-locus training mask.
3. Single OU, two-timescale OU and slow OU plus iid observation-noise nuisance settings.
4. Stationary initialization and empirical fitted locus/batch means separately from within-locus innovations.

The sole spatial refinement is a bounded finite-window expectation fit, with common Gaussian innovations and the fixed empirical training mask. Only two-timescale weight (0–0.5), fast time (0.25–10 s) and slow time (30–500 s) may vary. Objective: equally weighted squared residual blocks for finite-window ACF and MSD, each standardized by the Phase 5.3B ACF/MSD tolerances. Maximum 40 optimizer evaluations. The refined vector is evaluated on an independent seed stream. It is a finite-window estimator correction, not a newly inferred biological parameter set. If the finite-window fit remains inadequate, stop refinement and retain spatial models as hypothetical.

## Coupled convergence and initiation

- Generate one exact stationary Gaussian OU reference path per replicate at 0.25 s with a common spatial nuisance setting, then downsample the same path at 0.25, 0.5, 1 and 2 s. All times align with 30 s observations.
- Use shared Poisson candidate-event times and shared uniforms for promoter and hub transitions across all four resolutions and all five regulatory families. Use shared initiation candidate-event times across resolutions/families; accept an initiation only when the promoter is ON at that event time. This is common-random-number coupling, not merely reuse of a seed.
- Hazards are piecewise constant over each resolution interval (contact input held at its left sample); the promoter and hub transitions are simulated by exact thinning from a common dominating Poisson process. M3 priming is integrated exactly for constant contact input within the interval. State this operator approximation explicitly.
- Primary numerical cohort: 24 loci, 600 s burn-in, 1,800 s scored observation window, 30 s reporter observations, 40 paired replicate cohorts. All five variants use the same spatial and reporter nuisance settings within a replicate. Any reduction is recorded as a deviation and weakens the readiness decision.
- Promoter-ON initiation is event-driven: generate homogeneous Poisson initiation candidates at `lambda_init`; retain only events occurring during actual ON intervals. Reporter signal is updated at initiation event times and sampled causally.
- Reuse the Phase 5.3B tolerances without weakening: promoter occupancy ±0.03; initiation rate relative deviation 10%; close-encounter occupancy ±0.03 and median duration ±1 s; hub occupancy ±0.03 and duration ±1 s; priming mean ±0.03; reporter q50 and q90 relative deviation 10%; active-locus fraction ±0.03; burst median ±30 s; paired distance effect ±20 nm. Initiation/reporter tolerances are relative to the paired 0.25 s reference. Classify each comparison as within tolerance only when the entire paired 95% Monte Carlo CI is within tolerance; outside only when the entire CI exceeds the tolerance; otherwise inconclusive.

## Numerical tests

For constant promoter hazards, expected long-run ON fraction is `kon/(kon+koff)` and expected initiation intensity is `lambda_init*kon/(kon+koff)`. Test event-driven simulation against these values with independent cohorts. Test zero initiation, short ON intervals, rapid switching and observation-boundary events. Test exact equivalences under shared event streams: M1 `kc=0` with M0; M2a `kh=0` with M0; M2b `q_contact=0` with M2a; M3 `kp=0` or `km=0` with M0. These equivalences apply only under identical base parameters and shared nuisance paths/streams.

For M3 under constant `C`, the steady priming state is `P*=kp*tau_p*C/(1+kp*tau_p*C)`. Only when `kp*tau_p*C << 1` and priming relaxes rapidly relative to changes in `C` does `k_on≈k0+(km*kp*tau_p)C`, corresponding to the M1 mapping `kc=km*kp*tau_p`; this is an asymptotic mapping, not an exact finite-timescale identity.

## Frozen benchmark registry categories

- Regime A: hypothetical strong, nonzero mechanism-specific couplings; common base promoter, spatial process, reporter kernel, threshold, missingness and observation operator. Settings are chosen from equations and documented ranges, not from a classifier.
- Regime B: Phase 5.3B selected diagnostic vectors copied into the registry with their original gate outcomes. They are empirically motivated, not empirically calibrated.
- Regime C: exact limits plus a predeclared weakening ladder. Exact limits are tested analytically and with common event streams. No assertion of equivalence is made beyond derived limits.

## Reporting and stopping

Separate paired numerical integration differences from Monte Carlo uncertainty using replicate-level paired changes. Report every metric with mean difference, paired standard error/95% interval, tolerance and status. Preserve sub-cadence fast spatial times as hypothetical nuisance settings. Report all figures in PNG 300 dpi and SVG. Do not expand parameter searches to chase calibration, do not select regimes by classifier performance, and stop before Phase 5.4.
