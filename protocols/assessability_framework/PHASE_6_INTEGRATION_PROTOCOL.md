# EP-MAP Phase 6 integration protocol

## Scope and evidence rules

Phase 6 integrates already completed Phase 5.0–5.5 evidence. It performs bounded consistency checks, registry construction, deterministic derived summaries, and visualization; it does not acquire data, calibrate models, or execute a new mechanism benchmark. Empirical records, digital perturbations, and synthetic cohorts remain separate evidence classes. The analysis unit is the original study-specific trajectory, locus, cohort, or parameter configuration as declared by its source analysis. Frames, derived observation settings, bootstrap draws, and repeated Monte Carlo perturbations are not independent biological samples.

Use full-precision machine-readable inputs. Each registry row must identify its input file and, when available, row, condition, or comparison identifier. A quantity without a defensible estimate remains missing/undefined, never zero. Superseded findings remain listed with status and the corrected artifact.

## Mathematical framework

Let `m` be a hypothetical mechanism family and `theta` its generating parameters. Latent process `X ~ P(X | m, theta)` includes chromatin coordinates and regulatory/transcription dynamics. Observations are `Y = O_phi(X, U)`, where `U` denotes observation randomness and `phi = (Delta_t, phase, Sigma_coord, M, K_reporter, T, A)` describes sampling interval/phase, relative-coordinate error, missingness, reporter response, observation duration, and available modalities. The operator may be stochastic (coordinate error, missingness, event observation) or deterministic (subsampling a fixed path, unit conversion, summaries). Summaries are `S(Y)`; an inference rule is `f(Y)` or `f(S(Y))` trained only under its declared synthetic design.

Distinct mechanisms may induce equal distributions at exact parameter limits, or different latent distributions that become close after `O_phi`. These are separate from finite-sample classifier error. This framework therefore distinguishes: (A) exact structural overlap proven for specified model limits; (B) practical recovery in a tested synthetic parameter distribution; (C) empirical sensitivity of measured summaries to observation changes; and (D) applicability of synthetic observables to experimental marginals. No finite accuracy value establishes universal identifiability or its absence.

## Evidence vector (no composite score)

For each study/condition, retain a vector of separately typed quantities: frame-row retention `n_rows(phi)/n_rows(ref)`; transcription-call retention `n_call(phi)/n_call(ref)`; valid spatial retention `n_xyz(phi)/n_xyz(ref)`; source-defined reference-event interval detectability; conditional visibility delay among detected events; physical spatial errors (nm or nm^2); threshold discordance at the named threshold; summary changes with original unit; conditional synthetic balanced accuracy and pairwise recovery with independent cohort/configuration uncertainty; numerical-validity gate; empirical-applicability gate; and source-specific limitations. Every ratio carries its own denominator and observation definition. Unestimable metrics are null with a reason. Chance-normalized recovery may be reported only as `R=(BA-chance)/(1-chance)` with the chance baseline shown; it is not information, mechanism probability, or a universal identifiability measure.

## Applicability gates

Assess: (1) source integrity/provenance; (2) needed modality; (3) compatible definitions/units; (4) numerical validity for synthetic inference; (5) descriptive synthetic/experimental marginal compatibility; (6) empirical calibration; (7) independent validation/statistical support; (8) permitted claim scope. States are supported, unsupported, inconclusive, or unavailable. Marginal overlap is not joint compatibility. Because no family passed empirical calibration, this framework does not authorize experimental mechanism assignment.

## Integration and figure rules

Keep Alexander, Yang, Sabaté, and Tünnermann within-study summaries separate. Distance-magnitude ACF/MSD and vector-coordinate ACF/MSD are different estimands. Preserve study-specific cadence and event definitions. Integrate Phase 5.4's complete 36-cell combined grid separately from Phase 5.4B's expanded selected-condition results. The expanded Phase 5.4B BA 0.694 is principal; Phase 5.4 BA 0.867 is preliminary. Preserve the post hoc joint-minus-transcription-only configuration-hierarchical interval crossing zero. Do not extrapolate unmeasured grid cells or pool incompatible effect sizes.

## Bounded consistency audit and execution

Verify source hashes and manifest dimensions, the Yang temporal denominator arithmetic, Tünnermann's track-local and global frame spans, source-call event/censoring treatment, Sabaté final-deposit checksum/license caveat, ACF/MSD estimand labels, trajectory counts, and Phase 5.5 figure pair inventory. Resolve only from existing local data and source documents; unresolved items remain explicit. Record exact input hashes before and after. Generate registries, evidence summaries, and figures in a new Phase 6 output directory; do not edit prior-phase results.

Master reference seed is 41769 where inherited perturbation analyses used it; Phase 6's deterministic integration does not introduce new stochastic estimation.
