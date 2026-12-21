# EP-MAP Phase 5.5 — Frozen external validation protocol

**Version:** 1.0, frozen before external numerical files are downloaded or examined.  
**Frozen:** 2026-12-16 (Asia/Calcutta).  
**Master seed:** 41769; all stochastic procedures use named independent streams derived from this seed.  
**Scope:** validate empirical observation-sensitivity patterns across heterogeneous experimental studies. This is not external validation of the synthetic mechanism classifier and does not assign biological mechanism labels.

## Authorization and scope resolution

The root `AGENTS.md` contains an older stage statement. The current explicit user authorization for Phase 5.5 supersedes that stale phase boundary for this task. All earlier phase data and outputs remain read-only. No Phase 6 work is authorized.

The external studies measure different biological systems and/or observables. Each is analyzed within study and condition. No pooled effect across incompatible studies will be calculated. Synthetic model labels are not used as external truth. The 2026 Yang manuscript is a bioRxiv preprint at acquisition time; conclusions will be reported with that publication status.

## Source eligibility and frozen acquisition budget

Acquisition cap: **250,000,000 bytes total** for the initial numerical files. Metadata and brief documentation are retrieved separately only where small and necessary; do not fetch archives, raw movies or the VEPI multi-gigabyte release assets. If actual files exceed the cap, do not proceed over budget: keep the highest priority paired Yang files, then the two Sabaté QC files, and defer Tünnermann with the reason recorded. Stop if an unexpected redirect or payload is an archive or raw microscopy material.

Frozen target files, subject to final metadata byte-size verification:

| Study | File | Planned use | Eligibility class | Selection rationale |
|---|---|---|---|---|
| Yang et al., Zenodo 20293143 | `5s_340kb_Ce_Cp_None.csv` | Baseline paired distance/MS2 trajectory | A | Main high-resolution paired reference |
| Yang et al. | `5s_340kb_Ce_Cp_IAA.csv` | RAD21-depletion paired condition | A | Perturbation sensitivity, separately stratified |
| Yang et al. | `5s_340kb_Ce_Cp_noE_None.csv` | Enhancer-deletion paired condition | A | Perturbation sensitivity, separately stratified |
| Yang et al. | `5s_170kb_None.csv` | Shorter genomic-distance paired condition | A | Genomic-distance sensitivity, separately stratified |
| Tünnermann et al., Zenodo 17572944 | `tracks.csv` | Source-defined transcription trajectory analysis | C | Processed MS2 intensity and spot-call tracks |
| Sabaté et al., Zenodo 15723942 v2 | `Adjacent_HighFreq_QC.csv` | 9-second spatial-only trajectories | B | QC high-frequency distance trajectories |
| Sabaté et al. | `Adjacent_QC.csv` | 30-second spatial-only trajectories | B | Matching QC condition at standard cadence |

The complete five-file Yang candidate set is estimated at 79.1 MB; the frozen four-file subset is estimated at 63.8 MB. Tünnermann `tracks.csv` is listed at 169.1 MB; the two Sabaté files are listed at 4.3 and 3.6 MB. Expected numerical total is about 240.8 MB; exact byte lengths will be checked before each transfer and cumulative observed bytes will never exceed 250,000,000. The omitted Yang `5s_85kb_None.csv` (listed 15.3 MB) would take the planned total above the cap and is excluded prospectively. The excluded 85-kb construct therefore cannot be used to infer a full distance-response series.

Authoritative metadata consulted before download:

- Yang preprint and Zenodo v1: `10.64898/2026.06.21.733446`, `10.5281/zenodo.20293143`; repository `https://github.com/henrik-dahl-pinholt/VEPI_Yang_et_al_2026`. CSV files contain enhancer/promoter coordinates (nm), Euclidean label distance (nm), intensity and corrected intensity (au), absolute time (s), absolute frame, identifier; 5-second movies are documented as 1 hour. CSV missing frames are explicitly represented as empty/NaN. The repository documents large release assets (~15 GB); do not run its asset downloader or large VEPI inference.
- Tünnermann et al., *Nature Genetics* paper DOI `10.1038/s41588-026-02676-x`; Zenodo `10.5281/zenodo.17572944`, CC BY 4.0. The selected record lists `tracks.csv` at 169.1 MB. Article methods document 30-second imaging, a 2-hour acquisition, and exclusion of the first hour from the burst-parameter analysis due to declining fluorescence. Repository fields include `unique_id`, `clone`, `frame`, corrected intensity, spot detection, and track x/y coordinates. Spot detections are source-filtered with isolated one-frame bursts removed.
- Sabaté et al., Zenodo v2 `10.5281/zenodo.15723942`, CC BY 4.0. The record describes quality-controlled distance time series, 9-second HighFreq acquisition (36 minutes) and 30-second acquisition (2 hours). Selected `Adjacent` files are spatial-only and are not enhancer-promoter/transcription measurements.

Selected source-specific records are not presumed to represent independent biological replicates. Replication hierarchy is read from source metadata and data fields after download. Missing biological-replicate identifiers will be recorded as unavailable; track IDs, clone IDs and imaging positions will not be substituted for biological replication.

## Dataset eligibility and exclusions

Eligibility rules are applied without inspecting numerical outcome values:

1. Source provenance, file identity, license and checksum metadata must be verified; the file must parse as a data table and match documentation.
2. A **paired spatial-transcriptional (A)** analysis requires a spatial distance/coordinates and a contemporaneous source-defined transcription observation linked to the same track and actual time/frame.
3. A **spatial-only (B)** analysis requires time-indexed distance or relative XYZ data with a stable trajectory identifier. No transcription association or synthetic call will be inferred.
4. A **transcription-only (C)** analysis requires a time-indexed reporter signal or source-supplied event/activity call. No distance effects will be inferred.
5. A **summary-only (D)** analysis may reproduce documented source summaries but cannot support frame-level downsampling/event visibility.
6. **Ineligible (E)** applies if only raw imaging, unverifiable HTML, incomplete preview, irrecoverable timing/IDs, or undocumented conversions are available.

Yang CSVs are provisionally A based on the publisher's documented paired fields. Their source-defined event classifier, biological replicate structure and complete timestamps must be verified before binary-event analyses. Until then, use corrected intensity continuously and label any thresholding as an exploratory threshold sensitivity. Tünnermann is C; `spotdetected` is the source call and no Alexander 3-negative-frame rule is imposed. Sabaté is B. These categories may be downgraded if actual schemas contradict documentation.

## Baselines, harmonization and outcomes

Each source retains its units, identifiers, timestamps, call definitions, and experimental conditions. Only analysis copies/in-memory objects may be transformed; originals in `data/raw/external/` remain byte-for-byte unchanged. Validate provided Euclidean distances against relative XYZ where available; if a dataset contains only scalar distance, do not reconstruct or perturb coordinates.

### Primary outcomes

- Within each dataset/condition/cadence, valid-observation retention after downsampling and separately after added removal.
- Spatial distance summaries, spatial ACF and MSD at supported physical lags with pair counts; no time compression over missing observations.
- For sources with source-supported binary activity calls: observed positive fraction, active-track fraction, source-defined reference interval detectability, visibility delay and independently redetected events under degradation.
- Paired within-track spatial/transcription contrasts and event-aligned distance summaries only where simultaneous spatial and source-defined transcription observations exist.
- Degradation change relative to each dataset/condition's own undegraded baseline, with study-stratified uncertainty.

Secondary outcomes: distance-threshold discordance at 25, 50, 100, 150 and 200 nm when distances support those units; signal distribution/autocorrelation; sensitivity to minimum trajectory coverage; exploratory threshold-defined calls for Yang only if an authoritative threshold is unavailable. Such thresholds are observation proxies, never molecular-contact truth.

### Temporal design

Preserve actual timestamps/frame numbers and trajectory boundaries. Use all possible phase offsets only when the cadence is an integer multiple of the original constant time grid and enough observations remain. Do not interpolate missing values.

- Yang 5-s files: primary sampling intervals 5, 10, 15, 30, 60, 120 and 300 seconds, retaining only compatible grid intervals; enumerate phase offsets modulo the downsampling factor. Baseline is the original 5-s observed trajectory, not biological ground truth.
- Sabaté 9-s QC: use compatible multiples of 9 seconds (9, 18, 27, 36, 54, 90, 180 and 270 s where valid); 30-second intervals are not exactly grid-compatible and will not be synthesized by interpolation. Sabaté 30-s QC: use 30, 60, 90, 120, 150 and 300 s.
- Tünnermann 30-s tracks: use 30, 60, 90, 120, 150, 180 and 300 s where timestamp support permits. This supports temporal-loss analysis only from 30 seconds upward. Respect the article's first-hour exclusion for reproducing its primary burst summaries; separately show full-record exploratory summaries if meaningful.

For event sensitivity report frame-row retention, valid observation retention, active-track detection retention, exact observed onset-frame retention, reference-interval detectability, visibility delay, and independent source-rule redetection separately. Do not refer to visibility delay as error from a latent biological onset. The phase-averaged exact-onset retention is a sampling arithmetic consequence, not independent biological evidence. Source-specific event rules remain primary; a harmonized sensitivity is secondary and visibly labeled.

### Spatial uncertainty and missingness

Only coordinate-bearing datasets receive added independent isotropic relative-coordinate Gaussian noise (0, 25, 50, 100 and 200 nm per axis) before Euclidean distance recomputation. Noise is additional synthetic measurement perturbation; it is not localization precision. If the data provide scalar distances without signed relative vectors, coordinate-noise tests are marked unsupported for that source.

Add 0%, 20%, 40% and 50% spatial removal where spatial observations exist, preserving all original missingness. Compare uniform removal and only those structured patterns that can be implemented without fabricating state: observation-window-end removal is permitted; activity-dependent removal requires source-defined calls; distance-dependent removal is a hypothetical stress test. Record the exact probability/weighting function. Report state-specific coverage and selected-cohort composition. Do not interpret hypothetical distance-dependent removal as actual experimental bias.

## Experimental units and uncertainty

Primary resampling unit is complete trajectory/locus/track, nested within documented imaging batch, cell/culture or biological replicate. Use paired resampling of the same track across reference and degraded settings. Where biological replicate IDs are documented and sufficiently numerous, use a hierarchical bootstrap (biological replicate then tracks); where only technical imaging batches are documented, show batch sensitivity separately and do not call it biological-replicate uncertainty. Events and repeated frames are never independent units. Monte Carlo noise-removal variability is reported separately from trajectory sampling uncertainty. Report event counts, unique tracks, valid observations and supported lag/offset counts for every estimate.

For small or absent replicate counts, report descriptive ranges and track-level clustered intervals with explicit limits. Do not claim population-level generalization or conduct a pooled meta-analysis across studies. Cross-study comparisons use study-specific contrasts from each study's own reference, with no pooled point estimate unless outcomes, estimands, units and experimental units are demonstrably compatible; current design assumes they are not.

## Cross-study and synthetic applicability rules

The cross-study evidence matrix will compare measurement modalities, frame cadence, duration, experimental system, construct/locus, treatment, activity/event rule, localization information, missingness, hierarchy and supported information-loss analysis. Classify findings as independently supported, system-dependent, unsupported, inconclusive or not testable.

Do not apply the Phase 5.4B classifier to assign mechanism labels. The synthetic-to-experimental audit is feature availability, distribution overlap and out-of-distribution description only. Synthetic settings remain uncalibrated. A numerical feature overlap does not prove biological model adequacy.

## Literature comparator review

Review Yang/VEPI and Tünnermann source methods and code documentation for contact inference, distance-resolution/noise assumptions, MS2 observation dynamics, event calling and inference uncertainty. Inspect repository source and metadata only; do not execute large VEPI workloads or download cached releases. Compare their inferential objectives and existing methods to EP-MAP's cross-study observation-sensitivity objective without claims of priority or novelty. Verify all references against the publisher, PubMed/PMC, Zenodo or author repository; note preprint/publication status.

## Statistical comparison and stopping

Within-study paired differences use locus/track-level bootstrap intervals (10,000 resamples where feasible, seed 41769); use batch/experiment hierarchy sensitivity where defensible. Monte Carlo perturbation uses at least 100 realizations at selected levels, chunked and not retained as trajectories; summarize its Monte Carlo error separately. The analysis emphasizes effect estimates and intervals, not significance-only decisions. Nonsignificance does not indicate equivalence.

Stop a dataset analysis if original identity/provenance fails, units/timestamps cannot be established, the source activity definition is unresolved (for binary-event outputs), aggregate download budget would exceed 250,000,000 bytes, or the task would require microscopy archives. Stop at Phase 5.5. No Phase 6 work.

## Software, outputs and reproducibility

Use the existing workspace `.venv` and installed scientific packages unless a necessary missing dependency is first documented; no GPU packages. Use chunked CSV reads for large tables and avoid keeping duplicate full dataframes in memory. Record package versions, exact commands, retrieval timestamp/method, URLs, versioned file names, license and checksums. Hash source files before and after analysis.

All new artifacts are under `protocols/external_validation/`, `data/raw/external/`, `data/processed/external/`, `results/external_validation/`, `figures/external_validation/`, `scripts/`, `logs/` and `reports/PHASE_5_5_FINAL_REPORT.md`. Machine-readable tables support every numerical claim. Figures are generated only for actually eligible data, PNG at 300 dpi and SVG. The runner must validate expected files, schemas, source hashes, study-specific eligibility and test status. A valid run is not the same as a successful reproduction of a published result.
