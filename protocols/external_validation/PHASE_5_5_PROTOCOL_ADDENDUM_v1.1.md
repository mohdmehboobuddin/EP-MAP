# Phase 5.5 protocol addendum v1.1 — Sabaté source-of-record correction

Date: 2026-12-16 (Asia/Calcutta). This addendum is issued before any external numerical files were locally acquired or inspected. It does not change outcomes, estimands, or analysis rules in protocol v1.0.

## Source correction

Protocol v1.0 provisionally selected Sabaté et al. Zenodo record `10.5281/zenodo.15723942` (preprint-era v2). The final *Nature Genetics* article identifies `10.5281/zenodo.16949930` as the source for its raw and quality-filtered distance time series and analysis code. The final-paper-linked record is therefore the preferred source. The older record remains a comparator only if the final deposit lacks eligible processed trajectories or cannot be retrieved. Do not treat record identifiers as proof that file contents are identical.

The final-paper source identifies raw and quality-filtered time series. Select only processed, quality-filtered numerical CSV files matching the 9-second and/or 30-second acquisition cohorts, after checking exact record metadata, filenames, byte sizes, license and checksums. Exclude raw images and unrelated archive files. Because the final deposit’s exact file names and sizes were not accessible during this audit, Sabaté file selection and budget inclusion remain pending. The 7.9 MB estimate from record 15723942 must not be transferred to record 16949930.

## Budget consequence

The provisional 240.8 MB plan in v1.0 used the older Sabaté file estimates and was not a verified byte total. Before any downloads, retrieve official Zenodo API metadata for records `20293143`, `17572944` and `16949930`, sum the exact sizes of only the selected numerical files, and stay at or below 250,000,000 bytes. If the sum exceeds the cap, retain the Yang paired baseline/priority conditions first, then the final-paper quality-filtered Sabaté trajectories; defer Tünnermann if necessary. Do not silently substitute the older Sabaté files to fit the cap.

## Confirmed scope implications

Sabaté remains spatial-only: the final paper describes time series of distances between TAD anchors, not enhancer-promoter distance paired with transcription. Its data may support spatial dynamics and temporal-sampling sensitivity, but cannot validate distance-transcription associations. The final article states 9-second acquisition for 36 minutes and 30-second acquisition for 2 hours; verify the selected file-level cohort and treatment metadata before analysis.

All other v1.0 eligibility, denominator, resampling, missingness, interpretation, and stopping rules remain frozen.
