# Phase 5.5 protocol addendum v1.3 — Local acquisition and implementation corrections

**Recorded:** 2026-12-16, after the user's manual local acquisition. This addendum is a transparent post-acquisition implementation record; it does not retroactively claim that the new local datasets were numerically unseen when the corrections were made.

## Acquisition and eligibility update

The eight authorized files were present under the study-specific `data/raw/external/` subdirectories. The previous runner used `RAW.iterdir()` and therefore examined only top-level entries; it reported zero files despite the nested CSVs. The corrected runner uses `Path.rglob("*.csv")`, then restricts accepted files to the expected study subdirectories and filenames, ignoring partial and unrelated artifacts. Sabaté CSVs are semicolon-delimited and are parsed accordingly.

The files are analyzed separately: Yang's coordinate and continuous MS2 fields support paired spatial-signal summaries but do not supply source binary transcription calls; Sabaté contains spatial-only TAD-anchor measurements; Tünnermann contains source transcription calls but no spatial measurements. No study pooling or experimental mechanism labels are used.

## Analysis implementation corrections

- In timestamp summaries, time and frame vectors are masked together so missing entries do not misalign them.
- Exact lag matching keeps real frame indices; missing observations are not compressed. Two-observation trajectories can contribute at a supported lag of two frames.
- Downsampling outputs distinguish frame-row, valid spatial, valid transcription-signal, and jointly observed distance-signal retention. Denominators are the respective valid source observations.
- Phase-level paired distance changes are summarized over eligible complete tracks, with deterministic phase variation kept separate from trajectory bootstrap uncertainty.
- An analysis-only `_distance_nm` field is explicitly labeled as derived in the column dictionary.

These corrections preserve the frozen estimands and source files. They do not add threshold-derived binary calls to Yang.

The final transcription-only pass also records source-call onset-to-onset intervals, clone-stratified burst-count dispersion, and corrected-signal autocorrelation at exact native frame lags after the frozen first-120-frame exclusion. These additional summaries are descriptive and do not change the event or replicate definitions.
