# Phase 5.5 protocol addendum v1.2 — Yang 0.5-second dataset

**Frozen:** 2026-12-16 (Asia/Calcutta), before inspection of the newly authorized file's numerical outcomes.  
**Purpose:** predefine how `0p5s_170kb_None.csv` will contribute to the existing external observation-sensitivity analysis.

## Authorized addition and provenance gate

Add the version-specific Zenodo 20293143 CSV `0p5s_170kb_None.csv` to the Yang acquisition set. The user supplied expected publisher MD5 `eecc45efb8a48d155ffebb796b073e79`; confirm it against current Zenodo record metadata before accepting the file. The file is a distinct high-temporal-resolution condition, not a duplicate of the 5-second file and not an independent biological cohort solely because it has a different sampling cadence. Verify the record's exact byte size, license, source description, identifiers, timestamp fields, and observation duration before analysis.

## Frozen use

Treat the source's recorded timestamps and frame indices as authoritative after consistency checks. The nominal source cadence is 0.5 seconds, to be verified from file metadata and timestamp differences. Analyze the 0.5-second condition as its own source condition; do not pool it with the 5-second trajectories as if cadence were randomized within the same recording.

For temporal information-loss analysis, use compatible intervals provisionally defined as 0.5, 1, 2.5, 5, 10, 15, 30, 60, 120, and 300 seconds, restricted to intervals that align to the actual frame grid and are supported by the observed window. Evaluate every valid phase offset on the native 0.5-second grid. Do not interpolate unobserved distances or transcription calls. Report frame-row, transcription-record, and valid-spatial-observation denominators separately.

Compare within this source condition against its own undegraded observed baseline: valid spatial retention, transcription-record retention, active-track detection retention, source-defined candidate-event retention and visibility delay, and paired distance-transcription quantities only if actual synchronized spatial and transcription records are present. Use the 5-second Yang conditions as a cross-condition descriptive comparison, not a paired per-locus degradation experiment unless shared track identity and acquisition lineage are explicitly documented.

## Analysis safeguards

Use the source-defined call and event construction as the primary condition-specific analysis. Any harmonized event rule is secondary and separately labeled. Preserve source missingness and track boundaries. Bootstrap at the highest verified independent experimental unit; if only tracks/loci and technical imaging batches are identifiable, report locus-level uncertainty and batch sensitivity without calling tracks biological replicates. Keep the master seed at 41769 with a separate named stream for this file.

This addition does not change the pre-existing outcomes, the 250,000,000-byte acquisition cap, the priority of Yang and final-paper Sabaté data, or the rule to defer Tünnermann if the verified total would exceed the cap. No outcome-driven tuning is allowed.
