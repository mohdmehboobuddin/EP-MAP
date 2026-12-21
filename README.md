# EP-MAP

**Enhancer–Promoter Mechanistic Assessability Platform** is a reproducible computational framework for assessing how temporal sampling, spatial uncertainty, missing observations, reporter response and analysis choices affect observable evidence about enhancer–promoter communication.

**Associated manuscript:** *From chromatin encounters to transcriptional bursts: The biophysics of enhancer-promoter communication*  
**Repository:** https://github.com/mohdmehboobuddin/EP-MAP

The package brings together source-specific analyses of published recordings and a controlled synthetic benchmark. Its synthetic mechanism labels are hypothetical. No generator family passed the project’s empirical calibration gates, so synthetic recovery results do not identify the mechanism operating at Sox2 or validate the models biologically.

## Scope and evidence

EP-MAP distinguishes (1) empirical sensitivity of observables within each source study, (2) mechanism recovery under specified synthetic generating assumptions, and (3) applicability of those synthetic results to experimental observations. These are not interchangeable claims. Repeated frames, events, tracks, bootstrap replicates and derived observation conditions are not counted as independent biological samples.

The release includes the accepted nine 500 dpi RGB figure PNGs, ten author manuscript tables, curated numerical outputs, protocols, analysis scripts, source provenance records and quick checks. Raw datasets and author DOCX files are intentionally excluded. The project’s broad source analysis scripts are retained for inspection, but the lightweight reproduction command below checks saved outputs and regenerates the manuscript tables; it is not an end-to-end reconstruction from raw measurements.

## Quick start

Python 3.11 or later is recommended. From this directory:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts/quick_reproduce.py
python scripts/validate_release.py
python -m unittest discover -s scripts -p 'test_*.py' -v
python -m unittest discover -s tests -p 'test_*.py' -v
```

The quick reproduction script writes regenerated tables beneath the ignored `build/tables/` directory and verifies figure count, preserved missing values and locally recorded provenance hashes. It does not download data, rerun expensive simulations, or reproduce every analysis from source inputs.

## Repository map

- `src/epmap/` — reusable analysis modules arranged by workflow area.
- `scripts/` — phase-specific analysis entry points and reproducibility utilities.
- `configs/` — frozen benchmark settings, parameter registry, data registry and extracted author tables.
- `protocols/` — frozen empirical, numerical, synthetic and integration protocols.
- `data/` — provenance and checksum manifests only; no raw observations.
- `results/` — selected machine-readable accepted outputs, explicitly separated by topic.
- `tables/` — the two manuscript tables and eight supplementary tables supplied in the author documents.
- `figures/` — nine approved 500 dpi RGB PNG figures. The quantitative figure-generation script reads the accepted tables from their canonical `results/` subdirectories; `results/figure_inputs/` retains only the two illustrative Figure 1 inputs.
- `docs/` — methods, model definitions, provenance, limitations and reproduction guidance.

See `docs/figure_and_table_index.md` for source mappings and `docs/limitations.md` before interpreting any result.

## Data and provenance

The records in `data/dataset_provenance.csv` identify the public sources, selected filenames, sizes and recorded checksums. Raw files are not redistributed in this repository. Consult `data/README.md` for retrieval instructions and source-specific restrictions. The Sabaté final-record license and publisher checksum verification remain unresolved in the project record; Alexander redistribution terms were not assessed. Do not infer permission to redistribute raw third-party data from their public availability.

## Scientific cautions

- Reported enhancer–promoter fluorescent-label separation is not molecular contact distance.
- The Alexander event intervals are reconstructed candidates, not confirmed molecular initiation times.
- Tünnermann frame indices span 0–747; multiplying the global span by nominal 30 s gives 6.225 h, which conflicts with a nominal approximately five-hour description. Timestamps have not been rescaled.
- Supplementary Table S4 writes the general M3 activation contribution as `k_p* P(t)`. The implementation names this activation coefficient `k_m`; `k_p` separately controls priming-state formation. Equation S18 uses `k_h P(t)` for a matched-strength analytical special case (`k_p* = k_h`, or `k_m = k_h` under the implementation mapping). This rate matching does not make the complete stochastic mechanisms equivalent; see `docs/model_definitions.md`.
- The expanded synthetic five-family benchmark balanced accuracy is 0.694444; the earlier 0.866667 value is preliminary. Neither is empirical mechanism accuracy.
- Activity matching did not succeed; activity-related information remains a confound, and a joint-modality benefit is uncertain.

## Reuse and citation

No project software license or publication DOI has been assigned. Source components retain their original attribution and terms where known. The absence of a top-level license is intentional pending author approval and third-party rights review. `CITATION.cff` identifies the repository and maintainer without asserting publication or DOI status.
