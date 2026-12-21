# Reproduction guide

## Reproduction

This compact edition includes the core model code and selected numerical results. The full archive retains the empirical workflows, classifier training, protocols and historical diagnostics.

The following commands use Python 3.11 or later in a dedicated environment.

```sh
python -m pip install -r requirements.txt
python scripts/quick_reproduce.py
python scripts/validate_release.py
python -m unittest discover -s tests -v
python scripts/generate_figures.py
```

The table generator exports the frozen manuscript values. The plotting script uses saved results and writes to `build/`. Arial and the original plotting environment are needed for matching typography. These commands omit raw-data processing and full stochastic benchmark runs.

[Project overview](../README.md) · [Data provenance](../data/README.md)

The quick check counts approved images, checks the format of external checksum records and regenerates ten tables from `configs/manuscript_tables.json`. Source files are external. The recorded checksums cannot establish local data integrity without those files.

Regenerated tables appear in `build/tables/`. Git can normalise CRLF to LF, so CSV comparisons should also consider parsed values. The approved PNGs remain in `results/`. Plotting creates additional formats in the ignored build folder. Font substitution can change layout. The layout diagnostics are in `build/validation/text_bbox_audit.csv`.
