# Reproducibility

## Supported quick reproduction

From the repository root, use Python 3.11+ and run:

```powershell
python -m pip install -r requirements.txt
python scripts/quick_reproduce.py
python scripts/validate_release.py
python -m unittest discover -s tests -v
```

This regenerates ten manuscript tables from the bundled UTF-8 JSON extraction, checks the nine-figure inventory and recorded provenance-file hashes, and performs lightweight safeguards. Build products are written to the ignored `build/` directory.

## Reproducibility levels

- **Provenance:** source identifiers, URLs and recorded checksum metadata are available. Raw inputs are excluded, so the release cannot itself recompute every source-data hash.
- **Saved-output summaries:** table generation and lightweight output checks are supported.
- **Figures:** accepted PNGs are included. Quantitative input tables are supplied; figure source scripts are retained where included. Figure regeneration should be run only in an environment with declared dependencies and inputs.
- **End-to-end reanalysis:** not certified by the quick command. Raw data are excluded and broad simulations are not run by default.

The original project used a Windows virtual environment with NumPy 2.4.6, pandas 3.1.2, SciPy 1.17.1, Matplotlib 3.11.2, scikit-learn 1.9.1, statsmodels 0.15.0 and requests 2.34.2. `requirements.txt` states the minimum package set for analysis scripts; exact historical builds may vary by platform. Random seeds and frozen settings are retained in the protocols/configurations.
