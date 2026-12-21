# Figure and table index

## Figures

The `figures/` directory contains exactly the nine accepted Phase 7D.1 500 dpi RGB PNGs. They are copied without numerical modification from the Phase 7D.1 package. The figure-generation script reads quantitative source tables from their canonical `results/` subdirectories; `results/figure_inputs/` retains the two illustrative Figure 1 inputs. Figure descriptions and caveats are documented below and in the Phase 7D.1 caption package outside this release.

| Release filename | Subject | Source class |
|---|---|---|
| `figures/main/Figure_1.png` | Chromatin encounter schematic | illustrative |
| `figures/main/Figure_2.png` | Hypothetical regulatory mechanisms | illustrative |
| `figures/main/Figure_3.png` | Reference event-interval detectability | empirical source-specific downsampling |
| `figures/main/Figure_4.png` | EP-MAP observation framework | conceptual |
| `figures/main/Figure_5.png` | Pairwise hypothetical mechanism recovery | synthetic benchmark |
| `figures/supplementary/Figure_S1.png` | Added coordinate-uncertainty sensitivity | computational perturbation of empirical coordinates |
| `figures/supplementary/Figure_S2.png` | Spatial missingness sensitivity | empirical plus hypothetical removals |
| `figures/supplementary/Figure_S3.png` | Modality ablation | synthetic benchmark |
| `figures/supplementary/Figure_S4.png` | Experimental values versus synthetic percentiles | cross-domain descriptive comparison, not calibration |

## Tables

`tables/main/` contains author manuscript Tables 1–2. `tables/supplementary/` contains Tables S1–S8 extracted from the two author-provided DOCX files. The original editable DOCX files are not included. `configs/manuscript_tables.json` is the table-generation input; `scripts/generate_tables.py` materialises the CSVs. Native Office Math has been rendered as LaTeX-like text; Table S4 is flagged for the author M3 notation discrepancy in `docs/model_definitions.md`.
