# Figure and table index

## Figures

The `results/main_figures/` and `results/supplementary_figures/` directories contain exactly the nine accepted Phase 7D.1 500 dpi RGB PNGs. They are copied without numerical modification from the Phase 7D.1 package. The figure-generation script reads quantitative source tables from their canonical `results/` subdirectories; `results/figure_inputs/` retains the two illustrative Figure 1 inputs. Figure descriptions and caveats are documented below and in the [figure captions](figure_captions.md).

| Release filename | Subject | Source class |
|---|---|---|
| `results/main_figures/Figure_1.png` | Chromatin encounter schematic | illustrative |
| `results/main_figures/Figure_2.png` | Hypothetical regulatory mechanisms | illustrative |
| `results/main_figures/Figure_3.png` | Reference event-interval detectability | empirical source-specific downsampling |
| `results/main_figures/Figure_4.png` | EP-MAP observation framework | conceptual |
| `results/main_figures/Figure_5.png` | Pairwise hypothetical mechanism recovery | synthetic benchmark |
| `results/supplementary_figures/Figure_S1.png` | Added coordinate-uncertainty sensitivity | computational perturbation of empirical coordinates |
| `results/supplementary_figures/Figure_S2.png` | Spatial missingness sensitivity | empirical plus hypothetical removals |
| `results/supplementary_figures/Figure_S3.png` | Modality ablation | synthetic benchmark |
| `results/supplementary_figures/Figure_S4.png` | Experimental values versus synthetic percentiles | cross-domain descriptive comparison, not calibration |

## Tables

`results/main_tables/` contains author manuscript Tables 1–2. `results/supplementary_tables/` contains Tables S1–S8 extracted from the two author-provided DOCX files. The original editable DOCX files are not included. `configs/manuscript_tables.json` is the table-generation input; `scripts/generate_tables.py` materialises the CSVs. Native Office Math has been rendered as LaTeX-like text; Table S4 uses the M3 coefficient mapping explained in `docs/model_definitions.md`.

