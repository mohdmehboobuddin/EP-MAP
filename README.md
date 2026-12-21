# EP-MAP: A Biophysical Framework for Assessing Enhancer–Promoter Mechanisms

**Can live-cell imaging distinguish a brief enhancer–promoter encounter from a change in promoter activity that persists after separation?**

The Enhancer–Promoter Mechanistic Assessability Platform (EP-MAP) examines how much information about regulatory mechanisms survives experimental measurement. It combines secondary analyses of four published data sources with a benchmark in which the generating mechanism is known.

## Key findings

**Sampling changes which events remain visible.** At a sampling interval of 300 seconds, 36.42% of 95 reconstructed Alexander candidate intervals and 32.23% of 3,154 Tünnermann reference intervals remained detectable across sampling phases. These estimates describe the retention of observed intervals. Tünnermann at 240 seconds was not evaluated. [Figure 3](results/main_figures/Figure_3.png) · [Table S2](results/supplementary_tables/Table_S2.csv)

**Some mechanisms were easier to distinguish than others.** Across 36 held-out groups spanning nine parameter configurations, the classifier distinguished direct proximity from persistent priming more reliably than it distinguished a proximity-dependent hub from persistent priming.

| Synthetic comparison | Balanced accuracy | Hierarchical 95% interval | Chance |
|---|---:|---:|---:|
| All five mechanisms | 69.44% | 60.56–78.33% | 20% |
| Direct proximity vs persistent priming | 83.33% | 70.83–94.44% | 50% |
| Independent vs proximity-dependent hub | 90.28% | 81.94–97.22% | 50% |
| Proximity-dependent hub vs persistent priming | 51.39% | 40.28–61.11% | 50% |

The last interval includes chance. This leaves the distinction unresolved under the tested conditions. All nine empirical summaries in the applicability analysis fell outside their corresponding synthetic 5th–95th percentile ranges. No mechanism family passed empirical calibration, so these results cannot identify the mechanism operating at Sox2.

[Classification estimates](results/Table_S6_classification_intervals.csv) · [Figure 5](results/main_figures/Figure_5.png) · [Applicability analysis](results/Table_S8_applicability.csv)

## How EP-MAP works

![Figure 4. From latent biological processes through experimental observation to mechanistic inference](results/main_figures/Figure_4.png)

The empirical analyses examine sampling, added coordinate noise and missing observations within each study. The simulations compare distance-independent activation, direct proximity, two forms of hub regulation and persistent promoter priming. A separate observation model accounts for reporter persistence and measurement conditions.

[Methods](docs/methodology.md) · [Model equations](docs/model_definitions.md) · [Data sources](data/dataset_provenance.csv) · [Interpretation limits](docs/limitations.md)

## Repository guide

- [Main figures](results/main_figures/) and [supplementary figures](results/supplementary_figures/) contain nine 500 dpi RGB images.
- [Main tables](results/main_tables/) and [supplementary tables](results/supplementary_tables/) contain ten CSV tables.
- [Figure captions](docs/figure_captions.md) and the [output index](docs/figure_and_table_index.md) connect the analyses to the paper.
- [Scripts](scripts/) contain model implementations and reproduction utilities. [Configurations](configs/) record model parameters and table inputs.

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

[Reproduction guide](docs/reproducibility.md) · [Data provenance](data/README.md)

## Associated manuscript

*From chromatin encounters to transcriptional bursts: The biophysics of enhancer-promoter communication*

**Repository maintainer**  
Mohd Mehboob Uddin

[EP-MAP on GitHub](https://github.com/mohdmehboobuddin/EP-MAP) · [Citation metadata](CITATION.cff)

## Licence

The [MIT licence](LICENSE) covers original EP-MAP software and its software documentation. Figures, tables, research outputs, manuscript content and third-party materials are outside this grant. Source-specific terms and attribution requirements continue to apply.
