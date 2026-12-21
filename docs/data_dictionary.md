# Data dictionary and study-specific scope

The complete source-level field definitions are in `results/empirical/column_dictionary.csv` and the selected-file provenance is in `data/dataset_provenance.csv`. These dictionaries reflect source records; field units and meaning must not be transferred across studies without checking the source publication and adapter.

| Study | Selected modality | Time basis | Analysis unit and limitation |
|---|---|---|---|
| Alexander et al. | corrected relative XYZ/3D distance, supplied transcription classification, reporter signal | nominal 30 s frames | locus/trajectory within imaging batches; candidate bursts reconstructed from calls |
| Yang et al. | enhancer/promoter fluorescent-label coordinates plus continuous reporter | file-specific 0.5 s or 5 s, verified from timestamps | trajectory; selected files do not supply binary transcription calls; replicate mapping may be unavailable |
| Sabaté et al. | quality-filtered spatial trajectories | 9 s high-frequency and 30 s standard records | paired track identifiers, not biological replicate identifiers; not enhancer-promoter pairs |
| Tünnermann et al. | processed transcription trajectories and calls | nominal 30 s | clone/trajectory; global frame span 0–747 implies 6.225 h at nominal cadence, unresolved against approximately five-hour description |

Repeated rows/frames within a trajectory are not independent biological replicates. A technical track ID is not assumed to identify an independent experiment. Source-specific missingness, boundary handling and event rules are documented in the corresponding protocols and results tables.
