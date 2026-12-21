# Methodology overview

EP-MAP uses two evidence tracks. The empirical track applies source-specific resampling, downsampling, coordinate perturbation and missingness sensitivity to published recordings while retaining the source study as the unit of interpretation. The synthetic track simulates five hypothetical promoter-regulation families with shared chromatin and reporter nuisance settings and assesses dataset-level recoverability under specified observation conditions.

Empirical inputs include Alexander et al. (paired spatial/transcription observations), Yang et al. (paired fluorescent-label coordinates and continuous reporter signal, without supplied binary calls in selected CSVs), Sabaté et al. (spatial-only selected trajectories), and Tünnermann et al. (transcription-only trajectories). Definitions and actual supported quantities remain source-specific. The studies are not pooled into one cohort.

Temporal degradation uses observed timestamps and phase offsets where available. Event retention is defined against reconstructed observed reference intervals; it is not retention of latent biological initiation. Spatial coordinate perturbations are additional computational noise and do not estimate absolute localization precision. Missingness perturbations preserve source masks; distance-dependent removal is a hypothetical sensitivity model, not evidence of actual selection bias.

Synthetic benchmark classification uses whole simulated cohorts as samples, grouped partitions, training-only preprocessing and held-out configurations. The reported performance is conditional on the generating families, parameter regimes, observation operators, feature construction and classifier. It is not a probability that a mechanism is true.

For exact parameter choices and execution details, consult the frozen protocols in `protocols/` and machine-readable settings in `configs/`.
