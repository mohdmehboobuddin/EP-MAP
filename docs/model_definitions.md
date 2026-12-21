# Model definitions and notation audit

This document separates the author-facing summary in Supplementary Table S4 from the implemented stochastic generators. All model families are hypothetical benchmark mechanisms, not empirically calibrated biological models.

Let `r(t)` be fluorescent-label separation, `C(r)=1/[1+exp((r-r_c)/w)]` an effective smooth proximity function, and `k_on(t)` the promoter activation hazard. Hazards have units s⁻¹; `C`, promoter state, hub state and priming state are dimensionless.

| Variant | Implemented activation hazard | Additional state |
|---|---|---|
| M0 | `k_on(t)=k0` | none |
| M1 | `k_on(t)=k0+kc C(r(t))` | none |
| M2a | `k_on(t)=k0+kh H(t)` | distance-independent two-state hub |
| M2b | `k_on(t)=k0+kh H(t)` | hub entry can depend on proximity |
| M3 | `k_on(t)=k0+km P(t)` | `dP/dt=kp C(r(t))(1-P)-P/taup`, `0<=P<=1` |

The shared promoter switches OFF→ON under `k_on(t)` and ON→OFF under `k_off`; transcription initiation is generated during ON intervals. Reporter fluorescence is a separate phenomenological observation response. This distinction prevents promoter memory from being conflated with reporter persistence.

## M3 notation mapping and matched-strength case

Supplementary Table S4 gives the general M3 activation rate as `lambda_M3(t)=k0+kp* P(t)`. In the implementation, `scripts/model_persistent_priming.py` defines `hazard(k0, km, p) = k0 + km*p`, and `scripts/model_simulation.py` passes `pars['km']` to that function. The parameter registry separates `kp` (priming input rate, s⁻¹) from `km` (priming-associated activation coefficient, s⁻¹). Thus the notation-to-code mapping is `kp*` (author-table activation coefficient) ↔ `km` (implementation name), while `kp` remains the priming-state formation rate. The original Table S4 wording is retained unchanged.

Supplementary Equation S18 writes the M3 rate as `lambda_M3(t)=k0+kh P(t)` specifically “where the regulatory strengths have been matched.” This is the analytical special case `kp*=kh`; under the implementation mapping it corresponds to `km=kh`. It does not redefine the general M3 coefficient and does not mean `kp=kh`. This coefficient matching is a condition for comparing the conditional mean activation drives. It does not establish equality of the complete stochastic mechanisms or observable distributions. The supplementary-information source and the implementation have therefore been reconciled as general notation versus matched-strength special case; no simulation code or accepted result is changed.

## Exact overlap and limits

The benchmark protocol defines exact limiting overlaps: M1 with `kc=0`, M2a with `kh=0`, M2b with proximity-dependent hub-entry coupling zero (reducing hub dynamics to M2a), and M3 with `kp=0` or `km=0` (activation reduces to basal M0, subject to the same initial-state and shared-noise conventions). These are model-specific mathematical limits, not evidence of equivalence among nonzero-coupling biological processes.

The short-memory M3-to-M1 approximation is conditional. When priming relaxes rapidly relative to changes in `C(r)`, a quasi-steady approximation gives `P≈kp taup C(r)` when `kp taup C` is small, so the additional M3 hazard is approximately `km kp taup C(r)`. Matching this coefficient to `kc` gives a mean-hazard approximation under matched basal rates and compatible initial conditions. It does not establish equality of complete stochastic observable distributions.

The project has not established empirical parameter calibration for any family. Effective fluorescent separation is not a measured molecular contact radius.
