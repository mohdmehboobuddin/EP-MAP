# Phase 5.3 frozen mathematical protocol

Version: 1.0, frozen before model comparison
Master seed: 41769
Focal empirical source: data/raw/elife-41769-supp6-v1.csv, Cell_Line=Sox2-MS2_ESC
Training batches: Batch72, Batch73, Batch75, Batch78, Batch80
Held-out batches: Batch82, Batch86
Cadence: 30 s per original observation; simulation integration step 1 s
Burn-in: 600 s; observed simulation window 1800 s

## State and unit conventions

Relative position X(t) is a vector in micrometres. Corrected relative XYZ fields are in µm; distance is the Euclidean norm. These label-to-label vectors proxy enhancer-promoter geometry and are not molecular-contact measurements.

Promoter state Z(t) is OFF/ON. Initiation events are a point process conditional on ON. Simulated nascent transcript counts, reporter fluorescence, derived synthetic binary calls and experimental Pass_Filter are distinct. Experimental Active_Transcribing remains a locus/session flag.

Hub H(t) is binary, latent and phenomenological. Priming P(t) lies in [0,1]. Neither is assigned a named molecular complex or condensate.

## Shared chromatin process

Primary candidate: hierarchical multivariate OU process:
dX_l = -K(X_l - mu_l)dt + LdW.
K is diagonal with positive inverse-time entries. L has units µm/sqrt(s). Stationary process covariance solves KΣ+ΣK'=LL'. Use the exact discrete OU transition:
X(t+dt)=mu+A(X(t)-mu)+epsilon,
A=exp(-K dt), epsilon~N(0,Σ-AΣA').
Locus means mu_l are drawn from a training-fitted multivariate distribution. Axis covariance and within-locus stationary variance are estimated using training batches only. No reflecting boundary is imposed; the relative vector is unbounded and distance is norm(X).

Adequacy is judged by training and held-out distance quantiles, per-locus/batch variability, vector/distance autocorrelation and MSD at observed lags. A two-timescale OU extension is evaluated if one-timescale residuals show systematic autocorrelation misfit:
X_l=mu_l+U_fast+U_slow,
with independent OU components. Both components are shared across M0-M3.

## Promoter and transcription

A common two-state CTMC has OFF→ON hazard k_on(t) and ON→OFF hazard k_off. For rates held fixed over dt, use the exact two-state transition matrix: P(OFF→ON)=k_on/(k_on+k_off)*(1-exp(-(k_on+k_off)dt)); P(ON→OFF)=k_off/(k_on+k_off)*(1-exp(-(k_on+k_off)dt)). These are bounded in [0,1] and include multiple potential transitions within an interval. Initiations are Poisson(lambda_init*dt) conditional on the state at the beginning of the 1 s step; thus initiation timing is discretized at 1 s. Compare 1 s with 0.5 and 2 s using the exact CTMC transitions. A latent ON state is not equated with an initiation.

M0: k_on(t)=k0.
M1: k_on(t)=k0+kc C(r); C(r)=1/(1+exp((r-rc)/w)), r=||X||. For kc>=0 hazard is nonincreasing with distance; kc=0 equals M0 exactly.
M2a: H is a two-state CTMC with distance-independent q01 and q10; k_on=k0+kh H. kh=0 reduces promoter activation to M0.
M2b: H is a two-state CTMC with q01(r)=q0+qch C(r), q10 constant; k_on=k0+kh H. qch=0 removes distance dependence of hub entry; kh=0 removes hub effect on promoter and gives M0.
M3: dP/dt=kp C(r)(1-P)-P/taup, k_on=k0+km P. Exact within-step solution uses P_inf=kp*C/(kp*C+1/taup) and exponential relaxation; it preserves 0<=P<=1. km=0 reduces to M0. Short taup is not assumed equal to M1; the limiting effect is derived/tested.

## Reporter and observation operator

Phenomenological causal reporter kernel:
F(t)=b+A sum_i exp(-(t-ti)/tauR) 1(t>=ti)+eta(t),
where ti are true initiation times, A is normalized-signal units/event, tauR is seconds, eta is measurement noise. This is not a fitted gene-specific MS2 kinetic model. Literature supports convolution/kernel treatments, but the Sox2 construct-specific elongation and cassette-residence calibration is unavailable. tauR is varied separately from M3 taup.

The classifier is trained only on training batches by choosing a signal threshold to match the training Pass_Filter positive fraction; freeze it for held-out data. Synthetic calls are observed proxies, never latent ON states. Sampling selects exact 30 s timestamps. Observation perturbations include empirical missingness masks as sensitivity, uniform removal, hypothetical structured removal and added relative-coordinate noise. Noise levels are not interpreted as measured absolute localization precision.

## Calibration and validation

Grouped split is frozen by batch before fitting: Batch72,73,75,78,80 train; Batch82,86 held out. This is one deterministic split; two held-out technical batches are not confirmed biological replicates. Synthetic data are calibrated on training marginal targets: distance distribution, spatial ACF/MSD, locus active fraction, frame positive fraction, candidate burst-duration quantiles and inter-burst intervals. Held-out diagnostics include marginal and joint quantities (paired state-distance effect, active/inactive distance, event-aligned curve and signal-distance lag). Joint validation is not a mechanism-recovery benchmark.

Losses are scaled by training empirical SD/IQR or prespecified tolerances. Primary loss weights distance dynamics and promoter marginals equally by block; sensitivity varies relative block weights 0.5:1:2. Initializations and random streams derive from SHA-256 labels rooted at 41769. Retain parameter ensembles within 10% of best finite training loss when at least two meet the rule; otherwise report attempted starts and no stable ensemble.

Kinetic rates and response parameters start as broad hypothetical ranges in parameter_registry.csv, not measurements. OU moments, distance summaries and observation rates are calculated from training rows and separately from held-out rows. No fitted parameter is interpreted as a true biological value.

## Validation gates

1. Units/ranges, positive hazards, valid transition probabilities and bounded P.
2. Seed reproducibility; exact M1 kc=0, M2 kh=0 and M3 km=0 limiting checks.
3. CTMC occupancy agrees with k_on/(k_on+k_off) in a constant-rate test.
4. OU stationary mean/covariance and ACF agree with analytical targets.
5. Zero-degradation and missingness-preservation checks.
6. dt convergence at 0.5, 1 and 2 s on matched pilot conditions.
7. Empirical calibration adequacy is reported by observable and held-out batch; no global biological ranking or identifiability claim.

No full Phase 5.4 recovery benchmark, mechanistic model classification or large parameter sweep is included.
