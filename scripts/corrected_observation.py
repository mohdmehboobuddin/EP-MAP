"""Explicit labels for synthetic latent, reference-observed and missingness-conditioned data."""
from __future__ import annotations
import numpy as np
def reference_observation(latent_xyz, reporter, cadence_frames=1, phase=0, noise_cov=None, rng=None, missing_mask=None, threshold=None):
    """Arrays entering here are already at the requested frame cadence; no interpolation occurs."""
    x=np.asarray(latent_xyz,float);f=np.asarray(reporter,float)
    idx=np.arange(int(phase),len(x),int(cadence_frames)); latent=x[idx].copy(); observed=latent.copy()
    if noise_cov is not None and np.any(np.asarray(noise_cov)):
        if rng is None:raise ValueError('rng is required for nonzero measurement-noise covariance')
        observed+=rng.multivariate_normal(np.zeros(3),noise_cov,size=observed.shape[:2])
    spatial=np.isfinite(observed).all(axis=2)
    if missing_mask is not None: spatial &= np.asarray(missing_mask,bool)[idx]
    distance=np.linalg.norm(observed,axis=2);distance[~spatial]=np.nan
    calls=None if threshold is None else f[idx]>=threshold
    return {'latent_coordinates':latent,'reference_observed_coordinates':observed,'additional_degraded_coordinates':None,'distance_um':distance,'spatial_valid':spatial,'reporter_fluorescence':f[idx].copy(),'derived_transcription_calls':calls,'sampled_row_count':len(idx),'valid_spatial_count':int(spatial.sum()),'valid_transcription_count':int(np.isfinite(f[idx]).sum())}

def resample_empirical_mask(mask_matrix,n_loci,rng):
    mask=np.asarray(mask_matrix,bool)
    if mask.ndim!=2:raise ValueError('mask matrix must be frame by locus')
    chosen=rng.integers(0,mask.shape[1],size=n_loci)
    return mask[:,chosen]
