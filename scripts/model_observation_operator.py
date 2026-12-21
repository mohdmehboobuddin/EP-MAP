"""Common observation operator for simulated latent trajectories."""
import numpy as np
def observe(xyz_um, reporter_signal, cadence_s=30, phase_s=0, coordinate_sd_um=0., missing_mask=None, rng=None):
    xyz=np.asarray(xyz_um); sig=np.asarray(reporter_signal); idx=np.arange(int(phase_s/cadence_s),len(xyz),int(cadence_s))
    xs=xyz[idx].copy(); ss=sig[idx].copy()
    if coordinate_sd_um:
        if rng is None: raise ValueError('rng required for coordinate noise')
        xs+=rng.normal(0,coordinate_sd_um,xs.shape)
    spatial=np.isfinite(xs).all(axis=-1)
    if missing_mask is not None: spatial &= np.asarray(missing_mask,bool)[idx]
    distance=np.linalg.norm(xs,axis=-1); distance[~spatial]=np.nan
    return {'frame_indices':idx,'xyz_um':xs,'distance_um':distance,'reporter_signal':ss,'spatial_valid':spatial,'transcription_observed':np.isfinite(ss)}

def denominators(n_rows, transcription_valid, spatial_valid, reference_spatial_n=None):
    nsp=int(np.sum(spatial_valid)); return {'frame_rows':int(n_rows),'transcription_observations':int(np.sum(transcription_valid)),'valid_spatial_observations':nsp,'spatial_retention_vs_reference':nsp/reference_spatial_n if reference_spatial_n else None}
