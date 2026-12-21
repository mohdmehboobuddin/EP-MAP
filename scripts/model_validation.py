"""Analytical limiting cases and simulation calibration diagnostics."""
import numpy as np
from hypothetical_models_promoter import promoter_step
from hypothetical_models_model_m1 import hazard
def occupancy(kon,koff): return kon/(kon+koff) if kon+koff else 0.
def validation_summary(empirical, simulated):
    return {'distance_quantile_abs_errors_um':{k:abs(simulated.get('distance_quantiles_um',{}).get(k,np.nan)-v) for k,v in empirical.get('distance_quantiles_um',{}).items()},'active_fraction_abs_error':abs(simulated.get('active_locus_fraction',np.nan)-empirical.get('active_locus_fraction',np.nan)),'frame_positive_abs_error':abs(simulated.get('frame_positive_fraction',np.nan)-empirical.get('frame_positive_fraction',np.nan))}
def test_limits():
    r=np.array([.1,.4,.8]); assert np.all(np.diff(hazard(.01,.1,r,.3,.05))<0)
    assert np.allclose(hazard(.01,0,r,.3,.05),.01)
    assert abs(occupancy(.2,.3)-.4)<1e-12
