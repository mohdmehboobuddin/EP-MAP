"""Causal phenomenological exponential reporter response, not validated MS2 kinetics."""
import numpy as np
def update(signal,initiations,dt_s,tau_s,amplitude=1.):
    return np.asarray(signal)*np.exp(-dt_s/tau_s)+amplitude*np.asarray(initiations)
def training_threshold(signal, target_positive_fraction):
    x=np.asarray(signal,float); return float(np.quantile(x,1-target_positive_fraction)) if len(x) else 0.
def classify(signal,threshold): return np.asarray(signal)>=threshold
