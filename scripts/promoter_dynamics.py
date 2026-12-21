"""Promoter CTMC transitions and stochastic initiation process."""
import numpy as np

def transition_mask(state, hazard, dt_s, rng):
    hazard=np.maximum(0,np.asarray(hazard,float))
    p=-np.expm1(-hazard*dt_s)
    if np.any((p<0)|(p>1)): raise ValueError('invalid CTMC transition probability')
    return np.where(state==0, rng.random(len(state))<p, state.astype(bool)).astype(np.int8)

def promoter_step(state, k_on, k_off, dt_s, rng):
    state=np.asarray(state,np.int8); kon=np.maximum(0,np.asarray(k_on,float)); koff=np.maximum(0,np.asarray(k_off,float))
    total=kon+koff; jump=-np.expm1(-total*dt_s)
    enter=np.divide(kon,total,out=np.zeros_like(total),where=total>0)*jump
    leave=np.divide(koff,total,out=np.zeros_like(total),where=total>0)*jump
    u=rng.random(len(state)); return np.where((state==0)&(u<enter),1,np.where((state==1)&(u<leave),0,state)).astype(np.int8)

def initiate(state, rate, dt_s, rng):
    return rng.poisson(np.maximum(0,np.asarray(rate,float))*dt_s*state)
