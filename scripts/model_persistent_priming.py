"""M3 bounded persistent priming state."""
import numpy as np
from hypothetical_models_model_m1 import contact
def priming_step(p,distance_um,kp_s,tau_s,dt_s,rc_um,width_um):
    c=contact(distance_um,rc_um,width_um); a=kp_s*c+1/tau_s
    # Exact frozen-distance solution of dP/dt=kp*C-(kp*C+1/tau)*P; preserves [0,1].
    equilibrium=np.divide(kp_s*c,a,out=np.zeros_like(c,dtype=float),where=a>0)
    return np.clip(equilibrium+(np.asarray(p)-equilibrium)*np.exp(-a*dt_s),0,1)
def hazard(k0,km,p): return k0+km*np.asarray(p)
