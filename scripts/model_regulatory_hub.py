"""M2 latent shared regulatory hub variants; binary state is phenomenological."""
import numpy as np
from hypothetical_models_model_m1 import contact
def hub_step(hub,q01,q10,dt_s,rng):
    q01=np.maximum(q01,0);q10=max(float(q10),0);total=q01+q10;jump=-np.expm1(-total*dt_s)
    p=np.where(hub==0,np.divide(q01,total,out=np.zeros_like(q01,dtype=float),where=total>0)*jump,np.divide(q10,total,out=np.zeros_like(q01,dtype=float),where=total>0)*jump)
    return np.where(rng.random(len(hub))<p,1-hub,hub).astype(np.int8)
def hazard(k0,kh,hub): return k0+kh*np.asarray(hub)
def entry_hazard(q0,qc,distance_um,rc_um,width_um): return q0+qc*contact(distance_um,rc_um,width_um)
