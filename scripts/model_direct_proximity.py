"""M1 smooth direct proximity-associated activation."""
import numpy as np
def contact(distance_um, rc_um, width_um):
    z=np.clip((np.asarray(distance_um)-rc_um)/width_um,-60,60); return 1/(1+np.exp(z))
def hazard(k0,kc,distance_um,rc_um,width_um): return k0+kc*contact(distance_um,rc_um,width_um)
def strict_contact(distance_um,rc_um):
    """Step-gated mathematical limit as width tends to zero; equality is assigned 1/2."""
    r=np.asarray(distance_um,float);return np.where(r<rc_um,1.,np.where(r>rc_um,0.,.5))
def strict_hazard(k0,kc,distance_um,rc_um): return k0+kc*strict_contact(distance_um,rc_um)
