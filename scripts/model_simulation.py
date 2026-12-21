"""Common stochastic generative simulator for M0, M1, M2a, M2b and M3."""
import numpy as np
from hypothetical_models_chromatin import exact_ou_step
from hypothetical_models_promoter import promoter_step, initiate
from hypothetical_models_model_m1 import hazard as m1_hazard
from hypothetical_models_model_m2 import hub_step, hazard as m2_hazard, entry_hazard
from hypothetical_models_model_m3 import priming_step, hazard as m3_hazard
from hypothetical_models_reporter import update

def simulate(kind, mu, cov, tau_s, pars, seed, dt_s=1., burnin_s=600, window_s=1800, cadence_s=30, reporter_tau_s=60., chromatin_seed=None):
    rng=np.random.default_rng(seed); crng=np.random.default_rng(seed if chromatin_seed is None else chromatin_seed); n=len(mu); steps=int((burnin_s+window_s)/dt_s); sample_every=int(cadence_s/dt_s)
    if isinstance(tau_s,dict):
        tf=tau_s['tau_fast_s'];ts=tau_s['tau_slow_s'];wf=tau_s['weight_fast'];cf=np.asarray(tau_s['cov_fast_um2']);cs=np.asarray(tau_s['cov_slow_um2']);uf=crng.multivariate_normal(np.zeros(3),cf,size=n);us=crng.multivariate_normal(np.zeros(3),cs,size=n);x=mu+uf+us
    else: x=mu+crng.multivariate_normal(np.zeros(3),cov,size=n)
    promoter=np.zeros(n,dtype=np.int8); hub=np.zeros(n,dtype=np.int8); prime=np.zeros(n); reporter=np.zeros(n)
    frame_x=[]; frame_s=[]; frame_z=[]; frame_i=[]; frame_p=[]; frame_h=[]; accumulated=np.zeros(n,dtype=np.int32)
    for t in range(steps):
        if isinstance(tau_s,dict):
            uf=exact_ou_step(uf,np.zeros_like(uf),tf,cf,dt_s,crng);us=exact_ou_step(us,np.zeros_like(us),ts,cs,dt_s,crng);x=mu+uf+us
        else: x=exact_ou_step(x,mu,tau_s,cov,dt_s,crng)
        r=np.linalg.norm(x,axis=1)
        if kind=='M0': kon=np.full(n,pars['k0'])
        elif kind=='M1': kon=m1_hazard(pars['k0'],pars['kc'],r,pars['rc'],pars['w'])
        elif kind=='M2a':
            hub=hub_step(hub,np.full(n,pars['q_on']),pars['q_off'],dt_s,rng);kon=m2_hazard(pars['k0'],pars['kh'],hub)
        elif kind=='M2b':
            q=entry_hazard(pars['q_on'],pars['q_contact'],r,pars['rc'],pars['w']);hub=hub_step(hub,q,pars['q_off'],dt_s,rng);kon=m2_hazard(pars['k0'],pars['kh'],hub)
        elif kind=='M3':
            prime=priming_step(prime,r,pars['kp'],pars['taup'],dt_s,pars['rc'],pars['w']);kon=m3_hazard(pars['k0'],pars['km'],prime)
        else: raise ValueError(kind)
        ini=initiate(promoter,pars['lambda_init'],dt_s,rng)
        accumulated += ini
        reporter=update(reporter,ini,dt_s,reporter_tau_s,1.)
        promoter=promoter_step(promoter,kon,pars['koff'],dt_s,rng)
        if (t+1)%sample_every==0 and (t+1)*dt_s>burnin_s:
            frame_x.append(x.copy());frame_s.append(reporter.copy());frame_z.append(promoter.copy());frame_i.append(accumulated.copy());frame_p.append(prime.copy());frame_h.append(hub.copy());accumulated.fill(0)
    return {'xyz_um':np.asarray(frame_x),'signal':np.asarray(frame_s),'promoter_state':np.asarray(frame_z),'initiations':np.asarray(frame_i),'priming':np.asarray(frame_p),'hub':np.asarray(frame_h)}

def metrics(sim):
    x=sim['xyz_um']; d=np.linalg.norm(x,axis=2); s=sim['signal']; truth=sim['promoter_state'];
    pos=s>=np.quantile(s,.978685) # descriptive internally; calibration threshold replaced using empirical train fraction
    return {'distances':d,'signal':s,'latent_on_fraction':float(truth.mean()),'raw_signal':s}
