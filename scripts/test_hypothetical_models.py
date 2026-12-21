"""Focused invariants for Phase 5.3 stochastic models and operators."""
import sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from hypothetical_models_model_m1 import contact,hazard,strict_contact
from hypothetical_models_model_m2 import hub_step,hazard as hub_hazard,entry_hazard
from hypothetical_models_model_m3 import priming_step,hazard as prime_hazard
from hypothetical_models_promoter import promoter_step,initiate
from hypothetical_models_observation import observe,denominators
from hypothetical_models_chromatin import exact_ou_step
from hypothetical_models_validation import occupancy,test_limits
from hypothetical_models_models import simulate

class TestPhase53(unittest.TestCase):
 def test_contact_monotone_and_m0_limit(self):
  r=np.linspace(0,1,30);self.assertTrue(np.all(np.diff(contact(r,.3,.04))<0));self.assertTrue(np.all(hazard(.01,0,r,.3,.04)==.01))
 def test_strict_contact_limit(self):
  r=np.array([.2,.3,.4]);self.assertTrue(np.allclose(strict_contact(r,.3),[1.,.5,0.]));self.assertTrue(np.allclose(contact(r,.3,1e-5),strict_contact(r,.3),atol=1e-8))
 def test_hazard_bound_and_occupancy(self):
  self.assertAlmostEqual(occupancy(.2,.3),.4);s=np.zeros(10000,dtype=np.int8);z=promoter_step(s,np.full(len(s),.5),.2,100.,np.random.default_rng(4));self.assertTrue(np.all((z==0)|(z==1)))
 def test_priming_bounded_and_limit(self):
  p=priming_step(np.zeros(20),np.linspace(0,1,20),.1,120,1,.3,.1);self.assertTrue(np.all((p>=0)&(p<=1)));self.assertTrue(np.all(priming_step(p,np.ones(20),0,120,1,.3,.1)<=p+1e-12))
 def test_short_memory_priming_mapping(self):
  kp=1e-4;tau=1.;r=.25;rc=.3;w=.05;c=contact(np.array([r]),rc,w)[0]
  p=priming_step(np.array([0.]),np.array([r]),kp,tau,20.,rc,w)[0]
  self.assertAlmostEqual(p,kp*tau*c,delta=2e-8)
  self.assertAlmostEqual(prime_hazard(.01,.2,np.array([p]))[0]-.01,.2*kp*tau*c,delta=4e-9)
 def test_hub_switching_direction(self):
  h=np.zeros(10000,dtype=np.int8);a=hub_step(h,np.full(len(h),.2),.1,1,np.random.default_rng(5));b=hub_step(h,np.full(len(h),.001),.1,1,np.random.default_rng(5));self.assertGreater(a.mean(),b.mean())
 def test_hub_persistence_and_promoter_coupling(self):
  h=np.ones(20000,dtype=np.int8);z=hub_step(h,np.zeros(len(h)),.1,1,np.random.default_rng(17));self.assertLess(abs(z.mean()-np.exp(-.1)),.015)
  self.assertTrue(np.allclose(hub_hazard(.01,.04,np.array([0,1])),[.01,.05]));self.assertTrue(np.allclose(entry_hazard(.002,0,np.array([.1,.8]),.3,.1),.002))
 def test_euclidean_noise_and_observation(self):
  x=np.zeros((4,2,3));x[:,0,0]=3;x[:,0,1]=4;o=observe(x,np.ones((4,2)),1,coordinate_sd_um=0);self.assertTrue(np.array_equal(o['xyz_um'],x));self.assertTrue(np.all(o['distance_um'][:,0]==5));self.assertEqual(denominators(8,np.ones(8,bool),np.ones(8,bool),8)['spatial_retention_vs_reference'],1)
 def test_missingness_preserved(self):
  x=np.ones((3,1,3));x[1]=np.nan;o=observe(x,np.ones((3,1)),1);self.assertEqual(o['spatial_valid'].tolist(),[[True],[False],[True]])
 def test_reproducible_and_common_chromatin(self):
  mu=np.zeros((2,3));cov=np.eye(3)*.01;p={'k0':.01,'koff':.1,'lambda_init':.02};a=simulate('M0',mu,cov,60,p,12,burnin_s=2,window_s=30,cadence_s=1,chromatin_seed=77);b=simulate('M0',mu,cov,60,p,12,burnin_s=2,window_s=30,cadence_s=1,chromatin_seed=77);self.assertTrue(np.array_equal(a['xyz_um'],b['xyz_um']))
 def test_analytical_limits(self): test_limits()
 def test_ctmc_stationary_occupancy(self):
  state=np.zeros(12000,dtype=np.int8);rng=np.random.default_rng(41769);samples=[]
  for t in range(260):
   state=promoter_step(state,.2,.3,1.,rng)
   if t>=160:samples.append(state.mean())
  self.assertLess(abs(float(np.mean(samples))-occupancy(.2,.3)),.015)

if __name__=='__main__':unittest.main()
