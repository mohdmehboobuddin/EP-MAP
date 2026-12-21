"""Phase 5.3C numerical, coupling, limits, integrity and output tests."""
from __future__ import annotations
import sys,hashlib,tempfile,json,unittest
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parent))
from numerical_readiness_spatial import trajectory_statistics,sampled_single_ou,coupled_downsample,theoretical_acf
from numerical_readiness_coupled import (poisson_times,common_event_streams,constant_hazard_validation,
    retain_initiations_in_on_intervals,causal_reporter_signal,simulate_coupled_variant)
from run_numerical_readiness import ROOT,OUT,FIG,prepare_output

class TestPhase53C(unittest.TestCase):
 def test_short_on_interval_initiations_are_inside_actual_interval(self):
  t=retain_initiations_in_on_intervals([.05,.1,.15,.199,.2,.5],[(.1,.2)])
  np.testing.assert_allclose(t,[.1,.15,.199])
 def test_zero_initiation_and_trajectory_boundary(self):
  self.assertEqual(len(retain_initiations_in_on_intervals([.1,.9,1.],[(0.,1.)])),2)
  on,rate=constant_hazard_validation(50,100.,.1,.2,0.,np.random.default_rng(5))
  self.assertGreaterEqual(on,0.);self.assertLessEqual(on,1.);self.assertEqual(rate,0.)
 def test_causal_reporter_uses_event_time(self):
  z=causal_reporter_signal([.5,1.5],[1.,2.],1.)
  self.assertAlmostEqual(z[0],np.exp(-.5));self.assertAlmostEqual(z[1],np.exp(-1.5)+np.exp(-.5))
 def test_analytical_constant_hazard_occupancy_and_intensity(self):
  kon,koff,lam=.004,.02,.04;expected=kon/(kon+koff);rate=lam*expected
  on,observed=constant_hazard_validation(1500,4000.,kon,koff,lam,np.random.default_rng(41769))
  self.assertLess(abs(on-expected),.015);self.assertLess(abs(observed-rate),.00025)
 def test_rapid_switching_and_short_on_times(self):
  for kon,koff in [(.2,.5),(.05,2.)]:
   on,_=constant_hazard_validation(300,500.,kon,koff,.03,np.random.default_rng(int(koff*1000)))
   self.assertLess(abs(on-kon/(kon+koff)),.04)
 def test_empirical_and_simulated_use_same_centered_timestamp_estimator(self):
  rng=np.random.default_rng(22);x=sampled_single_ou(40,8,60,np.eye(3)*.02,120.,30.,rng);mask=np.ones((60,8),bool)
  z=trajectory_statistics(x,mask)
  self.assertEqual([a['lag_frames'] for a in z],list(range(1,16)))
  self.assertTrue(all(int(a['valid_vector_pairs'][0])==8*(60-a['lag_frames']) for a in z))
  self.assertTrue(np.all(np.isfinite(z[0]['acf'])))
 def test_population_acf_formula_and_fast_noise_alias(self):
  lag=30.;two=float(theoretical_acf(lag,'two_ou',weight_fast=.2,tau_fast_s=.25,tau_slow_s=160.))
  noise=float(theoretical_acf(lag,'slow_plus_noise',tau_s=160.,noise_fraction=.2))
  self.assertAlmostEqual(two,noise,delta=.0001)
  self.assertNotAlmostEqual(float(theoretical_acf(0,'two_ou',weight_fast=.2,tau_fast_s=.25,tau_slow_s=160.)),float(theoretical_acf(0,'slow_plus_noise',tau_s=160.,noise_fraction=.2)),delta=.01)
 def test_shared_ou_reference_downsamples_to_aligned_paths(self):
  x=sampled_single_ou(2,3,241,np.eye(3),50.,.25,np.random.default_rng(3))
  for dt,ratio in [(.25,1),(.5,2),(1.,4),(2.,8)]:
   z=coupled_downsample(x,.25,dt);self.assertTrue(np.array_equal(z,x[:,::ratio]))
 def test_common_random_event_streams_are_reproducible_and_shared(self):
  a=common_event_streams(4,200.,np.random.default_rng(123));b=common_event_streams(4,200.,np.random.default_rng(123))
  for x,y in zip(a,b):
   for key in ['promoter','hub']:
    np.testing.assert_array_equal(x[key][0],y[key][0]);np.testing.assert_array_equal(x[key][1],y[key][1])
   np.testing.assert_array_equal(x['initiation'],y['initiation'])
 def test_exact_structural_limits_under_shared_events(self):
  rng=np.random.default_rng(70);x=np.zeros((361,3,3));streams=common_event_streams(3,90.,rng);base={'k0_per_s':.002,'koff_per_s':.01,'lambda_init_per_s':.04,'sigma_locus':0.,'rc_um':.32,'w_um':.07,'kc_per_s':0.,'kh_per_s':0.,'q_on_per_s':.004,'q_off_per_s':.012,'q_contact_per_s':0.,'km_per_s':.012,'kp_per_s':0.,'taup_s':10.}
  def run(model,p):return simulate_coupled_variant(model,p,x,streams,.25,.25,30.,60.,60.,.5)
  pairs=[(run('M0',base),run('M1',{**base,'kc_per_s':0.}),['latent_promoter_occupancy','initiation_rate_per_locus_second','reporter_q50','observed_active_locus_fraction']),
   (run('M0',base),run('M2a',{**base,'kh_per_s':0.}),['latent_promoter_occupancy','initiation_rate_per_locus_second','reporter_q50','observed_active_locus_fraction']),
   (run('M2a',{**base,'kh_per_s':.012}),run('M2b',{**base,'kh_per_s':.012,'q_contact_per_s':0.}),['latent_promoter_occupancy','initiation_rate_per_locus_second','hub_occupancy','reporter_q50','observed_active_locus_fraction']),
   (run('M0',base),run('M3',base),['latent_promoter_occupancy','initiation_rate_per_locus_second','reporter_q50','observed_active_locus_fraction'])]
  for a,b,keys in pairs:
   for k in keys:self.assertAlmostEqual(a[k],b[k],places=12,msg=k)
 def test_source_file_matches_frozen_model_calibration_corrections_hash(self):
  raw=ROOT/'data/raw/elife-41769-supp6-v1.csv'
  if not raw.exists(): self.skipTest('raw data intentionally excluded; verify against data/checksums.sha256 after source retrieval')
  h=hashlib.sha256(raw.read_bytes()).hexdigest()
  self.assertEqual(h,'9232c13c6f323444a72efc4c3c810148cbd2d21d1a9b1bb5179c620a4fb9d85b')
 def test_clean_output_initialization_and_required_result_schema_after_run(self):
  with tempfile.TemporaryDirectory(dir=ROOT/'results') as td:
   a=Path(td)/'out';b=Path(td)/'fig';prepare_output(a,b);self.assertEqual(list(a.iterdir()),[]);self.assertEqual(list(b.iterdir()),[])
  p=OUT/'coupled_convergence_summary.csv'
  if p.exists():
   z=pd.read_csv(p);self.assertTrue({'model','dt_seconds','metric','mean_difference','monte_carlo_se','status'}.issubset(z.columns));self.assertEqual(set(z.model),{'M0','M1','M2a','M2b','M3'});self.assertTrue({.5,1.,2.}.issubset(set(z.dt_seconds)))
 def test_event_candidate_boundary_and_nonnegative_rates(self):
  self.assertTrue(np.all(poisson_times(.1,10.,np.random.default_rng(1))<10.))
  with self.assertRaises(ValueError):trajectory_statistics(np.zeros((1,3,2,3)),np.ones((3,3),bool))

if __name__=='__main__':
 import unittest
 unittest.main()
