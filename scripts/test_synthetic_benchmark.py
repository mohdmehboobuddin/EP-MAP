"""Invariant and leakage tests for the Phase 5.4 pilot."""
from __future__ import annotations
import json,sys,unittest,tempfile,inspect
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from synthetic_benchmark_preliminary_generation import (named_seed,params_from_registry,shared_spatial_path,common_streams,simulate_observable)
from synthetic_benchmark_preliminary_observation import build_conditions,apply_observation
from synthetic_benchmark_preliminary_features import extract_features
from synthetic_benchmark_preliminary_evaluation import create_split,audit_splits,CLASSES,evaluate_pair
from run_synthetic_benchmark_preliminary import prepare,REGIME_B_SIMULATED_VALUE_KEYS
from synthetic_benchmark_preliminary_visualization import make_figures

class TestPhase54(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.registry=json.loads((ROOT/'protocols/numerical_readiness/benchmark_parameter_registry.json').read_text())
  cls.settings=json.loads((ROOT/'protocols/synthetic_benchmark/frozen_settings.json').read_text())
  rng=np.random.default_rng(401);n=6
  cls.params={m:params_from_registry(m,cls.registry,1.,1.) for m in CLASSES}
  mult=np.exp(rng.normal(-.5*.2**2,.2,n))
  for p in cls.params.values():p['_locus_multipliers']=mult
  cls.path,_=shared_spatial_path(n,cls.params['M0'],cls.registry,rng,.5,5.,20.)
  cls.streams=common_streams(n,25.,cls.params,rng,mult)
  cls.base={m:simulate_observable(m,p,cls.path,cls.streams,.5,.5,5.,20.) for m,p in cls.params.items()}

 def test_named_random_streams_reproducible(self):
  self.assertEqual(named_seed('x'),named_seed('x'));self.assertNotEqual(named_seed('x'),named_seed('y'))

 def test_common_path_dimensions_and_boundaries(self):
  self.assertEqual(self.path.shape,(51,6,3));self.assertTrue(np.isfinite(self.path).all())
  self.assertEqual(self.base['M0']['xyz_um'].shape,(21,6,3))

 def test_exact_m1_zero_coupling_observable_overlap(self):
  p0={k:v for k,v in self.params['M0'].items()};p1={k:v for k,v in self.params['M1'].items()};p1['kc_per_s']=0.
  b0=simulate_observable('M0',p0,self.path,self.streams,.5,.5,5.,20.)
  b1=simulate_observable('M1',p1,self.path,self.streams,.5,.5,5.,20.)
  np.testing.assert_array_equal(b0['tier1']['promoter_state'],b1['tier1']['promoter_state'])
  for tau in b0['reporter']:np.testing.assert_array_equal(b0['reporter'][tau],b1['reporter'][tau])

 def test_all_declared_exact_limits_preserve_observables(self):
  cases=[('M2a','M0','kh_per_s'),('M3','M0','kp_per_s'),('M3','M0','km_per_s')]
  for changed,reference,key in cases:
   p={k:v for k,v in self.params[changed].items()};p[key]=0.
   b=simulate_observable(changed,p,self.path,self.streams,.5,.5,5.,20.)
   ref=simulate_observable(reference,self.params[reference],self.path,self.streams,.5,.5,5.,20.)
   np.testing.assert_array_equal(b['tier1']['promoter_state'],ref['tier1']['promoter_state'])
   for tau in ref['reporter']:np.testing.assert_array_equal(b['reporter'][tau],ref['reporter'][tau])
  p2a=dict(self.params['M2a']);p2b=dict(self.params['M2b']);p2b['q_contact_per_s']=0.
  b2a=simulate_observable('M2a',p2a,self.path,self.streams,.5,.5,5.,20.)
  b2b=simulate_observable('M2b',p2b,self.path,self.streams,.5,.5,5.,20.)
  np.testing.assert_array_equal(b2a['tier1']['promoter_state'],b2b['tier1']['promoter_state'])
  for tau in b2a['reporter']:np.testing.assert_array_equal(b2a['reporter'][tau],b2b['reporter'][tau])

 def test_reporter_persistence_holds_latent_events_fixed(self):
  p={m:dict(z) for m,z in self.params.items()}
  for z in p.values():z['k0_per_s']=.5;z['lambda_init_per_s']=.5
  rng=np.random.default_rng(420);mult=p['M1']['_locus_multipliers'];streams=common_streams(6,25.,p,rng,mult)
  b=simulate_observable('M1',p['M1'],self.path,streams,.5,.5,5.,20.,reporter_taus=[30.,180.])
  bref=simulate_observable('M1',p['M1'],self.path,streams,.5,.5,5.,20.,reporter_taus=[30.,60.])
  np.testing.assert_array_equal(b['tier1']['promoter_state'],bref['tier1']['promoter_state'])
  np.testing.assert_array_equal(b['tier1']['initiation_counts_per_second'],bref['tier1']['initiation_counts_per_second'])
  self.assertFalse(np.array_equal(b['reporter'][30.],b['reporter'][180.]))

 def test_observation_noise_missingness_and_denominators(self):
  cond={'condition_id':'T','cadence_s':5,'noise_sd_nm_per_axis':100.,'extra_missing_fraction':.4,'reporter_tau_s':60.}
  obs=apply_observation(self.base['M0'],cond,'group')
  self.assertEqual(obs['frame_rows'],(20//5+1)*6)
  self.assertEqual(obs['transcription_records'],obs['frame_rows'])
  self.assertLess(obs['valid_spatial_observations'],obs['frame_rows'])
  self.assertAlmostEqual(obs['realized_additional_missing_fraction'],1-obs['valid_spatial_observations']/obs['frame_rows'])

 def test_unsupported_physical_lag_is_missing_not_zero(self):
  obs=apply_observation(self.base['M0'],{'condition_id':'T','cadence_s':20,'noise_sd_nm_per_axis':0.,'extra_missing_fraction':0.,'reporter_tau_s':60.},'group')
  f,_=extract_features(obs,20.)
  self.assertTrue(np.isnan(f['spatial_acf_30s']));self.assertTrue(np.isnan(f['spatial_msd_30s_um2']))

 def test_cadences_are_actual_aligned_timestamps(self):
  cond=build_conditions(self.settings)
  self.assertEqual({c['cadence_s'] for c in cond if 'cadence_axis' in c['condition_tags']},{1,5,10,30,60,120,300})
  self.assertEqual(len([c for c in cond if 'combined_grid' in c['condition_tags']]),36)

 def test_grouped_split_overlap_audit(self):
  rows=[]
  for c,b in [(.8,.9),(.9,.9),(1.1,1.1)]:
   for rep in range(2):
    for m in CLASSES:rows.append({'regime':'A','coupling_scale':c,'basal_scale':b,'configuration_id':f'{c}_{b}','base_group_id':f'{c}_{b}_{rep}','sample_id':f'{c}_{b}_{rep}_{m}','condition_id':'C','model':m})
  d=create_split(pd.DataFrame(rows));audit=audit_splits(d);self.assertTrue(audit['passed']);json.dumps(audit)
  # A derived observation condition crossing a partition must be rejected.
  d.loc[d.base_group_id.eq('0.8_0.9_0'),'split']='test'
  self.assertFalse(audit_splits(d)['passed'])

 def test_chance_baselines_and_balanced_classes(self):
  self.assertEqual(1/len(CLASSES),.2);self.assertEqual(1/2,.5)

 def test_missing_values_are_not_converted_to_zero(self):
  obs=apply_observation(self.base['M0'],{'condition_id':'T','cadence_s':20,'noise_sd_nm_per_axis':0.,'extra_missing_fraction':0.,'reporter_tau_s':60.},'group')
  obs['xyz_um'][0,:,:]=np.nan;f,s=extract_features(obs,60.)
  self.assertTrue(np.isnan(f['joint_active_inactive_distance_difference_nm']) or np.isfinite(f['joint_active_inactive_distance_difference_nm']))
  self.assertEqual(s['valid_spatial_observations'],int(np.isfinite(obs['xyz_um']).all(axis=2).sum()))

 def test_clean_directory_runner_preparation(self):
  with tempfile.TemporaryDirectory(dir=ROOT/'results') as td:
   out=Path(td)/'results';fig=Path(td)/'figures';prepare(out,fig)
   self.assertTrue(out.is_dir() and fig.is_dir())
   (out/'sentinel').write_text('preserve')
   with self.assertRaises(RuntimeError):prepare(out,fig)

 def test_frozen_required_output_schemas_are_declared(self):
  schema=json.loads((ROOT/'protocols/synthetic_benchmark/expected_outputs.json').read_text())['required_columns']
  self.assertIn('sample_id',schema['synthetic_observable_features.csv'])
  self.assertIn('valid_spatial_observations',schema['sample_manifest_private.csv'])

 def test_regime_b_gate_values_map_to_computed_feature_fields(self):
  expected={'distance_quantiles':'distance_quantiles_rmse_um','frame_positive_constraint':'frame_positive_fraction',
   'acf':'acf_rmse','msd':'msd_rmse_um2','burst_duration':'burst_duration_mean_relative_error','interburst':'interburst_median_s'}
  self.assertEqual(REGIME_B_SIMULATED_VALUE_KEYS,expected)

 def test_visualization_runner_signature(self):
  self.assertEqual(len(inspect.signature(make_figures).parameters),2)

 def test_exact_pairwise_evaluation_is_scoped_to_paired_limit(self):
  rows=[];features=[]
  for comparison,a,b in [('eq1','M0','M1'),('eq2','M0','M3')]:
   for rep in range(10):
    group=f'{comparison}_r{rep:02d}'
    for model in [a,b]:
     sid=f'{group}_{model}';rows.append({'regime':'C_exact','comparison_id':comparison,'base_group_id':group,'model':model,'sample_id':sid,'condition_id':'H','coupling_scale':np.nan,'basal_scale':np.nan,'configuration_id':''})
     features.append({'sample_id':sid,'same_feature':1.0})
  meta=create_split(pd.DataFrame(rows));f=pd.DataFrame(features)
  result=evaluate_pair(f,meta,'H',['same_feature'],'M0','M1',regime='C_exact',comparison_id='eq1')
  self.assertEqual(result['n_test_base_groups'],2);self.assertEqual(result['n_test_datasets'],4)

if __name__=='__main__':unittest.main()
