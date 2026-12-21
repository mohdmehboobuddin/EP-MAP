import sys,unittest,json
from pathlib import Path
import numpy as np,pandas as pd
SCRIPTS=Path(__file__).resolve().parent
sys.path.insert(0,str(SCRIPTS))
from missingness_corrections_core import (reference_event_status,profile_comparison,retention_metrics,
 preserve_original_missingness,sample_mask,stable_seed,OUT,ROOT)
class Phase52BTests(unittest.TestCase):
 def test_retention_denominators_separate(self):
  x=retention_metrics(10,5,10,5,4,2,1,1)
  self.assertEqual(x['frame_row_retention'],.5)
  self.assertEqual(x['transcription_observation_retention'],.5)
  self.assertEqual(x['spatial_retention_vs_undegraded_reference'],.25)
  self.assertEqual(x['additional_missing_fraction_conditional_on_temporal_sample'],.5)
 def test_reference_burst_detectability_and_delay(self):
  x=reference_event_status(5,10,[3,7,9],[False,True,True])
  self.assertFalse(x['exact_onset_retained']);self.assertTrue(x['burst_interval_detectable'])
  self.assertEqual(x['delay_s'],60);self.assertEqual(x['positive_samples'],2)
 def test_missed_reference_burst(self):
  x=reference_event_status(5,6,[3,6],[False,False])
  self.assertFalse(x['burst_interval_detectable']);self.assertTrue(np.isnan(x['delay_s']))
 def test_profile_common_supported_offsets(self):
  x=profile_comparison([1,2,3],[1,3,4],[12,2,15],[12,12,15],[9,2,10],[9,9,10],10,8)
  self.assertEqual(x['supported_offsets'],2)
  self.assertAlmostEqual(x['rmse_nm'],np.sqrt(.5));self.assertAlmostEqual(x['mae_nm'],.5)
 def test_zero_degradation_reference_consistency(self):
  p=ROOT/'results'/'temporal_sampling'/'combined_factorial_summary.csv'
  if not p.exists(): self.skipTest('combined result not generated yet')
  x=pd.read_csv(p);r=x[(x.interval_seconds==30)&(x.coordinate_noise_sd_nm_per_axis==0)&(x.target_conditional_extra_missing_fraction==0)].iloc[0]
  b=json.loads((ROOT/'results/temporal_sampling/reference_baseline.json').read_text())
  self.assertEqual(r.frame_row_retention_mean,1);self.assertEqual(r.transcription_observation_retention_mean,1)
  self.assertEqual(r.spatial_retention_vs_undegraded_reference_mean,1)
  self.assertAlmostEqual(r.paired_effect_nm_mean,b['paired_mean_difference_nm'],places=8)
 def test_preserve_original_missingness(self):
  original=np.array([True,False,True,False]);removed=np.array([False,True,True,False])
  got=preserve_original_missingness(original,removed)
  np.testing.assert_array_equal(got,[True,False,False,False])
 def test_temporal_phase_offsets(self):
  f=np.arange(1,13);self.assertEqual([sample_mask(f,3,p).sum() for p in range(3)],[4,4,4])
 def test_required_outputs_and_schemas(self):
  specs={'temporal_retention_events.csv':['frame_row_retention','transcription_observation_retention','spatial_retention_vs_undegraded_reference'],
   'reference_event_retention.csv':['exact_onset_retained','burst_interval_detectable','delay_to_first_sampled_positive_s'],
   'event_aligned_profiles.csv':['alignment','offset_seconds','n_events','n_loci','n_observations'],
   'event_profile_comparison.csv':['rmse_nm','mae_nm','supported_offsets'],
   'missingness_summary.csv':['positive_state_retention','negative_state_retention','probability_paired_effect_positive'],
   'combined_factorial_summary.csv':['spatial_retention_vs_undegraded_reference_mean','additional_missing_fraction_conditional_on_temporal_sample_mean'],
   'distance_missingness_direction_strength_summary.csv':['beta_per_zscore','positive_effect_fraction','mc_se_paired_effect_nm'],
   'missingness_convergence.csv':['N','mc_se_nm'],'combined_factorial_interactions.csv':['difference_in_differences','mc_se_difference_in_differences'],
   'dependence_aware_uncertainty.csv':['locus_bootstrap_ci_low_nm','batch_cluster_bootstrap_ci_low_nm']}
  for name,cols in specs.items():
   temporal={'temporal_retention_events.csv','reference_event_retention.csv','event_aligned_profiles.csv','event_profile_comparison.csv','combined_factorial_summary.csv','combined_factorial_interactions.csv'}
   p=(ROOT/'results'/'temporal_sampling'/name) if name in temporal else OUT/name
   self.assertTrue(p.exists(),name)
   frame=pd.read_csv(p,nrows=3);self.assertTrue(set(cols).issubset(frame.columns),name)
 def test_execution_stages_recorded(self):
  p=OUT/'execution_manifest.json'
  if not p.exists():self.skipTest('runner manifest written after analysis stages')
  x=json.loads(p.read_text());self.assertTrue(x['all_analysis_stages_complete'])
if __name__=='__main__':unittest.main(verbosity=2)


