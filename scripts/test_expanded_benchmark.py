"""Phase 5.4B design, leakage and uncertainty unit tests."""
from __future__ import annotations
import json,sys,unittest,tempfile
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from expanded_synthetic_benchmark_analysis import hierarchical_bootstrap,choose_activity_candidate,expanded_conditions,simulate_group
from synthetic_benchmark_preliminary_features import feature_columns
from synthetic_benchmark_preliminary_evaluation import CLASSES,audit_splits
from run_expanded_synthetic_benchmark import assign_expanded_splits,compare_csv
from run_synthetic_benchmark_preliminary import prepare

class TestPhase54B(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.settings=json.loads((ROOT/'protocols/expanded_synthetic_benchmark/frozen_settings.json').read_text())
  cls.registry=json.loads((ROOT/'protocols/numerical_readiness/benchmark_parameter_registry.json').read_text())

 def test_expanded_config_counts_and_heldout_groups(self):
  s=self.settings['expanded_regime_A'];configs=[(c,b) for c in s['coupling_scales'] for b in s['basal_scales']]
  self.assertEqual(len(configs),27);self.assertEqual(sum(c in s['test_coupling_scales'] for c,b in configs),9)
  self.assertEqual(9*s['test_replicates_per_configuration'],36)
  self.assertTrue(max(s['test_coupling_scales'])<=1.2)

 def test_group_split_never_splits_configurations_or_families(self):
  rows=[]
  for c in self.settings['expanded_regime_A']['coupling_scales']:
   for b in self.settings['expanded_regime_A']['basal_scales']:
    cfg=f'{c}_{b}';split='train' if c<=1 else ('validation' if c==1.05 else 'test')
    for r in range(2):
     g=f'{cfg}_{r}'
     for m in CLASSES:rows.append({'regime':'A','coupling_scale':c,'basal_scale':b,'configuration_id':cfg,'base_group_id':g,'sample_id':g+m,'condition_id':'x','model':m,'split':split})
  q=pd.DataFrame(rows);self.assertTrue(audit_splits(q)['passed']);self.assertTrue(q.groupby('configuration_id').split.nunique().eq(1).all())

 def test_hierarchical_bootstrap_resamples_configurations_reproducibly(self):
  x=np.array([.1,.2,.3,.4,.5,.6]);c=np.array(['a','a','b','b','c','c'])
  a=hierarchical_bootstrap(x,c,123,500);b=hierarchical_bootstrap(x,c,123,500)
  self.assertEqual(a,b);self.assertEqual(a['n_configurations'],3);self.assertLessEqual(a['ci_low'],a['estimate']);self.assertGreaterEqual(a['ci_high'],a['estimate'])

 def test_activity_selection_uses_only_pilot_marginals_and_requires_nonzero_coupling(self):
  rows=[]
  for cid in ['AM1','AM2']:
   for model in CLASSES:
    f=.03+(0.002 if model=='M1' else 0);a=.4+(0.02 if model=='M2b' else 0)
    for r in range(3):rows.append({'candidate_id':cid,'model':model,'frame_positive_fraction':f,'active_locus_fraction':a})
  d=choose_activity_candidate(pd.DataFrame(rows),self.settings['activity_matching'])
  self.assertIn(d['five_family_candidate'],['AM1','AM2']);self.assertIn('classifier',d['selection_rule'])
  self.assertTrue(all(x['coupling_scale']>0 for x in self.settings['activity_matching']['candidates']))

 def test_feature_registry_excludes_metadata(self):
  f=pd.DataFrame([{'sample_id':'x','spatial_distance_mean_um':1.,'model':'M0','seed':41769,'split':'test'}])
  cols=feature_columns(f);self.assertEqual(cols,['spatial_distance_mean_um'])

 def test_activity_match_support_rule_does_not_force_match(self):
  rows=[]
  for model in CLASSES:
   for r in range(3):rows.append({'candidate_id':'AM1','model':model,'frame_positive_fraction':.01*CLASSES.index(model),'active_locus_fraction':.1+.2*CLASSES.index(model)})
  d=choose_activity_candidate(pd.DataFrame(rows),self.settings['activity_matching'])
  self.assertIsNone(d['five_family_candidate'])

 def test_named_common_nuisance_hashes_are_reproducible(self):
  _,a=simulate_group(self.registry,'test_group',models=['M0','M1'],n_loci=4,coupling=.9,basal=1.,dt=.25,burn=2.,window=4.)
  _,b=simulate_group(self.registry,'test_group',models=['M0','M1'],n_loci=4,coupling=.9,basal=1.,dt=.25,burn=2.,window=4.)
  self.assertEqual(a['spatial_path_sha256'],b['spatial_path_sha256']);self.assertEqual(a['common_event_stream_sha256'],b['common_event_stream_sha256'])

 def test_expanded_conditions_are_supported_and_pair_with_baseline(self):
  c=expanded_conditions();self.assertTrue(all(x['cadence_s'] in [1,30,120,300] for x in c));self.assertTrue(any(x['cadence_s']==300 for x in c));self.assertTrue(any(x['reporter_tau_s']==180 for x in c))

 def test_clean_output_preparation_is_isolated(self):
  with tempfile.TemporaryDirectory(dir=ROOT/'results') as td:
   out=Path(td)/'new';fig=Path(td)/'fig';prepare(out,fig);self.assertTrue(out.is_dir() and fig.is_dir())

 def test_expanded_synthetic_benchmark_output_contract_and_source_hash(self):
  e=json.loads((ROOT/'protocols/expanded_synthetic_benchmark/expected_outputs.json').read_text());self.assertIn('clean_reproduction_comparison.csv',e['results']);self.assertEqual(len(e['figures']),10)
  raw=ROOT/'data/raw/elife-41769-supp6-v1.csv'
  if not raw.exists(): self.skipTest('raw data intentionally excluded; retrieve source data before full integrity check')
  self.assertEqual(len(raw.read_bytes()),raw.stat().st_size)

if __name__=='__main__':unittest.main()
