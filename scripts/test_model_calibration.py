"""Phase 5.3B regression, timestamp, observation and output-integrity tests."""
from pathlib import Path
import sys,unittest,tempfile
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parent))
from model_calibration_corrections_events import detect_bursts,summarize_bursts,original_interval_summaries
from model_calibration_corrections_spatial import timestamp_dynamics
from model_calibration_corrections_observation import reference_observation
from model_calibration_corrections_simulation import _threshold_by_prevalence,simulate
from run_model_calibration_corrections import select_spatial_model,accepted_ensemble,prepare_phase_dirs,ROOT,OUT,conditional_on_empirical,event_records,calibration_loss

class TestPhase53B(unittest.TestCase):
 def test_long_interburst_gap_not_in_duration(self):
  c=[False,False,False,True,True,False,False,False,True,False,False]
  ev=detect_bursts(np.arange(len(c))+1,np.arange(len(c))*30,c)
  self.assertEqual([x['duration_s'] for x in ev],[60.,30.]);old=original_interval_summaries(np.arange(len(c))+1,np.arange(len(c))*30,c)
  self.assertEqual(old[0]['trailing_inactive_inflation_s'],90.)
 def test_internal_negative_gap_preserved_but_trailing_excluded(self):
  c=[False,False,False,True,False,True,False,False]
  ev=detect_bursts(np.arange(len(c))+1,np.arange(len(c))*30,c)
  self.assertEqual(len(ev),1);self.assertEqual(ev[0]['duration_s'],90.);self.assertEqual(ev[0]['internal_negative_observations'],1)
 def test_single_positive_duration_and_censor_flag(self):
  c=[False,False,False,True,False,False]
  ev=detect_bursts(np.arange(len(c))+1,np.arange(len(c))*30,c)
  self.assertEqual(ev[0]['duration_s'],30.);self.assertFalse(ev[0]['right_censored'])
 def test_left_and_right_boundary_censoring(self):
  c=[True,True,False,False,False,True,True]
  ev=detect_bursts(np.arange(len(c))+1,np.arange(len(c))*30,c)
  self.assertTrue(ev[0]['left_censored']);self.assertTrue(ev[-1]['right_censored']);self.assertEqual(ev[-1]['start_time_s'],150.)
 def test_missing_and_nonconsecutive_observations_do_not_create_onset(self):
  c=[False,False,False,True];t=[0,30,90,120]
  self.assertEqual(detect_bursts([1,2,4,5],t,c),[])
  c=[False,None,False,True];t=[0,30,60,90];self.assertEqual(detect_bursts([1,2,3,4],t,c),[])
 def test_all_negative_has_zero_events(self):
  c=[False]*10;self.assertEqual(detect_bursts(np.arange(10),np.arange(10)*30,c),[]);self.assertEqual(summarize_bursts([])['candidate_onsets'],0)
 def test_timestamp_pairs_do_not_compress_missing_rows(self):
  rows=[]
  for t,x in [(0,0.),(30,1.),(60,np.nan),(90,3.)]:rows.append({'Batch':'b','Locus_ID':'l','C1_T_Value_sec':t,'Corrected_X_Distance_um':x,'Corrected_Y_Distance_um':0.,'Corrected_Z_Distance_um':0.})
  d=timestamp_dynamics(pd.DataFrame(rows),['b'],30,90)
  self.assertEqual([z['valid_vector_pairs'] for z in d],[1,1,1])
 def test_observation_operator_separates_latent_measured_missingness(self):
  x=np.ones((3,2,3));s=np.ones((3,2));mask=np.array([[1,1],[1,0],[0,1]],bool)
  o=reference_observation(x,s,noise_cov=np.zeros((3,3)),missing_mask=mask,threshold=.5)
  self.assertTrue(np.array_equal(o['latent_coordinates'],o['reference_observed_coordinates']));self.assertEqual(o['valid_spatial_count'],4);self.assertEqual(o['valid_transcription_count'],6)
 def test_threshold_never_saturates_silently(self):
  x=np.array([[0.,0.],[0.,1.],[2.,3.]])
  t=_threshold_by_prevalence(x,1/3);self.assertAlmostEqual(float((x>=t).mean()),1/3)
 def test_model_selection_is_inner_training_only(self):
  f=pd.DataFrame({'inner_heldout_batch':['Batch72','Batch73','Batch75','Batch78','Batch80']*3,'spatial_model':['single','two','nugget']*5,'heldout_acf_rmse':[.3,.1,.2]*5})
  self.assertEqual(select_spatial_model(f),'two_timescale_ou')
  f.loc[0,'inner_heldout_batch']='Batch82'
  with self.assertRaises(ValueError):select_spatial_model(f)
 def test_conditional_benchmark_executes_all_model_families(self):
  x=np.full((8,2,3),.2);base={'k0':.001,'koff':.01,'lambda_init':.02,'sigma_locus':.1,'rc':.3,'w':.1,'kc':.002,'kh':.002,'km':.002,'q_on':.002,'q_off':.01,'q_contact':.001,'kp':.002,'taup':60.}
  for model in ['M0','M1','M2a','M2b','M3']:
   z=conditional_on_empirical(model,base,x,.02,'test_conditional_'+model)
   self.assertEqual(z['distance'].shape,(8,2));self.assertEqual(z['calls'].shape,(8,2))
 def test_batch_and_locus_boundaries_are_not_joined(self):
  rows=[]
  for batch in ['Batch72','Batch73']:
   for i,c in enumerate([False,False,False,True,False,False,False]):
    rows.append({'Cell_Line':'Sox2-MS2_ESC','Batch':batch,'Locus_ID':'reused-id','C1_T_Value_frame':i+1,'C1_T_Value_sec':i*30,'Pass_Filter':c})
  ev,_=event_records(pd.DataFrame(rows),['Batch72','Batch73'])
  self.assertEqual(len(ev),2);self.assertEqual(set(ev.Batch),{'Batch72','Batch73'})
 def test_reporter_tau_changes_only_observation_signal(self):
  zero=np.zeros((3,3));cov=np.diag([.001,.001,.002])
  spatial={'selected_model':'single_ou','mean_um':np.zeros(3),'batch_offsets_um':np.zeros((0,3)),'locus_mean_cov_um2':zero,'within_cov_um2':cov,'observation_noise_cov_um2':zero,'tau_s':20.,'two_scale':None}
  pars={'k0':2.,'koff':.1,'lambda_init':2.,'sigma_locus':0.}
  a=simulate('M0',pars,spatial,3,'reporter_test',dt=.5,burnin_s=2,window_s=4,cadence_s=2,reporter_tau_s=1)
  b=simulate('M0',pars,spatial,3,'reporter_test',dt=.5,burnin_s=2,window_s=4,cadence_s=2,reporter_tau_s=3)
  for key in ['latent_xyz','promoter_state','initiation_counts']:
   self.assertTrue(np.array_equal(a[key],b[key]),key)
  self.assertFalse(np.array_equal(a['reporter_signal'],b['reporter_signal']))
 def test_ensemble_gate_does_not_force_candidates(self):
  self.assertFalse(accepted_ensemble({'activity':0.,'spatial':0.}));self.assertTrue(accepted_ensemble({'activity':1.,'spatial':1.}))
 def test_calibration_loss_equalizes_three_frozen_blocks(self):
  m={'distance_quantile_rmse_um':.03,'distance_mean_bias_um':.02,'between_locus_relative_error':.20,'acf_rmse':.10,'msd_rmse_um2':.003,'activity_abs_error':.05,'duration_quantile_mean_relative_error':.25,'interburst_quantile_mean_relative_error':.30}
  self.assertAlmostEqual(calibration_loss(m,{}),1.0)
 def test_clean_output_directory_initialization(self):
  OUT.mkdir(parents=True,exist_ok=True)
  with tempfile.TemporaryDirectory(dir=OUT) as td:
   a=Path(td)/'results'/'model_calibration_corrections';b=Path(td)/'figures'/'model_calibration_corrections';prepare_phase_dirs(a,b);self.assertTrue(a.is_dir() and b.is_dir());self.assertEqual(list(a.iterdir()),[])
 def test_convergence_output_schema_when_runner_reaches_finalization(self):
  p=OUT/'coupled_dt_convergence.csv'
  if p.exists():
   z=pd.read_csv(p);self.assertTrue({'variant','dt_seconds','replicate','latent_promoter_occupancy','initiation_rate_per_locus_second'}.issubset(z.columns));self.assertTrue({.5,1.,2.}.issubset(set(z.dt_seconds)))

if __name__=='__main__':unittest.main()
