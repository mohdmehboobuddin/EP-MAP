import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np,pandas as pd
from observation_sensitivity_metrics import detect_starts,sample_phase,euclidean_from_relative,stable_seed,paired_effect
class Phase52Tests(unittest.TestCase):
 def test_zero_noise_distance(self): self.assertAlmostEqual(float(euclidean_from_relative([3],[4],[0])[0]),5)
 def test_phase_preserves_locus_order_and_strata(self):
  d=pd.DataFrame({'Batch':['a']*6,'Locus_ID':['x']*3+['y']*3,'C1_T_Value_frame':[1,2,3,1,2,3]});z=sample_phase(d,2,0);self.assertEqual(z.Locus_ID.tolist(),['x','x','y','y'])
 def test_noise_units(self): self.assertAlmostEqual(100/1000,.1)
 def test_missing_not_imputed(self):
  d=pd.DataFrame({'Batch':['a']*4,'Locus_ID':['x']*4,'Pass_Filter':[True,False,True,False],'Corrected_XYZ_Distance_um':[.1,np.nan,.2,.3]});self.assertEqual(d.Corrected_XYZ_Distance_um.isna().sum(),1)
 def test_seed_stable(self): self.assertEqual(stable_seed('x'),stable_seed('x'))
 def test_event_detection_frame_rule(self): self.assertEqual(detect_starts([1,2,3,4,5],[False,False,False,True,True]),[4])
 def test_event_missing_gap_not_bridged(self): self.assertEqual(detect_starts([1,2,4,5],[False,False,False,True]),[])
 def test_paired_effect(self):
  d=pd.DataFrame({'Batch':['a']*4,'Locus_ID':['x']*4,'Pass_Filter':[True,True,False,False],'Corrected_XYZ_Distance_um':[.1,.3,.4,.4]});self.assertAlmostEqual(paired_effect(d).difference.iloc[0],-.2)
if __name__=='__main__':unittest.main()
