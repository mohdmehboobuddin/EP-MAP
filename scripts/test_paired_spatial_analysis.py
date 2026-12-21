import unittest
import numpy as np, pandas as pd
from paired_spatial_transcription_analysis import detect_starts
class AuditTests(unittest.TestCase):
 def test_event_rule_three_negatives(self): self.assertEqual(detect_starts([1,2,3,4,5,6],[False,False,False,True,True,False]),[4])
 def test_no_start_after_only_two_negatives(self): self.assertEqual(detect_starts([1,2,3],[False,False,True]),[])
 def test_frame_order(self): self.assertEqual(detect_starts([4,2,3,1],[True,False,False,False]),[4])
 def test_missing_classification_is_negative(self): self.assertEqual(detect_starts([1,2,3,4],[None,False,False,True]),[4])
 def test_join_key_unique_and_exact(self):
  x=pd.DataFrame({'id':[1,2],'frame':[1,1]});y=x.copy();self.assertFalse(x.duplicated(['id','frame']).any());self.assertEqual(len(x.merge(y,on=['id','frame'])),2)
if __name__=='__main__':unittest.main()
