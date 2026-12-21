import json, hashlib
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]; R=ROOT/'results/empirical_baseline'; RAW=ROOT/'data/raw'; R.mkdir(parents=True,exist_ok=True)
def load(n): return pd.read_csv(RAW/f'elife-41769-supp{n}-v1.csv',na_values=['NA'],low_memory=False)
def hashfile(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def cohort():
 a,b=load(5),load(6)
 key=['Cell_Line','Batch','Locus_ID','C1_T_Value_frame']
 dup5=int(a.duplicated(key).sum());dup6=int(b.duplicated(key).sum())
 # frame key is C1_T_Value_frame; only join loci whose string IDs and batch/condition match.
 m=a.merge(b[key+['Pass_Filter','Active_Transcribing','Corrected_XYZ_Distance_um']],on=key,how='outer',indicator=True,suffixes=('_5','_6'),validate='one_to_one')
 matched=m[m._merge=='both'].copy()
 matched['class_disagree']=matched.Pass_Filter_5.astype('boolean') != matched.Pass_Filter_6.astype('boolean')
 out={'file5_hash':hashfile(RAW/'elife-41769-supp5-v1.csv'),'file6_hash':hashfile(RAW/'elife-41769-supp6-v1.csv'),'duplicate_key_rows_file5':dup5,'duplicate_key_rows_file6':dup6,'joined_rows':len(matched),'unmatched_file5_rows':int((m._merge=='left_only').sum()),'unmatched_file6_rows':int((m._merge=='right_only').sum()),'classification_disagreements':int(matched.class_disagree.sum()),'overlap_by_condition':matched.groupby('Cell_Line').size().to_dict(),'loci_file5':int(a.Locus_ID.nunique()),'loci_file6':int(b.Locus_ID.nunique()),'focal_condition':'Sox2-SCR_ESC'}
 (R/'cohort_validation.json').write_text(json.dumps(out,indent=2))
 matched.to_csv(R/'file5_file6_matched_frames.csv',index=False)
 # complete candidate starts: exactly three prior consecutive negative observed frames, contiguous indices required
 x=b.sort_values(key).copy();x['start_candidate']=False
 for _,g in x.groupby(key[:3],sort=False):
  ix=g.index.tolist(); vals=g.Pass_Filter.fillna(False).astype(bool).tolist(); frames=g.C1_T_Value_frame.tolist()
  for j in range(3,len(g)):
   if vals[j] and not vals[j-1] and not vals[j-2] and not vals[j-3] and frames[j]-frames[j-1]==1 and frames[j-1]-frames[j-2]==1 and frames[j-2]-frames[j-3]==1:x.loc[ix[j],'start_candidate']=True
 x.loc[x.C1_T_Value_frame<=3,'start_candidate']=False
 x.loc[x.C1_T_Value_frame>=58,'start_candidate']=False
 x[x.start_candidate].to_csv(R/'candidate_burst_events.csv',index=False)
 return a,b,matched,x[x.start_candidate]
