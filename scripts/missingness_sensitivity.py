import numpy as np,pandas as pd
from observation_sensitivity_metrics import load_focal,OUT,stable_seed,detect_starts

def main():
 d=load_focal().sort_values(['Batch','Locus_ID','C1_T_Value_frame']).reset_index(drop=True); n=len(d); dist=d.Corrected_XYZ_Distance_um.to_numpy(); original_valid=np.isfinite(dist); pf=d.Pass_Filter.fillna(False).to_numpy(bool); active=d.Active_Transcribing.fillna(False).to_numpy(bool); frames=d.C1_T_Value_frame.to_numpy(); keys=list(zip(d.Batch,d.Locus_ID));codes=pd.factorize(pd.MultiIndex.from_tuples(keys))[0];nl=codes.max()+1
 # fixed baseline paired-eligible locus codes
 def effect(mask):
  ok=mask&np.isfinite(dist); vals=np.where(ok,dist,0.)
  bt=np.bincount(codes,weights=vals*pf,minlength=nl);bc=np.bincount(codes,weights=ok&pf,minlength=nl)
  nt=np.bincount(codes,weights=vals*(~pf),minlength=nl);nc=np.bincount(codes,weights=ok&(~pf),minlength=nl)
  paired=(bc>0)&(nc>0);diff=bt[paired]/bc[paired]-nt[paired]/nc[paired]
  lc=np.bincount(codes,weights=vals,minlength=nl);ln=np.bincount(codes,weights=ok,minlength=nl);mean=np.divide(lc,ln,out=np.full(nl,np.nan),where=ln>0)
  # active status is constant within locus
  al=active[np.unique(codes,return_index=True)[1]]; valid=np.isfinite(mean);g1=mean[valid&al];g0=mean[valid&~al]
  return diff, (g1.mean()-g0.mean() if len(g1) and len(g0) else np.nan),len(paired.nonzero()[0]),np.flatnonzero(paired)
 base6d,base6g,nref,ref_pair_codes=effect(np.ones(n,bool)); refcodes=set(ref_pair_codes.tolist())
 groups={}
 for code in range(nl):groups[code]=np.where(codes==code)[0]
 rows=[]; schem=['uniform_random','within_locus_block','end_weighted','activity_dependent','distance_dependent_hypothetical']
 valid_idx=np.where(original_valid)[0]
 for scheme in schem:
  for frac in [0,.05,.10,.20,.30,.40,.50]:
   for rep in range(100):
    rng=np.random.default_rng(stable_seed(f'missing:{scheme}:{frac}:{rep}'));k=round(frac*len(valid_idx));
    if scheme=='uniform_random': rm=rng.choice(valid_idx,k,replace=False) if k else np.array([],int)
    elif scheme=='end_weighted':
     w=frames[valid_idx].astype(float);w/=w.sum();rm=rng.choice(valid_idx,k,replace=False,p=w) if k else np.array([],int)
    elif scheme=='activity_dependent':
     w=np.where(pf[valid_idx],4.,1.);w/=w.sum();rm=rng.choice(valid_idx,k,replace=False,p=w) if k else np.array([],int)
    elif scheme=='distance_dependent_hypothetical':
     x=dist[valid_idx];w=np.exp(np.clip((x-x.mean())/(x.std()+1e-9),-10,10));w/=w.sum();rm=rng.choice(valid_idx,k,replace=False,p=w) if k else np.array([],int)
    else:
     chosen=[]
     for code,ix in groups.items():
      m=round(frac*np.sum(original_valid[ix])); q=ix[original_valid[ix]]
      if m and len(q):
       st=int(rng.integers(max(1,len(q)-m+1)));chosen.extend(q[st:st+m])
     rm=np.asarray(chosen,dtype=int)
    mask=np.ones(n,bool);mask[rm]=False;pair,g,eligible,pair_codes=effect(mask);ret=(np.isfinite(dist)&mask).sum()/max(1,original_valid.sum());
    # fixed reference paired cohort retains only originally eligible loci represented after masking
    rows.append({'scheme':scheme,'target_extra_fraction':frac,'realization':rep,'actual_extra_removed':len(rm),'actual_extra_fraction':len(rm)/max(1,len(valid_idx)),'natural_loci_6d':eligible,'fixed_reference_loci_retained':len(set(pair_codes.tolist())&refcodes),'distance_observation_retention':ret,'paired_effect_nm':pair.mean()*1000 if len(pair) else np.nan,'paired_effect_delta_nm':(pair.mean()-base6d)*1000 if len(pair) else np.nan,'active_effect_nm':g*1000,'active_effect_delta_nm':(g-base6g)*1000 if np.isfinite(g) else np.nan})
 x=pd.DataFrame(rows);x.to_csv(OUT/'missingness_realizations.csv',index=False)
 summary=[]
 for (sch,frac),q in x.groupby(['scheme','target_extra_fraction']):
  row={'scheme':sch,'target_extra_fraction':frac,'realizations':len(q)}
  for col,prefix in [('actual_extra_fraction','mean_actual_fraction'),('natural_loci_6d','locus6d_mean'),('fixed_reference_loci_retained','fixed_loci_mean'),('distance_observation_retention','observation_retention'),('paired_effect_delta_nm','paired_delta'),('active_effect_delta_nm','active_delta')]:
   vals=np.array([float(np.asarray(v,dtype=float).mean()) for v in q[col]],float);row[prefix+'_mean']=float(np.nanmean(vals));row[prefix+'_mc_sd']=float(np.nanstd(vals,ddof=1));row[prefix+'_q025']=float(np.nanquantile(vals,.025));row[prefix+'_q975']=float(np.nanquantile(vals,.975))
  summary.append(row)
 pd.DataFrame(summary).to_csv(OUT/'missingness_summary.csv',index=False)
if __name__=='__main__':main()
