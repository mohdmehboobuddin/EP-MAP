import hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'data/raw'; P51=ROOT/'results/paired_spatial_transcription'; OUT=ROOT/'results/missingness'
OUT.mkdir(parents=True,exist_ok=True)
SEED=41769; KEY=['Batch','Locus_ID']; FRAME='C1_T_Value_frame'; DIST='Corrected_XYZ_Distance_um'
def stable_seed(label): return int.from_bytes(hashlib.sha256(f'{SEED}:{label}'.encode()).digest()[:4],'little')
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for z in iter(lambda:f.read(1<<20),b''):h.update(z)
 return h.hexdigest()
def load():
 d=pd.read_csv(RAW/'elife-41769-supp6-v1.csv',na_values=['NA'])
 d=d[d.Cell_Line.eq('Sox2-MS2_ESC')].copy()
 d[FRAME]=pd.to_numeric(d[FRAME],errors='coerce')
 return d.sort_values(KEY+[FRAME]).reset_index(drop=True)
def bool_calls(s): return s.fillna(False).astype(bool).to_numpy()
def sample_mask(frames,factor,phase): return ((np.asarray(frames,dtype=int)-1-phase)%factor)==0
def detect_sampled_starts(frames,positive):
 f=np.asarray(frames);p=np.asarray(positive,dtype=bool);return [int(f[i]) for i in range(3,len(f)) if p[i] and not p[i-3:i].any()]
def reference_event_status(start,end,sampled_frames,sampled_positive):
 frames=np.asarray(sampled_frames,dtype=int);positive=np.asarray(sampled_positive,dtype=bool)
 exact=bool(np.any((frames==int(start))&positive))
 inside=(frames>=int(start))&(frames<=int(end))&positive
 hit=np.flatnonzero(inside)
 delay=float((frames[hit[0]]-int(start))*30) if len(hit) else np.nan
 return {'exact_onset_retained':exact,'burst_interval_detectable':bool(len(hit)),'delay_s':delay,'positive_samples':int(len(hit))}
def profile_comparison(ref_values,deg_values,ref_n,deg_n,ref_loci,deg_loci,min_n=10,min_loci=8):
 supported=(np.asarray(ref_n)>=min_n)&(np.asarray(deg_n)>=min_n)&(np.asarray(ref_loci)>=min_loci)&(np.asarray(deg_loci)>=min_loci)&np.isfinite(ref_values)&np.isfinite(deg_values)
 delta=np.asarray(deg_values,float)[supported]-np.asarray(ref_values,float)[supported]
 return {'supported_offsets':int(supported.sum()),'rmse_nm':float(np.sqrt(np.mean(delta**2))) if len(delta) else np.nan,'mae_nm':float(np.mean(np.abs(delta))) if len(delta) else np.nan,'support_mask':supported}
def preserve_original_missingness(original_valid,additional_removed):
 original=np.asarray(original_valid,dtype=bool);removed=np.asarray(additional_removed,dtype=bool)
 if original.shape!=removed.shape: raise ValueError('validity and removal masks must have matching shapes')
 return original & ~removed
def retention_metrics(frame_ref,frame_kept,trans_ref,trans_kept,spatial_ref,spatial_sampled,spatial_kept,additional_removed):
 return {'frame_row_retention':frame_kept/max(1,frame_ref),'transcription_observation_retention':trans_kept/max(1,trans_ref),'sampled_valid_spatial_observations':spatial_sampled,'retained_valid_spatial_observations':spatial_kept,'spatial_retention_vs_undegraded_reference':spatial_kept/max(1,spatial_ref),'additional_missing_fraction_conditional_on_temporal_sample':additional_removed/max(1,spatial_sampled)}
def reference_events(d):
 reg=pd.read_csv(P51/'candidate_event_register.csv')
 saved=pd.read_csv(P51/'reconstructed_burst_intervals.csv')
 interval_map={(k[0],k[1]):np.asarray(g.frame,dtype=int) for k,g in saved.groupby(KEY,sort=False)}
 pos=d[bool_calls(d.Pass_Filter)].groupby(KEY)[FRAME].max().to_dict()
 allframes=d.groupby(KEY)[FRAME].agg(['min','max']).to_dict('index')
 rows=[]
 for key,g in reg.groupby(KEY,sort=False):
  starts=sorted(g.start_frame.astype(int).tolist())
  fr=allframes[tuple(key)]
  for ix,start in enumerate(starts):
   upper=min(starts[ix+1]-1,int(fr['max'])) if ix+1<len(starts) else int(pos.get(tuple(key),start))
   saved_frames=interval_map.get(tuple(key),np.array([],dtype=int))
   inside=saved_frames[(saved_frames>=start)&(saved_frames<=upper)]
   end=int(inside.max()) if len(inside) else max(int(start),int(upper))
   verified=bool(len(inside)>0 and int(inside.min())==int(start))
   rows.append({'Batch':key[0],'Locus_ID':key[1],'event_id':f'{key[0]}|{key[1]}|{int(start)}','start_frame':int(start),'end_frame':end,'movie_first_frame':int(fr['min']),'movie_last_frame':int(fr['max']),'left_boundary':int(start)<=int(fr['min']),'right_boundary_censored':end>=int(fr['max']),'saved_interval_verified':verified,'full_window_eligible':bool(g.loc[g.start_frame.eq(start),'full_window_eligible'].iloc[0])})
 return pd.DataFrame(rows).sort_values(KEY+['start_frame']).reset_index(drop=True)
def effects_arrays(dist,valid,pf,active,codes,nl):
 ok=valid & np.isfinite(dist)
 pos=ok & pf; neg=ok & ~pf
 ps=np.bincount(codes,weights=np.where(pos,dist,0.),minlength=nl);pc=np.bincount(codes,weights=pos,minlength=nl)
 ns=np.bincount(codes,weights=np.where(neg,dist,0.),minlength=nl);nc=np.bincount(codes,weights=neg,minlength=nl)
 pair=(pc>0)&(nc>0);pdiff=ps[pair]/pc[pair]-ns[pair]/nc[pair]
 total=np.bincount(codes,weights=np.where(ok,dist,0.),minlength=nl);ct=np.bincount(codes,weights=ok,minlength=nl)
 lm=np.divide(total,ct,out=np.full(nl,np.nan),where=ct>0);a=active&np.isfinite(lm);i=(~active)&np.isfinite(lm)
 agap=np.nanmean(lm[a])-np.nanmean(lm[i]) if a.any() and i.any() else np.nan
 return {'paired_effect_nm':float(np.mean(pdiff)*1000) if len(pdiff) else np.nan,'paired_loci':int(pair.sum()),'active_effect_nm':float(agap*1000),'active_loci_retained':int(a.sum()),'inactive_loci_retained':int(i.sum()),'paired_mask':pair,'paired_values_um':pdiff,'locus_means_um':lm,'locus_active':active}
def temporal_audit(d,events):
 frames=d[FRAME].to_numpy(dtype=int); pf=bool_calls(d.Pass_Filter); active=bool_calls(d.Active_Transcribing)
 nrow=len(d);ntrans=int(d.Pass_Filter.notna().sum())
 groups=[(k,np.asarray(ix,dtype=int)) for k,ix in d.groupby(KEY,sort=False).indices.items()]
 groupmap={k:ix for k,ix in groups}; lastframe={k:int(frames[ix].max()) for k,ix in groups}
 rowmap={(d.Batch.iloc[i],d.Locus_ID.iloc[i],int(frames[i])):i for i in range(nrow)}
 base_valid=d[DIST].notna().to_numpy(); base_valid_n=int(base_valid.sum())
 codes=pd.factorize(pd.MultiIndex.from_frame(d[KEY]))[0];nl=int(codes.max()+1); locus_active=active[np.unique(codes,return_index=True)[1]]
 obs=[]; eventrows=[]; profiles=[]; profsummary=[]
 factors=[1,2,3,4,5,6,8,10]
 for sec in [30,60,90,120,150,180,240,300]:
  factor=sec//30
  for phase in range(factor):
   keep=sample_mask(frames,factor,phase)
   sample_index=np.flatnonzero(keep)
   smap={(d.Batch.iloc[i],d.Locus_ID.iloc[i],int(frames[i])):i for i in sample_index}
   sampled_pf=pf[keep]; sampled_dist=base_valid[keep]
   exact=detectable=0; delays=[]; event_to_detected={}
   for e in events.itertuples():
    key=(e.Batch,e.Locus_ID); onset=int(e.start_frame)
    exact_idx=smap.get((key[0],key[1],onset))
    locix=groupmap.get(key,np.array([],dtype=int)); event_idx=locix[keep[locix]]
    status=reference_event_status(onset,e.end_frame,frames[event_idx],pf[event_idx])
    exact_ok=status['exact_onset_retained']; det=status['burst_interval_detectable']; delay=status['delay_s']
    ix=locix[keep[locix] & (frames[locix]>=e.start_frame) & (frames[locix]<=e.end_frame) & pf[locix]].tolist()
    exact+=exact_ok;detectable+=det
    delays.append(delay)
    event_to_detected[e.event_id]={'exact':exact_ok,'detectable':det,'delay_s':delay,'positive_rows':ix}
    eventrows.append({'interval_seconds':sec,'phase_offset':phase,**e._asdict(),'exact_onset_retained':exact_ok,'burst_interval_detectable':det,'delay_to_first_sampled_positive_s':delay,'positive_samples_in_reference_interval':len(ix)})
   # count independent re-detections on each downsampled locus sequence
   detections=[]
   for key,ix in groups:
    take=ix[keep[ix]]
    if not len(take): continue
    # preserve original order; sampled frame IDs remain increasing
    locstarts=detect_sampled_starts(frames[take],pf[take])
    for st in locstarts:
     later=[x for x in locstarts if x>st]
     end=min(later)-1 if later else (int(frames[take][pf[take]].max()) if pf[take].any() else st)
     detections.append((key[0],key[1],st,end))
   # overlaps: re-detected candidate onset belongs to reference interval if it falls within its bounds.
   mapped={e.event_id:[] for e in events.itertuples()}; unmatched=[]
   for batch,locus,st,detend in detections:
    candidates=events[(events.Batch==batch)&(events.Locus_ID==locus)&(events.start_frame<=st)&(events.end_frame>=st)]
    if len(candidates):
     mapped[candidates.iloc[0].event_id].append(st)
    else: unmatched.append((batch,locus,st))
   detected_by_interval=[len(v) for v in mapped.values()]
   split=sum(x>1 for x in detected_by_interval)
   missed=sum(not v['detectable'] for v in event_to_detected.values())
   # One detected interval overlapping multiple reference intervals is a possible merge.
   merge=0
   for batch,locus,st,detend in detections:
    overlapped=events[(events.Batch==batch)&(events.Locus_ID==locus)&(events.end_frame>=st)&(events.start_frame<=detend)]
    if len(overlapped)>1: merge+=1
   effect=effects_arrays(d[DIST].to_numpy(),keep,pf,locus_active,codes,nl)
   obs.append({'interval_seconds':sec,'factor':factor,'phase_offset':phase,'frame_rows_reference':nrow,'retained_frame_rows':len(sample_index),'frame_row_retention':len(sample_index)/nrow,'transcription_observations_reference':ntrans,'retained_transcription_observations':int(d.Pass_Filter.iloc[sample_index].notna().sum()),'transcription_observation_retention':float(d.Pass_Filter.iloc[sample_index].notna().sum()/ntrans),'valid_spatial_reference':base_valid_n,'sampled_valid_spatial_observations':int(sampled_dist.sum()),'spatial_retention_vs_undegraded_reference':float(sampled_dist.sum()/base_valid_n),'conditional_extra_missing_fraction':0.0,'reference_events':len(events),'exact_reference_onsets_retained':exact,'exact_onset_retention':exact/max(1,len(events)),'reference_bursts_detectable':detectable,'reference_burst_detectability':detectable/max(1,len(events)),'mean_delay_s_detectable_bursts':float(np.nanmean(delays)) if np.isfinite(delays).any() else np.nan,'median_delay_s_detectable_bursts':float(np.nanmedian(delays)) if np.isfinite(delays).any() else np.nan,'independent_redetected_events':len(detections),'missed_reference_bursts':missed,'split_reference_bursts':split,'merge_detections_over_multiple_reference_bursts':merge,'unmatched_redetected_events':len(unmatched),**{k:v for k,v in effect.items() if k not in ['paired_mask','paired_values_um','locus_means_um','locus_active']}})
   # event-aligned profiles at all physical offsets on 30s grid; unobserved frames are not interpolated.
   for alignment,anchors in [('reference_onsets',[(e.Batch,e.Locus_ID,int(e.start_frame),e.event_id) for e in events.itertuples()]),('redetected_onsets',[(a,b,c,f'new|{a}|{b}|{c}') for a,b,c,_ in detections])]:
    for offset in range(-24,26):
     vals=[]; loci=set(); eventids=set()
     for batch,locus,anchor,eid in anchors:
      idx=smap.get((batch,locus,anchor+offset))
      if idx is not None and pd.notna(d.iloc[idx][DIST]):
       vals.append(float(d.iloc[idx][DIST]));loci.add((batch,locus));eventids.add(eid)
     profiles.append({'interval_seconds':sec,'phase_offset':phase,'alignment':alignment,'offset_frames_30s':offset,'offset_seconds':offset*30,'n_events':len(eventids),'n_loci':len(loci),'n_observations':len(vals),'mean_distance_nm':float(np.mean(vals)*1000) if vals else np.nan})
   # Reference full-cadence curve and degraded curve at common supported offsets, per anchor type.
   for alignment,anchors in [('reference_onsets',[(e.Batch,e.Locus_ID,int(e.start_frame),e.event_id) for e in events.itertuples()]),('redetected_onsets',[(a,b,c,f'new|{a}|{b}|{c}') for a,b,c,_ in detections])]:
    if not anchors: profsummary.append({'interval_seconds':sec,'phase_offset':phase,'alignment':alignment,'supported_offsets':0,'rmse_nm':np.nan,'mae_nm':np.nan});continue
    baseline=[];degraded=[]
    for offset in range(-24,26):
     bv=[];dv=[]
     for batch,locus,anchor,eid in anchors:
      ii=rowmap.get((batch,locus,anchor+offset))
      if ii is not None and pd.notna(d.iloc[ii][DIST]): bv.append(float(d.iloc[ii][DIST]))
      idx=smap.get((batch,locus,anchor+offset))
      if idx is not None and pd.notna(d.iloc[idx][DIST]):dv.append(float(d.iloc[idx][DIST]))
     # Use event and locus support; never interpolate.
     b_loci={(a,b) for a,b,anchor,_ in anchors if rowmap.get((a,b,anchor+offset)) is not None and pd.notna(d.iloc[rowmap[(a,b,anchor+offset)]][DIST])}
     d_loci={(a,b) for a,b,anchor,_ in anchors if smap.get((a,b,anchor+offset)) is not None and pd.notna(d.iloc[smap[(a,b,anchor+offset)]][DIST])}
     if len(bv)>=10 and len(b_loci)>=8 and len(dv)>=10 and len(d_loci)>=8:
      baseline.append(float(np.mean(bv)*1000));degraded.append(float(np.mean(dv)*1000))
    dd=np.asarray(degraded)-np.asarray(baseline)
    profsummary.append({'interval_seconds':sec,'phase_offset':phase,'alignment':alignment,'supported_offsets':len(dd),'rmse_nm':float(np.sqrt(np.mean(dd**2))) if len(dd) else np.nan,'mae_nm':float(np.mean(abs(dd))) if len(dd) else np.nan})
  # done phase loops
 pd.DataFrame(obs).to_csv(OUT/'temporal_retention_events.csv',index=False)
 pd.DataFrame(eventrows).to_csv(OUT/'reference_event_retention.csv',index=False)
 pd.DataFrame(profiles).to_csv(OUT/'event_aligned_profiles.csv',index=False)
 pd.DataFrame(profsummary).to_csv(OUT/'event_profile_comparison.csv',index=False)


def missingness_audit(d):
 frames=d[FRAME].to_numpy(int);pf=bool_calls(d.Pass_Filter);active_rows=bool_calls(d.Active_Transcribing)
 keys=pd.MultiIndex.from_frame(d[KEY]);codes,uni=pd.factorize(keys);nl=len(uni)
 first=np.unique(codes,return_index=True)[1];active=active_rows[first]
 dist=d[DIST].to_numpy(float);base=np.isfinite(dist);valid_idx=np.flatnonzero(base)
 groupidx=[np.flatnonzero(codes==c) for c in range(nl)]
 pair0=effects_arrays(dist,base,pf,active,codes,nl);base_eff=pair0['paired_effect_nm']
 baseline_pairs=pair0['paired_mask']
 baseline_pair_codes=np.flatnonzero(baseline_pairs)
 posbase=int(np.sum(base&pf));negbase=int(np.sum(base&~pf))
 def pick_weighted(rng,ix,w,k):
  if k<=0:return np.array([],dtype=int)
  w=np.asarray(w,float);w=np.maximum(w,1e-12)
  # Gumbel top-k gives reproducible probability-weighted sampling without replacement.
  score=np.log(w)+rng.gumbel(size=len(ix))
  return ix[np.argpartition(score,-k)[-k:]]
 def choose(scheme,frac,rng,beta=1.0):
  k=round(frac*len(valid_idx))
  if scheme=='uniform_random':return rng.choice(valid_idx,k,replace=False) if k else np.array([],int)
  if scheme=='end_weighted':
   rank=frames[valid_idx]-frames[valid_idx].min()+1
   return pick_weighted(rng,valid_idx,rank,k)
  if scheme=='activity_dependent':
   w=np.where(pf[valid_idx],4.0,1.0)
   return pick_weighted(rng,valid_idx,w,k)
  if scheme=='distance_dependent':
   z=(dist[valid_idx]-np.mean(dist[valid_idx]))/(np.std(dist[valid_idx])+1e-12)
   return pick_weighted(rng,valid_idx,np.exp(np.clip(beta*z,-20,20)),k)
  if scheme=='within_locus_block':
   dropped=[]
   for ix in groupidx:
    q=ix[base[ix]];m=round(frac*len(q))
    if m and len(q):
     start=int(rng.integers(0,len(q)-m+1));dropped.extend(q[start:start+m])
   return np.asarray(dropped,dtype=int)
  raise ValueError(scheme)
 def one(mask):
  eff=effects_arrays(dist,mask,pf,active,codes,nl)
  surviving_pair=np.flatnonzero(eff['paired_mask'])
  lockeep=np.bincount(codes,weights=mask.astype(int),minlength=nl)>0
  return eff,surviving_pair,lockeep
 rows=[]
 schemes=['uniform_random','within_locus_block','end_weighted','activity_dependent','distance_dependent']
 for scheme in schemes:
  for frac in [0,.05,.10,.20,.30,.40,.50]:
   for rep in range(100):
    rng=np.random.default_rng(stable_seed(f'5.2b-miss:{scheme}:{frac}:{rep}'))
    beta=1.0;drop=choose(scheme,frac,rng,beta);removed=np.zeros(len(base),dtype=bool);removed[drop]=True;mask=preserve_original_missingness(base,removed)
    e,pair,lkeep=one(mask)
    ppos=int(np.sum(mask&base&pf));pneg=int(np.sum(mask&base&~pf));removed=int(len(drop))
    active_ret=int(np.sum(lkeep&active));inactive_ret=int(np.sum(lkeep&~active))
    pair_active=int(np.sum(active[pair]));pair_inactive=int(np.sum(~active[pair]))
    rows.append({'scheme':scheme,'beta':beta if scheme=='distance_dependent' else np.nan,'target_extra_fraction':frac,'realization':rep,'available_spatial_before':len(valid_idx),'removed_additional':removed,'actual_extra_fraction':removed/max(1,len(valid_idx)),'retained_spatial_observations':int(mask.sum()),'spatial_retention_vs_reference':float(mask.sum()/base.sum()),'positive_spatial_retention':ppos/max(1,posbase),'negative_spatial_retention':pneg/max(1,negbase),'active_loci_retained':active_ret,'inactive_loci_retained':inactive_ret,'paired_loci_retained':len(pair),'fixed_reference_paired_loci_retained':len(set(pair)&set(baseline_pair_codes)),'active_share_paired_cohort':pair_active/max(1,len(pair)),'paired_effect_nm':e['paired_effect_nm'],'paired_effect_delta_nm':e['paired_effect_nm']-base_eff,'active_effect_nm':e['active_effect_nm'],'active_effect_delta_nm':e['active_effect_nm']-pair0['active_effect_nm'],'paired_effect_positive':bool(e['paired_effect_nm']>0)})
 miss=pd.DataFrame(rows);miss.to_csv(OUT/'missingness_realizations.csv',index=False)
 summary=miss.groupby(['scheme','target_extra_fraction'],dropna=False).agg(realizations=('realization','count'),realized_extra_fraction=('actual_extra_fraction','mean'),spatial_retention=('spatial_retention_vs_reference','mean'),positive_state_retention=('positive_spatial_retention','mean'),negative_state_retention=('negative_spatial_retention','mean'),active_loci_retained=('active_loci_retained','mean'),inactive_loci_retained=('inactive_loci_retained','mean'),paired_loci_retained=('paired_loci_retained','mean'),fixed_reference_pairs_retained=('fixed_reference_paired_loci_retained','mean'),paired_cohort_active_share=('active_share_paired_cohort','mean'),paired_effect_delta_nm=('paired_effect_delta_nm','mean'),paired_effect_mc_sd_nm=('paired_effect_delta_nm','std'),probability_paired_effect_positive=('paired_effect_positive','mean'),active_effect_delta_nm=('active_effect_delta_nm','mean')).reset_index()
 summary['paired_effect_mc_se_nm']=summary.paired_effect_mc_sd_nm/np.sqrt(summary.realizations)
 summary.to_csv(OUT/'missingness_summary.csv',index=False)
 # Signed and strength sensitivity for distance-weighted selection at 50% removal.
 sens=[]
 for beta in [-2,-1,-.5,.5,1,2]:
  for rep in range(100):
   rng=np.random.default_rng(stable_seed(f'5.2b-distance-beta:{beta}:{rep}'))
   drop=choose('distance_dependent',.5,rng,beta);removed=np.zeros(len(base),dtype=bool);removed[drop]=True;mask=preserve_original_missingness(base,removed)
   e,pa,_=one(mask)
   sens.append({'beta_per_zscore':beta,'target_fraction':.5,'realization':rep,'actual_fraction':len(drop)/len(valid_idx),'paired_effect_nm':e['paired_effect_nm'],'paired_effect_delta_nm':e['paired_effect_nm']-base_eff,'paired_effect_positive':e['paired_effect_nm']>0,'spatial_retention':mask.sum()/base.sum()})
 sensdf=pd.DataFrame(sens);sensdf.to_csv(OUT/'distance_missingness_direction_strength.csv',index=False)
 ss=sensdf.groupby('beta_per_zscore').agg(realizations=('realization','count'),mean_paired_effect_nm=('paired_effect_nm','mean'),sd_paired_effect_nm=('paired_effect_nm','std'),positive_effect_fraction=('paired_effect_positive','mean'),mean_actual_fraction=('actual_fraction','mean')).reset_index()
 ss['mc_se_paired_effect_nm']=ss.sd_paired_effect_nm/np.sqrt(ss.realizations)
 ss.to_csv(OUT/'distance_missingness_direction_strength_summary.csv',index=False)
 # Convergence trajectories use prefixes from one 1,000-draw stream per severe setting.
 conv=[]
 for scheme,beta in [('uniform_random',0),('distance_dependent',-2),('distance_dependent',2)]:
  vals=[]
  for rep in range(1000):
   rng=np.random.default_rng(stable_seed(f'5.2b-convergence:{scheme}:{beta}:{rep}'))
   drop=choose(scheme,.5,rng,beta if scheme=='distance_dependent' else 1.)
   removed=np.zeros(len(base),dtype=bool);removed[drop]=True;mask=preserve_original_missingness(base,removed)
   e,_,_=one(mask)
   vals.append(e['paired_effect_nm']-base_eff)
  for N in [100,250,500,1000]:
   v=np.asarray(vals[:N],float)
   conv.append({'scheme':scheme,'beta':beta,'fraction':.5,'N':N,'mean_paired_effect_delta_nm':float(np.nanmean(v)),'mc_sd_nm':float(np.nanstd(v,ddof=1)),'mc_se_nm':float(np.nanstd(v,ddof=1)/np.sqrt(N)),'positive_effect_realization_fraction':float(np.mean((v+base_eff)>0))})
 pd.DataFrame(conv).to_csv(OUT/'missingness_convergence.csv',index=False)


def combined_audit(d):
 frames=d[FRAME].to_numpy(int);pf=bool_calls(d.Pass_Filter);active_rows=bool_calls(d.Active_Transcribing)
 dist=d[DIST].to_numpy(float);base=np.isfinite(dist);base_n=int(base.sum());n=len(d);tobs=int(d.Pass_Filter.notna().sum())
 codes,uniq=pd.factorize(pd.MultiIndex.from_frame(d[KEY]));nl=len(uniq);active=active_rows[np.unique(codes,return_index=True)[1]]
 xyzcols=['Corrected_X_Distance_um','Corrected_Y_Distance_um','Corrected_Z_Distance_um']
 xyz=d[xyzcols].to_numpy(float);coord_valid=np.isfinite(xyz).all(axis=1)&base
 rows=[]
 for sec in [30,60,120,300]:
  factor=sec//30
  for sd in [0,50,100]:
   for miss in [0,.2,.4]:
    for rep in range(100):
     rng=np.random.default_rng(stable_seed(f'5.2b-combined:{sec}:{sd}:{miss}:{rep}'))
     phase=int(rng.integers(factor));keep=sample_mask(frames,factor,phase)
     idx=np.flatnonzero(keep);trans=int(d.Pass_Filter.iloc[idx].notna().sum())
     valid=base[keep].copy(); sampled_valid=int(valid.sum())
     dist_now=dist[keep].copy()
     coord=coord_valid[keep]
     if sd:
      perturb=rng.normal(0,sd/1000,size=(int(coord.sum()),3))
      xyznow=xyz[keep][coord]+perturb
      dist_now[coord]=np.linalg.norm(xyznow,axis=1)
     valid_idx=np.flatnonzero(valid);k=round(miss*len(valid_idx))
     drop_local=rng.choice(valid_idx,k,replace=False) if k else np.array([],int)
     additional=np.zeros(len(valid),dtype=bool);additional[drop_local]=True
     valid=preserve_original_missingness(valid,additional);dist_now[drop_local]=np.nan
     spatial_final=int(valid.sum())
     # Calculate effects over only the temporally sampled row subset; preserve grouped locus IDs.
     c=codes[keep];locus_active=active[np.unique(c,return_index=True)[0]]
     eff=effects_arrays(dist_now,valid,pf[keep],locus_active,c,int(c.max()+1))
     ret=retention_metrics(n,len(idx),tobs,trans,base_n,sampled_valid,spatial_final,k)
     rows.append({'interval_seconds':sec,'coordinate_noise_sd_nm_per_axis':sd,'target_conditional_extra_missing_fraction':miss,'realization':rep,'phase_offset':phase,'reference_frame_rows':n,'retained_frame_rows':len(idx),**ret,'reference_transcription_observations':tobs,'retained_transcription_observations':trans,'reference_valid_spatial_observations':base_n,'sampled_valid_spatial_before_extra_removal':sampled_valid,'paired_loci':eff['paired_loci'],'paired_effect_nm':eff['paired_effect_nm'],'active_effect_nm':eff['active_effect_nm']})
 x=pd.DataFrame(rows);x.to_csv(OUT/'combined_factorial_realizations.csv',index=False)
 metrics=['frame_row_retention','transcription_observation_retention','spatial_retention_vs_undegraded_reference','additional_missing_fraction_conditional_on_temporal_sample','retained_valid_spatial_observations','paired_loci','paired_effect_nm','active_effect_nm']
 g=x.groupby(['interval_seconds','coordinate_noise_sd_nm_per_axis','target_conditional_extra_missing_fraction'])
 summ=g[metrics].agg(['mean','std']).reset_index()
 summ.columns=['_'.join(str(y) for y in c if y!='') if isinstance(c,tuple) else c for c in summ.columns]
 summ['reps']=100
 for col in metrics:
  summ[col+'_mc_se']=summ[col+'_std']/np.sqrt(summ.reps)
 summ.to_csv(OUT/'combined_factorial_summary.csv',index=False)
 # Descriptive marginal main effects and two-way difference-in-differences, using cell means.
 main=[]
 for outcome in ['spatial_retention_vs_undegraded_reference_mean','paired_effect_nm_mean','active_effect_nm_mean','frame_row_retention_mean']:
  for factor,col in [('cadence','interval_seconds'),('coordinate_noise','coordinate_noise_sd_nm_per_axis'),('extra_missingness','target_conditional_extra_missing_fraction')]:
   means=summ.groupby(col)[outcome].mean();baseval=float(means.iloc[0])
   for level,val in means.items():main.append({'outcome':outcome,'factor':factor,'level':level,'marginal_mean':float(val),'difference_from_lowest_level':float(val-baseval)})
 pd.DataFrame(main).to_csv(OUT/'combined_factorial_marginal_effects.csv',index=False)
 contrasts=[]
 for outcome in ['spatial_retention_vs_undegraded_reference_mean','paired_effect_nm_mean','active_effect_nm_mean']:
  for a,acol,alow,ahigh in [('cadence','interval_seconds',30,300),('noise','coordinate_noise_sd_nm_per_axis',0,100),('missingness','target_conditional_extra_missing_fraction',0.,.4)]:
   for b,bcol,blow,bhigh in [('cadence','interval_seconds',30,300),('noise','coordinate_noise_sd_nm_per_axis',0,100),('missingness','target_conditional_extra_missing_fraction',0.,.4)]:
    if acol==bcol:continue
    levels={acol:[alow,ahigh],bcol:[blow,bhigh]}
    for fixed_col in set(['interval_seconds','coordinate_noise_sd_nm_per_axis','target_conditional_extra_missing_fraction'])-{acol,bcol}:
     fixed_level=sorted(summ[fixed_col].unique())[0]
     cells=summ[summ[fixed_col]==fixed_level].set_index([acol,bcol])[outcome]
     try:
      delta=(cells.loc[(ahigh,bhigh)]-cells.loc[(ahigh,blow)])-(cells.loc[(alow,bhigh)]-cells.loc[(alow,blow)])
      valcol=outcome
      secol=outcome.replace('_mean','_mc_se')
      sub=summ[summ[fixed_col]==fixed_level].set_index([acol,bcol])
      se=np.sqrt(sum(float(sub.loc[cell,secol])**2 for cell in [(ahigh,bhigh),(ahigh,blow),(alow,bhigh),(alow,blow)]))
      contrasts.append({'outcome':outcome,'factor_a':a,'factor_b':b,'fixed_factor':fixed_col,'fixed_level':fixed_level,'difference_in_differences':float(delta),'mc_se_difference_in_differences':float(se),'mc_ci95_low':float(delta-1.96*se),'mc_ci95_high':float(delta+1.96*se),'uncertainty_type':'Monte Carlo standard error; not biological sampling CI'})
     except KeyError:pass
 pd.DataFrame(contrasts).to_csv(OUT/'combined_factorial_interactions.csv',index=False)


def dependence_bootstrap_audit(d):
 frames=d[FRAME].to_numpy(int);pf=bool_calls(d.Pass_Filter);dist0=d[DIST].to_numpy(float)
 xyzcols=['Corrected_X_Distance_um','Corrected_Y_Distance_um','Corrected_Z_Distance_um'];xyz=d[xyzcols].to_numpy(float)
 groups=d.groupby(KEY,sort=False).indices
 def pair_table(dist,valid):
  vals=[]
  for key,ix0 in groups.items():
   ix=np.asarray(ix0);ok=valid[ix]&np.isfinite(dist[ix]);pos=ix[ok&pf[ix]];neg=ix[ok&~pf[ix]]
   if len(pos) and len(neg):
    vals.append({'Batch':key[0],'Locus_ID':key[1],'delta_um':float(np.mean(dist[pos])-np.mean(dist[neg]))})
  return pd.DataFrame(vals)
 scenarios=[('temporal_60s',60,0,0,0.),('temporal_300s',300,0,0,0.),('coordinate_noise_100nm',30,100,0,0.),('random_missing_40pct',30,0,0,.4),('combined_300s_100nm_40pct',300,100,0,.4)]
 out=[]
 for name,sec,noise,phase,miss in scenarios:
  factor=sec//30;keep=sample_mask(frames,factor,phase);d0=dist0.copy();valid=np.isfinite(d0)&keep
  rng=np.random.default_rng(stable_seed(f'5.2b-bootstrap:{name}'))
  cv=np.isfinite(xyz).all(axis=1)&valid
  if noise and cv.any():d0[cv]=np.linalg.norm(xyz[cv]+rng.normal(0,noise/1000,size=(int(cv.sum()),3)),axis=1)
  idx=np.flatnonzero(valid);k=round(miss*len(idx));drop=rng.choice(idx,k,replace=False) if k else np.array([],int);valid[drop]=False;d0[drop]=np.nan
  ref=pair_table(dist0,np.isfinite(dist0));deg=pair_table(d0,valid);both=ref.merge(deg,on=KEY,suffixes=('_reference','_degraded'))
  change=(both.delta_um_degraded-both.delta_um_reference).to_numpy()*1000
  batches=both.Batch.to_numpy();nboot=10000
  rr=np.random.default_rng(stable_seed(f'5.2b-paired-bootstrap:{name}'))
  draws=rr.choice(change,(nboot,len(change)),replace=True).mean(axis=1) if len(change) else np.array([])
  ci=np.quantile(draws,[.025,.975]) if len(draws) else [np.nan,np.nan]
  uniq=np.unique(batches);cr=np.random.default_rng(stable_seed(f'5.2b-batch-bootstrap:{name}'))
  bsum=np.array([change[batches==b].sum() for b in uniq]);bcount=np.array([np.sum(batches==b) for b in uniq])
  counts=cr.multinomial(len(uniq),np.full(len(uniq),1/len(uniq)),size=nboot)
  cd=(counts@bsum)/(counts@bcount)
  cci=np.quantile(cd,[.025,.975])
  out.append({'scenario':name,'interval_seconds':sec,'noise_sd_nm':noise,'additional_missing_fraction':miss,'reference_paired_loci':len(ref),'degraded_paired_loci':len(deg),'common_loci':len(change),'paired_effect_change_nm':float(np.mean(change)) if len(change) else np.nan,'locus_bootstrap_ci_low_nm':float(ci[0]),'locus_bootstrap_ci_high_nm':float(ci[1]),'locus_bootstrap_resamples':nboot,'batch_cluster_bootstrap_ci_low_nm':float(cci[0]),'batch_cluster_bootstrap_ci_high_nm':float(cci[1]),'batches_in_cluster_sensitivity':len(uniq),'batch_resamples':nboot})
 pd.DataFrame(out).to_csv(OUT/'dependence_aware_uncertainty.csv',index=False)


