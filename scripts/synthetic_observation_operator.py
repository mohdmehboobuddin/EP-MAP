"""Shared synthetic observation degradation operators for Phase 5.4."""
from __future__ import annotations
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from synthetic_benchmark_preliminary_generation import named_seed

def build_conditions(settings):
    unique={}
    def add(cadence,noise,missing,tau,tags,pattern='uniform'):
        key=(int(cadence),float(noise),float(missing),float(tau),str(pattern))
        if key not in unique:unique[key]={'cadence_s':key[0],'noise_sd_nm_per_axis':key[1],'extra_missing_fraction':key[2],'reporter_tau_s':key[3],'missingness_pattern':key[4],'condition_tags':set()}
        unique[key]['condition_tags'].update(tags)
    add(1,0,0,60,['tier2_high_information'])
    for x in settings['observation_conditions']['cadence_seconds']:add(x,0,0,60,['cadence_axis'])
    for x in settings['observation_conditions']['coordinate_noise_sd_nm_per_axis']:add(1,x,0,60,['coordinate_noise_axis'])
    for x in settings['observation_conditions']['additional_spatial_missingness']:add(1,0,x,60,['missingness_axis'])
    for x in settings['observation_conditions']['reporter_persistence_seconds']:add(1,0,0,x,['reporter_persistence_axis'])
    for c in settings['observation_conditions']['combined_cadence_seconds']:
        for n in settings['observation_conditions']['combined_coordinate_noise_sd_nm_per_axis']:
            for m in settings['observation_conditions']['combined_additional_spatial_missingness']:add(c,n,m,60,['combined_grid'])
    add(30,0,.2,60,['structured_missingness'],'within_locus_block')
    add(30,0,.2,60,['structured_missingness'],'window_ends')
    rows=[]
    for i,(_,v) in enumerate(sorted(unique.items())):
        v['condition_id']=f'COND{i:03d}';v['condition_tags']='|'.join(sorted(v['condition_tags']));rows.append(v)
    return rows

def apply_observation(base,condition,group_key,master_seed=41769):
    cadence=int(condition['cadence_s']);duration=int(round(float(base['timestamps_s'][-1])));idx=np.arange(0,duration+1,cadence,dtype=int)
    if idx[-1]!=duration or np.any(np.diff(idx)!=cadence):raise ValueError('cadence must align to actual simulated timestamps')
    xyz=np.asarray(base['xyz_um'][idx],float).copy();nframe,nlocus=xyz.shape[:2]
    rng=np.random.default_rng(named_seed(f'{group_key}|{condition["condition_id"]}|spatial_operator',master_seed))
    valid=np.isfinite(xyz).all(axis=2)
    sd=float(condition['noise_sd_nm_per_axis'])/1000.
    if sd>0:xyz[valid]+=rng.normal(0,sd,size=(int(valid.sum()),3))
    extra=float(condition['extra_missing_fraction']);pattern=condition.get('missingness_pattern','uniform')
    if not 0<=extra<1:raise ValueError('additional missing fraction must be in [0,1)')
    if extra>0 and pattern=='uniform':
        remove=(rng.random(valid.shape)<extra)&valid
        xyz[remove]=np.nan
    elif extra>0 and pattern=='within_locus_block':
        for j in range(nlocus):
            available=np.flatnonzero(valid[:,j]);k=min(len(available),int(round(extra*len(available))))
            if k:
                starts=np.arange(0,max(1,nframe-k+1));start=int(rng.choice(starts));remove_ix=np.arange(start,min(nframe,start+k))
                xyz[remove_ix,j]=np.nan
    elif extra>0 and pattern=='window_ends':
        k=min(nframe,int(round(extra*nframe)));left=k//2;right=k-left
        if left:xyz[:left]=np.nan
        if right:xyz[nframe-right:]=np.nan
    elif pattern not in ('uniform','within_locus_block','window_ends'):
        raise ValueError(f'unknown missingness pattern {pattern}')
    # Reporter is recalculated from the exact same initiation event list at the selected tau,
    # then sampled at those same observed timestamps. It is never resimulated from latent states.
    tau=float(condition['reporter_tau_s'])
    sig=np.asarray(base['reporter'][tau][idx],float).copy()
    calls=(sig>=float(base.get('threshold',.5)))
    promoter=np.asarray(base['tier1']['promoter_state'][idx],np.int8)
    counts=np.asarray(base['tier1']['initiation_counts_per_second'][idx],np.int16)
    return {'xyz_um':xyz,'signal':sig,'calls':calls,'promoter':promoter,'init_counts':counts,
       'timestamps_s':idx.astype(float),'frame_rows':int(nframe*nlocus),'transcription_records':int(calls.size),
       'valid_spatial_observations':int(np.isfinite(xyz).all(axis=2).sum()),'n_loci':nlocus,
       'realized_additional_missing_fraction':float(1-np.isfinite(xyz).all(axis=2).sum()/max(valid.sum(),1))}
