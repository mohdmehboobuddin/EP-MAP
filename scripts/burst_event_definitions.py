"""Timestamp-aware burst detection with explicit interval termination and censoring."""
from __future__ import annotations
import numpy as np

def detect_bursts(frames, times_s, calls, cadence_s=30.0, antecedent_negatives=3):
    f=np.asarray(frames,float); t=np.asarray(times_s,float); c=np.asarray(calls,dtype=object)
    if not (len(f)==len(t)==len(c)): raise ValueError('frames, times and calls must align')
    if len(t)==0:return []
    order=np.argsort(t,kind='stable');f=f[order];t=t[order];c=c[order]
    norm=[]
    for x in c:
        if x is None or (isinstance(x,float) and np.isnan(x)):norm.append(None)
        else:norm.append(bool(x))
    starts=[]
    for i in range(antecedent_negatives,len(t)):
        if norm[i] is not True:continue
        prev=range(i-antecedent_negatives,i)
        if all(norm[j] is False for j in prev) and np.allclose(np.diff(t[i-antecedent_negatives:i+1]),cadence_s,rtol=0,atol=1e-6): starts.append(i)
    events=[]
    boundaries=[]
    if norm[0] is True: boundaries.append(('left_censored',0))
    for s in starts:boundaries.append(('detected',s))
    boundaries.sort(key=lambda x:x[1])
    for j,(kind,s) in enumerate(boundaries):
        next_start=boundaries[j+1][1] if j+1<len(boundaries) else len(t)
        pos=[i for i in range(s,next_start) if norm[i] is True]
        if not pos:continue
        e=pos[-1]
        # A later observed negative closes the event; absent tail observations do not.
        tail=norm[e+1:]
        right_censored=not any(x is False for x in tail)
        duration=float(t[e]-t[s]+cadence_s)
        events.append({'start_index':int(s),'end_index':int(e),'onset_detected':kind=='detected','left_censored':kind=='left_censored','right_censored':bool(right_censored),'start_frame':int(f[s]),'end_frame':int(f[e]),'start_time_s':float(t[s]),'end_time_s':float(t[e]),'duration_s':duration,'positive_observations':int(sum(norm[x] is True for x in range(s,e+1))),'valid_observations':int(sum(norm[x] is not None for x in range(s,e+1))),'internal_negative_observations':int(sum(norm[x] is False for x in range(s,e+1)))})
    return events

def summarize_bursts(events):
    detected=[e for e in events if e['onset_detected']]
    uncensored=[e for e in detected if not e['right_censored']]
    durations=np.array([e['duration_s'] for e in uncensored],float)
    starts=np.array([e['start_time_s'] for e in detected],float)
    ibi=np.diff(starts) if len(starts)>1 else np.array([],float)
    return {'candidate_onsets':len(detected),'left_censored_intervals':sum(e['left_censored'] for e in events),'right_censored_detected_intervals':sum(e['right_censored'] for e in detected),'uncensored_duration_n':int(len(durations)),'duration_quantiles_s':{str(q):float(np.quantile(durations,q)) for q in [0,.25,.5,.75,1]} if len(durations) else {},'duration_mean_s':float(durations.mean()) if len(durations) else None,'interburst_quantiles_s':{str(q):float(np.quantile(ibi,q)) for q in [0,.25,.5,.75,1]} if len(ibi) else {},'interburst_n':int(len(ibi))}

def original_interval_summaries(frames,times_s,calls,cadence_s=30.0):
    """Phase 5.3's prior next-onset-minus-one interval length, retained for comparison only."""
    events=detect_bursts(frames,times_s,calls,cadence_s)
    out=[]
    detected=[e for e in events if e['onset_detected']]
    for i,e in enumerate(detected):
        if i+1<len(detected):end_time=detected[i+1]['start_time_s']-cadence_s
        else:end_time=e['end_time_s']
        out.append({'start_time_s':e['start_time_s'],'original_interval_duration_s':float(end_time-e['start_time_s']+cadence_s),'corrected_duration_s':e['duration_s'],'trailing_inactive_inflation_s':float(max(0,end_time-e['end_time_s'])),'right_censored':e['right_censored']})
    return out
