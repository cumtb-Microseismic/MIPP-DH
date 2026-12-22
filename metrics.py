from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
FS=2000
GAP=20
GROUP=['source_index','station','phase']

def _dedup(frame):
    """Any higher-probability peak wins within <10 ms. Break ties by time."""
    peaks = frame.sort_values(['probability', 'peak_sample', 'start'],
                              ascending=[False, True, True], kind='mergesort')
    winners = []
    # Bins of width GAP admit at most one kept peak. Check its two neighbors.
    used = defaultdict(dict)
    for r in peaks.itertuples():
        group = used[(r.source_index, r.station, r.phase)]
        x = r.peak_sample
        k = x // GAP
        if k in group or x - group.get(k-1, x-GAP) < GAP or group.get(k+1, x+GAP) - x < GAP:
            continue
        group[k] = x
        winners.append(r.Index)
    return peaks.loc[winners].sort_values(GROUP + ['peak_sample']).reset_index(drop=True)

def merged(intervals):
 out=[]
 for a,b in sorted(intervals):
  a,b=int(a),int(b)
  if out and a<=out[-1][1]:out[-1][1]=max(out[-1][1],b)
  else:out.append([a,b])
 return out

def domains(events):
 return {int(sid):merged(zip(g.full_source_start_sample,g.full_source_stop_sample)) for sid,g in events.groupby('full_segment_id')}

def domain_mask(arrays,ids,domain):
 out=np.zeros(len(ids),bool);seg=arrays['segment_id'][ids];sample=arrays['sample_in_segment'][ids]
 for sid,spans in domain.items():
  take=np.where(seg==sid)[0]
  if not len(take):continue
  spans=np.asarray(spans,np.int64);at=np.searchsorted(spans[:,0],sample[take],side='right')-1
  out[take]=(at>=0)&(sample[take]<spans[np.maximum(at,0),1])
 return out

def match_references(refs,predictions,tolerance_ms=10):
 """Max cardinality then min absolute error; reference only enters evaluation."""
 reference=refs.copy().sort_values(['segment_id','receiver','phase_code','reference_sample_in_segment','pool_reference_id']).reset_index(drop=True)
 predictions=predictions.sort_values(['segment_id','receiver','phase_code','sample_in_segment','candidate_id']).reset_index(drop=True)
 assigned=np.full(len(reference),-1,np.int64);tol=tolerance_ms*FS/1000
 grouped={key:g for key,g in predictions.groupby(['segment_id','receiver','phase_code'],sort=False)}
 for key,g in reference.groupby(['segment_id','receiver','phase_code'],sort=False):
  pred=grouped.get(key)
  if pred is None:continue
  samples=pred.sample_in_segment.to_numpy();ids=pred.candidate_id.to_numpy();ref_samples=g.reference_sample_in_segment.to_numpy()
  edges=[];used=set()
  for i,sample in enumerate(ref_samples):
   a=np.searchsorted(samples,sample-tol,side='left');b=np.searchsorted(samples,sample+tol,side='right')
   for j in range(a,b):
    edges.append((i,int(ids[j]),1.+abs(samples[j]-sample)));used.add(int(ids[j]))
  if not edges:continue
  local=sorted(used);mapping={v:j for j,v in enumerate(local)};n=len(g);k=len(local)
  graph=coo_matrix(([e[2] for e in edges]+[1e9]*n,([e[0] for e in edges]+list(range(n)),[mapping[e[1]] for e in edges]+list(range(k,k+n)))),shape=(n,k+n)).tocsr()
  ii,jj=min_weight_full_bipartite_matching(graph)
  for i,j in zip(ii,jj):
   if j<k:assigned[g.index[i]]=local[j]
 assert len(set(assigned[assigned>=0]))==int((assigned>=0).sum())
 reference['candidate_id']=assigned;reference['matched']=assigned>=0
 reference['predicted_sample']=np.nan;reference['probability']=np.nan
 if reference.matched.any():
  selected=predictions.set_index('candidate_id').loc[assigned[assigned>=0]]
  reference.loc[reference.matched,'predicted_sample']=selected.sample_in_segment.to_numpy()
  reference.loc[reference.matched,'probability']=selected.probability.to_numpy()
 reference['error_ms']=(reference.predicted_sample-reference.reference_sample_in_segment)*1000/FS
 return reference

def first_lobes(wave):
    """Apply the historical raw_first_lobe witness to one set of 120-sample snippets."""
    wave_valid = np.isfinite(wave).all(axis=(1, 2))
    base = wave[:, :, :80]
    center = np.median(base, axis=2)
    sigma = 1.4826*np.median(abs(base-center[..., None]), axis=2).astype(np.float64)
    sigma = np.maximum(np.where(sigma < 1e-10, np.std(base, axis=2), sigma), 1e-10)
    onset = wave[:, :, 100:]-center[..., None]
    sign = np.zeros(center.shape, dtype=np.int8)
    count = np.zeros(center.shape, dtype=np.int8)
    latency = np.full(center.shape, np.nan, dtype=np.float64)
    snr = np.max(abs(onset), axis=2)/sigma
    for i in np.flatnonzero(wave_valid):
        for c in range(3):
            samples = onset[i, c]
            hits = np.flatnonzero(abs(samples) >= 3*sigma[i, c])
            if not len(hits):
                continue
            first = hits[0]
            polarity = np.sign(samples[first])
            stop = next((k for k in range(first+1, len(samples)) if np.sign(samples[k]) != polarity), len(samples))
            sign[i, c] = polarity
            count[i, c] = stop-first
            latency[i, c] = first*.5
            snr[i, c] = np.max(abs(samples[first:stop]))/sigma[i, c]
    assessable = wave_valid[:, None] & (count >= 2)
    return dict(sign=sign, snr=snr, count=count, latency=latency, assessable=assessable,
                strong=assessable & (snr >= 5), raw_context=wave_valid)
