"""One-to-one matching and unscreened component-wise first-motion verification."""
import argparse, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from infer import POL, KEYS, decode
from fetch import windows, ROOT
from metrics import _dedup, domain_mask, domains, match_references, first_lobes
from calibration import NEZ


def references(work):
    catalog=pd.read_csv(work/'MSEEL_3H.Catalog.csv')
    idx=pd.read_csv(ROOT/'index.csv')
    entries=catalog.iloc[idx.catalog_row].reset_index(drop=True)
    idx['event_id']=entries.EventID.str.lower()
    idx['full_segment_id']=idx.segment
    idx['full_source_start_sample']=idx.offset
    idx['full_source_stop_sample']=idx.offset+idx.length
    refs=[]
    for code,phase in enumerate('PS'):
        for rec in range(1,13):
            seconds=pd.to_numeric(entries['T'+phase+str(rec)],errors='coerce')
            use=(seconds>=0)&(seconds*2000<idx.length)
            ref=idx.loc[use,['event_id','segment','stage','clock_ms']].rename(columns={'segment':'segment_id'})
            ref['seconds']=seconds[use]
            ref['file']=entries.DataFile[use]
            ref['receiver']=rec
            ref['phase']=phase
            ref['phase_code']=code
            ref['pool_reference_id']=ref.event_id+f'|G{rec:02d}|{phase}'
            ref['reference_sample_in_segment']=(idx.offset+seconds*2000)[use]
            refs.append(ref)
    return pd.concat(refs,ignore_index=True),domains(idx)


def candidates(work,dom):
    blocks=[np.load(work/'pred'/('%04d.npy'%row['i']),allow_pickle=False) for row in windows()]
    frame=pd.DataFrame(np.concatenate(blocks),columns=KEYS+['probability','start']+POL)
    for key in KEYS+['start']:
        frame[key]=frame[key].astype('int64')
    frame=frame.drop_duplicates(KEYS+['start']).reset_index(drop=True)
    rename=dict(zip(KEYS,['source_index','station','phase','peak_sample']))
    frame=_dedup(frame.rename(columns=rename)).rename(columns={v:k for k,v in rename.items()})
    ok=domain_mask({k:frame[k].to_numpy() for k in KEYS},np.arange(len(frame)),dom)
    frame=frame.loc[ok].sort_values(KEYS).reset_index(drop=True)
    frame['candidate_id']=np.arange(len(frame))
    return frame


def waveform(work, rows):
    snippets=np.full((len(rows),3,120),np.nan,dtype='f4')
    anchor=np.rint(rows.reference_sample_in_segment.to_numpy()).astype('int64')
    rec=rows.receiver.to_numpy()-1
    seg=rows.segment_id.to_numpy()
    for b in windows():
        ids=np.flatnonzero((seg==b['segment']) & (anchor>=b['start']) & (anchor<b['stop']))
        if not len(ids):
            continue
        wave=decode(b,(work/'raw'/('%04d.bin'%b['i'])).read_bytes())
        for i in ids:
            j=anchor[i]-b['origin']
            snippets[i]=wave[rec[i],:,j-100:j+20]
    if not np.isfinite(snippets).all():
        raise ValueError('Incomplete waveform coverage')
    lobe=first_lobes(snippets)
    return lobe['strong'].all(1),lobe['sign']


def geometry(work,rows):
    from associate import operator
    points={k:np.asarray(v[1:]) for k,v in operator(work).items()}
    angles=np.deg2rad([172.6,-46.69,76.54,-97.41,9.57,51.29,125.87,104.23,0.,114.92,30.76,-137.01])
    proj=np.zeros((len(rows),3))
    for i,p in enumerate(rows.itertuples()):
        k=p.receiver-1
        if k==8 or p.location_row<0:
            continue
        rx=np.array([1833288.7*1200/3937,404245.6*1200/3937,1590.43116+k*30.48])
        u=(rx-points[p.stage_idx,p.location_row])*[1,1,-1]
        d=u/np.linalg.norm(u)
        c,s=np.cos(angles[k]),np.sin(angles[k])
        q=np.array([[c,s,0],[s,-c,0],[0,0,1]])
        proj[i]=(np.asarray(NEZ[k])@(q.T@d[[1,0,2]]))[[1,0,2]]
    return (np.abs(proj)>=.05).all(1),np.sign(proj)


def evaluate(work):
    ref,dom=references(work)
    peaks=candidates(work,dom)
    peaks.to_csv(work/'picks.csv',index=False)
    m=match_references(ref,peaks)
    m.to_csv(work/'matched.csv',index=False)
    counts=m.groupby('event_id').matched.sum()
    out=dict(events=len(counts),at_least_four=int((counts>=4).sum()),at_least_one=int((counts>=1).sum()))
    both=m[m.matched].groupby('event_id').phase.nunique()
    out['four_with_both']=int(((counts>=4)&(both==2)).sum())
    out['files']=int(ref.file.nunique())
    out['pooled_precision']=float(m.matched.sum()/len(peaks))
    for phase in 'PS':
        part=m[m.phase==phase]
        n=int((peaks.phase_code=='PS'.index(phase)).sum())
        hits=int(part.matched.sum())
        out[phase]=dict(peaks=n,references=len(part),matched=hits,mae_ms=float(part.error_ms.abs().mean()),
                        precision=hits/n,recall=hits/len(part))
    print(out,flush=True)
    from associate import associate
    links=associate(work,ref)
    out['unique_pairs']=len(links)
    print('Unique associations',len(links),flush=True)
    m[['stage_idx','location_row']]=[links.get(k,(-1,-1)) for k in m.event_id]
    p=m[m.matched & (m.phase=='P')].merge(peaks[['candidate_id']+POL],on='candidate_id',validate='1:1')
    prob=np.nanmean(p[POL].to_numpy().reshape(-1,3,3),axis=2)
    pred=np.where(prob>=.5,1,-1)
    ok,sign=waveform(work,p)
    valid,ray=geometry(work,p)
    same=(pred==sign).all(1)
    relative=((pred[:,:2]*pred[:,2:])==(ray[:,:2]*ray[:,2:])).all(1)
    out['waveform']=[int((same & ok).sum()),int(ok.sum())]
    out['geometry']=[int((relative & valid).sum()),int(valid.sum())]
    for j,c in enumerate('ENZ'):
        p['predicted_'+c]=pred[:,j]
        p['mean_probability_'+c]=prob[:,j]
    p['clear_3c']=ok
    p['wave_agreement']=same & ok
    p['geometry_available']=valid
    p['relative_agreement']=relative & valid
    p.to_csv(work/'polarity.csv',index=False)
    (work/'metrics.json').write_text(json.dumps(out,indent=2,allow_nan=False))
    print(json.dumps(out,indent=2))
    return out


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work',type=Path,default=Path('work'))
    evaluate(cli.parse_args().work)
