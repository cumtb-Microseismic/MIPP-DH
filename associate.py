"""Compute the stage-wise AMBER to operator association from public sources."""
from collections import Counter
import zipfile
import numpy as np
import pandas as pd
from snell_fast import snell_times


def operator(work):
    points={}
    with zipfile.ZipFile(work/'locations.zip') as book:
        for path in book.namelist():
            if path.lower().endswith('.csv') and 'Stg ' in path:
                stage=int(path[-6:-4])
                tab=pd.read_csv(book.open(path),comment='#',skiprows=[1])
                utc=pd.to_datetime(tab.JobTime,format='%d:%m:%y:%H:%M:%S',utc=True)
                origins=utc.map(lambda dt:dt.timestamp()).to_numpy()+18000+tab.QC_LOC_T0
                for j,v in enumerate(tab.itertuples()):
                    points[stage,j]=(origins.iloc[j],v.QC_LOC_X*1200/3937,v.QC_LOC_Y*1200/3937,-v.QC_LOC_Z*.3048)
    if len(points)!=12095:
        raise ValueError('Unexpected operator archive')
    return points


def associate(work,refs):
    model=pd.read_csv(work/'MSEEL.Vmodel.csv')
    model.columns=model.columns.str.strip()
    tops=model.LayerTop.to_numpy(float)
    velocities=[model.VP.to_numpy(float),model.VS.to_numpy(float)]
    depths=1590.43116+np.arange(12)*30.48
    points=operator(work)
    times=pd.DataFrame([(s,j,v[0]) for (s,j),v in points.items()],columns=['stage','row','epoch'])
    proposed={}
    for event,group in refs.groupby('event_id'):
        first=group.iloc[0]
        stage=first.stage
        arrival=first.clock_ms/1000+group.seconds.to_numpy()
        ph=group.phase_code.to_numpy()
        if not (ph==0).any():
            continue
        anchor=np.median(arrival[ph==0])
        subset=times[(times.stage==stage)&times.epoch.between(anchor-.700,anchor-.005)]
        candidates=[]
        for k in subset.itertuples():
            origin,x,y,z=points[stage,k.row]
            radius=np.hypot(x-1833288.7*1200/3937,y-404245.6*1200/3937)
            try:
                tt=np.stack([snell_times(radius,z,depths,tops,v).ravel() for v in velocities])
            except ValueError:
                continue
            residual=arrival-origin-tt[ph,group.receiver.to_numpy()-1]
            candidates.append((1000*np.sqrt(np.mean(residual**2)),k.row))
        candidates.sort()
        if candidates and candidates[0][0]<=12 and (len(candidates)==1 or candidates[1][0]-candidates[0][0]>=5):
            proposed[event]=(stage,candidates[0][1])
    counts=Counter(proposed.values())
    return {k:v for k,v in proposed.items() if counts[v]==1}
