"""Exact horizontally layered transmission, Newton safeguarded by a bracket.

The velocity-space validator must ensure transmission is the first arrival.
Units: m and s. No event catalogue, pick file, or coordinates are loaded here.
"""
from __future__ import annotations
import numpy as np


def snell_times(radius_m,source_depth_m,receiver_depth_m,tops_m,velocity_m_s,
                return_derivatives=False,log_velocity_design=None):
    """Return T or a derivative dictionary, arrays shaped (..., n_receivers).

    Radius and source depth broadcast. log_velocity_design, if supplied, is
    d(log v_layer)/d(parameter), shaped (n_layers,n_parameters). Derivatives
    use Fermat's envelope theorem, so no finite-difference ray retracing.
    """
    radius,depth=np.broadcast_arrays(np.atleast_1d(radius_m).astype(float),np.atleast_1d(source_depth_m).astype(float))
    shape=radius.shape
    r=radius.ravel()[:,None]
    z=depth.ravel()[:,None]
    rec=np.asarray(receiver_depth_m,float)[None,:]
    tops=np.asarray(tops_m,float);v_all=np.asarray(velocity_m_s,float)
    if np.any(r<0) or np.any(v_all<=0) or np.any(np.diff(tops)<=0):raise ValueError('Invalid radius, velocity or layer tops.')
    if len(tops)!=len(v_all):raise ValueError('Layer arrays differ in length.')
    bottoms=np.r_[tops[1:],np.inf]
    h_all=np.maximum(0.,np.minimum(np.maximum(z,rec)[...,None],bottoms)-np.maximum(np.minimum(z,rec)[...,None],tops))
    if not np.allclose(h_all.sum(-1),abs(z-rec),atol=1e-8):raise ValueError('Model does not cover endpoints.')
    if np.any(h_all.sum(-1)<=0):raise ValueError('Same-depth endpoints need explicit branch handling.')
    # Repeated rows in the lower halfspace are one physical layer. Merge them
    # during ray solving, retaining original intervals for parameter derivatives.
    merged_starts=np.r_[0,np.flatnonzero(np.diff(v_all)!=0)+1]
    h_merged=np.add.reduceat(h_all,merged_starts,axis=-1)
    v_merged=v_all[merged_starts]
    used=np.any(h_merged>0,axis=(0,1))
    h=h_merged[...,used];v=v_merged[used]
    vmax=np.max(np.where(h>0,v,0.),axis=-1)
    scale=v/vmax[...,None]
    lower=np.zeros_like(vmax)
    upper=np.full_like(vmax,1.-1e-13)
    u=np.minimum(upper,r/np.hypot(r,z-rec))
    iterations=np.zeros_like(vmax,dtype=np.int16)
    tolerance_m=1e-7
    for iteration in range(24):
        c2=np.maximum(1e-26,1-(u[...,None]*scale)**2)
        c=np.sqrt(c2)
        distance=np.sum(h*u[...,None]*scale/c,axis=-1)
        residual=distance-r
        active=abs(residual)>tolerance_m
        if not np.any(active):break
        iterations[active]+=1
        derivative=np.sum(h*scale/(c2*c),axis=-1)
        lower=np.where(active&(residual<0),u,lower)
        upper=np.where(active&(residual>0),u,upper)
        trial=u-residual/derivative
        interior=np.isfinite(trial)&(trial>lower)&(trial<upper)
        trial=np.where(interior,trial,.5*(lower+upper))
        u=np.where(active,trial,u)
        if iteration>=4 and np.count_nonzero(active)<.02*active.size:
            # A handful of grazing rays must not force every already converged
            # ray through another dozen large-array operations.
            hs=h[active];sc=scale[active]
            rs=np.broadcast_to(r,vmax.shape)[active]
            us=u[active];los=lower[active];his=upper[active]
            extra=np.zeros(len(us),np.int16)
            for _ in range(24):
                cs2=np.maximum(1e-26,1-(us[:,None]*sc)**2);cs=np.sqrt(cs2)
                fs=np.sum(hs*us[:,None]*sc/cs,axis=1)-rs
                todo=abs(fs)>tolerance_m
                if not np.any(todo):break
                extra[todo]+=1
                ds=np.sum(hs*sc/(cs2*cs),axis=1)
                los=np.where(todo&(fs<0),us,los);his=np.where(todo&(fs>0),us,his)
                trial=us-fs/ds
                interior=np.isfinite(trial)&(trial>los)&(trial<his)
                us=np.where(todo,np.where(interior,trial,.5*(los+his)),us)
            u[active]=us;iterations[active]+=extra
            break
    c=np.sqrt(np.maximum(1e-26,1-(u[...,None]*scale)**2))
    residual=np.sum(h*u[...,None]*scale/c,axis=-1)-r
    fallback=abs(residual)>tolerance_m
    if np.any(fallback):
        hs=h[fallback];sc=scale[fallback];rs=np.broadcast_to(r,vmax.shape)[fallback]
        lo=np.zeros_like(rs);hi=np.full_like(rs,1.-1e-13)
        for _ in range(60):
            mid=.5*(lo+hi)
            cs=np.sqrt(np.maximum(1e-26,1-(mid[:,None]*sc)**2))
            xs=np.sum(hs*mid[:,None]*sc/cs,axis=-1)
            hi=np.where(xs>rs,mid,hi);lo=np.where(xs<=rs,mid,lo)
        u[fallback]=.5*(lo+hi)
        iterations[fallback]+=60
    p=u/vmax
    c=np.sqrt(np.maximum(1e-26,1-(p[...,None]*v)**2))
    pieces=h/(v*c)
    total=pieces.sum(-1)
    if not return_derivatives:return total.reshape(shape+(rec.shape[1],))
    distance=np.sum(h*p[...,None]*v/c,axis=-1)
    final_residual=abs(distance-r)
    if np.max(final_residual)>1e-5:raise RuntimeError('Ray solve failed its horizontal-distance check.')
    source_index=np.searchsorted(tops,depth.ravel(),side='right')-1
    source_v=v_all[source_index][:,None]
    q=np.sqrt(np.maximum(0.,1/source_v**2-p*p))*np.sign(z-rec)
    dxdp=np.sum(h*v/c**3,axis=-1)
    half_p_over_r=np.divide(p,2*r,out=np.zeros_like(p),where=r>0)
    limiting=1/(2*np.sum(h*v,axis=-1))
    half_p_over_r=np.where(r>0,half_p_over_r,limiting)
    result=dict(times_s=total.reshape(shape+(rec.shape[1],)),dT_dr=p.reshape(shape+(rec.shape[1],)),dT_dz=q.reshape(shape+(rec.shape[1],)),dT_dradius_squared=half_p_over_r.reshape(shape+(rec.shape[1],)),dR_dp=dxdp.reshape(shape+(rec.shape[1],)),iteration_count=iterations.reshape(shape+(rec.shape[1],)),fallback_count=int(fallback.sum()),maximum_horizontal_residual_m=float(final_residual.max()))
    original_used=np.any(h_all>0,axis=(0,1))
    original_indices=np.flatnonzero(original_used)
    original_v=v_all[original_used]
    original_pieces=h_all[...,original_used]/(original_v*np.sqrt(np.maximum(1e-26,1-(p[...,None]*original_v)**2)))
    if log_velocity_design is not None:
        design=np.asarray(log_velocity_design,float)
        if design.shape[0]!=len(v_all):raise ValueError('Design matrix needs one row per original layer.')
        jac=-np.einsum('nrl,lp->nrp',original_pieces,design[original_used],optimize=True)
        result['dT_dparameters']=jac.reshape(shape+(rec.shape[1],design.shape[1]))
    else:
        result['active_layer_indices']=original_indices
        result['dT_dlog_velocity_active_layers']=-original_pieces.reshape(shape+(rec.shape[1],len(original_indices)))
    return result


def phase_times(radius_m,source_depth_m,receiver_depth_m,model,phase='P',**kwargs):
    """DataFrame convenience wrapper; same output contract as snell_times."""
    return snell_times(radius_m,source_depth_m,receiver_depth_m,-model.Top.to_numpy(float),model['Vp' if phase=='P' else 'Vs'].to_numpy(float),**kwargs)
