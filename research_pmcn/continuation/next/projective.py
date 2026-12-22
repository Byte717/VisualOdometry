"""Robust camera estimation from one image and known digital crop transforms."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PointView:
    xyz: np.ndarray
    valid: np.ndarray
    # Fraction of original sensor width/height retained after a centred crop.
    crop_xy: tuple[float, float]
    full_aspect: float


def coordinates(view):
    """Pixel-centre coordinates relative to the reference image width."""
    h,w = view.valid.shape
    yy,xx = np.mgrid[:h,:w]
    return np.stack((((xx+.5)/w-.5)*view.crop_xy[0],
                     ((yy+.5)/h-.5)*view.crop_xy[1]/view.full_aspect),axis=-1)


def solve_linked(views, max_points=4200, focal_prior=None):
    """Solve f*P_xy - r*t_i = r*P_z for a shared f and view-wise z-shifts.

    Focal length is in units of original image width, and r is a centred
    reference-image pixel coordinate in the same units. This model assumes
    square pixels and a centred principal point. Labels play no role.
    """
    width=len(views)+1
    observations=[]
    values=[]
    for i,view in enumerate(views):
        uv=coordinates(view).reshape(-1,2)
        xyz=view.xyz.reshape(-1,3)
        good=view.valid.ravel() & np.isfinite(xyz).all(1) & (np.linalg.norm(uv,axis=-1)>.025)
        idx=np.flatnonzero(good)
        if len(idx)<80:
            raise ValueError('Insufficient masked rays for the focal/shift solve')
        idx=idx[np.linspace(0,len(idx)-1,min(max_points,len(idx))).astype(int)]
        ray=uv[idx].astype(np.float64)
        P=xyz[idx].astype(np.float64)
        scale=max(.015,np.quantile(P[:,2],.75)-np.quantile(P[:,2],.25))
        A=np.zeros((2*len(idx),width))
        A[:,0]=(P[:,:2]/scale).ravel()
        A[:,i+1]=(-ray/scale).ravel()
        b=(ray*P[:,2,None]/scale).ravel()
        observations.append(A)
        values.append(b)
    A=np.concatenate(observations)
    b=np.concatenate(values)
    weights=np.ones(len(b),dtype=np.float64)
    if focal_prior is not None:
        strength=.06*len(b)
        prior_A=np.zeros((1,width))
        prior_A[0,0]=np.sqrt(strength)
        prior_y=np.array([float(focal_prior)*np.sqrt(strength)])
    for _ in range(7):
        W=np.sqrt(weights)
        X=A*W[:,None]
        Y=b*W
        if focal_prior is not None:
            X=np.r_[X,prior_A]
            Y=np.r_[Y,prior_y]
        parameters,_,rank,_=np.linalg.lstsq(X,Y,rcond=None)
        error=np.abs(b-np.einsum('ni,i->n',A,parameters))
        # Per-coordinate Huber weighting preserves broad spatial support.
        weights=np.minimum(1.,max(.0015,2.4*np.median(error))/(error+1e-8))
    f=float(parameters[0])
    if rank<width or not .15<=f<=5.0:
        raise ValueError(f'Linked focal solve is ill-posed (rank={rank}, f={f:.3f})')
    return f,parameters[1:],float(np.median(error))


def metric_only_response(unknown, recalibrated, common):
    """Reuse relative shape and apply only the camera-induced metric change."""
    mask=common & np.isfinite(unknown) & np.isfinite(recalibrated) & (unknown>0) & (recalibrated>0)
    if not mask.any():
        raise ValueError('Empty shared model support')
    delta=np.log(recalibrated[mask].astype(np.float64))-np.log(unknown[mask].astype(np.float64))
    return float(delta.mean())


def centered_crop(image, fraction):
    h,w=image.shape[:2]
    hh=max(2,round(h*fraction))
    ww=max(2,round(w*fraction))
    hh+=((h-hh)%2)
    ww+=((w-ww)%2)
    y,x=(h-hh)//2,(w-ww)//2
    return np.ascontiguousarray(image[y:y+hh,x:x+ww]),(ww/w,hh/h)
