"""Unseen curved-object renderer for a fixed procedural confirmation panel."""

import numpy as np

from .adversarial import HEIGHT, WIDTH, render


def curved(seed, cell):
    image,logz=render(seed,cell)
    rng=np.random.default_rng(seed)
    lo,hi=.73,1.05
    if cell in ('wide','wide_deep'):
        lo,hi=.46,.68
    elif cell=='extreme_fov':
        lo,hi=.34,.44
    fx=WIDTH*rng.uniform(lo,hi)
    eye=rng.uniform(1.20,1.70)
    far=rng.uniform(12.,22.) if cell in ('deep','wide_deep','deep_relayout') else rng.uniform(5.,9.)
    _=rng.uniform(2.2,4.6)
    cy=HEIGHT/2+rng.uniform(-.08,.08)*HEIGHT
    cx=WIDTH/2+rng.uniform(-.08,.08)*WIDTH
    yy,xx=np.mgrid[:HEIGHT,:WIDTH]+.5
    rays=np.stack(((xx-cx)/fx,(yy-cy)/fx,np.ones_like(xx)),axis=-1)
    direction=rays/np.linalg.norm(rays,axis=-1,keepdims=True)
    z=np.exp(logz)
    rgb=np.moveaxis(image,0,-1).copy()
    lamp=np.array([-.3,-.7,-.65])
    lamp/=np.linalg.norm(lamp)
    colours=np.random.default_rng(seed+90)
    for i in range(6):
        radius=colours.uniform(.25,.80)
        distance=colours.uniform(1.6,max(1.7,far*.68))
        centre=np.array([colours.uniform(-.42,.42)*distance,eye-radius,distance])
        project=np.einsum('ijk,k->ij',direction,centre)
        discriminant=project**2-np.dot(centre,centre)+radius**2
        t=project-np.sqrt(np.maximum(discriminant,0))
        front=t*direction[...,2]
        valid=(front>0.)&(front<z)&(discriminant>0.)
        normal=(direction[valid]*t[valid,None]-centre)/radius
        shade=.28+.72*np.einsum('ij,j->i',normal,lamp).clip(0,1)
        matte=colours.uniform(.25,.83,3)
        z[valid]=front[valid]
        rgb[valid]=shade[:,None]*matte
    return np.moveaxis(rgb,2,0).astype(np.float32),np.log(z).astype(np.float32)
