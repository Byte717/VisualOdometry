"""A physically ray-cast near-range scene with paired material counterfactuals."""

import numpy as np

H,W=96,144
CELLS=('ordinary','close','dark','shiny','fine_texture','blocks')
HELD=('ordinary','close','dark','shiny','round','busy_background')


def render_pair(seed, cell):
    rng=np.random.default_rng(seed)
    f=rng.uniform(.62,1.28)*W
    cx=rng.uniform(.44,.56)*W
    cy=rng.uniform(.44,.56)*H
    pitch=rng.uniform(.08,.42)
    sin,cos=np.sin(pitch),np.cos(pitch)
    yy,xx=np.mgrid[:H,:W].astype(np.float32)+.5
    x,y=(xx-cx)/f,(yy-cy)/f
    rays=np.stack((x,cos*y+sin,cos-sin*y),-1)
    safe=np.where(np.abs(rays)>1e-6,rays,np.copysign(1e-6,rays))
    depth=np.full((H,W),rng.uniform(2.7,4.8),dtype=np.float32)
    material=np.zeros((H,W),dtype=np.int32)
    shade=np.full((H,W),.80,dtype=np.float32)

    def box(lo,hi,label):
        a=np.asarray(lo)/safe
        b=np.asarray(hi)/safe
        enter=np.minimum(a,b)
        exit=np.maximum(a,b).min(-1)
        d=enter.max(-1)
        valid=(d>.12)&(d<exit)&(d<depth)
        depth[valid]=d[valid]
        material[valid]=label
        shade[valid]=np.array([.71,.98,.82])[enter[valid].argmax(1)]

    def sphere(origin,radius,label):
        o=np.asarray(origin)
        a=np.sum(rays*rays,axis=-1)
        b=np.sum(rays*o,axis=-1)
        c=np.sum(o*o)-radius**2
        d=(b-np.sqrt(np.maximum(b*b-a*c,0.)))/a
        visible=(b*b>a*c)&(d>.12)&(d<depth)
        depth[visible]=d[visible]
        material[visible]=label
        norm=(rays[visible]*d[visible,None]-o)/radius
        diffuse=np.sum(norm*np.array([-.38,-.55,-.49]),axis=-1)
        shade[visible]=.54+.46*np.clip(diffuse,0.,1.)

    top=rng.uniform(.26,.53)
    offset=rng.uniform(-.16,.16)
    near=rng.uniform(.32,.55) if cell=='close' else rng.uniform(.52,.86)
    far=near+rng.uniform(.80,1.35)
    half=rng.uniform(.42,.73)
    box([-1.8,1.03,.05],[1.8,1.18,4.1],1)
    box([offset-half,top,near],[offset+half,top+.13,far],2)
    for i in range(14):
        z=rng.uniform(near+.11,far-.11)
        xx=rng.uniform(-.85,.85)*half+offset
        scale=np.exp(rng.uniform(np.log(.035),np.log(.238)))
        h=scale*rng.uniform(.60,1.65)
        w=.5*scale
        # Hold cases use a different shape distribution and material palettes.
        if cell=='round' or (i%4==0 and cell!='blocks'):
            sphere([xx,top-w,z],w,i+3)
        else:
            box([xx-w,top-h,z-w],[xx+w,top,z+w],i+3)
    labels=int(material.max())+1
    pos=rays*depth[...,None]
    texture_frequency=rng.uniform(11.,36.) if cell!='fine_texture' else rng.uniform(52.,109.)
    textures=[]
    for twin in range(2):
        palette=rng.uniform(.20,.89,size=(max(labels,17),3))
        roughness=rng.uniform(.025,.18,max(labels,17))[material]
        tint=palette[material]
        phase=rng.uniform(0,2*np.pi)
        variation=np.sin(texture_frequency*pos[...,0]+.7*texture_frequency*pos[...,2]+phase)
        variation*=np.cos(.56*texture_frequency*pos[...,1]+.29*texture_frequency*pos[...,2]-phase)
        if cell=='busy_background':
            roughness=np.where(material<=1,.36,roughness)
        rgb=tint*shade[...,None]*(1.+roughness[...,None]*variation[...,None])
        if cell=='shiny':
            # Add a lobe around the area-light direction; K and geometry
            # remain unchanged across material draws.
            lobe=np.exp(-35.*(shade-.96)**2)
            rgb+=lobe[...,None]*rng.uniform(.025,.13)
        if cell=='dark':
            rgb*=rng.uniform(.42,.63)
        rgb+=rng.normal(0.,.006,rgb.shape)
        textures.append(np.ascontiguousarray((255*np.clip(rgb,0.,1.)).round().astype(np.uint8).transpose(2,0,1)))
    K=np.array([[f/W,0.,cx/W],[0.,f/H,cy/H],[0.,0.,1.]],dtype=np.float32)
    return textures,depth,K
