"""Fresh procedural scenes for an optimization check. No files, benchmark assets or evaluation splits."""
from __future__ import annotations

import numpy as np
import torch


def render(seed, h=336, w=448):
    """Ray/box intersections, pinhole optical z in metres. Even IDs enclosed, odd IDs open."""
    rng = np.random.default_rng(seed)
    f = rng.uniform(.7, 1.1)*w
    v, u = np.mgrid[:h, :w]
    rays = np.stack(((u+.5-w/2)/f, (v+.5-h/2)/f, np.ones_like(v)), -1)
    eye = rng.uniform(1.25, 1.7)
    far = rng.uniform(25, 45) if seed % 2 else rng.uniform(5, 9)
    z = np.full((h, w), far)
    color = np.empty((h, w, 3))
    color[:] = rng.uniform(.55, .9, 3)
    if seed % 2:
        z[:] = np.inf
        color[:] = [.58, .76, .91]

    def box(lo, hi, paint, floor=False):
        a, b = np.asarray(lo)/rays, np.asarray(hi)/rays
        hit = np.minimum(a, b)
        enter = hit.max(-1)
        m = (enter > 0) & (enter < z) & (enter < np.maximum(a, b).min(-1))
        z[m] = enter[m]
        xyz = rays[m]*enter[m, None]
        shade = np.array([.66, 1., .85])[hit[m].argmax(-1)]
        if floor:
            shade *= .8 + .2*((np.floor(xyz[:, 0])+np.floor(xyz[:, 2])) % 2)
        else:
            shade *= .94 + .06*np.cos(25*xyz[:, 1])
        color[m] = np.asarray(paint)*shade[:, None]

    box([-far, eye, .1], [far, eye+.2, far], rng.uniform(.35, .8, 3), True)
    if not seed % 2:
        box([-8, -2, .1], [8, -1.8, far], [.97, .97, .93])
        for side in (-1, 1):
            x = side*rng.uniform(2., 3.)
            box([x-.1, -2, .1], [x+.1, eye, far], rng.uniform(.6, .9, 3))
    for _ in range(13):
        d = rng.uniform(2., far-.5)
        x = d*rng.uniform(-.56, .56)
        r = rng.uniform(.05, .6) * (2 if seed % 2 else 1)
        top = eye-rng.uniform(.4, 4 if seed % 2 else 2.3)
        box([x-r, top, d], [x+r, eye, d+2*r], rng.uniform(.18, .96, 3))
    color += rng.normal(0, .008, color.shape)
    image = torch.from_numpy(color.clip(0, 1)).float().permute(2, 0, 1)[None].contiguous()
    depth = torch.from_numpy(z).float()[None]
    k = torch.tensor([[[f/w, 0, .5], [0, f/h, .5], [0, 0, 1]]], dtype=torch.float32)
    return dict(image=image, depth=depth, intrinsics=k, depth_mask_fin=depth.isfinite(),
                depth_mask_inf=depth.isinf(), is_metric=[True], label_type=['A'], normal=None)
