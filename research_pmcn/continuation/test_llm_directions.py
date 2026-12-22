import numpy as np
import torch

from .adversarial import render
from .invariance import perturb
from .reprojection import projection_support, verifier


def test_camera_radiometry_pair_preserves_geometry():
    a,z = render(88,'ordinary')
    for mode in ('dim','bright','chromatic','gamma'):
        changed = perturb(a,mode)
        assert changed.shape == a.shape
        assert np.max(np.abs(changed-a))>.02
        _, repeated = render(88,'ordinary')
        np.testing.assert_array_equal(repeated,z)


def test_reprojection_verifier_has_fixed_support_and_prefers_true_depth():
    logz = np.log(np.full((12,64),3.,dtype=np.float32))
    q,visible,offset = projection_support(logz,54.)
    y,x = np.mgrid[:logz.shape[0],:64]
    n=logz.size
    items=(torch.zeros((1,14)),torch.ones((1,n,3)),torch.tensor(logz.ravel()[None]),
           torch.tensor(logz.ravel()[None]),torch.tensor(q.reshape(1,4,n)),
           torch.tensor(visible.reshape(1,4,n)),torch.tensor(offset[None]),
           torch.tensor(x.ravel()[None],dtype=torch.float32))
    decisions=torch.tensor([[[0.,0.,0.],[.4,0.,0.]]],dtype=torch.float32)
    quality, raw, agreement=verifier(decisions,items,'rl_hard')
    assert quality[0,0]>quality[0,1]
    assert raw[0,0]==0.
    assert agreement[0,0]==1.
    assert float(agreement[0,1])<1.
