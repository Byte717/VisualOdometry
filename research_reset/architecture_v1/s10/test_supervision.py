import numpy as np
import torch

from research_reset.training import compat
from .supervision import relation_loss, verified
from .train import make_example


def test_unknown_neighbour_does_not_remove_valid_normal():
    compat.install()
    z = np.ones((16, 20), np.float32)
    z[5, 5] = np.inf
    k = np.array([[1, 0, .5], [0, 1, .5], [0, 0, 1]], dtype=np.float32)
    rgb = np.zeros((3, *z.shape), np.uint8)
    example = make_example('plane', 'train', 'B', rgb, z, k)
    np.testing.assert_allclose(example.normal[0, 5, 4], [0, 0, -1], atol=1e-6)
    assert torch.isnan(example.normal[0, 5, 5]).all()
    assert torch.isinf(example.depth[0, 5, 5])


def test_verified_relations_remove_contradictions_but_keep_unknowns():
    z = np.repeat([[2.0]*60 + [4.0]*60], 80, axis=0).astype(np.float32)
    reference = 1.01 * z
    reference[3, 5] = 40.0
    reference[4, 5] = np.inf
    clean, regions, pairs, gaps, check = verified(z, reference, sparse=False)
    assert check['removed'] == 1
    assert np.isinf(clean[3, 5]) and clean[4, 5] == 2.0
    assert pairs and np.allclose(np.abs(gaps), np.log(2))
    y = torch.from_numpy(z)
    assert relation_loss(y * 8, regions, pairs, gaps) < 1e-10
    incorrect = y.clone()
    incorrect[:, 60:] *= 1.5
    assert relation_loss(incorrect, regions, pairs, gaps) > .1
