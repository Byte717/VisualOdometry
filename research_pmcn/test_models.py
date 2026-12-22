import numpy as np
import torch

from .models import GRID, OMEGA, moments, physical_energy, soft_labels
from .synthetic import render, scene
from dataclasses import replace


def test_transport_scores_match_recomputation():
    rng = np.random.default_rng(7)
    f = rng.normal(size=(2, 3, 9)).astype(np.float32)
    w = rng.normal(size=f.shape).astype(np.float32)
    template = rng.normal(size=(2, 3, 2 * len(OMEGA))).astype(np.float32)
    actual = physical_energy(torch.tensor(template), torch.tensor(moments(f, w)), torch.tensor(GRID)).numpy()
    expected = np.stack([(template * moments(f - d, w)).sum(-1).mean(1) for d in GRID], axis=1)
    np.testing.assert_allclose(actual, expected, atol=7e-6, rtol=6e-6)


def test_null_evidence_and_tail_bins():
    template = torch.ones((2, 3, 2 * len(OMEGA)))
    torch.testing.assert_close(physical_energy(template, torch.zeros_like(template), torch.tensor(GRID)),
                               torch.zeros((2, len(GRID))))
    out = soft_labels(np.array([-200, -.04, 2., 200]))
    np.testing.assert_allclose(out.sum(1), 1.)
    assert out[0, 0] == out[-1, -1] == 1


def test_identical_render_at_different_scales():
    original = scene(np.random.default_rng(42), 42)
    alternative = replace(original, wavelength=2 * original.wavelength, distance=2 * original.distance)
    a, z, k = render(original)
    b, w, _ = render(alternative)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_allclose(w, 2 * z)
