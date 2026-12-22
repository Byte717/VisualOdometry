"""Small matched regressors and a fixed-support physical compatibility head."""

import numpy as np
import torch
from torch import nn

GRID = np.linspace(-2.8, 2.8, 33, dtype=np.float32)
HARMONICS = 10
OMEGA = (2 * np.pi / 17) * np.arange(1, HARMONICS + 1, dtype=np.float32)
SPECTRAL = ('pmcn', 'scalar', 'no_transport', 'spectral_only', 'shuffle', 'shuffle_metric',
            'pmcn_residual', 'shuffle_residual', 'zero_residual')


def moments(frequency, weight):
    """Zero-mean sampled spectrum projected onto a log-frequency basis."""
    phase = frequency[..., None] * OMEGA
    return np.concatenate((np.sum(np.cos(phase) * weight[..., None], axis=-2),
                           np.sum(np.sin(phase) * weight[..., None], axis=-2)), axis=-1)


def physical_energy(template, moment, grid, clip=None):
    """Exact basis evaluation after subtracting candidate log scale."""
    coef_cos, coef_sin = template.chunk(2, dim=-1)
    observed_cos, observed_sin = moment.chunk(2, dim=-1)
    same = coef_cos * observed_cos + coef_sin * observed_sin
    cross = coef_cos * observed_sin - coef_sin * observed_cos
    phase = grid[:, None] * torch.as_tensor(OMEGA, device=grid.device)
    if clip is None:
        return same.mean(1) @ phase.cos().T + cross.mean(1) @ phase.sin().T
    votes = same @ phase.cos().T + cross @ phase.sin().T
    return (clip * (votes / clip).tanh()).mean(1)


class Head(nn.Module):
    def __init__(self, kind, phase_grid, patch_size=97, width=24, clip=None):
        super().__init__()
        self.kind = kind
        self.clip = clip
        self.patch = nn.Sequential(nn.Linear(patch_size, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU())
        self.global_net = nn.Sequential(nn.Linear(54 + width, width), nn.SiLU(),
                                        nn.Linear(width, 2))
        self.template = nn.Linear(width, 2 * HARMONICS) if kind in SPECTRAL else None
        self.register_buffer('grid', torch.tensor(GRID))
        self.register_buffer('phase_grid', torch.as_tensor(phase_grid, dtype=torch.float32))

    def forward(self, patch, context, moment, reference=None):
        local = self.patch(patch)
        if reference is None:
            pooled = local.mean(1) if self.template is None else torch.zeros_like(local[:, 0])
            pars = self.global_net(torch.cat((context, pooled), dim=-1))
            location = 2.7 * (pars[:, :1] / 2.7).tanh()
            spread = .13 + 2.1 * torch.sigmoid(pars[:, 1:] - 1.2)
            logits = -.5 * ((self.grid[None] - location) / spread).square()
        else:
            logits = reference
        if self.template is not None:
            pattern = self.template(local)
            logits = logits + physical_energy(pattern, moment, self.phase_grid, self.clip)
        return logits


def features(bundle, method, donor):
    """Same dimensional trainable interfaces, with named modalities removed."""
    n, p = bundle['geom'].shape[:2]
    patch = np.zeros((n, p, 97), dtype=np.float32)
    context = np.zeros((n, 54), dtype=np.float32)
    context[:, :48] = (bundle['global_rgb'] - .5) * 3.
    context[:, 48:] = bundle['baseline']
    spectral = method in SPECTRAL
    if method == 'mask_only':
        context[:, :48] = 0
        context[:, 48:] = 0
        support = bundle['support']
        patch[:, :, :support.shape[-1]] = support[:, None, :] * 4
    if method == 'camera_only':
        context[:, :48] = 0
        context[:, 48:] = bundle['camera'] * 3
    if method in ('native_rgb', 'geom_rgb', 'ruler', 'transport_reg'):
        appearance = bundle['rect'] if method == 'ruler' else np.concatenate((bundle['rgb'], bundle['power']), axis=-1)
        patch[:, :, :54] = (appearance[..., :54] - .35) * 3.
        patch[:, :, 54:94] = appearance[..., 54:] * 6.
    if method in ('geom_rgb', 'ruler', 'transport_reg'):
        patch[:, :, 94:] = bundle['geom'] * np.array([.23, .5, 1.], dtype=np.float32)
    if method == 'transport_reg':
        # Direct texture scale regression on the very same metric transport.
        transported = moments(bundle['freq'], bundle['weight'])
        patch[:, :, 54:94] = np.concatenate((transported, transported ** 2), axis=-1) * 3
    obs = np.zeros((n, p, 2 * HARMONICS), dtype=np.float32)
    if spectral:
        source = donor if method in ('shuffle', 'shuffle_residual') else np.arange(n)
        if method != 'spectral_only':
            patch[:, :, :54] = (bundle['rgb'][source] - .35) * 3.
        key = {'scalar': 'scalar', 'no_transport': 'image_freq'}.get(method, 'freq')
        log_f = bundle[key][source]
        if method == 'shuffle_metric':
            log_f = bundle['image_freq'] + bundle['freq'][donor] - bundle['image_freq'][donor]
        if method != 'zero_residual':
            obs = moments(log_f, bundle['weight'][source])
    return tuple(torch.from_numpy(a) for a in (patch, context, obs))


def soft_labels(y, grid=GRID):
    """Interpolate interior labels and put overflow mass in labelled tails."""
    offset = (y - grid[0]) / (grid[1] - grid[0])
    lo = np.floor(offset).astype(int).clip(0, len(grid) - 2)
    frac = np.clip(offset - lo, 0, 1)
    labels = np.zeros((len(y), len(grid)), dtype=np.float32)
    labels[np.arange(len(y)), lo] = 1 - frac
    labels[np.arange(len(y)), lo + 1] = frac
    return labels


def summarize_posterior(probability, labels, absolute_grid, y, residual, overflow):
    estimate = (probability * absolute_grid).sum(axis=1, dtype=np.float64)
    error = estimate - y
    nll = -np.sum(labels * np.log(probability.clip(1e-10, 1.)), axis=1)
    raw = np.mean(np.abs(np.expm1(np.clip(error[:, None] - residual, -15, 15))), axis=1)
    cdf = np.cumsum(probability, axis=1)
    low = absolute_grid[(cdf >= .05).argmax(1)]
    high = absolute_grid[(cdf >= .95).argmax(1)]
    # Boundary bins carry tails in the scoring rule. The tail convention
    # should be the same for log score and the coverage diagnostic.
    covered = ((y >= low) | (low == absolute_grid[0])) & ((y <= high) | (high == absolute_grid[-1]))
    return dict(absrel=raw, abs_log=np.abs(error), signed_log=error, nll=nll,
                coverage=covered, width=high - low, overflow=overflow, estimate=estimate)
