"""Shared helpers for the NOVEL-line sanity checks (read-only use of research_reset.vodepth.tying)."""
import json, resource, sys, time
import numpy as np
import torch
REPO = '/Users/Shared/Code/Projects/VisualOdometry'
sys.path.insert(0, REPO)
from research_reset.vodepth import tying as T  # noqa: E402
WTS = REPO + '/DepthModelMax_Research/.scratch/v5_macos_20261216/vod/weights/dinov2/dinov2_vitl14_pretrain.pth'
STATS = {'in': REPO + '/DepthModelMax_Research/.scratch/v5_macos_20261216/vod/alloc/VOD-E020_alloc_stats_in48/input_stats.pt',
         'ho': REPO + '/DepthModelMax_Research/.scratch/v5_macos_20261216/vod/alloc/VOD-E020_alloc_stats_ho48/input_stats.pt'}
SPECTRA = REPO + '/DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/VOD-E020_wf_ps/spectra.json'
RANKMAP = REPO + '/DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/VOD-E020_wf_ps/rank_map.json'
OUT = '/private/tmp/claude-502/s/825626827942/scratchpad/alg2/out'
EPS = 1e-4
H = 16
PATHS = {'qkv': 'attn.qkv', 'proj': 'attn.proj', 'fc1': 'mlp.fc1', 'fc2': 'mlp.fc2'}
MATS = ('qkv', 'proj', 'fc1', 'fc2')
SHAPES = {'qkv': (3072, 1024), 'proj': (1024, 1024), 'fc1': (4096, 1024), 'fc2': (1024, 4096)}
torch.set_num_threads(2)


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9   # macOS: bytes


def load_sd():
    return torch.load(WTS, map_location='cpu', weights_only=True, mmap=True)


def bparams(sd, k):
    p = {}
    for m in MATS:
        p[m + '.weight'] = sd[f'blocks.{k}.{PATHS[m]}.weight'].to(torch.float64).clone()
        p[m + '.bias'] = sd[f'blocks.{k}.{PATHS[m]}.bias'].to(torch.float64).clone()
    return p


def load_stats(which):
    return torch.load(STATS[which], map_location='cpu', weights_only=True, mmap=True)


def block_C(obj, k, al=None, mats=MATS):
    C = {m: obj['stats'][k][m].to(torch.float64).clone() for m in mats}
    mu = {m: obj['means'][k][m].to(torch.float64).clone() for m in mats}
    if al is not None:
        C = T.align_stats(C, al, H)
        mu = T.align_means(mu, al, H)
    return C, mu


def ps_metric(Ca, Cb):
    """Ridged C's (as ps_tie), parallel sum P, P^1/2, P^-1/2, Cholesky L of Ca'+Cb'."""
    Car, _, _ = T.ridge_spd(Ca, EPS)
    Cbr, _, _ = T.ridge_spd(Cb, EPS)
    P, L = T.parallel_sum(Car, Cbr)
    Ph, Pih = T._spd_sqrt_pair(P)
    return Car, Cbr, P, Ph, Pih, L


def ws_from_deltas(Wa, Wb, Da, Db, Car, Cbr, L):
    """PS optimal shared matrix for given deltas (ps_tie's formula)."""
    D = Wa - Wb
    F = D - (Da - Db)
    corr = torch.cholesky_solve((Car - Cbr) @ F.T, L).T / 2
    return ((Wa - Da) + (Wb - Db)) / 2 + corr


def jerr(E, C):
    return float(((E @ C) * E).sum())


def dump(path, obj):
    with open(path + '.tmp', 'w') as f:
        json.dump(obj, f, indent=1, default=lambda x: x.tolist() if hasattr(x, 'tolist') else float(x))
    import os
    os.replace(path + '.tmp', path)


def ps_metric_lean(Ca, Cb):
    """P = Ca'(Ca'+Cb')^-1 Cb' and P^1/2 with the ps_tie ridge (eps tr(C)/d), fewer d x d temporaries. Same maths as
    tying.ridge_spd / parallel_sum / _spd_sqrt_pair (the PSD-projection fallback is checked, not silently skipped)."""
    d = Ca.shape[0]
    Car, _, pa = T.ridge_spd(Ca, EPS)
    Cbr, _, pb = T.ridge_spd(Cb, EPS)
    assert not pa and not pb
    L = torch.linalg.cholesky(Car + Cbr)
    Y = torch.linalg.solve_triangular(L, Car, upper=False)
    del Car
    Z = torch.linalg.solve_triangular(L, Cbr, upper=False)
    del Cbr, L
    P = Y.T @ Z
    del Y, Z
    P = (P + P.T) / 2
    e, Q = torch.linalg.eigh(P)
    r = e.clamp_min(1e-15 * float(e.max())).sqrt()
    Ph = (Q * r) @ Q.T
    del Q
    return P, Ph
