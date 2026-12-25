"""X34: structured width pruning (attention heads + MLP hidden units) of MoGe-2 ViT-L's encoder at X32's size.
RULES.md is the specification; this file implements it. Pure parts are tested by selftest.py on CPU.
usage (cluster): python x34.py <sample.json> <out dir> [--hard-stop-min 70] [--gates-only] [--smoke]
--smoke: 4 calibration photos stand in for every set (no held-out photo is read), 10 distillation steps; a pipeline check, not a result.
"""
import copy
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import x32_copy as X  # noqa: E402  X32's frozen code (commit 6fd4461), copied verbatim, never edited

N_BLOCKS, TOKENS, SEED = X.N_BLOCKS, X.TOKENS, X.SEED
HEAD_CUT = 0.25                                       # share of the 384 heads removed in every arm (RULES §3)
PLANT_BLOCK, PLANT_UNITS, PLANT_HEADS, PLANT_MARGIN, PLANT_CAP, PLANT_PHOTOS = 12, 16, 2, 10.0, 1e4, 16
NT_FIRST = ('W-F', 'W-U', 'W-D', 'W-R0', 'W-R1', 'W-R2', 'W-C', 'W-S')   # no-training reads, in run order (RULES §3, §7)
NT_LATER = ('W-G', 'W-F0', 'W-U0')
KD_POOL = 165                                                        # DISTILL_RECIPE.md: 165 photos of the 7 calibration drives
KD_FIRST, KD_LATER = ('W-F', 'W-U', 'W-R0', 'W-D', 'W-C'), ('W-R1', 'W-R2')   # distilled arms, in priority order (RULES §7)
KD_STEPS, KD_LR, WARMUP, CLIP = 1300, 3e-5, 50, 1.0                  # DISTILL_RECIPE.md (X35 commit 2c20b04, sha256 bb32c1a481c40ee5...): 'pretrained' lr
CORP_RIDGE = 1e-3                                                    # W-C: CORP's ridge lambda (paper p. 7), absolute, centred covariances
SMALL = (('ViT-B', 'moge-2-vitb-normal', '16b8110e86d5dc5a849db120ca96ef3a223fd30b0c9146d1d81db504073da5f6'),   # the makers' smaller models,
         ('ViT-S', 'moge-2-vits-normal', '79a16621928c2bf0ed04659218c55c01075e950507f40bb3332fb4c873d3e1dc'))   # evaluated as is (description)


# ---------------------------------------------------------------- pure parts (no model)
def dims(blk):
    """(model width C, heads H, head width, MLP hidden n) read from a DINOv2 block."""
    C = blk.attn.qkv.in_features; H = blk.attn.num_heads
    return C, H, C//H, blk.mlp.fc1.out_features


def unit_costs(C, H, n):
    """Parameters removed with one head (its q, k, v rows and biases; its proj columns) and with one MLP unit (fc1 row + bias; fc2 column)."""
    hd = C//H
    return 3*hd*C + 3*hd + C*hd, C + 1 + C


def cut_counts(block_total, C, H, n, n_blocks=N_BLOCKS):
    """Removed heads (25 % of all) and MLP units: together they remove X32's cut, 6 blocks - 12 parameters, to the nearest unit."""
    hc, uc = unit_costs(C, H, n); R = 6*block_total - 12
    h = int(round(HEAD_CUT*n_blocks*H)); u = int(round((R - h*hc)/uc))
    return h, u, R, h*hc + u*uc


def alloc_counts(scores, n, kept_total):
    """Kept units per block. f_b = min(1, lam*s_b), lam by bisection so that sum_b f_b*n = kept_total (X32's rule A, "in proportion to the
    score"), then integers: floors, plus one unit by largest remainder (ties: lower block) until the total is exact."""
    s = np.asarray(scores, dtype=np.float64); assert np.all(s > 0) and 0 < kept_total <= n*len(s)
    lo, hi = 0.0, 2.0/s.min()
    for _ in range(300):
        mid = (lo+hi)/2
        if (np.minimum(1.0, mid*s)*n).sum() > kept_total:
            hi = mid
        else:
            lo = mid
    x = np.minimum(1.0, lo*s)*n; k = np.floor(x+1e-9).astype(int); rem = x-k
    cand = sorted([b for b in range(len(s)) if k[b] < n], key=lambda b: (-rem[b], b))
    i = 0
    while k.sum() < kept_total:
        k[cand[i]] += 1; i += 1
    assert k.sum() == kept_total and k.min() >= 0 and k.max() <= n
    return k


def permute_counts(k, perm_fn):
    return np.asarray(perm_fn(np.asarray(k, dtype=np.float64))).round().astype(int)


def keep_top(score, k):
    """The k highest scores (ties: lower index first), as sorted indices."""
    score = np.asarray(score, dtype=np.float64)
    order = np.lexsort((np.arange(len(score)), -score))
    return np.sort(order[:int(k)])


def keep_global(scores, total):
    """Global ranking across blocks: scores (blocks, units) -> kept indices per block, total kept overall."""
    S = np.asarray(scores, dtype=np.float64); flat = keep_top(S.ravel(), total)
    return [np.sort(flat[flat//S.shape[1] == b] % S.shape[1]) for b in range(S.shape[0])]


def saliency(A, B, mu, group, centered=True):
    """A, B: (photos, channels), per photo the sums over tokens of g*x and of g, where x is the input of attn.proj (heads) or mlp.fc2
    (MLP units) and g the gradient of the depth loss with respect to it; mu: (channels) mean of x over the calibration tokens.
    A unit's gate c scales its output (centred: x -> mu + c*(x - mu)); dL/dc at c = 1 is the sum over its channels of A (or A - mu*B).
    Saliency = mean over photos of (dL/dc)^2: the empirical Fisher of the gate, i.e. the OBD estimate of the damage of removing the unit."""
    G = (A - mu[None]*B) if centered else A
    G = G.reshape(G.shape[0], -1, group).sum(-1)
    return (G**2).mean(0)


def head_rows(h, C, hd):
    """Rows of qkv.weight belonging to head h: DINOv2 reshapes qkv to (B, N, 3, H, hd), so row = t*C + h*hd + d."""
    return np.concatenate([t*C + h*hd + np.arange(hd) for t in range(3)])


def head_cols(h, hd):
    """Channels of attn.proj's input belonging to head h: DINOv2 reshapes (B, H, N, hd) -> (B, N, H*hd), so channel = h*hd + d."""
    return h*hd + np.arange(hd)


@torch.no_grad()
def magnitudes(blk):
    """W-U's ranking: a unit's magnitude = ||weights into it||_F * ||weights out of it||_F (heads: q, k, v rows x proj columns)."""
    C, H, hd, n = dims(blk)
    W1, W2 = blk.mlp.fc1.weight.double(), blk.mlp.fc2.weight.double()
    mu = (W1.norm(dim=1)*W2.norm(dim=0)).cpu().numpy()
    Q, P = blk.attn.qkv.weight.double(), blk.attn.proj.weight.double()
    mh = np.array([float(Q[torch.as_tensor(head_rows(h, C, hd), device=Q.device)].norm()*P[:, h*hd:(h+1)*hd].norm()) for h in range(H)])
    return mh, mu


@torch.no_grad()
def prune_block(blk, keep_heads, keep_units, mu_proj=None, mu_fc2=None):
    """Removes the heads and MLP units not kept by zeroing all their weights and biases: the block then computes exactly what the
    physically smaller block computes (selftest). With mu given, each removed unit's mean output is folded into the next layer's
    existing bias (mean compensation; no new parameter). Returns the number of heads and units removed."""
    C, H, hd, n = dims(blk); dev = blk.attn.qkv.weight.device
    rm_h = sorted(set(range(H)) - {int(x) for x in keep_heads}); rm_u = sorted(set(range(n)) - {int(x) for x in keep_units})
    if rm_h:
        cols = torch.as_tensor(np.concatenate([head_cols(h, hd) for h in rm_h]), device=dev)
        rows = torch.as_tensor(np.concatenate([head_rows(h, C, hd) for h in rm_h]), device=dev)
        P = blk.attn.proj
        if mu_proj is not None:
            P.bias += (P.weight[:, cols].double() @ mu_proj.to(dev).double()[cols]).to(P.bias.dtype)
        P.weight[:, cols] = 0; blk.attn.qkv.weight[rows] = 0; blk.attn.qkv.bias[rows] = 0
    if rm_u:
        u = torch.as_tensor(rm_u, device=dev); F1, F2 = blk.mlp.fc1, blk.mlp.fc2
        if mu_fc2 is not None:
            F2.bias += (F2.weight[:, u].double() @ mu_fc2.to(dev).double()[u]).to(F2.bias.dtype)
        F2.weight[:, u] = 0; F1.weight[u] = 0; F1.bias[u] = 0
    return len(rm_h), len(rm_u)


def prune_masks(blk, keep_heads, keep_units):
    """(tensor, bool mask of the entries that stay) for the six tensors prune_block zeroes; the False entries are the removed parameters."""
    C, H, hd, n = dims(blk); dev = blk.attn.qkv.weight.device
    rm_h = sorted(set(range(H)) - {int(x) for x in keep_heads}); rm_u = sorted(set(range(n)) - {int(x) for x in keep_units})
    q, p, f1, f2 = blk.attn.qkv, blk.attn.proj, blk.mlp.fc1, blk.mlp.fc2
    M = [(t, torch.ones_like(t, dtype=torch.bool)) for t in (q.weight, q.bias, p.weight, f1.weight, f1.bias, f2.weight)]
    if rm_h:
        cols = torch.as_tensor(np.concatenate([head_cols(h, hd) for h in rm_h]), device=dev)
        rows = torch.as_tensor(np.concatenate([head_rows(h, C, hd) for h in rm_h]), device=dev)
        M[0][1][rows] = False; M[1][1][rows] = False; M[2][1][:, cols] = False
    if rm_u:
        u = torch.as_tensor(rm_u, device=dev); M[3][1][u] = False; M[4][1][u] = False; M[5][1][:, u] = False
    return M


def corp_scores(blk, Sf):
    """W-C's MLP unit score, CORP's paper default (§3.3): E[x_i^2] * ||W2[:, i]||_2, x the fc2 input; Sf = E[[x;1][x;1]^T] (fp64)."""
    with torch.no_grad():
        return (Sf[:-1, :-1].diagonal()*blk.mlp.fc2.weight.double().to(Sf.device).norm(dim=0)).cpu().numpy()


@torch.no_grad()
def corp_repair(W, b, Sf, keep, lam=CORP_RIDGE):
    """CORP's closed-form MLP repair (Eqs. 7-10): predict removed inputs from kept ones, x_P ~ B x_S + c, by ridge regression with centred
    covariances, B = C_PS (C_SS + lam I)^-1, c = mu_P - B mu_S; fold in W_S <- W_S + W_P B, b <- b + W_P c. Returns W' (zero on P), b'."""
    d = W.shape[1]; dev = Sf.device
    K = torch.as_tensor(sorted(int(k) for k in keep), dtype=torch.long, device=dev)
    Pm = torch.as_tensor(sorted(set(range(d)) - {int(k) for k in keep}), dtype=torch.long, device=dev)
    mu = Sf[:-1, -1]; Cv = Sf[:-1, :-1] - torch.outer(mu, mu)
    Wd, bd = W.double().to(dev), b.double().to(dev); Wn = torch.zeros_like(Wd); Wn[:, K] = Wd[:, K]; bn = bd.clone()
    if len(Pm):
        Bm = torch.linalg.solve(Cv[K][:, K] + lam*torch.eye(len(K), dtype=Cv.dtype, device=dev), Cv[K][:, Pm]).T   # (|P|, |S|)
        c = mu[Pm] - Bm @ mu[K]
        Wn[:, K] += Wd[:, Pm] @ Bm; bn += Wd[:, Pm] @ c
    return Wn.to(W.dtype), bn.to(b.dtype)


class Moments:
    """Uncentred second moments, augmented with a constant 1, of the inputs of attn.proj and mlp.fc2 in every block, over all tokens."""
    def __init__(self, blocks, dev, names=('proj', 'fc2')):
        self.S, self.n, self.hooks = {}, {}, []
        for b, blk in enumerate(blocks):
            for name, mod in (('proj', blk.attn.proj), ('fc2', blk.mlp.fc2)):
                if name not in names:
                    continue
                k = (b, name); d = mod.in_features
                self.S[k] = torch.zeros(d+1, d+1, dtype=torch.float64, device=dev); self.n[k] = 0
                self.hooks.append(mod.register_forward_pre_hook(self._hook(k)))

    def _hook(self, k):
        def f(mod, args):
            x = args[0].reshape(-1, args[0].shape[-1]).float(); xa = torch.cat([x, torch.ones_like(x[:, :1])], 1)
            self.S[k] += (xa.T @ xa).double(); self.n[k] += x.shape[0]
        return f

    def get(self, k):
        return self.S[k]/self.n[k]

    def remove(self):
        for h in self.hooks:
            h.remove()


def planted_control(blk, hd, measure, rng):
    """RULES §5. measure() -> (head saliency, unit saliency, losses) of blk on the control photos (centred, with that pass's own means).
    Pre: measured once. Units: 16 picked from the 25th-50th percentile from the bottom, heads: 2 from ranks 9-12 of 16 (pre ranking).
    Each planted output (fc2 column; proj columns of a head) is scaled by kappa = sqrt(MARGIN * max / own) (cap 1e4), so that to first order
    it lands at 10x the block's pre maximum. Units and heads are planted in two separate passes (no cross-talk), on the same photos.
    Passes if every unit ranks <= max(32, top 2 %) and the heads rank 1 and 2, with finite losses. The block's weights are restored bit-identically."""
    sh0, su0, l0 = measure(); n, H = len(su0), len(sh0)
    pu = sorted(int(j) for j in rng.choice(np.argsort(su0, kind='stable')[n//4:n//2], PLANT_UNITS, replace=False))
    ph = sorted(int(h) for h in rng.choice(np.argsort(sh0, kind='stable')[H//4:H//2], PLANT_HEADS, replace=False))
    kap = lambda sv, j: float(min(PLANT_CAP, math.sqrt(PLANT_MARGIN*sv.max()/max(sv[j], 1e-300))))
    ku, kh = [kap(su0, j) for j in pu], [kap(sh0, h) for h in ph]
    W2, P = blk.mlp.fc2.weight, blk.attn.proj.weight; w2_0, p_0 = W2.detach().clone(), P.detach().clone()
    with torch.no_grad():
        for j, k in zip(pu, ku):
            W2[:, j] *= k
    _, su1, l1 = measure()
    with torch.no_grad():
        W2.copy_(w2_0)
        for h, k in zip(ph, kh):
            P[:, torch.as_tensor(head_cols(h, hd), device=P.device)] *= k
    sh2, _, l2 = measure()
    with torch.no_grad():
        P.copy_(p_0)
    assert torch.equal(W2, w2_0) and torch.equal(P, p_0)
    rk_u = [int(np.sum(su1 > su1[j]))+1 for j in pu]; rk_h = [int(np.sum(sh2 > sh2[h]))+1 for h in ph]
    finite = bool(np.all(np.isfinite(np.concatenate([l0, l1, l2]))) and np.all(np.isfinite(su1)) and np.all(np.isfinite(sh2)))
    lim = max(2*PLANT_UNITS, math.ceil(0.02*n))         # 82 of 4,096 units in the real block (top 2 %); a mis-indexed measurement spreads them
    ok = finite and max(rk_u) <= lim and sorted(rk_h) == list(range(1, PLANT_HEADS+1))
    why = None if ok else ('non-finite loss or saliency' if not finite else 'planted units or heads not found at the top')
    return dict(units=pu, heads=ph, kappa_units=ku, kappa_heads=kh, unit_ranks=rk_u, head_ranks=rk_h, unit_rank_limit=lim,
                losses_pre=[float(x) for x in l0], losses_units=[float(x) for x in l1], losses_heads=[float(x) for x in l2], passed=bool(ok), reason=why)


def lr_factor(t, steps, warmup=WARMUP):
    """DISTILL_RECIPE.md: linear warm-up over 50 steps from 0, then cosine to 0 at step N (X35's lr_factor)."""
    if t < warmup:
        return (t+1)/warmup
    return 0.5*(1+math.cos(math.pi*(t-warmup)/max(1, steps-warmup)))


def train_order(n_photos, steps):
    """DISTILL_RECIPE.md: the (photo, mirror) sequence shared by every arm of every family (X35's train_order)."""
    items = [(i, f) for i in range(n_photos) for f in (0, 1)]
    rng = np.random.default_rng([SEED, 3]); out = []
    while len(out) < steps:
        out += [items[k] for k in rng.permutation(len(items)).tolist()]
    return out[:steps]


class Gates:
    """On the input of attn.proj and of mlp.fc2 of the chosen blocks: x -> x*c + d with c = 1 and d = 0, so the forward is unchanged.
    After backward, c.grad = per channel sum over tokens of g*x, d.grad = per channel sum over tokens of g. The hook also sums x over
    tokens (for the means). A forward that runs twice (checkpointing) doubles both the sums and the token counts, so the means hold."""
    def __init__(self, blocks, dev, which=None):
        self.c, self.d, self.sx, self.nt, self.hooks = {}, {}, {}, {}, []
        for b in (range(len(blocks)) if which is None else which):
            for name, mod in (('proj', blocks[b].attn.proj), ('fc2', blocks[b].mlp.fc2)):
                k = (b, name); n = mod.in_features
                self.c[k] = torch.ones(n, device=dev, requires_grad=True); self.d[k] = torch.zeros(n, device=dev, requires_grad=True)
                self.sx[k] = torch.zeros(n, dtype=torch.float64, device=dev); self.nt[k] = 0
                self.hooks.append(mod.register_forward_pre_hook(self._hook(k)))

    def _hook(self, k):
        def f(mod, args):
            x = args[0]
            self.sx[k] += x.detach().double().reshape(-1, x.shape[-1]).sum(0); self.nt[k] += x.shape[0]*x.shape[1]
            return (x*self.c[k] + self.d[k],)
        return f

    def reset_sums(self):
        for k in self.sx:
            self.sx[k].zero_(); self.nt[k] = 0

    def zero_grad(self):
        for k in self.c:
            self.c[k].grad = None; self.d[k].grad = None

    def grads(self):
        return {k: (self.c[k].grad.double().cpu().numpy(), self.d[k].grad.double().cpu().numpy()) for k in self.c}

    def means(self):
        return {k: (self.sx[k]/self.nt[k]).cpu() for k in self.sx}

    def remove(self):
        for h in self.hooks:
            h.remove()


# ---------------------------------------------------------------- job parts
def fisher_pass(m, photos, dev, log, weights=True, which=None, tag='fisher'):
    """X32's Fisher pass (same depth loss through MoGe's shift solve, same per-matrix mean squared weight gradient), plus gate sums.
    Returns per (photos, blocks, 4) or None, A/B per (block, 'proj'|'fc2') as (photos, channels), means, losses."""
    bb = m.encoder.backbone; orig = list(bb.blocks)
    W = [[X.lin(orig[b], k).weight for k in X.MATS] for b in range(N_BLOCKS)] if weights else []
    for row in W:
        for w in row:
            w.requires_grad_(True)
    G = Gates(orig, dev, which)
    for attempt in ('plain', 'checkpointed'):
        per = np.zeros((len(photos), N_BLOCKS, len(X.MATS))); A, B, losses = {}, {}, []; G.reset_sums()
        try:
            for i, ph in enumerate(photos):
                G.zero_grad()
                for row in W:
                    for w in row:
                        w.grad = None
                out = m.forward(ph['image'][None].to(dev), num_tokens=TOKENS)
                d = X.k_depth(m, out, ph, dev, implicit=True)[0]
                g = torch.from_numpy(ph['depth']).to(dev); v = torch.from_numpy(ph['valid']).to(dev) & (g > 0) & (d > 0)
                loss = ((torch.log(d[v])-torch.log(g[v]))**2).mean(); loss.backward(); losses.append(float(loss))
                for b in range(len(W)):
                    for j, w in enumerate(W[b]):
                        per[i, b, j] = float((w.grad.double()**2).mean())
                for k, (a_, b_) in G.grads().items():
                    A.setdefault(k, np.zeros((len(photos), a_.size)))[i] = a_; B.setdefault(k, np.zeros((len(photos), b_.size)))[i] = b_
                if i % 16 == 0:
                    X.say(log, f'{tag} ({attempt}) photo {i+1}/{len(photos)} loss {float(loss):.4f} valid {int(v.sum())}')
            break
        except torch.cuda.OutOfMemoryError:
            if attempt == 'checkpointed':
                raise
            X.say(log, f'{tag}: out of GPU memory; restarting from photo 1 with checkpointed blocks (same values)')
            out = d = loss = None; torch.cuda.empty_cache(); bb.blocks = nn.ModuleList([X.Ckpt(b) for b in orig])
    bb.blocks = nn.ModuleList(orig); mu = G.means(); G.remove()
    for row in W:
        for w in row:
            w.requires_grad_(False); w.grad = None
    return (per if weights else None), A, B, mu, losses


def unit_saliencies(A, B, mu, b, hd, centered=True):
    k = (b, 'proj'); sh = saliency(A[k], B[k], mu[k].numpy(), hd, centered)
    k = (b, 'fc2'); su = saliency(A[k], B[k], mu[k].numpy(), 1, centered)
    return sh, su


def block_state(blocks):
    return [{k: v.detach().clone() for k, v in blk.state_dict().items()} for blk in blocks]


def restore_blocks(blocks, state):
    with torch.no_grad():
        for blk, st in zip(blocks, state):
            for k, v in blk.state_dict().items():
                v.copy_(st[k])
    assert all(torch.equal(v, st[k]) for blk, st in zip(blocks, state) for k, v in blk.state_dict().items())


def layout_gate(blk, dev):
    """G1c on a copy of a real block: zeroing a head's (or unit's) gate equals prune_block on it; mean compensation equals replacing the
    removed channels by mu. Returns the largest relative difference."""
    torch.manual_seed(0); C, H, hd, n = dims(blk); x = torch.randn(1, 64, C, device=dev)
    worst = 0.0
    mu_p = torch.randn(C, dtype=torch.float64)*0.1; mu_f = torch.randn(n, dtype=torch.float64)*0.1
    for heads, units, comp in (([3 % H], [], False), ([], [5 % n, 100 % n], False), ([3 % H, 9 % H], [5 % n, 100 % n, 4000 % n], True)):
        a = copy.deepcopy(blk); bcp = copy.deepcopy(blk)
        G = Gates([a], dev)
        with torch.no_grad():
            cols = np.concatenate([head_cols(h, hd) for h in heads]) if heads else np.zeros(0, int)
            cols = torch.as_tensor(cols, dtype=torch.long); us = torch.as_tensor(units, dtype=torch.long)
            G.c[0, 'proj'][cols.to(dev)] = 0; G.c[0, 'fc2'][us.to(dev)] = 0
            if comp:
                G.d[0, 'proj'][cols.to(dev)] = mu_p[cols].float().to(dev); G.d[0, 'fc2'][us.to(dev)] = mu_f[us].float().to(dev)
            ya = a(x); G.remove()
            prune_block(bcp, [h for h in range(H) if h not in heads], [u for u in range(n) if u not in units],
                        mu_p if comp else None, mu_f if comp else None)
            yb = bcp(x)
        worst = max(worst, float((ya-yb).abs().max()/ya.abs().max()))
    return worst


def build_plans(blocks, s, sal_c, sal_p, mag, kept_h, kept_u, corp=None, kept_u_c=None):
    """Per arm: kept heads / units per block, the ranking used, and the repair: 'mean' compensation, 'none', or 'corp' (RULES §3).
    W-C (CORP-like) cuts MLP units only, the same number in every block, to X32's size."""
    C, H, hd, n = dims(blocks[0])
    kh_F, ku_F = alloc_counts(s, H, kept_h), alloc_counts(s, n, kept_u)
    kh_U, ku_U = alloc_counts(np.ones(N_BLOCKS), H, kept_h), alloc_counts(np.ones(N_BLOCKS), n, kept_u)
    counts = {'W-F': (kh_F, ku_F), 'W-U': (kh_U, ku_U), 'W-S': (kh_U, ku_U), 'W-F0': (kh_F, ku_F), 'W-U0': (kh_U, ku_U),
              'W-D': (permute_counts(kh_F, lambda f: X.reversed_assignment(f, s)), permute_counts(ku_F, lambda f: X.reversed_assignment(f, s)))}
    for k in range(3):
        counts[f'W-R{k}'] = (permute_counts(kh_F, lambda f: X.random_perm(f, k)), permute_counts(ku_F, lambda f: X.random_perm(f, k)))
    rank_of = {'W-F': 'sal_c', 'W-D': 'sal_c', 'W-R0': 'sal_c', 'W-R1': 'sal_c', 'W-R2': 'sal_c', 'W-S': 'sal_c',
               'W-U': 'mag', 'W-U0': 'mag', 'W-F0': 'sal_p'}
    src = {'sal_c': sal_c, 'sal_p': sal_p, 'mag': mag}
    plan = {}
    for name, (kh, ku) in counts.items():
        r = src[rank_of[name]]
        plan[name] = dict(rank=rank_of[name], comp='none' if name in ('W-F0', 'W-U0') else 'mean', heads=[int(x) for x in kh], units=[int(x) for x in ku],
                          keep_h=[keep_top(r[b][0], kh[b]).tolist() for b in range(N_BLOCKS)],
                          keep_u=[keep_top(r[b][1], ku[b]).tolist() for b in range(N_BLOCKS)])
    gh = keep_global(np.stack([sal_c[b][0] for b in range(N_BLOCKS)]), kept_h)
    gu = keep_global(np.stack([sal_c[b][1] for b in range(N_BLOCKS)]), kept_u)
    plan['W-G'] = dict(rank='sal_c global', comp='mean', heads=[len(x) for x in gh], units=[len(x) for x in gu],
                       keep_h=[x.tolist() for x in gh], keep_u=[x.tolist() for x in gu])
    if corp is not None:
        kc = alloc_counts(np.ones(N_BLOCKS), n, kept_u_c)
        plan['W-C'] = dict(rank='CORP MLP energy', comp='corp', heads=[H]*N_BLOCKS, units=[int(x) for x in kc],
                           keep_h=[list(range(H)) for _ in range(N_BLOCKS)], keep_u=[keep_top(corp[b], kc[b]).tolist() for b in range(N_BLOCKS)])
    return plan


def kd_items(vo, places):
    import types
    stub = types.ModuleType('pipeline'); stub.Sequential = stub.Parallel = stub.Buffer = lambda *a, **k: None
    sys.modules.setdefault('pipeline', stub)
    from moge.test.dataloader import EvalDataLoaderPipeline as Loader
    L = Loader(os.path.join(vo, 'data/moge_eval/KITTI'), *X.KITTI_WH, depth_unit=1.0)
    return [dict(set='KITTI', place=f.split('/')[0], id=f) for f in L.filenames if f.split('/')[0] in places]   # the loader's .index.txt order


def main(argc: int, *argv: str) -> int:
    sample, outdir = argv[1], argv[2]
    hard = float(argv[argv.index('--hard-stop-min')+1]) if '--hard-stop-min' in argv else 70.0
    gates_only, smoke = '--gates-only' in argv, '--smoke' in argv
    os.makedirs(outdir, exist_ok=True); t0 = time.time()
    if os.path.exists(os.path.join(outdir, 'records.jsonl')):
        print('STOP: records.jsonl already exists in the output folder; use a new folder'); return 2
    log = open(os.path.join(outdir, 'run.out.txt'), 'a'); say = lambda *a: X.say(log, *a)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    vo = X.setup_paths(); S = json.load(open(sample))
    say(f'X34 start dev={dev} smoke={smoke} sample sha256 {X.sha(sample)} code sha256 x34 {X.sha(os.path.abspath(__file__))} '
        f'x32_copy {X.sha(X.__file__)}')
    if X.sha(sample) != X.SAMPLE_SHA:
        say('STOP G0: sample.json is not the frozen one'); return 3
    if dev == 'cuda':
        say('gpu', torch.cuda.get_device_name(0), f'{torch.cuda.get_device_properties(0).total_memory/2**30:.1f} GiB')
    m = X.load_model(vo, dev); bb = m.encoder.backbone
    assert not getattr(bb, 'chunked_blocks', False) and len(bb.blocks) == N_BLOCKS
    taps = tuple(int(x) for x in m.encoder.intermediate_layers)
    blocks = list(bb.blocks); C, H, hd, n = dims(blocks[0])
    say(f'G0b taps {taps} (expected {X.TAPS}); width {C}, heads {H} x {hd}, MLP hidden {n}')
    if taps != X.TAPS or (C, H, hd, n) != (1024, 16, 64, 4096) or any(dims(b) != (C, H, hd, n) for b in blocks):
        say('STOP G0b'); return 3
    BT = X.block_total(blocks[0]); P_bb = sum(p.numel() for p in bb.parameters()); P_all = sum(p.numel() for p in m.parameters())
    P_enc = sum(p.numel() for p in m.encoder.parameters()); P_star = P_bb - 6*BT + 12
    hc, uc = unit_costs(C, H, n); H_rm, U_rm, R, removed = cut_counts(BT, C, H, n)
    kept_h, kept_u = N_BLOCKS*H - H_rm, N_BLOCKS*n - U_rm; P_arm = P_bb - removed
    say(f'params: backbone {P_bb}, encoder module {P_enc}, whole model {P_all}, block {BT}; head {hc}, MLP unit {uc}; '
        f'removed {H_rm} heads ({100*H_rm/(N_BLOCKS*H):.2f}%) + {U_rm} MLP units ({100*U_rm/(N_BLOCKS*n):.3f}%) = {removed} '
        f'(X32 cut {R}); arm size {P_arm}: backbone -{100*removed/P_bb:.3f}%, encoder module -{100*removed/P_enc:.3f}%, '
        f'whole model -{100*removed/P_all:.3f}%; vs X32 P* {P_arm-P_star:+d} ({100*(P_arm-P_star)/P_bb:+.5f}% of backbone)')
    if abs(P_arm-P_star) > 5e-4*P_bb:
        say('STOP G2 (size)'); return 4
    cal = X.load_photos(vo, S['calibration'][:4] if smoke else S['calibration'])
    held = cal[:4] if smoke else X.load_photos(vo, S['held_out'])
    say(f'photos: calibration {len(cal)}, evaluation {len(held)}{" (calibration stand-ins: smoke)" if smoke else ""}; {time.time()-t0:.0f}s')
    rec = open(os.path.join(outdir, 'records.jsonl'), 'w')

    # G1 (X32's): the written-out K depth equals infer()'s K depth on the first calibration photo (full model)
    ph = cal[0]
    with torch.no_grad():
        dk = X.k_depth(m, m.forward(ph['image'][None].to(dev), num_tokens=TOKENS), ph, dev)[0].cpu().numpy()
        di = m.infer(ph['image'].to(dev), num_tokens=TOKENS, fov_x=ph['fov'], apply_mask=False, use_fp16=False)['depth'].cpu().numpy()
    ok = np.isfinite(di) & (di > 0); g1 = float(np.max(np.abs(dk[ok]-di[ok])/di[ok]))
    say(f'G1 written-out K depth vs infer: max rel diff {g1:.2e} (limit 1e-4)')
    if not g1 <= 1e-4:
        say('STOP G1'); return 3
    g1c = layout_gate(blocks[0], dev)
    say(f'G1c head/unit layout and compensation (gate vs prune on a copy of block 0): max rel diff {g1c:.2e} (limit 1e-5)')
    if not g1c <= 1e-5:
        say('STOP G1c'); return 3

    # signal: X32's block Fisher score, plus the per-unit gate sums and the calibration means, in one pass
    per, A, Bs, mu, losses = fisher_pass(m, cal, dev, log)
    nm = np.array([X.lin(blocks[0], k).weight.numel() for k in X.MATS], dtype=np.float64)
    blockF = (per*nm).sum(2)/nm.sum(); s = blockF.mean(0); rank = np.argsort(-s)
    from scipy.stats import spearmanr
    rho_b = float(spearmanr(blockF[0::2].mean(0), blockF[1::2].mean(0)).correlation)
    sal_c = [unit_saliencies(A, Bs, mu, b, hd, True) for b in range(N_BLOCKS)]
    sal_p = [unit_saliencies(A, Bs, mu, b, hd, False) for b in range(N_BLOCKS)]
    mag = [magnitudes(blk) for blk in blocks]
    half = [[unit_saliencies({k: v[p::2] for k, v in A.items()}, {k: v[p::2] for k, v in Bs.items()}, mu, b, hd, True)
             for b in range(N_BLOCKS)] for p in (0, 1)]
    rho_u = [float(spearmanr(half[0][b][1], half[1][b][1]).correlation) for b in range(N_BLOCKS)]
    rho_h = [float(spearmanr(half[0][b][0], half[1][b][0]).correlation) for b in range(N_BLOCKS)]
    rho_um = [float(spearmanr(sal_c[b][1], mag[b][1]).correlation) for b in range(N_BLOCKS)]
    json.dump(dict(mats=X.MATS, per_photo_block_mat=per.tolist(), score=s.tolist(), ranking=rank.tolist(), split_half_spearman=rho_b,
                   losses=losses, unit_split_half_spearman=rho_u, head_split_half_spearman=rho_h, unit_saliency_vs_magnitude_spearman=rho_um),
              open(os.path.join(outdir, 'fisher.json'), 'w'))
    np.savez_compressed(os.path.join(outdir, 'saliency.npz'),
                        heads_c=np.stack([x[0] for x in sal_c]), units_c=np.stack([x[1] for x in sal_c]),
                        heads_p=np.stack([x[0] for x in sal_p]), units_p=np.stack([x[1] for x in sal_p]),
                        heads_mag=np.stack([x[0] for x in mag]), units_mag=np.stack([x[1] for x in mag]),
                        mu_proj=np.stack([mu[b, 'proj'].numpy() for b in range(N_BLOCKS)]), mu_fc2=np.stack([mu[b, 'fc2'].numpy() for b in range(N_BLOCKS)]))
    say('block Fisher ranking (block: score), highest first: ' + ', '.join(f'{b}: {s[b]:.3e}' for b in rank))
    say(f'split-half Spearman: block scores {rho_b:.3f}; unit saliency within block median {np.median(rho_u):.3f}, heads median '
        f'{np.median(rho_h):.3f}; unit saliency vs magnitude median {np.median(rho_um):.3f}; {time.time()-t0:.0f}s')

    # planted positive control (RULES §5), on the first 16 calibration photos, block 12 only
    def measure():
        _, A_, B_, mu_, l_ = fisher_pass(m, cal[:PLANT_PHOTOS], dev, log, weights=False, which=[PLANT_BLOCK], tag='planted')
        sh_, su_ = unit_saliencies(A_, B_, mu_, PLANT_BLOCK, hd, True); return sh_, su_, np.array(l_)
    st = block_state(blocks)
    ctrl = planted_control(blocks[PLANT_BLOCK], hd, measure, np.random.default_rng([SEED, 34, 1])); restore_blocks(blocks, st)
    ctrl.update(block=PLANT_BLOCK, margin=PLANT_MARGIN, photos=min(PLANT_PHOTOS, len(cal)))
    json.dump(ctrl, open(os.path.join(outdir, 'control.json'), 'w'))
    say(f"planted control: units {ctrl['units']} kappa {[round(k, 1) for k in ctrl['kappa_units']]} ranks {ctrl['unit_ranks']} (limit "
        f"{ctrl['unit_rank_limit']}); heads {ctrl['heads']} kappa {[round(k, 1) for k in ctrl['kappa_heads']]} ranks {ctrl['head_ranks']} (must be 1, 2): "
        f"{'PASSED' if ctrl['passed'] else 'FAILED: '+ctrl['reason']+' (no verdict will be given)'}; {time.time()-t0:.0f}s")

    # second moments for W-C (one no-gradient pass over the calibration photos, full model)
    mo = Moments(blocks, dev, names=('fc2',))
    with torch.no_grad():
        for ph in cal:
            m.forward(ph['image'][None].to(dev), num_tokens=TOKENS)
    mo.remove(); Sm = {k: mo.get(k) for k in mo.S}; mo = None
    corp = [corp_scores(blocks[b], Sm[b, 'fc2']) for b in range(N_BLOCKS)]
    U_rm_c = int(round(R/uc)); removed_c = U_rm_c*uc; kept_u_c = N_BLOCKS*n - U_rm_c
    say(f'second moments of fc2 inputs over {len(cal)} calibration photos; W-C removes {U_rm_c} MLP units ({100*U_rm_c/(N_BLOCKS*n):.2f}%) and no head = '
        f'{removed_c} parameters (X32 cut {R}, {removed_c-R:+d}); {time.time()-t0:.0f}s')
    if abs(removed_c-R) > 5e-4*P_bb:
        say('STOP G2 (W-C size)'); return 4

    # plans and G2
    plan = build_plans(blocks, s, sal_c, sal_p, mag, kept_h, kept_u, corp, kept_u_c)
    for name, p in plan.items():
        p['expect'] = (0, U_rm_c, removed_c) if name == 'W-C' else (H_rm, U_rm, removed)
        nh, nu = sum(p['heads']), sum(p['units'])
        ok = (nh == N_BLOCKS*H - p['expect'][0] and nu == N_BLOCKS*n - p['expect'][1] and [len(x) for x in p['keep_h']] == p['heads']
              and [len(x) for x in p['keep_u']] == p['units'])
        say(f"G2 {name}: kept heads {nh}/{N_BLOCKS*H}, units {nu}/{N_BLOCKS*n}, rank {p['rank']}, repair {p['comp']}; heads per block {p['heads']}; "
            f"units per block min {min(p['units'])} max {max(p['units'])}; taps' (heads, units) {[(p['heads'][t], p['units'][t]) for t in X.TAPS]}")
        if not ok:
            say(f'STOP G2 {name}'); return 4
    for a in ('W-F', 'W-S', 'W-G', 'W-C'):
        plan[a]['jaccard_units_vs_W-U'] = [len(set(x) & set(y))/len(set(x) | set(y)) for x, y in zip(plan[a]['keep_u'], plan['W-U']['keep_u'])]
    json.dump(dict(P_backbone=P_bb, P_encoder=P_enc, P_model=P_all, P_star_X32=P_star, P_arm=P_arm, removed=removed, heads_removed=H_rm,
                   units_removed=U_rm, head_cost=hc, unit_cost=uc, block_total=BT, plan=plan), open(os.path.join(outdir, 'plan.json'), 'w'))
    # W-C's repaired fc2 (CORP's closed form; kept on the CPU)
    repaired = []
    for b in range(N_BLOCKS):
        F2 = blocks[b].mlp.fc2; W2, b2 = corp_repair(F2.weight, F2.bias, Sm[b, 'fc2'], plan['W-C']['keep_u'][b])
        repaired.append((W2.cpu(), b2.cpu()))
    Sm = None
    if dev == 'cuda':
        torch.cuda.empty_cache()
    say(f'W-C repair solved for {N_BLOCKS} blocks; {time.time()-t0:.0f}s')
    if gates_only:
        say('gates only: done'); return 0

    once = X.Once(m)                                     # installed after the gradient passes, which need the plain forward()
    st = block_state(blocks)
    mu_proj = [mu[b, 'proj'] for b in range(N_BLOCKS)]; mu_fc2 = [mu[b, 'fc2'] for b in range(N_BLOCKS)]

    def apply(name):
        """Prunes every block for the arm; checks the counts and that every removed entry is zero. Returns the masks."""
        p = plan[name]; nh = nu = gone = 0; masks = []
        for b in range(N_BLOCKS):
            a, c = prune_block(blocks[b], p['keep_h'][b], p['keep_u'][b], mu_proj[b] if p['comp'] == 'mean' else None,
                               mu_fc2[b] if p['comp'] == 'mean' else None)
            if p['comp'] == 'corp':
                with torch.no_grad():
                    for t_, v_ in zip((blocks[b].mlp.fc2.weight, blocks[b].mlp.fc2.bias), repaired[b]):
                        t_.copy_(v_.to(dev))
            nh += a; nu += c; mb = prune_masks(blocks[b], p['keep_h'][b], p['keep_u'][b]); masks += mb
            gone += sum(int((~mk).sum()) for _, mk in mb)
            assert all(not bool(t[~mk].any()) for t, mk in mb), name
        assert (nh, nu, gone) == tuple(p['expect']), (name, nh, nu, gone)
        return masks

    full_dk = {}

    def evaluate(name, mm=m, oo=None):
        """X32's Once evaluation (infer() for U and K on one network pass), plus K_dref: the mean over GT-valid pixels of
        |ln d_K - ln d_K,full| (the recipe's distance to the teacher; values not finite or <= 0 set to 1e-3 m, as in the metrics)."""
        for ph in held:
            (oo or once).kept = None; x = ph['image'].to(dev); r = {}
            with torch.inference_mode():
                for cam, v in (('U', None), ('K', ph['fov'])):
                    d = mm.infer(x, num_tokens=TOKENS, fov_x=v, apply_mask=False, use_fp16=False)['depth'].float().cpu().numpy()
                    r[cam] = X.metrics(d, ph['depth'], ph['valid'])
            vm = ph['valid'] & np.isfinite(ph['depth']) & (ph['depth'] > 0); dk = d[vm].astype(np.float64)
            if name == 'full':
                full_dk[ph['id']] = dk
            ok_ = np.isfinite(dk) & (dk > 0) & np.isfinite(full_dk[ph['id']]) & (full_dk[ph['id']] > 0)   # as X35: pixels bad in either are dropped
            r['K']['dref'] = float(np.mean(np.abs(np.log(dk[ok_])-np.log(full_dk[ph['id']][ok_])))) if ok_.any() else float('nan')
            r['K']['dref_n'] = int(ok_.sum())
            rec.write(json.dumps(dict(arm=name, id=ph['id'], place=ph['place'], **{f'{c}_{k}': v for c in 'UK' for k, v in r[c].items()}))+'\n')
            rec.flush()

    done, last = [], 0.0

    def nt_arm(name):
        nonlocal last
        if (time.time()-t0+1.2*last)/60 > hard:
            say(f'HARD STOP before {name} (elapsed {(time.time()-t0)/60:.1f} min, last arm {last/60:.1f} min)'); return False
        ta = time.time()
        if name != 'full':
            apply(name)
        evaluate(name); restore_blocks(blocks, st); done.append(name); last = time.time()-ta
        say(f'arm {name}: {len(held)} photos in {last:.0f}s'); return True

    nt_arm('full')
    # the makers' smaller models, as released (description rows; RULES §6)
    import glob
    from moge.model.v2 import MoGeModel
    for tag, repo, h in SMALL:
        pth = sorted(glob.glob(f'{vo}/weights/hf/hub/models--microsoft--{repo}/snapshots/*/model.pt'))
        if not pth or X.sha(pth[0]) != h:
            say(f'{tag}: weights missing or sha256 differs; row skipped'); continue
        ms = MoGeModel.from_pretrained(pth[0]).to(dev).eval()
        for q in ms.parameters():
            q.requires_grad_(False)
        nb_, na_ = sum(q.numel() for q in ms.encoder.backbone.parameters()), sum(q.numel() for q in ms.parameters())
        oo = X.Once(ms); ta = time.time(); evaluate(tag, ms, oo); done.append(tag)
        say(f'{tag} ({repo}, sha256 {h[:16]}...): backbone {nb_}, whole model {na_} parameters; {len(held)} photos in {time.time()-ta:.0f}s')
        ms = oo = None
        if dev == 'cuda':
            torch.cuda.empty_cache()
    for name in NT_FIRST:
        if not nt_arm(name):
            break

    # distillation (RULES §7): DISTILL_RECIPE.md, the same steps, inputs, order and recipe for every distilled arm
    kd = dict(recipe='DISTILL_RECIPE.md (X35 commit 2c20b04, sha256 bb32c1a481c40ee5...)', arms={})
    kdj = open(os.path.join(outdir, 'kd.jsonl'), 'w'); steps = 10 if smoke else KD_STEPS; last_kd = 0.0
    if (time.time()-t0)/60 < hard-10:
        items = kd_items(vo, set(S['calibration_places']))
        kph = X.load_photos(vo, items[:4] if smoke else items)
        assert smoke or len(kph) == KD_POOL, f'distillation pool has {len(kph)} photos, the recipe has {KD_POOL}'
        for ph in kph:
            del ph['depth'], ph['valid']                   # no depth truth of the training photos is kept or used
        cache = []
        with torch.no_grad():
            for ph in kph:
                per_ = []
                for fl in (0, 1):
                    img = ph['image'].flip(-1) if fl else ph['image']
                    out = once.net(img[None].to(dev), num_tokens=TOKENS); d = X.k_depth(m, out, ph, dev)[0]
                    val = (out['mask'][0].float() > 0.5) & torch.isfinite(d) & (d > 0)
                    per_.append((torch.log(torch.where(val, d, torch.ones_like(d))).float(), val))
                cache.append(per_)
        order = train_order(len(kph), steps)
        say(f'distillation pool: {len(kph)} photos x 2 (mirror) from the {len(S["calibration_places"])} calibration drives; teacher cached; '
            f'{steps} steps per arm; {time.time()-t0:.0f}s')
        params = [p for blk in blocks for p in blk.parameters()]

        def kd_arm(arm):
            nonlocal last_kd
            need = 1.15*(last_kd if last_kd else steps*0.35+last)
            if (time.time()-t0+need)/60 > hard:
                say(f'HARD STOP before {arm}+KD (elapsed {(time.time()-t0)/60:.1f} min, projected {need/60:.1f} min)'); return False
            tk = time.time(); masks = apply(arm)
            for p in params:
                p.requires_grad_(True)
            opt = torch.optim.AdamW(params, lr=KD_LR, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
            run_, skipped, nonfinite, t, drop_ = [], 0, 0, 0, []
            while t < steps:
                i, fl = order[t]
                for g in opt.param_groups:
                    g['lr'] = KD_LR*lr_factor(t, steps)
                ph = kph[i]; img = ph['image'].flip(-1) if fl else ph['image']; tgt, val = cache[i][fl]
                try:
                    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=(dev == 'cuda')):
                        out = once.net(img[None].to(dev), num_tokens=TOKENS)
                    d = X.k_depth(m, out, ph, dev, implicit=True)[0]
                    v = val & torch.isfinite(d) & (d > 0); drop_.append(1-float(v.sum())/max(1, int(val.sum())))
                    if int(v.sum()) == 0:
                        skipped += 1; t += 1; continue
                    loss = ((torch.log(d[v])-tgt[v])**2).mean()
                    opt.zero_grad(set_to_none=True); loss.backward()
                except torch.cuda.OutOfMemoryError:
                    if isinstance(bb.blocks[0], X.Ckpt):
                        raise
                    out = d = loss = None; opt.zero_grad(set_to_none=True); torch.cuda.empty_cache()
                    bb.blocks = nn.ModuleList([X.Ckpt(b_) for b_ in blocks]); say(f'kd {arm}: out of GPU memory at step {t}; checkpointed blocks from now on')
                    continue
                gn = torch.nn.utils.clip_grad_norm_(params, CLIP)
                if not torch.isfinite(gn):
                    nonfinite += 1; opt.zero_grad(set_to_none=True); t += 1; continue
                opt.step()
                with torch.no_grad():
                    for p, mk in masks:
                        p.mul_(mk)
                run_.append(float(loss.detach())); t += 1
                if t % 50 == 0 or t == steps:
                    kdj.write(json.dumps(dict(arm=arm, step=t, loss_mean_last50=float(np.mean(run_[-50:])) if run_ else None, grad_norm=float(gn),
                                              dropped_frac_last50=float(np.mean(drop_[-50:])),
                                              lr=KD_LR*lr_factor(t-1, steps), skipped=skipped, nonfinite=nonfinite, sec=round(time.time()-tk, 1)))+'\n'); kdj.flush()
            for p in params:
                p.requires_grad_(False); p.grad = None
            bb.blocks = nn.ModuleList(blocks); opt = None
            if dev == 'cuda':
                torch.cuda.empty_cache()
            assert all(not bool(p[~mk].any()) for p, mk in masks)
            tt = time.time()-tk; evaluate(arm+'+KD'); restore_blocks(blocks, st); done.append(arm+'+KD'); last_kd = time.time()-tk
            kd['arms'][arm] = dict(steps=steps, skipped=skipped, nonfinite=nonfinite, train_seconds=tt, total_seconds=last_kd)
            say(f'arm {arm}+KD: {steps} steps (skipped {skipped}, non-finite {nonfinite}) in {tt:.0f}s, evaluated; {time.time()-t0:.0f}s')
            return True

        for arm in KD_FIRST:
            if arm in done and not kd_arm(arm):
                break
    for name in NT_LATER:
        if not nt_arm(name):
            break
    if kd['arms']:
        for arm in KD_LATER:
            if arm in done and not kd_arm(arm):
                break
    json.dump(kd, open(os.path.join(outdir, 'kd.json'), 'w'))
    json.dump(dict(arms_done=done, seconds=time.time()-t0), open(os.path.join(outdir, 'done.json'), 'w'))
    say(f'X34 end {time.time()-t0:.0f}s; arms done {done}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
