"""VOD-E035: the sequential O3 refit of the private fc2 of blocks 5-18.

Per token, on the student path: y_s = post-attention stream, a = GELU(fc1(LN2(y_s))) in R^kappa.  Target
T = m_t + (y_t - y_s) / gamma, residual r = T - W0 a - b0.  All moments are kept for E = gamma * r (stream units):
    E = gamma * (m_t - W0 a - b0) + (y_t - y_s).
Row c of the ridge solution scales with gamma_c, so D_T = D_E / gamma exactly, and sum_c gamma_c^2 r_c^2 = |E|^2.
    D = S_Ea (S_aa + lambda I)^-1,  lambda = eps tr(S_aa) / kappa,  d = mean E - D mean a,  W = W0 + D / gamma,
    b = b0 + d / gamma;  eps = inf: D = 0 (bias only).
Token weights: patch 1, CLS (token 0) 50.  Moments and solves are float64 on the CPU; forwards are MPS fp32.

eps per block: group-held-out error within the fit groups.  Each inner fold j has its own student path whose blocks
5..k-1 were refitted without the groups of j.  The eps of each block is shared by all paths and chosen from the pooled
error of all inner folds, so the groups of j influence path j through that one number per upstream block.  Nothing of
this leaves the fit groups: the outer held-out fold is never involved."""
from __future__ import annotations

import hashlib
import json
import math
import time

import torch
import torch.nn.functional as F

import e035lib as L

BATCH = 8               # frames per float64 moment update


class Moments:
    """Weighted raw moments of (a, E): sums of w, wa, wE, w a a^T, w E a^T, w E^2 (float64, CPU)."""

    def __init__(self, kappa: int, d: int):
        z = dict(dtype=torch.float64)
        self.w, self.a, self.e = 0.0, torch.zeros(kappa, **z), torch.zeros(d, **z)
        self.aa, self.ea, self.ee = torch.zeros(kappa, kappa, **z), torch.zeros(d, kappa, **z), torch.zeros(d, **z)

    def add(self, a: torch.Tensor, e: torch.Tensor, w: torch.Tensor) -> None:
        a, e, w = a.double(), e.double(), w.double()
        q = w.sqrt()[:, None]
        aw, ew = a * q, e * q
        self.w += float(w.sum())
        self.a += w @ a
        self.e += w @ e
        self.aa += aw.T @ aw
        self.ea += ew.T @ aw
        self.ee += (ew * ew).sum(0)

    def centred(self) -> dict:
        ma, me = self.a / self.w, self.e / self.w
        return dict(w=self.w, ma=ma, me=me, aa=self.aa / self.w - torch.outer(ma, ma),
                    ea=self.ea / self.w - torch.outer(me, ma), ee=self.ee / self.w - me * me)


def ridge(c: dict, eps: float) -> tuple:
    """(D, d) in stream units from centred moments."""
    if math.isinf(eps):
        return torch.zeros_like(c['ea']), c['me'].clone()
    M = (c['aa'] + c['aa'].T) / 2
    M.diagonal().add_(eps * float(c['aa'].diagonal().sum()) / len(c['ma']))
    D = torch.cholesky_solve(c['ea'].T, torch.linalg.cholesky(M)).T
    return D, c['me'] - D @ c['ma']


def held_error(h: dict, D: torch.Tensor, d: torch.Tensor) -> float:
    """sum_c weighted mean over the held tokens of (E_c - D_c a - d_c)^2, from centred held-out moments."""
    shift = h['me'] - D @ h['ma'] - d
    return float(h['ee'].sum() + (shift * shift).sum() - 2 * (D * h['ea']).sum() + ((D @ h['aa']) * D).sum())


def choose_eps(errors: dict) -> float:
    """The smallest pooled held-out error; ties go to the larger eps."""
    best = min(errors.values())
    return max(e for e, v in errors.items() if v == best)


def token_weights(n: int, cls_weight: float = L.CLS_WEIGHT) -> torch.Tensor:
    w = torch.ones(n, dtype=torch.float64)
    w[0] = cls_weight
    return w


def to_weights(D, d, gamma, W0, b0) -> tuple:
    """fp32 (W, b) = (W0 + D / gamma, b0 + d / gamma), computed in float64."""
    g = gamma.detach().cpu().double()          # MPS has no float64
    if not bool((g != 0).all()):
        raise L.CheckFailed('a LayerScale entry is zero: target O3 is undefined there')
    return (W0.double() + D / g[:, None]).float(), (b0.double() + d / g).float()


def check_refittable(teacher_bb, bb, blocks) -> None:
    """The refit writes only fc2 weights and biases that are private to one student block."""
    from research_reset.vodepth import tying as T
    owners = {}
    for root in (bb, teacher_bb):
        for name, p in root.named_parameters(remove_duplicate=False):
            owners.setdefault(id(p), set()).add((id(root), name))
    for k in blocks:
        f, m = bb.blocks[k].mlp.fc2, bb.blocks[k].mlp
        ok = isinstance(m, T.ComposedMLP) and isinstance(f, T.TiedLinear) and f.rank == 0 and f.bias is not None
        if not ok or len(owners[id(f.shared_weight)]) != 1 or len(owners[id(f.bias)]) != 1:
            raise L.CheckFailed(f'block {k}: fc2 is not a private composed fc2')
        if not torch.equal(bb.blocks[k].ls2.gamma, teacher_bb.blocks[k].ls2.gamma):
            raise L.CheckFailed(f'block {k}: the student LayerScale gamma2 is not the teacher one')


def fc2_state(bb, blocks) -> dict:
    return {k: (bb.blocks[k].mlp.fc2.shared_weight.detach().cpu().clone(), bb.blocks[k].mlp.fc2.bias.detach().cpu().clone())
            for k in blocks}


def set_fc2(bb, k: int, wb: tuple) -> None:
    f = bb.blocks[k].mlp.fc2
    f.shared_weight.data.copy_(wb[0])
    f.bias.data.copy_(wb[1])


def tokens_in(teacher, frame):
    """The embedded tokens of the evaluated path (dinov2_encoder.forward up to the first block)."""
    from research_reset.models import moge_adapter as MA
    from research_reset.vodepth import harness as HA
    import e035model as M
    x, enc = M.rgb(frame), teacher.m.encoder
    g = MA.token_grid(L.TOKENS, *x.shape[-2:])
    y = F.interpolate(x, (g[0] * 14, g[1] * 14), mode='bilinear', align_corners=False, antialias=True)
    return HA.teacher_backbone(teacher).prepare_tokens_with_masks((y - enc.image_mean) / enc.image_std)


def attn_step(b, x):
    return x + b.ls1(b.attn(b.norm1(x)))


def teacher_step(T, h):
    """(post-attention stream, MLP output, stream after the block) of a teacher block."""
    yt = attn_step(T, h)
    mt = T.mlp(T.norm2(yt))
    return yt, mt, yt + T.ls2(mt)


def advance(bb, k: int, new: dict, paths, hs, dev) -> None:
    """Every student path through block k with its own refitted fc2; 'full' last, so its weights stay in the model."""
    for p in [*paths[1:], 'full']:
        set_fc2(bb, k, new[p])
        for h in hs:
            h[p] = bb.blocks[k](h[p].to(dev)).cpu()


def stream_digest(ht, hs) -> str:
    h = hashlib.sha256()
    for i in sorted({0, len(ht) - 1}):
        for t in (ht[i], *(hs[i][p] for p in sorted(hs[i], key=str))):
            h.update(t.contiguous().numpy().tobytes())
    return h.hexdigest()


def refit(teacher, bb, frames, inner: dict, guard, blocks=L.REFIT_BLOCKS, eps_grid=L.EPS_GRID, store=None,
          name: str = 'refit') -> dict:
    """Refit `bb` in place on `frames` (all are fit frames; inner[id] = inner fold).  Returns the record.  With `store`
    every finished block is saved; a later call replays the saved blocks (same forwards, checked by digest)."""
    from research_reset.vodepth import harness as HA
    tb = HA.teacher_backbone(teacher)
    check_refittable(tb, bb, blocks)
    folds = sorted(set(inner.values()))
    if len(folds) != L.N_INNER or set(inner) != {f['id'] for f in frames}:
        raise L.CheckFailed('inner folds do not cover the fit frames')
    fam = lambda f: (f['family'], f['group'])
    if any(len({inner[f['id']] for f in frames if fam(f) == g}) != 1 for g in {fam(f) for f in frames}):
        raise L.CheckFailed('a group is split over inner folds')
    dev, t0, table = next(bb.parameters()).device, time.time(), []
    paths = ['full', *folds]
    ht, hs = [], []
    for f in frames:                                    # both streams up to the first refit block
        t = tokens_in(teacher, f)
        s = t
        for k in range(blocks[0]):
            t, s = tb.blocks[k](t), bb.blocks[k](s)
        ht.append(t.cpu())
        hs.append({p: s.cpu() for p in paths})
        guard('O3 streams')
    start, replayed = blocks[0], []
    for k in range(blocks[0], blocks[-1] + 1):
        got = store.load(f'{name}_b{k:02d}') if store is not None else None
        if got is None:
            break
        for i in range(len(frames)):
            ht[i] = teacher_step(tb.blocks[k], ht[i].to(dev))[2].cpu()
        advance(bb, k, {p: got['weights'][str(p)] for p in paths}, paths, hs, dev)
        if stream_digest(ht, hs) != got['streams']:
            raise L.CheckFailed(f'block {k}: replaying the saved refit does not reproduce its streams')
        table.append(json.loads(got['row']))
        replayed.append(k)
        start = k + 1
        guard(f'O3 replay {k}')
    if replayed:
        L.log(f'O3 {name}: blocks {replayed} taken from the resume files')
    for k in range(start, blocks[-1] + 1):
        T, S = tb.blocks[k], bb.blocks[k]
        g2, m, f2 = S.ls2.gamma, S.mlp, S.mlp.fc2
        W0, b0 = f2.shared_weight.detach().cpu().clone(), f2.bias.detach().cpu().clone()
        d, kappa = W0.shape
        full = Moments(kappa, d)
        fit, held = {j: Moments(kappa, d) for j in folds}, {j: Moments(kappa, d) for j in folds}
        for i0 in range(0, len(frames), BATCH):
            got = {p: [] for p in paths}
            idx = range(i0, min(i0 + BATCH, len(frames)))
            for i in idx:
                yt, mt, out = teacher_step(T, ht[i].to(dev))
                ht[i] = out.cpu()
                for p in paths:
                    ys = attn_step(S, hs[i][p].to(dev))
                    a = m.drop(m.act(m.fc1(S.norm2(ys))))
                    e = (yt - ys) + g2 * (mt - m.drop(f2(a)))
                    got[p].append((a[0].cpu(), e[0].cpu()))
            for p in paths:
                for side in ((None,) if p == 'full' else (True, False)):
                    sel = [n for n, i in enumerate(idx) if side is None or (inner[frames[i]['id']] == p) == side]
                    if sel:
                        (full if side is None else held[p] if side else fit[p]).add(
                            torch.cat([got[p][n][0] for n in sel]), torch.cat([got[p][n][1] for n in sel]),
                            torch.cat([token_weights(len(got[p][n][0])) for n in sel]))
            del got
            guard(f'O3 block {k} moments')
        cf, ch = {j: fit[j].centred() for j in folds}, {j: held[j].centred() for j in folds}
        cfull = full.centred()
        del full, fit, held
        total = sum(c['w'] for c in ch.values())
        errors = {e: sum(ch[j]['w'] * held_error(ch[j], *ridge(cf[j], e)) for j in folds) / total for e in eps_grid}
        static = sum(ch[j]['w'] * float(ch[j]['ee'].sum() + (ch[j]['me'] ** 2).sum()) for j in folds) / total
        if not all(math.isfinite(v) for v in errors.values()):
            raise L.CheckFailed(f'block {k}: non-finite held-out error')
        eps = choose_eps(errors)
        new = {p: to_weights(*ridge(cfull if p == 'full' else cf[p], eps), g2, W0, b0) for p in paths}
        del cf, ch, cfull
        advance(bb, k, new, paths, hs, dev)
        W, b = new['full']
        table.append(dict(block=k, kappa=kappa, eps=eps, static=static, held_out={str(e): v for e, v in errors.items()},
                          rel_dW=float((W - W0).norm() / W0.norm()), rel_db=float((b - b0).norm() / b0.norm()),
                          gamma_abs_min=float(g2.abs().min()), seconds=round(time.time() - t0, 1)))
        L.log(f'O3 block {k}: eps {eps:g}, held-out / static {errors[eps] / static:.4f}, |dW|/|W0| '
              f'{table[-1]["rel_dW"]:.3f}, {time.time() - t0:.0f} s')
        if store is not None:
            store.save(f'{name}_b{k:02d}', dict(weights={str(p): new[p] for p in paths}, row=json.dumps(table[-1]),
                                                streams=stream_digest(ht, hs)),
                       sum(4 * t.numel() for wb in new.values() for t in wb))
        guard(f'O3 block {k}')
    verify_walk(teacher, bb, frames[0], blocks[-1], hs[0]['full'])
    return dict(blocks=list(blocks), eps_grid=[str(e) for e in eps_grid], cls_weight=L.CLS_WEIGHT, table=table,
                fit_ids=sorted(f['id'] for f in frames), fit_groups=sorted({'/'.join(fam(f)) for f in frames}),
                n_frames=len(frames), replayed_blocks=replayed, seconds=time.time() - t0)


def verify_walk(teacher, bb, frame, k: int, stream) -> None:
    """The block-by-block walk is the evaluated encode path: the stream after block k is bit-identical."""
    from research_reset.vodepth import harness as HA
    import e035model as M
    got = []
    h = bb.blocks[k].register_forward_hook(lambda mod, i, o: got.append(o.detach().cpu()))
    try:
        with M.student_in(teacher, bb):
            HA.encode(teacher.m, M.rgb(frame), L.TOKENS)
    finally:
        h.remove()
    if len(got) != 1 or not torch.equal(got[0], stream):
        raise L.CheckFailed(f'the refit walk is not the evaluated path at block {k}')
