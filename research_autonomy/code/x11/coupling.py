"""How much two units depend on each other (SPEC 5.2). Every unit is a point; the closeness of two points is the coupling.
block: K_i(x,x') = d_i(x) d_i(x') (<a(x), a(x')> + 1) over pairs of different images; <K_i, K_j> estimates ||F_ij||^2, the size of the Fisher block between the two units.
move:  S_i(x) = pull of the unit's last move on image x, without the part all units share; S_i . S_j estimates Delta_i^T H_ij Delta_j.
Also the exact values for a few units (code check 4, Stage 1c)."""
from typing import NamedTuple

import torch

import cost
from net import BrokenDown, Weights, forward, probabilities, signals

BLOCKS = 8                      # row blocks of the symmetric product; only the 36 of 64 on and above the diagonal are computed


class Size(NamedTuple):
    images: int
    draws: int
    pairs: int = 0

    def times(self, k: int) -> 'Size':
        return Size(self.images*k, self.draws*k, self.pairs*k)


SIZES = {'block': Size(4096, 1024, 8192), 'move': Size(4096, 4096)}     # both halves together; the repair step of Stage 1c is .times(4)


class Coupling(NamedTuple):
    q: torch.Tensor             # mean of the two halves, zero diagonal: what the groups are made from
    halves: list                # q of half A and of half B, zero diagonal
    raw: list                   # the same before max(0, .); move: minus the chance level 1/draws


def draw(p: torch.Tensor, heads: int, count: int, g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Draws of an image and a label, with probability in proportion to p_c |e_c - p|^2, independent and with replacement.
    Several heads: all labels together, in proportion to (product of the p_c) x (sum of the |e_c - p|^2); done as one head drawn by its share of the sum, the other labels by their p.
    Returns the image places and the output errors p - e_c scaled to length 1: that is the weight 1/|e_c - p|^2, applied once."""
    q = p.double().view(len(p), heads, -1); joint = q*(1-2*q+(q*q).sum(-1, keepdim=True)).clamp_min(0)
    u = torch.rand(heads+1, count, generator=g, dtype=torch.float64).to(p.device)
    ladder = joint.sum(-1).flatten().cumsum(0)
    if not 0 < float(ladder[-1]) < torch.inf:
        raise BrokenDown('coupling: no image with a finite gradient')
    place = torch.searchsorted(ladder, u[0]*ladder[-1], right=True).clamp_max(len(ladder)-1)
    x, lead = place//heads, place % heads; chances = q[x]; row = torch.arange(count, device=p.device); chances[row, lead] = joint[x, lead]
    steps = chances.cumsum(-1); label = torch.searchsorted(steps, (u[1:].T*steps[..., -1])[..., None].contiguous(), right=True).clamp_max(q.shape[-1]-1)
    error = q[x]; error.scatter_add_(-1, label, torch.full_like(label, -1, dtype=error.dtype)); error = error.flatten(1)
    return x, error/error.norm(dim=1, keepdim=True)


def pairs_of_different_images(x: torch.Tensor, count: int, g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    s, t = torch.triu_indices(len(x), len(x), 1, device=x.device); good = torch.nonzero(x[s] != x[t]).flatten()
    if not len(good):
        raise BrokenDown('coupling: all draws fell on one image')
    k = good[torch.randint(len(good), (count,), generator=g).to(x.device)]
    return s[k], t[k]


def unit(rows: torch.Tensor) -> torch.Tensor:
    """Rows of length 1; units without any signal stay zero."""
    size = rows.norm(dim=1, keepdim=True); return rows.div_(torch.where(size > 0, size, torch.ones_like(size)))


def block_points(a: torch.Tensor, d: torch.Tensor, s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """K_i for all units. a, d: draws x layers x units (inputs of each layer, signals)."""
    near = (a[s]*a[t]).sum(-1, keepdim=True)+1; return unit(((d[s]*d[t])*near).flatten(1).T)


def move_points(S: torch.Tensor) -> torch.Tensor:
    """S_i for all units, minus its projection on the sum over all units. S: draws x units."""
    shared = S.sum(1); return unit((S-shared[:, None]*((shared@S)/(shared@shared))).T)


def pull(move: Weights, a: list, d: list, error: torch.Tensor) -> torch.Tensor:
    """S before the projection, images x units: derivative of the loss along each unit's own move."""
    S = [dl*torch.addmm(move.b[l], a[l], move.W[l].T) for l, dl in enumerate(d)]; S[-1] = S[-1]+a[-1]*(error@move.U.T); return torch.cat(S, 1)


def measure(kind: str, size: Size, w: Weights, move: Weights, data, g: torch.Generator, team, noise: torch.Generator = None) -> Coupling | None:
    """The coupling of all units, on GPU 0 (None elsewhere). The pool images are cut into halves without a common image; each half makes its own draws and pairs.
    noise (code check 6 only): random numbers take the place of the backward signal."""
    shape, G, L, n = w.shape, team.size, w.shape.layers, w.shape.width; N = L*n; meter = team.meter
    pool = torch.randperm(data.sizes[0], generator=g)[:size.images].to(data.x.device); m = len(pool)
    if m < size.images:
        raise ValueError('coupling: the pool is larger than the training set')
    acts, probs = {}, {}
    for r in team.mine:
        acts[r], o = forward(w, data.x[pool[r::G]]); probs[r] = probabilities(o.double(), shape)
    meter.work('coupling', m*cost.forward(shape)); counts = [len(range(r, m, G)) for r in range(G)]
    p = torch.empty(m, shape.outputs, dtype=torch.float64, device=pool.device)
    for r, piece in enumerate(team.gather('coupling', probs, [k*shape.outputs for k in counts])):
        p[r::G] = piece

    x, error = zip(*(draw(p[h], shape.heads, size.draws//2, g) for h in (slice(0, m//2), slice(m//2, m))))
    x = torch.cat([x[0], x[1]+m//2]); error = torch.cat(error).to(w.flat.dtype); owner = x % G; mine = [torch.nonzero(owner == r).flatten() for r in range(G)]
    parts = {}
    for r in team.mine:
        a = [layer[x[mine[r]]//G] for layer in acts[r]]; d = signals(w, a, error[mine[r]])
        if noise is not None:
            d = [torch.randn(y.shape, generator=noise, dtype=torch.float64).to(y) for y in d]
        parts[r] = torch.stack(a[:L]+d, 1) if kind == 'block' else pull(move, a, d, error[mine[r]])
    draws = len(x); wide = 2*N if kind == 'block' else N
    meter.work('coupling', draws*(n*shape.outputs+(L-1)*n*n)+(0 if kind == 'block' else draws*(N*n+n*shape.outputs+2*N)))
    whole = None
    for r, piece in enumerate(team.gather('coupling', parts, [len(k)*wide for k in mine])):
        whole = torch.empty(draws, *piece.shape[1:], dtype=piece.dtype, device=piece.device) if whole is None else whole; whole[mine[r]] = piece
    del acts, parts

    points, half = [], draws//2
    for h in (slice(0, half), slice(half, draws)):
        if kind == 'block':
            s, t = pairs_of_different_images(x[h], size.pairs//2, g); points.append(block_points(whole[h][:, :L], whole[h][:, L:], s, t))
        else:
            points.append(move_points(whole[h]))
    long = points[0].shape[1]; meter.work('coupling', G*2*long*(3*N+(N if kind == 'block' else 0)))        # every GPU makes all points
    return products(kind, points, long, team)


def products(kind: str, points: list, long: int, team) -> Coupling | None:
    """q of both halves from the points, in 8 row blocks, the block pairs shared out over the GPUs; put together on GPU 0."""
    N = len(points[0]); G = team.size; edge = [int(k) for k in torch.linspace(0, N, BLOCKS+1).round()]; cut = [slice(i, j) for i, j in zip(edge, edge[1:])]
    pairs = [(i, j) for i in range(BLOCKS) for j in range(i, BLOCKS)]; area = [(cut[i].stop-cut[i].start)*(cut[j].stop-cut[j].start) for i, j in pairs]
    team.meter.work('coupling', 2*long*sum(area)); sizes = [sum(area[r::G]) for r in range(G)]
    sent = [{r: torch.cat([(P[cut[i]]@P[cut[j]].T).flatten() for i, j in pairs[r::G]]) for r in team.mine} for P in points]
    team.count('coupling', sum(sizes[1:]))                              # the groups need only the mean of the halves; the halves themselves are for the report
    out = []
    for half in sent:
        got = team.to_first(None, half, sizes)
        if team.leads:
            C = torch.empty(N, N, dtype=points[0].dtype, device=points[0].device)
            for r in range(G):
                for (i, j), piece in zip(pairs[r::G], got[r].split(area[r::G])):
                    piece = piece.view(cut[i].stop-cut[i].start, -1); C[cut[i], cut[j]] = piece; C[cut[j], cut[i]] = piece.T
            out.append(C.fill_diagonal_(0))
    if not team.leads:
        return None
    halves = [C.clamp_min(0) if kind == 'block' else C*C for C in out]; raw = out
    if kind == 'move':                                                  # pairs with a unit without signal have no chance level
        live = [(P != 0).any(1).to(P) for P in points]; raw = [(q-(a[:, None]*a)/long).fill_diagonal_(0) for q, a in zip(halves, live)]
    return Coupling((halves[0]+halves[1])/2, halves, raw)


def exact_block(w: Weights, x: torch.Tensor, units: torch.Tensor) -> torch.Tensor:
    """||F_ij||^2 / (||F_ii|| ||F_jj||) for the given units (layer * width + place), exact Gauss-Newton blocks of the incoming weights over the images x, all classes, all pairs of different images."""
    shape = w.shape; a, o = forward(w, x); p = probabilities(o, shape); layer = units//shape.width; B = []
    if shape.heads != 1:
        raise NotImplementedError('one classifier only')
    for c in range(shape.outputs):
        e = torch.zeros_like(p); e[:, c] = 1; B.append(torch.cat(signals(w, a, e), 1)[:, units])
    B = torch.stack(B, 1); mean = (p[:, :, None]*B).sum(1); F = torch.einsum('xci,xc,xcj->xij', B, p, B)-mean[:, :, None]*mean[:, None]
    near = [a[l]@a[l].T+1 for l in range(shape.layers)]; out = torch.zeros(len(units), len(units), dtype=x.dtype, device=x.device)
    for l in range(shape.layers):
        for k in range(l, shape.layers):
            I, J = torch.nonzero(layer == l).flatten(), torch.nonzero(layer == k).flatten()
            if len(I) and len(J):
                f = F[:, I][:, :, J].flatten(1); v = ((near[l]*near[k]).fill_diagonal_(0)@f*f).sum(0).view(len(I), len(J)); out[I[:, None], J] = v; out[J[:, None], I] = v.T
    size = out.diagonal().clamp_min(0).sqrt(); return out/(size[:, None]*size).clamp_min(1e-300 if x.dtype == torch.float64 else 1e-38)


def exact_move(w: Weights, move: Weights, x: torch.Tensor, units: torch.Tensor) -> torch.Tensor:
    """(Delta_i^T H_ij Delta_j)^2 / (H_ii-term x H_jj-term) for the given units after the shared part is removed, exact over the images x and all classes."""
    a, o = forward(w, x); p = probabilities(o, w.shape); M = shared = total = 0.
    if w.shape.heads != 1:
        raise NotImplementedError('one classifier only')
    for c in range(w.shape.outputs):
        error = p.clone(); error[:, c] -= 1; S = pull(move, a, signals(w, a, error), error)*p[:, c:c+1].sqrt()
        t = S.sum(1); S = S[:, units]; M = M+S.T@S; shared = shared+t@S; total = total+t@t
    M = M-shared[:, None]*shared/total; size = M.diagonal(); return M*M/(size[:, None]*size).clamp_min(1e-300 if x.dtype == torch.float64 else 1e-38)
