"""Groups of units (SPEC 5.3), always with the same number of units of every layer in every group. All of it runs on the GPU, without a loop over units.
labels: layers x units -> group."""
import math
from itertools import permutations

import torch

DENSE = 1024                    # up to this many units: all eigenvectors at once
VECTORS, SEARCH, DEPTH = 16, 32, 8
STARTS, TURNS, SWEEPS = 8, 5, 10
CANDIDATES = 128               # units per layer and group that one move of the swaps looks at
ENOUGH, LEAST = 1e-4, 1e-6      # share of the whole coupling: a sweep that adds less is the last one; a move that adds less is rounding noise (two groups that change places gain exactly nothing)


def random_labels(layers: int, width: int, groups: int, g: torch.Generator, device='cpu') -> torch.Tensor:
    return torch.stack([torch.randperm(width, generator=g) % groups for _ in range(layers)]).to(device)


def same_idle(labels: torch.Tensor, idle: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    """Random partners, but as many units without signal in every group as in `labels`: the live units of each layer change places among themselves, the idle ones stay.
    Raising the coupling inside the groups collects idle units; random groups cannot do that, and it may help whoever the partners are. idle: layers x units."""
    out = labels.clone()
    for l, still in enumerate(idle):
        live = torch.nonzero(~still).flatten(); out[l, live] = labels[l, live[torch.randperm(len(live), generator=g).to(live.device)]]
    return out


def leading(q: torch.Tensor, g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor, int]:
    """The 16 leading eigenvectors of the degree-scaled q (units without coupling: zero rows), their eigenvalues, and the work done.
    Large q: block Krylov search, 8 products with 32 vectors.
    eigh works in 64 bits: in 32 bits it returned nan for a sound matrix (seen once on made-up images, width 256)."""
    N = len(q); degree = q.sum(1); scale = torch.where(degree > 0, degree, torch.ones_like(degree)).rsqrt()*(degree > 0); k = min(VECTORS, N)
    if N <= DENSE:
        value, vector = torch.linalg.eigh((scale[:, None]*q*scale).double()); return vector[:, -k:].to(q), value[-k:].to(q), 10*N**3
    y = torch.randn(N, SEARCH, generator=g).to(q)*(degree > 0)[:, None]; basis, image = y[:, :0], y[:, :0]
    for _ in range(DEPTH):
        for _ in range(2):
            y = y-basis@(basis.T@y)
            y = torch.linalg.qr(y)[0]
        basis = torch.cat([basis, y], 1); y = scale[:, None]*(q@(scale[:, None]*y)); image = torch.cat([image, y], 1)
    small = (basis.T@image).double(); value, turn = torch.linalg.eigh((small+small.T)/2); K = basis.shape[1]
    return basis@turn[:, -k:].to(q), value[-k:].to(q), DEPTH*N*N*SEARCH+4*N*SEARCH*K*(DEPTH-1)//2+4*N*SEARCH**2*DEPTH+N*K*K+10*K**3+N*K*k


def even_split(cost: torch.Tensor) -> torch.Tensor:
    """Cheapest group for every unit, with equal numbers: units apply to their cheapest open group, a full group keeps those with most to lose elsewhere.
    cost: ... x units x groups. A round fills at least one group or places everybody, so `groups` rounds are enough."""
    n, G = cost.shape[-2:]; room = torch.full((*cost.shape[:-2], 1, G), n//G, device=cost.device); label = torch.full(cost.shape[:-1], -1, device=cost.device)
    group, line = torch.arange(G, device=cost.device), torch.arange(n, device=cost.device)[:, None].expand(cost.shape)
    for _ in range(G):
        best, choice = cost.masked_fill(room == 0, torch.inf).topk(2, largest=False)
        loses = torch.nan_to_num(best[..., 1]-best[..., 0], posinf=0.); applies = (label < 0)[..., None] & (choice[..., :1] == group)
        order = torch.where(applies, loses[..., None], -torch.inf).argsort(dim=-2, descending=True)
        taken = applies & (torch.empty_like(order).scatter_(-2, order, line) < room); label = torch.where(taken.any(-1), choice[..., 0], label); room = room-taken.sum(-2, keepdim=True)
    return label


def cluster(points: torch.Tensor, live: torch.Tensor, groups: int, g: torch.Generator) -> torch.Tensor:
    """k-means with equal numbers per layer, from 8 starts at once -> starts x layers x units. points: layers x units x axes. Units without coupling fill up at random."""
    L, n, k = points.shape; flat = points.reshape(-1, k); alive = live.flatten().to(flat)
    pick = lambda weight: torch.searchsorted(weight.cumsum(-1), torch.rand(STARTS, 1, generator=g).to(flat)*weight.sum(-1, keepdim=True), right=True).clamp_max(L*n-1)[:, 0]
    centre = flat[pick(alive.expand(STARTS, -1).contiguous())][:, None]
    for _ in range(groups-1):                                           # each further centre far away from those before
        centre = torch.cat([centre, flat[pick(torch.cdist(flat.expand(STARTS, -1, -1), centre).amin(-1)**2*alive)][:, None]], 1)
    lots = torch.rand(STARTS, L, n, groups, generator=g).to(flat)*1e-9
    for _ in range(TURNS):
        cost = (centre**2).sum(-1)[:, None]-2*flat@centre.transpose(1, 2)
        label = even_split(torch.where(live[..., None], cost.view(STARTS, L, n, groups), lots)); member = torch.nn.functional.one_hot(label.flatten(1), groups).to(flat)*alive[:, None]
        centre = member.transpose(1, 2)@flat/member.sum(1).clamp_min(1)[..., None]
    return label


def inside(q: torch.Tensor, labels: torch.Tensor, groups: int) -> torch.Tensor:
    """Share of the coupling that lies inside the groups. q has a zero diagonal."""
    member = torch.nn.functional.one_hot(labels.flatten(-2), groups).to(q); return ((q@member)*member).sum((-1, -2))/q.sum()


def swap(q: torch.Tensor, labels: torch.Tensor, groups: int) -> tuple[torch.Tensor, int]:
    """Swaps of two units of one layer while the coupling inside the groups grows, at most 10 sweeps over all pairs of groups.
    One move lines up, in every layer, the units of the two groups by their gain, puts the pairs of all layers in one order and swaps the first k pairs, with the k whose exact total gain is largest (what the swapped units mean to each other included). So the total never falls."""
    L, n = labels.shape; K = min(n//groups, CANDIDATES); label = labels.flatten().clone(); near = q@torch.nn.functional.one_hot(label, groups).to(q); sweeps = 0
    sign = torch.ones(2*L*K, device=q.device, dtype=q.dtype); sign[1::2] = -1; pair = torch.arange(2*L*K, device=q.device)//2; first = torch.arange(L, device=q.device)[:, None]*n; whole = q.sum().abs()
    while sweeps < SWEEPS:
        sweeps += 1; grown = 0.
        for a in range(groups):
            for b in range(a+1, groups):
                gain = near[:, b]-near[:, a]; away, i = torch.where(label == a, gain, -torch.inf).view(L, n).topk(K); back, j = torch.where(label == b, -gain, -torch.inf).view(L, n).topk(K)
                order = (away+back).flatten().argsort(descending=True); unit = torch.stack([(i+first).flatten()[order], (j+first).flatten()[order]], 1).flatten(); block = q[unit]
                among = 2*((block[:, unit].tril()@sign)*sign).cumsum(0)[1::2]; best, k = ((away+back).flatten()[order].cumsum(0)+among).max(0)
                s = sign*((pair <= k) & (best > LEAST*whole)); label[unit] += ((b-a)*s).long(); shift = s@block; near[:, b] += shift; near[:, a] -= shift; grown = grown+best.clamp_min(0)
        if not grown > ENOUGH*whole:
            break
    return label.view(L, n), sweeps


def swap_work(N: int, layers: int, groups: int, sweeps: int) -> int:
    U = 2*layers*min(N//layers//groups, CANDIDATES); return sweeps*groups*(groups-1)//2*(U*N+U*U)


def coupled_labels(q: torch.Tensor, layers: int, groups: int, g: torch.Generator) -> tuple[torch.Tensor, float]:
    """Coupling groups from q, and the work this took."""
    N = len(q); n = N//layers; live = (q.sum(1) > 0).view(layers, n); vector, value, work = leading(q, g)
    points = vector*value.clamp_min(0); size = points.norm(dim=1, keepdim=True); points = points/torch.where(size > 0, size, torch.ones_like(size))
    starts = cluster(points.view(layers, n, -1), live, groups, g); best = starts[inside(q, starts, groups).argmax()]
    label, sweeps = swap(q, best, groups); k = points.shape[1]
    return label, work+STARTS*TURNS*2*N*k*groups+(STARTS+1)*N*N*groups+swap_work(N, layers, groups, sweeps)


def split_labels(q: torch.Tensor, layers: int, groups: int, g: torch.Generator) -> tuple[torch.Tensor, float]:
    """The worst case (arm AN): random groups, then swaps that push the strongest pairs apart."""
    N = len(q); label, sweeps = swap(-q, random_labels(layers, N//layers, groups, g, q.device), groups)
    return label, N*N*groups+swap_work(N, layers, groups, sweeps)


def same_names(labels: torch.Tensor, old: torch.Tensor, groups: int) -> torch.Tensor:
    """The groups numbered so that as few units as possible change their GPU."""
    common = torch.bincount((labels*groups+old).flatten(), minlength=groups**2).view(groups, groups).tolist()
    best = max(permutations(range(groups)), key=lambda p: sum(common[i][p[i]] for i in range(groups)))
    return torch.tensor(best, device=labels.device)[labels]


def extra_share(raw: torch.Tensor, labels: torch.Tensor, groups: int) -> float:
    """groups x share of the coupling inside the groups - 1, on the values before max(0, .): 0 for random groups.
    A total that is not above zero has no shares: nan, and with nan the halves never agree."""
    return float(groups*inside(raw, labels, groups)-1) if raw.sum() > 0 else math.nan


def beyond_strength(raw: torch.Tensor, labels: torch.Tensor, groups: int) -> float:
    """For the report only: the extra share without what comes from groups of unequal strength. Collecting all idle units in one group alone gives an extra share above 0, but 0 here. nan without a total above zero."""
    if not raw.sum() > 0:
        return math.nan
    member = torch.nn.functional.one_hot(labels.flatten(), groups).to(raw); strength = (raw.sum(1)@member)/raw.sum(); return float(groups*(inside(raw, labels, groups)-(strength**2).sum()))


def agreement(c, layers: int, groups: int, g: torch.Generator) -> dict:
    """Stage 1c: groups made from one half alone, judged on that half (own) and on the other half. beyond_strength: the other half without what comes from groups of unequal strength (report only)."""
    own, other, beyond = [], [], []
    for i, q in enumerate(c.halves):
        label = coupled_labels(q, layers, groups, g)[0]; own.append(extra_share(c.raw[i], label, groups)); other.append(extra_share(c.raw[1-i], label, groups)); beyond.append(beyond_strength(c.raw[1-i], label, groups))
    a, b = sum(own)/2, sum(other)/2
    return {'own': a, 'other': b, 'agree': bool(a < .1 or b >= .8*a), 'other_beyond_strength': sum(beyond)/2, 'mean_raw': [float(r.mean()) for r in c.raw]}
