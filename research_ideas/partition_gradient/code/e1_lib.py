"""E1 helpers: split the train set by a probe, train K nodes in parallel, merge.

Everything here is vectorised over many independent MLP copies ("instances"): the weights of
M copies are stacked along a leading axis and one batched matmul trains all of them at once.
All E1 tasks are binary (one logit, BCE).

Symbols
- K: number of nodes (shards). T: local SGD steps per node. B: batch size.
- theta0: base-model weights. theta_j: node j's weights after its local steps.
- Delta_j = theta_j - theta_start (the node's update in one round).
- lam merge: theta = theta_start + lam * sum_j Delta_j  (lam = 1/K is `avg`, lam = 1 is `sum`).
"""
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

import common as C

K = 4
T = 500
BS = 64
LRS = (0.01, 0.03, 0.1, 0.3)
LAMS = (0.25, 0.5, 0.75, 1.0, 1.5)
MOM = 0.9
N_FISHER = 32
PARTS = ('random', 'kmeans-x', 'kmeans-h', 'tree-err', 'svm-diff', 'weightclust', 'coclust', 'ntk')
# Not pre-registered (added after the smoke test showed loss-gradient NTK shards are label-pure):
# label-free NTK = cosine of per-example gradients of the LOGIT. Excluded from every H1.x pick.
EXTRA_PARTS = ('ntk-f',)
MASKABLE = ('weightclust', 'coclust')


# ----------------------------------------------------------------------------- base models

def arch(task, regime, cap_width=None):
    if regime == 'under':
        return [16] if task == 'digits2' else [32, 32]
    return [cap_width] if task == 'digits2' else [cap_width, cap_width]


def make_base(task, regime, seed, cap_width=None):
    """Base model per (task, regime, seed). under: first checkpoint with val >= 0.80; cap: 4000 steps."""
    D = C.TASKS[task](seed)
    widths = arch(task, regime, cap_width)
    m = C.MLP(D['d_in'], widths, D['n_out'], seed=seed)
    if regime == 'under':
        steps, _ = C.train_to_target(m, D, 0.80, lr=0.05, bs=64, seed=seed)
    else:
        b = C.Batches(len(D['Xtr']), 64, seed)
        C.sgd_steps(m, D['Xtr'], D['ytr'], D['n_out'], b, 4000, 0.05)
        steps = 4000
    m.eval()
    return D, m, {'widths': widths, 'base_steps': steps}


def model_params(model):
    """[W0, b0, W1, b1, ...] detached clones (no instance axis)."""
    out = []
    for L in model.layers:
        out += [L.weight.detach().clone(), L.bias.detach().clone()]
    return out


# ----------------------------------------------------------------------------- vectorised bank

def bank_forward(P, X):
    """P: [W0 (M,o,i), b0 (M,o), ...]; X: (M, B, d) per-instance batches or (N, d) shared. -> (M, B|N)."""
    h = X
    nl = len(P) // 2
    for l in range(nl):
        W, b = P[2 * l], P[2 * l + 1]
        h = torch.matmul(h, W.transpose(1, 2)) + b.unsqueeze(1)
        if l < nl - 1:
            h = F.relu(h)
    return h.squeeze(-1)


@torch.no_grad()
def bank_logits(P, X, chunk=32):
    """Logits of n stacked models on shared X (N, d) -> (n, N), chunked over models."""
    n = P[0].shape[0]
    outs = []
    for a in range(0, n, chunk):
        outs.append(bank_forward([p[a:a + chunk] for p in P], X))
    return torch.cat(outs, 0)


@torch.no_grad()
def metrics(logits, y):
    """logits (n, N), y (N,) -> acc (n,), loss (n,) as numpy."""
    yf = y.float().expand_as(logits)
    acc = ((logits > 0).long() == y).float().mean(1)
    loss = F.binary_cross_entropy_with_logits(logits, yf, reduction='none').mean(1)
    return acc.numpy().astype(float), loss.numpy().astype(float)


class Sampler:
    """With-replacement minibatch sampler for M instances, each restricted to its own shard."""

    def __init__(self, shard_list, gen):
        # shard_list: list (len M) of LongTensor index arrays (possibly empty)
        uniq, offs, sizes, chunks, pos = {}, [], [], [], 0
        for s in shard_list:
            key = id(s)
            if key not in uniq:
                uniq[key] = (pos, len(s))
                chunks.append(s if len(s) else torch.zeros(1, dtype=torch.long))
                pos += max(len(s), 1)
            o, n = uniq[key]
            offs.append(o)
            sizes.append(max(n, 1))
        self.order = torch.cat(chunks)
        self.off = torch.tensor(offs, dtype=torch.long)
        self.size = torch.tensor(sizes, dtype=torch.float64)
        self.empty = torch.tensor([len(s) == 0 for s in shard_list])
        self.gen = gen

    def __call__(self, B, sel=None):
        off, size = (self.off, self.size) if sel is None else (self.off[sel], self.size[sel])
        u = torch.rand(len(off), B, generator=self.gen, dtype=torch.float64)
        return self.order[off[:, None] + (u * size[:, None]).long()]


def _bce_sum(P, X, y, idx):
    out = bank_forward(P, X[idx])
    return F.binary_cross_entropy_with_logits(out, y[idx].float(), reduction='none').mean(1).sum()


def fisher_diag(Psub, X, y, sampler, sel, nb=N_FISHER, B=BS):
    """Diagonal Fisher per instance: mean over nb minibatches of the squared minibatch gradient, + 1e-8.
    Instances with an empty shard get 1e-8 everywhere (no information)."""
    Q = [p.detach().clone().requires_grad_(True) for p in Psub]
    acc = [torch.zeros_like(p) for p in Q]
    with torch.enable_grad():
        for _ in range(nb):
            idx = sampler(B, sel)
            g = torch.autograd.grad(_bce_sum(Q, X, y, idx), Q)
            for a, gi in zip(acc, g):
                a.add_(gi.detach() ** 2)
    emp = sampler.empty[sel]
    out = []
    for a in acc:
        f = a / nb + 1e-8
        f[emp] = 1e-8
        out.append(f)
    return out


def neuron_masks(base, neuron_idx):
    """Masks for one disjoint node: layer-1 rows + layer-1 bias entries + matching layer-2 columns."""
    masks = [torch.zeros_like(p) for p in base]
    ni = torch.as_tensor(neuron_idx, dtype=torch.long)
    if len(ni):
        masks[0][ni, :] = 1.0
        masks[1][ni] = 1.0
        masks[2][:, ni] = 1.0
    return masks


def run_engine(base, X, y, shards, groups, k, B, steps, round_len, gen, neuron_groups=None):
    """Train len(groups) * k MLP instances at once.

    groups: list of dicts {'p', 'merge' in ('none','lam','fisher'), 'lam', 'lr', 'masked'}.
      'none'  -> no merge in the loop (R = 1); the caller merges the returned node weights.
      'lam'/'fisher' -> merged every `round_len` steps and after the last step (R = steps/round_len);
      momentum buffers of merged instances are reset after every merge.
    shards[p]: list of k LongTensors of train indices; neuron_groups[p]: list of k neuron index arrays.
    Returns (nodes, merged): nodes = list of (G, k, *s) node weights after the last local step
    (before the final merge); merged = list of (G, *s) merged weights (meaningful only for merged groups).
    """
    G = len(groups)
    M = G * k
    P = [p.unsqueeze(0).repeat(M, *([1] * p.dim())).clone().requires_grad_(True) for p in base]
    shard_list = [shards[g['p']][j] for g in groups for j in range(k)]
    samp = Sampler(shard_list, gen)
    lr = torch.tensor([g['lr'] for g in groups for _ in range(k)], dtype=torch.float32)
    lr[samp.empty] = 0.0
    lrs = [lr.view(M, *([1] * (p.dim() - 1))) for p in P]
    masks = None
    if any(g.get('masked') for g in groups):
        masks = [torch.ones_like(p) for p in P]
        for gi, g in enumerate(groups):
            if g.get('masked'):
                for j in range(k):
                    mj = neuron_masks(base, neuron_groups[g['p']][j])
                    for mm, m1 in zip(masks, mj):
                        mm[gi * k + j] = m1
    buf = [torch.zeros_like(p) for p in P]
    lam_g = [gi for gi, g in enumerate(groups) if g['merge'] == 'lam']
    fis_g = [gi for gi, g in enumerate(groups) if g['merge'] == 'fisher']
    ar = torch.arange(k)
    Gl = torch.tensor(lam_g, dtype=torch.long)[:, None] * k + ar if lam_g else None
    Gf = torch.tensor(fis_g, dtype=torch.long)[:, None] * k + ar if fis_g else None
    lamv = torch.tensor([groups[gi]['lam'] for gi in lam_g], dtype=torch.float32)
    start_l = [p.unsqueeze(0).repeat(len(lam_g), *([1] * p.dim())).clone() for p in base] if lam_g else None
    merged_inst = torch.cat([x.flatten() for x in (Gl, Gf) if x is not None]) if (lam_g or fis_g) else None

    def do_merge():
        with torch.no_grad():
            if lam_g:
                for pi, p in enumerate(P):
                    pg = p[Gl]
                    st = start_l[pi]
                    lv = lamv.view(-1, *([1] * (st.dim() - 1)))
                    new = st + lv * (pg - st.unsqueeze(1)).sum(1)
                    p[Gl.flatten()] = new.unsqueeze(1).expand_as(pg).reshape(-1, *new.shape[1:])
                    start_l[pi] = new
            if fis_g:
                sel = Gf.flatten()
                Fd = fisher_diag([p[sel] for p in P], X, y, samp, sel)
                for pi, p in enumerate(P):
                    pg = p[Gf]
                    f = Fd[pi].view(pg.shape)
                    new = (f * pg).sum(1) / f.sum(1)
                    p[sel] = new.unsqueeze(1).expand_as(pg).reshape(-1, *new.shape[1:])
            for b in buf:
                b[merged_inst] = 0.0

    nodes = None
    for s in range(steps):
        if round_len and s > 0 and s % round_len == 0 and merged_inst is not None:
            do_merge()
        idx = samp(B)
        grads = torch.autograd.grad(_bce_sum(P, X, y, idx), P)
        with torch.no_grad():
            for i, (p, g) in enumerate(zip(P, grads)):
                if masks is not None:
                    g = g * masks[i]
                buf[i].mul_(MOM).add_(g)
                p.sub_(lrs[i] * buf[i])
    nodes = [p.detach().clone().view(G, k, *p.shape[1:]) for p in P]
    if merged_inst is not None:
        do_merge()
    merged = [p.detach().view(G, k, *p.shape[1:])[:, 0].clone() for p in P]
    return nodes, merged, samp


# ----------------------------------------------------------------------------- partitions

def per_example_grads(model, X, y, chunk=2000, target='loss'):
    """Per-example gradients (N, n_params) of the BCE loss (target='loss') or of the logit ('logit')."""
    from torch.func import functional_call, grad, vmap
    params = {n: p.detach() for n, p in model.named_parameters()}

    def l1(p, x, t):
        out = functional_call(model, p, (x.unsqueeze(0),)).reshape(())
        if target == 'logit':
            return out
        return F.binary_cross_entropy_with_logits(out, t.float())

    gfun = vmap(grad(l1), in_dims=(None, 0, 0))
    rows = []
    for a in range(0, len(X), chunk):
        g = gfun(params, X[a:a + chunk], y[a:a + chunk])
        rows.append(torch.cat([g[n].reshape(len(g[n]), -1) for n in params], 1))
    return torch.cat(rows, 0)


def _fill_to_k(labels, k, rng):
    """If fewer than k non-empty groups exist, split the largest group at random until k groups."""
    labels = labels.copy()
    uniq = list(np.unique(labels))
    remap = {u: i for i, u in enumerate(uniq)}
    labels = np.array([remap[v] for v in labels])
    n_split = 0
    while len(np.unique(labels)) < k:
        sizes = np.bincount(labels, minlength=k)
        big = int(sizes.argmax())
        members = np.where(labels == big)[0]
        half = rng.permutation(members)[:len(members) // 2]
        labels[half] = len(np.unique(labels))
        n_split += 1
    return labels, n_split


def _group_scores(H1, s_norm, groups, k):
    """Mean normalised activation of each neuron group: (N, k); empty groups score -inf."""
    Z = H1 / s_norm
    out = np.full((len(H1), k), -np.inf)
    for j in range(k):
        if len(groups[j]):
            out[:, j] = Z[:, groups[j]].mean(1)
    return out


def build_partitions(D, model, seed, k=K):
    """All 8 partitions of the train set, built from the base model and train data only.

    Returns dict p -> {'labels' (Ntr,), 'val' (Nva,) label-free val assignment or None,
    'neurons' list of k layer-1 neuron index arrays or None, 'info': {...}} and the per-example
    gradient matrix of the base model on train (for c and ntk).
    """
    from sklearn.cluster import KMeans, SpectralClustering, SpectralCoclustering
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier

    rng = np.random.default_rng(1_000_000 + seed)
    Xtr, ytr, Xva = D['Xtr'], D['ytr'], D['Xva']
    Ntr = len(Xtr)
    with torch.no_grad():
        Htr = [h.numpy() for h in model.hidden(Xtr)]
        Hva = [h.numpy() for h in model.hidden(Xva)]
        correct = ((model(Xtr) > 0).long() == ytr).numpy().astype(int)
    xtr, xva = Xtr.numpy(), Xva.numpy()
    out = {}
    width1 = Htr[0].shape[1]

    t0 = time.time()
    lab = np.arange(Ntr) % k
    out['random'] = {'labels': rng.permutation(lab), 'val': None, 'neurons': None, 'info': {}}

    km = KMeans(n_clusters=k, n_init=4, random_state=seed).fit(xtr)
    out['kmeans-x'] = {'labels': km.labels_.copy(), 'val': km.predict(xva), 'neurons': None, 'info': {}}

    km = KMeans(n_clusters=k, n_init=4, random_state=seed).fit(Htr[-1])
    lab, ns = _fill_to_k(km.labels_, k, rng)
    out['kmeans-h'] = {'labels': lab, 'val': km.predict(Hva[-1]) if ns == 0 else None, 'neurons': None,
                       'info': {'n_random_splits': ns}}

    tr = DecisionTreeClassifier(max_leaf_nodes=k, min_samples_leaf=0.05, random_state=seed).fit(Htr[-1], correct)
    leaves = tr.apply(Htr[-1])
    leaf_ids = np.unique(leaves)
    lmap = {l: i for i, l in enumerate(leaf_ids)}
    lab0 = np.array([lmap[l] for l in leaves])
    lab, ns = _fill_to_k(lab0, k, rng)
    va = None
    if ns == 0:
        va = np.array([lmap.get(l, -1) for l in tr.apply(Hva[-1])])
    out['tree-err'] = {'labels': lab, 'val': va, 'neurons': None,
                       'info': {'n_leaves': int(len(leaf_ids)), 'n_random_splits': ns}}

    sub = rng.permutation(Ntr)[:min(2000, Ntr)]
    svm_info = {'subsample': int(len(sub)), 'frac_correct': float(correct.mean())}
    if len(np.unique(correct[sub])) == 2:
        svm = SVC(kernel='rbf', C=1.0, gamma='scale').fit(xtr[sub], correct[sub])
        dv = svm.decision_function(xtr)
        edges = np.quantile(dv, [(j + 1) / k for j in range(k - 1)])
        out['svm-diff'] = {'labels': np.searchsorted(edges, dv), 'val': np.searchsorted(edges, svm.decision_function(xva)),
                           'neurons': None, 'info': svm_info}
    else:  # cannot fit: one class only; fall back to random strata (reported)
        svm_info['fallback_random'] = True
        out['svm-diff'] = {'labels': rng.permutation(np.arange(Ntr) % k), 'val': None, 'neurons': None, 'info': svm_info}

    # weightclust: spectral clustering (RBF, median-heuristic bandwidth) of layer-1 incoming weights
    W0 = model.layers[0].weight.detach().numpy()
    b0 = model.layers[0].bias.detach().numpy()
    s_norm = Htr[0].mean(0) + 1e-8
    if width1 >= k:
        feats = np.concatenate([W0, b0[:, None]], 1)
        d2 = ((feats[:, None, :] - feats[None, :, :]) ** 2).sum(-1)
        med = float(np.median(d2[np.triu_indices(len(feats), 1)]))
        sc = SpectralClustering(n_clusters=k, affinity='rbf', gamma=1.0 / max(med, 1e-12), random_state=seed).fit(feats)
        ngr = [np.where(sc.labels_ == j)[0] for j in range(k)]
        lab = _group_scores(Htr[0], s_norm, ngr, k).argmax(1)
        va = _group_scores(Hva[0], s_norm, ngr, k).argmax(1)
        out['weightclust'] = {'labels': lab, 'val': va, 'neurons': ngr,
                              'info': {'neuron_group_sizes': [int(len(g)) for g in ngr], 'gamma': 1.0 / max(med, 1e-12)}}
        cc = SpectralCoclustering(n_clusters=k, random_state=seed).fit(Htr[0] + 1e-6)
        ngr = [np.where(cc.column_labels_ == j)[0] for j in range(k)]
        lab = cc.row_labels_.copy()
        va = _group_scores(Hva[0], s_norm, ngr, k).argmax(1)  # approximate label-free val rule
        out['coclust'] = {'labels': lab, 'val': va, 'neurons': ngr,
                          'info': {'neuron_group_sizes': [int(len(g)) for g in ngr]}}
    t_simple = time.time() - t0

    # ntk: spectral clustering of per-example loss-gradient cosine similarity (2000 subsample)
    t1 = time.time()
    Gx = per_example_grads(model, Xtr, ytr)
    Gn = Gx / (Gx.norm(dim=1, keepdim=True) + 1e-12)
    sub = torch.as_tensor(rng.permutation(Ntr)[:min(2000, Ntr)])
    A = (Gn[sub] @ Gn[sub].T).clamp_min(0).double().numpy()
    sc = SpectralClustering(n_clusters=k, affinity='precomputed', random_state=seed).fit(A)
    lab = np.full(Ntr, -1)
    lab[sub.numpy()] = sc.labels_
    means = torch.stack([Gx[sub[torch.as_tensor(sc.labels_ == j)]].mean(0) if (sc.labels_ == j).any()
                         else torch.zeros(Gx.shape[1]) for j in range(k)])
    means_n = means / (means.norm(dim=1, keepdim=True) + 1e-12)
    rest = np.where(lab < 0)[0]
    if len(rest):
        lab[rest] = (Gn[torch.as_tensor(rest)] @ means_n.T).argmax(1).numpy()
    out['ntk'] = {'labels': lab, 'val': None, 'neurons': None, 'info': {'subsample': int(len(sub))}}
    t_ntk = time.time() - t1

    # ntk-f (exploratory): same construction on gradients of the logit (label-free, so val is assignable)
    Gf = per_example_grads(model, Xtr, ytr, target='logit')
    Gfn = Gf / (Gf.norm(dim=1, keepdim=True) + 1e-12)
    A = (Gfn[sub] @ Gfn[sub].T).clamp_min(0).double().numpy()
    sc = SpectralClustering(n_clusters=k, affinity='precomputed', random_state=seed).fit(A)
    lab = np.full(Ntr, -1)
    lab[sub.numpy()] = sc.labels_
    means = torch.stack([Gf[sub[torch.as_tensor(sc.labels_ == j)]].mean(0) if (sc.labels_ == j).any()
                         else torch.zeros(Gf.shape[1]) for j in range(k)])
    means_n = means / (means.norm(dim=1, keepdim=True) + 1e-12)
    rest = np.where(lab < 0)[0]
    if len(rest):
        lab[rest] = (Gfn[torch.as_tensor(rest)] @ means_n.T).argmax(1).numpy()
    Gv = per_example_grads(model, Xva, D['yva'], target='logit')
    Gvn = Gv / (Gv.norm(dim=1, keepdim=True) + 1e-12)
    va = (Gvn @ means_n.T).argmax(1).numpy()
    out['ntk-f'] = {'labels': lab, 'val': va, 'neurons': None, 'info': {'subsample': int(len(sub)), 'exploratory': True}}
    return out, Gx, {'t_partitions_s': round(t_simple, 2), 't_ntk_s': round(t_ntk, 2), 'base_train_acc': float(correct.mean())}


def alignment_c(Gx, labels, k=K):
    """c = sum_{j!=k} gbar_j . gbar_k / sum_j |gbar_j|^2 (as written in the SPEC; equals K-1 for identical
    shard gradients). Also returns c_norm = c / (K-1) (1 for identical, 0 for orthogonal shard gradients)."""
    gb = torch.stack([Gx[torch.as_tensor(labels == j)].mean(0) if (labels == j).any() else torch.zeros(Gx.shape[1])
                      for j in range(k)]).double()
    tot = gb.sum(0)
    sq = (gb ** 2).sum()
    c = float(((tot ** 2).sum() - sq) / sq)
    return c, c / (k - 1)


def fit_router(Xtr, labels, Xva, seed, k=K):
    from sklearn.tree import DecisionTreeClassifier
    rt = DecisionTreeClassifier(max_depth=6, random_state=seed).fit(Xtr.numpy(), labels)
    return rt


def router_proba(rt, X, k=K):
    pr = rt.predict_proba(X.numpy())
    out = np.zeros((len(X), k))
    out[:, rt.classes_.astype(int)] = pr
    return torch.tensor(out, dtype=torch.float32)


# ----------------------------------------------------------------------------- merges and routed models

def lam_merge(nodes, theta0, lam):
    """nodes: list of (G, k, *s); theta0: list of (*s). -> list of (G, *s)."""
    return [t0.unsqueeze(0) + lam * (p - t0.unsqueeze(0).unsqueeze(0)).sum(1) for p, t0 in zip(nodes, theta0)]


def fisher_merge(nodes, Fd):
    return [(f * p).sum(1) / f.sum(1) for p, f in zip(nodes, Fd)]


@torch.no_grad()
def route_logits(nodes, proba, X, hard=True, chunk=8):
    """Routed / weight-mixed predictions for G groups of k specialists.

    nodes: list of (G, k, *s); proba: (G, N, k) router probabilities per group.
    hard=True  (route): output of specialist argmax_j a_j(x).
    hard=False (softmix): theta(x) = sum_j a_j(x) theta_j  (== theta0 + sum_j a_j Delta_j since sum a = 1),
      evaluated exactly per layer: z_l(x) = sum_j a_j(x) (W_j^l h_{l-1}(x) + b_j^l), h_l = relu(z_l).
    """
    G, k = nodes[0].shape[:2]
    nl = len(nodes) // 2
    outs = []
    for a in range(0, G, chunk):
        Pn = [p[a:a + chunk] for p in nodes]
        pr = proba[a:a + chunk]  # (g, N, k)
        g = Pn[0].shape[0]
        if hard:
            flat = [p.reshape(g * k, *p.shape[2:]) for p in Pn]
            lo = bank_forward(flat, X).view(g, k, -1)  # (g, k, N)
            choice = pr.argmax(-1)  # (g, N)
            outs.append(lo.gather(1, choice.unsqueeze(1)).squeeze(1))
        else:
            h = X.unsqueeze(0).expand(g, *X.shape)  # (g, N, d)
            for l in range(nl):
                W, b = Pn[2 * l], Pn[2 * l + 1]  # (g, k, o, i), (g, k, o)
                z = torch.einsum('gni,gkoi->gkno', h, W) + b.unsqueeze(2)
                z = (pr.permute(0, 2, 1).unsqueeze(-1) * z).sum(1)  # (g, N, o)
                h = F.relu(z) if l < nl - 1 else z
            outs.append(h.squeeze(-1))
    return torch.cat(outs, 0)
