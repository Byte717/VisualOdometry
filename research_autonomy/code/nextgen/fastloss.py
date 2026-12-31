"""Faster stand-ins for the two robust alignment solvers of MoGe's training loss and for its patch-anchor density weights (Y2, X38 speed;
TRAIN_SPEED.md). The MoGe loss terms themselves are unchanged: `solvers('fast')` swaps these functions into moge.train.losses for the
duration of a with-block, and `solvers('exact')` leaves MoGe's own in place.

MoGe's solvers (moge/utils/alignment.py) minimise the truncated weighted L1 alignment error
    F(s, t) = sum_j sum_c min(trunc, w_j |s src_jc + t_c - tgt_jc|)
over the scale s and a shift t (z only for the global term, xyz for the local patches) within the "anchored" family: one point a has
zero residual (t = tgt_a - s src_a on the shifted coordinates), and for each anchor the 1-D problem in s is solved exactly (sort-based).
MoGe tries every valid point as the anchor: O(n^2 log n) per map (n = 48^2 global, 24^2 / 12^2 per patch).
`align`: MoGe's exact 1-D solve with tied candidates evaluated once (at an exact fixed point, P2(a) online, every candidate ties and
MoGe's solve becomes O(n^2) per row); inside solvers('fast') MoGe's own solvers use it too.
Here: (1) the exact 1-D solve for an evenly spread subset of at most `anchors` anchors (`align`); (2) `refine` rounds inside
the same family, each keeping the better solution, so F can only fall: global (z shift): the best anchor for the current s (the exact 1-D
solve in t picks a zero-residual point), then the exact 1-D solve in s for it; local (xyz shift): the exact 1-D solves for the `anchors`
points with the smallest residual under the current (s, t). The local solver uses MoGe's own when that would not save work
(anchors (1 + refine) >= n / 2, e.g. the 12 x 12 grid of the level-16 patches).
The returned (s, t) are rebuilt from the chosen anchor and breakpoint with MoGe's own gathers, so the gradient path is MoGe's.
`compute_anchor_sampling_weight`: MoGe's Monte-Carlo density weights from the same two random draws (64 test offsets per pixel), computed
in row blocks with int32 flat indices instead of whole-map int64 index grids and a whole-map (H, W, 64, 3) gather of points.
test_train.py checks: F of the fast solution within 1e-3 (relative) of MoGe's on real-like maps, the loss terms within 1e-3, and the
weights' distribution."""
import contextlib
import math

import torch

DEFAULTS = {'anchors_global': 256, 'anchors_local': 32, 'refine': 3}


def _even_subset(valid: torch.Tensor, k: int):
    """(rows, cols) of at most k valid entries per row of valid (R, n), evenly spread over each row's valid entries."""
    rank = valid.long().cumsum(-1) - 1
    cnt = valid.sum(-1, keepdim=True).clamp_min(1)
    kk = torch.clamp(cnt, max=k)
    pick = valid & ((rank * kk) // cnt != ((rank - 1) * kk) // cnt) | (valid & (rank == 0))
    return torch.where(pick)


def align(x: torch.Tensor, y: torch.Tensor, w: torch.Tensor, trunc=None, eps: float = 1e-7):
    """moge.utils.alignment.align (the exact 1-D solve) with tied candidates evaluated once. MoGe evaluates F at every extremum i of its
    candidate list a_i = y_i / x_i with a full O(n) residual sum; equal a_i are the same candidate (same F, same left/right derivative),
    and at an exact fixed point (y = x, e.g. P2(a) with online targets) all n are equal and all are extrema: O(n^2) per row (8.6 s of a
    15 s step for the global term on the RTX 4060). Here only the first of each run of equal a_i (in sorted order) is kept, so a and the
    returned loss are MoGe's; the index may name another member of the tie (MoGe's own choice among equal minima is unspecified:
    scatter_min's indexed write). Otherwise a line-for-line copy of MoGe's truncated branch."""
    from moge.utils.alignment import _compute_residual, _pad_cumsum, _pad_inf, scatter_min
    x, y, w = torch.broadcast_tensors(x, y, w)
    if trunc is None:                                                # MoGe's untruncated branch (weighted median; no extrema list)
        sign = torch.sign(x)
        x, y = x * sign, y * sign
        y_div_x = y / x.clamp_min(eps)
        y_div_x, argsort = y_div_x.sort(dim=-1)
        wx = torch.gather(x * w, dim=-1, index=argsort)
        derivatives = 2 * wx.cumsum(dim=-1) - wx.sum(dim=-1, keepdim=True)
        search = torch.searchsorted(derivatives, torch.zeros_like(derivatives[..., :1]), side='left').clamp_max(derivatives.shape[-1] - 1)
        a = y_div_x.gather(dim=-1, index=search).squeeze(-1)
        index = argsort.gather(dim=-1, index=search).squeeze(-1)
        return a, (w * (a[..., None] * x - y).abs()).sum(dim=-1), index
    batch_shape = x.shape[:-1]
    batch_size = math.prod(batch_shape)
    x, y, w = x.reshape(-1, x.shape[-1]), y.reshape(-1, y.shape[-1]), w.reshape(-1, w.shape[-1])
    sign = torch.sign(x)
    x, y = x * sign, y * sign
    wx, wy = w * x, w * y
    xyw = torch.stack([x, y, w], dim=-1)
    y_div_x = A = y / x.clamp_min(eps)
    B = (wy - trunc) / wx.clamp_min(eps)
    C = (wy + trunc) / wx.clamp_min(eps)
    with torch.no_grad():
        A, A_argsort = A.sort(dim=-1)
        first = torch.ones_like(A, dtype=torch.bool)
        first[..., 1:] = A[..., 1:] != A[..., :-1]
        first = torch.zeros_like(first).scatter_(-1, A_argsort, first)          # per original position: first of its run of equal a
        Q_A = torch.cumsum(torch.gather(wx, dim=-1, index=A_argsort), dim=-1)
        A, Q_A = _pad_inf(A), _pad_cumsum(Q_A)
        B, B_argsort = B.sort(dim=-1)
        Q_B = torch.cumsum(torch.gather(wx, dim=-1, index=B_argsort), dim=-1)
        B, Q_B = _pad_inf(B), _pad_cumsum(Q_B)
        C, C_argsort = C.sort(dim=-1)
        Q_C = torch.cumsum(torch.gather(wx, dim=-1, index=C_argsort), dim=-1)
        C, Q_C = _pad_inf(C), _pad_cumsum(Q_C)
        j_A = torch.searchsorted(A, y_div_x, side='left').sub_(1)
        j_B = torch.searchsorted(B, y_div_x, side='left').sub_(1)
        j_C = torch.searchsorted(C, y_div_x, side='left').sub_(1)
        left_derivative = 2 * torch.gather(Q_A, dim=-1, index=j_A) - torch.gather(Q_B, dim=-1, index=j_B) - torch.gather(Q_C, dim=-1, index=j_C)
        j_A = torch.searchsorted(A, y_div_x, side='right').sub_(1)
        j_B = torch.searchsorted(B, y_div_x, side='right').sub_(1)
        j_C = torch.searchsorted(C, y_div_x, side='right').sub_(1)
        right_derivative = 2 * torch.gather(Q_A, dim=-1, index=j_A) - torch.gather(Q_B, dim=-1, index=j_B) - torch.gather(Q_C, dim=-1, index=j_C)
        is_extrema = (left_derivative < 0) & (right_derivative >= 0) & first
        is_extrema[..., 0] |= ~is_extrema.any(dim=-1)
        where_extrema_batch, where_extrema_index = torch.where(is_extrema)
        extrema_a = y_div_x[where_extrema_batch, where_extrema_index]
        split = (4096 ** 2) // x.shape[-1]
        extrema_value = torch.cat([_compute_residual(a_s[:, None], xyw[i_s, :, :], trunc)
                                   for a_s, i_s in zip(extrema_a.split(split), where_extrema_batch.split(split))])
        minima, indices = scatter_min(size=batch_size, dim=0, index=where_extrema_batch, src=extrema_value)
        index = where_extrema_index[indices]
    a = torch.gather(y, dim=-1, index=index[..., None]) / torch.gather(x, dim=-1, index=index[..., None]).clamp_min(eps)
    return a.reshape(batch_shape), minima.reshape(batch_shape), index.reshape(batch_shape)


def _residual_sum(s, src, tgt, w, trunc):
    """F per row: s (R,), src/tgt (R, m), w (R, m)."""
    r = (s[:, None] * src - tgt).abs() * w
    return (r.clamp_max(trunc) if trunc is not None else r).sum(-1)


def align_points_scale_z_shift(points_src, points_tgt, weight, trunc=None, anchors=None, refine=None):
    """Drop-in for moge.utils.alignment.align_points_scale_z_shift (same arguments and outputs)."""
    from moge.utils.alignment import scatter_min, split_batch_fwd
    anchors = int(anchors or DEFAULTS['anchors_global'])
    refine = DEFAULTS['refine'] if refine is None else int(refine)
    dtype, device = points_src.dtype, points_src.device
    batch_shape, n = points_src.shape[:-2], points_src.shape[-2]
    bs = math.prod(batch_shape)
    points_src, points_tgt, weight = points_src.reshape(bs, n, 3), points_tgt.reshape(bs, n, 3), weight.reshape(bs, n)
    with torch.no_grad():
        src, tgt = points_src.detach(), points_tgt.detach()
        w3 = weight[:, :, None].expand(-1, -1, 3).reshape(bs, 3 * n)
        ab, an = _even_subset(weight > 0, anchors)
        if ab.numel() == 0:                                          # nothing valid: MoGe's anchors are empty too
            ab, an = torch.arange(bs, device=device), torch.zeros(bs, dtype=torch.long, device=device)

        def anchored(rows, a):
            z0 = torch.zeros_like(src[rows, a, 2])
            sa = torch.stack([z0, z0, src[rows, a, 2]], -1)
            ta = torch.stack([z0, z0, tgt[rows, a, 2]], -1)
            return (src[rows] - sa[:, None]).flatten(-2), (tgt[rows] - ta[:, None]).flatten(-2)

        xs, ys = anchored(ab, an)
        sc, loss, idx = split_batch_fwd(align, max(1, (2 ** 20) // n), xs, ys, w3[ab], trunc)
        best, ia = scatter_min(size=bs, dim=0, index=ab, src=loss)
        ia = ia.clamp_min(0)
        anchor, index, scale, best = an[ia], idx[ia], sc[ia], best
        rows = torch.arange(bs, device=device)
        for _ in range(refine):
            # best anchor for the current scale: the exact 1-D solve in the z shift picks a zero-residual point
            _, _, a_new = align(torch.ones_like(src[..., 2]), tgt[..., 2] - scale[:, None] * src[..., 2], weight, trunc)
            xs, ys = anchored(rows, a_new)
            s_new, l_new, i_new = align(xs, ys, w3, trunc)
            better = l_new < best
            anchor, index, scale, best = (torch.where(better, a_new, anchor), torch.where(better, i_new, index), torch.where(better, s_new, scale),
                                          torch.where(better, l_new, best))
    index_2 = index
    index_1 = anchor * 3 + index_2 % 3
    zeros = torch.zeros((bs, n), device=device, dtype=dtype)
    tgt00z, src00z = torch.stack([zeros, zeros, points_tgt[..., 2]], -1), torch.stack([zeros, zeros, points_src[..., 2]], -1)
    tgt_1, src_1 = torch.gather(tgt00z.flatten(-2), 1, index_1[:, None]).squeeze(-1), torch.gather(src00z.flatten(-2), 1, index_1[:, None]).squeeze(-1)
    tgt_2, src_2 = torch.gather(points_tgt.flatten(-2), 1, index_2[:, None]).squeeze(-1), torch.gather(points_src.flatten(-2), 1, index_2[:, None]).squeeze(-1)
    scale = (tgt_2 - tgt_1) / torch.where(src_2 != src_1, src_2 - src_1, 1.0)
    shift = (torch.gather(tgt00z, 1, (index_1 // 3)[:, None, None].expand(-1, -1, 3)).squeeze(-2)
             - scale[:, None] * torch.gather(src00z, 1, (index_1 // 3)[:, None, None].expand(-1, -1, 3)).squeeze(-2))
    return scale.reshape(batch_shape), shift.reshape(*batch_shape, 3)


def align_points_scale_xyz_shift(points_src, points_tgt, weight, trunc=None, max_iters: int = 30, eps: float = 1e-6, anchors=None, refine=None):
    """Drop-in for moge.utils.alignment.align_points_scale_xyz_shift (same arguments and outputs)."""
    from moge.utils.alignment import scatter_min, split_batch_fwd
    from moge.utils.alignment import align_points_scale_xyz_shift as exact
    anchors = int(anchors or DEFAULTS['anchors_local'])
    refine = DEFAULTS['refine'] if refine is None else int(refine)
    batch_shape, n = points_src.shape[:-2], points_src.shape[-2]
    if anchors * (1 + refine) * 2 >= n:
        return exact(points_src, points_tgt, weight, trunc)
    bs = math.prod(batch_shape)
    points_src, points_tgt, weight = points_src.reshape(bs, n, 3), points_tgt.reshape(bs, n, 3), weight.reshape(bs, n)
    with torch.no_grad():
        src, tgt = points_src.detach(), points_tgt.detach()
        w3 = weight[:, :, None].expand(-1, -1, 3).reshape(bs, 3 * n)
        ab, an = _even_subset(weight > 0, anchors)
        if ab.numel() == 0:
            ab, an = torch.arange(bs, device=src.device), torch.zeros(bs, dtype=torch.long, device=src.device)
        xs = (src[ab] - src[ab, an][:, None]).flatten(-2)
        ys = (tgt[ab] - tgt[ab, an][:, None]).flatten(-2)
        sc, loss, idx = split_batch_fwd(align, (2 ** 20) // 2, xs, ys, w3[ab], trunc)
        best, ia = scatter_min(size=bs, dim=0, index=ab, src=loss)
        ia = ia.clamp_min(0)
        anchor, index, scale = an[ia], idx[ia], sc[ia]
        rows = torch.arange(bs, device=src.device)
        valid = weight > 0
        kres = min(n, anchors)
        for _ in range(refine):
            # candidates: the anchors whose own residual is smallest under the current (s, t); exact 1-D solves for each
            t_cur = tgt[rows, anchor] - scale[:, None] * src[rows, anchor]
            res = ((scale[:, None, None] * src + t_cur[:, None] - tgt).abs() * weight[..., None]).sum(-1)
            cand = torch.where(valid, res, torch.inf).topk(kres, dim=-1, largest=False).indices          # (bs, kres)
            ok = torch.gather(valid, 1, cand)
            cb = rows[:, None].expand(-1, kres)[ok]
            ca = cand[ok]
            xs = (src[cb] - src[cb, ca][:, None]).flatten(-2)
            ys = (tgt[cb] - tgt[cb, ca][:, None]).flatten(-2)
            s_new, l_new, i_new = split_batch_fwd(align, (2 ** 20) // 2, xs, ys, w3[cb], trunc)
            l_best, j = scatter_min(size=bs, dim=0, index=cb, src=l_new)
            j = j.clamp_min(0)
            better = l_best < best
            anchor, index, scale, best = (torch.where(better, ca[j], anchor), torch.where(better, i_new[j], index), torch.where(better, s_new[j], scale),
                                          torch.where(better, l_best, best))
    index_2 = index
    index_1 = anchor * 3 + index_2 % 3
    src_1, tgt_1 = torch.gather(points_src.flatten(-2), 1, index_1[:, None]).squeeze(-1), torch.gather(points_tgt.flatten(-2), 1, index_1[:, None]).squeeze(-1)
    src_2, tgt_2 = torch.gather(points_src.flatten(-2), 1, index_2[:, None]).squeeze(-1), torch.gather(points_tgt.flatten(-2), 1, index_2[:, None]).squeeze(-1)
    scale = (tgt_2 - tgt_1) / torch.where(src_2 != src_1, src_2 - src_1, 1.0)
    shift = (torch.gather(points_tgt, 1, (index_1 // 3)[:, None, None].expand(-1, -1, 3)).squeeze(-2)
             - scale[:, None] * torch.gather(points_src, 1, (index_1 // 3)[:, None, None].expand(-1, -1, 3)).squeeze(-2))
    return scale.reshape(batch_shape), shift.reshape(*batch_shape, 3)


def compute_anchor_sampling_weight(points: torch.Tensor, mask: torch.Tensor, radius_2d, radius_3d: torch.Tensor, num_test: int = 64) -> torch.Tensor:
    """Drop-in for moge.train.losses.compute_anchor_sampling_weight: same estimator and distribution, less memory traffic."""
    height, width = points.shape[-3:-1]
    lead = points.shape[:-3]
    dev = points.device
    r = int(radius_2d)
    pf = points.reshape(-1, height * width, 3)
    mf = mask.reshape(-1, height * width)
    r3 = radius_3d.expand(*lead, height, width).reshape(-1, height * width) if torch.is_tensor(radius_3d) else torch.full_like(mf, float(radius_3d), dtype=points.dtype)
    count = torch.empty(mf.shape, dtype=torch.float32, device=dev)
    di = torch.randint(-r, r + 1, (height, width, num_test), device=dev, dtype=torch.int32)    # MoGe's two draws, in its order
    dj = torch.randint(-r, r + 1, (height, width, num_test), device=dev, dtype=torch.int32)
    rows = max(1, (2 ** 22) // (width * num_test))
    for i0 in range(0, height, rows):
        h = min(rows, height - i0)
        ti = torch.arange(i0, i0 + h, device=dev, dtype=torch.int32)[:, None, None] + di[i0:i0 + h]
        tj = torch.arange(width, device=dev, dtype=torch.int32)[None, :, None] + dj[i0:i0 + h]
        inside = (ti >= 0) & (ti < height) & (tj >= 0) & (tj < width)
        flat = (ti.clamp(0, height - 1) * width + tj.clamp(0, width - 1)).reshape(-1).long()
        own = slice(i0 * width, (i0 + h) * width)
        for b in range(pf.shape[0]):
            q = pf[b].index_select(0, flat).reshape(h, width, num_test, 3)
            dist = (q - pf[b, own].reshape(h, width, 1, 3)).norm(dim=-1)
            ok = inside & mf[b].index_select(0, flat).reshape(h, width, num_test) & (dist <= r3[b, own].reshape(h, width, 1))
            count[b, own] = ok.sum(-1).reshape(-1).float()
    weight = 1 / count.clamp_min(1)
    weight = torch.where(mf, weight, 0).to(points.dtype)
    weight = weight / weight.sum(-1, keepdim=True).add(1e-7)
    return weight.reshape(*lead, height, width)


@contextlib.contextmanager
def solvers(kind: str = 'fast', **kw):
    """with solvers('fast'): MoGe's loss terms use the functions above, and MoGe's own solvers (align_points_z_shift, align_points_scale,
    the full-anchor xyz solve) use `align` above; 'exact': MoGe's own (no change)."""
    if kind == 'exact':
        yield
        return
    if kind != 'fast':
        raise ValueError(f'loss.solver {kind!r}: exact or fast')
    import functools
    import moge.train.losses as L
    import moge.utils.alignment as MA
    old = {k: getattr(L, k) for k in ('align_points_scale_z_shift', 'align_points_scale_xyz_shift', 'compute_anchor_sampling_weight')}
    old_align = MA.align
    MA.align = align
    L.align_points_scale_z_shift = functools.partial(align_points_scale_z_shift, anchors=kw.get('anchors_global'), refine=kw.get('refine'))
    L.align_points_scale_xyz_shift = functools.partial(align_points_scale_xyz_shift, anchors=kw.get('anchors_local'), refine=kw.get('refine'))
    L.compute_anchor_sampling_weight = compute_anchor_sampling_weight
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(L, k, v)
        MA.align = old_align
