"""Cross-check training labels and construct measurements of distant depth ratios."""

import numpy as np
import torch
import torch.nn.functional as F

from research_reset.architecture_v1.s9.experiment import ratio_error


def verified(primary, secondary, sparse):
    """Remove contradictory measurements; lack of a second observation is unknown."""
    valid = np.isfinite(primary) & (primary > 0)
    other = np.isfinite(secondary) & (secondary > 0)
    joint = valid & other
    gap = np.zeros(primary.shape, dtype=np.float32)
    gap[joint] = np.abs(np.log(primary[joint]) - np.log(secondary[joint]))
    agree = joint & (gap <= (.10 if sparse else .07))
    clean = np.where(valid & (~joint | agree), primary, np.inf)
    regions = []
    discrepancies = []
    h, w = primary.shape
    for r, ys in enumerate(np.array_split(np.arange(h), 8)):
        for c, xs in enumerate(np.array_split(np.arange(w), 12)):
            local = np.ix_(ys, xs)
            y, x = np.where(agree[local])
            both = joint[local]
            if len(y) < 12 or len(y) < .65 * both.sum():
                continue
            idx = np.ravel_multi_index((ys[y], xs[x]), primary.shape)
            a, b = (np.log(z.flat[idx]) for z in (primary, secondary))
            if any(np.quantile(values, .9) - np.quantile(values, .1) > .22 for values in (a, b)):
                continue
            if len(idx) > 64:
                idx = idx[np.linspace(0, len(idx) - 1, 64, dtype=int)]
            a, b = (float(np.log(z.flat[idx]).mean()) for z in (primary, secondary))
            regions.append((r, c, idx, a, b))
    pairs, gaps = [], []
    for i, (r, c, _, a, b) in enumerate(regions):
        for j in range(i):
            rr, cc, _, aa, bb = regions[j]
            if max(abs(r - rr), abs(c - cc)) < 4:
                continue
            g, ref = a - aa, b - bb
            discrepancies.append(abs(g - ref))
            if abs(g) >= .20 and g * ref > 0 and abs(g - ref) <= .08:
                pairs.append((i, j))
                gaps.append(g)
    qa = dict(primary=int(valid.sum()), secondary=int(other.sum()), overlap=int(joint.sum()),
              agreement=int(agree.sum()), removed=int((joint & ~agree).sum()),
              overlap_median_log_gap=float(np.median(gap[joint])) if joint.any() else None,
              regions=len(regions), candidate_pairs=len(discrepancies), pairs=len(pairs),
              candidate_median_log_gap=float(np.median(discrepancies)) if discrepancies else None)
    return clean, regions, pairs, gaps, qa


def relation_loss(z, regions, pairs, gaps):
    """Train log ratios of region depths; scene-wide multiplicative scale cancels."""
    if not pairs:
        return z.new_zeros(())
    # Recovered shifts may put some depths outside the camera; the lower bound
    # avoids nonfinite logs during adaptation. Ordinary losses still see them.
    log_z = z.flatten().clamp_min(.001).log()
    means = torch.stack([log_z[idx].mean() for _, _, idx, _, _ in regions])
    i, j = np.asarray(pairs).T
    return F.smooth_l1_loss(means[i] - means[j], z.new_tensor(gaps), beta=.10)


def wide_error(pred, gt, mask):
    h, w = gt.shape
    cells = (np.arange(h)[:, None] * 8 // h) * 12 + np.arange(w)[None, :] * 12 // w
    error, order, pairs = ratio_error(pred[mask], gt[mask], cells[mask])
    return dict(wide_error=error, wide_order_error=order, wide_pairs=pairs)
