# Descriptive only (not the registered estimator): paired family-mean differences vs L of |focal_log_err| and |s_i|
# (U rows, status ok, ids common to both), pooled as the mean over families; group bootstrap stratified by family.
import csv, math, random, collections, sys
X = 'DepthModelMax_Research/campaigns/v5_macos_20261216/experiments'
def load(path, mode='U'):
    out = {}
    for r in csv.DictReader(open(path + '/per_image.csv')):
        if r['mode'] == mode and r['status'] == 'ok':
            out[r['id']] = r
    return out
L = load(f'{X}/VOD-E022_b1_heal_tied_heads/harness_reads/L1200_dev')
rows = {
  'ViT-B': f'{X}/VOD-E022_b1_heal_tied_heads/harness_reads/B1200_dev',
  'T-ps+wf u0': f'{X}/VOD-E022_b1_heal_tied_heads/harness_reads/VOD-E022_b1_heal_tied_heads@u0000_dev',
  'b1 u250': f'{X}/VOD-E022_b1_heal_tied_heads/harness_reads/VOD-E022_b1_heal_tied_heads@u0250_dev',
  'a u250': f'{X}/VOD-E022_a_heal_tied_lr2e5/harness_reads/VOD-E022_a_heal_tied_lr2e5@u0250_dev',
  'W-ridge u0': f'{X}/VOD-E022_b2_heal_width_heads/harness_reads/VOD-E022_b2_heal_width_heads@u0000_dev',
  'b2 u250': f'{X}/VOD-E022_b2_heal_width_heads/harness_reads/VOD-E022_b2_heal_width_heads@u0250_dev',
  'a2 u250': f'{X}/VOD-E022_a2_heal_width_lr2e5/harness_reads/VOD-E022_a2_heal_width_lr2e5@u0250_dev',
  'E017 tied u250': f'{X}/VOD-E017_heal_tied/harness_reads/VOD-E017_heal_tied@u0250_dev',
  'E017 width u250': f'{X}/VOD-E017_heal_width/harness_reads/VOD-E017_heal_width@u0250_dev',
}
def stat(R, col, groups_sel):
    fam = collections.defaultdict(lambda: [0.0, 0])
    for (f, g), ids in groups_sel:
        for i in ids:
            d = abs(float(R[i][col])) - abs(float(L[i][col]))
            fam[f][0] += d; fam[f][1] += 1
    return 100 * sum(v[0] / v[1] for v in fam.values()) / len(fam)
for name, p in rows.items():
    R = load(p)
    ids = [i for i in R if i in L and all(math.isfinite(float(R[i][c])) and math.isfinite(float(L[i][c])) for c in ('focal_log_err', 's_i'))]
    groups = collections.defaultdict(list)
    for i in ids:
        groups[(R[i]['family'], R[i]['group'])].append(i)
    byfam = collections.defaultdict(list)
    for k, v in groups.items():
        byfam[k[0]].append((k, v))
    base = list(groups.items())
    res = {}
    for col in ('focal_log_err', 's_i'):
        pt = stat(R, col, base)
        rng = random.Random(20261224)
        bs = []
        for _ in range(2000):
            sel = []
            for f, gl in byfam.items():
                sel += [gl[rng.randrange(len(gl))] for _ in gl]
            bs.append(stat(R, col, sel))
        bs.sort()
        res[col] = (pt, bs[int(0.05 * len(bs))], bs[int(0.95 * len(bs)) - 1])
    print(f"{name:16s} n={len(ids):3d} groups={len(groups):2d}  d|focal_log_err| x100 {res['focal_log_err'][0]:+.2f} [{res['focal_log_err'][1]:+.2f},{res['focal_log_err'][2]:+.2f}]   d|s_i| x100 {res['s_i'][0]:+.2f} [{res['s_i'][1]:+.2f},{res['s_i'][2]:+.2f}]")
