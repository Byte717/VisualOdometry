"""D005 representative examples with consistent colour ranges (depth: shared log scale per row; error: fixed 0-0.5 relative)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import camp  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

D = camp.CAMPAIGN / 'experiments' / 'D001_main'
FIG = camp.CAMPAIGN / 'figures'


def pick(df, a, b, score, largest=True, domains=None):
    A = df[(df.model == a) & (df.cam == 'unknown')].set_index(['domain', 'index'])
    B = df[(df.model == b) & (df.cam == 'unknown')].set_index(['domain', 'index'])
    s = score(A, B)
    if domains:
        s = s[[i[0] in domains for i in s.index]]
    return (s.idxmax() if largest else s.idxmin()), s


def main(argc, *argv):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    df = pd.read_csv(D / 'per_image.csv')
    cases = []
    k, _ = pick(df, 'A.vitl', 'A.vitl', lambda A, B: A.abs_rel - A.aligned_abs_rel, True, ['kitti', 'diode_indoor', 'diode_outdoor'])
    cases.append(('accurate geometry, wrong scale (A.vitl: largest raw-aligned gap)', k, 'A.vitl', 'vitl.decoder.w0411'))
    k, _ = pick(df, 'A.vitl', 'A.vitl', lambda A, B: A.aligned_abs_rel, True)
    cases.append(('incorrect local geometry (A.vitl: highest aligned AbsRel)', k, 'A.vitl', 'vitl.decoder.w0411'))
    k, _ = pick(df, 'vitl.decoder.w0411', 'A.vitl', lambda A, B: A.abs_rel - B.abs_rel, False)
    cases.append(('decoder (V5) improves baseline most', k, 'A.vitl', 'vitl.decoder.w0411'))
    k, _ = pick(df, 'vitl.decoder.w0411', 'A.vitl', lambda A, B: A.abs_rel - B.abs_rel, True)
    cases.append(('decoder (V5) damages baseline most', k, 'A.vitl', 'vitl.decoder.w0411'))
    k, _ = pick(df, 'V4-A1', 'A.vitb', lambda A, B: A.abs_rel - B.abs_rel, False)
    cases.append(('V4-A1 improves ViT-B most', k, 'A.vitb', 'V4-A1'))
    k, _ = pick(df, 'V4-A1', 'A.vitb', lambda A, B: A.abs_rel - B.abs_rel, True)
    cases.append(('V4-A1 damages ViT-B most', k, 'A.vitb', 'V4-A1'))
    fig, axes = plt.subplots(len(cases), 7, figsize=(24, 2.9 * len(cases)))
    data = {}
    manifest = []
    for r, (title, (dom, idx), ma, mb) in enumerate(cases):
        z = np.load(D / 'maps' / f'{dom}_{idx:03d}.npz')
        gt, rgb = z['gt'].astype(float), z['rgb']
        pa, pb = z[ma].astype(float), z[mb].astype(float)
        m = (gt > 0) & np.isfinite(gt)
        s = np.median(gt[m]) / np.median(pb[m])
        lo, hi = np.log(np.percentile(gt[m], 2)), np.log(np.percentile(gt[m], 98))
        rel = lambda p: np.where(m, np.abs(p - gt) / np.where(m, gt, 1), np.nan)
        panels = [('RGB', rgb, None), ('GT depth', np.where(m, np.log(np.clip(gt, 1e-3, None)), np.nan), (lo, hi)),
                  (ma, np.log(np.clip(pa, 1e-3, None)), (lo, hi)), (mb, np.log(np.clip(pb, 1e-3, None)), (lo, hi)),
                  (f'|err| {ma}', rel(pa), (0, 0.5)), (f'|err| {mb}', rel(pb), (0, 0.5)), (f'|err| {mb} median-aligned', rel(pb * s), (0, 0.5))]
        for c, (name, arr, rng) in enumerate(panels):
            a = axes[r, c]
            a.imshow(arr if rng is None else arr, cmap=None if rng is None else ('magma' if c >= 4 else 'viridis'),
                     vmin=None if rng is None else rng[0], vmax=None if rng is None else rng[1])
            a.set_xticks([]), a.set_yticks([])
            a.set_title(name if c else f'{title}\n{dom} #{idx}', fontsize=7)
        data[f'{dom}_{idx:03d}'] = {'gt': gt, 'pa': pa, 'pb': pb}
        row = df[(df.domain == dom) & (df['index'] == idx) & (df.cam == 'unknown')].set_index('model')
        manifest.append({'case': title, 'domain': dom, 'index': int(idx), 'model_a': ma, 'model_b': mb,
                         'abs_rel_a': float(row.loc[ma, 'abs_rel']), 'abs_rel_b': float(row.loc[mb, 'abs_rel']),
                         'aligned_a': float(row.loc[ma, 'aligned_abs_rel']), 'aligned_b': float(row.loc[mb, 'aligned_abs_rel'])})
    fig.tight_layout()
    fig.savefig(FIG / 'd005_representative_examples.png', dpi=90)
    np.savez_compressed(FIG / 'd005_representative_examples_data.npz', **{f'{k}_{n}': v for k, d in data.items() for n, v in d.items()})
    camp.save_json(FIG / 'd005_representative_examples.json', manifest)
    print(pd.DataFrame(manifest).round(4).to_string())
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
