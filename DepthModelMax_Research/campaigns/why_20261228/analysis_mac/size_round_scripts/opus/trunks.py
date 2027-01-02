"""Does the strong size loss make our encoder memorise the training rooms?  The same small head, trained the same way on the same
training photos, reads the size (log median true depth in units of focal length / width) from the last-layer class + mean token of our
encoders (size loss weight 1.5, absolute log error) and of the copy's (0.1, squared log error).  Compared on development: mean |error|
with each head's own mean removed.  Encoders only; clean photos; all have seen the training photos, none the development photos.
"""
import numpy as np
import torch

import common as C
from probes import Pooled, fit


def copy_tokens(m, clock):
    path = C.HERE / ('tokens_%s.npz' % m)
    if path.exists():
        e = np.load(path)
        return dict(zip(e['id'], e['x']))
    enc = C.E.model(C.COPY[m]).model.encoder
    out, chunk = {}, []

    def run():
        with torch.no_grad():
            x = torch.nn.functional.interpolate(C.tensor([p[1] for p in chunk]), (420, 560), mode='bilinear', align_corners=False)
            patch, cls = enc.backbone.get_intermediate_layers((x - enc.image_mean) / enc.image_std, n=[11], return_class_token=True)[0]
            f = torch.cat((cls, patch.mean(1)), 1).float().cpu().numpy()
        out.update({p[0]: v for p, v in zip(chunk, f)})
        chunk.clear()
    for name in ('arkit_dev', 'hypersim_dev', 'arkit', 'hypersim'):
        for p in (C.dev(name) if name.endswith('_dev') else C.train(name)):
            chunk.append((p[0], p[2]))
            if len(chunk) == 8:
                run()
        if chunk:
            run()
        clock(m, name)
    np.savez(path, id=np.array(list(out)), x=np.stack(list(out.values())))
    return out


def main(argc, *argv):
    clock = C.Clock()
    d = np.load(C.HERE / 'clean.npz')
    src, grp = d['source'], d['group']
    want = (np.log(d['true']) - np.log(d['fx'])).astype(np.float32)
    i = np.flatnonzero((src == 'arkit') | (src == 'hypersim'))
    y = torch.from_numpy(want)
    feats = {m: d[m + '_pooled'] for m in C.OURS}
    for m in C.COPY:
        t = copy_tokens(m, clock)
        feats[m] = np.stack([t[k] for k in d['id']])
    answers = {}
    for m, f in feats.items():
        x, dummy = torch.from_numpy(f).float(), torch.zeros(len(f), 1)
        for tag, make in (('mlp', Pooled), ('mlp, dropout .5', lambda: Pooled(drop=.5))):
            got = []
            for seed in range(3):
                torch.manual_seed(seed)
                net = fit(make(), x[i], dummy[i], y[i], src[i], seed, steps=1200)
                with torch.no_grad():
                    got.append(net(x, dummy).numpy())
            err = [g - want for g in got]
            answers[m, tag] = np.mean(got, 0) - want
            print(m, '%-16s' % tag, ' '.join('%s %.3f' % (n, np.mean([np.abs(e[src == n] - e[src == n].mean()).mean() for e in err])) for n in ('arkit', 'hypersim', 'arkit_dev', 'hypersim_dev')), flush=True)
    for n in ('arkit_dev', 'hypersim_dev'):
        e = {k: v[src == n] - v[src == n].mean() for k, v in answers.items() if k[1] == 'mlp'}
        o, c = np.mean([v for k, v in e.items() if k[0][0] == 's'], 0), np.mean([v for k, v in e.items() if k[0][0] == 'c'], 0)
        print(n, 'corr ours-copy %.2f; |error| ours %.3f, copy %.3f, average of both %.3f' % (np.corrcoef(o, c)[0, 1], np.abs(o).mean(), np.abs(c).mean(), np.abs((o + c) / 2).mean()))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
