"""Sequential mean-drift absorption (O3 at eps = inf, bias only) on an already built compressed trunk.

For k = 0..23, on the 48 E018 statistics frames (train role, RGB only), with both residual streams cached (fp16):
    t = f_k(h^t_k)  (teacher block),  c = fhat_k(h^c_k)  (compressed block, earlier biases already updated)
    delta_k = mean_tokens(t - c) / gamma2_k            (all tokens, float64 accumulation)
    fc2.bias_k += delta_k  =>  c' = c + gamma2_k * delta_k  (exact: the bias enters the block output linearly)
so the compressed path's block-output mean equals the teacher's on the statistics frames, block by block.
Zero bytes: only existing fc2 biases change (tied applications have private biases; untied teacher-copy blocks
have their own). Base 'static' = the in-house static T-ps+wf build (out/apps_tie_static). Output: out/apps_tie_<base>B/
(the pair files and tail_<k>.pt for the untied blocks 19..23), evaluated by `seq_t.py <base>B eval`.
"""
import copy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from seq_common import *          # noqa: F401,F403
import seq_t as ST


@torch.no_grad()
def main(argc: int, *argv: str) -> int:
    base = argv[1] if argc > 1 else 'static'
    src = f'{ST.OUT}/apps_{ST.label_of(base)}'
    dst = f'{ST.OUT}/apps_{ST.label_of(base + "B")}'
    os.makedirs(dst, exist_ok=True)
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '2')))
    bm = meta_backbone()
    S = frames('stats')
    assert len(S) == 48
    tok = embed_only(bm)
    ht = [image_tokens(tok, r)[0].half() for r in S]
    del tok
    hc = [h.clone() for h in ht]
    pair_apps = {}
    rows = []
    for k in range(24):
        blk = block_k(bm, k)
        pair = next((p for p in ST.PAIRS if k in p), None)
        if pair is not None:
            if k == pair[0]:
                pair_apps = dict(zip(pair, torch.load(f'{src}/{pair[0]}_{pair[1]}.pt', weights_only=False)))
            app = pair_apps[k]
        else:
            app = copy.deepcopy(blk)
        s = torch.zeros(1024, dtype=torch.float64)
        n = 0
        num = den = 0.0
        nxt_t, nxt_c = [], []
        for i in range(len(S)):
            t = blk(ht[i].float())
            c = app(hc[i].float())
            s += (t[0] - c[0]).double().sum(0)
            n += t.shape[1]
            num += float(((hc[i][0, 1:].double() - ht[i][0, 1:].double()) ** 2).sum())
            den += float((ht[i][0, 1:].double() ** 2).sum())
            nxt_t.append(t.half())
            nxt_c.append(c)
        mean_diff = s / n
        g2 = app.ls2.gamma.double()
        delta = mean_diff / g2
        app.mlp.fc2.bias.data += delta.to(app.mlp.fc2.bias.dtype)
        md = mean_diff.float()
        for i in range(len(S)):
            ht[i] = nxt_t[i]
            hc[i] = (nxt_c[i] + md).half()
        del nxt_t, nxt_c
        rows.append(dict(block=k, input_drift_rel=num / den, mean_shift_rel=float((mean_diff ** 2).sum()) /
                         (den / sum(h.shape[1] - 1 for h in ht)), delta_norm=float(delta.norm()),
                         bias_norm=float(app.mlp.fc2.bias.double().norm()), rss_gb=rss_gb()))
        log(f'{base}B block {k}: input drift {num / den:.3e}, |delta| {float(delta.norm()):.4g} '
            f'(|b| {float(app.mlp.fc2.bias.norm()):.4g}), rss {rss_gb():.2f} GB')
        if pair is not None and k == pair[1]:
            torch.save((pair_apps[pair[0]], pair_apps[pair[1]]), f'{dst}/{pair[0]}_{pair[1]}.pt')
        elif pair is None and k in ST.TAIL:
            torch.save(app, f'{dst}/tail_{k}.pt')
        del blk
    ST.write(f'{ST.OUT}/fit_{ST.label_of(base + "B")}.csv', rows)
    log(f'{base}B: fit saved; peak rss {rss_gb():.2f} GB')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
