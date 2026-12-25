# Why does ordinary training show no loss drop over 8, 32 or 128 steps from its own save points? (diagnosis, no arm is judged here)
import sys, os, json, numpy as np, torch
sys.path.insert(0, sys.argv[1]); import data, rounds, stage1
from stage1 import Scale
from net import Weights, forward, loss
S = Scale(); im = data.fashion('cuda')
def L(d, w, sh, rows):
    x, t = d.x[rows], d.t[rows]; return sum(float(loss(forward(w, i)[1], j, sh))*len(i) for i, j in zip(x.split(4096), t.split(4096)))/len(x)
SEEDS = range(1, int(sys.argv[2])+1); out = {}
for seed in SEEDS:
    d = data.features(im, seed, S.width); b = rounds.Bench(d, seed, S); f, n = b.free, len(b.data.x); held = torch.arange(f, n, device='cuda'); dev = torch.arange(d.sizes[0], d.sizes[0]+d.sizes[1], device='cuda')
    for p in S.points:
        g = b.images(p, 128)[0]; t = b.put(p, 128); own = g[0].view(128, 512); avg = t.w.flat.clone(); curve = []; seen = g[0][:4096]
        base = (L(b.data, t.w, b.shape, held), L(d, t.w, b.shape, dev), L(b.data, t.w, b.shape, seen))
        for h, rows in enumerate(own):
            t.full_step(t.w, t.m, t.v, rows, t.done+h+1, rounds.RATE, bias=False); avg += (t.w.flat-avg)/(h+2)
            if h+1 in (1, 2, 4, 8, 16, 32, 64, 128):
                a = Weights(b.shape, avg); curve.append((h+1, L(b.data, t.w, b.shape, held), L(d, t.w, b.shape, dev), L(b.data, t.w, b.shape, seen), L(b.data, a, b.shape, held), L(d, a, b.shape, dev)))
        out[f'{seed} {p}'] = {'base': base, 'curve': curve}
    del b
json.dump(out, open(sys.argv[3], 'w'))
m = lambda f: np.mean([f(out[f'{s} {p}']) for s in SEEDS])
print('loss on: held = the 8,192 images of the measure (seen before the save point), dev = never trained on, own = images of this round; avg = mean of the weights since the save point')
for p in S.points:
    print(f'point {p}: at the save point held {m(lambda r: r["base"][0]):.4f} dev {m(lambda r: r["base"][1]):.4f}')
    for i, h in enumerate((1, 2, 4, 8, 16, 32, 64, 128)):
        print(f'   after {h:3d} steps: held {m(lambda r: r["curve"][i][1]):.4f} dev {m(lambda r: r["curve"][i][2]):.4f} own {m(lambda r: r["curve"][i][3]):.4f} | avg held {m(lambda r: r["curve"][i][4]):.4f} dev {m(lambda r: r["curve"][i][5]):.4f}', flush=True)
