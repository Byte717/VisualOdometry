"""Block B2, comparisons. A vision-language model sees two photos and says in which one the thing at the centre is farther from the camera. Step `ask` (GPU) stores P(first) for each pair in both image orders;
step `fit` (CPU) fits P(first | d1, d2) = lapse/2 + (1-lapse) * sigmoid(slope * (ln d1 - ln d2) + bias) on reference photos of known central distance, then places each query by maximum likelihood on a grid from 0.2 to 200 m,
using references of other families only. c = ln(that distance) - ln(ensemble's median depth over the central third). The panel's truth is never read: only the distances of the references are known here.
usage: python b2_compare.py ask <molmo|qwen> <smoke,ref,debug,zoom,panel>   |   python b2_compare.py fit <molmo|qwen> <key>   (resumable; votes in results/r4/B/b2_votes_<model>.jsonl)
Pair sets: ref = references against each other across families; debug = 20 TUM + 20 ARKitScenes frames against all references; zoom = 20 of those, full photo against its central half, and that crop against all references; panel = the 100 stage 1 images."""
import collections
import itertools
import json
import os
import sys
import time

import numpy as np

os.environ['USE_HUB_KERNELS'] = 'OFF'              # otherwise transformers fetches code from a further hub repository
VO = os.environ.get('VO', f"/common/users/{os.environ['USER']}/vo")
BLIND, REFS, OUT = f'{VO}/data/r4/B/blind', f'{VO}/data/r4/B/refs.jsonl', f'{VO}/results/r4/B'
MODEL = {'molmo': ('allenai/Molmo3-4B', '5df8da1a719944671ebdae201991efdde512662c'), 'qwen': ('Qwen/Qwen3.5-9B', 'c202236235762e1c871ad0ccb60c8ee5ba337b9a')}
ASK = 'These are two separate photos. Look at the thing at the exact centre of each photo. In which photo is that thing farther from the camera? Answer with one word: first or second.'
GRID = np.exp(np.linspace(np.log(.2), np.log(200), 1383)); SIDE = 1024; MASS = .5   # MASS: least probability on the two words together for a vote to count
BINS = [(1, 1.25), (1.25, 2), (2, 4), (4, 8), (8, 1e9)]


def jl(p):
    return [json.loads(x) for x in open(p)] if os.path.exists(p) else []


def third(d):
    h, w = d.shape; return d[h//3:h-h//3, w//3:w-w//3]


def centre(d):
    q = third(d); q = q[np.isfinite(q) & (q > 0)]; return float(np.median(q)) if q.size >= 30 else None


def refs():
    return [dict(r, path=f"{BLIND}/{r['npz']}") for r in jl(REFS)]


def debug():
    """20 TUM and 20 ARKitScenes frames (one per scene), evenly spaced; the only images here whose own truth is read."""
    L = []
    for p, n in (('data/tumref', 20), ('data/g2/arkv', 20)):
        R = jl(f'{VO}/{p}/index.jsonl'); by = collections.defaultdict(list); [by[r['scene']].append(r) for r in R]; v = [x for s in sorted(by) for x in ([by[s][len(by[s])//2]] if len(by) >= n else by[s])]
        L += [dict(id='dbg/'+r['id'], family=r['family'], path=f"{VO}/{p}/{r['npz']}") for r in (v[i] for i in np.linspace(0, len(v)-1, n).round().astype(int))]
    return L


def panel():
    return [dict(r, path=f"{BLIND}/{r['npz']}") for r in jl(f'{BLIND}/index.jsonl') if r['stage1']]


def pairs(what):
    """(a, b) image records; every pair is asked in both orders."""
    R = refs(); D = debug(); Z = [dict(r, id=r['id']+'#zoom', zoom=True) for r in D[::2]]
    if what == 'smoke':
        return list(zip(D[2:20:5], D[20:40:5]))
    if what == 'ref':
        return [(a, b) for a, b in itertools.combinations(R, 2) if a['family'] != b['family']]
    if what == 'debug':
        return [(q, r) for q in D for r in R]
    if what == 'zoom':
        return list(zip(D[::2], Z))+[(q, r) for q in Z for r in R]
    return [(q, r) for q in panel() for r in R if r['family'] != q['family']]


def photo(r, cache={}):
    from PIL import Image
    if r['id'] not in cache:
        x = Image.fromarray(np.load(r['path'])['rgb']); w, h = x.size
        if r.get('zoom'):
            x = x.crop((w//4, h//4, w-w//4, h-h//4)).resize((w, h), Image.BICUBIC)
        k = SIDE/max(x.size); cache[r['id']] = x.resize((round(x.width*k), round(x.height*k)), Image.LANCZOS if k < 1 else Image.BICUBIC) if k < 1 else x
    return cache[r['id']]


class Judge:
    def __init__(self, name):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        repo, rev = MODEL[name]; self.t = torch; self.name = name; self.p = AutoProcessor.from_pretrained(repo, revision=rev); self.m = AutoModelForImageTextToText.from_pretrained(repo, revision=rev, dtype=torch.bfloat16, device_map='cuda').eval()
        tok = self.p.tokenizer; V = {k: set() for k in ('first', 'second')}
        for k in V:
            for s in (k, k.capitalize(), k.upper(), ' '+k, ' '+k.capitalize()):
                V[k].add(tok.encode(s, add_special_tokens=False)[0])
        assert not V['first'] & V['second']; self.V = {k: sorted(v) for k, v in V.items()}; print('answer tokens', {k: [tok.decode([i]) for i in v] for k, v in self.V.items()}, flush=True)

    def inputs(self, x, y):
        msg = [dict(role='user', content=[dict(type='image', image=x), dict(type='image', image=y), dict(type='text', text=ASK)])]
        return self.p.apply_chat_template(msg, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors='pt', **(dict(enable_thinking=False) if self.name == 'qwen' else {})).to(self.m.device)

    def ask(self, x, y, show=False):
        with self.t.inference_mode():
            i = self.inputs(x, y); i = {k: v.to(self.m.dtype) if v.is_floating_point() else v for k, v in i.items()}; p = self.m(**i, logits_to_keep=1).logits[0, -1].float().softmax(-1); f, s = (float(p[self.V[k]].sum()) for k in ('first', 'second'))
            if show:
                g = self.m.generate(**i, max_new_tokens=8, do_sample=False); g = g.sequences if hasattr(g, 'sequences') else g; v, j = p.topk(5); print('  tokens in', i['input_ids'].shape[1], 'reply', repr(self.p.tokenizer.decode(g[0, i['input_ids'].shape[1]:])), 'top', [(self.p.tokenizer.decode([a]), round(float(b), 3)) for a, b in zip(j.tolist(), v.tolist())], flush=True)
        return f, s


def ask(name, sets):
    os.makedirs(OUT, exist_ok=True); path = f'{OUT}/b2_votes_{name}.jsonl'; done = {(r['a'], r['b']) for r in jl(path) if 'err' not in r}; J = Judge(name); bad = 0
    with open(path, 'a') as f:
        for s in sets:
            P = pairs(s); n = 0; t0 = time.time(); print(s, len(P), 'pairs', flush=True)
            for a, b in P:
                for u, v in ((a, b), (b, a)):
                    if (u['id'], v['id']) in done:
                        continue
                    t = time.time(); r = dict(a=u['id'], b=v['id'])
                    try:
                        q = J.ask(photo(u), photo(v), show=s == 'smoke' or n < 2); r.update(first=q[0], second=q[1], sec=round(time.time()-t, 3)); done.add((u['id'], v['id']))
                    except Exception as e:
                        bad += 1; r['err'] = f'{type(e).__name__}: {e}'[:300]; print('FAIL', r, flush=True)
                    f.write(json.dumps(r)+'\n'); n += 1
                    if n % 100 == 0:
                        f.flush(); print(name, s, n, 2*len(P), round((time.time()-t0)/n, 3), 's/question', flush=True)
            print('DONE', name, s, 'asked', n, 'failed so far', bad, round(time.time()-t0), 's', 'peak GPU GB', round(J.t.cuda.max_memory_allocated()/1e9, 1), flush=True)
    return int(bad > 0)


def curve(t, x):
    """t = (ln slope, logit lapse, bias); x = ln d1 - ln d2."""
    l = 1/(1+np.exp(-t[1])); return l/2+(1-l)/(1+np.exp(-np.clip(np.exp(t[0])*x+t[2], -60, 60)))


def nll(p, q):
    q = np.clip(q, 1e-9, 1-1e-9); return -(p*np.log(q)+(1-p)*np.log(1-q))


def fit(x, p):
    from scipy.optimize import minimize
    return min((minimize(lambda t: nll(p, curve(t, x)).mean()+1e-6*np.sum(np.square(t)), t0, method='Nelder-Mead', options=dict(maxiter=4000, xatol=1e-5, fatol=1e-9)) for t0 in ((0, -3, 0), (1, -2, 0), (-1, -4, 0))), key=lambda o: o.fun).x


def place(M, t):
    """M: measurements with ref distance, order and p. Log likelihood on the grid; covered = maximum not at an end."""
    g = np.log(GRID); L = np.zeros(len(g))
    for m in M:
        x = g-np.log(m['ref_m']); L -= nll(m['p_first'], curve(t, x if m['order'] == 'query first' else -x))
    i = int(L.argmax()); w = g[L > L[i]-.5]; return dict(d=float(GRID[i]), covered=bool(0 < i < len(g)-1), lo=float(np.exp(w[0])), hi=float(np.exp(w[-1])), L=L-L[i])


def measures(q, R, V):
    M, no = [], collections.Counter()
    for r in R:
        for o, k in (('query first', (q, r['id'])), ('reference first', (r['id'], q))):
            v = V.get(k); m = dict(ref=r['id'], ref_family=r['family'], ref_m=r['distance'], order=o)
            if v is None or 'err' in v:
                m.update(valid=False, reason='not asked' if v is None else v['err'])
            else:
                s = v['first']+v['second']; m.update(p_first=round(v['first']/max(s, 1e-12), 5), mass=round(s, 4), valid=s >= MASS, reason='' if s >= MASS else 'neither word')
            no[m['reason'].split(':')[0]] += not m['valid']; M.append(m)
    return M, no


def table(x, pf, pair, say):
    """Accuracy per ratio bin: every question alone, and the two orders of a pair joined by their mean logit."""
    y = x > 0; j = collections.defaultdict(list); z = np.log(np.clip(pf, 1e-9, 1)/np.clip(1-pf, 1e-9, 1)); [j[k].append((a if s > 0 else -a, abs(d), s > 0)) for k, a, d, s in zip(pair, z, x, y)]; J = np.array([(np.mean([a for a, _, _ in v]) > 0, v[0][1]) for v in j.values() if len(v) == 2]); T = []
    for lo, hi in BINS+[(1, 1e9), (4, 1e9)]:
        m = (abs(x) >= np.log(lo)) & (abs(x) < np.log(hi)); k = (J[:, 1] >= np.log(lo)) & (J[:, 1] < np.log(hi)); T.append(dict(ratio=f'{lo:g}-{hi:g}' if hi < 1e9 else f'over {lo:g}', questions=int(m.sum()), acc=round(float(((pf > .5) == y)[m].mean()), 3) if m.any() else None, pairs=int(k.sum()), acc_pair=round(float(J[k, 0].mean()), 3) if k.any() else None, said_first=round(float((pf > .5)[m].mean()), 3) if m.any() else None)); say('  ratio', T[-1])
    return T


def draw(q, x, box, M, P, title, path):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    f, (a, b) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw=dict(width_ratios=[1, 1.15])); a.imshow(x); h, w = np.asarray(x).shape[:2]; a.add_patch(plt.Rectangle((w/3, h/3), w/3, h/3, fill=False, ec='yellow', lw=2)); a.plot([w/2], [h/2], '+', c='red', ms=14, mew=2); a.set_axis_off(); a.set_title(title, fontsize=9)
    for o, c in (('query first', '#1f77b4'), ('reference first', '#ff7f0e')):
        v = [(m['ref_m'], m['p_first'] if o == 'query first' else 1-m['p_first']) for m in M if m['valid'] and m['order'] == o]; b.plot(*zip(*v), 'o', c=c, ms=5, alpha=.75, label=o)
    b.plot(GRID, np.exp(P['L']), 'k-', lw=1, label='likelihood (max = 1)'); [b.axvline(v, c=c, ls=s, lw=1.5, label=f'{n} {v:.2f} m') for n, v, c, s in box if v]; b.set_xscale('log'); b.set_xlim(.2, 200); b.set_ylim(-.03, 1.03); b.set_xlabel('distance of the reference (m)'); b.set_ylabel('P(query farther)'); b.legend(fontsize=7); f.tight_layout(); f.savefig(path, dpi=80); plt.close(f)


def step_fit(name, key):
    lines = []; say = lambda *a: (lines.append(' '.join(map(str, a))), print(*a, flush=True)); R = refs(); byid = {r['id']: r for r in R}; raw = jl(f'{OUT}/b2_votes_{name}.jsonl'); V = {}
    for v in raw:
        if 'err' not in v or (v['a'], v['b']) not in V:
            V[v['a'], v['b']] = v
    ok = [v for v in V.values() if 'err' not in v]; say(name, MODEL[name], 'votes', len(ok), 'failed', len(V)-len(ok), 'mass on the two words: min %.3f median %.3f, under %.1f: %d' % (min(v['first']+v['second'] for v in ok), np.median([v['first']+v['second'] for v in ok]), MASS, sum(v['first']+v['second'] < MASS for v in ok)), 's/question %.3f' % np.median([v['sec'] for v in ok]))
    A = [(np.log(byid[v['a']]['distance']/byid[v['b']]['distance']), v['first']/(v['first']+v['second']), tuple(sorted((v['a'], v['b']))), byid[v['a']]['family'], byid[v['b']]['family']) for v in ok if v['a'] in byid and v['b'] in byid and byid[v['a']]['family'] != byid[v['b']]['family'] and v['first']+v['second'] >= MASS]
    want = 2*sum(a['family'] != b['family'] for a, b in itertools.combinations(R, 2)); x, p = np.array([a[0] for a in A]), np.array([a[1] for a in A]); t = fit(x, p); S = dict(model=MODEL[name][0], revision=MODEL[name][1], slope=float(np.exp(t[0])), lapse=float(1/(1+np.exp(-t[1]))), bias=float(t[2]), n=len(A), want=want, nll=float(nll(p, curve(t, x)).mean()))
    say('references', len(R), dict(collections.Counter(r['family'] for r in R)), 'distances', [round(r['distance'], 2) for r in sorted(R, key=lambda r: r['distance'])]); say('CURVE', S); say('reference pairs, all families'); S['table'] = table(x, p, [a[2] for a in A], say)
    k = [i for i, a in enumerate(A) if not {'NYUv2', 'DIODE', 'DDAD'} & set(a[3:])]; say('reference pairs without NYUv2, DIODE, DDAD (named as Molmo3 training data)'); S['table_clean'] = table(x[k], p[k], [A[i][2] for i in k], say) if k else None
    T = {F: fit(*(np.array([a[i] for a in A if F not in a[3:]]) for i in (0, 1))) for F in sorted({r['family'] for r in R})}; say('curve refitted without one family: slope, lapse, bias', {F: (round(float(np.exp(v[0])), 2), round(float(1/(1+np.exp(-v[1]))), 3), round(float(v[2]), 2)) for F, v in T.items()})
    D = debug(); E, est = [], {}
    for q in D:
        M, no = measures(q['id'], R, V)
        if sum(m['valid'] for m in M) < 8:
            continue
        P = place([m for m in M if m['valid']], t); g = centre(np.load(q['path'])['depth']); est[q['id']] = P; E.append(dict(id=q['id'], family=q['family'], truth=g, est=P['d'], covered=P['covered'], e=float(np.log(P['d']/g)) if g else None, n=sum(m['valid'] for m in M)))
    for F in sorted({e['family'] for e in E}):
        v = [e for e in E if e['family'] == F]; u = [e for e in v if e['covered'] and e['e'] is not None]; a = np.array([e['e'] for e in u]); T1, T2 = np.log([e['truth'] for e in u]), np.log([e['est'] for e in u]); say('DEBUG', F, 'images', len(v), 'covered', sum(e['covered'] for e in v), 'ln(est/truth): median %.3f mean %.3f sd %.3f; sd of ln truth %.3f, of ln est %.3f; correlation of ln est and ln truth %.2f' % (np.median(a), a.mean(), a.std(ddof=1), T1.std(ddof=1), T2.std(ddof=1), np.corrcoef(T1, T2)[0, 1]))
    S['debug'] = E; Z = []
    for q in D[::2]:
        z = q['id']+'#zoom'; u, w = V.get((q['id'], z)), V.get((z, q['id']))
        if not u or not w or 'err' in u or 'err' in w:
            continue
        lo = lambda v: float(np.log(max(v['first'], 1e-9)/max(v['second'], 1e-9))); M, _ = measures(z, R, V); M = [m for m in M if m['valid']]; P = place(M, t) if len(M) >= 8 else None; Z.append(dict(id=q['id'], crop_nearer_first_order=lo(u) > 0, crop_nearer_second_order=lo(w) < 0, crop_nearer_joint=lo(u)-lo(w) > 0, dln=float(np.log(P['d']/est[q['id']]['d'])) if P and P['covered'] and q['id'] in est and est[q['id']]['covered'] else None))
    if Z:
        a = np.array([z['dln'] for z in Z if z['dln'] is not None]); say('ZOOM', len(Z), 'photos; crop called nearer than the full photo: full first', sum(z['crop_nearer_first_order'] for z in Z), 'crop first', sum(z['crop_nearer_second_order'] for z in Z), 'both orders joined', sum(z['crop_nearer_joint'] for z in Z), '| placed against references: ln(crop/full) median %.3f, nearer in %d of %d, nearer by more than 10%% in %d (looking 2x nearer would be -0.693)' % (np.median(a), (a < 0).sum(), len(a), (a < -.105).sum()) if len(a) else '')
    S['zoom'] = Z; Q = panel(); no = collections.Counter(); n = 0; os.makedirs(f'{OUT}/{key}_pictures', exist_ok=True); rows = []
    for q in Q:
        M, bad = measures(q['id'], [r for r in R if r['family'] != q['family']], V); no += bad; G = [m for m in M if m['valid']]; b = np.load(q['path']); lz = third(b['logz'].astype(np.float32)); lz = lz[np.isfinite(lz)]; ens = float(np.median(lz)) if lz.size >= 30 else None; row = dict(id=q['id'], family=q['family'], c=None, covered=False, n=len(G))
        if ens is None or len(G) < 8:
            why = 'no ensemble depth at the centre' if ens is None else f'{len(G)} valid votes'
        else:
            P = place(G, t); P2 = place(G, T.get(q['family'], t)); why = '' if P['covered'] else 'maximum at the %s end of the grid' % ('near' if P['d'] < 1 else 'far'); row.update(covered=P['covered'], c=float(np.log(P['d'])-ens) if P['covered'] else None, c_curve_without_family=float(np.log(P2['d'])-ens) if P2['covered'] else None, d_est=P['d'], d_lo=P['lo'], d_hi=P['hi'], d_ens=float(np.exp(ens)))
        rows.append(dict(row, reason=why, details=M))
    pick = {r['id'] for F in sorted({r['family'] for r in rows}) for r in [r for r in rows if r['family'] == F and 'd_est' in r][:2]}
    for q, r in zip(Q, rows):
        if r['id'] in pick:
            G = [m for m in r['details'] if m['valid']]; draw(q['id'], np.load(q['path'])['rgb'], [('comparisons', r['d_est'], 'green', '-'), ('ensemble', r['d_ens'], 'purple', '--')], G, place(G, t), f"{r['id']}  c = {r['c'] if r['c'] is None else round(r['c'], 2)}", f"{OUT}/{key}_pictures/{r['id'].replace('/', '__')}.png")
    if rows:
        tmp = f'{OUT}/{key}_stage1.jsonl.tmp'; open(tmp, 'w').writelines(json.dumps(r)+'\n' for r in rows); os.replace(tmp, f'{OUT}/{key}_stage1.jsonl'); c = [r['c'] for r in rows if r['c'] is not None]; w = [np.log(r['d_hi']/r['d_lo']) for r in rows if r['covered']]
        say('PANEL', len(rows), 'images; covered', sum(r['covered'] for r in rows), dict(collections.Counter(r['family'] for r in rows if r['covered'])), 'reasons', dict(collections.Counter(r['reason'] for r in rows if r['reason'])), 'invalid votes', dict(no)); say('  c: median %.3f, quartiles %.3f %.3f, sd %.3f, over ln 2 in size %d; median width of the likelihood in ln d %.3f; largest change of c when the curve is refitted without the family %.3f' % (np.median(c), *np.percentile(c, [25, 75]), np.std(c), sum(abs(v) > np.log(2) for v in c), np.median(w), max(abs(r['c']-r['c_curve_without_family']) for r in rows if r['c'] is not None and r['c_curve_without_family'] is not None))) if c else None
    json.dump(S, open(f'{OUT}/{key}_summary.json', 'w'), indent=1); open(f'{OUT}/{key}_summary.txt', 'w').write('\n'.join(lines)+'\n'); return 0


def main(argc, *argv):
    if argv[1] == 'ask':
        return ask(argv[2], argv[3].split(','))
    return step_fit(argv[2], argv[3])


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
