"""SEQ probe P2: sequential (error-propagation-aware) PS tie of the F9 trunk with the VOD-E020 water-filled rank map
(T-ps+wf construction: F9 pairs (1,2)..(17,18) 0-based, I3 alignment, 2r split, whitened, metric ps, PS_EPS 1e-4),
built block-streamed on the MoGe-2 ViT-L trunk on CPU, RGB of train frames only (no labels).

variants (all use the same 48 statistics frames and the same rank map; only the per-pair statistics / targets differ)
  static   C_u = E[x_t x_t^T] on the teacher path (the E018/E020 construction; in-house control)
  seqL     C_u = E[x_c x_c^T] on the drifted path (pair input from the already-tied prefix, then the TEACHER blocks a,b)
  seqT     C_u = E[x_c x_c^T] and the drift-corrected target W~_u = W_u + W_u (C_tc - C_cc)(C_cc + lam I)^-1,
           lam = EPSW tr(C_cc)/q (ridge toward the teacher weight); untied ('untie') matrices take W~_u in full
Fidelity on the 48 E018 fidelity frames (taps 6/12/18/24, LN, rel = ||t-r||^2/||r||^2, patch tokens) plus per-block
drift (acc) and local-injection (inj) energies on the raw stream.
"""
import json
import subprocess
from seq_common import *
from research_reset.vodepth import tying as T
import seq_w as SW          # Mom / solve / err / pick / ridge_split / GRID (the W-SEQ ridge machinery, unchanged)

OUT = '/private/tmp/claude-502/s/825626827942/scratchpad/alg2/seq/out'
RANK_MAP = EXP + '/VOD-E020_wf_ps/rank_map.json'
PAIRS = tuple((a, a + 1) for a in range(1, 18, 2))
TAPS0 = (5, 11, 17, 23)
TAIL = (19, 20, 21, 22, 23)        # F9 untied tail blocks (B19..B23): zero-byte O3 fc2 refits in the '*Tail' variants
EPSW = float(os.environ.get('SEQ_EPSW', '1e-2'))
if os.environ.get('SEQ_SMOKE'):
    OUT = OUT + '/smoke'
    os.makedirs(OUT, exist_ok=True)
RSS_CAP = 2.9e9
H = 16


def rss_now():
    try:
        return int(subprocess.check_output(['ps', '-o', 'rss=', '-p', str(os.getpid())]).strip()) * 1024
    except Exception:
        return 0


def guard(what):
    r = rss_now()
    if r > RSS_CAP:
        raise MemoryError(f'RSS {r / 1e9:.2f} GB > cap at {what}')
    return r


def rank_map():
    rm = json.load(open(RANK_MAP))
    out = {}
    for key, v in rm['pairs'].items():
        a, b = (int(x) for x in key.split('-'))
        out[(a, b)] = {m: v.get(m, rm.get('default_rank')) for m in T.MATRICES}
    assert set(out) == set(PAIRS), sorted(out)
    return out


def capture(blk, h):
    """Run blk on h (1, N, d) fp32; return (output, {matrix: input (N, in) fp32})."""
    got = {}
    hs = [T._linear(blk, m).register_forward_pre_hook(
        (lambda m: (lambda mod, inp: got.__setitem__(m, inp[0].reshape(-1, inp[0].shape[-1]))))(m)) for m in T.MATRICES]
    try:
        out = blk(h)
    finally:
        for x in hs:
            x.remove()
    return out, got


def alignment(blk_a, blk_b, a, b):
    path = f'{OUT}/align_{a}_{b}.pt'
    if os.path.exists(path):
        d = torch.load(path, weights_only=False)
        return T.Alignment(d['head_perm'], d['q_rot'], d['v_rot'], d['mlp_perm'])
    al = T.compute_alignment(blk_a, blk_b, H)
    torch.save(dict(head_perm=al.head_perm, q_rot=al.q_rot, v_rot=al.v_rot, mlp_perm=al.mlp_perm), path)
    return al


def w_tilde(W, Ctc, Ccc, eps):
    """W + W (C_tc - C_cc)(C_cc + lam I)^-1, lam = eps tr(C_cc)/q. Ctc is consumed (modified in place)."""
    q = Ccc.shape[0]
    lam = eps * float(torch.trace(Ccc)) / q
    Ctc.sub_(Ccc)
    rhs = (Ctc.T @ W.T).contiguous()
    del Ctc
    M = Ccc.clone()
    M.diagonal().add_(lam)
    L = torch.linalg.cholesky(M)
    del M
    X = torch.cholesky_solve(rhs, L)
    return W + X.T, lam


WORKER_RSS = []


def label_of(variant):
    return f'tie_{variant}' + (f'_e{EPSW:g}' if variant.startswith('seqT') else '')


def tie_pair(blk_a, blk_b, a, b, ranks, mom, seq_t, info=None):
    """The ps / i3split / whitened construction of TyingBuilder.tie_pair with the rank map, matrix by matrix on the
    statistics in `mom` ({(u, m, 'cc'|'tc'): fp32 matrix}, popped as used); with seq_t the weights are replaced by the
    drift-corrected targets W~ (block b in its I3-aligned coordinates, statistics aligned the same way)."""
    al = alignment(blk_a, blk_b, a, b)
    relieve()
    Pa = T.block_params64(blk_a)
    Pb = T.aligned_params(T.block_params64(blk_b), al, H)
    cast = lambda t: None if t is None else t.to(torch.float32).contiguous()
    biases = {u: {m: P[m + '.bias'] for m in T.MATRICES} for u, P in (('a', Pa), ('b', Pb))}
    shared, untied, la, lb = {}, {}, {}, {}
    import subprocess
    for m in ('fc2', 'fc1', 'qkv', 'proj'):
        Ca = mom.pop(('a', m, 'cc')).double()
        Cb = T.align_stats({m: mom.pop(('b', m, 'cc'))}, al, H)[m].double()
        tca = mom.pop(('a', m, 'tc')).double() if seq_t else None
        tcb = T.align_stats({m: mom.pop(('b', m, 'tc'))}, al, H)[m].double() if seq_t else None
        Wa, Wb = Pa.pop(m + '.weight'), Pb.pop(m + '.weight')
        rm = ranks[m]
        fin, fout = f'{OUT}/ps_in_{os.getpid()}.pt', f'{OUT}/ps_out_{os.getpid()}.pt'
        torch.save(dict(Wa=Wa, Wb=Wb, Ca=Ca, Cb=Cb, tc_a=tca, tc_b=tcb, rank=rm, epsw=EPSW), fin)
        del Ca, Cb, tca, tcb, Wa, Wb
        relieve()
        r = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ps_worker.py'),
                            fin, fout], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f'ps_worker failed for pair {a}-{b} {m}: {r.stderr[-2000:]}')
        o = torch.load(fout, weights_only=False)
        os.remove(fin)
        os.remove(fout)
        WORKER_RSS.append(o['rss_max_gb'])
        if info is not None:
            for e in o['info']:
                info.append(dict(pair=f'{a}-{b}', matrix=m, **e))
        if rm == T.UNTIE:
            untied[m + '_a'], untied[m + '_b'] = o['untied']
            la[m] = lb[m] = None
        else:
            if info is not None:
                info.append(dict(pair=f'{a}-{b}', app='ab', matrix=m, rank=int(rm), J=o['J'], J_total=o['J_total'],
                                 worker_rss_gb=o['rss_max_gb']))
            shared[m], la[m], lb[m] = o['Ws'], o['la'], o['lb']
        del o
    sw = T.SharedWeights(shared, untied)
    priv = (lambda u: {m: sw.untied[m + '_' + u] for m in T.MATRICES if m + '_' + u in sw.untied}) if untied else \
        (lambda u: None)
    app_a = T.tied_application(blk_a, sw, {m: cast(biases['a'][m]) for m in T.MATRICES}, la, priv('a'))
    app_b = T.tied_application(blk_b, sw, {m: cast(biases['b'][m]) for m in T.MATRICES}, lb, priv('b'))
    return app_a.requires_grad_(False), app_b.requires_grad_(False)


class Acc:
    def __init__(self):
        self.s, self.n = {}, {}

    def add(self, key, X, Y):
        g = X.T @ Y
        if key not in self.s:
            self.s[key] = torch.zeros_like(g)
            self.n[key] = 0
        self.s[key] += g
        self.n[key] += X.shape[0]

    def get(self, key):
        return self.s[key] / self.n[key]


@torch.no_grad()
def fit(bm, variant, label, log_rows, info, one_step=False):
    """Block-streamed fit. With one_step, the residual-stream caches and the progress live in
    {OUT}/state_{label}.pt: each call resumes at block k, processes untied blocks up to and including one pair or one
    tail refit, saves the state and returns (bounded memory and time per process). '*Tail' variants start from the
    matching base variant's saved state at block 19 (the pairs are identical; only the tail differs)."""
    S = frames('stats')
    assert len(S) == 48
    if os.environ.get('SEQ_SMOKE'):
        S = S[:2]
    ranks = rank_map()
    st_path = f'{OUT}/state_{label}.pt'
    if one_step and os.path.exists(st_path):
        st = torch.load(st_path, weights_only=False)
        ht, hc, k, apps = st['ht'], st['hc'], st['k'], st['apps']
        log_rows += st['rows']
        info += st['info']
        del st
    elif one_step and variant.endswith('Tail'):
        base_label = label_of(variant[:-4])
        st = torch.load(f'{OUT}/state_{base_label}_k19.pt', weights_only=False)
        ht, hc, k, apps = st['ht'], st['hc'], st['k'], dict(st['apps'])
        log_rows += st['rows']
        info += st['info']
        assert k == 19
        del st
    else:
        tok = embed_only(bm)
        ht = [image_tokens(tok, r)[0].half() for r in S]
        del tok
        hc = [h.clone() for h in ht]
        apps = {}
        k = 0
    did = False

    def save_state():
        tmp = st_path + '.tmp'
        torch.save(dict(ht=ht, hc=hc, k=k, apps=apps, rows=log_rows, info=info), tmp)
        os.replace(tmp, st_path)
        if k == 19 and not variant.endswith('Tail'):
            import shutil
            shutil.copy(st_path, f'{OUT}/state_{label}_k19.pt')

    while k < 24:
        if one_step and did:
            save_state()
            return apps
        t0 = time.time()
        num = den = 0.0
        for i in range(len(S)):
            num += float(((hc[i][0, 1:].double() - ht[i][0, 1:].double()) ** 2).sum())
            den += float((ht[i][0, 1:].double() ** 2).sum())
        pair = next((p for p in PAIRS if p[0] == k), None)
        if pair is None and variant.endswith('Tail') and k in TAIL:
            blk = block_k(bm, k)
            split = SW.ridge_split()
            W = blk.mlp.fc2.weight.double()
            g2 = blk.ls2.gamma.double()
            moms = [SW.Mom(4096, 1024), SW.Mom(4096, 1024)]
            for i, r in enumerate(S):
                y1t = SW.attn_res(blk, ht[i].float())
                at = SW.hidden(blk, y1t)
                outt = blk.mlp.fc2(at)
                y1c = SW.attn_res(blk, hc[i].float())
                ac = SW.hidden(blk, y1c)
                moms[split[r['id']]].add(ac[0], outt[0] + (y1t[0] - y1c[0]) / blk.ls2.gamma)
                ht[i] = (y1t + blk.ls2(outt)).half()
                hc[i] = y1c.half()
                del y1t, at, outt, y1c, ac
            fitm, valm = moms
            Saa, Sya, _ = fitm.cov()
            errs = [SW.err(*SW.solve(W, Saa, Sya, fitm.mua, fitm.muy, e), valm, g2 ** 2) for e in SW.GRID]
            j = SW.pick(errs)
            del Saa, Sya
            allm = fitm.merged(valm)
            Saa, Sya, _ = allm.cov()
            Wp, bp = SW.solve(W, Saa, Sya, allm.mua, allm.muy, SW.GRID[j])
            del Saa, Sya, allm, fitm, valm, moms
            import copy
            new = copy.deepcopy(blk)
            new.mlp.fc2.weight.data = Wp.float().contiguous()
            new.mlp.fc2.bias.data = bp.float().contiguous()
            for i in range(len(S)):
                y1c = hc[i].float()
                hc[i] = (y1c + new.ls2(new.mlp.fc2(SW.hidden(new, y1c))) ).half()
            os.makedirs(f'{OUT}/apps_{label}', exist_ok=True)
            torch.save(new, f'{OUT}/apps_{label}/tail_{k}.pt')
            apps[k] = f'{OUT}/apps_{label}/tail_{k}.pt'
            log_rows.append(dict(variant=variant, block=k, kind='tail_absorb', eps=SW.GRID[j],
                                 val_rel=errs[j] / errs[-1] if errs[-1] > 0 else None, input_drift_rel=num / den,
                                 seconds=time.time() - t0, rss_gb=guard(f'tail {k}') / 1e9))
            log(f'{variant} block {k} tail O3 refit: eps {SW.GRID[j]:g} val_rel {errs[j] / errs[-1]:.4f} '
                f'input drift {num / den:.3e} ({time.time() - t0:.1f}s, rss {rss_now() / 1e9:.2f} GB)')
            del blk, new
            k += 1
            did = True
            continue
        if pair is None:
            blk = block_k(bm, k)
            for i in range(len(S)):
                ht[i] = blk(ht[i].float()).half()
                hc[i] = blk(hc[i].float()).half()
            del blk
            log_rows.append(dict(variant=variant, block=k, kind='untied', input_drift_rel=num / den,
                                 seconds=time.time() - t0))
            log(f'{variant} block {k} untied: input drift {num / den:.3e}')
            k += 1
            continue
        a, b = pair
        pv = variant[:-4] if variant.endswith('Tail') else variant
        blk_a, blk_b = block_k(bm, a), block_k(bm, b)
        acc = Acc()
        for i in range(len(S)):
            xt = ht[i].float()
            ot, it_a = capture(blk_a, xt)
            if pv == 'static':
                for m in T.MATRICES:
                    acc.add(('a', m, 'cc'), it_a[m], it_a[m])
                _, it_b = capture(blk_b, ot)
                for m in T.MATRICES:
                    acc.add(('b', m, 'cc'), it_b[m], it_b[m])
                continue
            oc, ic_a = capture(blk_a, hc[i].float())
            for m in T.MATRICES:
                acc.add(('a', m, 'cc'), ic_a[m], ic_a[m])
                if pv == 'seqT':
                    acc.add(('a', m, 'tc'), it_a[m], ic_a[m])
            del ic_a
            _, it_b = capture(blk_b, ot)
            _, ic_b = capture(blk_b, oc)
            for m in T.MATRICES:
                acc.add(('b', m, 'cc'), ic_b[m], ic_b[m])
                if pv == 'seqT':
                    acc.add(('b', m, 'tc'), it_b[m], ic_b[m])
            del it_a, it_b, ic_b, ot, oc
        relieve()
        mom = {}
        for key in list(acc.s):
            mom[key] = acc.s.pop(key).div_(acc.n[key])
        del acc
        t1 = time.time()
        app_a, app_b = tie_pair(blk_a, blk_b, a, b, ranks[pair], mom, pv == 'seqT', info)
        assert not mom, list(mom)
        for i in range(len(S)):
            ht[i] = blk_b(blk_a(ht[i].float())).half()
            hc[i] = app_b(app_a(hc[i].float())).half()
        os.makedirs(f'{OUT}/apps_{label}', exist_ok=True)
        torch.save((app_a, app_b), f'{OUT}/apps_{label}/{a}_{b}.pt')
        apps[a] = apps[b] = f'{OUT}/apps_{label}/{a}_{b}.pt'
        del blk_a, blk_b, app_a, app_b
        log_rows.append(dict(variant=variant, block=a, kind='pair', input_drift_rel=num / den,
                             seconds=time.time() - t0, build_s=time.time() - t1, rss_gb=guard(f'pair {pair}') / 1e9))
        log(f'{variant} pair {pair}: input drift {num / den:.3e} ({time.time() - t0:.1f}s, build '
            f'{time.time() - t1:.1f}s, rss {rss_now() / 1e9:.2f} GB)')
        k += 2
        did = True
        if os.environ.get('SEQ_SMOKE') and k > 4:
            break
    if one_step:
        save_state()
        print('FIT_DONE', flush=True)
    return apps


@torch.no_grad()
def evaluate(bb, apps, label, rows_img, rows_blk):
    Fr = frames('fid')
    assert len(Fr) == 48
    for r in Fr:
        h, _ = image_tokens(bb, r)
        ht, hc = h, h.clone()
        taps = {}
        for k, blk in enumerate(bb.blocks):
            cm = apps.get(k, blk)
            ht_next = blk(ht)
            inj = cm(ht)
            hc_next = cm(hc)
            ref = ht_next[0, 1:].double()
            rows_blk.append(dict(label=label, image=r['id'], dataset=r['dataset'], block=k + 1,
                                 inj=float(((inj[0, 1:].double() - ref) ** 2).sum()),
                                 acc=float(((hc_next[0, 1:].double() - ref) ** 2).sum()),
                                 den=float((ref ** 2).sum())))
            ht, hc = ht_next, hc_next
            if k in TAPS0:
                t = F.layer_norm(hc, (1024,), eps=1e-6)[0, 1:].double()
                q = F.layer_norm(ht, (1024,), eps=1e-6)[0, 1:].double()
                taps[k] = float(((t - q) ** 2).sum() / (q ** 2).sum())
        row = dict(label=label, image=r['id'], dataset=r['dataset'], group=r['group'],
                   **{f'rel{j + 1}': taps[k] for j, k in enumerate(TAPS0)})
        row['rel_mean'] = float(np.mean([taps[k] for k in TAPS0]))
        rows_img.append(row)
    return float(np.mean([x['rel_mean'] for x in rows_img]))


def write(path, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


def main(argc: int, *argv: str) -> int:
    variant, mode = argv[1], argv[2]
    label = label_of(variant)
    log(f'{label} {mode}: torch {torch.__version__}, threads {torch.get_num_threads()}')
    if mode in ('fit', 'step'):
        fit_rows, info = [], []
        fit(meta_backbone(), variant, label, fit_rows, info, one_step=mode == 'step')
        write(f'{OUT}/fit_{label}.csv', fit_rows)
        write(f'{OUT}/tieinfo_{label}.csv', info)
        log(f'{label}: fit {mode} saved (peak rss {rss_gb():.2f} GB; solver worker peak '
            f'{max(WORKER_RSS, default=0):.2f} GB)')
        return 0
    bb = full_backbone()          # imports the hub modules the pickled applications refer to
    log(f'full backbone materialised; current rss {rss_now() / 1e9:.2f} GB')
    apps = {}
    for a, b in PAIRS:
        p = f'{OUT}/apps_{label}/{a}_{b}.pt'
        if not os.path.exists(p) and variant.endswith('Tail'):
            p = f'{OUT}/apps_{label_of(variant[:-4])}/{a}_{b}.pt'
        apps[a], apps[b] = torch.load(p, weights_only=False)
    for k in TAIL:
        if os.path.exists(f'{OUT}/apps_{label}/tail_{k}.pt'):
            apps[k] = torch.load(f'{OUT}/apps_{label}/tail_{k}.pt', weights_only=False)
    n_unique = sum(p.numel() for p in {id(p): p for kk, ap in apps.items() if kk not in TAIL
                                         for p in ap.parameters()}.values())
    n_tail = sum(p.numel() for kk, ap in apps.items() if kk in TAIL for p in ap.parameters())
    log(f'{label}: refitted tail blocks {sorted(k for k in apps if k in TAIL)} carry {n_tail:,} params (same as the '
        f'teacher blocks they replace: {len([k for k in apps if k in TAIL])} x 12,598,272)')
    log(f'{label}: unique params in the 18 tied applications {n_unique:,}; + embed/norm/6 untied blocks '
        f'77,599,744 = {n_unique + 77599744:,}')
    rows_img, rows_blk = [], []
    rel = evaluate(bb, apps, label, rows_img, rows_blk)
    write(f'{OUT}/fid_{label}.csv', rows_img)
    write(f'{OUT}/drift_{label}.csv', rows_blk)
    taps = [float(np.mean([x[f'rel{j}'] for x in rows_img])) for j in (1, 2, 3, 4)]
    log(f'RESULT {label}: fid rel_mean {rel:.6f} taps {[round(t, 5) for t in taps]} (48 fidelity frames)')
    json.dump(dict(variant=label, rel_mean=rel, taps=taps, n=len(rows_img), unique_params_tied=n_unique),
              open(f'{OUT}/result_{label}.json', 'w'))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
