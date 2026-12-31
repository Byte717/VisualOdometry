"""SEQ probe P1: sequential (error-propagation-aware) ridge fc2 compensation for the VOD-E018 W-ridge plan
(Wobs-global+ridge masks), CPU only, RGB of train frames only (no labels).

variants
  static   the E018 plan's own compensated fc2 arrays (control; must reproduce fid rel_mean 0.028568 up to CPU/MPS
           rounding)
  local    GPTQ-style: target y = W a_c (teacher fc2 on the compressed path's full hidden), inputs a_c,K
  teacher  cross-moment: target y = W a_t + b (teacher fc2 output on the teacher path), inputs a_c,K
  absorb   residual-absorbing: target y = W a_t + b + (y1_t - y1_c) / gamma2 (cancel the accumulated drift at the
           block output), inputs a_c,K; eps chosen with gamma2^2 row weights (residual-stream units)
All seq variants: W' = W_K + (S_ya - W_K S_aa)(S_aa + lam I)^-1, b' = mu_y - W' mu_a (centred), lam = eps mean diag S_aa,
eps on the E018 grid chosen on the E018 fit/val split of the 48 statistics frames (pick_eps rule), refit on all 48.
Fidelity on the E018 48 fidelity frames: taps after blocks 6/12/18/24 (1-based), parameter-free LN, rel = ||t-r||^2/||r||^2
over patch tokens, rel_mean = mean of 4; plus per-block drift and local-injection energies (raw stream, patch tokens).
"""
import json
import subprocess
from seq_common import *

GRID = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, math.inf)
TAPS0 = (5, 11, 17, 23)
OUT = '/private/tmp/claude-502/s/825626827942/scratchpad/alg2/seq/out'
RSS_CAP = 2.9e9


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


def load_plan():
    z = np.load(PLAN_DIR + '/plan.npz')
    names = list(z['names'])
    i = names.index('Wobs-global+ridge')
    keep = np.unpackbits(z['mlp_keep_bits'][i], axis=-1, count=4096).astype(bool)
    assert keep.sum() == 24 * 2401, keep.sum()
    r = np.load(RIDGE_NPZ)

    class Lazy:
        def __getitem__(self, k):
            w = torch.from_numpy(r[f'w{k}'])
            assert w.shape == (1024, int(keep[k].sum()))
            return w, torch.from_numpy(r[f'b{k}'])
    return keep, Lazy()


def ridge_split():
    return {r['id']: (1 if r['split'] == 'val' else 0)
            for r in csv.DictReader(open(PLAN_DIR + '/ridge_split.csv'))}


def attn_res(blk, x):
    return x + blk.ls1(blk.attn(blk.norm1(x)))


def hidden(blk, y1):
    return blk.mlp.act(blk.mlp.fc1(blk.norm2(y1)))


class Mom:
    """Chan-merged centred moments of (a in R^p, y in R^d) over tokens: n, mu_a, mu_y, M2aa, M2ya, ssy (per channel)."""

    def __init__(self, p, d):
        self.n = 0
        self.mua = torch.zeros(p, dtype=torch.float64)
        self.muy = torch.zeros(d, dtype=torch.float64)
        self.Maa = torch.zeros(p, p, dtype=torch.float64)
        self.Mya = torch.zeros(d, p, dtype=torch.float64)
        self.ssy = torch.zeros(d, dtype=torch.float64)

    def add(self, a, y):
        nb = a.shape[0]
        ma, my = a.mean(0), y.mean(0)
        ac, yc = a - ma, y - my
        Gaa = (ac.T @ ac).double()
        Gya = (yc.T @ ac).double()
        ssb = (yc.double() ** 2).sum(0)
        ma, my = ma.double(), my.double()
        na = self.n
        n = na + nb
        da, dy = ma - self.mua, my - self.muy
        f = na * nb / n
        self.Maa += Gaa
        self.Mya += Gya
        self.ssy += ssb
        if na:
            self.Maa.addr_(da, da, alpha=f)
            self.Mya.addr_(dy, da, alpha=f)
            self.ssy += f * dy ** 2
        self.mua += da * (nb / n)
        self.muy += dy * (nb / n)
        self.n = n

    def merged(self, other):
        m = self
        na, nb = self.n, other.n
        n = na + nb
        da, dy = other.mua - self.mua, other.muy - self.muy
        f = na * nb / n
        m.n = n
        m.Maa += other.Maa
        m.Maa.addr_(da, da, alpha=f)
        m.Mya += other.Mya
        m.Mya.addr_(dy, da, alpha=f)
        m.ssy += other.ssy + f * dy ** 2
        m.mua += da * (nb / n)
        m.muy += dy * (nb / n)
        return m

    def cov(self):
        S = self.Maa / self.n
        S += S.T.clone()
        S *= 0.5
        return S, self.Mya / self.n, self.ssy / self.n


def solve(WK, Saa, Sya, mua, muy, eps):
    if math.isinf(eps):
        Wp = WK.clone()
    else:
        lam = eps * float(Saa.diagonal().mean())
        M = Saa.clone()
        M.diagonal().add_(lam)
        L = torch.linalg.cholesky(M)
        del M
        R = Sya - WK @ Saa                                  # d x p
        Wp = WK + torch.cholesky_solve(R.T.contiguous(), L).T
        del L
    return Wp, muy - Wp @ mua


def err(Wp, bp, mom_e, w):
    """E over the evaluation moments of sum_c w_c (y_c - W'a - b')_c^2."""
    Saa, Sya, syy = mom_e.cov()
    o = mom_e.muy - Wp @ mom_e.mua - bp
    t = syy - 2 * (Wp * Sya).sum(1) + ((Wp @ Saa) * Wp).sum(1) + o ** 2
    return float((w * t).sum())


def pick(errs):
    best = min(errs)
    return max(i for i, v in enumerate(errs) if v <= best + 1e-12 * abs(best))


@torch.no_grad()
def fit(bb_meta, variant, keep, static, log_rows):
    S = frames('stats')
    split = ridge_split()
    assert len(S) == 48 and all(r['id'] in split for r in S)
    tok = embed_only(bb_meta)
    ht = []
    for r in S:
        h, _ = image_tokens(tok, r)
        ht.append(h.half())
    del tok
    hc = [h.clone() for h in ht]
    log(f'{variant}: 48 statistics frames tokenised ({sum(h.shape[1] for h in ht)} tokens), rss {guard("tok") / 1e9:.2f} GB')
    comp = {}
    for k in range(24):
        t0 = time.time()
        blk = block_k(bb_meta, k)
        K = torch.as_tensor(np.nonzero(keep[k])[0])
        W = blk.mlp.fc2.weight.double()
        b = blk.mlp.fc2.bias.double()
        WK = W[:, K]
        g2 = blk.ls2.gamma.double()
        moms = [Mom(len(K), 1024), Mom(len(K), 1024)]
        dr_num = dr_den = 0.0
        for i, r in enumerate(S):
            y1t = attn_res(blk, ht[i].float())
            at = hidden(blk, y1t)
            outt = blk.mlp.fc2(at)
            y1c = attn_res(blk, hc[i].float())
            ac = hidden(blk, y1c)
            acK = ac[0][:, K]
            base_v = variant.replace('_sp', '').replace('bias', '')
            if base_v == 'local':
                y = blk.mlp.fc2(ac)[0]
            elif base_v == 'teacher':
                y = outt[0]
            elif base_v == 'absorb':
                y = outt[0] + (y1t[0] - y1c[0]) / blk.ls2.gamma
            else:
                raise ValueError(variant)
            moms[split[r['id']]].add(acK, y)
            dr_num += float(((hc[i][0, 1:].double() - ht[i][0, 1:].double()) ** 2).sum())
            dr_den += float((ht[i][0, 1:].double() ** 2).sum())
            ht[i] = (y1t + blk.ls2(outt)).half()
            hc[i] = y1c.half()               # advanced after the fit
            del y1t, at, outt, ac, acK, y
        w = (g2 ** 2) if variant.startswith('absorb') else torch.ones(1024, dtype=torch.float64)
        fitm, valm = moms
        Saa, Sya, _ = fitm.cov()
        sw, sb = static[k]
        sw, sb = sw.double(), sb.double()
        prior = sw if variant.endswith('_sp') else WK
        errs, sols = [], []
        for e in GRID:
            Wp, bp = solve(prior, Saa, Sya, fitm.mua, fitm.muy, e)
            errs.append(err(Wp, bp, valm, w))
        j = len(GRID) - 1 if 'bias' in variant else pick(errs)   # *bias*: eps = inf, prior kept, bias refit only
        # static arrays on the same (drifted) validation moments, same target: how far the teacher-statistics fit is
        st_val = err(sw, sb, valm, w)
        del Saa, Sya
        allm = fitm.merged(valm)
        Saa, Sya, _ = allm.cov()
        Wp, bp = solve(prior, Saa, Sya, allm.mua, allm.muy, GRID[j])
        ins = err(Wp, bp, allm, w)
        ins_ref = err(*solve(WK, Saa, Sya, allm.mua, allm.muy, math.inf), allm, w)
        st_ins = err(sw, sb, allm, w)
        del sw, sb, prior
        comp[k] = (Wp.float(), bp.float())
        for i in range(len(S)):
            y1c = hc[i].float()
            acK = hidden(blk, y1c)[0][:, K]
            hc[i] = (y1c + blk.ls2(F.linear(acK, comp[k][0], comp[k][1]))[None]).half()
        row = dict(variant=variant, block=k, kept=len(K), eps=GRID[j], val_err=errs[j], val_ref_inf=errs[-1],
                   val_rel=errs[j] / errs[-1] if errs[-1] > 0 else None, static_val_err=st_val,
                   static_val_rel=st_val / errs[-1] if errs[-1] > 0 else None,
                   insample_err=ins, insample_ref_inf=ins_ref, static_insample_err=st_ins,
                   input_drift_rel=dr_num / dr_den, n_fit=fitm.n, n_val=valm.n, seconds=time.time() - t0,
                   rss_gb=guard(f'block {k}') / 1e9)
        log_rows.append(row)
        log(f'{variant} block {k}: |K| {len(K)} eps {GRID[j]:g} val_rel {row["val_rel"]:.4f} static_on_drifted '
            f'{row["static_val_rel"]:.4f} input drift {row["input_drift_rel"]:.3e} ({row["seconds"]:.1f}s, '
            f'rss {row["rss_gb"]:.2f} GB)')
        del moms, fitm, valm, allm, Saa, Sya, blk
    del ht, hc
    return comp


@torch.no_grad()
def evaluate(bb, comp, keep, label, rows_img, rows_blk, use='fid'):
    Fr = frames(use)
    assert len(Fr) == 48
    Ks = [torch.as_tensor(np.nonzero(keep[k])[0]) for k in range(24)]
    for r in Fr:
        h, _ = image_tokens(bb, r)
        ht, hc = h, h.clone()
        taps = {}
        for k, blk in enumerate(bb.blocks):
            # local injection: the compressed block on the TEACHER input
            y1t = attn_res(blk, ht)
            at = hidden(blk, y1t)
            ht_next = y1t + blk.ls2(blk.mlp.fc2(at))
            inj = y1t + blk.ls2(F.linear(at[0][:, Ks[k]], comp[k][0], comp[k][1]))[None]
            y1c = attn_res(blk, hc)
            hc_next = y1c + blk.ls2(F.linear(hidden(blk, y1c)[0][:, Ks[k]], comp[k][0], comp[k][1]))[None]
            ref = ht_next[0, 1:].double()
            den = float((ref ** 2).sum())
            rows_blk.append(dict(label=label, image=r['id'], dataset=r['dataset'], block=k + 1,
                                 inj=float(((inj[0, 1:].double() - ref) ** 2).sum()),
                                 acc=float(((hc_next[0, 1:].double() - ref) ** 2).sum()), den=den))
            ht, hc = ht_next, hc_next
            if k in TAPS0:
                t = F.layer_norm(hc, (1024,), eps=1e-6)[0, 1:].double()
                q = F.layer_norm(ht, (1024,), eps=1e-6)[0, 1:].double()
                taps[k] = float(((t - q) ** 2).sum() / (q ** 2).sum())
        row = dict(label=label, image=r['id'], dataset=r['dataset'], group=r['group'],
                   **{f'rel{j + 1}': taps[k] for j, k in enumerate(TAPS0)})
        row['rel_mean'] = float(np.mean([taps[k] for k in TAPS0]))
        rows_img.append(row)
    return float(np.mean([x['rel_mean'] for x in rows_img if x['label'] == label]))


def write(path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


def main(argc: int, *argv: str) -> int:
    variant = argv[1]
    mode = argv[2] if argc > 2 else None
    if os.path.exists(f'{OUT}/SKIP_{variant}'):
        print(f'SKIP_{variant} present')
        return 3
    if mode is None and os.path.exists(OUT + '/STOP_CHAIN'):
        print('STOP_CHAIN present: run with an explicit mode (fit | eval)')
        return 3
    os.makedirs(OUT, exist_ok=True)
    log(f'variant {variant}')
    keep, static = load_plan()
    fit_rows = []
    if variant == 'static':
        comp = {k: static[k] for k in range(24)}
    elif mode in ('eval', 'evalstats'):
        z = np.load(f'{OUT}/comp_{variant}.npz')
        comp = {k: (torch.from_numpy(z[f'w{k}']), torch.from_numpy(z[f'b{k}'])) for k in range(24)}
    else:
        comp = fit(meta_backbone(), variant, keep, static, fit_rows)
        write(f'{OUT}/fit_{variant}.csv', fit_rows)
        np.savez(f'{OUT}/comp_{variant}.npz', **{f'w{k}': v[0].numpy() for k, v in comp.items()},
                 **{f'b{k}': v[1].numpy() for k, v in comp.items()})
        if mode == 'fit':
            log(f'{variant}: fit saved')
            return 0
    del static
    bb = full_backbone()
    log(f'full backbone materialised; current rss {rss_now() / 1e9:.2f} GB')
    rows_img, rows_blk = [], []
    use = 'stats' if mode == 'evalstats' else 'fid'
    rel = evaluate(bb, comp, keep, variant, rows_img, rows_blk, use)
    if use == 'stats':
        variant = variant + '_onstats'
    write(f'{OUT}/fid_{variant}.csv', rows_img)
    write(f'{OUT}/drift_{variant}.csv', rows_blk)
    taps = [float(np.mean([x[f'rel{j}'] for x in rows_img])) for j in (1, 2, 3, 4)]
    log(f'RESULT {variant}: fid rel_mean {rel:.6f} taps {[round(t, 5) for t in taps]} (48 fidelity frames)')
    json.dump(dict(variant=variant, rel_mean=rel, taps=taps, n=len(rows_img)), open(f'{OUT}/result_{variant}.json', 'w'))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
