"""CPU tests of the tie-allocation tools (research_reset/vodepth/alloc.py) on tiny random ViTs (dim 64, 6 blocks) and
synthetic statistics / spectra.

Run: source /Users/Shared/Code/Globals/globalEnv/bin/activate && OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
     python -m pytest -q -p no:cacheprovider research_reset/vodepth/tests/test_alloc.py
No real weights, downloads, MPS or real data: a synthetic cohort (train files hold RGB only), tiny hub-format .pth files
and every output live under pytest's tmp directories. The ViT-L numbers are checked from the shapes alone.
"""
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from research_reset.vodepth import tying as T  # noqa: E402
from research_reset.vodepth import p1 as P  # noqa: E402
from research_reset.vodepth import heal as H  # noqa: E402
from research_reset.vodepth import alloc as AL  # noqa: E402
from research_reset.data.interface import group_bucket  # noqa: E402

DIM, HEADS, DEPTH = 64, 4, 6
ARCH = json.dumps(dict(img_size=56, embed_dim=DIM, depth=DEPTH, num_heads=HEADS))
CPU = torch.device('cpu')
GUARDS = ['--min-free-pct', '-1', '--max-swap-growth-mib', '-1']


def tiny_vit(depth=DEPTH, seed=0, dtype=torch.float64):
    """Random DINOv2-architecture ViT (patch 14, img 56) with non-trivial norms, biases and LayerScale (test_heal's)."""
    torch.manual_seed(seed)
    base = T.build_vit('custom', img_size=56, embed_dim=DIM, depth=depth, num_heads=HEADS).double().eval()
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for name, p in base.named_parameters():
            if not name.startswith('blocks.'):
                continue
            if p.ndim == 2:
                p.mul_(5.0)
            else:
                p.add_(0.2 * torch.randn(p.shape, generator=g, dtype=p.dtype))
    return base.to(dtype).requires_grad_(False)


def _groups(dataset, lo, hi, n, start=0):
    out, k = [], start
    while len(out) < n:
        g = f'{dataset[:3]}{k}'
        k += 1
        if lo <= group_bucket(dataset, g, 'vod1') <= hi:
            out.append(g)
    return out


def _cohort(tmp):
    """2 families; train: 4 groups x 2 frames (RGB only: no label can be read); dev_select: 2 groups x 2 frames with
    labels (must never be selected)."""
    rng = np.random.default_rng(0)
    recs = []
    for fam in ('ARKitScenes', 'Taskonomy'):
        (tmp / fam).mkdir(exist_ok=True)
        for role, (lo, hi), n in (('dev_select', (80, 89), 2), ('train', (0, 79), 4)):
            for g in _groups(fam, lo, hi, n):
                for j in range(2):
                    fid = f'{fam[:3]}_{g}_{j}'
                    yy, xx = np.mgrid[0:42, 0:56]
                    depth = (1.0 + 0.05 * yy + 0.03 * xx * (1 + j) + rng.random((42, 56))).astype(np.float32)
                    rgb = np.clip(np.stack([depth * 40, 255 - depth * 30, rng.random((42, 56)) * 255], -1), 0, 255)
                    labels = {} if role == 'train' else dict(depth=depth, valid=np.ones(depth.shape, bool))
                    np.savez_compressed(tmp / fam / f'{fid}.npz', rgb=rgb.astype(np.uint8), **labels)
                    recs.append(dict(id=fid, dataset=fam, family=fam, group=g, scene=g,
                                     bucket=group_bucket(fam, g, 'vod1'), role=role, split=role,
                                     npz=f'{fam}/{fid}.npz', status='ok'))
    man = tmp / 'frames.jsonl'
    man.write_text('\n'.join(json.dumps(r) for r in recs))
    return man


def _cli(w, cmd, exp_id, name, *extra, weights=True):
    argv = ['alloc', cmd, '--exp-id', exp_id, '--name', name, '--experiments-root', str(w['exp']), *GUARDS]
    if weights:
        argv += ['--weights-l', str(w['tmp'] / 'l.pth'), '--arch-l', ARCH]
    rc = AL.main(len(argv), *argv, *extra)
    return rc, w['exp'] / f'{exp_id}_{name}'


def _summary(d):
    return json.loads((d / 'summary.json').read_text())


def _stats_cli(w, exp_id, name, *extra):
    return _cli(w, 'stats', exp_id, name, '--manifest', str(w['man']), '--device', 'cpu', '--tokens', '20',
                '--out-dir', str(w['tmp'] / 'stats' / name), '--min-disk-free-gb', '0', *extra)


@pytest.fixture(scope='module')
def world(tmp_path_factory):
    """A tiny world shared by the CLI tests: cohort, weights, in-sample (6 frames, salt vod1-fid120) and held-out (6
    frame-disjoint frames, salt vod1-wpfid) statistics written by `alloc stats`."""
    mp = pytest.MonkeyPatch()
    tmp = tmp_path_factory.mktemp('alloc')
    for key in ('HF_HOME', 'TORCH_HOME', 'TMPDIR', 'HF_HUB_OFFLINE', 'RR_CKPT_VITL', 'RR_CKPT_VITB'):
        mp.setenv(key, 'x')
    mp.setattr(P, 'SCRATCH', tmp / 'scratch')
    mp.setattr(P, 'USE_ASSETS', False)
    mp.setattr(H, 'USE_ASSETS', False)
    mp.setattr(AL, 'USE_ASSETS', False)
    mp.setattr(P, 'DEFAULT_L', ())
    mp.delenv('VOD_DINOV2_L', raising=False)
    man = _cohort(tmp)
    torch.save(tiny_vit(dtype=torch.float32).state_dict(), tmp / 'l.pth')
    exp = tmp / 'exp'
    exp.mkdir()
    w = dict(tmp=tmp, man=man, exp=exp)
    rc, d_in = _stats_cli(w, 'VOD-E950', 'in6', '--n-images', '6', '--salt', 'vod1-fid120')
    assert rc == 0, _summary(d_in)['result']
    s_in = _summary(d_in)['result']['file']['path']
    rc, d_ho = _stats_cli(w, 'VOD-E950', 'ho6', '--n-images', '6', '--salt', 'vod1-wpfid', '--exclude-stats', s_in)
    assert rc == 0, _summary(d_ho)['result']
    w.update(d_in=d_in, d_ho=d_ho, s_in=Path(s_in), s_ho=Path(_summary(d_ho)['result']['file']['path']))
    yield w
    mp.undo()


def _base():
    return tiny_vit(dtype=torch.float32)


def _load(path):
    obj = torch.load(str(path), map_location='cpu', weights_only=True)
    return obj['stats'], obj.get('means'), obj['meta']


def _train_frames(man):
    return P.load_frames(man, None, H.TRAIN_BUCKETS, ['train'], None, P.SALT, None, [])


def _spd(n, seed, mu_scale=0.5):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(4 * n, n, generator=g, dtype=torch.float64) @ torch.randn(n, n, generator=g, dtype=torch.float64)
    X = X + mu_scale * torch.randn(n, generator=g, dtype=torch.float64)
    return X.T @ X / X.shape[0], X.mean(0)


# --------------------------------------------------------------------------------------------------------------------
# stats
# --------------------------------------------------------------------------------------------------------------------
def test_stats_cli_equals_heal_collector_and_the_heldout_set_is_frame_disjoint(world):
    s_in, mu_in, meta_in = _load(world['s_in'])
    s_ho, _, meta_ho = _load(world['s_ho'])
    frames = _train_frames(world['man'])
    sel = H.select_stats_frames(frames, 6, 'vod1-fid120')
    assert meta_in['frame_ids'] == [f.id for f in sel]
    stats, means, counts = H.collect_train_stats(_base(), sel, 20, range(DEPTH), CPU, with_means=True)
    assert H.stats_sha256(stats) == meta_in['stats_sha256'] == H.stats_sha256(s_in)     # bit-identical to heal's
    assert H.means_sha256(means) == meta_in['means_sha256'] == H.means_sha256(mu_in)
    # heal can read it (v2) and the digests are checked there too
    got = H.load_stats_moments(world['s_in'])
    assert got['format'] == H.STATS_FORMAT_V2 and sorted(got['stats']) == list(range(DEPTH))
    # held-out: train frames only, none of the in-sample frames; group overlap recorded, not hidden
    assert not set(meta_ho['frame_ids']) & set(meta_in['frame_ids'])
    train_ids = {f.id for f in frames}
    assert set(meta_ho['frame_ids']) <= train_ids and set(meta_in['frame_ids']) <= train_ids
    r_ho = _summary(world['d_ho'])['result']
    assert r_ho['exclude']['frames_shared'] == 0 and r_ho['exclude']['scope'] == 'frames'
    assert r_ho['exclude']['group_overlap']['n_frames'] == 6
    rest = [f for f in frames if f.id not in set(meta_in['frame_ids'])]
    assert meta_ho['frame_ids'] == [f.id for f in H.select_stats_frames(rest, 6, 'vod1-wpfid')]
    # ledger-friendly record
    rec = _summary(world['d_in'])['result']['file']
    assert rec['bytes'] == world['s_in'].stat().st_size and rec['sha256'] == T.sha256_file(world['s_in'])
    s = _summary(world['d_in'])
    assert s['status'] == 'complete' and s['exit_code'] == 0 and len(s['protocol_sha256']) == 64
    assert s['protocol']['frame_ids_sha256'] == AL._ids_sha(meta_in['frame_ids'])
    assert (world['d_in'] / 'events.jsonl').exists() and (world['d_in'] / 'frames.csv').exists()
    assert 'research_reset.vodepth.alloc' in (world['d_in'] / 'command.txt').read_text()


def test_stats_group_exclusion_and_refusals(world):
    rc, d = _stats_cli(world, 'VOD-E951', 'grp', '--n-images', '-1', '--salt', 'vod1-wpfid',
                       '--exclude-stats', str(world['s_in']), '--exclude-scope', 'groups')
    assert rc == 0, _summary(d)['result']
    r = _summary(d)['result']
    assert r['exclude']['group_overlap']['n_shared_groups'] == 0
    _, _, meta = _load(r['file']['path'])
    _, _, meta_in = _load(world['s_in'])
    g_in = {(f['dataset'], f['group']) for f in meta_in['frames']}
    assert meta['frames'] and not {(f['dataset'], f['group']) for f in meta['frames']} & g_in
    # more frames than exist: refused, recorded, non-zero exit, no file
    rc, d = _stats_cli(world, 'VOD-E951', 'toomany', '--n-images', '100')
    assert rc == 1 and _summary(d)['status'] == 'failed' and 'only' in _summary(d)['result']['error']
    assert not (world['tmp'] / 'stats' / 'toomany' / AL.STATS_FILE).exists()
    # an existing statistics file is never overwritten; --resume reuses it only with the same frames
    out = world['tmp'] / 'stats' / 'in6'
    rc, d = _cli(world, 'stats', 'VOD-E951', 'again', '--manifest', str(world['man']), '--device', 'cpu', '--tokens',
                 '20', '--out-dir', str(out), '--min-disk-free-gb', '0', '--n-images', '6', '--salt', 'vod1-fid120')
    assert rc == 1 and 'already holds' in _summary(d)['result']['error']
    rc, d = _cli(world, 'stats', 'VOD-E951', 'again2', '--manifest', str(world['man']), '--device', 'cpu', '--tokens',
                 '20', '--out-dir', str(out), '--min-disk-free-gb', '0', '--n-images', '6', '--salt', 'vod1-wpfid',
                 '--resume')
    assert rc == 1 and 'differ' in _summary(d)['result']['error']
    assert T.sha256_file(world['s_in']) == _summary(world['d_in'])['result']['file']['sha256']


# --------------------------------------------------------------------------------------------------------------------
# spectra = the construction objectives
# --------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('shape', [(12, 8), (8, 12)])
def test_spectrum_tails_equal_the_construction_objective(shape):
    out, inp = shape
    g = torch.Generator().manual_seed(3)
    Wa = torch.randn(out, inp, generator=g, dtype=torch.float64)
    Wb = Wa + 0.5 * torch.randn(out, inp, generator=g, dtype=torch.float64)
    Ca, mua = _spd(inp, 1)
    Cb, mub = _spd(inp, 2)
    k = min(out, inp)
    meanc = AL.item_spectrum(Wa, Wb, Ca, Cb, 'meanC')
    e = torch.linalg.eigvalsh((Ca + Cb) / 2).clamp_min(0)
    lam = 1e-6 * float(e.mean()) + 1e-300
    I = torch.eye(inp, dtype=torch.float64)
    ps = AL.item_spectrum(Wa, Wb, Ca, Cb, 'ps', 1e-4)
    psc = AL.item_spectrum(Wa, Wb, Ca, Cb, 'psc', 1e-4, mua, mub)
    Car, Cbr = T.ridge_spd(Ca, 1e-4)[0], T.ridge_spd(Cb, 1e-4)[0]
    for r in sorted({0, 1, 2, k // 2, k // 2 + 1, k}):
        c = AL.components(r, out, inp)
        assert c == min(2 * r, k)
        tie = T.build_tie(Wa, Wb, r, 'meanC', Ca, Cb)
        J = T.pair_objective(Wa, Wb, tie, Ca + lam * I, Cb + lam * I)
        assert math.isclose(AL.tails(meanc['sigma2'])[c], J, rel_tol=1e-9, abs_tol=1e-12)
        tie = T.build_tie(Wa, Wb, r, 'ps', Ca, Cb, eps=1e-4)
        t = AL.tails(ps['sigma2'])[c]
        assert math.isclose(t, tie.info['J'], rel_tol=1e-9, abs_tol=1e-12)
        assert math.isclose(t, T.pair_objective(Wa, Wb, tie, Car, Cbr), rel_tol=1e-7, abs_tol=1e-10)
        tie = T.build_tie(Wa, Wb, r, 'psc', Ca, Cb, mua, mub, eps=1e-4)
        assert math.isclose(AL.tails(psc['sigma2'])[c], tie.info['J'], rel_tol=1e-9, abs_tol=1e-12)
        assert math.isclose(AL.rho_at(ps, r), t / ps['N'], rel_tol=1e-12)
    assert AL.rho_at(ps, T.UNTIE) == 0.0 and AL.tails(ps['sigma2'])[k] == 0.0
    N = 0.5 * (float(torch.trace(Wa @ Ca @ Wa.T)) + float(torch.trace(Wb @ Cb @ Wb.T)))
    assert math.isclose(ps['N'], N, rel_tol=1e-12) and math.isclose(meanc['N'], N, rel_tol=1e-12)


def test_psgate_worked_example_and_decision_rules():
    D = torch.eye(2, dtype=torch.float64)
    Ca, Cb = torch.diag(torch.tensor([1.0, 0.01], dtype=torch.float64)), torch.diag(
        torch.tensor([0.01, 1.0], dtype=torch.float64))
    rows = AL.psgate_item(D, torch.zeros(2, 2, dtype=torch.float64), 0, (Ca, Cb), (Ca, Cb), eps_grid=(1e-8,),
                          psc=False)
    base, ps = rows[0], rows[1]
    assert math.isclose(base['J_in'], 0.505, rel_tol=1e-5)
    assert math.isclose(ps['J_in'], 0.02 / 1.01, rel_tol=1e-5) and math.isclose(ps['h_in'], 0.9608, abs_tol=1e-4)

    def item(pair, m, jm, ps_by_eps, psc_by_eps=None):
        out = [dict(pair=pair, matrix=m, construction='meanC', eps=1e-6, J_in=jm, J_ho=jm)]
        out += [dict(pair=pair, matrix=m, construction='ps', eps=e, J_in=j * 0.9, J_ho=j) for e, j in ps_by_eps.items()]
        out += [dict(pair=pair, matrix=m, construction='psc', eps=e, J_in=j, J_ho=j)
                for e, j in (psc_by_eps or {}).items()]
        return out

    grid = (1e-6, 1e-4, 1e-2)
    rows = (item('1-2', 'qkv', 1.0, {1e-6: 0.97, 1e-4: 0.90, 1e-2: 0.95}, {1e-6: 0.80, 1e-4: 0.85, 1e-2: 0.9}) +
            item('1-2', 'fc1', 2.0, {1e-6: 1.96, 1e-4: 1.90, 1e-2: 1.90}, {1e-6: 1.9, 1e-4: 1.9, 1e-2: 1.9}) +
            item('3-4', 'qkv', 1.0, {1e-6: 1.00, 1e-4: 0.98, 1e-2: 0.99}, {1e-6: 0.9, 1e-4: 0.9, 1e-2: 0.9}))
    dec = AL.psgate_decision(rows, grid)
    # mean J_ps/J_meanC: eps 1e-6 0.9833, 1e-4 0.9433, 1e-2 0.9633 -> 1e-4; h = 0.10, 0.05, 0.02 -> median 0.05: PASS
    assert dec['ps']['eps'] == 1e-4 and math.isclose(dec['ps']['median_h_ho'], 0.05, abs_tol=1e-12)
    assert dec['gate']['decision'] == 'PASS' and dec['gate']['passed'] is True
    assert math.isclose(dec['ps']['per_pair']['1-2']['median_h_ho'], 0.075, abs_tol=1e-12)
    assert math.isclose(dec['ps']['per_matrix']['qkv']['median_h_ho'], 0.06, abs_tol=1e-12)
    # psc: mean J_psc/J_meanC 0.8833 (1e-6) < 0.9 < 0.9167 -> 1e-6; vs ps at 1e-4: 1 - 0.8/0.9, 1 - 1.9/1.9,
    # 1 - 0.9/0.98 -> median 0.0816 >= 0.05
    assert dec['psc']['eps'] == 1e-6 and dec['psc_vs_ps']['warranted'] is True
    assert math.isclose(dec['psc_vs_ps']['median_rel_reduction_ho'], 1 - 0.9 / 0.98, rel_tol=1e-12)
    assert AL.psgate_decision(rows, grid, gate_h=0.0501)['gate']['decision'] == 'FAIL'
    # ties go to the smaller eps; an eps with a missing item is not eligible; no item -> not decided
    tie_rows = item('1-2', 'qkv', 1.0, {1e-6: 0.9, 1e-4: 0.9, 1e-2: 0.9})
    assert AL.psgate_decision(tie_rows, grid)['ps']['eps'] == 1e-6
    holes = [r for r in tie_rows if not (r['construction'] == 'ps' and r['eps'] == 1e-6)]
    assert AL.psgate_decision(holes, grid)['ps']['eps'] == 1e-4
    assert AL.psgate_decision([], grid)['gate']['decision'] == 'not decided'
    assert AL.psgate_decision(tie_rows, grid)['psc_vs_ps']['warranted'] is None


def test_psgate_cli_matches_pair_objective_on_both_statistics_sets_and_resumes(world, capsys):
    rc, d = _cli(world, 'psgate', 'VOD-E952', 'gate', '--stats', str(world['s_in']), '--heldout', str(world['s_ho']),
                 '--rank', '2')
    assert rc == 0, _summary(d)['result']
    s = _summary(d)
    assert s['status'] == 'complete' and s['protocol']['rank'] == '2'
    assert s['protocol']['stats_in']['file_sha256'] == T.sha256_file(world['s_in'])
    assert f"PSGATE {s['result']['decision']['gate']['decision']}" in capsys.readouterr().out
    rows = AL._psgate_rows_from_csv(d / 'psgate.csv')
    assert len(rows) == 2 * 4 * (1 + 3 * 2)                     # 2 pairs x 4 matrices x (meanC + 3 eps x ps, psc)
    base = _base()
    s_in, mu_in, _ = _load(world['s_in'])
    s_ho, mu_ho, _ = _load(world['s_ho'])
    bi = T.TyingBuilder(base, stats=s_in, means=mu_in)
    bh = T.TyingBuilder(base, stats=s_ho, means=mu_ho)
    by = {(r['pair'], r['matrix'], r['construction'], float(r['eps'])): r for r in rows}
    for a, b in ((1, 2), (3, 4)):
        xi, xh = bi.pair_inputs(a, b, True), bh.pair_inputs(a, b, True)
        for m in T.MATRICES:
            Wa, Wb = xi['Pa'][m + '.weight'], xi['Pb'][m + '.weight']
            for c, eps in [('meanC', 1e-6)] + [(c, e) for e in AL.EPS_GRID for c in ('ps', 'psc')]:
                mu_i = (xi['mu_a'][m], xi['mu_b'][m]) if c == 'psc' else (None, None)
                mu_h = (xh['mu_a'][m], xh['mu_b'][m]) if c == 'psc' else (None, None)
                tie = T.build_tie(Wa, Wb, 2, c, xi['Ca'][m], xi['Cb'][m], *mu_i, eps=eps)
                J_in = T.pair_objective(Wa, Wb, tie, xi['Ca'][m], xi['Cb'][m], *mu_i)
                J_ho = T.pair_objective(Wa, Wb, tie, xh['Ca'][m], xh['Cb'][m], *mu_h)
                r = by[(f'{a}-{b}', m, c, eps)]
                assert math.isclose(r['J_in'], J_in, rel_tol=1e-12), (a, b, m, c, eps)
                assert math.isclose(r['J_ho'], J_ho, rel_tol=1e-12), (a, b, m, c, eps)
    # the decision in the summary is psgate_decision of those rows
    dec = AL.psgate_decision(rows, AL.EPS_GRID)
    assert dec['gate'] == s['result']['decision']['gate']
    # --resume recomputes nothing and gives the same decision
    rc, d2 = _cli(world, 'psgate', 'VOD-E952', 'gate', '--stats', str(world['s_in']), '--heldout', str(world['s_ho']),
                  '--rank', '2', '--resume')
    assert rc == 0 and len(P.read_csv(d / 'psgate.csv')) == len(rows)
    assert _summary(d2)['result']['decision']['gate'] == s['result']['decision']['gate']
    assert _summary(d2)['protocol_sha256'] == s['protocol_sha256']


def test_psgate_refuses_shared_frames_and_the_same_file(world):
    rc, d = _cli(world, 'psgate', 'VOD-E953', 'same', '--stats', str(world['s_in']), '--heldout', str(world['s_in']),
                 '--rank', '2')
    assert rc == 1 and 'share' in _summary(d)['result']['error']
    rc, dall = _stats_cli(world, 'VOD-E953', 'all', '--n-images', '-1')
    assert rc == 0
    rc, d = _cli(world, 'psgate', 'VOD-E953', 'overlap', '--stats', str(world['s_in']), '--heldout',
                 _summary(dall)['result']['file']['path'], '--rank', '2')
    assert rc == 1 and 'frame-disjoint' in _summary(d)['result']['error']
    with pytest.raises(SystemExit):
        _cli(world, 'psgate', 'VOD-E953', 'badgrid', '--stats', str(world['s_in']), '--heldout', str(world['s_ho']),
             '--eps-grid', '0,1e-4')
    assert not (world['exp'] / 'VOD-E953_badgrid').exists()


# --------------------------------------------------------------------------------------------------------------------
# the multiple-choice knapsack
# --------------------------------------------------------------------------------------------------------------------
def _brute(costs, gains, budget):
    best = None
    for pick in itertools.product(*[range(len(c)) for c in costs]):
        cost = sum(costs[j][o] for j, o in enumerate(pick))
        if cost <= budget:
            v = sum(gains[j][o] for j, o in enumerate(pick))
            best = v if best is None or v > best else best
    return best


def test_mckp_dp_is_optimal_against_brute_force_and_bounded_by_its_certificates():
    rng = np.random.default_rng(7)
    for trial in range(300):
        g = int(rng.choice([1, 3, 2048]))
        n = int(rng.integers(1, 5))
        costs, gains = [], []
        for _ in range(n):
            k = int(rng.integers(1, 6))
            c = [0] + sorted(int(v) * g for v in rng.integers(1, 9, size=k - 1))
            costs.append(c)
            gains.append([float(v) for v in rng.random(k) * (1 if trial % 3 else 10)])
        budget = int(rng.integers(0, 25)) * g + int(rng.integers(0, g))
        sol = AL.solve_mckp(costs, gains, budget)
        bf = _brute(costs, gains, budget)
        assert sol['exact'] and math.isclose(sol['value'], bf, rel_tol=1e-12, abs_tol=1e-12), trial
        assert sol['cost'] <= budget and sol['cost'] == sum(costs[j][o] for j, o in enumerate(sol['choice']))
        assert math.isclose(sol['value'], sum(gains[j][o] for j, o in enumerate(sol['choice'])), rel_tol=1e-12)
        cert = AL.greedy_and_bound(costs, gains, budget)
        assert cert['greedy'] <= sol['value'] + 1e-12 and sol['value'] <= cert['lp_bound'] + 1e-9, trial
        assert cert['greedy_cost'] <= budget
    # the docstring's worked example: (r1, r1) beats (untie, r0)
    sol = AL.solve_mckp([[0, 4, 6], [0, 4, 6]], [[0, 0.7, 1.0], [0, 0.4, 0.5]], 8)
    assert sol['choice'] == [1, 1] and math.isclose(sol['value'], 1.1)
    # a granularity that does not divide the costs rounds them up: feasible, flagged inexact
    sol = AL.solve_mckp([[0, 3, 5]], [[0, 1, 2]], 5, granularity=2)
    assert not sol['exact'] and sol['cost'] <= 5
    with pytest.raises(ValueError):
        AL.solve_mckp([[1, 2]], [[0, 1]], 0)                     # no option fits
    with pytest.raises(ValueError):
        AL.solve_mckp([[0, 2]], [[0, 1]], 10 ** 9, granularity=1, max_units=1000)


def _synthetic_specs(spec, d, hidden, kind, seed=0):
    """Spectrum records for every item of spec: 'geometric' (item-specific decay) or 'flat202' (exactly 202 equal
    singular values: zero residual at rank 101 and above)."""
    rng = np.random.default_rng(seed)
    shapes = T.matrix_shapes(d, hidden)
    recs = []
    for a, b in spec.pairs:
        for m in T.MATRICES:
            o, i = shapes[m]
            k = min(o, i)
            if kind == 'geometric':
                s2 = np.exp(-np.arange(k) * rng.uniform(0.002, 0.05)) * rng.uniform(0.5, 2.0)
            else:
                s2 = np.where(np.arange(k) < 202, 1.0, 0.0) * rng.uniform(0.5, 2.0)
            recs.append(dict(pair=f'{a}-{b}', matrix=m, out=o, inp=i, sigma2=s2, N=float(s2.sum()) * 3))
    return recs


def test_vitl_constants_budget_caps_and_uniform_r101_is_reproduced():
    from research_reset.vodepth import prune as PR
    d, hidden = 1024, 4096
    shapes = T.matrix_shapes(d, hidden)
    assert {m: T.break_even_rank(*shapes[m]) for m in T.MATRICES} == dict(qkv=384, proj=256, fc1=409, fc2=409)
    spec = AL.layout_spec('F9', 24)
    assert len(spec.pairs) == 9
    assert AL.uniform_budget(spec, d, hidden, 101) == 29_786_112 == sum(T.spec_lora_params(
        AL._with_rank(spec, 101), d, hidden).values())
    assert T.spec_trunk_params(AL._with_rank(spec, 101), d, hidden) == 220_908_544
    assert AL.TRUNK_CAP == PR.TOTAL_CAP - PR.NON_TRUNK == 221_021_839
    # exactly-low-rank items: zero residual needs rank 101 everywhere, the budget allows exactly that -> uniform r101
    res = AL.waterfill_solve(_synthetic_specs(spec, d, hidden, 'flat202'), spec, d, hidden, 1370, 14)
    assert res['granularity'] == 2048 and res['capacity_units'] == 14_544 and res['exact']
    assert all(r['choice'] == 101 for r in res['rows'])
    assert res['dp']['cost'] == res['budget'] == 29_786_112 and res['planned_trunk'] == 220_908_544
    assert res['objective']['optimum'] == pytest.approx(0.0, abs=1e-12)
    assert res['objective']['uniform'] == pytest.approx(0.0, abs=1e-12)
    # generic spectra: never worse than uniform, budget and caps respected, the map is heal's
    res = AL.waterfill_solve(_synthetic_specs(spec, d, hidden, 'geometric', 1), spec, d, hidden, 1370, 14)
    assert res['dp']['cost'] <= 29_786_112 and res['planned_trunk'] <= AL.TRUNK_CAP
    assert res['objective']['optimum'] <= res['objective']['uniform'] + 1e-12
    assert res['certificates']['greedy'] <= res['dp']['value'] + 1e-12 <= res['certificates']['lp_bound'] + 1e-9
    for r in res['rows']:
        assert r['choice'] == T.UNTIE or 0 <= r['choice'] <= r['r_star']
    default, canon = T.parse_rank_map(res['rank_map'])
    mspec = AL.layout_spec('F9', 24, 101, rank_map=canon)
    T.check_rank_map_caps(mspec, d, hidden)
    assert T.spec_trunk_params(mspec, d, hidden) == res['planned_trunk']
    # budget 'cap' = the whole slack under the trunk cap
    res = AL.waterfill_solve(_synthetic_specs(spec, d, hidden, 'geometric', 1), spec, d, hidden, 1370, 14, 'cap')
    assert res['budget'] == AL.TRUNK_CAP - res['trunk_rank0'] and res['planned_trunk'] <= AL.TRUNK_CAP
    assert res['budget'] // 2048 == (29_786_112 + 113_295) // 2048


def test_waterfill_rate_weights_move_the_allocation():
    spec = AL.layout_spec('F9', DEPTH)
    recs = _synthetic_specs(spec, DIM, 4 * DIM, 'geometric', 2)
    items = [(r['pair'], r['matrix']) for r in recs]
    w = {it: 1.0 for it in items}
    w[items[0]] = 0.0
    res = AL.waterfill_solve(recs, spec, DIM, 4 * DIM, 17, 14, 'uniform', 4, None, w)
    assert res['rows'][0]['choice'] == 0                        # no value: nothing spent on it
    w[items[0]] = 1e6
    res = AL.waterfill_solve(recs, spec, DIM, 4 * DIM, 17, 14, 'uniform', 4, None, w)
    assert res['rows'][0]['rho'] == 0.0 or res['rows'][0]['choice'] == T.UNTIE
    with pytest.raises(ValueError):
        AL.waterfill_solve(recs, spec, DIM, 4 * DIM, 17, 14, 'uniform', 99)        # above r* of the tiny matrices


def test_waterfill_cli_writes_a_heal_rank_map_within_budget_and_reuses_spectra(world):
    rc, d = _cli(world, 'waterfill', 'VOD-E954', 'wf_ps', '--stats', str(world['s_in']), '--metric', 'ps',
                 '--uniform-rank', '3')
    assert rc == 0, _summary(d)['result']
    s = _summary(d)
    r = s['result']
    base = _base()
    hidden = int(base.blocks[0].mlp.fc1.out_features)
    spec = AL.layout_spec('F9', DEPTH)
    assert r['budget'] == AL.uniform_budget(spec, DIM, hidden, 3) and r['dp']['cost'] <= r['budget']
    assert r['objective']['optimum'] <= r['objective']['uniform'] + 1e-12
    default, canon, sha = T.load_rank_map(d / 'rank_map.json')
    assert default == 3 and sha == r['rank_map_sha256'] and len(canon) == 8
    hspec = H.make_spec('F9', DEPTH, 3, 'aligned+split', None, None, whiten=True, tie_metric='ps', ps_eps=1e-4,
                        rank_map=canon)
    T.check_rank_map_caps(hspec, DIM, hidden)
    planned = T.spec_trunk_params(hspec, DIM, hidden, int(base.pos_embed.shape[1]), 14)
    assert planned == r['planned_trunk'] == r['trunk_rank0'] + r['dp']['cost']
    s_in, mu_in, _ = _load(world['s_in'])
    built = T.TyingBuilder(base, stats=s_in, means=mu_in).build(hspec)
    assert built.unique_params() == planned                     # the accounting is the built trunk's
    # the spectra in the file are this metric's: rho at the uniform rank matches an independent spectrum
    head, recs = AL.load_spectra(d / 'spectra.json')
    b = T.TyingBuilder(base)
    Pa, Pb = b.params(1, 2, True)
    Ca, Cb, _, _ = AL.pair_moments(b, AL.load_moments(world['s_in']), 1, 2)
    ind = AL.item_spectrum(Pa['fc1.weight'], Pb['fc1.weight'], Ca['fc1'], Cb['fc1'], 'ps', 1e-4)
    rec = next(x for x in recs if x['pair'] == '1-2' and x['matrix'] == 'fc1')
    assert np.allclose(rec['sigma2'], ind['sigma2'], rtol=1e-12, atol=0)
    rows = {(x['pair'], x['matrix']): x for x in P.read_csv(d / 'waterfill.csv')}
    assert math.isclose(float(rows[('1-2', 'fc1')]['rho_uniform']), AL.rho_at(ind, 3), rel_tol=1e-12)
    # reuse: same allocation from --spectra without the statistics; metric mismatch refused
    rc, d2 = _cli(world, 'waterfill', 'VOD-E954', 'wf_ps_reuse', '--spectra', str(d / 'spectra.json'), '--metric',
                  'ps', '--uniform-rank', '3')
    assert rc == 0 and _summary(d2)['result']['rank_map_digest'] == r['rank_map_digest']
    rc, d3 = _cli(world, 'waterfill', 'VOD-E954', 'wf_bad', '--spectra', str(d / 'spectra.json'), '--metric',
                  'meanC', '--uniform-rank', '3')
    assert rc == 1 and 'metric' in _summary(d3)['result']['error']
    # meanC, budget 'cap' under a tight trunk cap
    cap = r['trunk_rank0'] + r['budget'] // 2
    rc, d4 = _cli(world, 'waterfill', 'VOD-E954', 'wf_meanc_cap', '--stats', str(world['s_in']), '--uniform-rank',
                  '3', '--budget', 'cap', '--trunk-cap', str(cap))
    assert rc == 0, _summary(d4)['result']
    r4 = _summary(d4)['result']
    assert r4['planned_trunk'] <= cap and r4['budget'] == cap - r4['trunk_rank0']
    assert not r4['uniform']['feasible']
    with pytest.raises(SystemExit):
        _cli(world, 'waterfill', 'VOD-E954', 'both', '--stats', str(world['s_in']), '--spectra',
             str(d / 'spectra.json'))


# --------------------------------------------------------------------------------------------------------------------
# rates
# --------------------------------------------------------------------------------------------------------------------
def test_rates_table_arithmetic():
    configs = [dict(config='A', pair='1-2', matrix='qkv', rank=2, rho=0.02),
               dict(config='A1', pair='1-2', matrix='qkv', rank=1, rho=0.04),
               dict(config='A3', pair='1-2', matrix='qkv', rank=3, rho=0.01),
               dict(config='B', pair='3-4', matrix='fc2', rank=2, rho=0.5),
               dict(config='C', pair='3-4', matrix='qkv', rank=2, rho=0.1)]

    def rows(cfg, rel, cos, n=2):
        return [dict(config=cfg, image=f'i{j}', rel1=rel, rel2=rel, rel3=rel, rel4=rel,
                     rel_mean=rel + 0.001 * (2 * j - 1), cos1=cos, cos2=cos, cos3=cos, cos4=cos) for j in range(n)]

    data = (rows('A', 0.012, 0.9) + rows('A1', 0.024, 0.8) + rows('A3', 0.006, 0.95) + rows('B', 0.1, 0.5)
            + rows('C', 0.1, 0.5, n=1))
    tab = AL.rates_table(data, configs, 2, 'rel_mean', 2)
    a = next(r for r in tab['table'] if r['config'] == 'A')
    assert math.isclose(a['rel_mean'], 0.012) and math.isclose(a['rate'], 0.6)          # the docstring example
    assert math.isclose(a['nsr1'], (1 - 0.81) / 0.81) and math.isclose(a['nsr_sum'], 4 * (1 - 0.81) / 0.81)
    assert tab['rates'] == {'1-2': {'qkv': pytest.approx(0.6)}, '3-4': {'fc2': pytest.approx(0.2), 'qkv': None}}
    assert not tab['complete']                                   # config C misses an image
    (lin,) = tab['linearity']
    assert lin['ranks'] == [1, 2, 3] and math.isclose(lin['slope'], 1.0, rel_tol=1e-9) and lin['in_band']
    tab = AL.rates_table(data, configs, 2, 'nsr_sum', 2)
    b = next(r for r in tab['table'] if r['config'] == 'B')
    assert math.isclose(b['rate'], 4 * 3.0 / 0.5)
    assert AL.loglog_slope([0.01, 0.1], [1e-4, 1e-2]) == pytest.approx(2.0)
    assert AL.loglog_slope([0.1], [1.0]) is None and AL.nsr(0.0) is None


def test_rates_cli_single_matrix_trunk_equals_f9_with_everything_else_untied_and_resumes(world):
    extra = ['--stats', str(world['s_in']), '--manifest', str(world['man']), '--device', 'cpu', '--tokens', '20',
             '--rank', '2', '--items', '1-2:qkv,3-4:fc2', '--linearity', '1-2:qkv', '--linearity-ranks', '1,3',
             '--n-images', '4', '--metric', 'ps']
    rc, d = _cli(world, 'rates', 'VOD-E955', 'rates', *extra)
    assert rc == 0, _summary(d)['result']
    s = _summary(d)
    per = P.read_csv(d / 'per_image.csv')
    assert len(per) == 4 * 4                                     # (qkv r2, r1, r3; fc2 r2) x 4 images
    obj = json.loads((d / 'rates.json').read_text())
    assert obj['format'] == AL.RATES_FORMAT and obj['protocol_sha256'] == s['protocol_sha256'] and obj['complete']
    assert set(obj['rates']) == {'1-2', '3-4'} and set(obj['rates']['1-2']) == {'qkv'}
    assert len(obj['linearity']) == 1 and obj['linearity'][0]['ranks'] == [1, 2, 3]
    # frames: the 4 train frames heal's selection gives with salt vod1-fid120
    sel = H.select_stats_frames(_train_frames(world['man']), 4, 'vod1-fid120')
    assert [r['id'] for r in P.read_csv(d / 'frames.csv')] == [f.id for f in sel]
    # independent: F9 with only (1-2, qkv) tied at rank 2 (ps) and every other (pair, matrix) untied
    base = _base()
    s_in, mu_in, _ = _load(world['s_in'])
    b = T.TyingBuilder(base, stats=s_in, means=mu_in)
    rm = {(1, 2): {'qkv': 2, 'proj': 'untie', 'fc1': 'untie', 'fc2': 'untie'},
          (3, 4): {m: 'untie' for m in T.MATRICES}}
    f9 = T.variant('F9', DEPTH, rank=2, mode='i3split', whiten=True, tie_metric='ps', rank_map=rm)
    tr, L = b.build(f9), b.build(T.variant('L', DEPTH))
    cfg = AL.rates_spec(DEPTH, (1, 2), 'qkv', 2, 'ps').label
    rows = {r['image']: r for r in per if r['config'] == cfg}
    with torch.no_grad():
        for f in sel:
            x = H.stats_input(f, 20)
            states = P.reference_pass(L, x)
            refs = [P.norm_tap(states[t], 'ln', L.norm) for t in L.taps]
            taps = T.run_apps(tr, tr.embed(x), 0)
            got = P.compare([P.norm_tap(t, 'ln', L.norm) for t in taps], refs)
            assert np.isclose(float(rows[f.id]['rel_mean']), got['rel_mean'], rtol=1e-3, atol=1e-9)
            assert got['rel_mean'] > 0
    # rho and the rate: rho from the item's ps spectrum, rate = mean rel_mean / rho
    Pa, Pb = b.params(1, 2, True)
    Ca, Cb, _, _ = AL.pair_moments(b, AL.load_moments(world['s_in']), 1, 2)
    rho = AL.rho_at(AL.item_spectrum(Pa['qkv.weight'], Pb['qkv.weight'], Ca['qkv'], Cb['qkv'], 'ps', 1e-4), 2)
    mean_rel = float(np.mean([float(r['rel_mean']) for r in rows.values()]))
    assert math.isclose(obj['rates']['1-2']['qkv'], mean_rel / rho, rel_tol=1e-9)
    # resume: nothing recomputed, same rates
    rc, d2 = _cli(world, 'rates', 'VOD-E955', 'rates', *extra, '--resume')
    assert rc == 0 and len(P.read_csv(d / 'per_image.csv')) == 16
    assert json.loads((d / 'rates.json').read_text())['rates'] == obj['rates']
    # a waterfill with these (partial-item) rates is refused: every item needs a rate
    rc, d3 = _cli(world, 'waterfill', 'VOD-E955', 'wf_rates', '--stats', str(world['s_in']), '--metric', 'ps',
                  '--uniform-rank', '3', '--rates', str(d / 'rates.json'))
    assert rc == 1 and 'no finite rate' in _summary(d3)['result']['error']


# --------------------------------------------------------------------------------------------------------------------
# review fixes (track C review)
# --------------------------------------------------------------------------------------------------------------------
def test_resume_refuses_other_inputs_at_the_same_paths(world):
    """Review fix: config.json pins only the PATHS. A statistics file replaced at the same path used to resume
    silently: psgate kept the old rows (old decision) under the protocol_sha256 of the new file, equal to a fresh
    run's hash with a different statistic. Now the first invocation records its input identities (inputs.json) and
    such a resume is refused (status resume_refused, summary.refused<t>.json), the earlier records untouched."""
    import shutil
    tmp = world['tmp']
    rc, d_b = _stats_cli(world, 'VOD-E956', 'ho_b', '--n-images', '4', '--salt', 'vod1-other', '--exclude-stats',
                         str(world['s_in']))
    assert rc == 0, _summary(d_b)['result']
    s_b = Path(_summary(d_b)['result']['file']['path'])
    assert T.sha256_file(s_b) != T.sha256_file(world['s_ho'])
    ho = tmp / 'heldout_same_path.pt'
    shutil.copy(world['s_ho'], ho)
    args = ['--stats', str(world['s_in']), '--heldout', str(ho), '--rank', '2', '--pairs', '1-2']
    rc, d = _cli(world, 'psgate', 'VOD-E956', 'gate', *args)
    assert rc == 0, _summary(d)['result']
    before = {p: (d / p).read_bytes() for p in ('summary.json', 'psgate.csv')}
    # the same inputs resume as before (nothing recomputed)
    rc, _ = _cli(world, 'psgate', 'VOD-E956', 'gate', *args, '--resume')
    assert rc == 0 and (d / 'psgate.csv').read_bytes() == before['psgate.csv']
    before['summary.json'] = (d / 'summary.json').read_bytes()
    shutil.copy(s_b, ho)                                         # other frames, same path
    rc, _ = _cli(world, 'psgate', 'VOD-E956', 'gate', *args, '--resume')
    assert rc == 1
    refused = sorted(d.glob('summary.refused*.json'))
    assert len(refused) == 1
    s = json.loads(refused[0].read_text())
    assert s['status'] == 'resume_refused' and 'stats_ho' in s['result']['error']
    assert all((d / p).read_bytes() == b for p, b in before.items())         # earlier records untouched
    rec = json.loads((d / AL.INPUTS_FILE).read_text())['inputs']             # what the first invocation recorded
    assert rec['stats_ho']['file_sha256'] == T.sha256_file(world['s_ho'])
    # a run stopped before its first row has nothing to mix: a resume on other inputs re-records them and proceeds
    shutil.copy(world['s_ho'], ho)
    rc, d0 = _cli(world, 'psgate', 'VOD-E956', 'gate0', *args, '--max-minutes', '1e-9')
    assert rc == 0 and _summary(d0)['status'] == 'partial' and not P.read_csv(d0 / 'psgate.csv')
    shutil.copy(s_b, ho)
    rc, _ = _cli(world, 'psgate', 'VOD-E956', 'gate0', *args, '--max-minutes', '1e-9', '--resume')
    assert rc == 0
    assert json.loads((d0 / AL.INPUTS_FILE).read_text())['inputs']['stats_ho']['file_sha256'] == T.sha256_file(s_b)
    # rates: the construction statistics replaced at the same path
    st = tmp / 'stats_same_path.pt'
    shutil.copy(world['s_in'], st)
    extra = ['--stats', str(st), '--manifest', str(world['man']), '--device', 'cpu', '--tokens', '20', '--rank', '2',
             '--items', '1-2:qkv', '--n-images', '2', '--metric', 'ps']
    rc, d = _cli(world, 'rates', 'VOD-E956', 'rates', *extra)
    assert rc == 0, _summary(d)['result']
    per = (d / 'per_image.csv').read_bytes()
    shutil.copy(world['s_ho'], st)
    rc, _ = _cli(world, 'rates', 'VOD-E956', 'rates', *extra, '--resume')
    assert rc == 1 and (d / 'per_image.csv').read_bytes() == per
    s = json.loads(sorted(d.glob('summary.refused*.json'))[0].read_text())
    assert s['status'] == 'resume_refused' and 'stats' in s['result']['error']
    assert _summary(d)['status'] == 'complete'


def test_waterfill_f8_heal_options_name_the_untied_pair_and_f8_untie_is_refused_elsewhere(world):
    """Review fix: result.heal_options (the exact heal flags) omitted --f8-untie, so for F8 with a non-default untied
    pair heal built another layout and refused the map; --ps-eps was printed rounded (':g'). --f8-untie with any other
    layout was silently ignored, yet entered the protocol hash: now refused before any record."""
    eps = 0.00012345678
    rc, d = _cli(world, 'waterfill', 'VOD-E957', 'wf_f8', '--stats', str(world['s_in']), '--metric', 'ps',
                 '--ps-eps', repr(eps), '--uniform-rank', '3', '--layout', 'F8', '--f8-untie', '1-2')
    assert rc == 0, _summary(d)['result']
    opts = _summary(d)['result']['heal_options'].split()
    assert opts[opts.index('--layout') + 1] == 'F8' and opts[opts.index('--f8-untie') + 1] == '1-2'
    assert float(opts[opts.index('--ps-eps') + 1]) == eps
    default, canon, _ = T.load_rank_map(d / 'rank_map.json')
    assert {p for p, _, _ in canon} == {(3, 4)}
    H.make_spec('F8', DEPTH, default, 'aligned+split', None, (1, 2), whiten=True, tie_metric='ps', ps_eps=eps,
                rank_map=canon)
    with pytest.raises(ValueError):                              # what the old flags made heal build (untie 3-4)
        H.make_spec('F8', DEPTH, default, 'aligned+split', None, None, whiten=True, tie_metric='ps', ps_eps=eps,
                    rank_map=canon)
    for cmd, name, extra in (
            ('psgate', 'pg_f9', ['--stats', str(world['s_in']), '--heldout', str(world['s_ho']), '--rank', '2']),
            ('waterfill', 'wf_f9', ['--stats', str(world['s_in']), '--uniform-rank', '3']),
            ('stats', 'st_all', ['--manifest', str(world['man']), '--device', 'cpu', '--tokens', '20', '--n-images',
                                 '2', '--out-dir', str(world['tmp'] / 'stats' / 'st_all')])):
        with pytest.raises(SystemExit):
            _cli(world, cmd, 'VOD-E957', name, *extra, '--f8-untie', '1-2')
        assert not (world['exp'] / f'VOD-E957_{name}').exists()


def test_psgate_gate_is_inclusive_at_the_threshold_and_the_dp_keeps_the_cheapest_tie():
    """Review: the decision-rule test reached the 0.05 boundary only through rounding (h = 0.050000000000000044), so
    '>' passed it too; pin '>=' with an exactly representable threshold. And the DP's documented tie rule (equal
    value -> the cheaper option) was not pinned: spending parameters for no gain must not happen."""
    rows = [dict(pair='1-2', matrix='qkv', construction='meanC', eps=1e-6, J_in=1.0, J_ho=1.0),
            dict(pair='1-2', matrix='qkv', construction='ps', eps=1e-4, J_in=0.5, J_ho=0.75)]
    assert AL.psgate_decision(rows, (1e-4,), gate_h=0.25)['gate']['decision'] == 'PASS'
    assert AL.psgate_decision(rows, (1e-4,), gate_h=0.2500001)['gate']['decision'] == 'FAIL'
    sol = AL.solve_mckp([[0, 2, 4], [0, 3]], [[0.0, 1.0, 1.0], [0.0, 0.0]], 10)
    assert sol['choice'] == [1, 0] and sol['cost'] == 2 and sol['value'] == 1.0


# --- VOD-E023 (Amendment 23): TB0r = the waterfill re-solved at the bytes block 0's width pruning frees -----------
def _campaign_file(*parts) -> Path:
    """A campaign record under this checkout, else under the repository that provides depthModelMax (a staging copy
    of research_reset runs against the live records, read-only)."""
    rel = Path('DepthModelMax_Research', 'campaigns', 'v5_macos_20261216', 'experiments', *parts)
    roots = [ROOT]
    try:
        import depthModelMax
        roots += [Path(x).resolve().parent for x in depthModelMax.__path__]
    except Exception:  # noqa: BLE001
        pass
    return next((r / rel for r in roots if (r / rel).is_file()), ROOT / rel)


E020_SPECTRA = _campaign_file('VOD-E020_wf_ps', 'spectra.json')
E020_DIGEST = 'a7b4c1693e543ab8f80ad2bd83a57e2a6fab19f4b4c282066b9f5e36d2cf1c84'
TB0R_DIGEST = 'ba4fd8da0e40a2512d6c7a33b5a11dc103866e4d5555202ec6ad523912bf935d'
TB0R_BUDGET, TB0_CREDIT = 37_129_728, 3_584 * 2_049


def test_width_credit_enters_only_the_cap_check_and_budget_cap():
    """--width-credit C: the cap check reads planned - C <= cap and budget 'cap' = cap + C - trunk0; the DP, the map and
    planned_trunk (the tied spec alone) are those of the same budget without a cap; C = 0 leaves the result unchanged
    (no new keys)."""
    d, hidden = 1024, 4096
    spec = AL.layout_spec('F9', 24)
    recs = _synthetic_specs(spec, d, hidden, 'geometric', 1)
    assert AL.TB0_WIDTH_CREDIT == TB0_CREDIT == 7_343_616
    base = AL.waterfill_solve(recs, spec, d, hidden, 1370, 14)
    assert 'width_credit' not in base and 'planned_trunk_net' not in base
    strip = lambda r: {k: ({kk: vv for kk, vv in v.items() if kk != 'seconds'} if k == 'dp' else v)  # noqa: E731
                       for k, v in r.items()}
    assert strip(AL.waterfill_solve(recs, spec, d, hidden, 1370, 14, width_credit=0)) == strip(base)
    with pytest.raises(ValueError, match='exceeds --trunk-cap'):    # TB0r's budget: 228,250,624 > the cap
        AL.waterfill_solve(recs, spec, d, hidden, 1370, 14, str(TB0R_BUDGET))
    free = AL.waterfill_solve(recs, spec, d, hidden, 1370, 14, str(TB0R_BUDGET), trunk_cap=None)
    got = AL.waterfill_solve(recs, spec, d, hidden, 1370, 14, str(TB0R_BUDGET), width_credit=TB0_CREDIT)
    assert got['rank_map'] == free['rank_map'] and got['planned_trunk'] == free['planned_trunk']
    assert got['width_credit'] == TB0_CREDIT and got['planned_trunk_net'] == got['planned_trunk'] - TB0_CREDIT
    assert got['planned_trunk_net'] <= AL.TRUNK_CAP < got['planned_trunk']
    cap = AL.waterfill_solve(recs, spec, d, hidden, 1370, 14, 'cap', width_credit=TB0_CREDIT)
    assert cap['budget'] == AL.TRUNK_CAP + TB0_CREDIT - cap['trunk_rank0']
    assert cap['planned_trunk'] - TB0_CREDIT <= AL.TRUNK_CAP
    with pytest.raises(ValueError, match='width credit'):
        AL.waterfill_solve(recs, spec, d, hidden, 1370, 14, width_credit=-1)


@pytest.mark.skipif(not E020_SPECTRA.is_file(), reason='VOD-E020_wf_ps spectra.json not present')
def test_e020_map_and_the_tb0r_map_are_reproduced_from_the_e020_spectra():
    """Real numbers (read-only E020 file): the uniform budget reproduces the E020 wf_ps map bit-identically (entry
    digest a7b4c169...); budget 37,129,728 with credit 7,343,616 gives the TB0r map of the ALG-2 synthesis: Phi_in
    0.448405, DP cost 37,128,192, tied trunk 228,250,624, deployed (block 0 at keep 512) 220,907,008."""
    head, recs = AL.load_spectra(E020_SPECTRA)
    assert head['metric'] == 'ps' and float(head['eps']) == 1e-4
    g = head['geometry']
    spec = AL.layout_spec('F9', g['depth'], metric='ps', ps_eps=1e-4)

    def digest(res):
        _, canon = T.parse_rank_map(res['rank_map'])
        return T.rank_map_digest(canon)
    e020 = AL.waterfill_solve(recs, spec, g['d'], g['hidden'], g['n_pos'], g['patch'])
    assert digest(e020) == E020_DIGEST and e020['budget'] == 29_786_112 and e020['planned_trunk'] <= 220_908_544
    res = AL.waterfill_solve(recs, spec, g['d'], g['hidden'], g['n_pos'], g['patch'], str(TB0R_BUDGET),
                             width_credit=TB0_CREDIT)
    assert digest(res) == TB0R_DIGEST and res['exact'] and res['granularity'] == 2048
    assert res['dp']['cost'] == 37_128_192 and res['planned_trunk'] == 228_250_624
    assert res['planned_trunk_net'] == 220_907_008 == res['planned_trunk'] - TB0_CREDIT
    assert res['objective']['optimum'] == pytest.approx(0.44840482494215417, rel=1e-12)
    pairs = res['rank_map']['pairs']
    assert [pairs[p]['fc2'] for p in sorted(pairs, key=lambda s: int(s.split('-')[0]))] == \
        [19, 8, 32, 77, 80, 124, 177, 167, 148]
    assert [p for p in pairs if pairs[p]['proj'] == T.UNTIE] == ['11-12', '13-14', '15-16', '17-18']
    assert pairs['1-2'] == dict(qkv=17, proj=0, fc1=5, fc2=19) and pairs['17-18']['qkv'] == 194
    mspec = AL.layout_spec('F9', 24, 101, rank_map=T.parse_rank_map(res['rank_map'])[1])
    assert T.spec_trunk_params(mspec, g['d'], g['hidden']) == 228_250_624


def test_width_credit_resume_compatibility(tmp_path):
    """A waterfill run recorded before --width-credit resumes at the default (0); another credit is refused."""
    ns = AL.build_parser().parse_args(['waterfill', '--exp-id', 'VOD-E999', '--spectra', 'x.json'])
    assert ns.width_credit == 0 == AL.NEW_OPTION_DEFAULTS['width_credit']
    cfg = json.loads(json.dumps(vars(ns), default=P._jsonable))
    (tmp_path / 'config.json').write_text(json.dumps({k: v for k, v in cfg.items() if k != 'width_credit'}))
    AL._check_resume_config(tmp_path, vars(ns))
    ns.width_credit = TB0_CREDIT
    with pytest.raises(SystemExit, match='width_credit'):
        AL._check_resume_config(tmp_path, vars(ns))


def test_width_credit_enters_the_protocol_only_when_it_acts():
    """E23 review: the waterfill protocol (and so its sha256) carries width_credit only when it is non-zero, so the
    E020 protocol (no credit) is unchanged; the TB0r run records its credit."""
    ns = AL.build_parser().parse_args(['waterfill', '--exp-id', 'VOD-E999', '--spectra', 'x.json'])
    base = AL.make_protocol(ns, {}, None)
    assert 'width_credit' not in base
    ns.width_credit = TB0_CREDIT
    got = AL.make_protocol(ns, {}, None)
    assert got.pop('width_credit') == TB0_CREDIT and got == base


# --------------------------------------------------------------------------------------------------------------------
# VOD-E024: composed pair-MLP groups, shifted MCKP, --iso-phi, alloc composed
# --------------------------------------------------------------------------------------------------------------------
HID = 4 * DIM


def test_composed_option_costs_are_tyings_accounting_and_the_synthesis_formula():
    """Lambda-cost of a composed option = cost_fc1 + cost_fc2 - 8,398,848 (ALG-2 synthesis #2) = the change of
    tying.spec_trunk_params when the pair's rank-0 MLP is replaced by the composed one, over the whole E024 grid."""
    d, m = 1024, 4096
    assert AL.mlp_rank0_params(d, m) == 8_398_848

    def c1(k, r):
        return 2 * (k * d + k) if r == T.UNTIE else k * d + 2 * k + 2 * r * (k + d)

    def c2(k, r):
        return 2 * (d * k + d) if r == T.UNTIE else d * k + 2 * d + 2 * r * (d + k)
    spec = AL.layout_spec('F9', 24, 0, metric='ps')
    t0 = T.spec_trunk_params(spec, d, m)
    for k in AL.COMPOSED_KAPPAS:
        for r1 in AL.COMPOSED_R1:
            for r2 in AL.COMPOSED_R2:
                c = AL.composed_cost(d, m, k, r1, r2)
                assert c == c1(k, r1) + c2(k, r2) - 8_398_848
                if k in (4096, 2048) and r1 in (0, 101, T.UNTIE):
                    plan = {(17, 18): dict(kappa=k, r1=r1, fc2=r2)}
                    assert T.spec_trunk_params(AL._with_rank(spec, 0, (), T.normalise_mlp_plan(plan)), d, m) - t0 == c
    assert AL.composed_cost(d, m, 4096, 0, 0) == 0 and AL.composed_cost(d, m, 1536, 0, 0) < 0


def _brute_signed(costs, gains, budget):
    best = None
    for pick in itertools.product(*[range(len(c)) for c in costs]):
        if sum(costs[j][o] for j, o in enumerate(pick)) <= budget:
            v = sum(gains[j][o] for j, o in enumerate(pick))
            best = v if best is None or v > best else best
    return best


def test_shifted_mckp_with_negative_costs_equals_brute_force():
    rng = np.random.default_rng(24)
    for trial in range(300):
        g = int(rng.choice([1, 2, 1024]))
        n = int(rng.integers(1, 5))
        costs, gains = [], []
        for _ in range(n):
            k = int(rng.integers(1, 6))
            costs.append([int(v) * g for v in rng.integers(-8, 9, size=k)])
            gains.append([float(v) for v in rng.random(k)])
        budget = int(rng.integers(-15, 25)) * g + int(rng.integers(0, g))
        bf = _brute_signed(costs, gains, budget)
        if bf is None:
            with pytest.raises(ValueError, match='no feasible'):
                AL.shifted_mckp(costs, gains, budget)
            continue
        sol = AL.shifted_mckp(costs, gains, budget)
        assert sol['exact'] and math.isclose(sol['value'], bf, rel_tol=1e-12, abs_tol=1e-12), trial
        assert sol['cost'] == sum(costs[j][o] for j, o in enumerate(sol['choice'])) <= budget
        assert sol['shift'] == sum(min(c) for c in costs)
        assert sol['certificates']['greedy'] <= sol['value'] + 1e-12 <= sol['certificates']['lp_bound'] + 1e-9
        if all(min(c) >= 0 for c in costs) and min(min(c) for c in costs) == 0:
            plain = AL.solve_mckp(costs, gains, budget)
            assert plain['choice'] == sol['choice'] and plain['value'] == sol['value']


def _tiny_groups(pairs, kappas=(HID, 192, 128), r1s=(0, 3, T.UNTIE), r2s=(0, 3, T.UNTIE), seed=0):
    """Synthetic composed groups on the tiny geometry: exact costs, rho decreasing in kappa and rank."""
    rng = np.random.default_rng(seed)
    out = []
    for p in pairs:
        scale = float(rng.uniform(0.5, 2.0))
        opts = []
        for k in kappas:
            for r1 in r1s:
                for r2 in r2s:
                    e1 = 0.0 if r1 == T.UNTIE else 0.3 / (1 + r1)
                    e2 = (0.05 if r2 == T.UNTIE else 0.4 / (1 + r2)) + 0.5 * (1 - k / HID)
                    opts.append(dict(choice=dict(kappa=k, r1=r1, fc2=r2), cost=AL.composed_cost(DIM, HID, k, r1, r2),
                                     rho=scale * (e1 + e2), rho_in=scale * (e1 + e2), rho_ho=scale * (e1 + e2)))
        out.append(dict(pair=p, options=opts, eps=0.1, damp=0.01))
    return out


def test_waterfill_groups_account_build_and_beat_the_rank_items_they_replace(world):
    """Groups replace fc1 / fc2 of their pairs; planned trunk = rank-0 trunk + summed (signed) option costs = the
    built composed trunk's unique_params; budget, objective and certificates are consistent; groups=None is the
    unchanged waterfill_solve; refusals."""
    base = _base()
    spec = AL.layout_spec('F9', DEPTH, metric='ps')
    recs = _synthetic_specs(spec, DIM, HID, 'geometric', 3)
    groups = _tiny_groups(['1-2'])
    budget = AL.uniform_budget(spec, DIM, HID, 3)
    res = AL.waterfill_solve(recs, spec, DIM, HID, 17, 14, str(budget), 3, None, groups=groups)
    assert res['items'] == 6 and res['groups'] == 1 and res['dp']['cost'] <= budget and res['exact']
    assert res['planned_trunk'] == res['trunk_rank0'] + res['dp']['cost']
    picked = res['group_rows'][0]
    assert picked['cost'] == AL.composed_cost(DIM, HID, picked['kappa'], picked['r1'], picked['fc2'])
    assert res['objective']['optimum'] == pytest.approx(sum(r['rho'] for r in res['rows']) + picked['rho'], rel=1e-12)
    assert res['certificates']['greedy'] <= res['dp']['value'] + 1e-12 <= res['certificates']['lp_bound'] + 1e-9
    assert set(res['rank_map']['pairs']['1-2']) == {'qkv', 'proj'} and len(res['rank_map']['pairs']['3-4']) == 4
    plan = T.parse_mlp_plan(res['mlp_plan'])
    assert [e.pair for e in plan] == [(1, 2)] and plan[0].kappa == picked['kappa']
    mspec = AL._with_rank(spec, 3, T.parse_rank_map(res['rank_map'])[1], plan)
    assert mspec.label == res['label'] and '|mp' in res['label']
    s_in, mu_in, _ = _load(world['s_in'])
    built = T.TyingBuilder(base, stats=s_in, means=mu_in).build(mspec)
    assert built.unique_params() == res['planned_trunk'] == T.spec_trunk_params(mspec, DIM, HID, 17, 14)
    # a generous budget buys every untie / kappa = m (cheapest error), a tight one prunes width (negative costs)
    lo = AL.waterfill_solve(recs, spec, DIM, HID, 17, 14, '0', 3, None, groups=groups)
    assert lo['group_rows'][0]['kappa'] < HID and lo['dp']['cost'] <= 0 and lo['shift'] < 0
    # uniform budget = the uniform point (kappa m, r1 = r2 = uniform rank) is feasible and never beats the DP
    un = AL.waterfill_solve(recs, spec, DIM, HID, 17, 14, 'uniform', 3, None, groups=groups)
    assert un['uniform']['feasible'] and un['objective']['optimum'] <= un['objective']['uniform'] + 1e-12
    with pytest.raises(ValueError, match='kappa 256, r1 4'):
        AL.waterfill_solve(recs, spec, DIM, HID, 17, 14, 'uniform', 4, None, groups=groups)
    with pytest.raises(ValueError, match='not defined for composed'):
        AL.waterfill_solve(recs, spec, DIM, HID, 17, 14, str(budget), 3, None, {}, groups=groups)
    with pytest.raises(ValueError, match='not a tied pair'):
        AL.waterfill_solve(recs, spec, DIM, HID, 17, 14, str(budget), 3, None, groups=_tiny_groups(['2-3']))
    with pytest.raises(ValueError, match='no feasible'):
        AL.waterfill_solve(recs, spec, DIM, HID, 17, 14, str(-10 ** 6), 3, None, groups=groups)
    strip = lambda r: {k: ({kk: vv for kk, vv in v.items() if kk != 'seconds'} if k == 'dp' else v)  # noqa: E731
                       for k, v in r.items()}
    assert strip(AL.waterfill_solve(recs, spec, DIM, HID, 17, 14, str(budget), 3, None)) == \
        strip(AL.waterfill_solve(recs, spec, DIM, HID, 17, 14, str(budget), 3, None, groups=None))


def test_iso_trunk_is_the_smallest_grid_trunk_at_the_target_by_a_linear_scan():
    spec = AL.layout_spec('F9', DEPTH, metric='ps')
    recs = _synthetic_specs(spec, DIM, HID, 'geometric', 4)
    for groups in (None, _tiny_groups(['1-2', '3-4'], seed=1)):
        f, trunk0, (lo, hi) = AL.mckp_objective(recs, spec, DIM, HID, 17, 14, groups)
        grid, credit = 997, 3_000
        ks = range(max(1, -(-(lo + trunk0 - credit) // grid)), -(-(hi + trunk0 - credit) // grid) + 1)
        vals = [(k, f(k * grid + credit - trunk0)) for k in ks]
        assert all(v is not None for _, v in vals)
        assert all(b <= a + 1e-12 for (_, a), (_, b) in zip(vals, vals[1:]))           # monotone in the budget
        for target in (vals[0][1], vals[len(vals) // 3][1] * 1.0001, vals[-1][1], 0.5 * (vals[0][1] + vals[-1][1])):
            iso = AL.iso_trunk(f, trunk0, credit, target, (lo, hi), grid)
            scan = next(k for k, v in vals if v <= target)
            assert iso['trunk'] == scan * grid and iso['objective'] <= target
            assert iso['budget'] == iso['trunk'] + credit - trunk0
        if vals[-1][1] > 1e-9:                                  # groups: the least objective stays > 0
            with pytest.raises(ValueError, match='unreachable'):
                AL.iso_trunk(f, trunk0, credit, 0.5 * vals[-1][1], (lo, hi), grid)
        else:
            assert groups is None
        with pytest.raises(ValueError, match='finite target'):
            AL.iso_trunk(f, trunk0, credit, -1e-3, (lo, hi), grid)
    # with groups the iso budget's allocation has exactly the iso objective
    groups = _tiny_groups(['1-2'], seed=2)
    f, trunk0, rng = AL.mckp_objective(recs, spec, DIM, HID, 17, 14, groups)
    iso = AL.iso_trunk(f, trunk0, 0, f(5_000) * 1.0001, rng, 997)
    res = AL.waterfill_solve(recs, spec, DIM, HID, 17, 14, str(iso['budget']), 3, None, groups=groups)
    assert res['objective']['optimum'] == pytest.approx(iso['objective'], rel=1e-12, abs=1e-12)
    assert res['planned_trunk'] <= iso['trunk']


def test_gelu_moments_match_monte_carlo():
    g = torch.Generator().manual_seed(0)
    m = torch.tensor([-2.0, -0.3, 0.0, 0.8, 2.5], dtype=torch.float64)
    s = torch.tensor([0.5, 1.0, 2.0, 0.1, 1.5], dtype=torch.float64)
    z = m[:, None] + s[:, None] * torch.randn(5, 400_000, generator=g, dtype=torch.float64)
    Phi = 0.5 * (1 + torch.erf(z / math.sqrt(2)))
    gp = Phi + z * torch.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
    want = (gp.mean(1), (gp * gp).mean(1), (z * Phi).mean(1), ((z * Phi) ** 2).mean(1))
    for got, w in zip(AL.gelu_moments(m, s), want):
        assert torch.allclose(got, w, rtol=0, atol=5e-3 * float(w.abs().max()))
    g1, g2, e1, e2 = AL.gelu_moments(m, torch.full_like(m, 1e-9))          # s -> 0: the point values
    gelu = torch.nn.functional.gelu(m)
    assert torch.allclose(e1, gelu, atol=1e-12) and torch.allclose(e2, gelu ** 2, atol=1e-12)
    assert torch.allclose(g1 ** 2, g2, atol=1e-12)


def _composed_cli(world, name, *extra, spectra, amap, pairs='1-2'):
    return _cli(world, 'composed', 'VOD-E958', name, '--spectra', str(spectra), '--anchor-map', str(amap), '--stats',
                str(world['s_in']), '--heldout', str(world['s_ho']), '--pairs', pairs, '--kappas', '256,192,128',
                '--r1-grid', '0,3,untie', '--r2-grid', '0,3,untie', '--uniform-rank', '3', *extra)


def test_composed_cli_options_allocation_build_and_resume(world):
    """alloc composed on the tiny world: per-pair options whose errors match an independent computation (fc2 exact
    output error with the fit-mean bias; fc1 K-FAC transfer with an explicit Q), the allocation of waterfill_groups,
    a composed.json whose mlp plan and rank map build a trunk of exactly the planned size, resume reuse and refusal."""
    from research_reset.vodepth import widthprune as WP
    rc, dw = _cli(world, 'waterfill', 'VOD-E958', 'wf_ps', '--stats', str(world['s_in']), '--metric', 'ps',
                  '--uniform-rank', '3')
    assert rc == 0, _summary(dw)['result']
    rc, d = _composed_cli(world, 'comp', '--budget', 'uniform', spectra=dw / 'spectra.json', amap=dw / 'rank_map.json')
    s = _summary(d)
    assert rc == 0, s['result']
    r = s['result']
    proto = s['protocol']
    assert proto['cmd'] == 'composed' and proto['kappas'] == [256, 192, 128] and proto['group_error'] == 'ho'
    comp = json.loads((d / 'composed.json').read_text())
    plan, _ = T.load_mlp_plan(d / 'composed.json')
    assert [e.pair for e in plan] == [(1, 2)] and comp['pairs']['1-2']['kappa'] == plan[0].kappa
    assert comp['pairs']['1-2']['keep_sha256'] and set(comp['pairs']['1-2']) >= {'phi_in', 'phi_ho', 'eps', 'r1',
                                                                                  'fc2_mode'}
    default, canon, _ = T.load_rank_map(d / 'rank_map.json')
    spec = AL._with_rank(AL.layout_spec('F9', DEPTH, metric='ps'), default, canon, plan)
    base = _base()
    s_in, mu_in, _ = _load(world['s_in'])
    built = T.TyingBuilder(base, stats=s_in, means=mu_in).build(spec)
    assert built.unique_params() == comp['planned_trunk'] == r['planned_trunk']
    # the option errors against an independent computation on the same aligned statistics
    pj = json.loads((d / 'composed_pairs' / '1_2.json').read_text())
    wf = json.loads((dw / 'rank_map.json').read_text())
    r1w, r2w = (wf['pairs']['1-2'].get(m_, wf['default_rank']) for m_ in ('fc1', 'fc2'))
    assert len(pj['options']) == 3 * 3 * 3 and (pj['anchor']['r1'], pj['anchor']['fc2']) == (r1w, r2w)
    b = T.TyingBuilder(base)
    Pa, Pb = b.params(1, 2, True)
    fit, ho = (AL.pair_moments(b, AL.load_moments(world[k]), 1, 2) for k in ('s_in', 's_ho'))
    S = {k: [st[i]['fc2'] - torch.outer(st[2 + i]['fc2'], st[2 + i]['fc2']) for i in range(2)]
         for k, st in (('in', fit), ('ho', ho))}
    mus = {k: [st[2 + i]['fc2'] for i in range(2)] for k, st in (('in', fit), ('ho', ho))}
    W2 = [Pa['fc2.weight'], Pb['fc2.weight']]
    order, _, _ = WP.obs_path_joint(W2, S['in'], HID - 128, 0.01)
    assert order.tolist() == pj['order']
    keep = WP.keep_from_path(order, HID, 192)
    K = torch.as_tensor(np.nonzero(keep)[0])
    tg = WP.ridge_targets_pair(W2, [Pa['fc2.bias'], Pb['fc2.bias']], keep, [(mus['in'][i], S['in'][i]) for i in
                                                                             range(2)], eps=0.1)
    tie = T.ps_tie(tg[0]['W'], tg[1]['W'], 3, S['in'][0][K][:, K], S['in'][1][K][:, K])

    def out_err(i, Weff, which):
        o = mus[which][i] - mus['in'][i]
        R = W2[i].clone()
        R[:, K] -= Weff
        C = S[which][i] + torch.outer(o, o)
        return float(((R @ C) * R).sum())
    opt = {(o['kappa'], o['r1'], o['fc2']): o for o in pj['options']}
    for which in ('in', 'ho'):
        want_u = sum(out_err(i, tg[i]['W'], which) for i in range(2))
        want_t = sum(out_err(i, tie.effective('ab'[i]), which) for i in range(2))
        assert opt[(192, 'untie', 'untie')][f'e2_{which}'] == pytest.approx(want_u, rel=1e-9)
        assert opt[(192, 'untie', 3)][f'e2_{which}'] == pytest.approx(want_t, rel=1e-9)
        assert opt[(192, 'untie', 3)][f'e1_{which}'] == 0.0
    # fc1 r1 = 3 in output units: explicit Q = (W2_K^T W2_K) o (g1 g1^T + diag(g2 - g1^2))
    t1 = T.ps_tie(Pa['fc1.weight'][K], Pb['fc1.weight'][K], 3, fit[0]['fc1'], fit[1]['fc1'])
    e1 = {'in': 0.0, 'ho': 0.0}
    for i, P_ in enumerate((Pa, Pb)):
        mu1, C1 = fit[2 + i]['fc1'], fit[i]['fc1']
        Sx = C1 - torch.outer(mu1, mu1)
        mz = P_['fc1.weight'] @ mu1 + P_['fc1.bias']
        sz = ((P_['fc1.weight'] @ Sx) * P_['fc1.weight']).sum(1).clamp_min(1e-12).sqrt()
        g1, g2, _, _ = AL.gelu_moments(mz, sz)
        WK = W2[i][:, K]
        Q = (WK.T @ WK) * torch.outer(g1[K], g1[K])
        Q.diagonal().copy_((WK * WK).sum(0) * g2[K])
        E = P_['fc1.weight'][K] - t1.effective('ab'[i])
        for which, st in (('in', fit), ('ho', ho)):
            e1[which] += float((Q * (E @ st[i]['fc1'] @ E.T)).sum())
    for which in ('in', 'ho'):
        assert opt[(192, 3, 'untie')][f'e1_{which}'] == pytest.approx(e1[which], rel=1e-9)
    # rho conversion: rho_wf e / e_wf per error set; the MCKP used the held-out ratio
    rho_wf = pj['rho_wf']
    head, recs = AL.load_spectra(dw / 'spectra.json')
    by = {(x['pair'], x['matrix']): x for x in recs}
    assert rho_wf == pytest.approx(AL.rho_at(by[('1-2', 'fc1')], r1w) + AL.rho_at(by[('1-2', 'fc2')], r2w),
                                   rel=1e-12)
    pick = comp['pairs']['1-2']
    o = opt[(pick['kappa'], pick['r1'], pick['fc2'])]
    assert pick['phi_ho'] == pytest.approx(rho_wf * o['e_ho'] / pj['anchor']['e_ho'], rel=1e-12)
    assert pick['phi_in'] == pytest.approx(rho_wf * o['e_in'] / pj['anchor']['e_in'], rel=1e-12)
    assert comp['phi'] == pytest.approx(comp['phi_ho'], rel=1e-12)
    # resume: the pair file is reused, the result is identical; other held-out statistics are refused
    rc, d2 = _composed_cli(world, 'comp', '--budget', 'uniform', '--resume', spectra=dw / 'spectra.json',
                           amap=dw / 'rank_map.json')
    assert rc == 0 and 'reused 1_2.json' in (d2 / 'stdout.txt').read_text()
    assert json.loads((d2 / 'composed.json').read_text())['mlp_plan_digest'] == comp['mlp_plan_digest']
    assert len(P.read_csv(d2 / 'composed_options.csv')) == 27        # one row per option, not per invocation
    argv = ['alloc', 'composed', '--exp-id', 'VOD-E958', '--name', 'comp', '--experiments-root', str(world['exp']),
            *GUARDS, '--weights-l', str(world['tmp'] / 'l.pth'), '--arch-l', ARCH, '--spectra',
            str(dw / 'spectra.json'), '--anchor-map', str(dw / 'rank_map.json'), '--stats', str(world['s_in']),
            '--heldout', str(world['s_in']), '--pairs', '1-2', '--kappas', '256,192,128', '--r1-grid', '0,3,untie',
            '--r2-grid', '0,3,untie', '--uniform-rank', '3', '--budget', 'uniform', '--resume']
    with pytest.raises(SystemExit, match='heldout'):                  # config differs (path)
        AL.main(len(argv), *argv)
    # iso-phi: on the tiny geometry the first 1,000,000 grid trunk affords everything
    rc, d3 = _composed_cli(world, 'comp_iso', '--iso-phi', '1e9', spectra=dw / 'spectra.json',
                           amap=dw / 'rank_map.json')
    assert rc == 0, _summary(d3)['result']
    iso = _summary(d3)['result']['iso']
    assert iso['trunk'] == AL.ISO_GRID and _summary(d3)['protocol']['iso_phi'] == 1e9
    for bad in (['--metric', 'meanC'], ['--iso-phi', '0.5', '--budget', 'uniform'], ['--kappas', '0'],
                ['--r1-grid', 'x']):
        with pytest.raises(SystemExit):
            _composed_cli(world, 'comp_bad', *bad, spectra=dw / 'spectra.json', amap=dw / 'rank_map.json')


def test_iso_phi_option_defaults_resume_and_protocol_are_backward_compatible(tmp_path):
    ns = AL.build_parser().parse_args(['waterfill', '--exp-id', 'VOD-E999', '--spectra', 'x.json'])
    assert ns.iso_phi is None is AL.NEW_OPTION_DEFAULTS['iso_phi']
    base = AL.make_protocol(ns, {}, None)
    assert 'iso_phi' not in base
    cfg = json.loads(json.dumps(vars(ns), default=P._jsonable))
    (tmp_path / 'config.json').write_text(json.dumps({k: v for k, v in cfg.items() if k not in ('iso_phi',
                                                                                                'width_credit')}))
    AL._check_resume_config(tmp_path, vars(ns))
    ns.iso_phi = 0.661
    got = AL.make_protocol(ns, {}, None)
    assert got.pop('iso_phi') == 0.661 and got.pop('iso_grid') == AL.ISO_GRID and got == base
    with pytest.raises(SystemExit, match='iso_phi'):
        AL._check_resume_config(tmp_path, vars(ns))
    with pytest.raises(SystemExit, match='leave --budget'):
        AL._early_checks(AL.build_parser().parse_args(['waterfill', '--exp-id', 'VOD-E999', '--spectra', 'x.json',
                                                       '--iso-phi', '0.6', '--budget', 'cap']))
