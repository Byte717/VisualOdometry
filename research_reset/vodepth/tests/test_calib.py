"""CPU tests of the VOD-E013 probe calibration (research_reset/vodepth/calib.py) on tiny random ViTs (dim 64, 4 heads,
6 blocks; B stand-in 4 blocks) and a synthetic dev_select cohort (2 families x 3 groups x 2 frames).

Run: source /Users/Shared/Code/Globals/globalEnv/bin/activate && \
     OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m pytest research_reset/vodepth/tests/test_calib.py -q
No real weights, downloads, MPS or real data: synthetic cohort files, tiny hub-format .pth files and every output live
under pytest's tmp_path. The E004 p1d reference stand-in is produced by p1.py's own entry point.
"""
import json
import math
import shutil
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
from research_reset.vodepth import prune as PR  # noqa: E402
from research_reset.vodepth import calib as C  # noqa: E402
from research_reset.data.interface import group_bucket  # noqa: E402

DIM, HEADS, DEPTH = 64, 4, 6
ARCH_D = dict(img_size=56, embed_dim=DIM, depth=DEPTH, num_heads=HEADS)
ARCH = json.dumps(ARCH_D)
ARCH_B = json.dumps(dict(img_size=56, embed_dim=DIM, depth=4, num_heads=HEADS))
CPU = torch.device('cpu')
F9 = 'F9|svd2|i3split'


def tiny_vit(depth=DEPTH, seed=0):
    """A trained-looking stand-in for DINOv2 weights: the hub constructor, then perturbed norms/biases/LayerScale."""
    torch.manual_seed(seed)
    base = T.build_vit('custom', img_size=56, embed_dim=DIM, depth=depth, num_heads=HEADS).eval()
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for name, p in base.named_parameters():
            if name.startswith('blocks.'):
                if p.ndim == 2:
                    p.mul_(5.0)
                else:
                    p.add_(0.2 * torch.randn(p.shape, generator=g))
    return base.requires_grad_(False)


def _dev_groups(dataset, n):
    out, k = [], 0
    while len(out) < n:
        g = f'{dataset[:3]}{k}'
        k += 1
        if 80 <= group_bucket(dataset, g, 'vod1') <= 89:
            out.append(g)
    return out


def _cohort(tmp_path):
    """dev_select only: 2 families x 3 groups x 2 frames; rgb HxWx3 uint8 (42x56), depth with image structure, mask."""
    rng = np.random.default_rng(0)
    recs = []
    for fam in ('ARKitScenes', 'Taskonomy'):
        (tmp_path / fam).mkdir(exist_ok=True)
        for g in _dev_groups(fam, 3):
            for j in range(2):
                fid = f'{fam[:3]}_{g}_{j}'
                yy, xx = np.mgrid[0:42, 0:56]
                depth = (1.0 + 0.05 * yy + 0.03 * xx * (1 + j) + rng.random((42, 56))).astype(np.float32)
                rgb = np.clip(np.stack([depth * 40, 255 - depth * 30, rng.random((42, 56)) * 255], -1), 0, 255)
                valid = rng.random(depth.shape) > 0.2
                np.savez_compressed(tmp_path / fam / f'{fid}.npz', rgb=rgb.astype(np.uint8),
                                    depth=np.where(valid, depth, 0).astype(np.float32), valid=valid)
                recs.append(dict(id=fid, dataset=fam, group=g, bucket=group_bucket(fam, g, 'vod1'),
                                 role='dev_select', npz=f'{fam}/{fid}.npz', status='ok'))
    man = tmp_path / 'frames.jsonl'
    man.write_text('\n'.join(json.dumps(r) for r in recs))
    return man


@pytest.fixture()
def world(tmp_path, monkeypatch):
    for key in ('HF_HOME', 'TORCH_HOME', 'TMPDIR', 'HF_HUB_OFFLINE', 'RR_CKPT_VITL', 'RR_CKPT_VITB'):
        monkeypatch.setenv(key, 'x')           # scratch_env overwrites these; monkeypatch restores them
    monkeypatch.setattr(P, 'SCRATCH', tmp_path / 'scratch')
    for mod in (P, H, PR, C):
        monkeypatch.setattr(mod, 'USE_ASSETS', False)
    monkeypatch.setattr(P, 'DEFAULT_L', ())
    monkeypatch.setattr(P, 'DEFAULT_B', ())
    monkeypatch.delenv('VOD_DINOV2_L', raising=False)
    monkeypatch.delenv('VOD_DINOV2_B', raising=False)
    man = _cohort(tmp_path)
    torch.save(tiny_vit().state_dict(), tmp_path / 'l.pth')
    torch.save(tiny_vit(depth=4, seed=7).state_dict(), tmp_path / 'b.pth')
    exp = tmp_path / 'exp'
    exp.mkdir()
    guards = ['--min-free-pct', '-1', '--max-swap-growth-mib', '-1', '--experiments-root', str(exp)]
    argv = ['p1', 'p1d', '--manifest', str(man), '--roles', 'dev_select', '--tokens', '20', '--device', 'cpu',
            '--weights-l', str(tmp_path / 'l.pth'), '--arch-l', ARCH, '--weights-b', str(tmp_path / 'b.pth'),
            '--arch-b', ARCH_B, '--variants', 'F9@2:i3split', '--ranks', '2', '--modes', 'i3split', '--folds', '3',
            '--draws', '200', *guards, '--exp-id', 'VOD-E904']
    assert P.main(len(argv), *argv) == 0          # the E004 p1d reference stand-in, through p1's own entry point
    ref = next(exp.glob('VOD-E904_*'))
    common = ['--tokens', '20', '--folds', '3', '--draws', '200', '--p1d-ref', str(ref), *guards]
    return dict(tmp=tmp_path, man=man, exp=exp, ref=ref, guards=guards, common=common)


def cal(*args):
    argv = ['calib', *args]
    return C.main(len(argv), *argv)


def run_null(w, exp_id='VOD-E913', *extra):
    rc = cal('null', '--manifest', str(w['man']), *w['common'], '--exp-id', exp_id, *extra)
    return rc, next(w['exp'].glob(f'{exp_id}_*'))


def run_c2(w, exp_id='VOD-E914', *extra):
    rc = cal('randinit', '--manifest', str(w['man']), *w['common'], '--device', 'cpu', '--arch-l', ARCH,
             '--exp-id', exp_id, *extra)
    return rc, next(w['exp'].glob(f'{exp_id}_*'))


def summary(d):
    return json.loads((d / 'summary.json').read_text())


def per_image(d, config):
    return {r['image']: float(r['g']) for r in P.read_csv(d / 'per_image.csv') if r['config'] == config}


def ref_rows(w, config):
    return {r['image']: float(r['g']) for r in P.read_csv(w['ref'] / 'per_image.csv') if r['config'] == config}


def no_model_loads(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError('a checkpoint was deserialised')
    monkeypatch.setattr(torch, 'load', refuse)
    monkeypatch.setattr(T, 'load_dinov2', refuse)


# ------------------------------------------------------------------------------------------------------------------
# Units
# ------------------------------------------------------------------------------------------------------------------
def test_null_g_is_the_population_std_of_patch_log_depth_with_the_worked_example():
    assert C.null_g([0.0, 0.2, 0.4, 0.6]) == pytest.approx(math.sqrt(0.05), rel=1e-12)
    rng = np.random.default_rng(3)
    y = rng.normal(1.0, 0.4, 137)
    assert C.null_g(y) == pytest.approx(float(np.std(y)), rel=1e-12)
    assert C.null_g(y + 7.5) == pytest.approx(C.null_g(y), rel=1e-12)       # per-image mean removal
    assert C.null_g(np.full(9, 2.0)) == 0.0


def test_randinit_is_the_seeded_hub_constructor_without_any_load(monkeypatch):
    no_model_loads(monkeypatch)
    a = C.build_randinit(seed=0, custom=ARCH_D)
    b = C.build_randinit(seed=0, custom=ARCH_D)
    c = C.build_randinit(seed=1, custom=ARCH_D)
    ca, cb, cc = (C.param_checksum(m) for m in (a, b, c))
    assert ca == cb and ca['sha256'] != cc['sha256']
    assert ca['elements'] == sum(t.numel() for t in a.state_dict().values())
    torch.manual_seed(0)
    direct = T.build_vit('custom', **ARCH_D)          # the constructor right after the seed: the same tensors
    for k, v in direct.state_dict().items():
        assert torch.equal(v, a.state_dict()[k]), k
    assert not any(p.requires_grad for p in a.parameters()) and not a.training
    trained = tiny_vit()
    assert C.param_checksum(trained)['sha256'] != ca['sha256']
    ident = C.model_identity(a, C.ARCH, 0, ARCH_D)
    assert ident['weights'] is None and ident['init_seed'] == 0 and ident['param_checksum'] == ca
    # the default is the hub ViT-L constructor (tying.build_vit('vit_large')); not built here (1.2 GB)
    seen = []
    monkeypatch.setattr(T, 'build_vit', lambda arch='vit_large', **kw: seen.append((arch, kw)) or torch.nn.Linear(2, 2))
    C.build_randinit()
    assert seen == [('vit_large', {})]


def test_rows_parsing_accepts_paths_names_and_aliases(tmp_path):
    (tmp_path / 'VOD-E010_T1').mkdir()
    (tmp_path / 'abs').mkdir()
    specs = C.parse_rows([f'VOD-E010_T1:healed_u0000=T1,{tmp_path / "abs"}', f'{tmp_path / "abs"}:F9|x=F9/W-a+bc'],
                         tmp_path)
    assert [s.dir for s in specs] == [tmp_path / 'VOD-E010_T1', tmp_path / 'abs', tmp_path / 'abs']
    assert specs[0].configs == [('healed_u0000', 'T1')] and specs[1].configs == []
    assert specs[2].configs == [('F9|x', 'F9'), ('W-a+bc', None)]
    with pytest.raises(ValueError, match='bad config/alias'):
        C.parse_rows(['VOD-E010_T1:cfg=a b'], tmp_path)
    with pytest.raises(FileNotFoundError):
        C.parse_rows(['missing:cfg'], tmp_path)


def test_calibration_excess_is_0_for_l_1_for_c2_and_a_ratio_of_the_same_draws():
    ids = [f'i{k}' for k in range(8)]
    probe = C.ProbeView(ids, [f'g{k // 2}' for k in range(8)], ['A'] * 4 + ['B'] * 4, [0] * 8, [10] * 8)
    rng = np.random.default_rng(0)
    L = rng.uniform(0.2, 0.3, 8)
    per = {'L': dict(zip(ids, L)), 'C2': dict(zip(ids, L + 0.2 + rng.uniform(0, 0.02, 8))),
           'C1': dict(zip(ids, L + 0.4)), 'X': dict(zip(ids, L + 0.05))}
    rows, info = C.calibration(per, probe, ['L', 'C1', 'C2', 'X'], 500, 1)
    r = {x['label']: x for x in rows}
    assert r['L']['excess'] == 0.0 and r['C2']['excess'] == pytest.approx(1.0, rel=1e-12)
    assert r['C2']['excess_ci'] == pytest.approx([1.0, 1.0], rel=1e-12)
    G = {k: float(np.mean(list(v.values()))) for k, v in per.items()}
    assert r['X']['excess'] == pytest.approx((G['X'] - G['L']) / (G['C2'] - G['L']), rel=1e-12)
    assert r['X']['excess_c1'] == pytest.approx((G['X'] - G['L']) / (G['C1'] - G['L']), rel=1e-12)
    boot = P.group_bootstrap(probe.groups, {k: np.array([per[k][i] for i in ids]) for k in per}, 500, 1,
                             strata=probe.fams)
    assert r['X']['excess_ci'] == pytest.approx(P.ci((boot['X'] - boot['L']) / (boot['C2'] - boot['L'])), rel=1e-12)
    assert r['X']['diff_vs_L_ci'] == pytest.approx(P.ci(boot['X'] - boot['L']), rel=1e-12)
    assert info['denominators']['C2']['ci_excludes_0'] and r['X']['excess_dropped_draws'] == 0


# ------------------------------------------------------------------------------------------------------------------
# End to end
# ------------------------------------------------------------------------------------------------------------------
def test_null_cli_uses_the_p1d_labels_and_reuses_l_and_b_under_the_reference_protocol(world, monkeypatch):
    w = world
    no_model_loads(monkeypatch)
    monkeypatch.setattr(T, 'build_vit', lambda *a, **k: (_ for _ in ()).throw(AssertionError('model built')))
    rc, d = run_null(w, 'VOD-E913', '--weights-l', str(w['tmp'] / 'l.pth'))
    s = summary(d)
    res = s['result']
    assert rc == 0 and s['status'] == 'complete' and s['command'] == 'null' and d.name == 'VOD-E913_C1_null'
    assert res['p1d_ref']['status'] == 'match' and res['l_identity']['source'] == 'file'
    assert res['protocol_hash'] == res['p1d_ref']['hash_ref'] == res['p1d_ref']['hash_mine']
    assert res['l_identity']['sha256'] == T.sha256_file(w['tmp'] / 'l.pth')
    rows = P.read_csv(d / 'per_image.csv')
    assert [r['config'] for r in rows] == ['C1'] * 12 and all(r['lambda'] == '' for r in rows)
    ref_l = P.read_csv(w['ref'] / 'per_image.csv')
    ref_meta = {r['image']: (r['fold'], r['n_patches']) for r in ref_l if r['config'] == 'L'}
    assert [r['image'] for r in rows] == [r['image'] for r in ref_l if r['config'] == 'L']   # p1d keep order
    frames = {f.id: f for f in P.load_frames(w['man'], None, None)}
    for r in rows:                         # the p1d label preparation, recomputed from the npz file
        rgb, depth, valid = P.load_npz(frames[r['image']].path)
        hp, wp = P.token_grid(rgb.shape[0], rgb.shape[1], 20)
        y, idx, npx = P.patch_targets(depth, valid, hp, wp, 1)
        assert float(r['g']) == pytest.approx(float(np.std(y)), rel=1e-12)
        assert (r['fold'], r['n_patches']) == ref_meta[r['image']] and int(r['label_pixels']) == npx
    G = res['G']
    assert G['C1'] == pytest.approx(np.mean([float(r['g']) for r in rows]), rel=1e-12)
    assert G['L'] == pytest.approx(np.mean(list(ref_rows(w, 'L').values())), rel=1e-12)
    assert set(G) == {'L', 'B', 'C1'} and res['sources']['L'] == f'p1d_ref:{w["ref"]}'
    paired = {(p['x'], p['y']): p for p in res['paired']}
    assert paired[('C1', 'L')]['point'] == pytest.approx(G['C1'] - G['L'], rel=1e-12)
    for name in ('frames.csv', 'probe.csv', 'paired.csv', 'calibration.csv', 'rows_per_image.csv',
                 'probe_protocol.json', 'probe_meta.json', 'environment.json', 'command.txt'):
        assert (d / name).exists(), name
    assert 'research_reset.vodepth.calib null' in (d / 'command.txt').read_text()
    proto = json.loads((d / 'probe_protocol.json').read_text())
    assert proto['hash'] == res['protocol_hash'] and proto['hash_without_model'] == C.hash_without_model(
        proto['protocol']) != proto['hash']
    # a protocol different from the reference: refused, nothing computed
    rc, d2 = run_null(w, 'VOD-E915', '--min-patches', '9')
    s2 = summary(d2)
    assert rc == 1 and s2['status'] == 'failed' and 'mismatch' in s2['result']['error']
    assert not P.read_csv(d2 / 'per_image.csv')


def test_randinit_reads_the_seeded_random_vit_with_p1s_probe_then_the_report_reproduces_the_table(world, monkeypatch):
    w = world
    rc, d1 = run_null(w)
    assert rc == 0
    no_model_loads(monkeypatch)
    rc, d2 = run_c2(w, 'VOD-E914', '--weights-l', str(w['tmp'] / 'l.pth'), '--c1', str(d1))
    s = summary(d2)
    res = s['result']
    assert rc == 0 and s['status'] == 'complete' and d2.name == 'VOD-E914_C2_randinit'
    assert res['protocol_hash'] == res['p1d_ref']['hash_ref']
    ident = res['model_identity']
    assert ident['weights'] is None and ident['init_seed'] == 0
    assert ident['param_checksum'] == C.param_checksum(C.build_randinit(seed=0, custom=ARCH_D))
    assert json.loads((d2 / 'probe_protocol.json').read_text())['model_identity'] == ident
    # the same numbers as heal.probe_g (the widthprune/prune probe path) on an independently built random model
    args = C.build_parser().parse_args(['null', '--manifest', str(w['man']), *w['common']])
    pa = PR.probe_params(args)
    probe = H.select_probe(w['man'], pa)
    torch.manual_seed(0)
    model = T.build_vit('custom', **ARCH_D).eval().requires_grad_(False)
    want = H.probe_g(T.TyingBuilder(model).build(T.variant('L', DEPTH)), probe, pa, CPU)
    got = per_image(d2, 'C2')
    assert list(got) == probe.ids
    np.testing.assert_allclose([got[i] for i in probe.ids], want['g'], rtol=1e-9, atol=1e-12)
    meta = res['meta']['C2']
    assert meta['lambdas'] == {str(k): v for k, v in want['lam'].items()} or meta['lambdas'] == want['lam']
    assert meta['unique_params'] == T.TyingBuilder(model).build(T.variant('L', DEPTH)).unique_params()
    # the calibration rows: L = 0, C2 = 1, C1 by hand
    G = res['G']
    cal_rows = {r['label']: r for r in res['calibration']}
    assert cal_rows['L']['excess'] == 0.0 and cal_rows['C2']['excess'] == pytest.approx(1.0, rel=1e-12)
    assert cal_rows['C1']['excess'] == pytest.approx((G['C1'] - G['L']) / (G['C2'] - G['L']), rel=1e-12)
    assert cal_rows['B']['diff_vs_L'] == pytest.approx(G['B'] - G['L'], rel=1e-12)
    assert set(G) == {'L', 'B', 'C1', 'C2'}

    # report: no data and no model; the p1d reference's F9 row and the null run's C1 row (aliased) as --rows
    def refuse(*a, **k):
        raise AssertionError('report read data')
    monkeypatch.setattr(P, 'load_npz', refuse)
    rows = [f'{w["ref"]}:{F9}=F9', f'{d1.name}:C1=null_again']
    assert cal('report', '--p1d-ref', str(w['ref']), '--draws', '200', *w['guards'], '--c1', str(d1), '--c2', str(d2),
               '--rows', ','.join(rows), '--exp-id', 'VOD-E916') == 0
    d3 = next(w['exp'].glob('VOD-E916_*'))
    s3 = summary(d3)
    r3 = s3['result']
    assert s3['status'] == 'complete' and d3.name == 'VOD-E916_calib_report'
    assert r3['protocol_hash'] == res['protocol_hash'] and r3['c2_model_identity'] == ident
    c3 = {r['label']: r for r in r3['calibration']}
    assert list(c3) == ['L', 'B', 'C1', 'C2', 'F9', 'null_again']
    for k in ('L', 'B', 'C1', 'C2'):          # the same draws: identical numbers
        for f in ('G', 'G_ci', 'diff_vs_L', 'diff_vs_L_ci', 'excess', 'excess_ci'):
            assert c3[k][f] == cal_rows[k][f], (k, f)
    g_f9 = np.mean(list(ref_rows(w, F9).values()))
    assert c3['F9']['G'] == pytest.approx(g_f9, rel=1e-12)
    assert c3['F9']['excess'] == pytest.approx((g_f9 - G['L']) / (G['C2'] - G['L']), rel=1e-12)
    assert c3['null_again']['G'] == c3['C1']['G'] and c3['null_again']['excess'] == c3['C1']['excess']
    assert {(p['x'], p['y']) for p in r3['paired']} == {(x, 'L') for x in c3 if x != 'L'}
    kinds = {rec['spec']: rec['kind'] for rec in r3['rows']}
    assert kinds[rows[0]] == 'p1d' and kinds[rows[1]] == 'probe'
    assert len(P.read_csv(d3 / 'rows_per_image.csv')) == 12 * 6
    probe_csv = {r['config']: r for r in P.read_csv(d3 / 'probe.csv')}
    assert float(probe_csv['F9']['G']) == pytest.approx(g_f9, rel=1e-12) and probe_csv['C2']['source'].endswith(':C2')

    # the C2 directory is a valid probe reference for widthprune (equal protocol hash)
    from research_reset.vodepth import widthprune as WP
    mine = json.loads((d2 / 'probe_protocol.json').read_text())['protocol']
    per, _, recs = WP.load_probe_refs([str(d2)], mine, probe.ids)
    assert per['C2'] == got and recs[0]['kind'] == 'probe'


def test_rows_are_refused_under_another_protocol_or_a_taken_label(world):
    w = world
    rc, d1 = run_null(w)
    assert rc == 0
    proto = json.loads((d1 / 'probe_protocol.json').read_text())
    mine, ids = proto['protocol'], [r[0] for r in proto['protocol']['images']]
    taken = {'L', 'B'}
    per, src, recs = C.load_rows(C.parse_rows([f'{d1}:C1=N'], w['exp']), mine, ids, taken)
    assert per['N'] == per_image(d1, 'C1') and 'N' in taken and recs[0]['hash'] == proto['hash']
    # implicit selection skips reserved/taken names; an explicit taken label without an alias is refused
    per, _, recs = C.load_rows(C.parse_rows([str(d1)], w['exp']), mine, ids, set(taken))
    assert per == {} and recs[0]['skipped_name_taken'] == ['C1']
    with pytest.raises(ValueError, match='reserved or already used'):
        C.load_rows(C.parse_rows([f'{d1}:C1'], w['exp']), mine, ids, set(taken))
    with pytest.raises(ValueError, match='no complete row'):
        C.load_rows(C.parse_rows([f'{d1}:C7'], w['exp']), mine, ids, set(taken))
    # a tampered protocol (hash kept) does not re-derive; another protocol has another hash
    bad = w['tmp'] / 'bad'
    shutil.copytree(d1, bad)
    rec = json.loads((bad / 'probe_protocol.json').read_text())
    rec['protocol']['min_patches'] = 9
    (bad / 'probe_protocol.json').write_text(json.dumps(rec))
    with pytest.raises(ValueError, match='protocol hash'):
        C.load_rows(C.parse_rows([f'{bad}:C1=N'], w['exp']), mine, ids, set(taken))
    with pytest.raises(ValueError, match='protocol hash'):
        C.load_rows(C.parse_rows([f'{d1}:C1=N'], w['exp']), dict(mine, folds=4), ids, set(taken))
    # a p1d directory is checked with heal.load_p1d_ref against the full protocol
    with pytest.raises(ValueError, match='mismatch'):
        C.load_rows(C.parse_rows([f'{w["ref"]}:{F9}=F9'], w['exp']), dict(mine, min_patches=9), ids, set(taken))
    # through the CLI: a bad --rows item fails the run before C1 is written
    rc, d = run_null(w, 'VOD-E917', '--rows', f'{d1}:C1')
    assert rc == 1 and 'reserved or already used' in summary(d)['result']['error']
    assert not P.read_csv(d / 'per_image.csv')


def test_randinit_resume_does_not_rebuild_and_the_l_identity_falls_back_to_the_reference(world, monkeypatch):
    w = world
    rc, d = run_c2(w, 'VOD-E918', '--max-minutes', '1e-9')    # deadline already passed: C2 not run
    s = summary(d)
    assert rc == 0 and s['status'] == 'partial' and s['result']['not_run'] == ['C2']
    lid = s['result']['l_identity']
    assert lid['source'].startswith('p1d_ref environment.json') and lid['path'] is None
    ref_env = json.loads((w['ref'] / 'environment.json').read_text())
    assert lid['sha256'] == ref_env['weights']['dinov2_vitl14']['sha256']
    rc, d = run_c2(w, 'VOD-E918', '--resume')
    s = summary(d)
    assert rc == 0 and s['status'] == 'complete'
    g1 = per_image(d, 'C2')
    monkeypatch.setattr(C, 'build_randinit', lambda *a, **k: (_ for _ in ()).throw(AssertionError('rebuilt')))
    rc, d = run_c2(w, 'VOD-E918', '--resume')
    s2 = summary(d)
    assert rc == 0 and s2['status'] == 'complete' and per_image(d, 'C2') == g1
    assert s2['result']['model_identity'] == s['result']['model_identity'] is not None
    assert s2['result']['G']['C2'] == s['result']['G']['C2']
    # a resume with another configuration is refused
    with pytest.raises(SystemExit, match='different configuration'):
        run_c2(w, 'VOD-E918', '--resume', '--init-seed', '1')


def test_randinit_stops_on_the_memory_guard(world):
    w = world
    rc, d = run_c2(w, 'VOD-E919', '--max-rss-gb', '0.001')
    s = summary(d)
    assert rc == 3 and s['status'] == 'aborted' and 'max-rss-gb' in s['result']['error']
    assert not P.read_csv(d / 'per_image.csv')


# ------------------------------------------------------------------------------------------------------------------
# Review regressions (track CAL review, 2026-12-25)
# ------------------------------------------------------------------------------------------------------------------
def test_review_resume_after_an_interrupt_before_probe_meta_keeps_the_c2_model_identity(world, monkeypatch):
    """Review defect: the C2 rows were written before probe_meta.json. An interrupt between the two left complete rows
    without a recorded model identity; --resume then called C2 complete and rewrote probe_protocol.json with
    model_identity None (the identity of the random model behind the rows was lost)."""
    w = world
    real = P.atomic_json

    def interrupt_at_meta(path, obj):
        if Path(path).name == 'probe_meta.json':
            raise KeyboardInterrupt
        return real(path, obj)
    monkeypatch.setattr(P, 'atomic_json', interrupt_at_meta)
    rc, d = run_c2(w, 'VOD-E920')
    monkeypatch.setattr(P, 'atomic_json', real)
    assert rc == 130 and summary(d)['status'] == 'interrupted'
    rc, d = run_c2(w, 'VOD-E920', '--resume')
    s = summary(d)
    want = C.param_checksum(C.build_randinit(seed=0, custom=ARCH_D))
    assert rc == 0 and s['status'] == 'complete'
    assert s['result']['model_identity'] is not None and s['result']['model_identity']['param_checksum'] == want
    proto = json.loads((d / 'probe_protocol.json').read_text())
    assert proto['model_identity'] is not None and proto['model_identity']['param_checksum'] == want
    assert len(per_image(d, 'C2')) == 12
    # a complete C2 whose probe_meta.json is gone is not called complete without an identity either
    (d / 'probe_meta.json').unlink()
    rc, d = run_c2(w, 'VOD-E920', '--resume')
    s = summary(d)
    assert rc == 0 and s['status'] == 'complete' and s['result']['model_identity']['param_checksum'] == want
    assert json.loads((d / 'probe_protocol.json').read_text())['model_identity']['param_checksum'] == want


def test_review_probe_read_reproduces_the_p1d_l_row_bit_for_bit(world):
    """The C2 read path (calib.probe_read) applied to the L weights gives p1.py p1d's own per-image L values exactly,
    so C2 is read with the registered probe and not an approximation of it; the random model's G differs from L's."""
    w = world
    args = C.build_parser().parse_args(['null', '--manifest', str(w['man']), *w['common']])
    pa = PR.probe_params(args)
    probe = H.select_probe(w['man'], pa)
    base = T.load_dinov2(w['tmp'] / 'l.pth', 'vit_large', torch.float32, ARCH_D)
    res = C.probe_read(T.TyingBuilder(base).build(T.variant('L', DEPTH)), probe, pa, CPU)
    ref = ref_rows(w, 'L')
    assert [float(v) for v in res['g']] == [ref[i] for i in probe.ids]
    rc, d = run_c2(w, 'VOD-E921')
    torch.manual_seed(0)
    model = T.build_vit('custom', **ARCH_D).eval().requires_grad_(False)
    want = H.probe_g(T.TyingBuilder(model).build(T.variant('L', DEPTH)), probe, pa, CPU)
    got = per_image(d, 'C2')
    assert rc == 0 and [got[i] for i in probe.ids] == [float(v) for v in want['g']]
    assert np.mean(list(got.values())) != np.mean(list(ref.values()))


def test_review_cli_defaults_are_the_registered_e004_p1d_protocol():
    """The registered P1d protocol (VOD-E004_p1d_probe config.json, VOD-PREREG Amendment 10/11) pinned by value."""
    registered = dict(tokens=1200, tap_norm='ln', lambdas=[0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0],
                      ridge_penalty='plain', folds=5, fold_salt='vod1-probe', min_pixels=1, min_patches=8, draws=10000,
                      boot_seed=20261224, subset_salt='vod1-p1d', n_images=104, pool='104', balance=False,
                      roles=['dev_select'], bucket_range='80-89', no_bucket_filter=False, ids_file=None,
                      group_field=None)
    for cmd in ('null', 'randinit'):
        args = C.build_parser().parse_args([cmd, '--manifest', 'm', '--p1d-ref', 'r'])
        assert H.protocol_params(PR.probe_params(args)) == registered, cmd
    args = C.build_parser().parse_args(['randinit', '--manifest', 'm', '--p1d-ref', 'r'])
    assert args.init_seed == 0 and args.device == 'mps' and args.arch_l is None and args.exp_id == 'VOD-E013'
