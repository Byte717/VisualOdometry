"""CPU tests of the VOD-E006 depth-pruning runner (research_reset/vodepth/prune.py) on tiny random ViTs (dim 64, 6 blocks),
including the ALG-4 (D-NSR) tools: enumerate (surrogate), score (train-frame measurement), probe named rows / pair refs.

Run: source /Users/Shared/Code/Globals/globalEnv/bin/activate && python -m pytest research_reset/vodepth/tests/test_prune.py -q
No real weights, downloads, MPS or real data: synthetic cohort files (train frames hold RGB only), tiny hub-format .pth
files and every output live under pytest's tmp_path.
"""
import itertools
import json
import shutil
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from research_reset.vodepth import tying as T  # noqa: E402
from research_reset.vodepth import p1 as P  # noqa: E402
from research_reset.vodepth import heal as H  # noqa: E402
from research_reset.vodepth import prune as PR  # noqa: E402
from research_reset.vodepth import widthprune as W  # noqa: E402
import test_heal as TH  # noqa: E402  (tiny_vit, the synthetic cohort and its group helper)

DIM, HEADS, DEPTH = TH.DIM, TH.HEADS, TH.DEPTH
CPU = torch.device('cpu')
ARCH, ARCH_B = TH.ARCH, TH.ARCH_B


def items_of(n=3, seed=0, dtype=torch.float64):
    out = []
    for i in range(n):
        f = P.Frame(f'img{i}', Path(f'img{i}.npz'), 'syn', f'g{i}', 10, 'train')
        out.append(P.Item(f, TH.image(seed + i, dtype=dtype), (4, 5)))
    return out


def identity_block(base, k):
    """Block k becomes the exact identity: both LayerScale gammas 0, so x + 0 * branch(x) = x bit for bit."""
    with torch.no_grad():
        base.blocks[k].ls1.gamma.zero_()
        base.blocks[k].ls2.gamma.zero_()


def greedy_run(tmp_path, base, items, exp_id, max_k=3):
    run = P.Run(P.allocate_dir(exp_id, 'greedy', False, tmp_path / 'exp'), ['greedy'], {'cmd': 'greedy'})
    try:
        return PR.run_greedy(run, base, items, CPU, 'ln', max_k=max_k, p1d_depths=(5, 4, 3)), run.out
    finally:
        run.close()


def brute_rel_mean(base, items, drops):
    """The rule-2 criterion of one skip variant, computed directly with p1.compare (no greedy code)."""
    L = T.TyingBuilder(base).build(T.variant('L', DEPTH))
    S = T.TyingBuilder(base).build(T.variant(PR.variant_name(drops), DEPTH))
    vals = []
    with torch.no_grad():
        for it in items:
            refs = [P.norm_tap(t, 'ln', L.norm) for t in L(it.x)]
            vals.append(P.compare([P.norm_tap(t, 'ln', L.norm) for t in S(it.x)], refs)['rel_mean'])
    return float(np.mean(vals))


# ------------------------------------------------------------------------------------------------------------------
# Greedy criterion and tie-breaking
# ------------------------------------------------------------------------------------------------------------------
def test_greedy_drops_the_identity_block_first(tmp_path):
    base = TH.tiny_vit()
    identity_block(base, 3)
    res, out = greedy_run(tmp_path, base, items_of(), 'VOD-E960', max_k=2)
    assert res['complete'] and res['order'][0] == 3 and res['steps'][0]['rel_mean'] == 0.0
    assert res['steps'][0]['margin'] > 0 and res['variants'] == {'1': 'S3', '2': f'S3+{res["order"][1]}'}
    # the second drop is the brute-force argmin of the registered criterion given B3
    scores = {c: brute_rel_mean(base, items_of(), [3, c]) for c in (1, 2, 4)}
    assert res['order'][1] == min(scores, key=lambda c: (scores[c], c))
    assert res['steps'][1]['rel_mean'] == pytest.approx(scores[res['order'][1]], rel=1e-9)
    rows = P.read_csv(out / 'per_image.csv')
    assert len(rows) == (4 + 3) * 3 and {r['phase'] for r in rows} == {'step1', 'step2'}
    g = P.read_csv(out / 'greedy.csv')
    assert len(g) == 4 + 3 and sum(int(r['chosen']) for r in g) == 2
    assert [r['config'] for r in g if r['chosen'] == '1'] == ['S3', res['variants']['2']]


def test_greedy_breaks_ties_by_the_lower_block_index_and_follows_the_criterion(tmp_path):
    base = TH.tiny_vit()
    identity_block(base, 3)
    identity_block(base, 1)            # S1 and S3 both have rel_mean exactly 0: the tie goes to B1
    res, _ = greedy_run(tmp_path, base, items_of(), 'VOD-E961', max_k=3)
    assert res['order'][:2] == [1, 3]
    assert res['steps'][0]['rel_mean'] == res['steps'][1]['rel_mean'] == 0.0
    assert res['steps'][0]['runner_up']['config'] == 'S3' and res['steps'][0]['margin'] == 0.0
    scores = {c: brute_rel_mean(base, items_of(), [1, 3, c]) for c in (2, 4)}
    assert res['order'][2] == min(scores, key=lambda c: (scores[c], c))
    assert res['by_depth'] == {'D5': 'S1', 'D4': 'S1+3', 'D3': f'S1+3+{res["order"][2]}'}
    assert res['p1d_variants'] == ','.join(res['by_depth'][f'D{n}'] for n in (5, 4, 3))
    # parameter counts measured on the built greedy trunks equal full - k * block
    prm = res['params']
    assert prm['all_match'] and prm['full_trunk'] == T.plan_trunk_params(DIM, DEPTH, 0, 0, n_pos=17)
    assert prm['block'] == 12 * DIM * DIM + 15 * DIM
    assert [r['measured_on'] for r in prm['rows'][:4]] == ['L', 'S1', 'S1+3', res['by_depth']['D3']]
    assert prm['vit_l']['applies'] is False


def test_greedy_steps_1_and_2_are_p1b_rule_2_on_the_same_images(tmp_path):
    """Review regression: step 1 of the greedy IS p1.run_p1b's single-skip phase and step 2 its greedy phase (same
    candidate names, same per-image values bit for bit, same first and second drop, same tap-4 raises and median), so
    the E006a criterion is rule 2 / P1b exactly, run on other images."""
    base = TH.tiny_vit()
    items = items_of(4, seed=3)
    run = P.Run(P.allocate_dir('VOD-E962', 'p1b', False, tmp_path / 'exp'), ['p1b'], {'cmd': 'p1b'})
    try:
        p1b = P.run_p1b(run, base, items, CPU, 'ln', float('inf'))
    finally:
        run.close()
    res, out = greedy_run(tmp_path, base, items, 'VOD-E963', max_k=2)
    r2 = p1b['rule2']
    single = sorted(v['rel_mean'] for v in p1b['single'].values())
    assert len(set(single)) == len(single)                     # no tie: both tie-break rules agree
    assert res['order'] == [r2['first'], r2['second']]
    g = P.read_csv(out / 'greedy.csv')
    for step, table in ((1, p1b['single']), (2, p1b['greedy'])):
        mine = {r['config']: r for r in g if int(r['step']) == step}
        assert set(mine) == set(table)
        for c, v in table.items():
            assert all(float(mine[c][k]) == v[k] for k in ('rel1', 'rel2', 'rel3', 'rel4', 'rel_mean', 'cos4')), c
    assert res['steps'][0]['tap4_raise'] == r2['tap4_raise_first']
    assert res['steps'][1]['tap4_raise'] == pytest.approx(r2['tap4_raise_second'], rel=1e-12)
    assert res['median_single_tap4'] == r2['median_single_tap4']
    rows_p1b = {(r['config'], r['image']): r['rel_mean'] for r in P.read_csv(run.out / 'per_image.csv')}
    rows_g = {(r['config'], r['image']): r['rel_mean'] for r in P.read_csv(out / 'per_image.csv')}
    assert rows_g == rows_p1b                                   # every per-image value, as written


def test_vit_l_parameter_arithmetic_of_amendment_6():
    assert PR.VITL_TRUNK == T.plan_trunk_params(1024, 24, 0, 0) == 304_368_640
    assert PR.VITL_BLOCK == 12 * 1024 ** 2 + 15 * 1024 == 12_598_272
    assert PR.NON_TRUNK == 190_983_055 - 163_828_736
    tab = PR.cap_table(PR.VITL_TRUNK, PR.VITL_BLOCK, 24)
    rows = {r['k']: r for r in tab['rows']}
    assert tab['first_k_meeting_cap'] == 7 and tab['first_name_meeting_cap'] == 'D17'
    assert rows[7]['trunk'] == 216_180_736 and rows[7]['total'] == 243_335_055 and rows[7]['meets_cap']
    assert rows[6]['total'] == 255_933_327 and not rows[6]['meets_cap']
    assert rows[8]['name'] == 'D16' and rows[0]['trunk'] == PR.VITL_TRUNK and len(tab['rows']) == 23


def test_prepare_rgb_equals_p1_prepare_without_reading_labels(tmp_path):
    rng = np.random.default_rng(0)
    rgb = (rng.random((3, 42, 56)) * 255).astype(np.uint8)
    np.savez(tmp_path / 'a.npz', rgb=rgb, depth=np.ones((42, 56), np.float32))
    np.savez(tmp_path / 'b.npz', rgb=rgb)                                  # a train file: RGB only
    fa, fb = P.Frame('a', tmp_path / 'a.npz'), P.Frame('b', tmp_path / 'b.npz')
    ref, fail = P.prepare([fa], 20, False)
    got, fail2 = PR.prepare_rgb([fa, fb], 20)
    assert not fail and not fail2 and torch.equal(got[0].x, ref[0].x) and torch.equal(got[1].x, ref[0].x)
    assert got[0].grid == ref[0].grid and got[0].y is None
    assert P.prepare([fb], 20, False)[1]                                     # p1.prepare would need the label


# ------------------------------------------------------------------------------------------------------------------
# CLI: train-only selection, records, resume, variants, probe
# ------------------------------------------------------------------------------------------------------------------
@pytest.fixture()
def world(tmp_path, monkeypatch):
    for key in ('HF_HOME', 'TORCH_HOME', 'TMPDIR', 'HF_HUB_OFFLINE', 'RR_CKPT_VITL', 'RR_CKPT_VITB'):
        monkeypatch.setenv(key, 'x')
    monkeypatch.setattr(P, 'SCRATCH', tmp_path / 'scratch')
    monkeypatch.setattr(P, 'USE_ASSETS', False)
    monkeypatch.setattr(H, 'USE_ASSETS', False)
    monkeypatch.setattr(PR, 'USE_ASSETS', False)
    monkeypatch.setattr(P, 'DEFAULT_L', ())
    monkeypatch.setattr(P, 'DEFAULT_B', ())
    monkeypatch.delenv('VOD_DINOV2_L', raising=False)
    monkeypatch.delenv('VOD_DINOV2_B', raising=False)
    man = TH._cohort(tmp_path)                 # dev_select 12 frames (with labels); train 8 frames, RGB only
    torch.save(TH.tiny_vit(dtype=torch.float32).state_dict(), tmp_path / 'l.pth')
    torch.save(TH.tiny_vit(depth=4, seed=7, dtype=torch.float32).state_dict(), tmp_path / 'b.pth')
    exp = tmp_path / 'exp'
    exp.mkdir()
    guards = ['--min-free-pct', '-1', '--max-swap-growth-mib', '-1', '--experiments-root', str(exp)]
    argv = ['p1', 'p1d', '--manifest', str(man), '--roles', 'dev_select', '--tokens', '20', '--device', 'cpu',
            '--weights-l', str(tmp_path / 'l.pth'), '--arch-l', ARCH, '--weights-b', str(tmp_path / 'b.pth'),
            '--arch-b', ARCH_B, '--variants', 'F9@2:i3split', '--ranks', '2', '--modes', 'i3split', '--folds', '3',
            '--draws', '200', *guards, '--exp-id', 'VOD-E904']
    assert P.main(len(argv), *argv) == 0          # the E004 p1d reference stand-in
    ref = next(exp.glob('VOD-E904_*'))
    common = ['--manifest', str(man), '--tokens', '20', '--device', 'cpu', '--weights-l', str(tmp_path / 'l.pth'),
              '--arch-l', ARCH, *guards]
    return dict(tmp=tmp_path, man=man, exp=exp, ref=ref, common=common, guards=guards)


def prune(*args):
    argv = ['prune', *args]
    return PR.main(len(argv), *argv)


def greedy_cli(w, exp_id, *extra):
    return prune('greedy', *w['common'], '--n-images', '4', '--pool', '4', '--balance', '--max-k', '3',
                 '--p1d-depths', '5,4,3', '--exp-id', exp_id, *extra)


def summary(w, exp_id):
    d = next(w['exp'].glob(f'{exp_id}_*'))
    return json.loads((d / 'summary.json').read_text()), d


def test_greedy_cli_selects_on_train_frames_only_and_resumes(world, monkeypatch):
    w = world
    assert greedy_cli(w, 'VOD-E930') == 0
    s, d = summary(w, 'VOD-E930')
    res = s['result']
    assert s['status'] == 'complete' and s['command'] == 'greedy' and len(res['order']) == 3
    assert res['subset']['by_family'] == {'ARKitScenes': 2, 'Taskonomy': 2} and res['subset']['labels_read'] is False
    frames = P.read_csv(d / 'frames.csv')
    assert len(frames) == 4 and all(r['role'] == 'train' and int(r['bucket']) <= 79 for r in frames)
    assert set(res['by_depth']) == {'D5', 'D4', 'D3'} and res['params']['all_match']
    rows = P.read_csv(d / 'per_image.csv')
    assert len(rows) == (4 + 3 + 2) * 4 and len(P.read_csv(d / 'greedy.csv')) == 4 + 3 + 2
    assert 'research_reset.vodepth.prune greedy' in (d / 'command.txt').read_text()
    for name in ('config.json', 'stdout.txt', 'stderr.txt', 'environment.json', 'progress.json'):
        assert (d / name).exists(), name
    env = json.loads((d / 'environment.json').read_text())
    assert env['code_identity'] and env['vodepth_sha256_recursive']['combined'] and env['weights']['dinov2_vitl14']

    # cut inside step 2 (after one image), then --resume: same order, every row once, same values
    real = P._fidelity_phase

    def cut(run, phase, trunks, L, items, *a, **k):
        if phase == 'step2':
            real(run, phase, trunks, L, items[:1], *a, **k)
            return False
        return real(run, phase, trunks, L, items, *a, **k)
    monkeypatch.setattr(P, '_fidelity_phase', cut)
    assert greedy_cli(w, 'VOD-E931') == 0
    s2, d2 = summary(w, 'VOD-E931')
    assert s2['status'] == 'partial' and s2['result']['order'] == res['order'][:1]
    assert s2['result']['not_run'][0].startswith('step2') and 'step3' in s2['result']['not_run']
    monkeypatch.setattr(P, '_fidelity_phase', real)
    with pytest.raises(SystemExit, match='different configuration'):
        greedy_cli(w, 'VOD-E931', '--resume', '--tokens', '24')
    # review regression: a resume on another device is refused too (before any device is selected or used)

    def no_device(*a, **k):
        raise AssertionError('a refused resume must not select a device')
    real_select = PR.backend.select_device
    monkeypatch.setattr(PR.backend, 'select_device', no_device)
    with pytest.raises(SystemExit, match=r"different configuration: \['device'\]"):
        greedy_cli(w, 'VOD-E931', '--resume', '--device', 'mps')
    monkeypatch.setattr(PR.backend, 'select_device', real_select)      # (never undo(): the world fixture's patches)
    assert greedy_cli(w, 'VOD-E931', '--resume') == 0
    s2, d2 = summary(w, 'VOD-E931')
    assert s2['status'] == 'complete' and s2['result']['order'] == res['order']
    rows2 = P.read_csv(d2 / 'per_image.csv')
    key = lambda r: (r['phase'], r['config'], r['image'])        # noqa: E731
    assert len(rows2) == len(rows) and len({key(r) for r in rows2}) == len(rows2)
    ref = {key(r): r['rel_mean'] for r in rows}
    assert all(ref[key(r)] == r['rel_mean'] for r in rows2)


@pytest.mark.parametrize('extra', [('--roles', 'dev_select'), ('--roles', 'train,dev_estimate'),
                                   ('--roles', 'final'), ('--bucket-range', '80-89'), ('--bucket-range', '0-89')])
def test_greedy_refuses_dev_and_final_frames_for_selection(world, extra):
    w = world
    before = sorted(p.name for p in w['exp'].iterdir())
    with pytest.raises(SystemExit, match='refused'):
        greedy_cli(w, 'VOD-E932', *extra)
    assert sorted(p.name for p in w['exp'].iterdir()) == before                # nothing was written


def test_variants_subcommand_feeds_p1d_which_accepts_skip_names(world, tmp_path, capsys):
    w = world
    assert greedy_cli(w, 'VOD-E933') == 0
    s, d = summary(w, 'VOD-E933')
    capsys.readouterr()
    assert prune('variants', '--greedy', str(d), '--depths', '5,4,3', '--out', str(tmp_path / 'v.txt')) == 0
    text = capsys.readouterr().out.strip()
    assert text == s['result']['p1d_variants'] == (tmp_path / 'v.txt').read_text().strip()
    names = text.split(',')
    assert [len(PR.drops_of(n)) for n in names] == [1, 2, 3]
    assert prune('variants', '--greedy', str(d), '--depths', '2') == 1                 # D2 needs k = 4 > --max-k 3
    # p1.py p1d builds these names through tying.variant (its probe_configs), with the +w F9 row alongside
    args = Namespace(variants=text + ',F9@2:i3split', ranks='2', modes='vanilla,i3split', whiten='on')
    cfg = P.probe_configs(args, DEPTH, None, None)
    labels = [c for c, _ in cfg]
    assert set(names) <= set(labels) and 'F9|svd2|i3split+w' in labels and labels[:2] == ['L', 'B']
    for n in names:
        spec = next(sp for c, sp in cfg if c == n)
        assert spec.pairs == () and set(spec.blocks) == set(range(DEPTH)) - set(PR.drops_of(n))
        assert spec.taps == T.positional_taps(spec.blocks, [t - 1 for t in T.default_taps(DEPTH)])


def probe_cli(w, exp_id, greedy_dir, *extra):
    return prune('probe', *w['common'], '--greedy', str(greedy_dir), '--p1d-ref', str(w['ref']), '--depths', '5,4,3',
                 '--h6a-depth', '4', '--f9-rank', '2', '--folds', '3', '--draws', '200', '--exp-id', exp_id, *extra)


def test_probe_reuses_matching_references_and_equals_p1d_on_the_same_rows(world):
    w = world
    assert greedy_cli(w, 'VOD-E934') == 0
    _, gdir = summary(w, 'VOD-E934')
    assert probe_cli(w, 'VOD-E940', gdir) == 0
    s, d = summary(w, 'VOD-E940')
    res = s['result']
    assert s['status'] == 'complete' and res['p1d_ref']['status'] == 'match' and res['refs'] == 'reuse'
    assert set(res['reused']) == {'L', 'B', 'F9|svd2|i3split'} and res['selection_check']['shared_groups'] == []
    alias = res['aliases']
    assert set(alias) == {'D5', 'D4', 'D3'} and res['stats']['n'] == 12
    # reused rows are the reference's per-image values; computed rows are in per_image.csv with their aliases
    ref_rows = P.read_csv(w['ref'] / 'per_image.csv')
    for c in ('L', 'B', 'F9|svd2|i3split'):
        assert res['table']['G'][c] == pytest.approx(np.mean([float(r['g']) for r in ref_rows if r['config'] == c]),
                                                     rel=1e-12)
    rows = P.read_csv(d / 'per_image.csv')
    assert {r['config'] for r in rows} == set(alias.values()) | {'F9|svd2|i3split+w'}
    assert {r['alias'] for r in rows} == {'D5', 'D4', 'D3', 'F9+w'} and len(rows) == 4 * 12
    # paired differences: G(x) - G(y) on the same images, CI from the shared bootstrap draws
    G = res['table']['G']
    paired = {(p['x_alias'], p['y_alias']): p for p in res['paired']}
    assert set(paired) == {('D5', 'F9'), ('D4', 'F9'), ('D3', 'F9'), ('F9+w', 'F9')}
    for p in res['paired']:
        assert p['point'] == pytest.approx(G[p['x']] - G[p['y']], rel=1e-9, abs=1e-12) and p['ci'][0] <= p['ci'][1]
    h = res['hypotheses']
    assert h['diagnostic_only'] and h['H6a']['d_row'] == alias['D4'] and isinstance(h['H6a']['use_condition_met'], bool)
    assert h['registered_d_rows'] is True and res['registered_d_rows'] is True and h['H6a']['registered'] is True
    assert h['H6a']['holds'] == (G[alias['D4']] < G['F9|svd2|i3split']) and 'holds' in h['H6b']
    for name in ('probe.csv', 'paired.csv', 'frames.csv', 'stats_frames.csv', 'probe_protocol.json'):
        assert (d / name).exists(), name

    # p1.py p1d on the same rows gives the same per-image G for the D rows (identical protocol and functions)
    argv = ['p1', 'p1d', '--manifest', str(w['man']), '--roles', 'dev_select', '--tokens', '20', '--device', 'cpu',
            '--weights-l', str(w['tmp'] / 'l.pth'), '--arch-l', ARCH, '--weights-b', str(w['tmp'] / 'b.pth'),
            '--arch-b', ARCH_B, '--variants', ','.join(alias.values()) + ',F9@2:i3split', '--ranks', '2',
            '--modes', 'i3split', '--whiten', 'on', '--folds', '3', '--draws', '200', *w['guards'],
            '--exp-id', 'VOD-E941']
    assert P.main(len(argv), *argv) == 0
    p1d = {(r['config'], r['image']): float(r['g']) for r in P.read_csv(next(w['exp'].glob('VOD-E941_*')) /
                                                                         'per_image.csv')}
    mine = {(r['config'], r['image']): float(r['g']) for r in rows}
    for k, v in mine.items():
        if k[0] in alias.values():
            assert v == pytest.approx(p1d[k], rel=1e-9, abs=1e-12), k
    # the +w row: p1d's statistics run over its own probe images (same set here, other order): equal to rounding
    gw = np.mean([v for k, v in mine.items() if k[0] == 'F9|svd2|i3split+w'])
    assert gw == pytest.approx(np.mean([v for k, v in p1d.items() if k[0] == 'F9|svd2|i3split+w']), rel=1e-3)


def test_probe_refuses_a_mismatched_reference_unless_recomputing(world):
    w = world
    assert greedy_cli(w, 'VOD-E935') == 0
    _, gdir = summary(w, 'VOD-E935')
    assert probe_cli(w, 'VOD-E942', gdir, '--min-patches', '9') == 1
    s, _ = summary(w, 'VOD-E942')
    assert s['status'] == 'failed' and 'mismatch' in s['result']['error'] and 'recompute' in s['result']['error']
    assert probe_cli(w, 'VOD-E943', gdir, '--refs', 'recompute', '--weights-b', str(w['tmp'] / 'b.pth'),
                     '--arch-b', ARCH_B) == 0
    s, d = summary(w, 'VOD-E943')
    assert s['status'] == 'complete' and s['result']['reused'] == {}
    mine = {(r['config'], r['image']): float(r['g']) for r in P.read_csv(d / 'per_image.csv')}
    theirs = {(r['config'], r['image']): float(r['g']) for r in P.read_csv(w['ref'] / 'per_image.csv')}
    assert all(mine[k] == pytest.approx(v, rel=1e-6, abs=1e-9) for k, v in theirs.items())
    # a greedy directory that does not reach a requested depth is refused
    assert probe_cli(w, 'VOD-E944', gdir, '--depths', '5,4,2') == 1


def test_probe_refuses_an_e006a_run_that_is_not_a_train_only_selection_on_these_weights(world, tmp_path):
    """Review regression: the selection check used to pass vacuously on a missing or empty frames.csv, ignored the
    buckets and never compared the DINOv2-L the greedy order was measured on."""
    import shutil
    w = world
    assert greedy_cli(w, 'VOD-E936') == 0
    _, gdir = summary(w, 'VOD-E936')
    args = PR.build_parser().parse_args(['probe', '--manifest', str(w['man']), '--tokens', '20', '--folds', '3'])
    probe = H.select_probe(w['man'], PR.probe_params(args))
    sha = {'l': T.sha256_file(w['tmp'] / 'l.pth')}
    ok = PR.check_greedy_run(gdir, probe, sha)
    assert ok['roles_ok'] and ok['buckets_ok'] and ok['weights_match'] and ok['greedy_frames'] == 4
    assert ok['shared_groups'] == [] and ok['criterion']['tap_norm'] == 'ln'

    def broken(name, edit):
        d = tmp_path / name
        shutil.copytree(gdir, d)
        edit(d)
        return d

    def rows(d, change):
        r = P.read_csv(d / 'frames.csv')
        r[0].update(change)
        P._write_table(d / 'frames.csv', r)

    def sha_of(d, value):
        env = json.loads((d / 'environment.json').read_text())
        env['weights']['dinov2_vitl14']['sha256'] = value
        (d / 'environment.json').write_text(json.dumps(env))

    def header_only(d):
        text = (d / 'frames.csv').read_text()
        (d / 'frames.csv').write_text(text.splitlines()[0] + '\n')
    probe_group = probe.items[0].frame
    cases = {'no_frames': (lambda d: (d / 'frames.csv').unlink(), 'roles_ok'),
             'empty_frames': (header_only, 'roles_ok'),
             'dev_role': (lambda d: rows(d, {'role': 'dev_select'}), 'roles_ok'),
             'dev_bucket': (lambda d: rows(d, {'bucket': 85}), 'buckets_ok'),
             'probe_group': (lambda d: rows(d, {'dataset': probe_group.dataset, 'group': probe_group.group}),
                             'shared_groups'),
             'other_weights': (lambda d: sha_of(d, '0' * 64), 'weights_match'),
             'no_weights': (lambda d: sha_of(d, None), 'weights_match')}
    def resumed(d, value):            # first invocation stopped before the weights; the resume recorded `value`
        env = json.loads((d / 'environment.json').read_text())
        (d / 'environment.resume1.json').write_text(json.dumps(env))
        env['weights'] = {}
        (d / 'environment.json').write_text(json.dumps(env))
        sha_of_resume = json.loads((d / 'environment.resume1.json').read_text())
        sha_of_resume['weights']['dinov2_vitl14']['sha256'] = value
        (d / 'environment.resume1.json').write_text(json.dumps(sha_of_resume))
    cases['mixed_weights'] = (lambda d: (d / 'environment.resume1.json').write_text(json.dumps(
        {'weights': {'dinov2_vitl14': {'sha256': '1' * 64}}})), 'weights_match')
    cases['resumed_other_weights'] = (lambda d: resumed(d, '2' * 64), 'weights_match')
    for name, (edit, flag) in cases.items():
        with pytest.raises(ValueError, match=flag):
            PR.check_greedy_run(broken(name, edit), probe, sha)
    ok2 = PR.check_greedy_run(broken('resumed_same_weights', lambda d: resumed(d, sha['l'])), probe, sha)
    assert ok2['weights_match'] and ok2['weights_l_sha256'] == sha['l']
    # through the CLI: the run fails before any trunk is probed (no per-image row)
    assert probe_cli(w, 'VOD-E945', tmp_path / 'other_weights') == 1
    s, d = summary(w, 'VOD-E945')
    assert s['status'] == 'failed' and 'weights_match' in s['result']['error']
    assert not P.read_csv(d / 'per_image.csv')


def test_probe_resume_keeps_the_rows_statistics_and_meta_of_the_first_invocation(world, monkeypatch):
    """Review regression: interrupted at the +w row, then --resume: only the +w row is computed, every per-image row is
    written once, and summary.json keeps the statistics record and the meta (chosen lambdas, grid-edge flags) of the
    D rows computed by the first invocation."""
    w = world
    assert greedy_cli(w, 'VOD-E937') == 0
    _, gdir = summary(w, 'VOD-E937')
    real = H.probe_g
    calls = []

    def stop_at_w(trunk, *a, **k):
        calls.append(trunk.spec.label)
        if trunk.spec.label.endswith('+w'):
            raise KeyboardInterrupt('test: stop at the +w row')
        return real(trunk, *a, **k)
    monkeypatch.setattr(H, 'probe_g', stop_at_w)
    assert probe_cli(w, 'VOD-E946', gdir) == 130
    s1, d = summary(w, 'VOD-E946')
    assert s1['status'] == 'interrupted' and len(calls) == 4
    first = {(r['config'], r['image']): r['g'] for r in P.read_csv(d / 'per_image.csv')}
    assert len(first) == 3 * 12 and json.loads((d / 'probe_meta.json').read_text())['stats']['n'] == 12
    calls.clear()
    monkeypatch.setattr(H, 'probe_g', lambda trunk, *a, **k: (calls.append(trunk.spec.label), real(trunk, *a, **k))[1])
    assert probe_cli(w, 'VOD-E946', gdir, '--resume') == 0
    s2, _ = summary(w, 'VOD-E946')
    res = s2['result']
    assert s2['status'] == 'complete' and calls == ['F9|svd2|i3split+w']
    rows = P.read_csv(d / 'per_image.csv')
    key = lambda r: (r['config'], r['image'])        # noqa: E731
    assert len(rows) == 4 * 12 and len({key(r) for r in rows}) == len(rows)
    assert all(first[key(r)] == r['g'] for r in rows if key(r) in first)
    assert set(res['meta']) == set(res['aliases'].values()) | {'F9|svd2|i3split+w'}
    assert all('lambda_at_grid_edge' in m for m in res['meta'].values())
    assert res['stats']['n'] == 12 and res['stats']['ids_sha256']
    # a further --resume of the complete run recomputes nothing and keeps the records
    calls.clear()
    assert probe_cli(w, 'VOD-E946', gdir, '--resume') == 0 and calls == []
    s3, _ = summary(w, 'VOD-E946')
    assert s3['result']['meta'].keys() == res['meta'].keys() and s3['result']['stats']['ids'] == res['stats']['ids']
    assert s3['result']['table']['G'] == res['table']['G']


def test_probe_flags_explicit_d_variants_as_unregistered_rows(world):
    """Review regression: --d-variants (hidden) rows bypass the E006a train-only selection check, so H6a / H6b read on
    them are flagged registered_d_rows=False instead of looking like the registered E006b reads."""
    w = world
    assert prune('probe', *w['common'], '--d-variants', 'S1,S1+2,S1+2+3', '--p1d-ref', str(w['ref']), '--depths',
                 '5,4,3', '--h6a-depth', '4', '--f9-rank', '2', '--folds', '3', '--draws', '200',
                 '--exp-id', 'VOD-E947') == 0
    s, _ = summary(w, 'VOD-E947')
    res = s['result']
    assert s['status'] == 'complete' and res['selection_check'] is None
    assert res['registered_d_rows'] is False and res['hypotheses']['registered_d_rows'] is False
    assert res['hypotheses']['H6a']['registered'] is False and 'registered' not in res['hypotheses']['H6b']
    assert 'NOT the registered' in res['hypotheses']['d_rows_source']


# ------------------------------------------------------------------------------------------------------------------
# ALG-4 (D-NSR): NSR, drop-set parsing, enumerate (surrogate), score (measurement), probe named rows and pair refs
# ------------------------------------------------------------------------------------------------------------------
def nsr_ref(c):
    return (1 - c * c) / (c * c)


def sets_arg(**sets):
    return ';'.join(f'{n}={",".join(map(str, d))}' for n, d in sets.items())


def score_cli(w, exp_id, *extra):
    return prune('score', *w['common'], '--n-images', '4', '--pool', '4', '--balance', '--exp-id', exp_id, *extra)


def test_nsr_definition_set_parsing_and_candidate_rule(tmp_path):
    assert PR.nsr(0.8) == pytest.approx(0.5625, rel=1e-12) and PR.nsr(0.6) == pytest.approx(16 / 9, rel=1e-12)
    assert PR.nsr(1.0) == 0.0 and PR.nsr(0.0) == PR.nsr(-0.3) == float('inf')
    assert list(PR.nsr_array([0.8, 0.0, -1.0])) == [pytest.approx(0.5625), float('inf'), float('inf')]
    # the module docstring's worked example: greedy D17 on the E006a frames (greedy.csv step 7 cosines)
    d17 = (0.8961282602784727, 0.9215136465257588, 0.843289623329235, 0.3351836406390969)
    assert [round(PR.nsr(c), 4) for c in d17] == [0.2453, 0.1776, 0.4062, 7.9009]
    assert sum(PR.nsr(c) for c in d17) == pytest.approx(8.730, abs=5e-4)
    sets, src = PR.parse_sets('nsr7=2,5,6;19,6,5')
    assert sets == [('nsr7', [2, 5, 6]), ('S19+6+5', [19, 6, 5])] and src['sets'] == ['nsr7=2,5,6', '19,6,5']
    assert PR.parse_sets(';'.join(src['sets']))[0] == sets               # the literal form round-trips
    f = tmp_path / 'x.sets'
    f.write_text('# a comment\na=1,2\n\nb=3,4;c=4,1  # tail comment\n')
    sets, src = PR.parse_sets(f'@{f}', need_names=True)
    assert [n for n, _ in sets] == ['a', 'b', 'c'] and src['file'] == str(f) and len(src['sha256']) == 64
    sets, src = PR.parse_sets(f'@{f};d=2,3')                             # a file plus literal sets
    assert [n for n, _ in sets] == ['a', 'b', 'c', 'd'] and len(src['files']) == 1
    assert PR.parse_sets(';'.join(src['sets']))[0] == sets
    with pytest.raises(ValueError, match='same blocks'):
        PR.parse_sets(f'@{f};2,1')                                      # a's blocks again
    for bad in ('', '1,x', 'a=', '1,1', 'a=1;a=2', '1,2;2,1', 'D17=1,2', 'L=1', 'F9=1', 'S1+2=1,2', '9a=1'):
        with pytest.raises(ValueError):
            PR.parse_sets(bad)
    with pytest.raises(ValueError, match='no name'):
        PR.parse_sets('1,2', need_names=True)
    PR.check_drop_sets([('a', [1, 4])], DEPTH)
    for bad in ([0, 1], [5], [1, 6]):                    # B0 and B5 (the last block of the tiny ViT) are always kept
        with pytest.raises(ValueError, match='always kept'):
            PR.check_drop_sets([('a', bad)], DEPTH)
    # --frames fid uses the fidelity-frame salt of widthprune plan (Amendment 10's 48 disjoint train frames)
    assert PR.HELDOUT_SALT == W.FID_SALT == 'vod1-wpfid'
    # ViT-L arithmetic refusal before any record (Amendment 6: k >= 7 meets the cap)
    ns = Namespace(arch_l=None, allow_over_cap=False, non_trunk=PR.NON_TRUNK, cap=PR.TOTAL_CAP)
    assert PR._early_sets(ns, '2,5,6,11,12,13,18', False, True)[0] == [('S2+5+6+11+12+13+18', [2, 5, 6, 11, 12, 13, 18])]
    with pytest.raises(ValueError, match='over the cap'):
        PR._early_sets(ns, '19,6,5,13,22,18', False, True)                  # D18: 255,933,327 > 248,176,158
    ns.allow_over_cap = True
    assert PR._early_sets(ns, '19,6,5,13,22,18', False, True)[0]
    with pytest.raises(ValueError, match='always kept'):
        PR._early_sets(ns, '0,5', False, True)                              # ViT-L: B0 and B23 are kept
    with pytest.raises(ValueError, match='always kept'):
        PR._early_sets(ns, '5,23', False, True)


def test_enumerate_is_the_additive_surrogate_and_feeds_score(world):
    """enumerate == an independent loop implementation of the synthesis toy (drop_nsr.py) on an E006a-format run; it
    reproduces its own inputs (singles, pairs with the first drop) and its .sets file drives `score`, whose
    measurement of every in-fit set equals the surrogate's input."""
    w = world
    assert greedy_cli(w, 'VOD-E970') == 0
    gs, gdir = summary(w, 'VOD-E970')
    assert prune('enumerate', '--greedy', str(gdir), '--k', '2', '--top', '6', '--exp-id', 'VOD-E971',
                 '--experiments-root', str(w['exp'])) == 0
    s, d = summary(w, 'VOD-E971')
    res = s['result']
    assert s['status'] == 'complete' and s['command'] == 'enumerate' and res['kind'] == 'SURROGATE'
    assert 'NOT MEASUREMENTS' in res['warning'] and res['n_subsets'] == 6 and res['c1'] == gs['result']['order'][0]
    assert 'research_reset.vodepth.prune enumerate' in (d / 'command.txt').read_text()
    assert json.loads((d / 'environment.json').read_text())['code_identity']
    # independent loop form of the toy's surrogate
    g = P.read_csv(gdir / 'greedy.csv')
    s1 = {int(r['candidate']): r for r in g if r['step'] == '1'}
    s2 = {int(r['candidate']): r for r in g if r['step'] == '2'}
    c1 = res['c1']
    N = {k: [nsr_ref(float(s1[k][f'cos{t}'])) for t in range(1, 5)] for k in s1}
    gam = {k: [nsr_ref(float(s2[k][f'cos{t}'])) - N[c1][t - 1] - N[k][t - 1] for t in range(1, 5)] for k in s2}

    def pred(S):
        tot = [sum(N[k][t] for k in S) for t in range(4)]
        if c1 in S:
            tot = [tot[t] + sum(gam[k][t] for k in S if k != c1) for t in range(4)]
        c = [1 / np.sqrt(1 + max(v, 0)) for v in tot]
        return dict(nsr_sum=sum(tot), nsr4=tot[3], rel_mean=float(np.mean([2 * (1 - x) for x in c])), tot=tot, cos=c)
    combos = list(itertools.combinations(range(1, DEPTH - 1), 2))
    rows = P.read_csv(d / 'enumerate.csv')
    assert len(rows) == 3 * 6 and all(r['kind'] == 'SURROGATE' and r['measured'] == 'False' for r in rows)
    for crit in PR.ENUM_CRITERIA:
        mine = [r for r in rows if r['criterion'] == crit]
        assert [tuple(int(b) for b in r['drops'].split(',')) for r in mine] == sorted(combos, key=lambda S: (
            pred(S)[crit], S))
        for r in mine:
            S = tuple(int(b) for b in r['drops'].split(','))
            p = pred(S)
            assert float(r[f'pred_{crit}']) == pytest.approx(p[crit], rel=1e-12, abs=1e-15)
            assert [float(r[f'pred_cos{t}']) for t in range(1, 5)] == pytest.approx(p['cos'], rel=1e-12)
            if c1 in S:         # in-fit: the surrogate returns the measured step-2 NSRs of {c1, k}
                k = (set(S) - {c1}).pop()
                assert [float(r[f'pred_nsr{t}']) for t in range(1, 5)] == pytest.approx(
                    [nsr_ref(float(s2[k][f'cos{t}'])) for t in range(1, 5)], rel=1e-9, abs=1e-12)
    cal = P.read_csv(d / 'calibration.csv')
    assert [int(r['k']) for r in cal] == [1, 2, 3] and [r['in_fit'] for r in cal] == ['True', 'True', 'False']
    for r in cal[:2]:
        assert float(r['pred_nsr_sum']) == pytest.approx(float(r['meas_nsr_sum']), rel=1e-9, abs=1e-12)
    assert res['greedy_set']['drops'] == ','.join(map(str, gs['result']['order'][:2]))
    assert set(res['greedy_set']['rank']) == set(PR.ENUM_CRITERIA)
    # the .sets file feeds `score` on the E006a frames: every in-fit set is measured exactly as E006a measured it
    text = (d / 'top_nsr_sum.sets').read_text()
    assert text.startswith('# SURROGATE PREDICTIONS, NOT MEASUREMENTS')
    assert score_cli(w, 'VOD-E972', '--frames', 'greedy', '--greedy', str(gdir), '--sets',
                     f'@{d / "top_nsr_sum.sets"}') == 0
    ss, sd = summary(w, 'VOD-E972')
    assert ss['status'] == 'complete' and ss['result']['sets_source']['file_sha256']
    sc = {r['name']: r for r in P.read_csv(sd / 'score.csv')}
    pr = {r['name']: r for r in rows if r['criterion'] == 'nsr_sum'}
    assert set(sc) == set(pr)
    for nm, r in sc.items():
        if c1 in {int(b) for b in r['drops'].split(',')}:
            assert float(r['nsr_sum']) == pytest.approx(float(pr[nm]['pred_nsr_sum']), rel=1e-9, abs=1e-12)
            assert float(r['e006a_max_abs_diff']) == 0.0


def test_enumerate_refuses_runs_without_step_2_or_with_non_train_frames(world, tmp_path):
    w = world
    assert greedy_cli(w, 'VOD-E973', '--max-k', '1') == 0
    _, g1 = summary(w, 'VOD-E973')
    before = sorted(p.name for p in w['exp'].iterdir())
    with pytest.raises(SystemExit, match='refused.*step 2'):
        prune('enumerate', '--greedy', str(g1), '--k', '2', '--experiments-root', str(w['exp']))
    assert sorted(p.name for p in w['exp'].iterdir()) == before                # nothing was written
    assert greedy_cli(w, 'VOD-E974') == 0
    _, g2 = summary(w, 'VOD-E974')
    bad = tmp_path / 'dev_frames'
    shutil.copytree(g2, bad)
    r = P.read_csv(bad / 'frames.csv')
    r[0]['role'] = 'dev_select'
    P._write_table(bad / 'frames.csv', r)
    before = sorted(p.name for p in w['exp'].iterdir())
    with pytest.raises(SystemExit, match='refused.*train-bucket'):
        prune('enumerate', '--greedy', str(bad), '--k', '2', '--experiments-root', str(w['exp']))
    assert sorted(p.name for p in w['exp'].iterdir()) == before                # nothing was written
    assert prune('enumerate', '--greedy', str(g2), '--k', '5', '--exp-id', 'VOD-E975',
                 '--experiments-root', str(w['exp'])) == 1                     # k > 4 candidates: failed, recorded
    s, _ = summary(w, 'VOD-E975')
    assert s['status'] == 'failed' and '--k 5' in s['result']['error']


def test_score_on_the_e006a_frames_reproduces_its_rows_and_ranks_by_nsr(world):
    w = world
    assert greedy_cli(w, 'VOD-E976') == 0
    gs, gdir = summary(w, 'VOD-E976')
    order = gs['result']['order']
    x = next(c for c in itertools.combinations(range(1, DEPTH - 1), 2) if order[0] not in c)     # never measured
    sets = sets_arg(p2=order[:2][::-1], p3=order[:3], x=x)        # p2 in reversed order: the same trunk as S<o1+o2>
    assert score_cli(w, 'VOD-E977', '--frames', 'greedy', '--greedy', str(gdir), '--sets', sets) == 0
    s, d = summary(w, 'VOD-E977')
    res = s['result']
    assert s['status'] == 'complete' and s['command'] == 'score' and res['frames'] == 'greedy'
    assert res['diagnostic_only'] and 'not registered' in res['registration']
    assert 'research_reset.vodepth.prune score' in (d / 'command.txt').read_text()
    frames = P.read_csv(d / 'frames.csv')
    assert [r['id'] for r in frames] == [r['id'] for r in P.read_csv(gdir / 'frames.csv')]
    assert all(r['role'] == 'train' and int(r['bucket']) <= 79 and r['use'] == 'greedy' for r in frames)
    assert res['subset']['labels_read'] is False and res['e006a']['greedy_frames_match'] is True
    # per-image values equal E006a's for the same drop sets, bit for bit (the trunk depends only on the set)
    gmap = {(frozenset(PR.drops_of(r['config'])), r['image']): r for r in P.read_csv(gdir / 'per_image.csv')}
    mine = P.read_csv(d / 'per_image.csv')
    assert len(mine) == 3 * 4 and {r['phase'] for r in mine} == {'score'}
    hits = 0
    for r in mine:
        m = gmap.get((frozenset(PR.drops_of(r['config'])), r['image']))
        if m is not None:
            hits += 1
            assert all(r[k] == m[k] for k in ('rel1', 'rel2', 'rel3', 'rel4', 'rel_mean', 'cos1', 'cos4', 'cls4'))
    assert hits == 2 * 4 and res['e006a_reproduction'] == {'p2': 0.0, 'p3': 0.0}
    sc = {r['name']: r for r in P.read_csv(d / 'score.csv')}
    assert sc['p2']['config'] == PR.variant_name(order[:2][::-1]) and sc['x']['e006a_step'] == ''
    assert int(sc['p2']['e006a_step']) == 2 and int(sc['p3']['e006a_step']) == 3
    full, block = T.plan_trunk_params(DIM, DEPTH, 0, 0, n_pos=17), 12 * DIM * DIM + 15 * DIM
    for r in sc.values():
        cos = [float(r[f'cos{t}']) for t in range(1, 5)]
        assert [float(r[f'nsr{t}']) for t in range(1, 5)] == pytest.approx([nsr_ref(c) for c in cos], rel=1e-12)
        assert float(r['nsr_sum']) == pytest.approx(sum(nsr_ref(c) for c in cos), rel=1e-12)
        assert r['meets_cap'] == 'True' and int(r['trunk_params']) == full - int(r['k']) * block
        assert int(r['total_params']) == int(r['trunk_params']) + PR.NON_TRUNK
        rows = [m for m in mine if m['config'] == r['config']]
        assert float(r['rel_mean']) == pytest.approx(np.mean([float(m['rel_mean']) for m in rows]), rel=1e-12)
    for crit in PR.ENUM_CRITERIA:
        want = sorted(sc, key=lambda n: (float(sc[n][crit]), tuple(sorted(int(b) for b in sc[n]['drops'].split(',')))))
        assert res['ranking'][crit] == want and res['best'][crit] == want[0]
        assert [int(sc[n][f'rank_{crit}']) for n in want] == [1, 2, 3]
    proto = json.loads((d / 'score_protocol.json').read_text())
    assert proto['hash'] == res['protocol_hash'] == PR.score_protocol_hash(proto['protocol'])
    assert proto['protocol']['images'] == [r['id'] for r in frames] and proto['protocol']['criterion'] == PR.SCORE_VERSION


def test_score_held_out_frames_paired_baseline_and_resume(world, monkeypatch):
    w = world
    assert greedy_cli(w, 'VOD-E978') == 0
    gs, gdir = summary(w, 'VOD-E978')
    order = gs['result']['order']
    x = next(c for c in itertools.combinations(range(1, DEPTH - 1), 2) if set(c) != set(order[:2]))
    sets = sets_arg(g=order[:2], x=x)
    common = ('--frames', 'fid', '--fid-n-images', '4', '--greedy', str(gdir), '--sets', sets, '--baseline', 'g',
              '--draws', '300')
    assert score_cli(w, 'VOD-E979', *common) == 0
    s, d = summary(w, 'VOD-E979')
    res = s['result']
    # the 4 train frames that are not E006a's, in widthprune plan's fidelity-frame order (salt vod1-wpfid)
    train = P.load_frames(w['man'], None, (0, 79), ['train'], None, P.SALT, None, [])
    gids = [r['id'] for r in P.read_csv(gdir / 'frames.csv')]
    want = [f.id for f in P.balanced_subset([f for f in train if f.id not in gids], 4, 'vod1-wpfid')]
    frames = P.read_csv(d / 'frames.csv')
    assert [r['id'] for r in frames] == want and not set(want) & set(gids) and len(want) == 4
    sub = res['subset']
    assert sub['fid_salt'] == 'vod1-wpfid' and sub['n_shared_groups'] == len(sub['shared_groups_with_greedy_frames'])
    sc = {r['name']: r for r in P.read_csv(d / 'score.csv')}
    assert sc['g']['e006a_step'] == '2' and not sc['g'].get('e006a_max_abs_diff')     # other frames: no reproduction
    # paired differences on the group bootstrap: recomputed here from per_image.csv
    rows = P.read_csv(d / 'per_image.csv')
    per = {(r['config'], r['image']): r for r in rows}
    ids = [r['id'] for r in frames]
    grp = [r['group'] for r in frames]
    fam = [r['dataset'] for r in frames]
    lab = {n: sc[n]['config'] for n in sc}
    cols = {f'{n}|{k}': np.array([float(per[(lab[n], i)][k]) for i in ids])
            for n in sc for k in ('cos1', 'cos2', 'cos3', 'cos4', 'rel_mean')}
    boot = P.group_bootstrap(grp, cols, 300, P.BOOT_SEED, strata=fam)
    nsum = {n: sum(nsr_ref(boot[f'{n}|cos{t}']) for t in range(1, 5)) for n in sc}
    pairs = {p['stat']: p for p in P.read_csv(d / 'paired.csv')}
    assert set(pairs) == set(PR.ENUM_CRITERIA) and all(p['x_name'] == 'x' and p['y_name'] == 'g'
                                                         for p in pairs.values())
    assert json.loads(pairs['nsr_sum']['ci']) == pytest.approx(P.ci(nsum['x'] - nsum['g']), rel=1e-12)
    assert json.loads(pairs['rel_mean']['ci']) == pytest.approx(
        P.ci(boot['x|rel_mean'] - boot['g|rel_mean']), rel=1e-12)
    for stat, p in pairs.items():
        assert float(p['point']) == pytest.approx(float(sc['x'][stat]) - float(sc['g'][stat]), rel=1e-12)
    # --fid-groups disjoint (unregistered): only frames of groups the E006a frames did not use
    ggroups = {(r['dataset'], r['group']) for r in P.read_csv(gdir / 'frames.csv')}
    free = [f for f in train if (f.dataset, f.group) not in ggroups]
    assert 0 < len(free) < 4 and sub['n_shared_groups'] > 0          # the synthetic cohort shares groups, as the real
    assert score_cli(w, 'VOD-E9A0', '--frames', 'fid', '--fid-groups', 'disjoint', '--fid-n-images', str(len(free)),
                     '--sets', sets) == 0
    s3, d3 = summary(w, 'VOD-E9A0')
    assert [r['id'] for r in P.read_csv(d3 / 'frames.csv')] == [f.id for f in P.balanced_subset(free, len(free),
                                                                                                 'vod1-wpfid')]
    assert s3['result']['subset']['n_shared_groups'] == 0 and s3['result']['subset']['fid_groups'] == 'disjoint'
    assert score_cli(w, 'VOD-E9A1', '--frames', 'fid', '--fid-groups', 'disjoint', '--fid-n-images',
                     str(len(free) + 1), '--sets', sets) == 1
    assert 'frames left' in summary(w, 'VOD-E9A1')[0]['result']['error']
    # cut after one image, then --resume: same values, every row once
    real = P._fidelity_phase

    def cut(run, phase, trunks, L, items, *a, **k):
        real(run, phase, trunks, L, items[:1], *a, **k)
        return False
    monkeypatch.setattr(P, '_fidelity_phase', cut)
    assert score_cli(w, 'VOD-E980', *common) == 0
    s2, d2 = summary(w, 'VOD-E980')
    assert s2['status'] == 'partial' and set(s2['result']['incomplete']) == {'g', 'x'}
    assert s2['result']['ranking'] == {c: [] for c in PR.ENUM_CRITERIA} and not s2['result']['complete']
    monkeypatch.setattr(P, '_fidelity_phase', real)
    with pytest.raises(SystemExit, match='different configuration'):
        score_cli(w, 'VOD-E980', *common[:-4], '--baseline', 'x', '--draws', '300', '--resume')
    assert score_cli(w, 'VOD-E980', *common, '--resume') == 0
    s2, d2 = summary(w, 'VOD-E980')
    assert s2['status'] == 'complete'
    rows2 = P.read_csv(d2 / 'per_image.csv')
    key = lambda r: (r['config'], r['image'])        # noqa: E731
    assert len(rows2) == len(rows) and len({key(r) for r in rows2}) == len(rows2)
    assert {key(r): r['rel_mean'] for r in rows2} == {key(r): r['rel_mean'] for r in rows}
    assert s2['result']['ranking'] == res['ranking'] and s2['result']['protocol_hash'] == res['protocol_hash']


@pytest.mark.parametrize('extra', [('--sets', '0,1'), ('--sets', '1,5'), ('--sets', '1,1'), ('--sets', '1,2;2,1'),
                                   ('--sets', 'x'), ('--sets', 'a=1;b=2', '--baseline', 'c'),
                                   ('--sets', '1', '--roles', 'dev_select'), ('--sets', '1', '--roles', 'train,final'),
                                   ('--sets', '1', '--bucket-range', '80-89'), ('--sets', '@/nonexistent/x.sets')])
def test_score_refuses_bad_sets_and_non_train_frames_before_writing(world, extra):
    w = world
    before = sorted(p.name for p in w['exp'].iterdir())
    with pytest.raises(SystemExit, match='refused'):
        score_cli(w, 'VOD-E981', *extra)
    assert sorted(p.name for p in w['exp'].iterdir()) == before                # nothing was written


def test_score_refuses_sets_over_the_measured_cap_unless_allowed(world):
    w = world
    full = T.plan_trunk_params(DIM, DEPTH, 0, 0, n_pos=17)
    block = 12 * DIM * DIM + 15 * DIM
    cap = ('--non-trunk', '0', '--cap', str(full - 2 * block))              # k >= 2 meets this cap
    assert score_cli(w, 'VOD-E982', '--sets', 'a=1,2;b=3', *cap) == 1
    s, d = summary(w, 'VOD-E982')
    assert s['status'] == 'failed' and 'over the cap' in s['result']['error'] and "'b: total" in s['result']['error']
    assert not P.read_csv(d / 'per_image.csv')                                  # refused before any image
    assert score_cli(w, 'VOD-E983', '--sets', 'a=1,2;b=3', *cap, '--allow-over-cap') == 0
    s, d = summary(w, 'VOD-E983')
    sc = {r['name']: r for r in P.read_csv(d / 'score.csv')}
    assert s['status'] == 'complete' and sc['a']['meets_cap'] == 'True' and sc['b']['meets_cap'] == 'False'
    assert int(sc['a']['trunk_params']) == full - 2 * block and int(sc['b']['trunk_params']) == full - block


def test_probe_named_sets_reuse_and_pair_with_a_reference_probe_run(world, monkeypatch):
    """--sets-named rows are computed like the D rows (the same set in another order gives the same per-image G),
    --pair-ref reuses a probe run's skip rows under an equal protocol hash (same per-image values, so the same paired
    CI as that run) and pairs the named row with the same-depth row; defaults are untouched (no 'alg4' record)."""
    w = world
    assert greedy_cli(w, 'VOD-E984') == 0
    gs, gdir = summary(w, 'VOD-E984')
    order = gs['result']['order']
    assert probe_cli(w, 'VOD-E985', gdir) == 0                                   # the E006b-like reference run
    sa, da = summary(w, 'VOD-E985')
    ra = sa['result']
    assert 'alg4' not in ra and json.loads((da / 'config.json').read_text())['f9w_row'] is True
    d4 = ra['aliases']['D4']
    x = next(c for c in itertools.combinations(range(1, DEPTH - 1), 2) if set(c) != set(order[:2]))
    label = PR.variant_name(x)
    calls = []
    real = H.probe_g
    monkeypatch.setattr(H, 'probe_g', lambda trunk, *a, **k: (calls.append(trunk.spec.label), real(trunk, *a, **k))[1])
    assert probe_cli(w, 'VOD-E986', gdir, '--depths', '4', '--no-f9w-row', '--sets-named', sets_arg(nsrx=x),
                     '--pair-ref', str(da)) == 0
    s, d = summary(w, 'VOD-E986')
    res = s['result']
    assert s['status'] == 'complete' and calls == [label]                       # D4 reused, no F9+w row
    alg = res['alg4']
    assert alg['named_rows'] == {'nsrx': label} and alg['named_rows_registered'] is False
    assert alg['pair_reused'] == {d4: d4} and alg['pair_targets'] == {label: [d4]} and alg['f9w_row'] is False
    assert alg['sources'][d4] == f'pair_ref:{da}' and alg['sources'][label] == 'computed'
    assert 'F9|svd2|i3split+w' in alg['pair_refs_ignored'] and alg['pair_refs'][0]['hash'] == res['protocol_hash']
    assert alg['named_params']['nsrx']['k'] == 2 and alg['named_params']['nsrx']['meets_cap'] is True
    rows = P.read_csv(d / 'per_image.csv')
    assert {r['config'] for r in rows} == {label} and {r['alias'] for r in rows} == {'nsrx'} and len(rows) == 12
    paired = {(p['x_alias'], p['y_alias']): p for p in res['paired']}
    assert set(paired) == {('D4', 'F9'), ('nsrx', 'F9'), ('nsrx', 'D4')}
    pa = {(p['x_alias'], p['y_alias']): p for p in ra['paired']}
    assert paired[('D4', 'F9')]['ci'] == pa[('D4', 'F9')]['ci'] and paired[('D4', 'F9')]['point'] == pa[
        ('D4', 'F9')]['point']
    G = res['table']['G']
    assert G[d4] == ra['table']['G'][d4]
    assert paired[('nsrx', 'D4')]['point'] == pytest.approx(G[label] - G[d4], rel=1e-9, abs=1e-12)
    assert res['hypotheses']['H6a']['d_row'] == d4 and 'not decided' in res['hypotheses']['H6b']['decision']
    probe_rows = {r['config']: r for r in P.read_csv(d / 'probe.csv')}
    assert probe_rows[d4]['source'] == f'pair_ref:{da}' and probe_rows[label]['alias'] == 'nsrx'
    # a named set equal to A's D3 in another order: computed here, the same per-image G as A's D3 row
    d3 = ra['aliases']['D3']
    calls.clear()
    assert prune('probe', *w['common'], '--p1d-ref', str(w['ref']), '--f9-rank', '2', '--folds', '3', '--draws',
                 '200', '--h6a-depth', '4', '--no-f9w-row', '--sets-named', sets_arg(z=PR.drops_of(d3)[::-1]),
                 '--exp-id', 'VOD-E987') == 0
    s3, d3dir = summary(w, 'VOD-E987')
    z = PR.variant_name(PR.drops_of(d3)[::-1])
    assert calls == [z] and s3['result']['aliases'] == {} and s3['result']['alg4']['named_rows'] == {'z': z}
    a_rows = {r['image']: float(r['g']) for r in P.read_csv(da / 'per_image.csv') if r['config'] == d3}
    z_rows = {r['image']: float(r['g']) for r in P.read_csv(d3dir / 'per_image.csv') if r['config'] == z}
    assert z_rows.keys() == a_rows.keys() and all(z_rows[i] == pytest.approx(v, rel=1e-12) for i, v in a_rows.items())
    # with --pair-ref the same set is reused from A instead (matched by set, not label); explicit --pair-with by A's
    # alias, with no D rows here
    calls.clear()
    assert prune('probe', *w['common'], '--p1d-ref', str(w['ref']), '--f9-rank', '2', '--folds', '3', '--draws',
                 '200', '--h6a-depth', '4', '--no-f9w-row', '--sets-named', sets_arg(z=PR.drops_of(d3)[::-1]),
                 '--pair-ref', str(da), '--pair-with', 'D4', '--exp-id', 'VOD-E988') == 0
    s4, _ = summary(w, 'VOD-E988')
    r4 = s4['result']
    assert calls == [] and r4['alg4']['pair_reused'] == {z: d3} and r4['alg4']['pair_targets'] == {z: [d4]}
    assert {(p['x_alias'], p['y_alias']) for p in r4['paired']} == {('z', 'F9'), ('z', 'D4@ref')}
    assert r4['table']['G'][z] == ra['table']['G'][d3] and r4['hypotheses']['H6a']['decision'].startswith('not decided')


def test_probe_alg4_refusals_hash_check_sets_source_and_old_config_resume(world, tmp_path):
    w = world
    assert greedy_cli(w, 'VOD-E989') == 0
    gs, gdir = summary(w, 'VOD-E989')
    order = gs['result']['order']
    assert probe_cli(w, 'VOD-E990', gdir) == 0
    sa, da = summary(w, 'VOD-E990')
    x = next(c for c in itertools.combinations(range(1, DEPTH - 1), 2) if set(c) != set(order[:2]))
    before = sorted(p.name for p in w['exp'].iterdir())
    for extra in (('--sets-named', '0,1'), ('--sets-named', 'a=0,1'), ('--sets-named', 'a=1,5'),
                  ('--sets-named', 'D4=1,3'), ('--sets-named', 'a=1,2;b=2,1'), ('--sets-from', str(da))):
        with pytest.raises(SystemExit, match='prune probe refused'):
            probe_cli(w, 'VOD-E991', gdir, *extra)
    assert sorted(p.name for p in w['exp'].iterdir()) == before
    # a named set with the blocks of a D row: failed before any row
    assert probe_cli(w, 'VOD-E992', gdir, '--sets-named', sets_arg(a=order[:2][::-1])) == 1
    s, d = summary(w, 'VOD-E992')
    assert s['status'] == 'failed' and 'same blocks' in s['result']['error'] and not P.read_csv(d / 'per_image.csv')
    # --pair-ref under another protocol hash: refused
    bad = tmp_path / 'other_hash'
    shutil.copytree(da, bad)
    rec = json.loads((bad / 'probe_protocol.json').read_text())
    rec['hash'] = '0' * 64
    (bad / 'probe_protocol.json').write_text(json.dumps(rec))
    assert probe_cli(w, 'VOD-E993', gdir, '--depths', '4', '--sets-named', sets_arg(nsrx=x), '--pair-ref',
                     str(bad)) == 1
    s, d = summary(w, 'VOD-E993')
    assert s['status'] == 'failed' and 'protocol hash' in s['result']['error'] and not P.read_csv(d / 'per_image.csv')
    # an unknown --pair-with row: refused
    assert probe_cli(w, 'VOD-E994', gdir, '--depths', '4', '--sets-named', sets_arg(nsrx=x), '--pair-ref', str(da),
                     '--pair-with', 'D9') == 1
    assert 'no such row' in summary(w, 'VOD-E994')[0]['result']['error']
    # --sets-from: the named set must have a complete measurement in a train-only score run on these weights
    assert score_cli(w, 'VOD-E995', '--frames', 'fid', '--fid-n-images', '4', '--sets', sets_arg(nsrx=x)) == 0
    _, sdir = summary(w, 'VOD-E995')
    assert probe_cli(w, 'VOD-E996', gdir, '--depths', '4', '--no-f9w-row', '--sets-named', sets_arg(nsrx=x),
                     '--sets-from', str(sdir), '--pair-ref', str(da)) == 0
    chk = summary(w, 'VOD-E996')[0]['result']['alg4']['sets_check']
    assert chk['roles_ok'] and chk['buckets_ok'] and chk['weights_match'] and chk['score_frames'] == 'fid'
    assert float(chk['measured']['nsrx']['nsr_sum']) > 0
    y = next(c for c in itertools.combinations(range(1, DEPTH - 1), 2) if set(c) not in (set(x), set(order[:2])))
    assert probe_cli(w, 'VOD-E997', gdir, '--depths', '4', '--no-f9w-row', '--sets-named', sets_arg(nsry=y),
                     '--sets-from', str(sdir)) == 1
    assert 'no complete measurement' in summary(w, 'VOD-E997')[0]['result']['error']
    dev = tmp_path / 'dev_score'
    shutil.copytree(sdir, dev)
    r = P.read_csv(dev / 'frames.csv')
    r[0]['role'] = 'dev_select'
    P._write_table(dev / 'frames.csv', r)
    assert probe_cli(w, 'VOD-E998', gdir, '--depths', '4', '--no-f9w-row', '--sets-named', sets_arg(nsrx=x),
                     '--sets-from', str(dev)) == 1
    assert 'roles_ok' in summary(w, 'VOD-E998')[0]['result']['error']
    # a probe run whose config.json predates the ALG-4 options resumes (they ran with their defaults)
    cfg = json.loads((da / 'config.json').read_text())
    for k in ('sets_named', 'sets_from', 'pair_ref', 'pair_with', 'f9w_row'):
        cfg.pop(k)
    (da / 'config.json').write_text(json.dumps(cfg))
    assert probe_cli(w, 'VOD-E990', gdir, '--resume') == 0
    assert summary(w, 'VOD-E990')[0]['status'] == 'complete'
    with pytest.raises(SystemExit, match=r"different configuration: \['f9w_row'\]"):
        probe_cli(w, 'VOD-E990', gdir, '--resume', '--no-f9w-row')


# ------------------------------------------------------------------------------------------------------------------
# Review fixes (track B review)
# ------------------------------------------------------------------------------------------------------------------
def test_score_resume_refuses_other_weights_frames_or_protocol_and_keeps_the_first_records(world, monkeypatch):
    """Review fix: `score --resume` reused the rows of an earlier invocation whatever DINOv2-L or frames it ran on (the
    config check compares arguments, not the weights' sha256 or the manifest), overwrote frames.csv and
    score_protocol.json and reported a complete run mixing two protocols. Now a resume whose images, DINOv2-L sha256
    or protocol hash differ from the recorded ones is refused before any record of the earlier invocation changes
    (summary.refused<t>.json, as widthprune)."""
    w = world
    sets = sets_arg(a=[1, 2], b=[3])
    real = P._fidelity_phase

    def cut(run, phase, trunks, L, items, *a, **k):
        real(run, phase, trunks, L, items[:1], *a, **k)
        return False
    monkeypatch.setattr(P, '_fidelity_phase', cut)
    assert score_cli(w, 'VOD-E9C0', '--sets', sets) == 0
    s1, d = summary(w, 'VOD-E9C0')
    assert s1['status'] == 'partial'
    monkeypatch.setattr(P, '_fidelity_phase', real)
    keep = {f: (d / f).read_bytes() for f in ('summary.json', 'frames.csv', 'per_image.csv', 'score_protocol.json')}

    def unchanged():
        return all((d / f).read_bytes() == b for f, b in keep.items())
    # 1. other DINOv2-L weights at the same path (identical config.json)
    lpth = w['tmp'] / 'l.pth'
    orig = lpth.read_bytes()
    torch.save(TH.tiny_vit(seed=123, dtype=torch.float32).state_dict(), lpth)
    assert score_cli(w, 'VOD-E9C0', '--sets', sets, '--resume') == 1
    def last_refusal():
        return json.loads(max(d.glob('summary.refused*.json'), key=lambda p: p.stat().st_mtime_ns).read_text())
    assert unchanged()
    r = last_refusal()
    assert r['status'] == 'resume_refused' and 'weights_l_sha256' in r['result']['error']
    lpth.write_bytes(orig)
    # 2. other frames (a selected train frame left the manifest): refused before frames.csv is rewritten
    lines = w['man'].read_text().splitlines()
    first = P.read_csv(d / 'frames.csv')[0]['id']
    w['man'].write_text('\n'.join(x for x in lines if json.loads(x)['id'] != first))
    assert score_cli(w, 'VOD-E9C0', '--sets', sets, '--resume') == 1
    assert unchanged() and "['images']" in last_refusal()['result']['error']
    w['man'].write_text('\n'.join(lines))
    # 3. any other protocol change (here the criterion version): the recorded hash differs
    monkeypatch.setattr(PR, 'SCORE_VERSION', 'alg4-nsr-v1-changed')
    assert score_cli(w, 'VOD-E9C0', '--sets', sets, '--resume') == 1
    assert unchanged() and "differing keys ['criterion']" in last_refusal()['result']['error']
    monkeypatch.setattr(PR, 'SCORE_VERSION', 'alg4-nsr-v1')
    # the matching resume still completes, every row once
    assert score_cli(w, 'VOD-E9C0', '--sets', sets, '--resume') == 0
    s2, _ = summary(w, 'VOD-E9C0')
    rows = P.read_csv(d / 'per_image.csv')
    assert s2['status'] == 'complete' and s2['result']['protocol_hash'] == s1['result']['protocol_hash']
    assert len(rows) == 2 * 4 and len({(r['config'], r['image']) for r in rows}) == len(rows)


@pytest.mark.parametrize('cmd,extra', [
    ('score', ('--sets', 'a=1,2', '--fid-groups', 'disjoint')),           # --frames greedy is the default
    ('score', ('--sets', 'a=1,2', '--frames', 'greedy', '--fid-n-images', '3')),
    ('score', ('--sets', 'a=1,2', '--frames', 'greedy', '--fid-salt', 'other')),
    ('probe', ('--pair-with', 'D4')),                                       # no --sets-named rows to pair
])
def test_options_that_would_silently_do_nothing_are_refused_before_writing(world, cmd, extra):
    """Review fix: --fid-groups / --fid-n-images / --fid-salt with --frames greedy (the default) and --pair-with
    without --sets-named were accepted and ignored: `score --fid-groups disjoint` without --frames fid scored the
    E006a selection frames themselves under a held-out-sounding name."""
    w = world
    before = sorted(p.name for p in w['exp'].iterdir())
    with pytest.raises(SystemExit, match='refused'):
        if cmd == 'score':
            score_cli(w, 'VOD-E9C1', *extra)
        else:
            prune('probe', *w['common'], '--p1d-ref', str(w['ref']), '--f9-rank', '2', '--folds', '3', '--draws',
                  '200', '--d-variants', 'S1,S1+2', '--depths', '5,4', *extra, '--exp-id', 'VOD-E9C1')
    assert sorted(p.name for p in w['exp'].iterdir()) == before                # nothing was written


def test_enumerate_refuses_a_top_below_1_before_writing(world):
    """Review fix: --top -2 wrote every subset but the last two of each ranking (status complete) and --top 0 failed
    with an IndexError after the directory was created; both are now refused before any record."""
    w = world
    assert greedy_cli(w, 'VOD-E9C2') == 0
    _, g = summary(w, 'VOD-E9C2')
    before = sorted(p.name for p in w['exp'].iterdir())
    for top in ('-2', '0'):
        with pytest.raises(SystemExit, match='refused.*--top'):
            prune('enumerate', '--greedy', str(g), '--k', '2', '--top', top, '--experiments-root', str(w['exp']))
    assert sorted(p.name for p in w['exp'].iterdir()) == before                # nothing was written


def test_an_alg4_probe_run_does_not_present_its_hypothesis_reads_as_the_registered_e006b_reads(world):
    """Review fix: a probe run with ALG-4 options (here --sets-named with D4 reused from the E006b-like run through
    --pair-ref) wrote registration 'VOD-PREREG Amendment 6 (E006b)' and H6a registered True, so its re-read of H6a
    (the same rows as the registered run) looked like a second registered read. A default run is unchanged."""
    w = world
    assert greedy_cli(w, 'VOD-E9C3') == 0
    gs, gdir = summary(w, 'VOD-E9C3')
    order = gs['result']['order']
    assert probe_cli(w, 'VOD-E9C4', gdir) == 0
    ra = summary(w, 'VOD-E9C4')[0]['result']
    assert ra['registration'] == 'VOD-PREREG Amendment 6 (E006b)' and ra['hypotheses']['H6a']['registered'] is True
    x = next(c for c in itertools.combinations(range(1, DEPTH - 1), 2) if set(c) != set(order[:2]))
    _, da = summary(w, 'VOD-E9C4')
    assert probe_cli(w, 'VOD-E9C5', gdir, '--depths', '4', '--no-f9w-row', '--sets-named', sets_arg(nsrx=x),
                     '--pair-ref', str(da)) == 0
    res = summary(w, 'VOD-E9C5')[0]['result']
    assert res['registration'].startswith('NOT registered') and res['diagnostic_only'] is True
    h = res['hypotheses']['H6a']
    assert h['registered'] is False and 'not an independent' in h['note']
    assert h['diff'] == ra['hypotheses']['H6a']['diff'] and h['diff_ci'] == ra['hypotheses']['H6a']['diff_ci']
    assert res['registered_d_rows'] is True                     # the D rows are still the checked E006a prefixes
