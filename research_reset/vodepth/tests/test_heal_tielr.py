"""heal.py --tie-lr (heal.py docstring "Per-group learning rate"): tiny CPU models, the worlds of test_heal and
test_heal_x. No real weights, downloads, MPS or real data.

Run: source /Users/Shared/Code/Globals/globalEnv/bin/activate && python -m pytest
     research_reset/vodepth/tests/test_heal_tielr.py -q
"""
import hashlib
import json
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_heal as TH  # noqa: E402  (tiny models and the heal CLI helpers)
import test_heal_x as TX  # noqa: E402  (the tiny layout-X world)
from test_headfit import hw  # noqa: E402,F401  (fixture)
from test_scalefit import sw  # noqa: E402,F401  (fixture)
from test_heal import world  # noqa: E402,F401  (fixture)
from test_heal_x import xw  # noqa: E402,F401  (fixture)
from research_reset.vodepth import heal as H  # noqa: E402
from research_reset.vodepth import p1 as P  # noqa: E402
from research_reset.vodepth import widthprune as WP  # noqa: E402

LR, TIE = 1e-3, 2e-4                    # --lr of test_heal._heal / _mheal
FAST = ('--no-grad-check', '--no-probe-reads')


def _record_groups(monkeypatch):
    """Per optimiser step: [(lr, lr_mult or None, n tensors)] of every AdamW group, as the step sees them."""
    seen = []
    real = torch.optim.AdamW.step

    def step(self, *a, **k):
        seen.append([(g['lr'], g.get('lr_mult'), len(g['params'])) for g in self.param_groups])
        return real(self, *a, **k)
    monkeypatch.setattr(torch.optim.AdamW, 'step', step)
    return seen


def _json(path):
    return json.loads(Path(path).read_text())


def _u(w, name, u):
    return torch.load(str(w['tmp'] / 'ckpt' / name / f'u{u:04d}.pt'), map_location='cpu', weights_only=True)


def _nonzero_b_pairs(trainable):
    """The closed-form LoRA names of a u0 checkpoint's trainable tensors, derived independently of heal."""
    b = [n for n, v in trainable.items() if n.endswith('.lora_B') and v.abs().sum() > 0]
    return sorted(b + [n[:-1] + 'A' for n in b])


def test_default_path_has_one_group_and_records_nothing_new(world, monkeypatch):
    w = world
    seen = _record_groups(monkeypatch)
    rc, d = TH._heal(w, 'VOD-E9T0', *FAST, '--updates', '6', '--reads', '0,6', '--warmup', '4')
    assert rc == 0
    n = len(_u(w, 'VOD-E9T0', 0)['trainable'])
    assert seen == [[(H.lr_at(u, LR, 4), None, n)] for u in range(1, 7)]
    cfg, s, lat = _json(d / 'config.json'), TH._summary(d), TH._latest(w, 'VOD-E9T0')
    for doc in (cfg, s, lat['meta'], s['model']):
        assert 'tie_lr' not in doc and 'tie_group' not in doc
    assert len(lat['optimizer']['param_groups']) == 1 and 'lr_mult' not in lat['optimizer']['param_groups'][0]
    base = ['run', '--exp-dir', 'x', '--manifest', 'm']
    plain = H.core_config(H.build_parser().parse_args(base))
    assert 'tie_lr' not in plain
    tied = H.core_config(H.build_parser().parse_args(base + ['--tie-lr', '4e-6']))
    assert tied == dict(plain, tie_lr=4e-6)


def test_tied_student_groups_lrs_record_and_trainable_count(world, monkeypatch, capsys):
    w = world
    rc, d0 = TH._heal(w, 'VOD-E9T1', *FAST, '--updates', '6', '--reads', '0,6', '--warmup', '4')
    assert rc == 0
    seen = _record_groups(monkeypatch)
    capsys.readouterr()
    rc, d = TH._heal(w, 'VOD-E9T2', *FAST, '--updates', '6', '--reads', '0,6', '--warmup', '4', '--tie-lr', str(TIE))
    out = capsys.readouterr().out
    assert rc == 0
    u0, u0p = _u(w, 'VOD-E9T2', 0), _u(w, 'VOD-E9T1', 0)
    tie = _nonzero_b_pairs(u0['trainable'])
    base = sorted(set(u0['trainable']) - set(tie))
    assert tie == sorted(n for n in u0['trainable'] if n.rsplit('.', 1)[-1] in ('lora_A', 'lora_B'))
    assert all(n.rsplit('.', 1)[-1] in ('bias', 'weight', 'gamma') for n in base)
    assert any('norm1' in n for n in base) and any(n.endswith('ls1.gamma') for n in base)
    assert any(n.endswith('qkv.bias') for n in base)
    s, s0 = TH._summary(d), TH._summary(d0)
    rec = s['tie_group']
    assert rec['names'] == tie and rec == u0['meta']['tie_group'] == _json(d / 'config.json')['tie_group']
    assert s['tie_lr'] == u0['meta']['tie_lr'] == _json(d / 'config.json')['tie_lr'] == TIE
    assert rec['sha256'] == hashlib.sha256('\n'.join(tie).encode()).hexdigest()
    assert rec['tensors'] == dict(base=len(base), tie=len(tie))
    n_tie = sum(u0['trainable'][n].numel() for n in tie)
    n_base = sum(u0['trainable'][n].numel() for n in base)
    assert rec['params'] == dict(base=n_base, tie=n_tie)
    assert f'param groups: base {n_base} params lr x1, tie {n_tie} params lr x{TIE / LR:g}' in out
    mult = TIE / LR
    assert seen == [[(H.lr_at(u, LR, 4) * 1.0, 1.0, len(base)), (H.lr_at(u, LR, 4) * mult, mult, len(tie))]
                    for u in range(1, 7)]
    assert [float(r['lr']) for r in P.read_csv(d / 'train_log.csv')] == [H.lr_at(u, LR, 4) for u in range(1, 7)]
    # same trainable set and starting point as without --tie-lr
    assert s['model']['trainable'] == s0['model']['trainable'] == n_base + n_tie
    assert set(u0['trainable']) == set(u0p['trainable'])
    assert all(torch.equal(u0['trainable'][n], u0p['trainable'][n]) for n in u0p['trainable'])


def test_tie_lr_equal_to_lr_trains_like_one_group(world):
    """Two groups with mult 1 give the one-group run's weights (the split itself changes nothing)."""
    w = world
    assert TH._heal(w, 'VOD-E9T3', *FAST)[0] == 0
    assert TH._heal(w, 'VOD-E9T4', *FAST, '--tie-lr', str(LR))[0] == 0
    a, b = _u(w, 'VOD-E9T3', 4)['trainable'], _u(w, 'VOD-E9T4', 4)['trainable']
    assert all(torch.equal(a[n], b[n]) for n in a)


class _Pair(nn.Module):
    def __init__(self, b):
        super().__init__()
        self.lora_A, self.lora_B = nn.Parameter(torch.ones(2, 3)), nn.Parameter(torch.full((4, 2), b))
        self.bias = nn.Parameter(torch.ones(4))


def test_membership_of_a_mixed_module_tree_and_the_record_outlives_b():
    m = nn.ModuleDict(dict(fresh=_Pair(0.0), tied=_Pair(0.0), frozen=_Pair(1.0), norm=nn.LayerNorm(3)))
    with torch.no_grad():
        m['tied'].lora_B[1, 0] = 1e-30                      # any non-zero entry
    m['frozen'].requires_grad_(False)
    names = H.tie_group_names(m)
    assert names == ['tied.lora_A', 'tied.lora_B']
    rec = H.tie_group_record(m, names)
    assert rec['params'] == dict(base=4 + 6 + 8 + 4 + 3 + 3, tie=6 + 8)
    with torch.no_grad():                                   # "trained": B no longer tells the groups apart
        m['fresh'].lora_B.fill_(1.0)
        m['tied'].lora_B.zero_()
    groups = H.tie_param_groups(m, rec['names'], 1e-3, 0.25)
    ids = {id(p): n for n, p in m.named_parameters()}
    order = [n for n, p in m.named_parameters() if p.requires_grad]
    assert [[ids[id(p)] for p in g['params']] for g in groups] == \
        [[n for n in order if n not in names], [n for n in order if n in names]]
    assert [(g['lr'], g['lr_mult']) for g in groups] == [(1e-3, 1.0), (2.5e-4, 0.25)]
    with pytest.raises(ValueError, match='tie group is empty'):
        H.tie_group_record(m, [])
    with pytest.raises(ValueError, match='not trainable'):
        H.tie_group_record(m, ['frozen.lora_A'])


@pytest.mark.parametrize('bad', ['0', '-1e-6', 'nan', 'inf'])
def test_a_bad_tie_lr_is_refused_before_anything_is_written(world, bad):
    with pytest.raises(SystemExit, match='--tie-lr must be a finite number > 0'):
        TH._heal(world, 'VOD-E9T5', f'--tie-lr={bad}')
    assert not (world['exp'] / 'VOD-E9T5').exists()


@pytest.mark.parametrize('lr', ['0', '-1e-3', 'nan'])
def test_tie_lr_needs_a_positive_lr_to_be_a_multiple_of(world, lr):
    with pytest.raises(SystemExit, match='--lr must be > 0'):
        TH._heal(world, 'VOD-E9TL', '--tie-lr', str(TIE), f'--lr={lr}')
    assert not (world['exp'] / 'VOD-E9TL').exists()


def test_closure_read_of_a_tied_run_leaves_its_config_alone(world):
    """heal closure re-reads the run's config.json (tie_lr and the tie_group record included) and writes nothing back."""
    w = world
    rc, d = TH._heal(w, 'VOD-E9TC', *FAST, '--tie-lr', str(TIE))
    assert rc == 0
    before = (d / 'config.json').read_bytes()
    argv = ['heal', 'closure', '--exp-dir', str(d), '--ckpt', str(w['tmp'] / 'ckpt' / 'VOD-E9TC' / 'u0004.pt')]
    assert H.main(len(argv), *argv) == 0
    assert (d / 'config.json').read_bytes() == before
    out = next((d / 'closure_reads').iterdir())
    assert _json(out / 'summary.json')['status'] == 'complete'


def test_layout_w_has_no_tie_group_and_is_refused(world):
    w = world
    argv = ['widthprune', 'plan', '--manifest', str(w['man']), '--tokens', '20', '--device', 'cpu', '--weights-l',
            str(w['tmp'] / 'l.pth'), '--arch-l', TH.ARCH, '--min-free-pct', '-1', '--max-swap-growth-mib', '-1',
            '--experiments-root', str(w['exp']), '--n-images', '4', '--pool', '4', '--balance', '--fid-n-images', '2',
            '--keep', str(TH.W_KEEP), '--exp-id', 'VOD-E969', '--name', 'wplan']
    assert WP.main(len(argv), *argv) == 0
    rc, d = TH._heal(w, 'VOD-E9T6', *FAST, '--layout', 'W', '--width-plan', str(w['exp'] / 'VOD-E969_wplan'),
                     '--tie-lr', str(TIE))
    s = TH._summary(d)
    assert rc == 1 and s['status'] == 'failed' and 'tie group is empty' in s['error']
    assert s['updates_done'] == 0 and not (d / 'checkpoints.csv').exists()


def test_resume_uses_the_record_and_refuses_another_tie_lr_or_membership(world):
    w = world
    tie = ('--tie-lr', str(TIE))
    assert TH._heal(w, 'VOD-E9T7', *FAST, *tie)[0] == 0
    rc, d = TH._heal(w, 'VOD-E9T8', *FAST, *tie, '--stop-after-updates', '3')
    assert rc == 130
    rec = _json(d / 'config.json')['tie_group']
    for extra in ((), ('--tie-lr', '1e-4')):
        with pytest.raises(SystemExit, match=r"different configuration: \['tie_lr'\]"):
            TH._heal(w, 'VOD-E9T8', *FAST, *extra, '--resume')
    assert _json(d / 'config.json')['tie_group'] == rec
    # a config record with another membership
    cfg_path = d / 'config.json'
    good_cfg = cfg_path.read_text()
    cfg = json.loads(good_cfg)
    names = cfg['tie_group']['names'][2:]
    cfg['tie_group'].update(names=names, sha256=hashlib.sha256('\n'.join(names).encode()).hexdigest())
    cfg_path.write_text(json.dumps(cfg))
    rc, _ = TH._heal(w, 'VOD-E9T8', *FAST, *tie, '--resume')
    assert rc == 1 and 'tie group membership' in TH._summary(d)['error']
    # names edited under the right sha256: the list the groups would be built from must itself hash to that sha256
    cfg = json.loads(good_cfg)
    cfg['tie_group']['names'] = names
    cfg_path.write_text(json.dumps(cfg))
    rc, _ = TH._heal(w, 'VOD-E9T8', *FAST, *tie, '--resume')
    assert rc == 1 and 'tie group membership' in TH._summary(d)['error']
    cfg = json.loads(good_cfg)                              # right names, a sha256 that is not theirs
    cfg['tie_group']['sha256'] = '0' * 64
    cfg_path.write_text(json.dumps(cfg))
    rc, _ = TH._heal(w, 'VOD-E9T8', *FAST, *tie, '--resume')
    assert rc == 1 and 'tie group membership' in TH._summary(d)['error']
    cfg_path.write_text(good_cfg)
    # a checkpoint that recorded another tie_lr, another membership, or none (its sha256 row updated to match)
    latest, table = w['tmp'] / 'ckpt' / 'VOD-E9T8' / 'latest.pt', d / 'checkpoints.csv'
    good, good_table = latest.read_bytes(), table.read_text()
    edits = [(dict(tie_lr=1e-4), 'recorded tie_lr 0.0001'),
             (dict(tie_group=dict(rec, names=names)), 'tie group membership'),
             (dict(tie_group=dict(rec, sha256='0' * 64)), 'tie group membership'),
             (dict(tie_lr=None, tie_group=None), 'recorded tie_lr None')]
    for edit, why in edits:
        obj = torch.load(str(latest), map_location='cpu', weights_only=True)
        obj['meta'].update(edit)
        torch.save(obj, latest)
        table.write_text(good_table.replace(hashlib.sha256(good).hexdigest(), H.sha256_file(latest)))
        rc, _ = TH._heal(w, 'VOD-E9T8', *FAST, *tie, '--resume')
        assert rc == 1 and why in TH._summary(d)['error'], TH._summary(d)['error']
        latest.write_bytes(good)
        table.write_text(good_table)
    rc, _ = TH._heal(w, 'VOD-E9T8', *FAST, *tie, '--resume')
    s = TH._summary(d)
    assert rc == 0 and s['updates_done'] == 4 and s['tie_group'] == rec == _json(d / 'config.json')['tie_group']
    a, b = TH._latest(w, 'VOD-E9T7'), TH._latest(w, 'VOD-E9T8')
    assert all(torch.equal(a['trainable'][n], b['trainable'][n]) for n in a['trainable'])
    assert a['optimizer']['param_groups'] == b['optimizer']['param_groups']
    sa, sb = a['optimizer']['state'], b['optimizer']['state']
    assert set(sa) == set(sb) and all(torch.equal(sa[k][f], sb[k][f]) for k in sa for f in ('exp_avg', 'exp_avg_sq'))


def test_resume_of_an_untied_run_refuses_tie_lr(world):
    w = world
    assert TH._heal(w, 'VOD-E9T9', *FAST, '--stop-after-updates', '2')[0] == 130
    with pytest.raises(SystemExit, match=r"different configuration: \['tie_lr'\]"):
        TH._heal(w, 'VOD-E9T9', *FAST, '--tie-lr', str(TIE), '--resume')


def test_layout_x_puts_zero_b_adapters_in_base_and_resumes_bit_exact(xw, monkeypatch):  # noqa: F811
    """The merged student the option is for: closed-form tie factors and fresh zero-B adapters. After 2 updates the
    adapters' B is non-zero, and the resumed run still has them in 'base' (membership from the record)."""
    w = xw
    hy = TX._hyb(w, monkeypatch)
    args = (hy['spec'], hy['ref'], '--adapter-rank', '2', '--tie-lr', str(TIE))
    got = TX._capture(monkeypatch)
    seen = _record_groups(monkeypatch)
    rc, d = TX._xrun(w, 'VOD-E9TX1', *args)
    s = TH._summary(d)
    assert rc == 0 and s['status'] == 'complete', s.get('error')
    u0 = TX._ckpt(w, 'VOD-E9TX1', 'u0000.pt')['trainable']
    tie = s['tie_group']['names']
    assert tie == _nonzero_b_pairs(u0)
    ads = {id(p) for m in got[-1].student.modules() if isinstance(m, H.AdapterLinear) for p in (m.lora_A, m.lora_B)}
    adapters = [n for n, p in got[-1].student.named_parameters() if id(p) in ads]
    assert len(adapters) == 12 and not set(adapters) & set(tie)
    c = s['model']['x']['counts']
    assert s['tie_group']['params'] == dict(base=c['vectors'] + 2 * c['P'], tie=c['tie_lora'])
    u3 = TX._ckpt(w, 'VOD-E9TX1', 'u0003.pt')['trainable']
    assert any(u3[n].abs().sum() > 0 for n in adapters if n.endswith('lora_B'))
    mult = TIE / LR
    assert [[g[:2] for g in step] for step in seen] == \
        [[(H.lr_at(u, LR, 2), 1.0), (H.lr_at(u, LR, 2) * mult, mult)] for u in (1, 2, 3)]
    rc, d2 = TX._xrun(w, 'VOD-E9TX2', *args, '--stop-after-updates', '2')
    assert rc == 130
    rc, d2 = TX._xrun(w, 'VOD-E9TX2', *args, '--resume')
    s2 = TH._summary(d2)
    assert rc == 0 and s2['status'] == 'complete' and s2['tie_group'] == s['tie_group'], s2.get('error')
    b3 = TX._ckpt(w, 'VOD-E9TX2', 'u0003.pt')['trainable']
    assert all(torch.equal(u3[n], b3[n]) for n in u3)


def test_heal_export_of_a_tied_layout_x_run_matches_its_read_and_leaves_its_config_alone(xw, monkeypatch):  # noqa: F811
    """heal export re-reads the run's config.json (tie_lr and the tie_group record included): its backbone sha256 is
    the u2 read's student_sha256, and config.json is not written."""
    w = xw
    hy = TX._hyb(w, monkeypatch)
    rc, d = TX._xrun(w, 'VOD-E9TX3', hy['spec'], hy['ref'], '--adapter-rank', '2', '--tie-lr', str(TIE),
                     updates=2, reads='0,2')
    assert rc == 0, TH._summary(d).get('error')
    before = (d / 'config.json').read_bytes()
    cfg = json.loads(before)
    assert cfg['tie_lr'] == TIE and cfg['tie_group']['names']
    assert H.main(0, 'heal', 'export', '--exp-dir', str(d), '--update', '2', '--device', 'cpu') == 0
    rec = _json(d / 'exports' / 'u0002.json')
    read = _json(TX._u_row(d, 2) / 'identity.json')
    assert rec['matches_harness_read'] is True
    assert rec['backbone_sha256'] == read['student_sha256'] == rec['harness_read_student_sha256']
    assert (d / 'config.json').read_bytes() == before
