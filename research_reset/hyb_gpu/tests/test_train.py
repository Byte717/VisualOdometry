"""CPU tests with a stand-in model of a few thousand parameters; the real loader runs on a few shipped train frames."""
import json
import math
import os
import signal
import subprocess
import sys
import time

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from research_reset.hyb_gpu import config as C
from research_reset.hyb_gpu import evaluate as E
from research_reset.hyb_gpu import train as T
from research_reset.training import compat
from research_reset.training.trainer import compute_loss

compat.install()
import utils3d  # noqa: E402

native = pytest.mark.skipif(not (C.NATIVE / 'frames.jsonl').is_file(), reason='cohort frames not present')


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.first, self.second = nn.Linear(3, 3), nn.Linear(3, 3)
        self.second.weight = self.first.weight
        self.lora_A, self.lora_B = nn.Parameter(0.1 * torch.randn(1, 3)), nn.Parameter(0.1 * torch.randn(3, 1))
        self.mask_token = nn.Parameter(torch.zeros(1), requires_grad=False)

    def forward(self, x):
        return self.second(torch.tanh(self.first(x))) + x @ self.lora_A.T @ self.lora_B.T


class Tiny(nn.Module):
    """MoGeModel's interface: same outputs, shared matrix, tie factors, unused mask_token."""

    def __init__(self, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.encoder = nn.Module()
        self.encoder.backbone = Backbone()
        self.neck = nn.Linear(3, 8)
        self.points_head, self.normal_head = nn.Linear(8, 3), nn.Linear(8, 3)
        self.mask_head, self.scale_head = nn.Linear(8, 1), nn.Linear(3, 1)

    def forward(self, image, num_tokens):
        h, w = image.shape[-2:]
        x = self.encoder.backbone(F.interpolate(image, (12, 12), mode='area').permute(0, 2, 3, 1))
        f = torch.tanh(self.neck(x))
        points, normal, mask = (F.interpolate(m(f).permute(0, 3, 1, 2), (h, w), mode='bilinear')
                                for m in (self.points_head, self.normal_head, self.mask_head))
        uv = utils3d.pt.uv_map((h, w)).to(image) - 0.5
        z = points[:, 2:].exp().permute(0, 2, 3, 1)
        return dict(points=torch.cat([(points[:, :2].permute(0, 2, 3, 1) * 0.1 + uv) * z, z], -1),
                    normal=F.normalize(normal.permute(0, 2, 3, 1), dim=-1), mask=(mask[:, 0] + 3).sigmoid(),
                    metric_scale=self.scale_head(x.mean((1, 2)))[:, 0].exp())


def check(model):
    b = getattr(model, 'module', model).encoder.backbone
    assert b.first.weight is b.second.weight


@pytest.fixture(scope='module', autouse=True)
def _restore_threads():
    n = torch.get_num_threads()
    yield
    torch.set_num_threads(n)


def tiny_arm(cfg, work, device='cpu'):
    torch.set_num_threads(1)                                        # parallel sums on the CPU are not repeatable
    arm = T.Arm(cfg, work, device, model=Tiny(), teacher=Tiny(1).requires_grad_(False), check=check)
    arm.export = lambda: arm.ws / 'final'                           # the real export accepts HYB221 only
    return arm


def tiny_config(data, arm='SD', **over):
    small = [d for d in data['datasets'] if d['name'] == 'Taskonomy']      # small images: fast to load
    data = {**data, 'area_range': [15_000, 20_000], 'datasets': small}
    cfg = T.make_config(arm, data, over.pop('steps', 8), over.pop('batch', 1), **{
        **dict(accum=2, precision='fp32', gradient_checkpointing=False, read_every=0, checkpoint_every=3, warmup=2,
               lr=dict(head=1e-2, backbone=1e-2, tie=1e-3)), **over})
    return coarse(cfg)


def coarse(cfg):
    """The same loss terms with small alignment grids: the upstream alignment is slow on one CPU thread."""
    for table in (*cfg['loss'].values(), *cfg['shape_loss'].values()):
        for spec in table.get('points', {}).values():
            if 'params' in spec:
                spec['params'].update(align_resolution=8, num_patches=8) if 'level' in spec['params'] else spec['params'].update(align_resolution=12)
    return cfg


@pytest.fixture(scope='module')
def data(tmp_path_factory):
    """Two train-role frames per dataset in the loader's format."""
    from research_reset.hyb_gpu import data as D
    folder, taken, rows = tmp_path_factory.mktemp('native'), {}, []
    for line in (C.NATIVE / 'frames.jsonl').read_text().splitlines():
        r = json.loads(line)
        if r['bucket'] <= 79 and taken.setdefault(r['dataset'], 0) < 2:
            taken[r['dataset']] += 1
            rows.append(json.dumps({**r, 'npz': str(C.NATIVE / r['npz'])}))
    (folder / 'frames.jsonl').write_text('\n'.join(rows) + '\n')
    return D.native_to_moge(folder, folder / 'moge')


# ---------------------------------------------------------------- losses
def scene(datasets=('Taskonomy',), h=120, w=160, fx=0.8):
    """A curved surface seen by a known camera, and the output of a model that has it exactly up to shift and scale."""
    n, uv = len(datasets), utils3d.pt.uv_map((h, w))
    depth = (3 + torch.sin(6 * uv[..., 0]) + uv[..., 1] ** 2).expand(n, h, w).clone()
    k = torch.tensor([[fx, 0, 0.5], [0, fx * w / h, 0.5], [0, 0, 1]]).expand(n, 3, 3)
    points, scale, shift = utils3d.pt.depth_map_to_point_map(depth, intrinsics=k), 2.0, 0.4
    out = dict(points=(points - torch.tensor([0, 0, shift])) / scale, mask=torch.full((n, h, w), 0.9),
               metric_scale=torch.full((n,), scale), normal=F.normalize(torch.ones(n, h, w, 3), dim=-1))
    batch = dict(image=torch.zeros(n, 3, h, w), depth=depth, normal=torch.full((n, h, w, 3), float('nan')), intrinsics=k,
                 depth_mask_fin=torch.ones(n, h, w, dtype=torch.bool), depth_mask_inf=torch.zeros(n, h, w, dtype=torch.bool),
                 label_type=['C' if d == 'Argoverse2' else 'B' for d in datasets], is_metric=[True] * n,
                 info=[dict(dataset=d, filename='x') for d in datasets])
    return out, batch


CFG = T.make_config('SD', {}, 4000, 1)


@pytest.mark.parametrize('dataset', ['Taskonomy', 'Argoverse2'])
def test_teacher_depth_of_a_perfect_point_map(dataset):
    out, batch = scene([dataset])
    depth, usable = T.teacher_depth(out, batch)
    assert usable == [True] and torch.allclose(depth, batch['depth'], rtol=2e-3)


def test_true_focal_is_used_except_for_argoverse2():
    """A teacher with a 10 % wrong focal: Argoverse2 keeps its near-to-far ratios, the others are fitted to the camera."""
    out, batch = scene(['Taskonomy', 'Argoverse2'])
    out['points'] = out['points'] * torch.tensor([1.1, 1.1, 1.0])
    depth, _ = T.teacher_depth(out, batch)
    error = [(d / t / (d / t).median() - 1).abs().max() for d, t in zip(depth, batch['depth'])]
    assert error[1] < 3e-3 < 1e-2 < error[0]


def test_a_teacher_equal_to_the_ground_truth_gives_the_ground_truth_loss():
    out, batch = scene()
    wrong = dict(out, points=out['points'] * torch.tensor([1.0, 1.0, 1.3]) + 0.05 * torch.sin(9 * out['points']))
    terms = CFG['shape_loss']['T']['points']
    torch.manual_seed(3)
    want, _ = compute_loss(wrong, batch, {'B': {'points': terms}}, 'cpu')
    depth, _ = T.teacher_depth(out, batch)
    torch.manual_seed(3)
    got, logs = compute_loss(wrong, {**batch, 'depth': depth, 'label_type': ['T']}, CFG['shape_loss'], 'cpu')
    assert float(got) == pytest.approx(float(want), rel=5e-3) and float(want) > 0.01
    assert logs['loss/patch_4'] > 0 and logs['loss/patch_16'] > 0


def test_arm_loss_terms_and_empty_teacher_mask():
    out, batch = scene(['Taskonomy', 'Argoverse2'])
    student = {k: (v * 1.2 if k == 'points' else v).clone().requires_grad_() for k, v in out.items()}
    student['points'] = student['points'] + 0.1 * torch.sin(7 * student['points'])
    teacher = {k: v.clone() for k, v in out.items()}
    teacher['mask'][1] = 0.1
    torch.manual_seed(0)
    sd, logs = T.arm_loss(student, teacher, batch, CFG, 'cpu')
    torch.manual_seed(0)
    s, plain = T.arm_loss(student, teacher, batch, T.make_config('S', {}, 4000, 1), 'cpu')
    sd.backward()
    assert torch.isfinite(student['mask'].grad).all()
    assert logs['Argoverse2']['shape/skipped'] == 1 and logs['Argoverse2']['shape/total'] == 0
    assert logs['Taskonomy']['shape/patch_4'] > 0 and logs['Taskonomy']['shape/patch_16'] > 0
    for ds in plain:                                                # the same ground-truth part in both arms
        assert plain[ds]['gt_total'] == logs[ds]['gt_total']
    assert float((sd - s).detach()) == pytest.approx(logs['Taskonomy']['shape/total'] / 2, rel=1e-4)
    assert (student['mask'].grad[0] < 0).all() and (student['mask'].grad[1] > 0).all()      # towards the teacher's mask


def test_config():
    s, sd = (T.make_config(a, {}, 4000, 2) for a in ('S', 'SD'))
    assert {k for k in s if s[k] != sd[k]} == {'arm', 'shape_weight'} and s['accum'] == 4
    for label, name, want in (('C', 'global', True), ('C', 'patch_4', True), ('B', 'global', None), ('B', 'patch_4', None)):
        assert s['loss'][label]['points'][name]['params'].get('sparsity_aware') is want
    f = [T.lr_factor(i, 4000, 1000, 0.1) for i in range(4000)]
    assert f[0] == 1e-3 and f[999] == f[1000] == 1 and f[-1] == pytest.approx(0.1) and f[1000:] == sorted(f[1000:], reverse=True)


def test_shared_steps():
    fast, slow = dict(batch=4, step_s=5.0), dict(batch=2, step_s=8.0)
    ok, d = T.shared_steps([fast, slow], 24)
    assert ok and (d['batch'], d['steps']) == (2, 10_500)
    assert T.shared_steps([dict(batch=1, step_s=1.0)], 24)[1]['steps'] == 40_000
    ok, d = T.shared_steps([dict(batch=1, step_s=30.0)], 24)
    assert not ok and d['hours_needed'] == pytest.approx(33.3, abs=0.1)
    assert T.shared_steps([dict(batch=1, step_s=30.0)], 24, steps=1000)[1]['steps'] == 1000


def test_refuses_cuda_with_the_loader_stub(tmp_path, monkeypatch):
    monkeypatch.setattr(compat, 'REAL_PIPELINE', [False])
    with pytest.raises(RuntimeError, match='pipeline'):
        T.Arm(CFG, tmp_path, 'cuda', model=Tiny(), teacher=Tiny(), check=check)


# ---------------------------------------------------------------- loop
def final_state(work):
    s = torch.load(sorted((work / 'checkpoints').glob('*.pt'))[-1], weights_only=True)
    return {**{f'm.{k}': v for k, v in s['model'].items()}, **{f'e.{k}': v for k, v in s['ema'].items()},
            **{f'o.{i}.{k}': v for i, st in s['optimizer']['state'].items() for k, v in st.items()}}


def same(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


@pytest.fixture(scope='module')
def straight(data, tmp_path_factory):
    work = tmp_path_factory.mktemp('straight')
    assert tiny_arm(tiny_config(data), work).run() == 'done'
    return work


@native
def test_training_changes_every_weight_and_keeps_two_checkpoints(straight):
    a, b = Tiny().state_dict(), torch.load(straight / 'checkpoints/step_00000008.pt', weights_only=True)
    assert [k for k in a if torch.equal(a[k], b['model'][k])] == ['encoder.backbone.mask_token']
    assert sorted(p.name for p in (straight / 'checkpoints').iterdir()) == ['step_00000006.pt', 'step_00000008.pt']
    assert b['names'][2] == ['encoder.backbone.lora_A', 'encoder.backbone.lora_B']
    logs = [json.loads(x) for x in (straight / 'metrics.jsonl').read_text().splitlines()]
    assert [x['step'] for x in logs] == list(range(1, 9)) and all(math.isfinite(x['loss']) for x in logs)
    assert json.loads((straight / 'result.json').read_text())['outcome'] == 'done'


@native
def test_killed_while_saving_then_resumed_equals_uninterrupted(data, straight, tmp_path):
    """SIGKILL during the save of step 6, before the rename: the run goes on from step 3 and ends bit-identical."""
    cfg = tiny_config(data)
    (tmp_path / 'cfg.json').write_text(json.dumps(data))
    code = f"""
import json, os, signal
from research_reset.hyb_gpu.tests import test_train as X
replace = os.replace
def dying(a, b):
    if 'step_00000006' in str(b): os.kill(os.getpid(), signal.SIGKILL)
    replace(a, b)
os.replace = dying
X.tiny_arm(X.tiny_config(json.load(open({str(tmp_path / 'cfg.json')!r}))), {str(tmp_path / 'run')!r}).run()
"""
    p = subprocess.run([sys.executable, '-c', code], cwd=C.REPO, capture_output=True, text=True)
    assert p.returncode == -signal.SIGKILL, p.stderr[-2000:]
    work = tmp_path / 'run'
    assert sorted(f.name for f in (work / 'checkpoints').iterdir()) == ['step_00000003.pt', 'step_00000006.part']
    assert tiny_arm(cfg, work).run() == 'done'
    assert same(final_state(work), final_state(straight))
    assert tiny_arm(cfg, work).run() == 'done'                      # a finished run is not repeated


@native
def test_sigterm_saves_and_resume_refuses_another_configuration(data, straight, tmp_path):
    arm = tiny_arm(tiny_config(data), tmp_path)
    step = arm.train_step

    def interrupted():
        if arm.step == 4:
            os.kill(os.getpid(), signal.SIGTERM)
        return step()
    arm.train_step = interrupted
    assert arm.run() == 'sigterm' and arm.step == 5 and not (tmp_path / 'result.json').exists()
    assert json.loads((tmp_path / 'status.json').read_text())['state'] == 'sigterm'
    with pytest.raises(RuntimeError, match='different configuration'):
        tiny_arm(tiny_config(data, seed=1), tmp_path).run()
    assert json.loads((tmp_path / 'status.json').read_text())['state'] == 'crashed'
    (tmp_path / 'checkpoints/step_00000009.pt').write_bytes(b'damaged')
    assert tiny_arm(tiny_config(data), tmp_path).run() == 'done'
    assert same(final_state(tmp_path), final_state(straight))


@native
def test_a_stuck_loader_thread_ends_the_process(data, tmp_path):
    """A loader thread that never returns: close() and a normal interpreter exit would both wait for it."""
    (tmp_path / 'data.json').write_text(json.dumps(data))
    code = f"""
import sys, threading, time
from research_reset.hyb_gpu import train as T
from research_reset.hyb_gpu.tests import test_train as X
real_arm, real_batches, make = T.Arm, T.Batches, T.make_config
class Stuck(T.UpstreamBatches):
    def get(self):
        self.thread = threading.Thread(target=time.sleep, args=(300,))
        self.thread.start()
        self.thread.join()
    def close(self):
        self.thread.join()
def arm(cfg, work, device):
    T.Arm = real_arm
    return X.tiny_arm(cfg, work, device)
def config(arm, data, steps, batch):
    T.make_config = make
    return X.tiny_config(data, arm)
T.ThreadedBatches, T.DATA_TIMEOUT_S, T.Arm, T.make_config = Stuck, 1, arm, config
T.Batches = lambda *a, threaded: real_batches(*a, threaded=True)
T.main(0, 'train', '--device', 'cpu', 'arm', '--arm', 'S', '--data-config', {str(tmp_path / 'data.json')!r}, '--steps', '8', '--batch', '1',
       '--work', {str(tmp_path / 'run')!r})
"""
    t = time.time()
    p = subprocess.run([sys.executable, '-c', code], cwd=C.REPO, capture_output=True, text=True, timeout=120)
    s = json.loads((tmp_path / 'run/status.json').read_text())
    assert p.returncode == 1 and time.time() - t < 120, p.stderr[-2000:]
    assert s['state'] == 'crashed' and 'no training batch within 1 s' in s['error'] and 'no training batch' in p.stderr


def test_a_full_disk_does_not_hide_a_stuck_loader(tmp_path, monkeypatch):
    """main ends the process by force only for StuckLoader; anything else would wait for the loader's threads."""
    arm = object.__new__(T.Arm)
    arm.ws, arm.hash, arm.cfg, arm.step, arm.skipped = tmp_path, 'x', dict(arm='S', steps=8), 0, 0

    def stuck():
        raise T.StuckLoader('no batch')

    def full(*a):
        raise OSError(28, 'No space left on device')
    arm._run = stuck
    monkeypatch.setattr(T, '_write_json', full)
    with pytest.raises(T.StuckLoader):
        arm.run()


@native
def test_a_repeated_gate_does_not_use_the_old_native_config(tmp_path):
    (tmp_path / 'native_moge').mkdir()
    (tmp_path / 'native_moge/data_config.json').write_text('{"datasets": []}')
    assert {d['name'] for d in T._native_config(tmp_path)['datasets']} == set(T.FAMILIES)


@native
def test_both_arms_see_the_same_images(data, tmp_path):
    seen = {}
    for name in ('S', 'SD'):
        arm = tiny_arm(tiny_config(data, name), tmp_path / name)
        arm.open_data()
        seen[name] = [arm.data.get()['image'] for _ in range(4)]
    later = tiny_arm(tiny_config(data), tmp_path / 'later')
    later.open_data(2)
    assert all(torch.equal(a, b) for a, b in zip(seen['S'], seen['SD']))
    assert torch.equal(later.data.get()['image'], seen['S'][2]) and later.data.position == 3


@native
def test_non_finite_steps_stop_the_arm(data, tmp_path):
    arm = tiny_arm(tiny_config(data, steps=30, max_nonfinite=3), tmp_path)
    start = {k: v.clone() for k, v in arm.model.state_dict().items()}
    real = arm.forward_loss
    arm.forward_loss = lambda *a: (lambda r: (r[0] * float('nan'), r[1]))(real(*a))
    assert arm.run() == 'nonfinite' and arm.step == arm.skipped == 3
    assert all(torch.equal(v, start[k]) for k, v in arm.model.state_dict().items())


def fake_rows(u):
    return [dict(id=f'{f}{g}', family=f, group=str(g), split='dev_select', status='ok', reason='', U=u, K=u, oracle=u, K_oracle=u,
                 n_gt=9, n=9, n_excluded=0, mask='own', masked_out=0.0) for f in T.FAMILIES for g in range(3)]


@native
def test_futility(data, tmp_path, monkeypatch):
    values = iter([0.10, 0.12, 0.09, 0.12, 0.09])                   # untrained, then EMA and raw at steps 2 and 4
    monkeypatch.setattr(E, 'dev_frames', lambda: [])
    monkeypatch.setattr(E, 'read', lambda *a, **k: fake_rows(next(values)))
    cfg = tiny_config(data, read_every=2, futility_from=0.5)
    assert tiny_arm(cfg, tmp_path).run() == 'futility'              # step 2 is before 50 % of the steps
    r = json.loads((tmp_path / 'result.json').read_text())
    assert r['step'] == 4 and r['outcome'] == 'futility'
    first = json.loads((tmp_path / 'reads/step_000002.json').read_text())
    assert not first['futile'] and first['ema']['versus_untrained']['U']['point'] == pytest.approx(100 * math.log(1.2))


@native
def test_untrained_read_needs_every_frame(data, tmp_path, monkeypatch):
    bad = [dict(r, status='fail', reason='boom') if i == 0 else r for i, r in enumerate(fake_rows(0.1))]
    reads = iter([bad, fake_rows(0.1)])
    monkeypatch.setattr(E, 'dev_frames', lambda: [])
    monkeypatch.setattr(E, 'read', lambda *a, **k: next(reads))
    arm = tiny_arm(tiny_config(data), tmp_path)
    (tmp_path / 'reads/untrained').mkdir(parents=True)
    with pytest.raises(RuntimeError, match='every dev_select frame'):
        arm._load_untrained()
    arm._load_untrained()                                           # the incomplete file is on disk and is not used
    assert all(r['status'] == 'ok' for r in arm.untrained)
    arm._load_untrained()                                           # a complete one is (no third read)


@native
def test_gates_with_the_stand_in(data, tmp_path, monkeypatch):
    """CPU: everything passes but the two checks that need CUDA."""
    small = {**data, 'area_range': [15_000, 20_000]}
    over = dict(precision='fp32', gradient_checkpointing=False)

    def make(cfg, *a):
        return tiny_arm(coarse(cfg), *a)
    ok, d = T.gate_g38c(tmp_path, 'cpu', small, make, **over)
    assert not ok and [k for k, v in d['checks'].items() if not v] == ['precision']
    assert set(d['datasets']) == set(T.FAMILIES) and d['unchanged_by_step'] == []
    monkeypatch.setattr(T, 'WORST_AREA', 15_000)
    ok, d = T.gate_g38d(tmp_path, 'cpu', small, make, timed_steps=1, **over)
    assert not ok and 'not a CUDA device' in d['reason'] and d['batch'] == 4 and d['step_s'] > 0


@native
def test_argoverse2_views_are_not_redrawn(data):
    assert {d['name']: d.get('min_valid_after_warp') for d in data['datasets']} == dict(ARKitScenes=None, Argoverse2=0.001, Taskonomy=None)


def final(tmp_path, tables, monkeypatch, name='out'):
    """final_read of given holdout tables {model: rows}; dev_select is always whole."""
    monkeypatch.setattr(E, 'read', lambda model, frames, *a, **k: tables[model] if frames[0] == 'h' else fake_rows(0.1))
    for a in ('S', 'SD'):
        (tmp_path / a).mkdir(exist_ok=True)
        (tmp_path / a / 'result.json').write_text(json.dumps(dict(outcome='done', step=8, steps=8, package='x')))
    n = len(tables['SD'])
    return T.final_read(tmp_path, {a: tmp_path / a for a in ('S', 'SD')}, tmp_path / name, 'cpu',
                        dict(holdout=['h'] * n, dev_select=['d'] * 9), load=lambda model: model)


def final_tables(per_family):
    u = dict(untrained=0.10, vitl=0.098, vitb=0.12, S=0.099, SD=0.09)
    return {m: [dict(r, id=f'{r["id"]}_{i}') for i in range(per_family // 3) for r in fake_rows(v)] for m, v in u.items()}


def fail(rows, picked):
    return [dict(r, status='fail', reason='boom', n_excluded=9) if i in picked else r for i, r in enumerate(rows)]


def test_final_read_without_a_family_gives_no_verdict(tmp_path, monkeypatch):
    t = final_tables(9)
    t['vitl'] = fail(t['vitl'], {i for i, r in enumerate(t['vitl']) if r['family'] == 'Taskonomy'})
    r = final(tmp_path, t, monkeypatch)
    held = r['sets']['holdout']
    assert set(r['hypotheses'].values()) == {'not measured'} and r['candidate'] is None
    assert not held['complete'] and 'Taskonomy' in held['why_incomplete'] and r['sets']['dev_select']['complete']
    assert (held['frames'], held['scoreable'], held['common_frames'], held['lost_frames']) == (27, 27, 18, 9)
    assert all(c['dropped'] == 9 and math.isnan(c['U']['point']) for c in held['comparisons'].values())
    assert held['by_model']['vitl']['Taskonomy'] == dict(frames=9, failed=9, excluded_px=81, n_gt=81)
    assert held['by_model']['SD']['Taskonomy'] == dict(frames=9, failed=0, excluded_px=0, n_gt=81)
    assert r['stopped_early'] == {}


@pytest.mark.parametrize('lost, whole', [(6, True), (7, False)])
def test_final_read_needs_98_percent_of_the_scoreable_frames(tmp_path, monkeypatch, lost, whole):
    """310 frames, 10 of them unreadable for every model: these do not count against the read."""
    t = {m: rows + [dict(rows[0], id=f'none{i}', status='fail', reason='boom') for i in range(10)] for m, rows in final_tables(99).items()}
    t = {m: rows + [dict(rows[i], id=f'more{i}') for i in range(3)] for m, rows in t.items()}
    t['SD'] = fail(t['SD'], set(range(lost)))
    r = final(tmp_path, t, monkeypatch)
    held = r['sets']['holdout']
    assert (held['scoreable'], held['common_frames'], held['lost_frames']) == (300, 300 - lost, 10 + lost)
    assert held['complete'] is whole and (held['why_incomplete'] is None) is whole
    assert r['candidate'] == ('SD' if whole else None)
    assert r['hypotheses']['H38a'] == ('supported' if whole else 'not measured')


def test_a_device_error_in_the_final_read_leaves_no_file(tmp_path, monkeypatch):
    t, calls = final_tables(3), []

    def read(model, frames, *a, **k):
        calls.append(model)
        if model == 'vitl' and calls.count('vitl') == 1:
            raise torch.cuda.OutOfMemoryError('x')
        return t[model]
    monkeypatch.setattr(E, 'read', read)
    (tmp_path / 'SD').mkdir()
    (tmp_path / 'SD/result.json').write_text(json.dumps(dict(outcome='done', step=8, steps=8, package='x')))

    def go():
        return T.final_read(tmp_path, {'SD': tmp_path / 'SD'}, tmp_path / 'out', 'cpu', dict(holdout=['h'] * 9), load=lambda m: m)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        go()
    assert sorted(p.name for p in (tmp_path / 'out').rglob('*') if p.is_file()) == ['untrained.csv']
    assert go()['sets']['holdout']['complete'] and calls == ['untrained', 'vitl', 'vitl', 'vitb', 'SD']


def test_final_read(tmp_path, monkeypatch):
    u = dict(untrained=0.10, vitl=0.098, vitb=0.12, S=0.099, SD=0.09)
    monkeypatch.setattr(E, 'read', lambda model, *a, **k: fake_rows(u[model]))
    for a, outcome in (('S', 'futility'), ('SD', 'done')):
        (tmp_path / a).mkdir()
        (tmp_path / a / 'result.json').write_text(json.dumps(dict(outcome=outcome, step=4, steps=8, package='x')))
    frames = dict(holdout=[1] * 9, dev_select=[1] * 9)
    r = T.final_read(tmp_path, {a: tmp_path / a for a in ('S', 'SD')}, tmp_path / 'out', 'cpu', frames, load=lambda name: name)
    assert r['hypotheses'] == dict(H38a='supported', H38b='supported', H38c='supported') and r['candidate'] == 'SD'
    assert not r['candidate_rule']['S']['reached_last_step'] and r['candidate_rule']['SD']['complete_read']
    assert r['stopped_early'] == {'S': dict(outcome='futility', step=4, steps=8)}
    again = T.final_read(tmp_path, {}, tmp_path / 'out', 'cpu', load=None)
    assert again['candidate'] == 'SD'
    alone = T.final_read(tmp_path, {'S': tmp_path / 'nowhere', 'SD': tmp_path / 'SD'}, tmp_path / 'one', 'cpu', frames, load=lambda n: n)
    assert alone['missing_arms'] == ['S'] and alone['hypotheses']['H38c'] == 'not measured'
