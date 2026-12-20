"""Trainer port on synthetic MoGe-format fixtures with the real MoGe-2 ViT-B checkpoint and the published config's
loss / optimiser / scheduler sections.  Software validation only: nothing here measures accuracy."""
import copy
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'research_reset' / 'tests'))
from research_reset.models import moge_adapter as MA  # noqa: E402
from research_reset.training import moge_format as MF  # noqa: E402
from research_reset.training.trainer import Trainer, compute_loss  # noqa: E402
import test_training_data as TD  # noqa: E402

pytestmark = pytest.mark.skipif(not MA.CHECKPOINTS['moge2_vitb'].exists(), reason='MoGe-2 ViT-B checkpoint missing')
UPSTREAM = json.loads((ROOT / 'research_reset' / 'configs' / 'upstream_moge2_train_v2.json').read_text())


@pytest.fixture(scope='module')
def root(tmp_path_factory):
    r = tmp_path_factory.mktemp('trainer_fixtures')
    for name in ('synthA', 'synthB'):
        rels = []
        for i in range(4):
            s, sky = TD.plane_sample(i, h=96, w=128, sky_rows=8, dataset=name)
            MF.write_instance(r / name, f'i{i}', s, sky=sky); rels.append(f'i{i}')
        MF.write_index(r / name, rels)
    return r


def cfg(root, **research):
    data = TD.data_config(root, [('synthA', True), ('synthB', False)])
    data['area_range'] = [6000, 8000]
    c = {'data': data, 'model': {'num_tokens_range': [40, 60]}, 'optimizer': copy.deepcopy(UPSTREAM['optimizer']),
         'lr_scheduler': copy.deepcopy(UPSTREAM['lr_scheduler']), 'loss': copy.deepcopy(UPSTREAM['loss']),
         'low_resolution_training_steps': 0,
         'research': {'init_checkpoint': str(MA.CHECKPOINTS['moge2_vitb']), 'variant': 'baseline', 'batch_size_forward': 2,
                      'gradient_accumulation_steps': 1, 'seed': 0, 'ema': True, **research}}
    return c


def params(m):
    return {k: v.detach().clone() for k, v in m.state_dict().items()}


def test_steps_are_finite_and_update_only_trainable(root, tmp_path):
    tr = Trainer(cfg(root, freeze=['*backbone*']), tmp_path / 'a')
    before = params(tr.model)
    for _ in range(2):
        logs = tr.train_step()
        assert all(v == v for v in (logs['train/loss'], logs['train/grad_norm']))   # finite
    after = params(tr.model)
    changed = [k for k in before if not torch.equal(before[k], after[k])]
    assert changed and not any('backbone' in k for k in changed)
    assert any(k.startswith('neck') for k in changed)


def test_resume_is_exact(root, tmp_path):
    # Bitwise equality needs deterministic kernels: multithreaded CPU backward accumulates in nondeterministic order
    # (observed: identical loss, grad-norm differing in the 7th digit with default threading).
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        _resume_check(root, tmp_path)
    finally:
        torch.set_num_threads(threads)


def _resume_check(root, tmp_path):
    a = Trainer(cfg(root), tmp_path / 'straight')
    for _ in range(4):
        a.train_step()
    b = Trainer(cfg(root), tmp_path / 'split')
    for _ in range(2):
        b.train_step()
    b.save()
    c = Trainer(cfg(root), tmp_path / 'split')
    assert c.resume() and c.step == 2
    for _ in range(2):
        c.train_step()
    pa, pc = params(a.model), params(c.model)
    assert all(torch.equal(pa[k], pc[k]) for k in pa)
    assert all(torch.equal(x, y) for x, y in zip(a.ema.parameters(), c.ema.parameters()))


def test_modified_variant_matches_baseline_loss_at_init_and_trains(root, tmp_path):
    base = Trainer(cfg(root), tmp_path / 'b')
    mod = Trainer(cfg(root, variant='glx'), tmp_path / 'm')
    batch = base.data.get()
    with torch.no_grad():                                                   # the local loss samples patches from the
        torch.manual_seed(5); lb, _ = compute_loss(base.model(batch['image'], num_tokens=50), batch, base.cfg['loss'], 'cpu')
        torch.manual_seed(5); lm, _ = compute_loss(mod.model(batch['image'], num_tokens=50), batch, mod.cfg['loss'], 'cpu')
    assert torch.allclose(lb, lm, rtol=0, atol=1e-6)                       # identity-preserving insertion
    logs = mod.train_step()
    assert logs['train/grad_norm'] > 0
    new_ids = {id(p) for p in mod.model.module.parameters()}
    groups = [g for g in mod.optimizer.param_groups if any(id(p) in new_ids for p in g['params'])]
    assert len(groups) == 1 and not any('backbone' in str(g.get('name', '')) for g in groups)   # new modules -> head group


def test_accumulation_and_zoom_hook_run(root, tmp_path):
    tr = Trainer(cfg(root, gradient_accumulation_steps=2, zoom_consistency={'weight': 0.1, 'k_range': [1.25, 2.0]}), tmp_path / 'z')
    logs = tr.train_step()
    assert 'loss/zoom_consistency' in logs and logs['loss/zoom_consistency'] >= 0
    assert (tmp_path / 'z' / 'metrics.jsonl').exists()


# ---- session 3 regression tests (defects found by running on real data / a non-CPU device) -----------------------------------
def test_rng_is_realigned_with_upstream_after_construction(root, tmp_path):
    """Upstream calls set_seed(seed + initial_step) right before the loop (after model construction consumed RNG); the losses draw
    random patches from the torch and Python global generators, so the port must do the same or its losses differ at step 0."""
    import random
    Trainer(cfg(root, seed=7), tmp_path / 'r')
    a = (torch.rand(3).tolist(), random.random())
    torch.manual_seed(7); random.seed(7)
    assert a == (torch.rand(3).tolist(), random.random())


def test_loss_device_policy(root, tmp_path):
    assert Trainer(cfg(root), tmp_path / 'p').loss_device == 'cpu'
    assert Trainer(cfg(root, loss_device='cpu'), tmp_path / 'p2').loss_device == 'cpu'


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason='needs MPS')
def test_resume_works_on_a_non_cpu_device(root, tmp_path):
    """Regression: torch.load(map_location=<device>) turned the saved torch RNG state into a device tensor -> 'RNG state must be a
    torch.ByteTensor' on resume (found on MPS; would equally hit CUDA)."""
    a = Trainer(cfg(root, freeze=['*backbone*']), tmp_path / 'm', 'mps')
    a.train_step(); a.save()
    b = Trainer(cfg(root, freeze=['*backbone*']), tmp_path / 'm', 'mps')
    assert b.resume() and b.step == 1
    assert b.loss_device == 'cpu'                    # upstream local loss (torch.multinomial) segfaults in MPSGraph (torch 2.8): runs on CPU
    logs = b.train_step()
    assert b.step == 2 and logs['train/loss'] == logs['train/loss']      # finite


# ---- session 4: B1x second view, threaded loader, CUDA-path logic that can be exercised on CPU ---------------------------------
def test_second_view_control_runs_and_uses_independent_augmentation(root, tmp_path):
    tr = Trainer(cfg(root, second_view=True, freeze=['*backbone*']), tmp_path / 'b1x')
    b1, b2 = tr.data.get(), tr.data2.get()
    assert b1['image'].shape[0] == b2['image'].shape[0]
    assert b1['info'] == b2['info']                                                                    # the SAME instances (dataset + filename), different augmentation
    assert not torch.equal(b1['image'], b2['image'])                                                    # independently augmented
    logs = Trainer(cfg(root, second_view=True, freeze=['*backbone*']), tmp_path / 'b1x2').train_step()
    assert 'loss/view2_total' in logs and logs['train/loss'] == logs['train/loss']


def test_threaded_loader_matches_sync_loader(root, tmp_path):
    from research_reset.training import compat
    from research_reset.training.data import ThreadedBatches, UpstreamBatches
    compat.install()
    if not compat.REAL_PIPELINE[0]:
        pytest.skip('real `pipeline` package not installed')
    c = cfg(root)
    a = UpstreamBatches(c['data'], 2, seed=3, workspace=tmp_path)
    b = ThreadedBatches(c['data'], 2, seed=3, workspace=tmp_path)
    try:
        for _ in range(3):
            assert torch.equal(a.get()['image'], b.get()['image'])
    finally:
        b.close()
    tr = Trainer(cfg(root, data_mode='threaded', freeze=['*backbone*']), tmp_path / 'thr')
    try:
        l1 = tr.train_step()['train/loss']
        assert tr.data_mode == 'threaded' and l1 == l1
        tr.save()
    finally:
        tr.close()
    tr2 = Trainer(cfg(root, data_mode='threaded', freeze=['*backbone*']), tmp_path / 'thr')
    try:
        assert tr2.resume() and tr2.step == 1 and tr2.train_step()['step'] == 2
    finally:
        tr2.close()


def test_runtime_features_come_after_the_ema_copy_and_mixed_precision_path_runs_on_cpu(root, tmp_path, monkeypatch):
    """Upstream order: model -> EMA -> checkpointing -> autocast.  CUDA bf16 cannot run here; the wrapper logic is exercised with device_type patched to cpu."""
    import moge.model.v2 as V2
    from research_reset.training import trainer as TR
    orig = V2.wrap_module_with_autocast
    monkeypatch.setattr(V2, 'wrap_module_with_autocast', lambda m, device_type, dtype: orig(m, device_type='cpu', dtype=dtype))
    tr = Trainer(cfg(root, freeze=['*backbone*'], gradient_checkpointing=True), tmp_path / 'o')
    assert not getattr(tr.ema.module, '_autocast_handles', [])                 # EMA copy was taken before any runtime wrapper
    tr.model.enable_mixed_precision()                                           # the upstream call, run on CPU autocast
    logs = tr.train_step()
    assert logs['train/loss'] == logs['train/loss']
    sd = tr.model.state_dict()
    assert not any('autocast' in k or 'handle' in k for k in sd)               # no wrapper state leaks into checkpoints


def test_mixed_bf16_refuses_non_cuda_devices(root, tmp_path):
    with pytest.raises(RuntimeError, match='cuda'):
        Trainer(cfg(root, precision='mixed_bf16'), tmp_path / 'm')


def test_cuda_flags_set_like_upstream():
    from research_reset.training import trainer as TR
    TR.cuda_setup()
    assert TR.torch.backends.cudnn.benchmark is False
    if hasattr(TR.torch.backends.cuda, 'cudnn_sdp_enabled'):
        assert TR.torch.backends.cuda.cudnn_sdp_enabled() is False


def test_second_view_stays_aligned_after_resume(root, tmp_path):
    a = Trainer(cfg(root, second_view=True, freeze=['*backbone*']), tmp_path / 'al')
    a.train_step(); a.save()
    b = Trainer(cfg(root, second_view=True, freeze=['*backbone*']), tmp_path / 'al')
    assert b.resume()
    for _ in range(3):
        assert b.data.get()['info'] == b.data2.get()['info']
