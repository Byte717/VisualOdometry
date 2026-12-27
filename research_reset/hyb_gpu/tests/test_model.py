"""Needs the HYB221 package. The export test writes about 1 GB and removes it again."""
import copy
import json

import pytest
import torch
from torch import nn

from research_reset.hyb_gpu import config as C
from research_reset.hyb_gpu import model as M

pytestmark = pytest.mark.skipif(not C.PKG.is_file(), reason='HYB221 package not present')


@pytest.fixture(scope='module')
def built():
    return M.build_student()


def test_build(built):
    model, meta = built
    M.check_student(model)
    assert len(M.aliases(model)) == 20 and meta['weights_sha256'] == C.PKG_SHA256
    assert all(p.dtype == torch.float32 for p in model.parameters())
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == C.TRAINABLE
    assert [n for n, p in model.named_parameters() if not p.requires_grad] == ['encoder.backbone.mask_token']


def test_sharing_survives_ema_and_state_dict(built):
    ema = torch.optim.swa_utils.AveragedModel(built[0])
    M.check_student(ema)
    ema.load_state_dict(ema.state_dict(), strict=True)
    M.check_student(ema)


def test_load_without_alias_step_is_rejected(built):
    model, meta = built
    weights = torch.load(C.PKG, map_location='cpu', weights_only=True, mmap=True)
    with pytest.raises(RuntimeError, match='Missing key'):
        model.load_state_dict(weights, strict=True)
    # same shapes, but every tied matrix separate: the values load, the check must refuse
    layout = copy.deepcopy(meta['layout'])
    for i, entry in enumerate(layout):
        for name, spec in entry['linears'].items():
            if spec['kind'] == 'tied':
                spec['weight'] = f'{i}.{name}'
    untied = M._moge_class()(**meta['config'])
    M.restore_layout(untied, layout)
    full = {**weights, **{name: weights[first] for name, first in meta['aliases'].items()}}
    untied.load_state_dict(full, strict=True)
    assert sum(p.numel() for p in untied.parameters()) == 304_063_016
    with pytest.raises(AssertionError, match='shared matrices'):
        M.check_student(untied)


def test_check_refuses_an_extra_parameter(built):
    model = copy.deepcopy(built[0])
    model.extra = nn.Parameter(torch.zeros(1))
    with pytest.raises(AssertionError, match='unique parameters'):
        M.check_student(model)


def test_export_round_trip(built, tmp_path):
    model = copy.deepcopy(built[0])
    with torch.no_grad():
        model.encoder.backbone.blocks[1].attn.qkv.shared_weight[0, 0] += 1.0      # as after training
    path = M.export_package(model, tmp_path / 'pkg')
    try:
        assert not list(path.parent.glob('*.part'))
        again, meta = M.build_student(package=path.parent)
        assert meta['weights_sha256'] == json.loads((path.parent / 'build.json').read_text())['weights_sha256']
        assert meta['weights_sha256'] != C.PKG_SHA256
        a, b = model.state_dict(), again.state_dict()
        assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
        assert again.encoder.backbone.blocks[2].attn.qkv.shared_weight[0, 0] == a[
            'encoder.backbone.blocks.1.attn.qkv.shared_weight'][0, 0]
    finally:
        path.unlink()


def test_export_refuses_non_finite(built, tmp_path):
    model = copy.deepcopy(built[0])
    with torch.no_grad():
        model.scale_head[0].weight[0, 0] = float('nan')
    with pytest.raises(ValueError, match='finite'):
        M.export_package(model, tmp_path)
    assert not list(tmp_path.iterdir())


def test_wrong_weights_are_refused(tmp_path, monkeypatch):
    bad = tmp_path / 'model.pt'
    bad.write_bytes(b'x')
    monkeypatch.setitem(C.WEIGHTS, 'vitb', bad)
    monkeypatch.setattr(C, 'PKG', bad)
    with pytest.raises(ValueError, match='SHA-256'):
        M.load_teacher('vitb')
    with pytest.raises(ValueError, match='SHA-256'):
        M.build_student()
