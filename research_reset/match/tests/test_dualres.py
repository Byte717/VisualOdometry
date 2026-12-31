"""remote/dualres.py: tiles cover the 2x grid exactly, linear attention is the kernel formula, the arms build, learn and keep the copy's parts."""
import json

import pytest
import torch
from torch.nn import functional as F

from research_reset.match import moge_s
from research_reset.match.remote import dualres

H, W = 112, 154                                       # 8 x 11 tokens at 14 px: tiny, so that a ViT-S fits a CPU test
K = torch.tensor([[120.0, 0, 77], [0, 120, 56], [0, 0, 1]])


def batch(n=2):
    torch.manual_seed(1)
    depth = (2 + 2 * torch.linspace(0, 1, W)).expand(n, H, W).clone()
    return {'image': torch.rand(n, 3, H, W), 'depth': depth, 'valid': depth > 0, 'K': K.repeat(n, 1, 1), 'sharp': torch.tensor([True, False][:n])}


class Pooled(torch.nn.Module):
    """Stands in for a ViT: its 'features' are the mean colour of each 14 px patch (channels 0-2), so the right answer is known."""

    def __init__(self):
        super().__init__()
        self.blocks = [None] * 6

    def get_intermediate_layers(self, x, n, return_class_token):
        f = F.avg_pool2d(x, 14).flatten(2).permute(0, 2, 1)                          # B, tokens, 3
        f = F.pad(f, (0, dualres.DIM - 3))
        return tuple((f, f[:, 0]) for _ in n)


@pytest.mark.parametrize('rows,cols', [(8, 11), (7, 9), (30, 40)])
def test_tiles_rebuild_the_whole_2x_grid(rows, cols):
    branch = dualres.LocalBranch('tiles', depth=6, overlap=2)
    branch.backbone = Pooled()
    with torch.no_grad():
        for p in branch.proj:
            p.weight.zero_()
            for c in range(3):
                p.weight[c, c, 0, 0] = 1.0
            p.bias.zero_()
    image = torch.rand(2, 3, 40, 52)
    got = branch(image, rows, cols)
    big = F.interpolate(image, (2 * rows * 14, 2 * cols * 14), mode='bilinear', align_corners=False)
    want = F.avg_pool2d((big - branch.mean) / branch.std, 14)
    assert got.shape == (2, dualres.LOCAL_CHANNELS, 2 * rows, 2 * cols)
    assert torch.allclose(got[:, :3] / 2, want, atol=1e-5)                            # two layers are summed: each gives the same map


def test_linear_attention_is_the_kernel_formula_and_the_class_row_can_stay_exact():
    torch.manual_seed(0)
    vit = dualres.truncated(2)
    attn = vit.blocks[0].attn
    x = torch.randn(2, 1 + 12, dualres.DIM)
    softmax_out = attn(x)
    dualres.make_linear(vit, keep=(), exact_cls=False)
    assert type(attn) is dualres.LinearAttention and attn.qkv.weight.shape == (3 * dualres.DIM, dualres.DIM)
    lin = attn(x)
    B, N, C = x.shape
    h = attn.num_heads
    q, k, v = attn.qkv(x).reshape(B, N, 3, h, C // h).permute(2, 0, 3, 1, 4).unbind(0)
    fq, fk = F.elu(q) + 1, F.elu(k) + 1
    scores = torch.einsum('bhid,bhjd->bhij', fq, fk)
    explicit = torch.einsum('bhij,bhje->bhie', scores / scores.sum(-1, keepdim=True), v).permute(0, 2, 1, 3).reshape(B, N, C)
    assert torch.allclose(lin, attn.proj(explicit), atol=1e-5)
    assert not torch.allclose(lin, softmax_out, atol=1e-3)
    attn.exact_cls = True
    mixed = attn(x)
    assert torch.allclose(mixed[:, 1:], lin[:, 1:], atol=1e-6) and not torch.allclose(mixed[:, 0], lin[:, 0], atol=1e-4)
    first = F.scaled_dot_product_attention(q[:, :, :1], k, v).permute(0, 2, 1, 3).reshape(B, 1, C)
    assert torch.allclose(mixed[:, :1], attn.proj(first), atol=1e-5)


def test_keep_leaves_chosen_blocks_as_softmax():
    vit = dualres.truncated(4)
    dualres.make_linear(vit, keep=(1, 3))
    assert [type(b.attn) is dualres.LinearAttention for b in vit.blocks] == [True, False, True, False]


@pytest.mark.parametrize('cls,params', [(dualres.DualBBlur, None), (dualres.DualCBlur, None), (dualres.DualDBlur, None)])
def test_arms_build_learn_and_keep_the_copys_parts(cls, params):
    torch.manual_seed(0)
    base = sum(p.numel() for p in moge_s.MoGeS().parameters())
    model = cls().train()
    n = sum(p.numel() for p in model.parameters())
    local_vit = 0 if cls.mode == 'shared' else sum(p.numel() for p in model.model.local.backbone.parameters())
    assert n > base
    if cls.mode == 'shared':
        assert n - base < 100_000                                                    # projections and a wider input of the neck only
    else:
        assert local_vit > 9e6                                                       # six blocks of a ViT-S and its embeddings
    encoder, rest = model.param_groups()
    assert len(encoder) + len(rest) == len(list(model.parameters())) and len({id(p) for p in encoder} & {id(p) for p in rest}) == 0
    state = {k: v + 1 for k, v in moge_s.MoGeS().model.encoder.backbone.state_dict().items()}
    model.load_encoder(state)
    for name, value in model.model.encoder.backbone.state_dict().items():
        assert torch.equal(value, state[name]), name
    if cls.mode != 'shared':
        got = model.model.local.backbone.state_dict()
        assert torch.equal(got['blocks.5.mlp.fc2.weight'], state['blocks.5.mlp.fc2.weight']) and 'blocks.6.mlp.fc2.weight' not in got
    model.num_tokens = 88
    loss, logs = model.loss(batch(), 0)
    assert torch.isfinite(loss) and logs['loss'] > 0
    loss.backward()
    silent = [n for n, p in model.named_parameters() if (p.grad is None or not p.grad.abs().sum() > 0) and 'mask_token' not in n]
    assert not silent, silent[:6]
    out = model.eval().predict(batch(1)['image'], None)
    assert out['depth'].shape == (1, H, W) and torch.isfinite(out['depth']).all()


def test_aligned_encoder_file_is_read(tmp_path):
    torch.manual_seed(0)
    model = dualres.DualDBlur()
    glob = moge_s.MoGeS().model.encoder.backbone.state_dict()
    local = {k: v * 0 + 2 for k, v in dualres.fit_state(glob, 6).items() if v.dtype.is_floating_point}
    local.update({k: v for k, v in dualres.fit_state(glob, 6).items() if k not in local})
    model.load_encoder({'global': glob, 'local': local})
    assert torch.equal(model.model.local.backbone.state_dict()['blocks.0.attn.qkv.weight'], local['blocks.0.attn.qkv.weight'])
    assert torch.equal(model.model.encoder.backbone.state_dict()['blocks.0.attn.qkv.weight'], glob['blocks.0.attn.qkv.weight'])


def test_alignment_runs_writes_a_file_the_arm_reads_and_improves_the_match(tmp_path, monkeypatch):
    from research_reset.match import bench, data, train
    torch.manual_seed(0)
    dino = tmp_path / 'dino.pth'
    state = moge_s.MoGeS().model.encoder.backbone.state_dict()
    state = {k: (v * 25 if k.endswith('attn.qkv.weight') else v) for k, v in state.items()}      # random weights attend almost uniformly, where linear = softmax
    torch.save(state, dino)
    monkeypatch.setattr(train, 'DINO', dino)
    monkeypatch.setattr(train, 'CAMPAIGN', tmp_path / 'campaign')
    monkeypatch.setattr(train, 'RUNS', tmp_path / 'runs')
    monkeypatch.setattr(bench, 'pick_device', lambda name: torch.device('cpu'))
    monkeypatch.setattr(data, 'Stream', lambda *a, **k: (lambda step, device: {'image': torch.rand(1, 3, 56, 70)}))
    monkeypatch.setattr(dualres.train_tilt, 'MERGED', tmp_path / 'merged')
    assert dualres.main(2, 'x', '--align', '--run', 'align_test', '--steps', '40', '--depth', '6', '--batch', '1', '--rows', '4', '--cols', '5', '--lr', '1e-4') == 0
    result = json.loads((tmp_path / 'campaign/experiments/align_test/result.json').read_text())
    assert result['status'] == 'complete' and result['depth'] == 6 and result['grid'] == [8, 10]
    assert result['last']['loss'] < result['first']['loss']
    file = torch.load(tmp_path / 'runs/align_test/encoder.pt', weights_only=True)
    model = dualres.DualDBlur()
    model.load_encoder(file)
    got = model.model.local.backbone.state_dict()['blocks.0.attn.qkv.weight']
    assert torch.equal(got, file['local']['blocks.0.attn.qkv.weight']) and not torch.equal(got, file['global']['blocks.0.attn.qkv.weight'])
