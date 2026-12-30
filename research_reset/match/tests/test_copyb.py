"""The ViT-B copy: the released size, a whole DINOv2-B inside, every part learning, and both read-outs loading."""
import json

import torch

from research_reset.match import bench, moge_s, train, variants_loss
from research_reset.match.remote import camera, copyb, verdict

H, W = 480, 640
K = torch.tensor([[550.0, 0, 320], [0, 550, 240], [0, 0, 1]])


def batch():
    torch.manual_seed(1)
    u = torch.linspace(0, 1, W)
    depth = (2 + 2 * u).expand(2, H, W).clone()
    return {'image': torch.rand(2, 3, H, W), 'depth': depth, 'valid': depth > 0, 'K': K.repeat(2, 1, 1),
            'sharp': torch.tensor([True, False])}


def test_released_size_and_a_whole_encoder():
    model = copyb.MoGeBBlur()
    assert sum(p.numel() for p in model.parameters()) == 104_743_592
    donor = moge_s.MoGeModel(**copyb.config()).encoder.backbone                 # a second, differently initialised ViT-B
    state = {k: v + 1 for k, v in donor.state_dict().items()}
    model.load_encoder(state)
    for name, value in model.model.encoder.backbone.state_dict().items():
        assert torch.equal(value, state[name]), name
    encoder, rest = model.param_groups()
    assert len(encoder) + len(rest) == len(list(model.parameters()))
    assert sum(p.numel() for p in encoder) > 85e6


def test_every_part_learns():
    torch.manual_seed(0)
    model = copyb.MoGeBBlur().train()
    loss, logs = model.loss(batch(), 0)
    assert torch.isfinite(loss) and logs['loss'] > 0
    loss.backward()
    silent = [n for n, p in model.named_parameters() if p.grad is None or not p.grad.abs().sum() > 0]
    assert all('mask_token' in n for n in silent), silent[:8]


def test_both_readouts_load_by_run_name(tmp_path, monkeypatch):
    monkeypatch.setattr(train, 'RUNS', tmp_path)
    torch.manual_seed(0)
    model = copyb.MoGeBBlur()
    run = 'moge_b_blur_all_still_rooms__long'
    (tmp_path / run).mkdir()
    torch.save({'model': model.state_dict(), 'config': {'model': 'moge_b_blur'}}, tmp_path / run / 'last.pt')
    own = camera.load_model(run, torch.device('cpu'))
    fitted = camera.load_model('reference_fit_b_blur_all_still_rooms__long', torch.device('cpu'))
    assert type(own) is copyb.MoGeBBlur and type(fitted) is copyb.ReferenceFitB
    image = torch.rand(1, 3, H, W)
    depth = fitted.predict(image)['depth']
    assert depth.shape == (1, H, W) and torch.isfinite(depth).all()


def test_verdict_margin_follows_the_copy_and_rooms_can_be_left_out(tmp_path):
    def write(design, errors):
        folder = tmp_path / (design + '__long')
        folder.mkdir()
        for split, part in errors.items():
            lines = ['id,group,absrel,absrel_si,size'] + ['%s%d,%s,%r,%r,0' % (split, i, group, e, e)
                                                          for i, (group, e) in enumerate(part)]
            (folder / ('per_image_%s_U.csv' % split)).write_text('\n'.join(lines) + '\n')
    real = [('a', 0.10), ('b', 0.10)]
    write('ours', {'arkit_dev': real, 'hypersim_dev': [('x', 0.102), ('shared', 0.102)]})
    write('copy', {'arkit_dev': real, 'hypersim_dev': [('x', 0.10), ('shared', 0.30)]})
    every = verdict.verdict(tmp_path, 'ours', ['copy'], [0], draws=200, margin_share=0.05)
    clean = verdict.verdict(tmp_path, 'ours', ['copy'], [0], draws=200, margin_share=0.05, without=frozenset({'shared'}))
    assert every['absrel']['difference'] < 0 and clean['absrel']['difference'] > 0      # the shared room made the win
    assert abs(clean['margin'] - 0.005) < 1e-9 and clean['verdict'] == 'matches' and clean['left_out'] == ['shared']


def test_fitted_readout_job_rebuilds_the_big_copy(tmp_path, monkeypatch):
    monkeypatch.setattr(train, 'RUNS', tmp_path)
    monkeypatch.setattr(train, 'CAMPAIGN', tmp_path)
    monkeypatch.setattr(train, 'SPLITS', ())                                            # no scoring, only the wiring
    monkeypatch.setattr(bench, 'pick_device', lambda want: torch.device('cpu'))           # the job asks for the GPU
    monkeypatch.setattr(variants_loss, 'ReferenceFit', variants_loss.ReferenceFit)      # main() swaps it; put it back after
    (tmp_path / 'source__long').mkdir()
    torch.save({'model': copyb.MoGeBBlur().state_dict(), 'config': {'model': 'moge_b_blur'}}, tmp_path / 'source__long/last.pt')
    argv = ['copyb', '--run', 'reference_fit_b_blur__long', '--source', 'source__long']
    assert copyb.main(len(argv), *argv) == 0
    result = json.loads((tmp_path / 'experiments/reference_fit_b_blur__long/result.json').read_text())
    assert result['status'] == 'complete' and result['params'] == 104_743_592
