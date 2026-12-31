"""Stage 16: the taught term, the finer token grid, mirrored scoring and the stricter verdict."""
import numpy as np
import pytest
import torch

from research_reset.match import train, variants_moge
from research_reset.match.remote import camera, distil, flip, tokens, verdict, vitb

H, W = 480, 640
K = torch.tensor([[550.0, 0, 320], [0, 550, 240], [0, 0, 1]])


def batch():
    torch.manual_seed(1)
    u = torch.linspace(0, 1, W)
    depth = (2 + 2 * u).expand(2, H, W).clone()
    depth[0, :, :40] = 0                                                            # a padded border, as zoom-out leaves
    return {'image': torch.rand(2, 3, H, W), 'depth': depth, 'valid': depth > 0, 'K': K.repeat(2, 1, 1),
            'sharp': torch.tensor([True, False])}


def test_shape_gap_ignores_size_and_the_padded_border():
    inside = distil.content(batch()['valid'])
    assert not inside[0, :, :40].any() and inside[0, :, 40:].all() and inside[1].all()
    field = torch.rand(2, H, W)
    assert float(distil.shape_gap(field, field + 3.0, inside)) < 1e-6              # size is not shape
    other = field.clone()
    other[0, :, :40] = 99                                                          # junk in the border
    assert float(distil.shape_gap(field, other, inside)) < 1e-6
    assert float(distil.shape_gap(field, field * 2, inside)) > .05


def test_teacher_teaches_and_is_not_saved(tmp_path, monkeypatch):
    monkeypatch.setattr(train, 'RUNS', tmp_path)
    torch.manual_seed(0)
    teacher = vitb.Detail12Moge5BlurViTB(checkpoint_blocks=False)
    (tmp_path / distil.TEACHER).mkdir()
    torch.save({'model': teacher.state_dict()}, tmp_path / distil.TEACHER / 'last.pt')
    student = distil.Detail12Moge5BlurTaught().train()
    plain = variants_moge.Detail12Moge5Blur()
    loss, logs = student.loss(batch(), 0)
    loss.backward()
    assert torch.isfinite(loss) and logs['taught'] > 0
    assert list(student.state_dict()) == list(plain.state_dict())                  # no teacher inside
    assert sum(p.numel() for p in student.parameters()) == sum(p.numel() for p in plain.parameters())
    kept = student.__dict__['_teacher']
    assert not kept.training and all(p.grad is None for p in kept.parameters())
    assert all(torch.equal(a, b) for a, b in zip(kept.state_dict().values(), teacher.state_dict().values()))


def test_finer_grid_same_weights():
    torch.manual_seed(0)
    plain, fine = variants_moge.Detail12Moge5Blur().eval(), tokens.Detail12Moge5Blur1600().eval()
    fine.load_state_dict(plain.state_dict())
    image = torch.rand(1, 3, H, W)
    seen = []
    fine.encoder.register_forward_hook(lambda m, args, out: seen.append(args[1]))
    with torch.no_grad():
        a, b = plain(image)[0], fine(image)[0]
        fine.tokens = 1200
        assert torch.equal(fine(image)[0], a)                                      # only the token count differs
    assert seen[0] == (35, 46) and b.shape == a.shape


def test_mirrored_averages_log_depth_and_mirrors_the_camera():
    cameras = []

    def predict(image, K):
        cameras.append(None if K is None else float(K[0, 2]))
        ramp = np.tile(np.arange(1, image.shape[1] + 1, dtype=np.float32), (image.shape[0], 1))
        return ramp * (1 if image[0, 0, 0] < image[0, -1, 0] else 4)                # 4 x deeper on the mirror image
    image = np.zeros((4, 6, 3), np.uint8)
    image[:, :, 0] = np.arange(6)
    K = np.array([[500, 0, 4.0], [0, 500, 2], [0, 0, 1]])
    out = flip.mirrored(predict)(image, K)
    ramp = np.arange(1, 7, dtype=np.float32)
    assert cameras == [4.0, 1.0] and np.allclose(out[0], np.sqrt(ramp * 4 * ramp[::-1]))


def test_beats_needs_the_t_interval_too(tmp_path):
    def write(design, errors):
        folder = tmp_path / (design + '__long')
        folder.mkdir(exist_ok=True)
        for split, part in errors.items():
            lines = ['id,group,absrel,absrel_si,size'] + ['%s%d,%s,%r,%r,0' % (split, i, g, e, e) for i, (g, e) in enumerate(part)]
            (folder / ('per_image_%s_U.csv' % split)).write_text('\n'.join(lines) + '\n')
    flat = [('r%d' % i, .10) for i in range(10)]
    write('ours', {'arkit_dev': flat, 'hypersim_dev': [('a', .10), ('b', .10), ('c', .10)]})
    write('copy', {'arkit_dev': [(g, e + .02) for g, e in flat], 'hypersim_dev': [('a', .101), ('b', .11), ('c', .16)]})
    got = verdict.verdict(tmp_path, 'ours', ['copy'], [0], draws=4000)
    assert got['absrel']['high'] < 0 < got['absrel']['t_high']                    # three scenes: the bootstrap is too sure
    assert got['verdict'] != 'beats'
    write('copy', {'arkit_dev': [(g, e + .02) for g, e in flat], 'hypersim_dev': [('a', .12), ('b', .121), ('c', .119)]})
    assert verdict.verdict(tmp_path, 'ours', ['copy'], [0], draws=4000)['verdict'] == 'beats'
