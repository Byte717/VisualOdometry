"""remote/consistency.py: the changed photo, its camera and the correspondence between predictions are exact."""
import numpy as np

from research_reset.match import bench
from research_reset.match.remote import consistency as cs

H, W = 96, 128


def scene():
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    depth = 2.0 + 1.5 * (x / W) + 1.0 * (y / H)                                      # a tilted plane, 2 to 4.5 m
    image = np.zeros((H, W, 3), np.uint8)
    image[..., 0] = np.clip(depth / 5 * 255, 0, 255).astype(np.uint8)                # the photo carries its own depth
    K = np.array([[100, 0, 63.5], [0, 100, 47.5], [0, 0, 1]], np.float32)
    return image, depth, K


def depth_of(image):
    return image[..., 0].astype(np.float32) / 255 * 5


def test_camera_and_labels_follow_the_change():
    image, depth, K = scene()
    for cond in cs.CONDITIONS:
        image2, depth2, K2, (x0, y0, sx, sy) = cs.change(image, depth, K, cond)
        assert image2.shape[:2] == depth2.shape
        # the point seen at original pixel (px, py) lands at ((px - x0) sx, (py - y0) sy) and its ray is unchanged
        px, py = x0 + 20, y0 + 15
        ray = ((px - K[0, 2]) / K[0, 0], (py - K[1, 2]) / K[1, 1])
        qx, qy = (px - x0) * sx, (py - y0) * sy
        ray2 = ((qx - K2[0, 2]) / K2[0, 0], (qy - K2[1, 2]) / K2[1, 1])
        assert np.allclose(ray, ray2, atol=1e-5), cond
    _, _, K2, _ = cs.change(image, depth, K, 'zoom')
    assert K2[0, 0] == np.float32(100 * 128 / round(128 / 1.3))


def test_a_perfect_model_is_consistent_and_a_wrong_correspondence_would_not_be(monkeypatch):
    image, depth, K = scene()
    monkeypatch.setattr(bench, 'items', lambda split, limit=None: iter([{'id': 'a', 'group': 'g', 'image': image, 'depth': depth, 'K': K}]))
    monkeypatch.setattr(cs, 'predict', lambda model, device, im, cam: (depth_of(im), 0.8))
    rows = cs.measure(None, 'cpu', 'arkit_dev', 1)
    assert {r['cond'] for r in rows} == set(cs.CONDITIONS) and len(rows) == 2 * len(cs.CONDITIONS)
    for r in rows:
        assert r['consistency'] < 0.03, (r['cond'], r['consistency'])             # quantisation and resampling only
    # the same predictions compared on a grid shifted by 10 pixels differ by far more
    image2, depth2, K2, (x0, y0, sx, sy) = cs.change(image, depth, K, 'wide')
    right = cs.align(depth_of(image), (x0, y0, sx, sy), depth2.shape)
    wrong = cs.align(depth_of(image), (x0 + 10, y0, sx, sy), depth2.shape)
    assert np.abs(np.log(depth_of(image2) / right)).mean() < 0.02 < np.abs(np.log(depth_of(image2) / wrong)).mean()


def test_compare_pairs_photos_and_reports_the_reduction(tmp_path):
    for run, level in (('new', 0.02), ('base', 0.04)):
        rows = [{'id': 'p%d' % i, 'group': 'g%d' % (i // 3), 'cond': c, 'protocol': p, 'consistency': level, 'bias': 0.0, 'absrel': 0.1, 'absrel_si': 0.05, 'focal_error': float('nan')}
                for i in range(12) for c in cs.CONDITIONS for p in 'UK']
        for split in cs.SETS:
            cs.write(tmp_path / run / ('consistency_%s.csv' % split), rows)
    got = cs.compare(tmp_path, ['new'], ['base'])
    assert abs(got['arkit_dev/U']['relative_reduction'] - 0.5) < 1e-9 and got['arkit_dev/U']['photos'] == 12
    assert got['arkit_dev/U']['difference'][2] < 0                                       # the whole interval is below zero
