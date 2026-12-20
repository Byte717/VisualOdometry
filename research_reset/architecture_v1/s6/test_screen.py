"""Small synthetic regressions; no external access."""
from research_reset.prep.net import RangeFile


def test_adjacent_zip_members_across_partial_block():
    class Local:
        blob = bytes(range(30))

        def size_of(self, url):
            return len(self.blob)

        def get_range(self, url, start, end):
            return self.blob[start:end]

    fp = RangeFile(Local(), 'test')
    fp.BLOCK = 8
    assert fp.read(13) == Local.blob[:13]
    assert len(fp._cache[1]) == 8
    assert fp.read(12) == Local.blob[13:25]
    fp.seek(14)
    assert fp.read() == Local.blob[14:]


def test_manifest_and_learning_order():
    from .learn import order
    from .cache import rows
    r = rows()
    a, p, d = order(r, 61)
    b, q, e = order(r, 73)
    assert len(a) == len(set(a)) == 160 and p == q and d == e
    assert a != b and set(a) == set(b)
    scene = lambda i: (r[i]['dataset'], r[i]['scene'])
    assert not set(map(scene, a)).intersection(map(scene, d))
    assert len(set(map(scene, p))) == 32 == len(p) and len(d) == 128
    assert all(len(set(map(scene, a[j:j+40]))) == 40 for j in range(0, 160, 40))


def test_common_and_native_scale_metrics():
    import math
    import pytest
    import torch
    from .score import metrics
    z = torch.ones(10, 10)
    d = 2*z
    d[:2] = 4.
    common = d == 2
    rec = metrics(d, z, common, z.bool(), False)
    assert rec['valid'] == 80 and rec['native_valid'] == 100
    assert rec['raw'] == 1. and rec['aligned'] == 0 and rec['edge_f1'] is None
    assert rec['scale'] == pytest.approx(math.log(2))
    assert rec['native_raw'] == pytest.approx(1.4)


def test_scene_exclusion_precedes_dev_selection(tmp_path):
    from research_reset.evaluation.dev_eval import dev_frames
    for family in ('one', 'two'):
        (tmp_path/family).mkdir()
        (tmp_path/family/'.index.dev.txt').write_text('v1/f1\nv1/f2\nv2/f1\n')
    frames = dev_frames(tmp_path, ['one', 'two'], 3, exclude_groups=['one/v1', 'two/v2'])
    assert sorted(frames) == ['one/v2/f1', 'two/v1/f1', 'two/v1/f2']
