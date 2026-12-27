import copy
import json
import math

import numpy as np
import pytest
import torch

from research_reset.hyb_gpu import config as C
from research_reset.hyb_gpu import evaluate as E
from research_reset.hyb_gpu import model as M

HYB, VITL = ({k: E.read_rows(p) for k, p in C.REF_CSV.items()}[n] for n in ('hyb221', 'vitl'))
native = pytest.mark.skipif(not (C.NATIVE / 'frames.jsonl').is_file() or not C.WEIGHTS['vitb'].is_file(),
                            reason='cohort frames or ViT-B weights not present')


def rows_of(groups, U, family='A', **extra):
    return [dict(id=f'{family}{i}', family=family, group=g, split='x', status='ok', reason='', U=u, K=u, oracle=u,
                 K_oracle=u, n_gt=100, n=100, n_excluded=0, mask='own', masked_out=0.0, **extra)
            for i, (g, u) in enumerate(zip(groups, U))]


def test_recorded_reads():
    for rows, want in ((HYB, (0.10205, 0.08698, 0.06562)), (VITL, (0.10229, 0.08630, 0.06356))):
        s = E.summarise(rows)
        assert s['ok'] == s['frames'] == 104 and len(s['families']) == 3
        assert [round(s[m], 5) for m in ('U', 'K', 'oracle')] == list(want)


def test_compare_matches_the_recorded_analysis():
    """VOD-E024_analysis/comparisons.csv, same estimator with another random stream."""
    c = E.compare(HYB, VITL)
    assert c['frames'] == 104 and c['dropped'] == c['own_mask_frames'] == 0
    for m, point, lb, ub in (('U', 1.7953, -4.199, 7.327), ('oracle', 4.7465, 1.911, 7.484), ('K', 1.5900, -3.248, 5.472)):
        assert c[m]['point'] == pytest.approx(point, abs=1e-3)
        assert c[m]['lb95'] == pytest.approx(lb, abs=0.35) and c[m]['ub95'] == pytest.approx(ub, abs=0.35)
    assert c['U']['families']['ARKitScenes']['point'] == pytest.approx(13.514, abs=1e-3)
    assert E.compare(HYB, VITL) == c


def test_compare_sign_dropped_frames_and_single_group():
    b = rows_of('ppqqrr', [0.1] * 6)
    a = [dict(r, U=0.05) for r in b]
    a[0].update(status='fail', reason='boom')
    c = E.compare(a, b)
    assert c['U']['point'] == pytest.approx(100 * math.log(0.5)) and c['U']['ub95'] < 0 and c['dropped'] == 1
    one = E.compare(rows_of('pp', [0.1, 0.2]), rows_of('pp', [0.1, 0.1]))
    assert math.isnan(one['U']['ub95']) and not one['U']['ub95'] < 0
    missing = E.compare(rows_of('pq', [0.1, 0.1]), rows_of('pq', [0.1, 0.1]) + rows_of('pq', [0.1, 0.1], 'B'))
    assert math.isnan(missing['U']['point'])


def test_a_lost_family_is_not_measured():
    """Through common() first, as in the final read: the cut tables no longer show the family they lost."""
    lost = [dict(r, status='fail', reason='boom') if r['family'] == 'Taskonomy' else r for r in HYB]
    fams = sorted({r['family'] for r in HYB})
    a, b = E.common(lost, VITL)
    c = E.compare(a, b, expected=fams)
    assert all(math.isnan(c[m][k]) for m in E.METRICS for k in ('point', 'lb95', 'ub95'))
    assert sorted(c['U']['families']) == fams and c['U']['families']['Taskonomy']['frames'] == 0
    s = E.summarise(a, fams)
    assert math.isnan(s['U']) and s['families']['Taskonomy']['frames'] == 0 and s['families']['Argoverse2']['U'] > 0
    assert E.compare(*E.common(HYB, VITL), expected=fams)['U'] == E.compare(HYB, VITL)['U']


@pytest.mark.parametrize('error', [torch.cuda.OutOfMemoryError('x'), RuntimeError('CUDA error: unknown error'), MemoryError()])
def test_device_errors_end_the_read(error, tmp_path, monkeypatch):
    """Amendment 39 item 1: only a fault of the frame gives a failed row."""
    model = torch.nn.Module()
    model.encoder = torch.nn.Linear(1, 1)
    rec = dict(id='a', family='A', group='g', split='x', bucket=None)

    def broken(e):
        def load(_):
            raise e
        return load
    monkeypatch.setattr(E, '_load', broken(error))
    with pytest.raises(type(error)):
        E.read(model, [rec], 'cpu')
    monkeypatch.setattr(E, '_load', broken(ValueError('bad picture')))
    assert E.read(model, [rec], 'cpu')[0]['reason'] == 'ValueError: bad picture'


def test_losses_count_a_frame_with_too_few_pixels(tmp_path):
    rec = dict(id='x', family='A', group='g', split='s')
    u = dict(status='fail', reason='too_few_pixels(20<50)', n_gt=500, n=20, n_excluded=480)
    row = E._wide({'U': u, 'K': dict(u, n=10, n_excluded=490)}, rec)
    E.write_rows(tmp_path / 'r.csv', rows_of('pq', [0.1, 0.1]) + [row, dict(rec, id='y', status='fail', reason='OSError')])
    back = E.read_rows(tmp_path / 'r.csv')
    assert E.losses(back, ['A', 'B']) == {'A': dict(frames=4, failed=2, excluded_px=490, n_gt=700),
                                          'B': dict(frames=0, failed=0, excluded_px=0, n_gt=0)}


def test_common_mask(tmp_path):
    ratio = np.exp(np.linspace(-0.2, 0.2, 100))
    holes = ratio.copy()
    holes[:30] = np.nan
    tables = []
    for name, r in (('a', ratio), ('b', holes)):
        np.savez(tmp_path / f'{name}.npz', U=np.log(r).astype(np.float32), K=np.log(ratio).astype(np.float32))
        n = int(np.isfinite(r).sum())
        tables.append(rows_of('p', [9.0], dump=str(tmp_path / f'{name}.npz')))
        tables[-1][0].update(n=n, n_excluded=100 - n)
    a, b = E.common(*tables)
    want = float(np.mean(np.abs(ratio[30:] - 1)))
    assert a[0]['U'] == pytest.approx(want, rel=1e-5) and b[0]['U'] == pytest.approx(want, rel=1e-5)
    assert a[0]['K'] == pytest.approx(want, rel=1e-5) and a[0]['n'] == b[0]['n'] == 70 and a[0]['mask'] == 'common'
    assert E.compare(a, b)['U']['point'] == pytest.approx(0) and E.compare(a, b)['own_mask_frames'] == 0
    (tmp_path / 'b.npz').unlink()
    assert E.compare(*tables)['own_mask_frames'] == 1


def test_gate_g38a():
    assert E.gate_g38a(HYB, VITL)[0]
    assert not E.gate_g38a(VITL, HYB)[0]
    assert not E.gate_g38a(HYB[:-1], VITL)[0]
    failed = copy.deepcopy(HYB)
    failed[3] = dict(failed[3], status='fail', reason='boom')
    ok, d = E.gate_g38a(failed, VITL)
    assert not ok and d['vitl']['ok'] and d['hyb221']['failed'] == {failed[3]['id']: 'boom'}
    shifted = [dict(r, U=r['U'] * 1.002) for r in HYB]          # mean within 0.5 %, median frame not
    assert not E.gate_g38a(shifted, VITL)[0]
    json.dumps(d)


def test_rows_round_trip(tmp_path):
    rows = HYB[:3] + [dict(id='x', family='A', group='007', split='s', status='fail', reason='a, "b"')]
    E.write_rows(tmp_path / 'r.csv', rows)
    back = E.read_rows(tmp_path / 'r.csv')
    assert back[3] == rows[3]
    assert all(back[i][m] == rows[i][m] for i in range(3) for m in E.METRICS)


@native
def test_dev_frames():
    f = E.dev_frames()
    assert len(f) == 104 and {r['split'] for r in f} == {'dev_select'} and len({(r['family'], r['group']) for r in f}) == 26


@native
def test_read_native_and_moge_format(tmp_path, monkeypatch):
    """Three frames read as npz and in MoGe's training format. The JPEG step alone moves a frame's AbsRel by several
    percent, so the format is checked against an npz that holds the decoded JPEG and the original depth."""
    from research_reset.data.interface import DepthSample
    from research_reset.training.moge_format import write_instance
    model, dev = M.load_teacher('vitb'), E.dev_frames()
    from moge.utils.io import read_image             # importable once load_teacher has set up the pinned source
    frames = [next(f for f in dev if f['family'] == fam) for fam in ('ARKitScenes', 'Argoverse2', 'Taskonomy')]
    rels, decoded = [], []
    for f in frames:
        with np.load(f['npz'], allow_pickle=False) as z:
            rgb, depth, valid = z['rgb'], z['depth'], z['valid']
            k = z['k'] if 'k' in z.files else z['K_norm']
        rgb = rgb.transpose(1, 2, 0) if rgb.shape[0] == 3 else rgb
        h, w = depth.shape
        K = np.array([[k[0, 0] * w, 0, k[0, 2] * w - 0.5], [0, k[1, 1] * h, k[1, 2] * h - 0.5], [0, 0, 1]])
        rels.append(f'{f["family"]}/{f["group"]}/{f["id"]}')
        write_instance(tmp_path, rels[-1], DepthSample(
            rgb=np.ascontiguousarray(rgb), depth=np.where(valid, depth, 0).astype(np.float32), valid=valid.astype(bool), K=K,
            dataset=f['family'], scene=f['group'], sample_id=rels[-1], split='test', exposure='test'))
        decoded.append(dict(f, npz=str(tmp_path / f'{f["id"]}.npz')))
        np.savez(decoded[-1]['npz'], rgb=read_image(tmp_path / rels[-1] / 'image.jpg'), depth=depth, valid=valid, k=k)
    a = E.read(model, frames, 'cpu', dump_dir=tmp_path / 'dump')
    b = E.read(model, E.moge_frames(tmp_path, rels), 'cpu')
    c = E.read(model, decoded, 'cpu')
    ref = {r['id']: r for r in E.read_rows(C.REF_CSV['vitb'])}
    for x, y, z in zip(a, b, c):
        assert x['status'] == y['status'] == 'ok' and (x['family'], x['group'], x['n_gt']) == (y['family'], y['group'], y['n_gt'])
        for m in ('U', 'K', 'oracle'):
            assert x[m] == pytest.approx(ref[x['id']][m], rel=2e-3)          # recorded on MPS
            assert y[m] == pytest.approx(z[m], rel=2e-3)                     # 16-bit log depth
        with np.load(x['dump']) as dump:
            assert np.nanmean(np.abs(np.exp(dump['U'].astype(np.float64)) - 1)) == pytest.approx(x['U'], rel=1e-4)
    for name, t in (('npz', a), ('moge', b), ('npz of the JPEG', c)):
        print(name, [[round(r[m], 5) for m in E.GATE_METRICS] for r in t])
    broken = E.read(model, [dict(frames[0], npz='/nonexistent.npz')], 'cpu')
    assert broken[0]['status'] == 'fail' and 'FileNotFoundError' in broken[0]['reason']

    def full(*a, **k):
        raise OSError(28, 'No space left on device')
    monkeypatch.setattr(np, 'savez', full)                      # not a fault of the frame: the read stops
    with pytest.raises(OSError, match='No space'):
        E.read(model, frames[:1], 'cpu', dump_dir=tmp_path / 'dump2')


@native
def test_read_refuses_mixed_precision():
    model = M.load_teacher('vitb')
    model.enable_mixed_precision()
    with pytest.raises(ValueError, match='autocast'):
        E.read(model, [], 'cpu')
    with pytest.raises(ValueError, match='fp32'):
        E.read(M.load_teacher('vitb').to(torch.bfloat16), [], 'cpu')
