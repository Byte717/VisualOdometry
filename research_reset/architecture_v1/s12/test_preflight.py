import io
from zipfile import ZipFile

import numpy as np
import pytest

from research_reset.prep.net import BudgetExceeded, RemoteZip, sha256_file
from .booster import calibration, pack
from .data import ARMS, original_grid
from .stream import SelectiveStore, copy_member
from .train import schedule


class Response:
    def __init__(self, status, headers, data):
        self.status_code, self.headers, self.raw = status, headers, io.BytesIO(data)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass


def test_transport_rejects_wrong_range_and_meters_before_reading(tmp_path, monkeypatch):
    store = SelectiveStore(tmp_path, 8)
    data = b'abcdefgh'

    def serve(url, headers, **kwargs):
        start, end = map(int, headers['Range'].removeprefix('bytes=').split('-'))
        body = data[start:end + 1]
        return Response(206, {'Content-Range': f'bytes {start}-{end}/8', 'Content-Length': str(len(body))}, body)

    monkeypatch.setattr(store.session, 'get', serve)
    assert store.get_range('https://example.com/z', 2, 5) == b'cde'
    assert store.state == {'bytes': 3, 'requests': 1}
    assert SelectiveStore(tmp_path, 8).state == store.state
    response = Response(206, {'Content-Range': 'bytes 0-5/8', 'Content-Length': '6'}, data[:6])
    monkeypatch.setattr(store.session, 'get', lambda *args, **kwargs: response)
    with pytest.raises(BudgetExceeded):
        store.get_range('https://example.com/z', 0, 6)
    with pytest.raises(OSError, match='Wrong returned range'):
        store.get_range('https://example.com/z', 1, 7)
    assert response.raw.tell() == 0 and store.state['bytes'] == 3


def test_large_zip_member_uses_bounded_ranges(tmp_path):
    archive_path = tmp_path / 'source.zip'
    payload = b'repeated-bytes-!' * (1 << 20)
    with ZipFile(archive_path, 'w') as handle:
        handle.writestr('label.npy', payload)

    class FileStore(SelectiveStore):
        def size_of(self, url):
            return archive_path.stat().st_size

        def get_range(self, url, start, end):
            assert 0 < end - start < 5 << 20
            self.charge(end - start)
            with archive_path.open('rb') as handle:
                handle.seek(start)
                return handle.read(end - start)

    store = FileStore(tmp_path / 'ledger', 24_000_000)
    archive = RemoteZip(store, 'https://example.com/z')
    dest = tmp_path / 'label.npy'
    with pytest.raises(ValueError, match='per-file bounds'):
        copy_member(archive, 'label.npy', dest, 100)
    digest = copy_member(archive, 'label.npy', dest, 64_000_000)
    assert dest.read_bytes() == payload and sha256_file(dest) == digest


def test_booster_uses_rectified_focal_and_metric_baseline():
    def projection(tag, tx):
        return (f'<{tag} type_id="opencv-matrix"><rows>3</rows><cols>4</cols><dt>d</dt>'
                f'<data>100 0 1.5 {tx} 0 100 1.5 0 0 0 1 0</data></{tag}>')

    xml = ('<?xml version="1.0"?><opencv_storage>' + projection('proj_matL', 0) +
           projection('proj_matR', -10_000) + '<wL>4</wL><hL>4</hL>'
           '<baselineLR>100</baselineLR></opencv_storage>').encode()
    k, baseline, shape = calibration(xml)
    d = np.full(shape, 5., np.float32)
    d[:, 0] = 0
    result = pack(np.zeros((*shape, 3), np.uint8), d, np.zeros(shape, np.uint8), k, baseline)
    assert np.isnan(result['z'][:, 0]).all()
    assert (result['z'][:, -1] == 2).all()
    assert np.allclose(result['intrinsics'][0], [25., 0., .5])


def test_schedule_matches_low_high_and_views_within_each_source():
    for arm in ARMS:
        rows = schedule(arm)
        assert sum(r['images'] for r in rows) == 384
        assert sum(r['image_tokens'] for r in rows) == 536_832
        for source in {r['stream'] for r in rows}:
            group = {(r['view'], r['tokens']): r['images'] for r in rows if r['stream'] == source}
            assert group[0, 1200] == group[1, 1200]
            assert group[0, 1728] == group[1, 1728]
            assert 3 * group[0, 1200] == 5 * group[0, 1728]


def test_sparse_resize_uses_nearest_surface_and_keeps_unknown():
    depth = np.full((576, 768), np.nan, np.float32)
    depth[12, 10], depth[13, 11] = 9., 6.
    result = original_grid(depth, 'C')
    assert result[6, 5] == 6.
    assert np.isfinite(result).sum() == 1
