"""Tests of acquire.py on made-up photos only (no network, no dataset). usage: python test_acquire.py   (pytest finds the same tests)"""
import csv
import glob
import gzip
import hashlib
import io
import json
import math
import os
import sqlite3
import sys
import tarfile
import tempfile

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import acquire as A  # noqa: E402


def synth(seed, w=800, h=600):
    """A photo-like made-up image: smooth waves plus a few flat boxes."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w] / max(w, h)
    a = np.zeros((h, w, 3))
    for c in range(3):
        for _ in range(5):
            fx, fy, ph = rng.uniform(.3, 3), rng.uniform(.3, 3), rng.uniform(0, 2 * np.pi)
            a[..., c] += rng.uniform(.3, 1) * np.sin(2 * np.pi * (fx * x + fy * y) + ph)
    for _ in range(6):
        x0, y0 = rng.integers(0, w - 60), rng.integers(0, h - 60)
        a[y0:y0 + rng.integers(30, h // 2), x0:x0 + rng.integers(30, w // 2)] = rng.uniform(-2, 2, 3)
    a = (a - a.min()) / (a.max() - a.min()) * 255
    return Image.fromarray(a.astype(np.uint8))


def jpeg(img, q=95, exif=None):
    b = io.BytesIO()
    img.save(b, 'JPEG', quality=q, **({'exif': exif} if exif is not None else {}))
    return b.getvalue()


def make_exif(orientation=None, f35=None, focal=None, make=None, model=None, px=None, software=None):
    ex = Image.Exif()
    if orientation:
        ex[0x0112] = orientation
    if make:
        ex[0x010F] = make
    if model:
        ex[0x0110] = model
    if software:
        ex[0x0131] = software
    ifd = ex.get_ifd(0x8769)
    if f35:
        ifd[0xA405] = f35
    if focal:
        ifd[0x920A] = focal
    if px:
        ifd[0xA002], ifd[0xA003] = px
    return ex


def cand(key, source='openimages', **kw):
    c = {'key': key, 'source': source, 'licence': 'CC BY 2.0', 'url': f'https://example.invalid/{key}.jpg', 'split': 'train', 'group': key,
         'exif': None}
    c.update(kw)
    return c


# ---------- perceptual hash ----------
def test_dct_matrix_matches_definition():
    v = np.random.default_rng(0).normal(size=32)
    direct = [2 * sum(v[n] * math.cos(math.pi * k * (2 * n + 1) / 64) for n in range(32)) for k in range(32)]
    assert np.allclose(A._DCT32 @ v, direct)


def test_phash_stable_under_resize_and_jpeg():
    worst_same = 0
    for s in range(6):
        im = synth(s)
        h0 = A.phash(im)
        assert 0 <= h0 < 2 ** 64
        for w in (1024, 512, 300):
            worst_same = max(worst_same, A.hamming(h0, A.phash(im.resize((w, w * 3 // 4), Image.Resampling.BOX))))
        for q in (95, 75, 50):
            worst_same = max(worst_same, A.hamming(h0, A.phash(Image.open(io.BytesIO(jpeg(im, q))))))
    diff = [A.hamming(A.phash(synth(i)), A.phash(synth(j))) for i in range(6) for j in range(i + 1, 6)]
    assert worst_same <= 6, worst_same
    assert min(diff) > A.PHASH_DROP, diff


def test_dedupe_threshold_boundary_and_popcount():
    ev = 0x0123456789ABCDEF

    def flip(v, n):
        return v ^ ((1 << n) - 1)
    pool = [flip(ev, 9), flip(ev, 10), flip(ev, 11), flip(ev, 40), ev]
    d, arg = A.min_distances(pool, [ev, flip(ev, 64)])
    assert d.tolist() == [9, 10, 11, 24, 0] and arg.tolist() == [0, 0, 0, 1, 0]
    assert [x <= A.PHASH_DROP for x in d.tolist()] == [True, True, False, False, True]
    x = np.random.default_rng(1).integers(0, 2 ** 63, 1000, dtype=np.uint64) * np.uint64(2) + np.uint64(1)
    assert (A.popcount64(x) == A.popcount64(x, force_lut=True)).all()
    assert A.popcount64(np.array([2 ** 64 - 1], dtype=np.uint64)).tolist() == [64]


# ---------- 35 mm conversion and EXIF rules ----------
def test_35mm_conversion_conventions():
    assert abs(A.fov_x_deg(36, 3000, 2000) - 2 * math.degrees(math.atan(18 / 36))) < 1e-9      # 3:2: both conventions agree
    assert abs(A.fov_x_deg(36, 3000, 2000, 'width') - A.fov_x_deg(36, 3000, 2000)) < 1e-9
    t = lambda f, w, h, c: math.tan(math.radians(A.fov_x_deg(f, w, h, c)) / 2)   # noqa: E731
    assert abs(t(28, 4000, 3000, 'diagonal') / t(28, 4000, 3000, 'width') - 0.96148) < 1e-4    # 4:3: width-based is 4.0% too wide
    assert abs(t(28, 1920, 1080, 'diagonal') / t(28, 1920, 1080, 'width') - 1.04749) < 1e-4    # 16:9: width-based is 4.5% too narrow
    assert abs(A.fov_x_deg(36, 2000, 3000) - 2 * math.degrees(math.atan(12 / 36))) < 1e-9      # portrait: the short side is 24 mm


def test_exif_rules():
    ok = {'focal35_mm': 36.0, 'px_w': 6000, 'px_h': 4000, 'make': 'X', 'model': 'Y'}
    fov, rule, f35, src = A.fov_from_exif(ok, 1024, 683)
    assert rule == 'ok' and src == 'exif' and abs(fov - 53.13) < 0.05
    assert A.fov_from_exif(ok, 683, 1024)[1] == 'ok'                                  # EXIF dims are pre-rotation; aspect is compared long/short
    assert A.fov_from_exif(ok, 1024, 1024)[1] == 'aspect_not_sensor'                   # square crop
    assert A.fov_from_exif(ok, 1024, 768)[1] == 'aspect_mismatch_exif_dims'            # 4:3 crop of a 3:2 frame
    assert A.fov_from_exif(dict(ok, software='Adobe Photoshop Lightroom 6.0'), 1024, 683)[1] == 'edited_software'
    assert A.fov_from_exif(dict(ok, software='Ver.1.01'), 1024, 683)[1] == 'ok'
    assert A.fov_from_exif(dict(ok, crop_hint=True), 1024, 683)[1] == 'crop_hint'
    assert A.fov_from_exif(dict(ok, digital_zoom=2.0), 1024, 683)[1] == 'digital_zoom'
    assert A.fov_from_exif(dict(ok, digital_zoom=1.0), 1024, 683)[1] == 'ok'
    assert A.fov_from_exif(dict(ok, focal35_mm=12), 1024, 683)[1] == 'focal35_out_of_range'
    assert A.fov_from_exif(dict(ok, focal35_mm=400), 1024, 683)[1] == 'focal35_out_of_range'
    assert A.fov_from_exif(None, 1024, 683)[1] == 'no_exif'
    assert A.fov_from_exif({'focal_mm': 5.0, 'make': 'Foo', 'model': 'Bar'}, 1024, 768)[1] == 'no_focal35'
    fov, rule, f35, src = A.fov_from_exif({'focal_mm': 50.0, 'make': 'NIKON CORPORATION', 'model': 'NIKON D700'}, 1024, 683)
    assert rule == 'ok' and src == 'table' and abs(f35 - 50 * A.FF_DIAG / math.hypot(35.9, 24.0)) < 1e-2
    assert A.fov_from_exif({'focal_mm': 14.0, 'make': 'Panasonic', 'model': 'DMC-GH4'}, 1024, 683)[1] == 'aspect_not_native_sensor'
    assert A.fov_from_exif({'focal_mm': 14.0, 'make': 'Panasonic', 'model': 'DMC-GH4'}, 1024, 768)[1] == 'ok'
    sf = lambda make, model: A.sensor_for(make, model)   # noqa: E731
    assert sf('NIKON CORPORATION', 'NIKON D3')[0] == 35.9 and sf('NIKON CORPORATION', 'NIKON D3000')[0] == 23.5
    assert sf('Canon', 'Canon EOS 5D Mark II')[0] == 36.0 and sf('Canon', 'Canon EOS 50D')[0] == 22.3 and sf('Canon', 'Canon EOS 7D')[0] == 22.3
    assert sf('Canon', 'Canon EOS-1D Mark IV') is None and sf('Canon', 'Canon EOS 5DS') is None
    assert sf('SONY', 'ILCE-7M3')[0] == 35.8 and sf('SONY', 'ILCE-6000')[0] == 23.5 and sf('Panasonic', 'DMC-LX100') is None


def test_exif_parsers():
    pid, ex = A.parse_webscope_exif_line('123\tMake:Canon,Model:Canon+EOS+450D,Focal+Length:18+mm,Focal+Length+%2835mm+format%29:29+mm,Software:Ver.1\n')
    assert pid == 123 and ex['focal_mm'] == 18 and ex['make'] == 'Canon' and ex['model'] == 'Canon EOS 450D'
    assert A.norm_exif({'FocalLengthIn35mmFilm': '29 mm'})['focal35_mm'] == 29
    meta = json.dumps({'data': {'Make': 'Apple', 'Model': 'iPad Air', 'Orientation': 1, 'FocalLength': '33/10', 'FocalLengthIn35mmFilm': 42,
                                'Software': '9.1', 'GPSLatitude': 35.8487, 'GPSLongitude': 14.5065}}).encode()
    ex, lat, lon = A.commons_meta(meta)
    assert ex['focal_mm'] == 3.3 and ex['focal35_mm'] == 42 and abs(lat - 35.8487) < 1e-9 and abs(lon - 14.5065) < 1e-9
    assert A.norm_exif({'HasCrop': 'True', 'FocalLengthIn35mmFilm': 28})['crop_hint'] is True
    assert A.norm_exif({'CropLeft': '0', 'FocalLengthIn35mmFilm': 28})['crop_hint'] is False


# ---------- storing photos: orientation, Open Images rotation, resize ----------
def _marker_image(w, h):
    a = np.full((h, w, 3), 128, np.uint8)
    a[:40, :40] = (255, 0, 0)          # red block at the top-left corner of the UPRIGHT photo
    return Image.fromarray(a)


def test_store_applies_exif_orientation_and_fov_uses_upright_width():
    with tempfile.TemporaryDirectory() as td:
        upright = _marker_image(400, 600)                                    # portrait, as the photographer meant it
        sensor = upright.transpose(Image.Transpose.ROTATE_90)                # 600x400 as written by the camera; tag 6 = rotate 90 CW to view
        raw = jpeg(sensor, 98, make_exif(orientation=6, f35=36, make='X', model='Y', px=(600, 400)))
        assert Image.open(io.BytesIO(raw)).getexif().get(0x0112) == 6
        rec = A.store_photo(raw, cand('openimages_ori'), td)
        jp, js = A.stage_paths(td, 'openimages_ori')
        stored = Image.open(jp)
        assert stored.size == (400, 600) and (rec["w"], rec["h"]) == (400, 600)
        assert stored.getexif().get(0x0112) in (None, 1)                     # no orientation tag left: labelers read pixels as stored
        a = np.asarray(stored.convert('RGB')).astype(int)
        assert a[10, 10, 0] > 200 and a[10, 10, 1] < 60 and a[-10, -10, 0] < 160   # marker top-left after the fix
        assert rec['fov_rule'] == 'ok' and abs(rec['fov_x_exif'] - 2 * math.degrees(math.atan(12 / 36))) < 0.05   # portrait: 36.87 deg, not 53.13
        assert json.load(open(js))['fov_x_exif'] == rec['fov_x_exif']


def test_store_keeps_already_upright_thumbnail_but_drops_tag():
    with tempfile.TemporaryDirectory() as td:
        upright = _marker_image(400, 600)
        raw = jpeg(upright, 98, make_exif(orientation=6))                    # e.g. a renderer rotated the pixels and kept the tag
        rec = A.store_photo(raw, cand('commons_abc', 'commons', expect_wh=[400, 600]), td)
        stored = Image.open(A.stage_paths(td, 'commons_abc')[0])
        assert stored.size == (400, 600) and stored.getexif().get(0x0112) in (None, 1)
        assert np.asarray(stored)[10, 10, 0] > 200 and rec["w"] == 400


def test_store_openimages_rotation_and_resize():
    with tempfile.TemporaryDirectory() as td:
        raw = jpeg(_marker_image(600, 400))
        rec = A.store_photo(raw, cand('openimages_rot', rotation_ccw=90), td)
        a = np.asarray(Image.open(A.stage_paths(td, 'openimages_rot')[0])).astype(int)
        assert (rec["w"], rec["h"]) == (400, 600) and a[-10, 10, 0] > 200 and a[10, 10, 0] < 160   # CCW: top-left goes to bottom-left
        big = jpeg(synth(3, 3000, 2000))
        rec = A.store_photo(big, cand('openimages_big'), td)
        assert (rec['w0'], rec['h0'], rec['w'], rec['h']) == (3000, 2000, 1024, 683)
        small = jpeg(synth(4, 640, 480))
        rec = A.store_photo(small, cand('openimages_small'), td)
        assert open(A.stage_paths(td, 'openimages_small')[0], 'rb').read() == small        # original bytes kept when nothing changes
        assert rec['exif'] is None and rec['fov_x_exif'] is None and rec['fov_rule'] == 'no_exif'
        for bad in (jpeg(synth(5, 900, 200)), jpeg(synth(6, 200, 150)), b'<html>not found</html>'):
            try:
                A.store_photo(bad, cand('openimages_bad'), td)
                raise AssertionError('should have failed')
            except AssertionError:
                raise
            except Exception:
                pass


# ---------- filters, licences, keys ----------
def test_filters_licences_and_keys():
    assert A.keyword_hit('Day trip to Karlsruhe') and A.keyword_hit('Karlsruher+Schloss') and A.keyword_hit('kitti,car')
    assert A.keyword_hit('Oxfordshire fields') and A.keyword_hit('new+york+city')
    assert not A.keyword_hit('my kitties') and not A.keyword_hit('Queensland beach') and not A.keyword_hit('Paris at night')
    assert A.geo_excluded(49.01, 8.40) and A.geo_excluded(40.73, -74.05) and A.geo_excluded(51.0, -1.0)
    assert A.geo_excluded(44.0, -70.0) and not A.geo_excluded(48.8566, 2.3522) and not A.geo_excluded(None, None) and not A.geo_excluded(0, 0)
    assert A.licence_code('https://creativecommons.org/licenses/by/2.0/') == 'CC BY 2.0'
    assert A.licence_code('http://creativecommons.org/licenses/by-nc-nd/2.0/') == 'CC BY-NC-ND 2.0'
    assert A.licence_code('Attribution-NoDerivs License') == 'CC BY-ND 2.0'
    assert A.licence_code('CC BY-SA 4.0') == 'CC BY-SA 4.0' and A.licence_code('Public domain') == 'PD' and A.licence_code('CC0') == 'CC0'
    assert A.licence_code('GFDL').startswith('other')
    assert A.licence_ok('CC BY-NC-ND 2.0', 'all') and not A.licence_ok('CC BY-NC-ND 2.0', 'no-nd') and A.licence_ok('CC BY-NC 2.0', 'no-nd')
    assert not A.licence_ok('CC BY-SA 4.0', 'permissive') and A.licence_ok('CC BY-SA 4.0', 'no-nc-nd') and not A.licence_ok('other:GFDL', 'all')
    # multimedia-commons key of a real record, checked against the bucket on 2026-12-28 (HTTP 200)
    assert A.yfcc_hash('http://farm1.staticflickr.com/1/28605_d138ef7b45.jpg') == 'b75c2d5c2ed427a78037a8e67ed79b3'
    assert A.yfcc_url('http://farm1.staticflickr.com/1/28605_d138ef7b45.jpg') == \
        'https://multimedia-commons.s3.amazonaws.com/data/images/b75/c2d/b75c2d5c2ed427a78037a8e67ed79b3.jpg'
    assert A.yfcc_url('http://farm4.staticflickr.com/3663/3380743912_17bcd8a14c.jpg', 'flickr') == \
        'https://live.staticflickr.com/3663/3380743912_17bcd8a14c_b.jpg'
    assert A.split_of('alice', 0.0) == 'train' and A.split_of('alice', 1.0) == 'dev_holdout'


# ---------- selection on made-up metadata ----------
def test_select_openimages_one_per_author_and_strata():
    with tempfile.TemporaryDirectory() as td:
        info, labels = os.path.join(td, 'info.csv'), os.path.join(td, 'labels.csv')
        cols = ['ImageID', 'Subset', 'OriginalURL', 'OriginalLandingURL', 'License', 'AuthorProfileURL', 'Author', 'Title', 'OriginalSize',
                'OriginalMD5', 'Thumbnail300KURL', 'Rotation']
        rows, lab = [], [('ImageID', 'Source', 'LabelName', 'Confidence')]
        for i in range(40):
            iid = f'{i:016x}'
            author = f'https://www.flickr.com/people/u{i % 10}/'           # 10 authors, 4 photos each
            title = 'Trip to Karlsruhe' if i == 5 else f'photo {i}'
            rot = 'nan' if i == 6 else '0'
            rows.append([iid, 'train', '', '', 'https://creativecommons.org/licenses/by/2.0/', author, f'U{i % 10}', title, '1', 'x', '', rot])
            mid = '/m/06ht1' if i % 2 == 0 else '/m/0cgh4'                   # Room / Building
            lab.append((iid, 'verification', mid, '1'))
            if i == 8:
                lab.append((iid, 'verification', '/m/02csf', '1'))          # Drawing -> excluded
        with open(info, 'w', newline='') as f:
            csv.writer(f).writerows([cols] + rows)
        with open(labels, 'w', newline='') as f:
            csv.writer(f).writerows(lab)
        out, st = A.select_openimages(info, labels, 100, 0, {'indoor': .5, 'urban': .5})
        groups = [c['group'] for c in out]
        assert len(groups) == len(set(groups)) == 10                          # one photo per photographer
        ids = {c['key'] for c in out}
        assert 'openimages_' + f'{5:016x}' not in ids and 'openimages_' + f'{6:016x}' not in ids and 'openimages_' + f'{8:016x}' not in ids
        assert st['drop_keyword'] == 1 and st['drop_rotation_unknown'] == 1 and st['drop_nonphoto_label'] == 1
        assert {c['stratum'] for c in out} == {'indoor', 'urban'}
        out2, _ = A.select_openimages(info, labels, 4, 0, {'indoor': .5, 'urban': .5})
        assert [c['key'] for c in out2] == [c['key'] for c in out[:4]]       # a larger n extends the same list
        assert all(A.KEY_RE.match(c['key']) for c in out)


def test_select_yfcc_filters():
    with tempfile.TemporaryDirectory() as td:
        db = os.path.join(td, 'y.sql')
        con = sqlite3.connect(db)
        con.execute('CREATE TABLE yfcc100m_dataset (photoid integer primary key, uid text, unickname text, datetaken text, dateuploaded text, '
                    'capturedevice text, title text, description text, usertags text, machinetags text, longitude text, latitude text, '
                    'accuracy integer, pageurl text, downloadurl text, licensename text, licenseurl text, serverid integer, farmid integer, '
                    'secret text, secretoriginal text, ext text, marker integer)')
        lic = 'http://creativecommons.org/licenses/by-nc-nd/2.0/'
        rows = []
        for pid in range(1, 31):
            uid = f'{pid % 6}@N00'
            title = 'kitti+test' if pid == 7 else 'holiday'
            lon, lat = ('8.40', '49.01') if pid == 8 else ('2.35', '48.85')
            marker = 1 if pid == 9 else 0
            rows.append((pid, uid, '', '', '', 'Canon', title, '', '', '', lon, lat, 12, f'http://www.flickr.com/photos/{uid}/{pid}/',
                         f'http://farm1.staticflickr.com/1/{pid}_abcdef1234.jpg', 'Attribution-NonCommercial-NoDerivs License', lic, 1, 1,
                         'abcdef1234', 'abcdef1234', 'jpg', marker))
        con.executemany('INSERT INTO yfcc100m_dataset VALUES (' + ','.join('?' * 23) + ')', rows)
        con.commit()
        con.close()
        out, st = A.select_yfcc(db, 100, 0)
        assert len({c['group'] for c in out}) == len(out) == 6
        assert not {7, 8, 9} & {c['photoid'] for c in out}
        assert st['drop_video'] == 1 and st.get("drop_keyword", 0) + st.get("skip_user_cap", 0) >= 1 and all(c['licence'] == 'CC BY-NC-ND 2.0' for c in out)
        out_nd, _ = A.select_yfcc(db, 100, 0, policy='no-nd')
        assert out_nd == []
        assert A.select_yfcc(db, 100, 0, exif_ids=np.array([1, 2, 3], np.int64))[0][0]['photoid'] in (1, 2, 3)


def _dump_bytes(rows):
    head = (b"-- MySQL dump\nCREATE TABLE `image` (\n  `img_name` varbinary(255) NOT NULL DEFAULT '',\n  `img_size` bigint(20),\n"
            b"  `img_width` int(5),\n  `img_height` int(5),\n  `img_metadata` mediumblob NOT NULL,\n  `img_bits` int(3),\n"
            b"  `img_media_type` enum('BITMAP'),\n  `img_major_mime` enum('image'),\n  `img_minor_mime` varbinary(100),\n"
            b"  `img_description_id` bigint(20),\n  `img_actor` bigint(20),\n  `img_timestamp` binary(14),\n  `img_sha1` varbinary(32),\n"
            b"  PRIMARY KEY (`img_name`)\n) ENGINE=InnoDB;\nINSERT INTO `image` VALUES\n")
    body = b',\n'.join(rows) + b';\n'
    return head + body


def _row(name, w, h, meta, actor, sha, mime=b'jpeg'):
    m = json.dumps({'data': meta}).replace('\\', '\\\\').replace('"', '\\"').replace("'", "\\'").encode()
    n = name.replace("'", "\\'").encode()
    return b"('" + n + b"',100," + str(w).encode() + b',' + str(h).encode() + b",'" + m + b"',8,'BITMAP','image','" + mime + \
        b"',1," + str(actor).encode() + b",'20200101000000','" + sha.encode() + b"')"


def test_sql_parser_and_select_commons():
    good = {'Make': 'NIKON CORPORATION', 'Model': 'NIKON D700', 'FocalLength': '500/10', 'FocalLengthIn35mmFilm': 50, 'Software': 'Ver.1.00 '}
    rows = [_row("A_photo's_name.jpg", 4256, 2832, good, 1, 'sha1aaa'),
            _row('B.jpg', 4256, 2832, good, 1, 'sha1bbb'),                                     # same uploader as A
            _row('C_Karlsruhe.jpg', 4256, 2832, good, 2, 'sha1ccc'),                           # place name
            _row('D.jpg', 4256, 2832, dict(good, GPSLatitude=40.73, GPSLongitude=-73.99), 3, 'sha1ddd'),   # New York GPS
            _row('E.jpg', 4256, 2832, dict(good, Software='Adobe Photoshop CS6'), 4, 'sha1eee'),
            _row('F.jpg', 3000, 3000, good, 5, 'sha1fff'),                                     # square
            _row('G.png', 4256, 2832, good, 6, 'sha1ggg', b'png'),
            _row('H.jpg', 4000, 3000, {'Make': 'Canon', 'Model': 'Canon PowerShot S95', 'FocalLength': '6/1'}, 7, 'sha1hhh'),   # no 35mm, no table
            _row('I.jpg', 2832, 4256, good, 8, 'sha1iii')]
        # portrait, ok
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, 'image.sql.gz')
        with gzip.open(p, 'wb') as f:
            f.write(_dump_bytes(rows))
        with gzip.open(p, 'rb') as f:
            parsed = list(A.iter_sql_rows(f, 'image'))
        assert len(parsed) == 9 and A.sql_unescape(parsed[0]['img_name']) == b"A_photo's_name.jpg"
        assert A.commons_meta(A.sql_unescape(parsed[0]['img_metadata']))[0]['focal35_mm'] == 50
        out, st = A.select_commons(p, 100, 0)
        keys = sorted(c['key'] for c in out)
        assert len([k for k in keys if k in ('commons_sha1aaa', 'commons_sha1bbb')]) == 1 and 'commons_sha1iii' in keys
        assert not {'commons_sha1ccc', 'commons_sha1ddd', 'commons_sha1eee', 'commons_sha1fff', 'commons_sha1ggg', 'commons_sha1hhh'} & set(keys)
        assert st['drop_keyword'] == 1 and st['drop_geo'] == 1 and st['drop_exif_edited_software'] == 1 and st['drop_exif_no_focal35'] == 1


# ---------- dedupe and shards ----------
def _args(root, *argv):
    a = A.build_parser().parse_args(['--root', root] + list(argv))
    a.root = os.path.abspath(a.root)
    return a


def test_dedupe_and_shard_contract():
    with tempfile.TemporaryDirectory() as td:
        root = os.path.join(td, 'ng')
        for i in range(5):
            raw = jpeg(synth(10 + i, 1200, 800), 92, make_exif(f35=28, make='X', model='Y') if i == 0 else None)
            A.store_photo(raw, cand(f'openimages_{i:04d}', licence='CC BY 2.0'), os.path.join(root, 'stage', 'openimages'))
        A.store_photo(jpeg(synth(10, 1200, 800), 80), cand('yfcc_77', 'yfcc'), os.path.join(root, 'stage', 'yfcc'))   # same photo as 0000
        ev = os.path.join(td, 'moge_eval', 'set1')
        os.makedirs(os.path.join(ev, 'depth'))
        synth(12, 640, 427).save(os.path.join(ev, 'img_0001.jpg'))                       # an exposed photo = staged photo 0002, smaller
        Image.fromarray(np.zeros((50, 50), np.uint16)).save(os.path.join(ev, 'depth', 'img_0001.png'))
        assert A.cmd_shard(_args(root, 'shard')) == 2                                    # refuses before dedupe
        fresh = os.path.join(td, 'fresh_test', 'new_england_tls')
        os.makedirs(fresh)
        assert A.cmd_dedupe(_args(root, 'dedupe', '--eval-lists', ev, fresh)) == 2       # fresh sets are never hashed
        assert not os.path.exists(os.path.join(root, 'stage', 'dedupe.jsonl'))
        assert A.cmd_dedupe(_args(root, 'dedupe', '--eval-lists', ev)) == 0
        ded = {r['key']: r for r in A.read_jsonl(os.path.join(root, 'stage', 'dedupe.jsonl'))}
        assert ded['openimages_0002']['drop'] == 'eval_near_copy' and ded['openimages_0002']['d_eval'] <= A.PHASH_DROP
        assert sum(r['drop'] == 'pool_duplicate' for r in ded.values()) <= 1
        assert json.load(open(os.path.join(root, 'manifests', 'dedupe_summary.json')))['eval_lists'][ev] == 1   # the depth png was skipped
        kept = [k for k, r in ded.items() if not r['drop']]
        assert A.cmd_shard(_args(root, 'shard', '--shard-size', '2')) == 0
        assert A.cmd_shard(_args(root, 'shard', '--shard-size', '2', '--flush')) == 0
        tars = sorted(glob.glob(os.path.join(root, 'images', 'shard-*.tar')))
        assert len(tars) == math.ceil(len(kept) / 2)
        man = A.read_jsonl(os.path.join(root, 'manifests', 'images.jsonl'))
        assert sorted(r['key'] for r in man) == sorted(kept)
        shas = dict(reversed(line.split('  ')) for line in open(os.path.join(root, 'manifests', 'images.sha256')).read().split('\n') if line)
        for t in tars:
            assert hashlib.sha256(open(t, 'rb').read()).hexdigest() == shas[os.path.basename(t)]
            with tarfile.open(t) as tf:
                names = tf.getnames()
                assert all(n.rsplit('.', 1)[1] in ('jpg', 'json') for n in names) and len(names) % 2 == 0
                for i in range(0, len(names), 2):
                    k = names[i].rsplit('.', 1)[0]
                    assert names[i] == k + '.jpg' and names[i + 1] == k + '.json' and A.KEY_RE.match(k)
                    rec = json.load(tf.extractfile(names[i + 1]))
                    assert set(A.CONTRACT) <= set(rec) and rec['key'] == k and len(rec['phash']) == 16
                    im = Image.open(io.BytesIO(tf.extractfile(names[i]).read()))
                    assert im.size == (rec['w'], rec['h']) and max(im.size) <= A.LONG_SIDE and im.mode == 'RGB'
                    assert rec['exif'] is None or set(rec['exif']) == {'focal_mm', 'focal35_mm', 'make', 'model'}
                    if k == 'openimages_0000':
                        assert rec['fov_rule'] == 'ok' and abs(rec['fov_x_exif'] - A.fov_x_deg(28, 1024, 683)) < 1e-3
        assert all('shard' in r for r in man)
        n_before = len(tars)
        assert A.cmd_shard(_args(root, 'shard', '--flush')) == 0                         # nothing new: no new shard
        assert len(glob.glob(os.path.join(root, 'images', 'shard-*.tar'))) == n_before
        A.store_photo(jpeg(synth(30, 900, 600)), cand('openimages_new'), os.path.join(root, 'stage', 'openimages'))
        assert A.cmd_shard(_args(root, 'shard', '--flush')) == 2                         # the new photo needs dedupe first
        assert A.cmd_dedupe(_args(root, 'dedupe', '--eval-lists', ev)) == 0
        assert A.cmd_shard(_args(root, 'shard', '--flush', '--prune-stage')) == 0
        assert os.path.exists(os.path.join(root, 'images', f'shard-{n_before:06d}.tar'))
        jp, js = A.stage_paths(os.path.join(root, 'stage', 'openimages'), 'openimages_new')
        assert not os.path.exists(jp) and os.path.exists(js)                             # pixels live in the shard now
        assert A.cmd_dedupe(_args(root, 'dedupe', '--eval-lists', ev)) == 0              # dedupe still works from the staged json


if __name__ == '__main__':
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            try:
                fn()
                print('ok  ', name)
            except Exception as e:                                                       # noqa: BLE001
                fails += 1
                print('FAIL', name, type(e).__name__, e)
    print('failures:', fails)
    sys.exit(1 if fails else 0)
