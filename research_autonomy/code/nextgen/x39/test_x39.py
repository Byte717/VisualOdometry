"""X39 stage 0 tests on made-up shards (no weights, no GPU, no real photo).
usage: OMP_NUM_THREADS=1 nice -n 15 .venv/bin/python -m pytest -q research_autonomy/code/nextgen/x39/"""
import csv
import json
import math
import os
import sys

import numpy as np
import pytest

os.environ.setdefault('USER', 'nobody')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import stage0 as s0  # noqa: E402
import shards  # noqa: E402
import acquire  # noqa: E402

OFFSETS = dict(moge2=-.02, metricanything_pointmap=-.01, foundationgeo=0., unik3d=.01, unidepth_v2=.02, moge2_vitb=.03)


# ---------------------------------------------------------------- a made-up $NG
PAT = (0., 1., -1., 2., -2.)                                        # scatter pattern (x q): class median 0, median |.| = q


def photo_specs(q, seed=0, bias=None):
    """(key, make, model, f35, focal_mm, w, h, delta, software, extra) for a pool with planted EXIF problems. delta = the planted
    ln(f_exif / f_teacher) shared by all teachers (each teacher adds OFFSETS, which cancel in the pool mean): bias[class] + q PAT[.],
    with the pattern index (j + j // 5) % 5 balanced within every camera model (so each class's median of q PAT is 0 exactly)."""
    g = np.random.default_rng(seed)
    bias = bias or {}
    P, k = [], 0

    def add(make, model, f35, fmm, w, h, delta, sw='Ver.1.0', **extra):
        nonlocal k
        P.append(dict(key=f'commons_{k:05d}', make=make, model=model, f35=f35, fmm=fmm, w=w, h=h, delta=delta, sw=sw, extra=extra))
        k += 1

    def d(cls, j):
        return bias.get(cls, 0.) + q * PAT[(j + j // 5) % 5]
    for m in range(8):                                              # phones: 4:3, modules 26 (9 photos), 13 and 52 mm (3 each)
        for j in range(15):
            f35 = (26, 26, 26, 13, 52)[j % 5]
            add('Apple', f'iPhone {m + 8}', f35, {13: 1.54, 26: 4.25, 52: 6.0}[f35], 1024, 768, d('phone', j), sw=f'{15 + m}.1')
    for m in range(8):                                              # ILC with a focal35 tag (APS-C, ratio 1.6), 3:2
        for j in range(12):
            fmm = float(g.choice([18, 24, 35, 50, 85, 135]))
            add('Canon', f'Canon EOS {m + 70}D', round(1.6 * fmm), fmm, 1024, 683, d('ilc', j))
    for m in range(4):                                              # ILC without focal35: crop factor from the sensor table
        for j in range(8):
            add('NIKON CORPORATION', f'NIKON D{7000 + 100 * m}', None, float(g.choice([18, 35, 55, 105])), 1024, 683, d('ilc', j))
    for m in range(4):                                              # compacts, 4:3
        for j in range(8):
            fmm = float(g.choice([5, 8, 12, 20]))
            add('Canon', f'Canon PowerShot S{m + 90}', round(5.6 * fmm), fmm, 1024, 768, d('compact_other', j))
    for j in range(10):                                             # no make / model: focal35 only, one cluster each
        add('', '', 35, None, 1024, 683, d('unknown', j))
    # planted EXIF problems (gross teacher-vs-EXIF disagreement .6, as wrong EXIF would give)
    add('Canon', 'Canon EOS 70D', 77, 20., 1024, 683, .6)                      # ratio 3.85 vs 1.6: ratio_outlier
    add('Apple', 'iPhone 8', 39, 4.25, 1024, 768, .6)                          # 39 mm is no module: phone_f35_not_module (+ ratio_outlier)
    add('Apple', 'iPhone 9', 26, 4.25, 1024, 683, .6)                          # 3:2 from a 4:3 phone: aspect_not_native
    add('Canon', 'Canon EOS 71D', 48, 30., 1024, 683, .6, sw='Digital Photo Professional')   # software_other
    add('Canon', 'Canon EOS 72D', 48, 30., 1024, 683, .6, crop_hint=True)     # acq_breach
    for j in range(3):                                              # gross disagreement with clean metadata: consensus flag only, stays in T
        add('Canon', 'Canon EOS 6D', 80, 50., 1024, 683, .6)
    return P


def make_root(tmp, q=.15, seed=0, broken_label=True, bias=None):
    root = str(tmp)
    specs = photo_specs(q, seed, bias)
    man, cands, labels = [], [], {t: {} for t in s0.TEACHERS}
    for i, p in enumerate(specs):
        exif = {'focal_mm': p['fmm'], 'focal35_mm': p['f35'], 'make': p['make'], 'model': p['model']}
        if p['f35'] is None:
            sensor = acquire.sensor_for(p['make'], p['model'])
            f35, src = round(p['fmm'] * acquire.FF_DIAG / math.hypot(*sensor), 3), 'table'
        else:
            f35, src = float(p['f35']), 'exif'
        fov = round(acquire.fov_x_deg(f35, p['w'], p['h']), 4)
        rec = dict(key=p['key'], source='commons', licence='cc-by-4.0', url='u', w0=p['w'], h0=p['h'], w=p['w'], h=p['h'],
                   exif=dict(exif, focal35_mm=f35), fov_x_exif=fov, phash='0' * 16, split='train', group=f'commons_actor_{i}', stratum=None,
                   fov_rule='ok', focal35_source=src, author='a', licence_url='l', landing_url='x', shard=i % 3)
        man.append(rec)
        cexif = dict(exif, software=p['sw'], px_w=p['w'] * 4, px_h=p['h'] * 4, crop_hint=bool(p['extra'].get('crop_hint')))
        cands.append(dict(key=p['key'], source='commons', title='t', w_file=p['w'] * 4, h_file=p['h'] * 4, exif=cexif, group=rec['group']))
        for t in s0.TEACHERS:
            labels[t][p['key']] = (i % 3, float(s0.fov_of(s0.lt(fov) + p['delta'] + OFFSETS[t])), p['w'], p['h'])
    # photos outside the EXIF pool: a 16:9 photo (fov null), a dev_holdout photo, an Open Images photo
    man.append(dict(man[0], key='commons_169', w=1024, h=576, fov_x_exif=None, fov_rule='aspect_not_sensor', shard=0))
    man.append(dict(man[1], key='commons_dev', split='dev_holdout', shard=0))
    man.append(dict(man[2], key='openimages_x', source='openimages', exif=None, fov_x_exif=None, shard=0))
    os.makedirs(os.path.join(root, 'manifests'))
    with open(os.path.join(root, 'manifests', 'images.jsonl'), 'w') as f:
        f.writelines(json.dumps(r) + '\n' for r in man)
    os.makedirs(os.path.join(root, 'stage', 'commons'))
    with open(os.path.join(root, 'stage', 'commons', 'candidates.jsonl'), 'w') as f:
        f.writelines(json.dumps(r) + '\n' for r in cands)
    with open(os.path.join(root, 'stage', 'commons', 'selection.json'), 'w') as f:
        json.dump({'params': {}, 'stats': {'rows': 1000, 'jpeg': 900, 'drop_exif_edited_software': 40, 'drop_exif_no_focal35': 300}}, f)
    drop = {('moge2', specs[0]['key'])} if broken_label else set()                       # one photo without a moge2 label: not in L
    wrong = {('unik3d', specs[1]['key'])} if broken_label else set()                      # one label of another size: counted, not used
    for t in s0.TEACHERS:
        write_labels(root, t, 'U', {k: v for k, v in labels[t].items() if (t, k) not in drop}, wrong={k for tt, k in wrong if tt == t})
    return root, specs, labels


def write_labels(root, teacher, cam, lab, wrong=(), shift=None):
    """lab: {key: (shard, fov, w, h)}; logd = a constant plane (+ shift(key) if given); one done line per shard."""
    by = {}
    for k, (i, fov, w, h) in lab.items():
        by.setdefault(i, []).append((k, fov, w, h))
    ldir = shards.label_dir(root, teacher, cam)
    os.makedirs(ldir, exist_ok=True)
    for i, items in sorted(by.items()):
        p = shards.label_shard(root, teacher, cam, i)
        with shards.ShardWriter(p) as wr:
            for k, fov, w, h in items:
                ww, hh = (w + 2, h) if k in wrong else (w, h)
                hw = shards.label_size(hh, ww)
                logd = np.full(hw, 1.0 + (shift(k) if shift else 0.), np.float32)
                logd[0, 0] = .5                                    # not quite constant
                valid = np.ones(hw, bool)
                valid[-1] = False
                wr.add(f'{k}.npz', shards.encode_label(logd, valid, 1, fov, teacher, cam, 1024, ww, hh))
        shards.append_jsonl(os.path.join(ldir, 'done.jsonl'), [dict(shard=i, complete=True, run='r', labelled=len(items), photos=len(items),
                                                                    dtype='bf16' if teacher == 'foundationgeo' else 'fp32', code_digest='c',
                                                                    weights={'w': 'x'}, label_sha256=shards.sha256_file(p))])


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(s0, 'MIN_T', 50)
    monkeypatch.setattr(s0, 'MIN_CLUSTERS', 10)


def run(root, out, *extra):
    return s0.run(s0.parse(['--root', root, '--out', out, '--boot', '300', '--k-sample', '50', *extra]))


# ---------------------------------------------------------------- formulas
def test_worked_example():
    """RULES section 3: 3:2 photo, EXIF 50 mm -> fov 39.592 deg; teachers 45/48/44/42/40 deg -> rho .1404/.2126/.1155/.0643/.0111,
    rho_ens .1088; MoGe-2 movement .76 x .1404 = .1067 (x1.113); student .75 x .1088 = .0816, at a = .56 .0609 >= ln 1.05."""
    fe = acquire.fov_x_deg(50, 1024, 683)
    assert fe == pytest.approx(39.5923, abs=1e-4) and 1024 / (2 * math.tan(math.radians(fe) / 2)) == pytest.approx(1422.4, abs=.1)
    r = s0.compute_rho({t: np.array([v]) for t, v in zip(s0.TEACHERS, (45., 48., 44., 42., 40., 43.))}, np.array([fe]))
    assert [round(float(r[t][0]), 4) for t in s0.POOL] == [.1404, .2126, .1155, .0643, .0111]
    assert r['ens'][0] == pytest.approx(np.mean([r[t][0] for t in s0.POOL]))
    assert r['ens'][0] == pytest.approx(.1088, abs=1e-4) and math.exp(-r['ens'][0]) == pytest.approx(.897, abs=1e-3)
    m = s0.ELASTICITY['moge2'][0] * r['moge2'][0]
    assert m == pytest.approx(.1067, abs=1e-4) and math.exp(m) == pytest.approx(1.113, abs=1e-3)
    assert s0.A_STUDENT[0] * r['ens'][0] == pytest.approx(.0816, abs=1e-4) and s0.A_MARK * r['ens'][0] == pytest.approx(.0609, abs=1e-4)
    assert s0.A_MARK * r['ens'][0] >= s0.MOVE
    assert s0.fov_of(s0.lt(37.)) == pytest.approx(37.)
    # rho > 0 <=> the teacher's field of view is wider than EXIF's <=> its focal is shorter: f = w / (2 tan(fov/2))
    f_t, f_e = 1024 / (2 * math.tan(math.radians(45.) / 2)), 1024 / (2 * math.tan(math.radians(fe) / 2))
    assert math.log(f_e / f_t) == pytest.approx(r['moge2'][0])


def test_ensemble_needs_all_five_and_marks():
    r = s0.compute_rho({t: np.array([40., np.nan if t == 'unik3d' else 40.]) for t in s0.TEACHERS}, np.array([39.59, 39.59]))
    assert np.isfinite(r['ens'][0]) and np.isnan(r['ens'][1])
    # decide(de-biased F, S, raw F, raw S): GO needs the de-biased marks; raw-only passing is BIAS ONLY
    assert s0.decide(.08, .30, 0, 0) == 'GO' and s0.decide(.0799, .9, .2, .9) == 'BIAS ONLY' and s0.decide(.2, .2999, .2, .2999) == 'DROP'
    assert s0.combine(['GO', 'GO', 'GO', 'GO']) == 'GO' and s0.combine(['GO', 'BIAS ONLY', 'GO', 'GO']) == 'BIAS ONLY'
    assert s0.combine(['GO', 'BIAS ONLY', 'DROP', 'GO']) == 'DROP'
    cls = np.array(['phone'] * 4)
    T = np.ones(4, bool)
    e, r = s0.mark_eval(np.array([.087, -.087, .0869, .0]), cls, T)      # class median (lower) = 0: r = rho; share |r| >= .087 = .5
    assert e['S'] == pytest.approx(.5) and e['bias'] == {'phone': 0.}
    e, r = s0.mark_eval(np.array([.3, .1, -.2, .0]), cls, T)            # lower median of signed = 0 -> |r| = .3, .1, .2, 0 -> F .1
    assert e['F'] == pytest.approx(.1) and e['raw_F'] == pytest.approx(.1)
    cls2 = np.array(['phone', 'phone', 'phone', 'ilc', 'ilc', 'ilc'])
    e, r = s0.mark_eval(np.array([.2, .28, .12, -.5, -.42, -.58]), cls2, np.ones(6, bool))   # biases .2, -.5 -> r = 0, +-.08, 0, +-.08
    assert e['bias'] == {'phone': .2, 'ilc': -.5} and np.allclose(r, [0, .08, -.08, 0, .08, -.08]) and e['F'] == pytest.approx(.08)
    assert e['raw_F'] == pytest.approx(.28) and e['raw_S'] == 1 and e['S'] == 0 and e['status'] == 'BIAS ONLY'   # de-biased (ii) fails


def test_convention_offset_cannot_fake_a_go(tmp_path):
    """Review F1. One class (ILC) mixing 3:2 and 4:3 (Four Thirds) bodies. Under the width convention (rho on 4:3 lowered by ln(18/17.307))
    the de-biased median is .06 (DROP); stored as diagonal, the 4:3 photos sit .0392 higher and the median reaches .0992 (GO). The final
    verdict is the lowest scenario: not GO."""
    d43 = math.log(18 / (acquire.FF_DIAG / 2 * .8))
    assert d43 == pytest.approx(.0392, abs=1e-4)
    width = np.array([-.10] * 20 + [0.] * 40 + [.10] * 20 + [.06] * 20)
    is43 = np.array([False] * 80 + [True] * 20)
    diag = width + d43 * is43
    cls, T = np.array(['ilc'] * 100), np.ones(100, bool)
    ed, _ = s0.mark_eval(diag, cls, T)
    ew, _ = s0.mark_eval(width, cls, T)
    assert ed['status'] == 'GO' and ed['F'] == pytest.approx(.06 + d43) and ew['status'] == 'DROP' and ew['F'] == pytest.approx(.06)
    assert s0.combine([ed['status'], ew['status']]) == 'DROP'
    # the pipeline's width angles: lt shifts by exactly ln(18/17.307) on 4:3 photos with an EXIF focal35, 0 on 3:2 and on table-based ones
    root, specs, _ = make_root(tmp_path / 'ng', q=.15)
    rows, _, _ = s0.read_manifest(os.path.join(root, 'manifests', 'images.jsonl'), {'commons'}, set())
    P = s0.pool_arrays(rows)
    shift = s0.lt(P['fov_exif_conv']['width_43']) - s0.lt(P['fov_exif'])
    m43 = (P['aspect'] == '4:3') & (P['src'] == 'exif')
    assert m43.sum() == 120 + 1 + 32 and np.allclose(shift[m43], d43, atol=2e-5) and np.all(shift[~m43] == 0)
    assert np.all(shift[P['src'] == 'table'] == 0)


def test_camera_ids_and_classes():
    assert s0.camera_id('NIKON CORPORATION', 'NIKON D750') == 'nikon|d750'
    assert s0.camera_id('Canon', 'Canon EOS 5D Mark III') == 'canon|eos 5d mark iii'
    assert s0.camera_id('OLYMPUS IMAGING CORP.', 'E-M10MarkII') == 'olympus|e-m10markii'
    assert s0.camera_id('', '') == ''
    cases = {('Apple', 'iPhone 12 Pro', 'exif'): 'phone', ('samsung', 'SM-G930F', 'exif'): 'phone', ('HUAWEI', 'ELE-L29', 'exif'): 'phone',
             ('Sony', 'G8341', 'exif'): 'phone', ('Canon', 'Canon EOS 5D Mark III', 'exif'): 'ilc', ('NIKON CORPORATION', 'NIKON D750', 'exif'): 'ilc',
             ('SONY', 'ILCE-7M3', 'exif'): 'ilc', ('Panasonic', 'DMC-GH4', 'exif'): 'ilc', ('FUJIFILM', 'X-T2', 'exif'): 'ilc',
             ('Canon', 'Canon PowerShot G7 X', 'exif'): 'compact_other', ('SONY', 'DSC-RX100', 'exif'): 'compact_other',
             ('NIKON', 'COOLPIX P900', 'exif'): 'compact_other', ('Samsung', 'NX300', 'exif'): 'ilc', ('', '', 'exif'): 'unknown',
             ('Zhangzhou Inc', 'ABC', 'exif'): 'unknown', ('Whatever', 'X', 'table'): 'ilc'}
    for (mk, md, src), want in cases.items():
        assert s0.camera_class(mk, md, src) == want, (mk, md)
    assert [s0.bucket(x) for x in (14, 34.9, 35, 69.9, 70, 300)] == ['wide', 'wide', 'normal', 'normal', 'tele', 'tele']


def test_software_kinds():
    fw = [('Ver.1.00', 'Canon', 'Canon EOS 5D'), ('16.1', 'Apple', 'iPhone 14'), ('G930FXXU1DQJ8', 'samsung', 'SM-G930F'),
          ('COOLPIX P900V1.0', 'NIKON', 'COOLPIX P900'), ('HDR+ 1.0.199571065z', 'Google', 'Pixel 2'), ('MediaTek Camera Application', 'x', 'y'),
          ('Canon EOS 5D Mark II', 'Canon', 'Canon EOS 5D Mark II'), ('1.0.0.168(C432E7R1P5)', 'HUAWEI', 'ELE-L29')]
    for sw, mk, md in fw:
        assert s0.software_kind(sw, mk, md) == 'firmware', sw
    for sw in ('Digital Photo Professional', 'Microsoft Windows Live Photo Gallery', 'QuickTime 7.6', 'ViewNX 2.10', 'ExifTool', 'SomeUnknownTool',
               'Open Camera', 'Camera+ 10.2', 'ProCamera 13.1', 'Camera'):            # third-party camera apps are not firmware (review F5)
        assert s0.software_kind(sw, 'Canon', 'Canon EOS 5D') == 'other', sw
    for sw in ('Adobe Photoshop Lightroom 6.0', 'GIMP 2.10', 'Snapseed'):
        assert s0.software_kind(sw, 'Canon', 'Canon EOS 5D') == 'editor', sw
    assert s0.software_kind('', 'Canon', 'x') == 'none'


# ---------------------------------------------------------------- reading
def test_label_reader_matches_decode_label(tmp_path):
    root = str(tmp_path)
    write_labels(root, 'moge2', 'U', {'commons_a': (0, 61.5, 1024, 683), 'commons_b': (0, 47.25, 683, 1024)})
    p = shards.label_shard(root, 'moge2', 'U', 0)
    ti = shards.TarIndex(p)
    with open(p, 'rb') as f:
        for k in ('commons_a', 'commons_b'):
            s = s0.label_scalars(f, *ti.members[k + '.npz'])
            d = shards.decode_label(ti.read(k + '.npz'))
            assert s == dict(fov=float(d['fov_x']), w=int(d['w']), h=int(d['h']), teacher='moge2', cam='U')
            sd = s0.label_scalars(f, *ti.members[k + '.npz'], want_depth=True)
            v = d['valid'] == 1
            assert sd['lnd'] == pytest.approx(float(np.median(d['logd'][v].astype(np.float64)))) and sd['lnd'] == pytest.approx(1.)
    # a label that breaks the contract (a member missing) is refused
    bad = dict(np.load(__import__('io').BytesIO(ti.read('commons_a.npz'))))
    bad.pop('tokens')
    with shards.ShardWriter(os.path.join(root, 'bad.tar')) as wr:
        wr.add('commons_x.npz', shards.npz_bytes(bad))
    tb = shards.TarIndex(os.path.join(root, 'bad.tar'))
    with open(os.path.join(root, 'bad.tar'), 'rb') as f, pytest.raises(ValueError):
        s0.label_scalars(f, *tb.members['commons_x.npz'])


def test_trust_rules_on_planted_cases(tmp_path):
    root, specs, _ = make_root(tmp_path)
    rows, funnel, null = s0.read_manifest(os.path.join(root, 'manifests', 'images.jsonl'), {'commons'}, set())
    assert funnel['fov_x_exif_null'] == 1 and funnel['dev_holdout_not_read'] == 1 and funnel['exif_pool'] == len(specs)
    P = s0.pool_arrays(rows)
    cand = {json.loads(x)['key']: json.loads(x) for x in open(os.path.join(root, 'stage', 'commons', 'candidates.jsonl'))}
    F, U = s0.trust_flags(P, cand)
    assert F['ultrawide_lt20'].sum() == 8 * 3 and not F['fisheye_lens'].any()      # the phones' 13 mm module (soft)
    bad = json.loads(json.dumps(cand))
    bad[specs[20]['key']]['exif']['focal35_mm'] = 27.                              # review F7: candidates disagree with the manifest -> M1
    assert s0.trust_flags(P, bad)[0]['acq_breach'].sum() == F['acq_breach'].sum() + 1
    by = {k: i for i, k in enumerate(P['key'])}
    n0 = len(specs) - 8
    k = [specs[n0 + j]['key'] for j in range(8)]
    assert F['ratio_outlier'][by[k[0]]] and F['phone_f35_not_module'][by[k[1]]] and F['aspect_not_native'][by[k[2]]]
    assert F['software_other'][by[k[3]]] and F['acq_breach'][by[k[4]]]
    clean = np.ones(len(P['key']), bool)
    clean[n0:n0 + 5] = False
    hard = np.zeros(len(clean), bool)
    for r in s0.HARD:
        hard |= F[r]
    assert not hard[clean].any(), [P['key'][i] for i in np.flatnonzero(hard & clean)]
    assert F['inferred_crop_factor'].sum() == 32 and F['small_camera_group'].sum() == 10 + 3   # no make/model (10) and the 3-photo EOS 6D
    assert U['software_other'] == 0


# ---------------------------------------------------------------- end to end
def test_end_to_end_go(tmp_path, small):
    root, specs, _ = make_root(tmp_path / 'ng', q=.15)
    out = str(tmp_path / 'out')
    code, S = run(root, out)
    assert code == 0 and S['mark']['status'] == 'GO', S['mark']
    p = S['mark']['primary']
    assert p['F'] == pytest.approx(.15, abs=1e-5) and p['raw_F'] == pytest.approx(.15, abs=1e-5) and p['S'] == pytest.approx(242 / 291)
    assert all(abs(b) < 1e-9 for b in p['bias'].values()) and len(p['bias']) == 4
    assert [(x['convention'], x['set'], x['status']) for x in S['mark']['scenarios']] == [
        ('diagonal', 'T', 'GO'), ('diagonal', 'T_minus_close_focus', 'GO'), ('width_43', 'T', 'GO'), ('width_43', 'T_minus_close_focus', 'GO')]
    assert S['mark']['scenarios'][2]['F'] == pytest.approx(.15, abs=1e-5)        # every phone and compact is 4:3: the class bias absorbs it
    assert S['close_focus_sources'] == dict(exif_distance_T=0, depth_fallback_T=291, unchecked_T=0, flagged_T=0)
    bc = S['mark']['by_class']
    assert bc['phone']['T_photos'] == 118 and bc['phone']['F'] == pytest.approx(.15) and abs(sum(b['E_share'] for b in bc.values()) - 1) < 1e-3
    assert S['exif_floor']['groups'] > 0 and S['exif_floor']['median_abs_dev'] == 0. and S['mark']['F_minus_floor'] == pytest.approx(.15)
    assert S['controls']['all_hold']
    n = len(specs)
    assert S['inputs']['label_counts']['moge2']['no_member'] == 1                            # the photo without a moge2 label
    assert S['inputs']['label_counts']['unik3d']['size_differs_from_manifest'] == 1         # the unik3d label of another size
    assert S['sets']['E'] == n and S['sets']['L'] == n - 2
    T = S['sets']['T']
    assert T == n - 2 - 5                                                                    # minus the 5 hard-flagged
    assert S['sets']['T_minus_C'] == T - 3                                                   # the 3 consensus outliers stay in T
    for name in ('photos.csv', 'focal.csv', 'movement.csv', 'trust.csv', 'bins.csv', 'scenarios.csv', 'k_direct.csv', 'REPORT.md', 'summary.json'):
        assert os.path.getsize(os.path.join(out, name)) > 0
    rows = list(csv.DictReader(open(os.path.join(out, 'photos.csv'))))
    man = {json.loads(x)['key']: json.loads(x) for x in open(os.path.join(root, 'manifests', 'images.jsonl'))}
    for r in rows:                                                                           # EXIF is never altered, flagged or not
        assert float(r['fov_x_exif']) == pytest.approx(man[r['key']]['fov_x_exif'], abs=1e-4)
    cons = [r for r in rows if r['consensus_outlier'] == '1']
    assert len(cons) == 8 and sum(r['in_T'] == '1' for r in cons) == 3
    foc = {(r['set'], r['stratum'], r['estimator']): r for r in S['focal']}
    assert foc[('T', 'all', 'ens')]['median_abs'] == pytest.approx(.15, abs=1e-5)
    assert foc[('T', 'all', 'moge2')]['median_abs'] == pytest.approx(.17, abs=1e-4)          # +-.15 - .02; -.15 is the commoner sign
    assert foc[('T', 'all', 'moge2_vitb')]['median_abs'] == pytest.approx(.18, abs=1e-4)     # +.15 + .03; +.15 is rarer than -.15 in T
    assert foc[('T', 'bucket=tele', 'ens')]['photos'] > 0 and foc[('T', 'class=phone', 'ens')]['clusters'] == 8
    mv = {(r['series'], r['level']): r for r in S['movement']}
    assert mv[('h4_student', 'central')]['median_abs_ln'] == pytest.approx(.75 * .15, abs=1e-5)
    assert mv[('moge2', 'pure_rescale')]['a'] == 1.
    tr = {r['rule']: r for r in S['trust']}
    assert tr['acquisition:drop_exif_edited_software']['flagged_exif_pool'] == 40
    assert tr['any_hard']['flagged_L'] == 5 and tr['consensus_outlier']['flagged_L'] == 8
    json.dumps(S)


def test_end_to_end_drop_and_guards(tmp_path, small, monkeypatch):
    root, specs, _ = make_root(tmp_path / 'ng', q=.04)
    code, S = run(root, str(tmp_path / 'out'))
    assert code == 0 and S['mark']['status'] == 'DROP' and S['mark']['primary']['F'] == pytest.approx(.04, abs=1e-5)
    assert 'not run' in S['mark']['consequence']
    monkeypatch.setattr(s0, 'MIN_T', 10 ** 6)                       # too few photos: no verdict, or a labelled preview
    code, S = run(root, str(tmp_path / 'out2'))
    assert code == 4 and S['mark']['status'] == 'INVALID'
    code, S = run(root, str(tmp_path / 'out3'), '--allow-partial')
    assert code == 4 and S['mark']['status'] == 'PREVIEW' and S['mark']['would_be'] == 'DROP'
    os.remove(os.path.join(root, 'stage', 'commons', 'candidates.jsonl'))
    monkeypatch.setattr(s0, 'MIN_T', 50)
    code, S = run(root, str(tmp_path / 'out4'))
    assert code == 4 and any('candidates' in r for r in S['mark']['reasons'])


def test_unfinished_shard_is_not_read(tmp_path, small):
    root, specs, _ = make_root(tmp_path / 'ng', q=.15, broken_label=False)
    ldir = shards.label_dir(root, 'foundationgeo', 'U')
    recs = [r for r in shards.read_jsonl(os.path.join(ldir, 'done.jsonl')) if r['shard'] != 2]
    os.remove(os.path.join(ldir, 'done.jsonl'))
    shards.append_jsonl(os.path.join(ldir, 'done.jsonl'), recs)
    code, S = run(root, str(tmp_path / 'out'))
    third = sum(1 for i in range(len(specs)) if i % 3 == 2)
    assert S['inputs']['label_counts']['foundationgeo']['shard_not_done'] == third
    assert S['coverage'] == pytest.approx(1 - third / len(specs), abs=1e-4) and S['mark']['status'] == 'INVALID'


# ---------------------------------------------------------------- statistics and controls
def test_boot_lower_median_and_clusters():
    v = np.arange(10.)
    b = s0.Boot(np.arange(10), 400, seed=1)
    m, reps = b.median(v, np.ones(10, bool))
    assert m == 4. and len(reps) == 400 and np.isfinite(reps).all()
    one = s0.Boot(np.zeros(10, int), 50, seed=1)
    m1, r1 = one.median(v, np.ones(10, bool))
    assert m1 == 4. and np.all(r1 == 4.)                              # one cluster: every replicate is the whole sample
    g = np.random.default_rng(0)
    x = np.repeat(g.normal(0, 1, 20), 25)                             # 20 homogeneous clusters of 25 photos
    wide = s0.ci(s0.Boot(np.repeat(np.arange(20), 25), 500, 2).median(x, np.ones(500, bool))[1])
    narrow = s0.ci(s0.Boot(np.arange(500), 500, 2).median(x, np.ones(500, bool))[1])
    assert wide[1] - wide[0] > 2 * (narrow[1] - narrow[0])
    sh, rs = b.share((v > 6).astype(float), np.ones(10, bool))
    assert sh == pytest.approx(.3) and np.nanmean(rs) == pytest.approx(.3, abs=.05)
    xx = g.normal(0, .1, 300)
    sl, ic, rr = s0.Boot(np.arange(300) // 3, 200, 3).ols(xx, .7 * xx + .01, np.ones(300, bool))
    assert sl == pytest.approx(.7) and ic == pytest.approx(.01) and np.allclose(rr, .7)


def _pool(root):
    rows, _, _ = s0.read_manifest(os.path.join(root, 'manifests', 'images.jsonl'), {'commons'}, set())
    P = s0.pool_arrays(rows)
    keys = P['key']
    shard_of = dict(zip(keys, P['shard'].tolist()))
    sizes = list(zip(P['w'].tolist(), P['h'].tolist()))
    fov = {t: s0.read_teacher(root, t, 'U', keys, shard_of, sizes)[0] for t in s0.TEACHERS}
    has = {t: np.isfinite(fov[t]) for t in s0.TEACHERS}
    has['pool_all'] = np.all([has[t] for t in s0.POOL], 0)
    rho = s0.compute_rho(fov, P['fov_exif'])
    F, _ = s0.trust_flags(P, None)
    return P, fov, s0.masks(P, has, F, rho)


def test_controls_catch_a_broken_readout(tmp_path, small):
    P, fov, M = _pool(make_root(tmp_path / 'ng', q=.15)[0])
    assert s0.run_controls(P, fov, M)['all_hold']

    def flipped(f, fe):                                               # a sign error
        r = s0.compute_rho(f, fe)
        return {k: -v for k, v in r.items()}

    def degrees(f, fe):                                               # ln of the angle instead of ln tan(angle/2)
        r = {t: np.log(f[t]) - np.log(fe) for t in f}
        st = np.stack([r[t] for t in s0.POOL])
        r['ens'], r['spread'] = st.mean(0), st.std(0)
        return r
    c1 = s0.run_controls(P, fov, M, rho_fn=flipped)
    assert not c1['all_hold'] and not c1['PC1_planted_teacher_shift']['holds']
    c2 = s0.run_controls(P, fov, M, rho_fn=degrees)
    assert not c2['all_hold'] and not all(c['holds'] for c in c2['PC2_synthetic_recovery'])
    assert not c1['C1_convention_shift']['holds'] and not c2['C1_convention_shift']['holds']
    P, fov, M = _pool(make_root(tmp_path / 'ng2', q=.04)[0])          # small teacher scatter: a x1.25 EXIF error alone stays below ln 1.5
    pc3 = s0.run_controls(P, fov, M)['PC3_consensus_flag_recall']
    assert pc3['x1.6']['recall'] > pc3['x1.25']['recall'] and pc3['x1.25']['recall'] <= .2   # x1.25 is below the flag's reach


def test_k_direct_recovers_a_planted_elasticity(tmp_path, small):
    """K labels = U labels shifted by .5 rho_t (a partial rescale): the K-direct readout returns slope .5; that is outside X40's MoGe-2 range
    (.62-.92) and inside UniDepthV2's (.33-.78)."""
    root, specs, labels = make_root(tmp_path / 'ng', q=.15, broken_label=False)
    man = {json.loads(x)['key']: json.loads(x) for x in open(os.path.join(root, 'manifests', 'images.jsonl'))}
    for t in ('moge2', 'unidepth_v2'):
        rho = {k: float(s0.lt(v[1]) - s0.lt(man[k]['fov_x_exif'])) for k, v in labels[t].items()}
        write_labels(root, t, 'K', {k: (v[0], man[k]['fov_x_exif'], v[2], v[3]) for k, v in labels[t].items()}, shift=lambda k, r=rho: .5 * r[k])
    code, S = run(root, str(tmp_path / 'out'))
    kd = S['k_direct']
    assert set(kd) == {'moge2', 'unidepth_v2'} and kd['moge2']['photos'] == 50
    assert kd['moge2']['slope'] == pytest.approx(.5, abs=3e-3) and not kd['moge2']['within_x40_range']
    assert kd['unidepth_v2']['slope'] == pytest.approx(.5, abs=3e-3) and kd['unidepth_v2']['within_x40_range']
    assert kd['moge2']['max_abs_fov_k_minus_exif'] < 1e-3
    assert S['mark']['status'] == 'GO'                                 # K labels never enter the mark


# ---------------------------------------------------------------- review F2, F3, F6: bias only, close focus, fisheye
def test_end_to_end_bias_only(tmp_path, small):
    """Per-class constant teacher biases and no per-photo scatter: the raw marks pass (|rho_ens| .10-.20), the de-biased ones are 0 ->
    BIAS ONLY (a decision, exit 0), under both conventions; the class biases are returned."""
    bias = {'phone': .15, 'ilc': -.12, 'compact_other': .10, 'unknown': .20}
    root, specs, _ = make_root(tmp_path / 'ng', q=0., bias=bias)
    code, S = run(root, str(tmp_path / 'out'))
    m = S['mark']
    assert code == 0 and m['status'] == 'BIAS ONLY' and m['would_be'] == 'BIAS ONLY', m
    assert m['primary']['F'] == pytest.approx(0, abs=1e-6) and m['primary']['raw_F'] == pytest.approx(.12, abs=1e-5)
    assert {c: round(b, 4) for c, b in m['primary']['bias'].items()} == bias
    assert [x['status'] for x in m['scenarios']] == ['BIAS ONLY'] * 4
    assert m['consequence'].startswith('BIAS ONLY: a constant per-class focal recalibration suffices, no EXIF arm')
    assert 'not run' in m['consequence'] and any('BIAS ONLY' in x for x in m['notes'])
    assert {c: m['by_class'][c]['median_signed'] for c in bias} == pytest.approx(bias)


def _write_extra(root, rows):
    with open(os.path.join(root, 'manifests', 'x39_exif_extra.jsonl'), 'w') as f:
        f.writelines(json.dumps({'key': k, 'exif': e}) + '\n' for k, e in rows.items())


def test_close_focus_exclusion_must_not_flip_go(tmp_path, small):
    """Review F3. GO on T, but every photo with a teacher-vs-EXIF disagreement was focused closer than 1 m (EXIF SubjectDistance): on T minus
    close focus nothing is left to gain, so the verdict is DROP."""
    root, specs, _ = make_root(tmp_path / 'ng', q=.15)
    _write_extra(root, {p['key']: {'SubjectDistance': '30/100' if p['delta'] else '1250/100'} for p in specs})
    code, S = run(root, str(tmp_path / 'out'))
    m = S['mark']
    assert [x['status'] for x in m['scenarios']] == ['GO', 'DROP', 'GO', 'DROP'] and m['status'] == 'DROP', m['scenarios']
    assert S['close_focus_sources'] == dict(exif_distance_T=291, depth_fallback_T=0, unchecked_T=0, flagged_T=291 - 49)
    assert S['sets']['T_minus_close_focus'] == 49
    tr = {r['rule']: r for r in S['trust']}
    assert tr['close_focus']['flagged_L'] == 296 - 49 and tr['close_focus']['kind'].startswith('survival')
    # the teacher-depth fallback is used only without an EXIF distance: depth < 1.5 m flags; a distance of 12.5 m overrides it
    rows, _, _ = s0.read_manifest(os.path.join(root, 'manifests', 'images.jsonl'), {'commons'}, set())
    P = s0.pool_arrays(rows)
    lnd = np.full(len(P['key']), math.log(.8))
    cf, _ = s0.close_focus_flags(P, {P['key'][0]: {'SubjectDistance': '12.5'}}, lnd)
    assert not cf['close_focus'][0] and cf['close_focus'][1:].all() and cf['near_scene_depth'].all() and not cf['close_focus_exif'].any()
    cf, _ = s0.close_focus_flags(P, {}, np.full(len(P['key']), math.log(1.6)))
    assert not cf['close_focus'].any()


def test_focus_info_and_fisheye():
    fi = s0.focus_info
    assert fi({'SubjectDistance': '35/100'})[:3] == (True, True, False)               # .35 m
    assert fi({'SubjectDistance': '4294967295/1'})[:2] == (True, False)              # infinity
    assert fi({'SubjectDistance': '0/1'})[:2] == (False, False)                      # 0 = unknown
    assert fi({'FocusDistance': '50 cm'})[:2] == (True, True) and fi({'ApproximateFocusDistance': '3.2'})[:2] == (True, False)
    assert fi({'SubjectDistanceRange': 1})[1] and not fi({'SubjectDistanceRange': 3})[1]
    assert fi({'LensModel': 'EF100mm f/2.8L Macro IS USM'})[1] and fi({'Lens': 'AF-S Micro NIKKOR 60mm f/2.8G ED'})[1]
    assert not fi({'LensModel': 'LUMIX G VARIO 14-42/F3.5-5.6 Micro Four Thirds'})[1] and not fi({'LensModel': 'EF24-105mm f/4L IS USM'})[1]
    assert fi({'Magnification': '1:2'})[1] and not fi({'Magnification': '1:20'})[1] and fi({'MacroMode': 'On'})[1]
    assert fi({'LensModel': 'Samyang 8mm F3.5 UMC Fish-eye CS II'})[2] and not fi({'LensModel': 'EF-S10-18mm'})[2]
    assert fi(None) == (False, False, False, '') and fi({'Make': 'Canon'}) == (False, False, False, '')
    assert fi({'LensModel': 'EF100mm Macro'})[3] == 'EF100mm Macro'


def _dump_bytes(rows):
    head = (b"-- MySQL dump\nCREATE TABLE `image` (\n  `img_name` varbinary(255) NOT NULL DEFAULT '',\n  `img_metadata` mediumblob NOT NULL,\n"
            b"  `img_sha1` varbinary(32),\n  PRIMARY KEY (`img_name`)\n) ENGINE=InnoDB;\nINSERT INTO `image` VALUES\n")
    return head + b',\n'.join(rows) + b';\n'


def _row(name, meta, sha):
    m = json.dumps({'data': meta}).replace('\\', '\\\\').replace('"', '\\"').replace("'", "\\'").encode()
    return b"('" + name.encode() + b"','" + m + b"','" + sha.encode() + b"')"


def test_extract_exif_from_the_dump(tmp_path, small):
    """extract-exif keeps the focus/lens/macro fields of the pool's photos from the Commons image dump; the run then flags from them."""
    root, specs, _ = make_root(tmp_path / 'ng', q=.15)
    k0, k1 = specs[30]['key'], specs[40]['key']
    rows = [_row('A.jpg', {'FocalLength': '50/1', 'SubjectDistance': '25/100', 'LensModel': "EF100mm f/2.8 Macro USM", 'Artist': 'x'}, k0[8:]),
            _row('B.jpg', {'LensModel': 'Samyang 8mm Fisheye', 'SubjectDistance': '4294967295/1'}, k1[8:]),
            _row('C.jpg', {'SubjectDistance': '1/10'}, 'not_in_the_pool')]
    dump = tmp_path / 'image.sql'
    dump.write_bytes(_dump_bytes(rows))
    out = os.path.join(root, 'manifests', 'x39_exif_extra.jsonl')
    assert s0.main(8, 'stage0.py', 'extract-exif', '--dump', str(dump), '--manifest', os.path.join(root, 'manifests', 'images.jsonl'),
                   '--out', out) == 0
    got = {json.loads(x)['key']: json.loads(x)['exif'] for x in open(out)}
    assert set(got) == {k0, k1} and got[k0] == {'SubjectDistance': '25/100', 'LensModel': 'EF100mm f/2.8 Macro USM'}
    code, S = run(root, str(tmp_path / 'out'))
    rows = {r['key']: r for r in csv.DictReader(open(os.path.join(str(tmp_path / 'out'), 'photos.csv')))}
    assert rows[k0]['close_focus_exif'] == '1' and rows[k1]['fisheye_lens'] == '1' and rows[k1]['in_T'] == '0' and rows[k1]['close_focus'] == '0'
    assert S['close_focus_sources']['exif_distance_T'] == 1
