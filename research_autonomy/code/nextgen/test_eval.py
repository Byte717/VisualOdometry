"""Tests of the X38 evaluation layer on made-up data and stored records (CPU, no photo of any set, no download).
usage: OMP_NUM_THREADS=1 nice -n 15 .venv/bin/python -m pytest -q research_autonomy/code/nextgen/test_eval.py      (needs cv2: the shared .venv has it, ~/.venvs/orin does not)
A temporary $VO holds code/third_party (a link to research_reset/third_party: the pinned MoGe) and decoys at $VO/code/x22/run.py and $VO/code/ra/models.py that
raise on import: evaluate.py must take x22, x25 and models from its own tree (research_autonomy/code, = $VO/code/ra on the cluster), never from $VO/code/x22."""
import atexit
import json
import math
import os
import shutil
import sys
import tempfile

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE); RA = os.path.dirname(CODE); REPO = os.path.dirname(RA)
VO = tempfile.mkdtemp(prefix='x38_vo_')
LINKS = [(f'{VO}/code/third_party', f'{REPO}/research_reset/third_party')]; DECOYS = [f'{VO}/code/x22/run.py', f'{VO}/code/ra/models.py']
os.makedirs(f'{VO}/code'); [os.symlink(src, link) for link, src in LINKS]
for p in DECOYS: os.makedirs(os.path.dirname(p)); open(p, 'w').write("raise ImportError('decoy: loaded from $VO/code, not from the tree')\n")


@atexit.register
def _unlink():
    """Removes only what was made above: the link (never followed), the two decoy files and the then empty folders."""
    for link, _ in LINKS:
        if os.path.islink(link): os.unlink(link)
    for p in DECOYS:
        if os.path.isfile(p) and not os.path.islink(p): os.unlink(p)
    for d in [os.path.dirname(p) for p in DECOYS]+[f'{VO}/code', VO]:
        if os.path.isdir(d) and not os.path.islink(d) and not os.listdir(d): os.rmdir(d)


os.environ['VO'] = VO; sys.path.insert(0, HERE)
import evaluate as EV  # noqa: E402
import judge as JD     # noqa: E402


# ---------------------------------------------------------------- metrics
def test_metrics_by_hand():
    g = np.array([[1., 2.], [4., 0.]], np.float32); d = np.array([[1.1, 2.], [2., 5.]], np.float32)       # scored: three pixels (truth 0 is not measured)
    o = EV.score(d, g); r = np.log([1.1, 1., .5])
    assert o['n'] == 3 and o['n_truth'] == 3 and o['e'] == pytest.approx(0.0)                                  # median of ln(1.1), 0, ln(.5)
    assert o['rel'] == pytest.approx((.1/1+0+2/4)/3) and o['d1'] == pytest.approx(2/3) and o['cov'] == pytest.approx(.75)
    assert o['al'] == pytest.approx(o['rel'])                                                                   # e = 0: median scaling changes nothing
    c = math.exp(.0407); p, t = np.array([1.1, 2., 2.]), np.array([1., 2., 4.])
    assert o['rel_c'] == pytest.approx(np.mean(np.abs(c*p-t)/t)) and o['d1_c'] == pytest.approx(np.mean(np.maximum(c*p/t, t/(c*p)) < 1.25))
    assert o['q'] == [round(float(x), 5) for x in np.quantile(r, (.1, .25, .75, .9))]


def test_e_is_x22s_and_aligned_uses_the_median():
    rng = np.random.default_rng(0); g = rng.uniform(1, 10, (40, 50)).astype(np.float32); g[rng.random(g.shape) < .3] = 0; d = (g*1.2).astype(np.float32); d[0, :5] = np.nan
    X, _ = EV.harness(); a = X.score(d, g); b = EV.score(d, g)
    assert b['e'] == a['e'] == pytest.approx(math.log(1.2), abs=1e-6) and b['n'] == a['n'] == int(((g > 0) & np.isfinite(d)).sum())
    assert b['rel'] == pytest.approx(.2, abs=1e-6) and b['al'] == pytest.approx(0, abs=1e-6) and b['d1'] == 1.
    s = EV.score(d[::2, ::2].copy(), g)                                                                          # another size: resized as X22 does (bilinear)
    assert s['e'] == X.score(d[::2, ::2].copy(), g)['e']


def test_boundary_f1_against_moge_and_by_hand():
    t = np.ones((32, 40), np.float32); t[:, 20:] = 3.; m = np.ones_like(t, bool)
    T, M = torch.from_numpy(t), torch.from_numpy(m)
    assert EV.boundary_f1(T.clone(), T, M, 1) == pytest.approx(1.)                                              # the truth itself
    assert EV.boundary_f1(torch.ones_like(T), T, M, 2) == pytest.approx(0.)                                     # a flat map finds no edge
    sys.path[:0] = [f'{REPO}/research_reset/third_party/moge_pinned', f'{REPO}/research_reset/third_party/utils3d_moge_pinned']
    from moge.test.metrics import boundary_f1 as ref
    rng = np.random.default_rng(1)
    for r in (1, 2, 3):
        p = torch.from_numpy((t*np.exp(rng.normal(0, .08, t.shape))).astype(np.float32)); q = T*torch.from_numpy(np.exp(rng.normal(0, .05, t.shape)).astype(np.float32)); mm = torch.from_numpy(rng.random(t.shape) > .1)
        assert EV.boundary_f1(p, q, mm, r) == pytest.approx(ref(p, q, mm, radius=r), abs=1e-6)


def test_boundary_f1_only_on_dense_truth():
    g = np.zeros((20, 20), np.float32); g[:8] = 2.; d = np.full_like(g, 2.)
    assert EV.score(d, g)['bf1'] is None                                                                         # 40% measured: no F1
    g[:12] = 2.; o = EV.score(d, g); assert o['bf1'] is not None and o['bf1_r1'] is not None and o['cov'] == pytest.approx(.6)


# ---------------------------------------------------------------- student checkpoints
def tiny_config():
    ch = [32, 16, 8, 8, 8]; blk = dict(res_block_in_norm='none', res_block_hidden_norm='none', resamplers=['conv_transpose', 'conv_transpose', 'conv_transpose', 'bilinear'])
    head = lambda k: dict(dim_in=ch, dim_out=[None, None, None, None, k], dim_res_blocks=ch, num_res_blocks=[0, 1, 1, 1, 0], **blk)
    return dict(encoder=dict(backbone='dinov2_vits14', intermediate_layers=[5, 11], dim_out=32), neck=dict(dim_in=[34, 2, 2, 2, 2], dim_out=None, dim_res_blocks=ch, num_res_blocks=[0, 1, 1, 1, 0], **blk),
                points_head=head(3), mask_head=head(1), scale_head=dict(dims=[384, 32, 1]), remap_output='exp', num_tokens_range=[64, 144])


@pytest.fixture(scope='module')
def ckpt(tmp_path_factory):
    torch.manual_seed(0); net = EV.moge_v2()(**tiny_config()).eval(); d = tmp_path_factory.mktemp('ck'); sd = net.state_dict()
    torch.save(dict(model_config=tiny_config(), ema={f'module.{k}': v for k, v in sd.items()} | dict(n_averaged=torch.tensor(5)), model={k: v+1 if v.is_floating_point() else v for k, v in sd.items()}, step=7), d/'with_config.pt')
    torch.save(dict(ema_model=sd), d/'no_config.pt'); json.dump(tiny_config(), open(d/'arch.json', 'w'))
    torch.save(dict(model_config=tiny_config(), ema={k: v for k, v in sd.items() if 'scale_head' not in k}), d/'missing.pt')
    return net, d


def test_student_loads_the_chosen_weights(ckpt):
    net, d = ckpt; g, meta = EV.student(f'student:{d}/with_config.pt', 'ema', 'cpu', 's'); sd = net.state_dict()
    assert all(torch.equal(v, g.m.state_dict()[k]) for k, v in sd.items()) and meta['config_from'] == 'checkpoint' and meta['step'] == 7
    g2, _ = EV.student(f'student:{d}/with_config.pt', 'model', 'cpu', 's'); assert all(torch.equal(v+1 if v.is_floating_point() else v, g2.m.state_dict()[k]) for k, v in sd.items())
    g3, m3 = EV.student(f'student:{d}/no_config.pt:{d}/arch.json', 'ema', 'cpu', 's'); assert all(torch.equal(v, g3.m.state_dict()[k]) for k, v in sd.items()) and m3['config_from'].startswith(str(d))
    x = torch.rand(1, 3, 56, 70)
    with torch.inference_mode(): a, b = net.forward(x, 64), g.m.forward(x, 64)
    assert all(torch.equal(a[k], b[k]) for k in a)
    with pytest.raises(ValueError): EV.student(f'student:{d}/no_config.pt', 'ema', 'cpu', 's')                   # no config and no arch
    with pytest.raises(KeyError): EV.student(f'student:{d}/no_config.pt:{d}/arch.json', 'model', 'cpu', 's')      # no such key
    with pytest.raises(ValueError, match='missing'): EV.student(f'student:{d}/missing.pt', 'ema', 'cpu', 's')     # never a silent random head
    assert EV.parse('student:/a/b.pt:vitb') == ('/a/b.pt', 'vitb') and EV.parse('student:/a/b.pt') == ('/a/b.pt', None)


def test_layout_is_the_trees_not_vos(tmp_path):
    X, X25 = EV.harness()                                                                                          # the decoys in $VO/code raise if touched
    for mod, rel in ((X, 'x22/run.py'), (X25, 'x25/run.py'), (X.models, 'models.py'), (sys.modules['cutouts'], 'x16/cutouts.py')):
        assert os.path.realpath(mod.__file__) == os.path.realpath(f'{CODE}/{rel}'), (mod.__file__, rel)
    os.makedirs(tmp_path/'x22'); open(tmp_path/'x22'/'run.py', 'w').close()
    with pytest.raises(ImportError, match=r'research_autonomy/code .*missing: x25'): EV.layout(str(tmp_path))


@pytest.fixture(scope='module')
def trained(tmp_path_factory):
    """train_student.py's own Trainer (its --dry recipe and tiny net, CPU) writes the files evaluate.py must read, by its own save() and export_ema().
    Two EMA updates after moving the raw weights stand in for training steps, so this does not hang on the data pipeline (being edited by its owner)."""
    import train_student as TS
    d = tmp_path_factory.mktemp('trainer'); TS.add_third_party()
    tr = TS.Trainer(TS.dry_config(d/'ws', ['probe.n=0', 'checkpoint_every=0', 'steps=2'], shards=d/'shards'), d/'ws', 'cpu'); g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for _ in range(2):
            for p in tr.base.parameters(): p.add_(1e-2*torch.randn(p.shape, generator=g))
            tr.ema.update(tr.base); tr.step += 1
    assert tr.save() is not None and tr.export_ema().exists()
    return tr, d/'ws'


def test_student_loads_the_trainers_own_files(trained):
    tr, ws = trained; ema, raw = dict(tr.ema.shadow), tr.base.state_dict(); last = f'{tr.step:08d}.pt'
    same = lambda g, ref: all(torch.equal(g.m.state_dict()[k], v.to(g.m.state_dict()[k].dtype)) for k, v in ref.items()) and set(ref) == set(g.m.state_dict())
    got = {}
    for given, key, want, read in ((f'{ws}', 'ema', ema, 'ema.shadow'), (f'{ws}/checkpoints/latest', 'ema', ema, 'ema.shadow'), (f'{ws}/checkpoints/{last}', 'model', raw, 'model'),
                                   (f'{ws}/ema_model.pt', 'ema', ema, 'model (EMA export)')):
        g, meta = EV.student(f'student:{given}', key, 'cpu', 's'); got[given, key] = g
        assert same(g, want) and meta['read'] == read and meta['weights'] == ('EMA' if key == 'ema' else 'raw'), (given, key, meta['read'])
        assert os.path.basename(meta['checkpoint']) == (last if 'ema_model' not in given else 'ema_model.pt')
    assert not same(got[f'{ws}/checkpoints/{last}', 'model'], ema)                                                  # the two weight sets differ, so the test can tell them apart
    with pytest.raises(ValueError, match='EMA export'): EV.student(f'student:{ws}/ema_model.pt', 'model', 'cpu', 's')    # never raw weights under an EMA file
    ck = torch.load(ws/'ema_model.pt', weights_only=True)
    for marker in (dict(ema=True), dict(kind='ema')):                                                               # the documented marker, if the trainer adds one
        torch.save(ck | marker, ws/'exported.pt'); g, _ = EV.student(f'student:{ws}/exported.pt', 'ema', 'cpu', 's'); assert same(g, ema)
        pytest.raises(ValueError, EV.student, f'student:{ws}/exported.pt', 'model', 'cpu', 's')
    st = torch.load(ws/'checkpoints'/last, weights_only=True); torch.save(st | dict(ema=None), ws/'no_ema.pt')
    with pytest.raises(KeyError, match='no EMA'): EV.student(f'student:{ws}/no_ema.pt', 'ema', 'cpu', 's')
    m = EV.wrap(got[f'{ws}', 'ema']); o = m(np.random.default_rng(0).integers(0, 255, (48, 64, 3), dtype=np.uint8), {'U': None}, 'tiny trainer net')
    assert o['U']['depth'].shape == (48, 64)


def write_pfm(path, d):
    """A PFM as the format stores it: rows bottom to top, little-endian (scale -1)."""
    open(path, 'wb').write(f'Pf\n{d.shape[1]} {d.shape[0]}\n-1.0\n'.encode()+np.flipud(d).astype('<f4').tobytes())


def test_inspacetype_index_reader_and_run(ckpt, tmp_path):
    import prep_dev as P
    from PIL import Image
    meta = P.ist_meta(); pl = P.ist_places(meta); assert len(meta) == 1260 and len(set(pl['run'].values())) == 74 and pl['run']['0001'] == pl['run']['0004'] != pl['run']['0005']
    ev = tmp_path/'eval'/'InSpaceType'; os.makedirs(ev); rng = np.random.default_rng(4); D = {}
    for i in ('0001', '0002', '0003', '0006'):
        Image.fromarray(rng.integers(0, 255, (40, 64, 3), dtype=np.uint8)).save(ev/f'{i}_L.jpg')
        if i != '0006':                                                                                              # 0006: a photo without depth
            d = np.linspace(.5, 12, 20*32, dtype=np.float32).reshape(20, 32); d[0, :4] = np.nan; d[1, :4] = 0; D[i] = d; write_pfm(ev/f'{i}.pfm', d)
    a = EV.read_pfm(str(ev/'0001.pfm')); assert np.array_equal(np.nan_to_num(a, nan=-1), np.nan_to_num(D['0001'], nan=-1))          # upright: row 0 is the top
    cv2 = pytest.importorskip('cv2'); assert np.array_equal(np.nan_to_num(cv2.imread(str(ev/'0001.pfm'), -1), nan=-1), np.nan_to_num(a, nan=-1))
    man = str(tmp_path/'dev.json')
    with pytest.raises(SystemExit): P.inspacetype(man, str(tmp_path/'eval'), str(tmp_path/'panel'))                   # not the makers' 1,260 pairs
    P.inspacetype(man, str(tmp_path/'eval'), str(tmp_path/'panel'), need_all=False); M = json.load(open(man)); s = M['sets']['InSpaceType']
    assert s['role'] == 'rank' and sorted(s['photos']) == [['0001', 'run01'], ['0002', 'run01'], ['0003', 'run01']] and s['alt_places']['h2']['0002'] == 'H2_08' and 'InSpaceType' in M['exclude_from_training']['families']
    row = json.loads(open(tmp_path/'panel'/'index.jsonl').readline()); assert row['K'] is None
    u = os.environ.get('USER'); assert not u or P.anon(f'/freespace/local/{u}/fresh_test/x') == '/freespace/local/$USER/fresh_test/x'          # no login name in a manifest
    rgb, d, K = EV.read_raw(row | {k: os.path.expandvars(row[k]) for k in ('rgb', 'depth')}); assert rgb.shape == (40, 64, 3) and K is None and d.shape == (20, 32)
    assert d[0, :4].sum() == 0 and d[1, :4].sum() == 0 and (d[D['0001'] > 10] == 0).all() and d.max() <= 10 and d[d > 0].min() > .01        # the makers' (.01, 10] m
    _, ck = ckpt; out = str(tmp_path/'out'); args = ['evaluate.py', f'student:{ck}/with_config.pt', f'dev:{man}:rank', out, '--frames=W,L', '--cams=U,K', '--name=ist']
    assert EV.main(len(args), *args) == 0; R = [json.loads(x) for x in open(f'{out}/ist_0.jsonl')]
    assert sorted((r['id'], r['frame'], r['cam'], r['place'], r['fov_true']) for r in R) == [(i, 'W', 'U', 'run01', None) for i in ('0001', '0002', '0003')] and all(r['last'] for r in R)
    T = JD.read([out]); assert JD.regroup(T, man, 'h2') == 3 and {r['place'] for r in T.values()} == {'H2_08'}


def panel(root, n=3):
    os.makedirs(root, exist_ok=True); rng = np.random.default_rng(2); rows = []
    for i in range(n):
        H, W = 60, 80; y, x = np.mgrid[:H, :W]; rgb = np.stack([x*3, y*4, (x+y) % 50*5], -1).clip(0, 255).astype(np.uint8); dep = (2+x/40+rng.normal(0, .01, (H, W))).astype(np.float32); dep[rng.random((H, W)) < .2] = 0
        K = np.array([[60., 0, 41.], [0, 60., 29.], [0, 0, 1]], np.float32); np.savez(f'{root}/p{i}.npz', rgb=rgb, depth=dep, K=K); rows.append(dict(id=f'p{i}', family='Synth', scene=f's{i//2}', npz=f'p{i}.npz'))
    open(f'{root}/index.jsonl', 'w').writelines(json.dumps(r)+'\n' for r in rows); return root


def raw_tree(root, kind):
    """The acquisition layout on ilab3: frames/<dir>/<stem>.{jpg,png,json}, 16-bit PNG depth; one incomplete triple."""
    from PIL import Image
    dirs = dict(infinigen2={'111_0': ['traj0_0000', 'traj2_0000'], '111_1': ['traj0_0000', 'traj2_0000'], '222_0': ['traj0_0000', 'traj2_0000']},
                orad3d={'x2021_0222_1720': ['1', '2'], 'y0602_1320': ['3', '4'], 'c2021_0228_1819': ['5']})[kind]
    unit = dict(infinigen2='mm', orad3d='m256')[kind]; os.makedirs(f'{root}/frames'); open(f'{root}/frames/_log.jsonl', 'w').write('{}\n')
    for d, stems in dirs.items():
        os.makedirs(f'{root}/frames/{d}')
        for s in stems:
            Image.fromarray(np.full((12, 16, 3), 90, np.uint8)).save(f'{root}/frames/{d}/{s}.jpg')
            z = np.full((12, 16), 2000, np.uint16); z[0, 0] = 0; z[0, 1] = 65535; Image.fromarray(z).save(f'{root}/frames/{d}/{s}.png')
            json.dump(dict(K=[[10., 0, 8], [0, 10., 6], [0, 0, 1]], unit=unit, convention='planar z'), open(f'{root}/frames/{d}/{s}.json', 'w'))
    os.remove(f'{root}/frames/{d}/{s}.png')                                                                                # the last triple lacks its depth


def test_raw_index_family_check_and_frozen_manifest(tmp_path):
    import prep_dev as P
    for kind in ('infinigen2', 'orad3d'): raw_tree(str(tmp_path/kind), kind); P.rawindex(kind, str(tmp_path/kind), str(tmp_path/'ix'/kind))
    I = [json.loads(x) for x in open(tmp_path/'ix'/'infinigen2'/'index.jsonl')]; O = [json.loads(x) for x in open(tmp_path/'ix'/'orad3d'/'index.jsonl')]
    assert [(r['id'], r['scene'], r['alt']['room']) for r in I][:3] == [('111_0/traj0_0000', 'inf2_111', 'inf2_111_0'), ('111_0/traj2_0000', 'inf2_111', 'inf2_111_0'),
                                                                        ('111_1/traj0_0000', 'inf2_111', 'inf2_111_1')] and len(I) == 5              # 222_0/traj2: no png
    assert sorted({(r['scene'], r['alt']['seq']) for r in O}) == [('day0222', 'x2021_0222_1720'), ('day0602', 'y0602_1320')] and len(O) == 4   # c2021_0228: no png
    rgb, d, K = EV.read_raw(I[0]); assert d[0, 0] == 0 and d[0, 1] == 0 and np.allclose(d[1:], 2.) and K[0, 0] == 10 and rgb.shape == (12, 16, 3)   # mm; 0 and 65535 = none
    _, d, _ = EV.read_raw(O[0]); assert np.allclose(d[1:], 2000/256) and d[0, 1] == 0                                                   # value / 256 m
    man = str(tmp_path/'dev.json'); npz = panel(str(tmp_path/'pi'), n=4)
    P.family(man, 'Infinigen', f'{npz},{tmp_path}/ix/infinigen2', [1, 1], 2); s = json.load(open(man))['sets']['Infinigen']
    n2 = {'inf2_111': 4, 'inf2_222': 1}[next(p for i, p in s['photos'] if not i.startswith('p'))]
    assert s['selection']['places_by_panel'] == {npz: 1, f'{tmp_path}/ix/infinigen2': 1} and len(s['photos']) == 2+min(2, n2) and s['family'] == 'Infinigen'
    assert all(s['alt_places']['room'][i] == (p if i.startswith('p') else 'inf2_'+i.split('/')[0]) for i, p in s['photos'])            # no alt: the place itself
    P.family(man, 'ORAD-3D', f'{tmp_path}/ix/orad3d', None, 1); s = json.load(open(man))['sets']['ORAD-3D']
    assert sorted(p for _, p in s['photos']) == ['day0222', 'day0602'] and s['alt_places']['seq']
    json.dump(dict(json.load(open(man)), sets=dict(json.load(open(man))['sets'], Away=dict(role='rank', panel='/nonexistent/panel', photos=[['a', 'b']]))), open(tmp_path/'away.json', 'w'))
    P.check(str(tmp_path/'away.json'), ['Away'], str(tmp_path/'away.check.json')); assert json.load(open(tmp_path/'away.check.json'))['Away']['present'] is False
    P.check(man); c = json.load(open(f'{man}.check.{P.host()}.json'))
    assert c['Infinigen']['present'] and c['Infinigen']['photos'] == len(s_inf := json.load(open(man))['sets']['Infinigen']['photos']) and s_inf
    assert c['ORAD-3D']['files'] == 1+2*2 and c['ORAD-3D']['bytes'] > 0
    P.finish(man, [f'{man}.check.{P.host()}.json']); M = json.load(open(man)); sha = open(f'{man}.sha256').read().split()
    assert sha == [__import__('hashlib').sha256(open(man, 'rb').read()).hexdigest(), 'dev.json'] and M['sets']['ORAD-3D']['host'] == [P.host()]
    assert {'Infinigen', 'UniSIN', 'ORAD-3D', 'inspacetype'} <= set(M['exclude_from_training']['families']) and M['panel_hosts'][npz]['sets'] == ['Infinigen']


def test_evaluate_runs_a_student_on_a_panel_and_resumes(ckpt, tmp_path):
    _, d = ckpt; p = panel(str(tmp_path/'panel')); out = str(tmp_path/'out'); args = ['evaluate.py', f'student:{d}/with_config.pt', f'panel:{p}:Synth', out, '--frames=W,L', '--cams=U,K,X', '--name=tiny']
    assert EV.main(len(args), *args) == 0; R = [json.loads(x) for x in open(f'{out}/tiny_0.jsonl')]
    assert {(r['frame'], r['cam']) for r in R} == {('W', 'U'), ('W', 'K'), ('W', 'X'), ('L', 'U'), ('L', 'K')} and sum(r['last'] for r in R) == 3
    assert {r['place'] for r in R} == {'s0', 's1'} and all(r['tokens'] == 144 and r['model'] == 'tiny' and 'bf1' in r and 'e' in r for r in R)
    assert {r['cam'] for r in R if r['id'] != 'p0'} == {'U', 'K'}                                                 # X only on every 20th photo
    meta = json.load(open(f'{out}/tiny.meta.json')); assert meta['key'] == 'ema' and len(meta['sha256']) == 64
    open(f'{out}/tiny_0.jsonl', 'a').write(json.dumps(dict(R[0], id='p9', last=False))+'\n{"cut off')              # a photo without its last line and a broken tail
    assert EV.main(len(args), *args) == 0; assert len([json.loads(x) for x in open(f'{out}/tiny_0.jsonl')]) == len(R)
    bad = args[:-1]+['--name=tiny', '--key=model']; pytest.raises(AssertionError, EV.main, len(bad), *bad)           # another checkpoint key into the same file


# ---------------------------------------------------------------- judge
def records(gain, sets=('A', 'B', 'C'), places=25, per=3, seed=0, model='cand', ref='ref', noise=.0):
    """Made-up records: the reference's |e| per photo, and a candidate whose |e| is exactly (1 - gain) times it (plus optional noise)."""
    rng = np.random.default_rng(seed); R = {}
    for s in sets:
        for p in range(places):
            b = rng.normal(0, .15)
            for k in range(per):
                e = b+rng.normal(0, .08); i = f'{p}_{k}'; base = dict(set=s, id=i, place=str(p), frame='W', level='top', cam='U', n=10, n_truth=10)
                R[ref, s, i, 'W', 'top', 'U'] = base | dict(model=ref, e=e, rel=abs(e)*2, d1=.8)
                R[model, s, i, 'W', 'top', 'U'] = base | dict(model=model, e=e*(1-gain)+rng.normal(0, noise), rel=abs(e)*2*(1-gain), d1=.9)
    return R


def test_judge_counts_places_and_sets_equally():
    R = {}
    for s, i, p, e in (('A', '1', 'p1', .1), ('A', '2', 'p1', .3), ('A', '3', 'p2', .2), ('B', '4', 'p3', .4)):
        for m, x in (('cand', e), ('moge2', 2*e)): R[m, s, i, 'W', 'top', 'U'] = dict(model=m, set=s, id=i, place=p, e=x, n=1, n_truth=1)
    T = JD.Table(R, 'W', 'top', 'U'); o = JD.mark(T, 'cand', 'moge2', 'e', False)
    assert o['score']['cand'] == pytest.approx((.2+.4)/2) and o['score']['ref'] == pytest.approx(.6) and o['gain'][0] == pytest.approx(50.)
    c = JD.mark(T, 'cand', 'const', 'e', False); assert c['score']['ref'] == pytest.approx(np.mean([np.mean([(.2407+.6407)/2, .4407]), .8407]))


def test_focal_error():
    f = lambda fov: 640/(2*math.tan(math.radians(fov)/2))                                                            # focal in px at width 640
    assert JD.focal(dict(fov=60., fov_true=50.)) == pytest.approx(abs(math.log(f(60)/f(50)))) and JD.focal(dict(fov=None, fov_true=50.)) is None
    R = {}
    for k, (fc, fm) in enumerate(((55., 50.), (45., 50.), (52., 50.))):
        for m, fov in (('cand', fc), ('moge2', fm+2*(fc-fm))):
            R[m, 'A', str(k), 'W', 'top', 'U'] = dict(model=m, set='A', id=str(k), place=str(k), e=.1, n=1, n_truth=1, fov=fov, fov_true=50.)
    o = JD.mark(JD.Table(R, 'W', 'top', 'U'), 'cand', 'moge2', 'f', False); assert o['score']['cand'] == pytest.approx(np.mean([JD.focal(R['cand', 'A', str(k), 'W', 'top', 'U']) for k in range(3)]))
    assert o['gain'][0] == pytest.approx(100*(1-o['score']['cand']/o['score']['ref'])) and o['gain'][0] > 40


def test_judge_finds_a_planted_gain_and_sizes_its_power():
    T = JD.Table(records(.20, noise=.02), 'W', 'top', 'U'); o = JD.mark(T, 'cand', 'ref', 'e', True)
    assert o['gain'][0] == pytest.approx(20, abs=2) and o['word'] == 'ahead' and set(o['by_set']) == {'A', 'B', 'C'} and set(o['loso']) == {'A', 'B', 'C'}
    assert o['sets_as_sample']['n'] == 3 and o['sets_as_sample']['better'] == 3
    p = o['power']; assert p['false_alarm'] <= .06 and p['mde80_planted'] is not None and abs(p['mde80_planted']-p['mde80_analytic']) < .35*p['mde80_analytic']
    assert all(p['power'][a] <= p['power'][b]+.02 for a, b in zip(sorted(p['power']), sorted(p['power'])[1:]))      # power grows with the planted gain
    r = JD.mark(T, 'cand', 'ref', 'rel', False); assert r['gain'][0] == pytest.approx(20.) and r['word'] == 'ahead'
    d = JD.mark(T, 'cand', 'ref', 'd1', False); assert d['gain'][0] == pytest.approx(10.) and d['word'] == 'ahead'      # points
    n = JD.mark(JD.Table(records(0., noise=0.), 'W', 'top', 'U'), 'cand', 'ref', 'e', False); assert n['gain'][0] == pytest.approx(0) and n['word'] == 'not shown'


def test_judge_seeds_widen_the_interval_and_lost_maps_drop_photos():
    R = records(.1, noise=.0, model='s0') | records(.1, noise=.0, model='s1', seed=0)
    for k, r in list(R.items()):
        if k[0] == 's1': R[k] = dict(r, e=r['e']*.85)                                                                  # the second seed is 15% better again
    T = JD.Table(R, 'W', 'top', 'U'); one = JD.mark(T, 's0', 'ref', 'e', False); two = JD.mark(T, 's0+s1', 'ref', 'e', False)
    assert two['gain'][2]-two['gain'][1] > one['gain'][2]-one['gain'][1] and set(two['single_seeds']) == {'s0', 's1'}
    k = ('s0', 'A', '0_0', 'W', 'top', 'U'); R[k] = dict(R[k], n=5); o = JD.mark(JD.Table(R, 'W', 'top', 'U'), 's0', 'ref', 'e', False)
    assert o['photos'] == 3*25*3-1 or 'A' in o['left_out']                                                           # a map under 99% of the points is lost


def test_judge_draws_are_e28s_whatever_the_sets_or_their_order():
    D = JD.D; rng = np.random.default_rng(3); n = 700; ds = np.array(D.SEVEN)[np.arange(n) % 7]; pl = np.array([f'p{x}' for x in rng.integers(0, 12, n)]); X = rng.random((n, 3))
    a = D.means(X, ds, pl)                                                                                          # e28 / Table 5: sets numbered by SEVEN
    assert all(np.array_equal(a[s], v) for s, v in JD.means(X, ds, pl, D.SEVEN[::-1]).items())
    assert all(np.array_equal(a[s], v) for s, v in JD.means(X, ds, pl, ['HAMMER', 'KITTI']).items())               # a subset keeps each set's draws
    d2 = np.where(ds == 'KITTI', 'ZEDD', ds); z = lambda S: JD.means(X, d2, pl, S)['ZEDD']; assert np.array_equal(z(['ZEDD']), z(['NYUv2', 'HAMMER', 'ZEDD']))
    assert not np.array_equal(z(['ZEDD'])[1:], a['NYUv2'][1:])


def test_judge_gives_e28s_printed_intervals():
    """e28_without_diode.py prints (MA = metricanything_pointmap over MoGe-2, true camera; seven sets | six without DIODE): -12.0 [-19.7, -5.7] | -15.6 [-26.0, -7.4];
    unik3d: -2.4 [-19.2, 11.0] | -5.3 [-27.2, 11.3]. The judge, given the same per-photo errors as records, must print the same."""
    if not os.path.exists(f'{RA}/results/dimed_errors/errors_44runs.npz'): pytest.skip('results/dimed_errors/errors_44runs.npz is a local file, not in git')
    D = JD.D; E, ds, pl, _, _ = D.read_public(); R = {}
    for m in ('moge2', 'metricanything_pointmap', 'unik3d'):
        for j, (s, q) in enumerate(zip(ds.tolist(), pl.tolist())): R[m, s, str(j), 'W', 'top', 'K'] = dict(model=m, set=s, id=str(j), place=q, e=float(E[m+'_withK'][j]), n=1, n_truth=1)
    for m, want in (('metricanything_pointmap', ('-12.0 [-19.7, -5.7]', '-15.6 [-26.0, -7.4]')), ('unik3d', ('-2.4 [-19.2, 11.0]', '-5.3 [-27.2, 11.3]'))):
        for S, w in ((D.SEVEN[::-1], want[0]), (['HAMMER', 'DDAD', 'iBims-1', 'ETH3D', 'KITTI', 'NYUv2'], want[1])):
            o = JD.mark(JD.Table(R, 'W', 'top', 'K', list(S), diode_k='K'), m, 'moge2', 'e', False); assert D.t(o['gain']) == w, (m, S, D.t(o['gain']), w)


def c1_table(role_gate=True):
    """C1's own rows (code/c1_score.rows, three seeds) as records: model 'base' = e_old, c1_s0..2 = e_new; place = C1's site."""
    import c1_score as c
    runs = [f'{RA}/results/r4_C1/runs/b{k}' for k in range(3)]
    G = c.rows([f'{d}/gate.jsonl' for d in runs], lambda r: r['role'] == 'gate') if role_gate else {s: c.rows([f'{d}/panel/{s}.jsonl' for d in runs], lambda r: True)[s] for s in c.SETS}
    R = {}
    for f, rows in G.items():
        for r in rows:
            base = dict(set=f, id=r['id'], place=r['site'], n=1, n_truth=1); R['base', f, r['id'], 'W', 'top', 'U'] = base | dict(model='base', e=r['old'])
            for k, x in enumerate(r['new']): R[f'c1_s{k}', f, r['id'], 'W', 'top', 'U'] = base | dict(model=f'c1_s{k}', e=float(x))
    return JD.Table(R, 'W', 'top', 'U'), G


@pytest.mark.parametrize('gate,want', [(True, .483), (False, .114)])
def test_transfer_slope_gives_c1s_numbers(gate, want):
    sys.path.insert(0, CODE); import c1_audit
    T, G = c1_table(gate); o = JD.transfer(T, 'base', 'c1_s0+c1_s1+c1_s2')
    assert o['within']['slope'][0] == pytest.approx(c1_audit.audit(G)['within_family']['slope'], abs=1e-9) == pytest.approx(want, abs=5e-4)   # C1 RESULT: .48 gate sites, .11 benchmarks
    assert all(v['recovered'][0] == pytest.approx(b, abs=1e-9) for b, v in o['planted'].items())                                          # planted slopes come back exactly
    assert o['within']['slope'][1] < want < o['within']['slope'][2] and o['mde80_over_c1_away'] is not None


def main(argc: int, *argv: str) -> int:
    return int(pytest.main([__file__, '-q', *argv[1:]]))


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
