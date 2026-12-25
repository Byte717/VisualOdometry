"""Review g2_1 of the G2 in-job reference change. Mac CPU, synthetic data only, fake model, no weights, nothing downloaded.
Imports the COPIES of the X23 programs in ../code (identical to the folder's files; see ../code_SHA256SUMS) and writes only into ../work.
usage: python g2_review_tests.py [A B C D E F G H]   (default: all)"""
import contextlib
import copy
import glob
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); CODE = os.path.join(ROOT, 'code'); sys.path.insert(0, CODE)
import x23_paths  # noqa: E402

P = x23_paths.setup()
import numpy as np  # noqa: E402
import torch  # noqa: E402

import x23_analyze as XA  # noqa: E402
import x23_frames as XF  # noqa: E402
import x23_run as XR  # noqa: E402

x17 = XR.x17; models = XR.models
WORK = os.path.join(ROOT, 'work'); os.makedirs(WORK, exist_ok=True)
RES = []
X17_REC = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(ROOT))), 'research_autonomy', 'results', 'x17', 'records.jsonl')


def check(name, ok, detail=''):
    RES.append((name, bool(ok))); print(f'{"ok " if ok else "BAD"} {name}' + (f': {detail}' if detail else ''), flush=True)


def quiet(f, *a, **k):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        r = f(*a, **k)
    return r, buf.getvalue()


def recs(d):
    path = f'{d}/records.jsonl'; R = XA.load(path); ids, drives, days, by = XA.table(R)
    return path, R, ids, by, XA.load_ref(path), XA.load_runs(path)


def g2_of(d, n, ref=None, x17_stored=None, by_edit=None):
    path, R, ids, by, REF, runs = recs(d)
    if by_edit:
        R = copy.deepcopy(R)
        for r in R:
            by_edit(r)
        ids, _, _, by = XA.table(R)
    G, out = quiet(XA.gates, ids, by, REF if ref is None else ref, x17_stored, expect=n, say=print, runs=runs)
    return G, out


class Patch:
    """Temporarily set attributes; always restored."""
    def __init__(self, *triples):
        self.t = triples; self.old = []

    def __enter__(self):
        for obj, name, val in self.t:
            self.old.append((obj, name, getattr(obj, name))); setattr(obj, name, val)
        return self

    def __exit__(self, *a):
        for obj, name, val in reversed(self.old):
            setattr(obj, name, val)
        return False


def dry(name, photos=3, mode='shape', hard_stop=1e9, fresh=True):
    d = f'{WORK}/{name}'
    if fresh:
        shutil.rmtree(d, ignore_errors=True)
    (code, res), out = quiet(XR.dry_run, d, mode, photos, hard_stop)
    return d, code, res, out


# ----------------------------------------------------------------------------------------------------------------- A: X17's own code path

def test_A():
    """The in-job reference rows equal an independent recomputation by X17's own code (fresh steps.frames on a fresh reading, steps.settings
    with its own tokens, a separately made steps.Model on a separate fake, steps.line). X17's Model.__init__ and models.load are never called
    (both patched to raise); in the non-fake Net path models.load is called exactly once per run."""
    def boom(*a, **k):
        raise AssertionError('a second model load was attempted')
    with Patch((x17.Model, '__init__', boom), (models, 'load', boom)):
        d, code, res, out = dry('A_dry', 3)
    check('A1 dry run with steps.Model.__init__ and models.load patched to raise: runs to exit 0 (the reference never loads a model)', code == 0, f'exit {code}')
    path, R, ids, by, REF, runs = recs(d)
    E, Q = XR.dry_entries(3); L = XF.synthetic_loader(); dev = x23_paths.device(); worst = 0.; mism = []
    fake = XR.FakeMoGe('shape').to(dev); m = x17.Model.__new__(x17.Model); m.g = types.SimpleNamespace(m=fake, dev=dev); m.net = fake.forward; m.kept = None; fake.forward = m.once
    X = {(r['id'], r['setting'], r['cam']): r for r in REF}
    for e in E:
        q = {k: (v.copy() if hasattr(v, 'copy') else v) for k, v in Q[e['source']].items()}
        fx = x17.frames(q, L); S = x17.settings(fx)
        for s in ('T36', 'Lp'):
            f, rgb, t = S[s]; g, K = fx[f][1:]; fov = models.fov_from_K(K, g.shape[1])
            for cam, (dd, ok, seen) in m(rgb, t, fov, 'indep').items():
                ln = x17.line(dd, ok, g)[0]; r = X[e['source'], s, cam]
                want = dict(frame=f, tokens=t, fed=list(rgb.shape[:2]), hw=list(g.shape), fov=seen, fov_true=fov, sha_fed=hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest(), **ln)
                bad = {k: (r.get(k), v) for k, v in want.items() if r.get(k) != v}
                if bad:
                    mism.append((e['source'], s, cam, bad))
                worst = max(worst, abs(r['new']-ln['new']))
    check('A2 in-job reference rows equal an independent rerun of X17\'s code (fresh frames, settings with X17\'s own Lp tokens, separate Model, line): every field bit for bit',
          not mism and len(REF) == 12, f'{len(REF)} rows; mismatches {mism[:2]}; largest |new diff| {worst}')
    # T36's and Lp's photo as fed equal X23's T and L arm inputs bit for bit, tokens equal
    eq = all(X[i, s, 'U']['sha_fed'] == by[i][a]['sha_image'] and X[i, s, 'U']['tokens'] == by[i][a]['tokens'] for i in ids for a, s in (('T', 'T36'), ('L', 'Lp')))
    check('A3 T36 / Lp as fed equal X23\'s T / L inputs (sha256) with the same tokens on every photo', eq)
    # the non-fake Net path: models.load counted, snap + weights hash planted for a temp file
    calls = []
    tmp = tempfile.NamedTemporaryFile(dir=WORK, suffix='.pt', delete=False); tmp.write(b'not weights'); tmp.close(); sha = hashlib.sha256(b'not weights').hexdigest()

    def load(name, dev='cuda'):
        calls.append(name); fk = XR.FakeMoGe('shape').to(dev); return types.SimpleNamespace(m=fk, dev=dev, name=name)
    with Patch((models, 'load', load), (models, 'snap', lambda repo, pattern='*': tmp.name), (XR, 'WEIGHTS', sha)):
        net = XR.Net(dev)
        E2, Q2 = XR.dry_entries(2); d2 = f'{WORK}/A_realpath'; shutil.rmtree(d2, ignore_errors=True)
        code2, out2 = quiet(XR.run, E2, lambda e: {k: (v.copy() if hasattr(v, 'copy') else v) for k, v in Q2[e['source']].items()}, L, d2, net, dev, 1e9)
    os.remove(tmp.name)
    _, R2, _, _, REF2, _ = recs(d2)
    check('A4 non-fake Net path (models.load patched to a counting fake): one models.load for the whole run, reference rows written, run exits 0 or 4 only by gates',
          calls == ['moge2_normal'] and len(REF2) == 8 and code2 in (0, 4), f'models.load calls {calls}; exit {code2}; {len(REF2)} reference rows')


# ----------------------------------------------------------------------------------------------------------------- B: frames not mutated

def test_B():
    """Fr['_photo']['x17'] (the frames the reference uses) is not changed by X23's build or by X23's ten passes: equal bit for bit to a fresh
    steps.frames on a fresh reading after all arms ran. (Both X23's T / L and the reference use the SAME arrays, so G2 could not see an
    in-place change; this test is what shows there is none.)"""
    E, Q = XR.dry_entries(3); L = XF.synthetic_loader(); dev = x23_paths.device(); net = XR.Net(dev, XR.FakeMoGe('shape'))
    cp = lambda e: {k: (v.copy() if hasattr(v, 'copy') else v) for k, v in Q[e['source']].items()}
    j, flag = XF.donor_index(E, 0); Fr = XF.build(cp(E[0]), L, dict(T=x17.frames(cp(E[j]), L)['T'][0], id=E[j]['source'], flag=flag))
    fp = float(Fr['_photo']['K'][0, 0]); xref = Fr['L']['rgb'].shape[1]/2*fp/float(Fr['L']['K'][0, 0]); mT = None
    for a in XR.PASS_ARMS:
        r, mp, M = XR.one_pass(net, Fr[a], fp, xref, a, mT)
        if a == 'T':
            x0, y0, ww, hh = Fr[a]['windows']['L']; mT = M[y0:y0+hh, x0:x0+ww].clone()
    fresh = x17.frames(cp(E[0]), L); fx = Fr['_photo']['x17']
    same = all(np.array_equal(fx[f][k], fresh[f][k]) and fx[f][k].dtype == fresh[f][k].dtype for f in fresh for k in range(3))
    check('B1 X17 frames used by the reference are unchanged by build() and the 10 arm passes (bit for bit against a fresh steps.frames)', same)
    check('B2 X23\'s T and L arm inputs are the very arrays of steps.frames (shared objects: G2 compares the network path, not frame building)',
          Fr['T']['rgb'] is fx['T'][0] and Fr['L']['rgb'] is fx['L'][0])


# ----------------------------------------------------------------------------------------------------------------- C: can G2 fail

def test_C():
    """Code-level planted faults in dry runs (3 photos): G2 must fail on each fault in X23's own path and hold with no fault."""
    d, code, res, out = dry('C0_clean', 3)
    G = res['gates']; check('C0 no planted fault: G2 holds (and every gate holds)', G['G2'][0] and all(v for v, _ in G.values()), G['G2'][1][-120:])

    def with_build(edit):
        orig = XF.build

        def b(q, loader, donor=None):
            out_ = orig(q, loader, donor); edit(out_); return out_
        return Patch((XF, 'build', b))

    cases = []

    def tok(o):
        o['L']['tokens'] += 1
    cases.append(('C1 X23\'s L fed with Lp tokens + 1', with_build(tok), False))

    def roll(o):
        o['T']['rgb'] = np.ascontiguousarray(np.roll(o['T']['rgb'], 1, axis=1))
    cases.append(('C2 X23\'s T built differently: rolled one pixel to the right', with_build(roll), None))

    def grey(o):
        o['T']['rgb'] = np.clip(o['T']['rgb'].astype(np.int16)+1, 0, 255).astype(np.uint8)
    cases.append(('C3 X23\'s T built differently: +1 grey level', with_build(grey), False))

    def lfromT(o):
        o['L']['rgb'] = np.clip(np.round(o['RL']['rgb']), 0, 255).astype(np.uint8)
    cases.append(('C4 X23\'s L built differently: T resampled onto L\'s grid (RL), rounded to 8 bit, instead of the loader\'s turn', with_build(lfromT), None))

    def photoK(o):
        o['T']['K'] = o['_photo']['K'].copy()
    cases.append(('C5 X23\'s T given the photo\'s K instead of the turned frame\'s K (wrong fov into infer for K)', with_build(photoK), False))

    class MaskNet(XR.Net):
        @torch.inference_mode()
        def __call__(self, rgb, tokens, fov, where):
            orig = self.m.infer

            def inf(*a, **k):
                k['apply_mask'] = True; return orig(*a, **k)
            self.m.infer = inf
            try:
                return super().__call__(rgb, tokens, fov, where)
            finally:
                del self.m.infer
    cases.append(('C6 X23\'s Net calls infer() with apply_mask=True', Patch((XR, 'Net', MaskNet)), False))

    for name, patch, want in cases:
        try:
            with patch:
                d, code, res, out = dry('C_case', 3)
        except Exception as e:
            check(f'{name}: the run raised before G2 ({type(e).__name__}: {str(e)[:80]})', want is not True); continue
        G = res['gates'] if res else None
        g2 = G['G2'] if G else (None, 'no gates (run stopped)')
        if want is None:
            check(f'{name}: G2 {"FAILS" if not g2[0] else "holds"} (reported, no expectation fixed)', True, g2[1][-200:])
        else:
            check(f'{name}: G2 fails', g2[0] is False, g2[1][-200:])

    # a fake whose output moves between calls (non-determinism) by a relative eps: holds at 1e-6, fails at 2e-3
    for eps, want in ((1e-6, True), (2e-3, False)):
        class Noisy(XR.FakeMoGe):
            k = 0

            def forward(self, image, num_tokens):
                o = super().forward(image, num_tokens); type(self).k += 1; s = 1+eps*((type(self).k % 7)-3)/3   # T / T36 are 10 passes apart: other factor
                o['points'] = o['points']*s; return o
        orig = XR.FakeMoGe
        with Patch((XR, 'FakeMoGe', Noisy)):
            d, code, res, out = dry('C_noise', 3)
        g2 = res['gates']['G2']
        check(f'C7 fake that changes its map by a relative {eps:g} from pass to pass: G2 {"holds" if want else "fails"}', g2[0] == want, g2[1][-200:])
    shutil.rmtree(f'{WORK}/C_case', ignore_errors=True); shutil.rmtree(f'{WORK}/C_noise', ignore_errors=True)

    # GPU-name independence: the same records with every gpu field and the run start record renamed give the same G2
    d = f'{WORK}/C0_clean'; outs = []
    for gpu in ('NVIDIA RTX A6000', 'NVIDIA RTX 4500 Ada Generation', 'cpu'):
        path, R, ids, by, REF, runs = recs(d)
        R = copy.deepcopy(R); REF = copy.deepcopy(REF); runs = copy.deepcopy(runs)
        for r in R + REF + runs:
            r['gpu'] = gpu
        ids, _, _, by = XA.table(R)
        G, _ = quiet(XA.gates, ids, by, REF, None, expect=3, say=print, runs=runs); outs.append((G['G2'][0], G['G2'][1]))
    check('C8 G2 is the same under the GPU names A6000, RTX 4500 Ada and cpu (same verdict, same text)', len(set(outs)) == 1 and outs[0][0], outs[0][1][:90])
    src = open(XA.__file__).read(); body = src[src.index('def gates('):src.index('def identity_mark(')]
    check('C9 gates() source: no GPU name or A6000 condition (X17_GPU appears only in cross_gpu\'s heading)', 'X17_GPU' not in body and 'A6000' not in body and "r.get('gpu')" not in body)


# ----------------------------------------------------------------------------------------------------------------- D: contamination

def test_D():
    """Forward swap and hook: interleavings and exceptions raised at different points of the reference call."""
    E, Q = XR.dry_entries(2); L = XF.synthetic_loader(); dev = x23_paths.device()
    cp = lambda e: {k: (v.copy() if hasattr(v, 'copy') else v) for k, v in Q[e['source']].items()}
    Fr = XF.build(cp(E[0]), L, dict(T=x17.frames(cp(E[1]), L)['T'][0], id=E[1]['source'], flag='same_day'))
    fp = float(Fr['_photo']['K'][0, 0]); xref = Fr['L']['rgb'].shape[1]/2*fp/float(Fr['L']['K'][0, 0]); fx = Fr['_photo']['x17']; S = x17.settings(fx)
    strip = lambda r: json.dumps({k: v for k, v in r.items() if k not in ('time_s', 'gpu_s')}, sort_keys=True)
    eqmap = lambda a, b: all(np.array_equal(a[k], b[k]) for k in a)

    net0 = XR.Net(dev, XR.FakeMoGe('shape'))            # reference-free baseline
    base = {a: XR.one_pass(net0, Fr[a], fp, xref, a, None)[:2] for a in ('T', 'L', 'HC')}
    net = XR.Net(dev, XR.FakeMoGe('shape')); ref = XR.X17Ref(net); fake = net.m
    seq = []
    seq.append(('T', XR.one_pass(net, Fr['T'], fp, xref, 'T', None)[:2]))
    XR.x17_ref_setting(ref, fx, S, 'Lp', dict(id='x'), 'x')
    seq.append(('L', XR.one_pass(net, Fr['L'], fp, xref, 'L', None)[:2]))
    XR.x17_ref_setting(ref, fx, S, 'T36', dict(id='x'), 'x'); XR.x17_ref_setting(ref, fx, S, 'Lp', dict(id='x'), 'x')
    seq.append(('HC', XR.one_pass(net, Fr['HC'], fp, xref, 'HC', None)[:2]))
    ok = all(strip(r) == strip(base[a][0]) and eqmap(m, base[a][1]) for a, (r, m) in seq)
    check('D1 reference passes interleaved before, between and after X23 arms (Lp between T and L; T36+Lp before HC): every arm record and map equals a reference-free Net', ok)

    # exceptions at three points of the reference call: in forward, in depth_guard.check (after the kept forward), in line (after the call)
    def state():
        return dict(fwd=fake.forward == net.once and 'forward' in fake.__dict__, kept=net.kept is None, low=net.low is None, klow=net.kept_low is None, xk=ref.model.kept is None)

    class Raise(Exception):
        pass
    results = []
    # (1) in forward
    orig_fwd = net.net

    def bad_fwd(*a, **k):
        raise Raise('forward')
    ref.model.net = bad_fwd
    try:
        XR.x17_ref_setting(ref, fx, S, 'T36', dict(id='x'), 'x')
    except Raise:
        pass
    ref.model.net = orig_fwd; results.append(('forward', state()))
    # (2) in depth_guard.check on the K camera (the kept forward output exists at that moment)
    orig_chk = x17.depth_guard.check
    n = [0]

    def bad_chk(*a, **k):
        n[0] += 1
        if n[0] == 2:
            raise Raise('check')
        return orig_chk(*a, **k)
    with Patch((x17.depth_guard, 'check', bad_chk)):
        try:
            XR.x17_ref_setting(ref, fx, S, 'Lp', dict(id='x'), 'x')
        except Raise:
            pass
    results.append(('depth_guard.check, K camera', state()))
    # (3) KeyboardInterrupt (BaseException) inside infer
    orig_inf = XR.FakeMoGe.infer

    def kb(self, *a, **k):
        raise KeyboardInterrupt
    with Patch((XR.FakeMoGe, 'infer', kb)):
        try:
            XR.x17_ref_setting(ref, fx, S, 'T36', dict(id='x'), 'x')
        except KeyboardInterrupt:
            pass
    results.append(('KeyboardInterrupt in infer', state()))
    after = XR.one_pass(net, Fr['T'], fp, xref, 'T after', None)[:2]
    check('D2 a reference call raising in forward, in depth_guard.check (K, after the kept forward) or by KeyboardInterrupt: X23\'s wrapper is back, Net and X17 caches clear; X23\'s next T pass unchanged',
          all(all(s.values()) for _, s in results) and strip(after[0]) == strip(base['T'][0]) and eqmap(after[1], base['T'][1]), str([(w, [k for k, v in s.items() if not v]) for w, s in results]))
    # (4) an exception in steps.line (after the reference call returned) inside x17_ref_setting: the swap is already undone
    with Patch((x17, 'line', lambda *a, **k: (_ for _ in ()).throw(Raise('line')))):
        try:
            XR.x17_ref_setting(ref, fx, S, 'T36', dict(id='x'), 'x')
        except Raise:
            pass
    check('D3 an exception in steps.line after the reference call: wrapper already back, caches clear', all(state().values()), str(state()))
    # (5) in run(): a reference that raises ends the run with the exception; the photo leaves no line, only .part maps that the next start removes
    d = f'{WORK}/D_raise'; shutil.rmtree(d, ignore_errors=True)

    class BadRef(XR.X17Ref):
        def __init__(self, net):
            super().__init__(net)

            def bad(*a, **k):
                raise Raise('planted')
            self.model.net = bad           # raises inside X17's once(), i.e. inside X17Ref's try
    err = None
    with Patch((XR, 'X17Ref', BadRef)):
        try:
            quiet(XR.dry_run, d, 'shape', 2)
        except Raise as e:
            err = str(e)
    R = [json.loads(x) for x in open(f'{d}/records.jsonl')]
    parts = glob.glob(f'{d}/maps/*.part'); finals = glob.glob(f'{d}/maps/*.npz')
    check('D4 run(): a reference call that raises stops the run with the error; photo 0 has no line and no final map (only .part maps, removed at the next start)',
          err == 'planted' and not [r for r in R if 'id' in r] and not finals and len(parts) == 10, f'{len(parts)} .part, {len(finals)} final maps')
    (code, res), _ = quiet(XR.dry_run, d, 'shape', 2)
    check('D5 the restart after that error removes the .part maps and completes (G2 holds, 2 photos, no duplicate lines)',
          code == 0 and res['gates']['G2'][0] and len([x for x in open(f'{d}/records.jsonl') if '"kind": "x17ref"' in x]) == 8, f'exit {code}')
    shutil.rmtree(d)
    # hook: never registered twice by X17Ref; Net.low is a detached tensor; the reference's mask equals X23's mask on the same input
    hooks = len(fake.mask_head._forward_hooks)
    check('D6 one mask-head hook on the network after reference calls (X17Ref registers none)', hooks == 1, f'{hooks} hooks')


# ----------------------------------------------------------------------------------------------------------------- E: cross-GPU description

def test_E():
    """cross_gpu against X17's real stored records file (T36 and Lp rows of 40 photos): planted in-job rows; never a gate."""
    if not os.path.exists(X17_REC):
        check('E0 X17 stored records present', False, X17_REC); return
    X = [json.loads(x) for x in open(X17_REC)]; st = [r for r in X if r['setting'] in ('T36', 'Lp')]; ids = sorted({r['id'] for r in st})
    runs = [dict(run='start', gpu='NVIDIA RTX 4500 Ada Generation', device='cuda', torch='2.x', cuda='12.y')]
    mk = lambda dv, df=0., only=None: [dict(kind='x17ref', **{k: r[k] for k in ('id', 'setting', 'frame', 'cam', 'tokens', 'fed', 'hw', 'fov_true', 'n', 'n_truth', 'old', 'n_old')},
                                            new=r['new']+(dv if only in (None, r['id']) else 0), fov=r['fov']+(df if only in (None, r['id']) else 0)) for r in st]
    L, D = XA.cross_gpu(ids, mk(.0002, .0001), X, runs); t = '\n'.join(L)
    ok = (D['missing'] == 0 and D['lines'] == 160 and all(abs(D[q]['largest']-v) < 1e-9 and abs(D[q]['middle']-v) < 1e-9 for q, v in (('fov U', .0001), ('new U', .0002), ('new K', .0002)))
          and all(D[q]['photos_beyond'] == 0 and D[q]['photos'] == 40 for q in ('fov U', 'new U', 'new K')) and 'a description, not a gate' in t and 'RTX 4500 Ada' in t and 'torch 2.x' in t and 'CUDA 12.y' in t)
    check('E1 real X17 records (40 photos, 160 T36/Lp rows), planted in-job rows .0002 (new) / .0001 deg (fov) away: all matched, middle = largest = planted, 0 of 40 beyond; heading names description, GPU, torch, CUDA', ok, L[1].strip()[:110])
    one = ids[7]; L, D = XA.cross_gpu(ids, mk(.0007, .06, one), X, runs)
    check('E2 one photo .0007 / .06 deg away: 1 of 40 beyond in each quantity; largest = planted, middle 0', all(D[q]['photos_beyond'] == 1 for q in ('fov U', 'new U', 'new K')) and abs(D['new K']['largest']-.0007) < 1e-9 and D['new K']['middle'] == 0, L[2].strip()[:110])
    rows = mk(0.); rows[0]['new'] = float('nan'); L, D = XA.cross_gpu(ids, rows, X, runs)
    check('E3 a NaN in the in-job rows: shown (largest nan) and counted beyond', np.isnan(D['new ' + rows[0]['cam']]['largest']) and D['new ' + rows[0]['cam']]['photos_beyond'] == 1, L[2].strip()[:110])
    rows = mk(0.); rows[3]['tokens'] += 1; L, D = XA.cross_gpu(ids, rows, X, runs)
    check('E4 an in-job row with other tokens than X17\'s stored row: counted as missing, not compared', D['missing'] == 1, L[-1].strip())
    # never a gate: gates on a clean dry run give the same G with x17 None, equal, wildly off
    d, code, res, out = dry('E_dry', 3)
    path, R, ids3, by, REF, runs3 = recs(d)
    wild = [r | dict(new=r['new']+5, fov=r['fov']+30) for r in REF]
    Gs = [quiet(XA.gates, ids3, by, REF, s, expect=3, say=print, runs=runs3)[0] for s in (None, REF, wild)]
    same = all({k: v[0] for k, v in G.items()} == {k: v[0] for k, v in Gs[0].items()} for G in Gs) and all(v for v, _ in Gs[2].values())
    _, txt = quiet(XA.gates, ids3, by, REF, wild, expect=3, say=print, runs=runs3)
    check('E5 the cross-GPU description changes no gate (stored records absent, equal, 5 / 30 deg off: same gate results, all hold); printed after G6', same and txt.index('cross-GPU description') > txt.index('G6 '),
          [l for l in txt.splitlines() if 'photos beyond' in l][0].strip()[:110])
    # x23_run's exit code depends only on G (cross-GPU never enters): read the code
    src = open(XR.__file__).read()
    check('E6 x23_run.run exit code is all(G) (no cross-GPU term)', 'return 0 if all(g for g, _ in G.values()) else 4' in src)


# ----------------------------------------------------------------------------------------------------------------- F: ID and counts

def test_F():
    d, code, res, out = dry('F_dry', 3)
    path, R, ids, by, REF, runs = recs(d)
    idr = [r for r in R if r['arm'] == 'ID']
    check('F1 ID: no map, one input-only line per photo with id_equals_T, no infer / win / frame / gpu_s fields; 30 maps for 3 photos',
          not glob.glob(f'{d}/maps/*_ID.npz*') and len(idr) == 3 and all(r['input_only'] and r['id_equals_T'] and not ({'infer', 'win', 'frame', 'gpu_s'} & set(r)) for r in idr)
          and len(glob.glob(f'{d}/maps/*.npz')) == 30)
    E = XA.estimands(ids, by)
    check('F2 estimands hold no ID entry; WIN_ARMS and TGRID hold no ID', all('ID' not in E[q] for q in ('v', 'eU', 'eK', 'lnm', 'fov')) and 'ID' not in XA.WIN_ARMS and 'ID' not in XA.TGRID and 'ID' not in XR.TGRID)
    done = [json.loads(x) for x in open(path) if '"run": "DONE"' in x][-1]
    check('F3 DONE record: 36 passes for 3 photos, 12 per photo; log line says 10 arms + 2 X17 reference', done['passes'] == 36 and done['passes_per_photo'] == [12] and '36 passes for 3 photos: 12 per photo (10 arms + 2 X17 reference)' in out, str(done)[:120])
    # G3 judged on the input: plant a one-pixel change in ID's input -> G3 fails, G2 holds
    orig = XF.build

    def b(q, loader, donor=None):
        o = orig(q, loader, donor); o['ID']['rgb'] = o['ID']['rgb'].copy(); o['ID']['rgb'][0, 0, 0] ^= 1; return o
    with Patch((XF, 'build', b)):
        d2, code2, res2, _ = dry('F_id', 3)
    G = res2['gates']
    check('F4 ID\'s input planted one bit off: G3 fails (judged on the input), G2 holds', not G['G3'][0] and G['G2'][0], G['G3'][1])
    shutil.rmtree(d2)
    # --verify: a planted ID map counts as a map without a record (exit 5); without it exit 0
    c0, o0 = quiet(XR.main, 3, 'x', '--verify', d)
    shutil.copy(glob.glob(f'{d}/maps/00_T.npz')[0], f'{d}/maps/00_ID.npz'); c1, o1 = quiet(XR.main, 3, 'x', '--verify', d); os.remove(f'{d}/maps/00_ID.npz')
    check('F5 --verify: exit 0 on the run; exit 5 with a planted 00_ID.npz (a map of an input-only arm)', c0 == 0 and c1 == 5, f'{c0} / {c1}')
    # analysis CLI on the run
    c, o = quiet(XA.main, 5, 'x', path, '--expect', '3')
    check('F6 x23_analyze CLI on the dry-run records: runs, G2 holds, cross-GPU "not given", no "ID - T"', c == 0 and 'G2 holds' in o and 'not given' in o and 'ID - T' not in o)
    # complete(): a photo without its ID line or with 3 of 4 reference lines is not complete
    lines = [x for x in open(path)]; p2 = f'{WORK}/F_complete.jsonl'
    open(p2, 'w').writelines(x for x in lines if not ('"arm": "ID"' in x and f'"idx": 1,' in x))
    a = XR.complete(p2)
    open(p2, 'w').writelines(x for x in lines if not ('"kind": "x17ref"' in x and '"setting": "Lp"' in x and '"cam": "K"' in x and f'"idx": 2,' in x))
    b2 = XR.complete(p2); os.remove(p2)
    check('F7 complete(): a photo missing its ID line, or one reference line, is not complete', len(a) == 2 and ids[1] not in a and len(b2) == 2 and ids[2] not in b2, f'{len(a)} {len(b2)}')
    # plan constants
    check('F8 PASS_ARMS 10 (no ID), REF_SETTINGS (T36, Lp), 12 per photo, 480 for 40, default --hard-stop 240 in main', len(XR.PASS_ARMS) == 10 and 'ID' not in XR.PASS_ARMS
          and XR.REF_SETTINGS == ('T36', 'Lp') and XR.PASSES_PER_PHOTO*40 == 480 and "float(opt.get('--hard-stop', 240))" in open(XR.__file__).read())


# ----------------------------------------------------------------------------------------------------------------- G: hard stop, resume, verify

def test_G():
    """Deterministic GPU seconds: each arm pass counts 1 s, each reference pass 30 s. Hard stop 85 s: photo 0 = 10 + 60 = 70 s, photo 1's
    arms reach 80 s, its T36 starts (80 < 85) and reaches 110 s, so the run stops before 'X17 reference Lp' of photo 1. Then --verify,
    then a resume to the end, then --verify again."""
    class Net1(XR.Net):
        def __call__(self, *a, **k):
            o = super().__call__(*a, **k); self.seconds = 1.; return o

    class Ref30(XR.X17Ref):
        def __call__(self, *a, **k):
            o = super().__call__(*a, **k); self.seconds = 30.; return o
    with Patch((XR, 'Net', Net1), (XR, 'X17Ref', Ref30)):
        d, code, res, out = dry('G_stop', 3, hard_stop=85.)
    R = [json.loads(x) for x in open(f'{d}/records.jsonl')]; st = R[-1]; ids = sorted({r['id'] for r in R if 'id' in r})
    maps = sorted(os.path.basename(p) for p in glob.glob(f'{d}/maps/*'))
    check('G1 hard stop 85 s with 1 s per arm and 30 s per reference pass: stops before "X17 reference Lp" of photo 1 (exit 3); used 110 s, 90 of them reference (3 reference passes); 23 passes',
          code == 3 and st['run'] == 'STOPPED' and 'next pass X17 reference Lp; photo 1' in st['reason'] and st['pass_seconds'] == 110 and st['ref_pass_seconds'] == 90 and st['passes'] == 23,
          st.get('reason', '')[:150] + f" | pass_s {st.get('pass_seconds')} ref_s {st.get('ref_pass_seconds')} passes {st.get('passes')}")
    check('G2 only photo 0 written (11 arm lines + 4 reference lines); 10 final maps, all 00_*; no .part left', len(ids) == 1 and len([r for r in R if 'arm' in r]) == 11
          and len([r for r in R if r.get('kind') == 'x17ref']) == 4 and len(maps) == 10 and all(m.startswith('00_') and m.endswith('.npz') for m in maps), str(maps[:3]))
    c, o = quiet(XR.main, 3, 'x', '--verify', d)
    check('G3 --verify after the hard stop: exit 0, 10 maps read, no orphan, 0 records without a map', c == 0 and '10 stored maps' in o and '0 map files without a record' in o and '0 records of arms fed to the model without a map' in o, o.strip()[:160])
    d, code, res, out = dry('G_stop', 3, fresh=False)
    lines = [json.loads(x) for x in open(f'{d}/records.jsonl')]
    per = {}
    for r in lines:
        if 'id' in r:
            per.setdefault(r['id'], []).append(r.get('arm') or (r['setting'], r['cam']))
    starts = [r for r in lines if r.get('run') == 'start']; done = [r for r in lines if r.get('run') == 'DONE'][-1]
    check('G4 resume to the end: exit 0, each photo exactly 11 arm lines + 4 reference lines (no duplicates), G2 holds, 2 start records, DONE counts 24 passes for 2 photos',
          code == 0 and len(per) == 3 and all(len(v) == 15 and len(set(map(str, v))) == 15 for v in per.values()) and res['gates']['G2'][0] and len(starts) == 2 and starts[1]['done_before'] == 1
          and done['passes'] == 24 and done['photos'] == 2, f'exit {code}; {done}')
    c, o = quiet(XR.main, 3, 'x', '--verify', d)
    check('G5 --verify after the resume: exit 0, 30 maps', c == 0 and '30 stored maps' in o, o.strip()[:120])
    # the arms' own stop: hard stop 5 s -> stops before arm L... (1 s per arm: T 1, ..., stops when used > 5, i.e. before the 7th arm)
    with Patch((XR, 'Net', Net1), (XR, 'X17Ref', Ref30)):
        d, code, res, out = dry('G_stop2', 2, hard_stop=5.)
    st = [json.loads(x) for x in open(f'{d}/records.jsonl')][-1]
    check('G6 hard stop 5 s, 1 s per arm: stops at an arm of photo 0, nothing written, no map', code == 3 and 'next pass arm' in st['reason'] and not glob.glob(f'{d}/maps/*')
          and not [x for x in open(f'{d}/records.jsonl') if '"id"' in x], st['reason'][:120])
    shutil.rmtree(f'{WORK}/G_stop', ignore_errors=True); shutil.rmtree(f'{WORK}/G_stop2', ignore_errors=True)


# ----------------------------------------------------------------------------------------------------------------- H: G2 record-level edge cases

def test_H():
    d, code, res, out = dry('H_dry', 3)
    path, R, ids, by, REF, runs = recs(d)
    def run(ref=None, edit=None):
        try:
            return g2_of(d, 3, ref, None, edit)[0]['G2']
        except Exception as e:
            return (None, f'gates() raised {type(e).__name__}: {e}')
    cases = [
        ('X23\'s T fov U +.051 deg on one photo', None, lambda r: r['infer'].__setitem__('fov_U', r['infer']['fov_U']+.051) if r['arm'] == 'T' and r['idx'] == 1 else None, False),
        ('X23\'s T fov U +.049 deg on every photo', None, lambda r: r['infer'].__setitem__('fov_U', r['infer']['fov_U']+.049) if r['arm'] == 'T' else None, True),
        ('X23\'s L new U NaN on one photo', None, lambda r: r['frame'].__setitem__('e_U', float('nan')) if r['arm'] == 'L' and r['idx'] == 0 else None, False),
        ('reference Lp U fov NaN on one photo', [x | (dict(fov=float('nan')) if x['idx'] == 2 and x['setting'] == 'Lp' and x['cam'] == 'U' else {}) for x in REF], None, False),
        ('reference Lp tokens -1 on one photo (U and K)', [x | (dict(tokens=x['tokens']-1) if x['idx'] == 0 and x['setting'] == 'Lp' else {}) for x in REF], None, False),
        ('reference T36 fed of another size on one photo', [x | (dict(fed=[x['fed'][0]-1, x['fed'][1]]) if x['idx'] == 1 and x['setting'] == 'T36' else {}) for x in REF], None, False),
        ('reference T36 K fov off by 3 deg (K fov is infer\'s input, not compared)', [x | (dict(fov=x['fov']+3) if x['setting'] == 'T36' and x['cam'] == 'K' else {}) for x in REF], None, True),
        ('reference lines duplicated (a resumed run writing a photo twice)', REF + REF, None, True),
        ('reference lines of every photo for T36 only (Lp lines all missing)', [x for x in REF if x['setting'] == 'T36'], None, False),
        ('X23\'s L line missing on one photo', None, lambda r: r.__setitem__('arm', 'L_gone') if r['arm'] == 'L' and r['idx'] == 0 else None, False),
    ]
    for name, ref, edit, want in cases:
        g = run(ref, edit)
        check(f'H G2 record-level: {name}: {"holds" if want else "fails (or gates() raises: no verdict)"}', g[0] == want or (not want and g[0] is None), g[1][-160:])
    try:
        g, _ = quiet(XA.gates, [], {}, REF, None, expect=0, say=print); t = (g['G2'][0], g['G2'][1][-80:])
    except Exception as e:
        t = (None, f'gates() raised {type(e).__name__}: {e}')
    check('H G2 with no photos at all: fails (or gates() raises)', not t[0], t[1])


def main(argc: int, *argv: str) -> int:
    want = argv[1:] or list('ABCDEFGH')
    for k in want:
        print(f'\n--- {k}', flush=True); globals()[f'test_{k}']()
    bad = [n for n, ok in RES if not ok]
    print(f'\n{len(RES)-len(bad)} of {len(RES)} review checks pass' + (f'; failing: {bad}' if bad else ''), flush=True)
    return 0 if not bad else 1


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
