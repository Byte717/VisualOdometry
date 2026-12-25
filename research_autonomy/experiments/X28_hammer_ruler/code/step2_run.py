"""X28 step 2 runner (amendment): C4 copy check, 2a (poses against PnP) and 2b (L515 D-ToF against the benchmark's truth), and the final mark.
Rules: RULES.md section 3 and RULES_STEP2.md.
usage: X28_COMMIT=<commit> python step2_run.py <vo> <release folder> <list.json> <out folder> <part: c4 | 2a | 2b | mark> [processes=4]
Every record is written as it arrives; an item that fails is recorded with its reason, never dropped. Nothing runs without X28_COMMIT."""
import hashlib
import json
import os
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import step2_pnp as P2  # noqa: E402
import step2_readers as SR  # noqa: E402

CARRY = ['scene5', 'scene10']
C_J = dict(scene2=.030, scene3=.280, scene4=.054, scene5=.423, scene8=.132, scene9=.111, scene10=.406)     # step 1, step1.out.txt (K, median over the five models)
TWO_B = ['scene2', 'scene5', 'scene10']; TABLE_BG = (180, 200, 220)                                         # fetched scenes; instance codes: table, wall, chair (issue 8)
UNITS = {f'x{k:g}': np.log(k) for k in (4, 10, 1000)} | {f'x1/{k:g}': -np.log(k) for k in (4, 10, 1000)}
G = {}


def sha(p):
    with open(p, 'rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


def init(vo, rel, ids, invert=None):
    import types
    sys.path[:0] = [f'{vo}/code/third_party/moge_pinned', f'{vo}/code/third_party/utils3d_moge_pinned', f'{vo}/code/ra']
    p = types.ModuleType('pipeline'); p.Sequential = p.Parallel = lambda *a, **k: None; p.Buffer = lambda *a, **k: None; sys.modules['pipeline'] = p
    from moge.test.dataloader import EvalDataLoaderPipeline
    import depth_guard
    L = EvalDataLoaderPipeline(f'{vo}/data/moge_eval/HAMMER', 1664, 832); L.filenames = list(ids); G.update(L=L, guard=depth_guard, index={i: k for k, i in enumerate(ids)}, rel=rel, invert=invert)


class Safe:
    """An item that fails is recorded with its reason, never dropped (picklable for worker processes)."""
    def __init__(self, fn): self.fn = fn

    def __call__(self, i):
        try: return self.fn(i)
        except Exception as e: return dict(id=str(i), why=f'{type(e).__name__}: {e}', trace=traceback.format_exc()[-400:])


def copy_truth(i):
    """The benchmark copy's truth of frame i, exactly as X22 and step 1 read it."""
    q = G['L']._load_instance(G['index'][i]); assert q['filename'] == i; h, w = q['image'].shape[:2]
    d = np.where(q['depth_mask'] & np.isfinite(q['depth']), q['depth'], 0).astype(np.float64); d = G['guard'].require_saved(d, (h, w), 'truth', f'HAMMER {i}')
    K = q['intrinsics'].astype(np.float64).copy(); K[0] *= w; K[1] *= h; return d, K


def c4_one(i):
    rec, f = i.split('/'); d, K = copy_truth(i); m = SR.png16(f'{G["rel"]}/{rec}/l515_rgb/_gt/{f}.png')
    if m.shape != d.shape: return dict(id=i, why=f'shape {m.shape} against {d.shape}')
    r = SR.c4_frame(d, m, SR.cos_map(K, d.shape))
    if r is None: return dict(id=i, why='too few pixels')
    out = dict(id=i) | r; out['plant95'] = SR.c4_frame(d, m*.95)['med']-r['med']                         # mechanics: x .95 moves the statistic by ln .95
    for lab, (dy, dx) in (('up', (-1, 0)), ('down', (1, 0)), ('left', (0, -1)), ('right', (0, 1))): out[f'shift_{lab}'] = SR.c4_frame(d, np.roll(m, (dy, dx), (0, 1)))['med']
    return out


def c4_neighbour(pair):
    """Negative control: the copy of frame a against the makers' truth of the next benchmark frame b of the same recording."""
    a, b = pair; d, _ = copy_truth(a); rec, f = b.split('/'); m = SR.png16(f'{G["rel"]}/{rec}/l515_rgb/_gt/{f}.png'); r = SR.c4_frame(d, m)
    return dict(id=a, b=b) | (r or dict(why='too few pixels'))


def c4_summary(R, ids, NB_rows=()):
    """RULES_STEP2 4. Order: frames and mechanics; unit difference; MISMATCH (scale or structured); SAME METRES (overall and every scene); else UNCLEAR."""
    out = []; ok = [r for r in R if 'med' in r]; sc = sorted({i.split('_')[0] for i in ids}, key=lambda s: int(s[5:]))
    out.append(f'C4 frames compared {len(ok)} of {len(ids)}; not compared: ' + json.dumps(sorted({r["why"] for r in R if "why" in r})[:5]))
    meds = np.array([r['med'] for r in ok]); per = {}; sh = {}
    for s in sc:
        Rs = [r for r in ok if r['id'].startswith(s+'_')]; v = np.array([r['med'] for r in Rs]); per[s] = float(np.median(v)) if len(v) else np.nan; sh[s] = float(np.mean(np.abs(v) <= .01)) if len(v) else 0.
        rs = [r['ray_slope'] for r in Rs if r.get('ray_slope') is not None]
        out.append(f'  {s}: {len(v)} frames; median ln(makers / copy) {per[s]:+.5f}; frames within .01: {sh[s]:.3f}; median spread p95-p5 {np.median([r["p95"]-r["p5"] for r in Rs]) if Rs else np.nan:.4f}; '
                   f'median share of pixels within .005 {np.median([r["within"] for r in Rs]) if Rs else np.nan:.3f}; median slope on ln(1/cos) {np.median(rs) if rs else np.nan:+.3f}')
    allm = float(np.median(meds)) if len(meds) else np.nan; share = float(np.mean(np.abs(meds) <= .01)) if len(meds) else 0.; spread = float(np.median([r['p95']-r['p5'] for r in ok])) if ok else np.nan
    mech = [r['plant95'] for r in ok]; mok = bool(mech) and all(abs(x-np.log(.95)) < 1e-6 for x in mech)
    shifts = {k: float(np.median([r[f'shift_{k}'] for r in ok])) for k in ('up', 'down', 'left', 'right')} if ok else {}
    out.append(f'C4 over all frames: median {allm:+.5f}; frames within .01: {share:.3f}; median spread {spread:.4f}; mechanics x .95: {"holds" if mok else "FAILS"} ({len(mech)} frames); makers shifted 1 px: ' + ', '.join(f'{k} {v:+.4f}' for k, v in shifts.items()))
    nb = [r['within'] for r in NB_rows if 'within' in r]
    if nb: out.append(f'negative control, copy against the next frame\'s makers truth: {len(nb)} pairs, median share of pixels within .005 {np.median(nb):.3f} (against {np.median([r["within"] for r in ok]):.3f} on the matched frames)')
    unit = [k for k, v in UNITS.items() if np.isfinite(allm) and abs(allm-v) <= .01]; big = {s: x for s, x in per.items() if np.isfinite(x) and abs(x) >= .02}
    if len(ok) < .9*len(ids) or not mok: mk = 'UNCLEAR (frames missing or mechanics failed)'
    elif unit: mk = f'UNIT DIFFERENCE ({unit[0]})'
    elif big or abs(allm) >= .02: mk = ('MISMATCH (scale: ' if spread <= .02 else 'MISMATCH (structured, not a scale: ') + ', '.join(f'{s} {x:+.3f}' for s, x in big.items()) + f'; all {allm:+.3f})'
    elif abs(allm) <= .005 and share >= .95 and all(abs(per[s]) <= .005 and sh[s] >= .95 for s in sc if np.isfinite(per[s])): mk = 'SAME METRES'
    else: mk = 'UNCLEAR'
    out.append(f'C4 MARK: {mk}'); return out, mk


def rot_one(job):
    """PnP rotation of an X16 usable pair (scale-free), for the convention rule; step2_pnp's matches and EPnP, as in 2a."""
    import cv2
    a, b = job; m = P2.matches(a, b)
    if m is None: return None
    pa, pb, z, Ka, Kb, _, _ = m; P = P2.lift(pa, z, Ka); cv2.setRNGSeed(7)
    ok, r, t, inl = cv2.solvePnPRansac(P, pb, Kb, None, iterationsCount=300, reprojectionError=4., confidence=.999, flags=cv2.SOLVEPNP_EPNP)
    if not ok or inl is None or len(inl) < P2.MIN_PTS: return None
    r, t = cv2.solvePnPRefineLM(P[inl[:, 0]], pb[inl[:, 0]], Kb, None, r, t); return (a, b, cv2.Rodrigues(r)[0].tolist())


def init2a(vo, rel, conv, unit, axes):
    P2.init(vo, SR.Poses(rel, conv, unit, axes) if conv else None)


def tb_one(i):
    """2b, one frame: median of ln(copy truth / D-ToF in the RGB view) over table, wall and chair pixels (mask eroded by 6 px); and the same-view description."""
    from scipy import ndimage
    rec, f = i.split('/'); d, K = copy_truth(i); s = SR.tof_in_rgb(G['rel'], i, K, d.shape, G['invert']); inst = SR.instance(f'{G["rel"]}/{rec}/l515_rgb/_instance/{f}.png')
    assert inst.shape == d.shape, ('instance map shape', inst.shape, d.shape)
    codes, cnt = np.unique(inst, return_counts=True); bg = ndimage.binary_erosion(np.isin(inst, TABLE_BG), iterations=6); k = bg & (d > 0) & (s > 0)
    out = dict(id=i, codes={int(c): int(n) for c, n in zip(codes, cnt)}, n=int(k.sum()))
    if k.sum() >= 1000: out['ln'] = float(np.median(np.log(d[k]/s[k])))
    gd = SR.png16(f'{G["rel"]}/{rec}/l515_depth/_gt/{f}.png'); sd = SR.png16(f'{G["rel"]}/{rec}/l515_depth/depth/{f}.png'); kk = (gd > 0) & (sd > 0)
    if kk.sum() >= 1000: out['same_view'] = float(np.median(np.log(gd[kk]/sd[kk])))
    return out


def guards(vo):
    """RULES 3.1: X16's pairs and code pinned; the manifest of the HAMMER files read."""
    pf, lens = f'{vo}/results/x16/hammer.jsonl', f'{vo}/code/x16/hammer_lens.py'
    assert sha(pf) == P2.X16_SHA, 'X16 pairs changed'; assert sha(lens) == P2.LENS_SHA, 'X16 code changed'
    X = [json.loads(l) for l in open(pf)]; ph = sorted({i for r in X for i in (r['a'], r['b'])})
    man = hashlib.sha256(''.join(f'{i} {sha(f"{vo}/data/moge_eval/HAMMER/{i}/depth.png")} {sha(f"{vo}/data/moge_eval/HAMMER/{i}/image.jpg")} {sha(f"{vo}/data/moge_eval/HAMMER/{i}/meta.json")}\n' for i in ph).encode()).hexdigest()
    print(f'sha256 of the manifest of {len(ph)} HAMMER photos: {man}', flush=True); return X


def stream(ex, fn, items, path):
    R = []
    with open(path, 'w') as f:
        for r in ex.map(fn, items, chunksize=2):
            if r is None: continue
            R.append(r); f.write(json.dumps(r)+'\n'); f.flush()
    return R


def words_file(out, name, d): json.dump(d, open(f'{out}/{name}', 'w'))


def main(argc: int, *argv: str) -> int:
    vo, rel, lpath, out, part = argv[1:6]; nproc = int(argv[6]) if argc > 6 else 4
    commit = os.environ.get('X28_COMMIT'); assert commit, 'give X28_COMMIT (the committed amendment)'; os.makedirs(out, exist_ok=True); here = os.path.dirname(os.path.abspath(__file__))
    print('X28 step2_run', part, '; commit given:', commit, flush=True)
    for p in (os.path.abspath(__file__), f'{here}/step2_readers.py', f'{here}/step2_pnp.py', lpath): print('sha256', sha(p), p, flush=True)
    ids = [i for i, _ in json.load(open(lpath))['HAMMER']]
    if part == 'c4':
        nxt = [(a, b) for a, b in zip(ids, ids[1:]) if a.split('/')[0] == b.split('/')[0]][::10]
        with ProcessPoolExecutor(nproc, initializer=init, initargs=(vo, rel, ids)) as ex:
            R = stream(ex, C4S, ids, f'{out}/step2_c4.jsonl'); NB = stream(ex, C4N, nxt, f'{out}/step2_c4_neighbour.jsonl')
        lines, mk = c4_summary(R, ids, NB); [print(x, flush=True) for x in lines]
    elif part == '2a':
        X = guards(vo); J = P2.jobs_of(X, 'run'); Jc = [(a, b, 'control', 0., 'main') for a, b, _, _, run in J if run == 'main']
        with ProcessPoolExecutor(nproc, initializer=init2a, initargs=(vo, rel, None, 1., 'cv')) as ex: Rc = stream(ex, P2.one, Jc, f'{out}/step2_2a_control.jsonl')   # no pose is read here
        cl, fb_ok = P2.control_summary(Rc, len(Jc)); [print(x, flush=True) for x in cl]
        if not fb_ok: print('STEP 2a WORDS: VOID (forward-backward check failed; no pose was read)'); words_file(out, 'step2_2a_words.json', dict(fb_ok=False)); return 0
        U = [(a, b) for a, b, _, _, run in J if run == 'main']
        with ProcessPoolExecutor(nproc, initializer=init2a, initargs=(vo, rel, None, 1., 'cv')) as ex: rot = [x for x in ex.map(rot_one, U, chunksize=2) if x]
        try: cv, share = SR.decide_convention(U, rel, {(a, b): np.array(R) for a, b, R in rot})
        except ValueError as e: cv, share = None, str(e)
        print(f'pose convention: {cv}; agreement within 1 degree {share} ({len(rot)} pairs)', flush=True)
        if cv is None: print('STEP 2a WORDS: CANNOT SAY (reader: convention)'); words_file(out, 'step2_2a_words.json', dict(fb_ok=True, words=None)); return 0
        P = SR.Poses(rel, cv[0], 1., cv[1]); unit, med = SR.decide_unit([P.robot_centre_distance(a, b) for a, b in U]); print(f'pose unit: median step {med:.5g} file units -> {unit} m per unit', flush=True)
        if unit is None: print('STEP 2a WORDS: CANNOT SAY (reader: unit)'); words_file(out, 'step2_2a_words.json', dict(fb_ok=True, words=None)); return 0
        with ProcessPoolExecutor(nproc, initializer=init2a, initargs=(vo, rel, cv[0], unit, cv[1])) as ex: R = stream(ex, P2.one, J, f'{out}/step2_2a.jsonl')
        lines, words = P2.run_summary(R, CARRY, C_J, True, n_usable=len(Jc)); [print(x, flush=True) for x in lines]
        words_file(out, 'step2_2a_words.json', dict(fb_ok=True, words=words, convention=cv, unit=unit)); print('STEP 2a WORDS: ' + json.dumps(words), flush=True)
    elif part == '2b':
        three = [i for i in ids if i.split('_')[0] in TWO_B]; init(vo, rel, ids); firsts = [next(i for i in three if i.startswith(s+'_')) for s in TWO_B]; inv = []
        for i in firsts:
            d, K = copy_truth(i); a, r0, r1 = SR.extrinsic_direction(rel, i, K, d.shape); inv.append((a, min(r0, r1))); print(f'extrinsic direction {i}: as given {r0:.5f}, inverted {r1:.5f}', flush=True)
            rec, f = i.split('/'); gd, sd = SR.png16(f'{rel}/{rec}/l515_depth/_gt/{f}.png'), SR.png16(f'{rel}/{rec}/l515_depth/depth/{f}.png'); kk = (gd > 0) & (sd > 0); u = float(np.median(np.log(gd[kk]/sd[kk])))
            print(f'sensor unit gate {i}: median ln(depth-view truth / D-ToF) {u:+.3f} (must be within +-ln 2)', flush=True)
            if abs(u) >= np.log(2): print('STEP 2b WORD (D-ToF): CANNOT SAY (sensor unit)'); words_file(out, 'step2_2b_word.json', dict(word='CANNOT SAY (sensor unit)')); return 0
        if len({a for a, _ in inv}) != 1 or max(r for _, r in inv) > .005:
            print('STEP 2b WORD (D-ToF): CANNOT SAY (registration)'); words_file(out, 'step2_2b_word.json', dict(word='CANNOT SAY (registration)')); return 0
        with ProcessPoolExecutor(nproc, initializer=init, initargs=(vo, rel, ids, inv[0][0])) as ex: R = stream(ex, TBS, three, f'{out}/step2_2b.jsonl')
        allc = {}
        for r in R:
            for c, n in r.get('codes', {}).items(): allc[int(c)] = allc.get(int(c), 0)+n
        print(f'instance codes seen (pixels): {dict(sorted(allc.items()))}; failed frames: {sum("why" in r for r in R)}', flush=True)
        if not ({180, 200} & set(allc)): print('STEP 2b WORD (D-ToF): CANNOT SAY (masks)'); words_file(out, 'step2_2b_word.json', dict(word='CANNOT SAY (masks)')); return 0
        lns = {s: [r['ln'] for r in R if r['id'].startswith(s+'_') and 'ln' in r] for s in TWO_B}
        w, med, se = P2.scene_marks(lns, lns, CARRY, True, two_scene=True, fetched=TWO_B, block=5)
        print('2b D-ToF: ' + ', '.join(f'{s} {med[s]:+.4f} ({len(lns[s])} frames; SE {se[s]:.4f})' if s in med else f'{s} not read ({len(lns[s])} frames)' for s in TWO_B), flush=True)
        sv = {s: [r['same_view'] for r in R if r['id'].startswith(s+'_') and 'same_view' in r] for s in TWO_B}
        print('description, same view (makers\' depth-view truth / D-ToF): ' + ', '.join(f'{s} {np.median(v):+.4f} ({len(v)})' for s, v in sv.items() if v), flush=True)
        words_file(out, 'step2_2b_word.json', dict(word=w)); print(f'STEP 2b WORD (D-ToF; not shown independent, a description): {w}', flush=True)
    elif part == 'mark':
        a = json.load(open(f'{out}/step2_2a_words.json')); b = json.load(open(f'{out}/step2_2b_word.json')) if os.path.exists(f'{out}/step2_2b_word.json') else {}
        shares = os.environ.get('X28_SHARES_SCALE', 'yes') != 'no'                                         # RULES_STEP2 2: yes unless C8 is answered "kinematics, not refined"
        w2a = a.get('words') or ({'global': 'VOID (forward-backward check failed)', 'table': 'VOID (forward-backward check failed)'} if not a.get('fb_ok') else {'global': 'CANNOT SAY (reader)', 'table': 'CANNOT SAY (reader)'})
        mk = P2.step2_mark(w2a, {}, bool(a.get('fb_ok')), shares)                                          # 2b is not shown independent: not in the mark
        print(f'2a words {w2a}; forward-backward {a.get("fb_ok")}; poses may share the truth scale: {shares}; 2b (description only): {b.get("word")}', flush=True); print(f'STEP 2 MARK: {mk}', flush=True)
    return 0


C4S, C4N, TBS = Safe(c4_one), Safe(c4_neighbour), Safe(tb_one)


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
