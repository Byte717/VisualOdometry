"""X28 step 2a: the scale of HAMMER's truth from pairs of photos, against camera motion in metres. Rules: experiments/X28_hammer_ruler/RULES.md, section 3. CPU, no depth model.
Runs ONLY if step 0 reads CANNOT SAY (or the lead lets it run, RULES 1) and the team lead approved the pose download in writing. The reader of the makers' pose files
(robot_centre_distance) is added by a reviewed, committed amendment after the files are known; until then only the pose-free controls can run.
Matches, depth check and camera exactly as code/x16/hammer_lens.py (imported from <vo>/code/x16), at the file focal.
usage: X28_COMMIT=<commit> python step2_pnp.py <vo folder> control <out.jsonl> [processes=8]                  pose-free: forward-backward control and mechanics plant
       X28_COMMIT=<commit> python step2_pnp.py <vo folder> run <pose folder> <out.jsonl> [processes=8]      (after the amendment)"""
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

X16_SHA = 'e0662e65e99d447ee018cbeca7218b8a93c5842c576135329c3fe19340b7d0d5'
LENS_SHA = '9d5b55dc57c81266438cf028291ad133d0f013540ff9a95f990bfea867e59db3'                   # code/x16/hammer_lens.py, pinned
PLANE_IN, OFF, MIN_PTS, LN90 = .01, .02, 12, float(np.log(.9))
G = {}


def sha(p):
    with open(p, 'rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


def init(vo, poses):
    sys.path[:0] = [f'{vo}/code/x16']; import hammer_lens as H
    H.init(f'{vo}/data/moge_eval/HAMMER', f'{vo}/code'); G['H'] = H; G['poses'] = poses


def depth_ok(d, p):
    """X16's depth check at pixels p: inside the photo, all 3x3 neighbours valid and within 2%. Returns the mask and the depth there."""
    u, v = np.round(p).astype(int).T; h, w = d.shape; k = (u > 1) & (v > 1) & (u < w-2) & (v < h-2); z = np.zeros(len(p)); ok = np.zeros(len(p), bool)
    N = np.stack([d[v[k]+y, u[k]+x] for y in (-1, 0, 1) for x in (-1, 0, 1)]); kk = (N.min(0) > 0) & (N.max(0) < 1.02*np.maximum(N.min(0), 1e-9))
    idx = np.flatnonzero(k)[kk]; ok[idx] = True; z[idx] = d[v[idx], u[idx]]; return ok, z


def matches(a, b):
    """X16's matches of a pair (SIFT 6000, ratio .75 both ways, MAGSAC 2 px, 3x3 depth of A within 2%), at the file focal. Also B's depth at B's pixels (for the backward solve)."""
    import cv2
    H = G['H']; cv2.setNumThreads(1); (ga, da, Ka), (gb, db, Kb) = H.load(a), H.load(b); S = cv2.SIFT_create(6000); (ka, xa), (kb, xb) = S.detectAndCompute(ga, None), S.detectAndCompute(gb, None)
    if xa is None or xb is None or min(len(xa), len(xb)) < 60: return None
    M = cv2.BFMatcher(); one = {m.queryIdx: m.trainIdx for m, n in M.knnMatch(xa, xb, 2) if m.distance < .75*n.distance}; two = {m.queryIdx: m.trainIdx for m, n in M.knnMatch(xb, xa, 2) if m.distance < .75*n.distance}
    q = [(i, j) for i, j in one.items() if two.get(j) == i]
    if len(q) < 60: return None
    pa, pb = np.array([ka[i].pt for i, _ in q]), np.array([kb[j].pt for _, j in q])
    try: _, m = cv2.findFundamentalMat(pa, pb, cv2.USAC_MAGSAC, 2., .999, 5000)
    except cv2.error: m = None
    if m is None: return None
    m = m.ravel() > 0; pa, pb = pa[m], pb[m]; ok, z = depth_ok(da, pa); pa, pb, z = pa[ok], pb[ok], z[ok]
    if len(z) < 60: return None
    okb, zb = depth_ok(db, pb); return pa, pb, z, Ka, Kb, okb, zb


def lift(p, z, K): return np.c_[(p-K[:2, 2])/K[[0, 1], [0, 1]]*z[:, None], z]


def pnp_dist(P, p2, K):
    """Distance between the two camera centres in the units of P (EPnP RANSAC 4 px, 300 iterations, seed 7, then LM, as X16). None if it fails."""
    import cv2
    if len(P) < MIN_PTS: return None
    cv2.setRNGSeed(7); ok, r, t, inl = cv2.solvePnPRansac(P, p2, K, None, iterationsCount=300, reprojectionError=4., confidence=.999, flags=cv2.SOLVEPNP_EPNP)
    if not ok or inl is None or len(inl) < MIN_PTS: return None
    r, t = cv2.solvePnPRefineLM(P[inl[:, 0]], p2[inl[:, 0]], K, None, r, t); return float(np.linalg.norm(t))       # |c_B - c_A| = |t| for x_B = R x_A + t


def plane(P):
    """Dominant plane of A's lifted matches: RANSAC, 1,000 triples, seed 7; inliers within 1 cm. Returns distances, the unit normal (pointing to the camera) and the plane's distance from the camera."""
    rng = np.random.default_rng(7); best, bd, bn, bo = -1, None, None, None
    for _ in range(1000):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]; n = np.cross(b-a, c-a); s = np.linalg.norm(n)
        if s < 1e-12: continue
        n = n/s; d = np.abs((P-a) @ n); k = int((d <= PLANE_IN).sum())
        if k > best: best, bd, bn, bo = k, d, (n if n @ a < 0 else -n), abs(n @ a)
    return bd, bn, bo


def one(job):
    """job: (a, b, mode, eps, run). run: 'main' (X16's usable pairs, file focal), 'focal' (the same pairs at the scene's median X16 focal), 'desc' (X16 pairs not usable for focal)."""
    a, b, mode, eps, run = job; r = dict(a=a, b=b, eps=eps, run=run)
    m = matches(a, b)
    if m is None: return r | dict(why='few matches')
    pa, pb, z, Ka, Kb, okb, zb = m
    if eps:                                                                                  # the description at another focal length: both cameras scaled alike
        Ka, Kb = Ka.copy(), Kb.copy(); Ka[[0, 1], [0, 1]] *= np.exp(eps); Kb[[0, 1], [0, 1]] *= np.exp(eps)
    P = lift(pa, z, Ka); d, nrm, dist = plane(P); sub = dict(all=np.ones(len(P), bool), table=d <= PLANE_IN, off=d > OFF)
    r |= dict(n={k: int(v.sum()) for k, v in sub.items()}, plane_share=float(sub['table'].mean()), normal=nrm.tolist(), plane_dist=float(dist), angle_to_axis=float(np.degrees(np.arccos(abs(nrm[2])))))
    base = {k: pnp_dist(P[v], pb[v], Kb) for k, v in sub.items()}; r['dist_gt'] = base
    PB = lift(pb, np.where(okb, zb, 1.), Kb)                                                    # B's truth at B's pixels (its own 3x3 check), solving for A: forward-backward
    back = {k: pnp_dist(PB[v & okb], pa[v & okb], Ka) for k, v in sub.items()}; r['dist_back'] = back
    r['fb'] = {k: (float(np.log(base[k]/back[k])) if base[k] and back[k] else None) for k in sub}
    if mode == 'control':
        al = pnp_dist(lift(pa, z*.9, Ka), pb, Kb); r['fb_planted'] = float(np.log(al/back['all'])) if al and back['all'] else None
        r['mech_all'] = float(np.log(al/base['all'])) if al and base['all'] else None          # mechanics: cannot fail for correct code
        zt = np.where(sub['table'], z*.9, z); tb = pnp_dist(lift(pa, zt, Ka)[sub['table']], pb[sub['table']], Kb); tg = pnp_dist(lift(pa, zt, Ka), pb, Kb)
        r['mech_table'] = float(np.log(tb/base['table'])) if tb and base['table'] else None
        r['table_plant_seen_globally'] = float(np.log(tg/base['all'])) if tg and base['all'] else None
    else:
        Pz = G['poses']; tr = Pz.robot_centre_distance(a, b); r['t_robot'] = tr
        r['ln_s'] = {k: (float(np.log(v/tr)) if v and tr and tr >= .02 else None) for k, v in base.items()}
        Rw = Pz.camera_rotation(a) if hasattr(Pz, 'camera_rotation') else None                   # camera-to-world rotation of A, if the release gives it
        if Rw is not None: r['normal_world'] = (np.asarray(Rw) @ nrm).tolist()
    return r


def scene_of(i): return i.split('_')[0]


def robust_se(v, block=1):
    """Standard error of a median from values v: 1.2533 x 1.4826 x MAD / sqrt(n / block) (RULES 3.3; block 5 for 2b's frames, 3.2)."""
    v = np.asarray([x for x in v if x is not None], float); return 1.2533*1.4826*np.median(np.abs(v-np.median(v)))/np.sqrt(len(v)/block) if len(v) > 1 else np.inf


def control_summary(R, n_usable):
    """RULES 3.4: the forward-backward consistency check (it can fail through noise or asymmetry), the mechanics plants with the brief's 80% line, a description."""
    out = []; M = [r for r in R if r.get('run') == 'main']; sc = sorted({scene_of(r['a']) for r in M}, key=lambda s: int(s[5:])); good = 0
    out.append(f'pairs: {n_usable} usable X16 pairs; with matches {sum("why" not in r for r in M)}; forward-backward value (all matches) {sum((r.get("fb") or {}).get("all") is not None for r in M)}')
    for s in sc:
        fb = [r['fb']['all'] for r in M if scene_of(r['a']) == s and r.get('fb') and r['fb'].get('all') is not None]; fp = [r['fb_planted'] for r in M if scene_of(r['a']) == s and r.get('fb_planted') is not None]
        ok = len(fb) >= 5 and abs(np.median(fb)) <= .02; good += ok
        out.append(f'  {s}: forward-backward ln(|t_AB|/|t_BA|) {len(fb)} pairs, median {np.median(fb) if fb else np.nan:+.4f}, robust standard error of a median {robust_se(fb):.4f}; planted A x .90: median {np.median(fp) if fp else np.nan:+.4f} (= forward-backward + ln .9 by construction) ' + ('consistent' if ok else 'NOT consistent'))
    fb_ok = good >= 5
    out.append(f'forward-backward consistency check (median within +-.02 with at least 5 pairs): {good} of {len(sc)} scenes: ' + ('passes' if fb_ok else 'FAILS: the 2a readings are void'))
    for key, lab in (('mech_all', 'all pixels x .90 on all matches'), ('mech_table', 'table pixels x .90 on the table subset')):
        v = np.array([np.nan if r.get(key) is None else r[key] for r in M]); hit = np.abs(v-LN90) <= .02
        out.append(f'mechanics, {lab}: {int(hit.sum())} of {n_usable} usable pairs within -.105 +- .02 ({100*hit.sum()/max(n_usable, 1):.0f}%; brief\'s 80% line: ' + ('met' if hit.sum() >= .8*n_usable else 'NOT met') + f'); without a value {int(np.isnan(v).sum())}')
    v = np.array([r['table_plant_seen_globally'] for r in M if r.get('table_plant_seen_globally') is not None])
    out.append(f'description: a table-only x .90 read on all matches: median {np.median(v) if len(v) else np.nan:+.4f}, share within -.105 +- .02 {np.mean(np.abs(v-LN90) <= .02) if len(v) else np.nan:.2f} ({len(v)} pairs)')
    return out, fb_ok


def scene_marks(lns, fbs, carry, use_per_scene=True, two_scene=False, min_pairs=20, min_scenes=4, fetched=None, block=1):
    """RULES 3.3. lns, fbs: {scene: [values of the pairs (or frames) in this reading]}; fbs gives each scene's precision (robust SE of the median).
    A scene is read with at least min_pairs values. two_scene: a run on the fetched scenes only (C5, or 2b's three scenes): no 4-scene floor; AGREE becomes 'AGREE (fetched scenes only)'."""
    assert len(carry) == 2 and (not two_scene or (fetched and set(carry) <= set(fetched)))
    read = {s: v for s, v in lns.items() if len(v) >= min_pairs}
    if not two_scene and len(read) < min_scenes: return f'CANNOT SAY (floor: {len(read)} scenes with at least {min_pairs} values)', {}, {}
    med = {s: float(np.median(v)) for s, v in read.items()}; se = {s: robust_se(fbs.get(s, []), block) for s in read}
    ag = {s: v for s, v in med.items() if se[s] <= .015}; tn = {s: v for s, v in med.items() if se[s] <= .03}
    carry_ag = all(s in ag and abs(ag[s]) <= .03 for s in carry); near_ps = use_per_scene and all(s in tn and tn[s] <= -.08 for s in carry)
    if two_scene:
        word = 'AGREE (fetched scenes only)' if carry_ag and all(s in ag and abs(ag[s]) <= .03 for s in fetched) else 'TOO NEAR (per-scene)' if near_ps else 'CANNOT SAY'      # every fetched scene must be read
    else:
        agree = sum(abs(v) <= .03 for v in ag.values()) >= 5 and carry_ag; near = sum(v <= -.08 for v in tn.values()) >= 4
        word = 'AGREE' if agree else 'TOO NEAR' if near else 'TOO NEAR (per-scene)' if near_ps else 'CANNOT SAY'
    if word == 'CANNOT SAY' and sum(v >= .08 for v in tn.values()) >= (2 if two_scene else 4): word = 'CANNOT SAY (description: TOO FAR, median >= +.08)'
    return word, med, se


def step2_mark(w2a, w2b, fb_ok, shares_scale):
    """RULES 3.3. w2a: {'global': word, 'table': word}; w2b: {sensor: word}; fb_ok: the forward-backward check; shares_scale: the poses may share the truth's scale (3.1)."""
    a = {k: (v if fb_ok else 'VOID (forward-backward check failed)') for k, v in w2a.items()}
    if shares_scale: a = {k: ('CANNOT SAY (poses may share the truth scale)' if v.startswith('AGREE') else v) for k, v in a.items()}
    near_a = [k for k, v in a.items() if v.startswith('TOO NEAR')]; near_b = [k for k, v in w2b.items() if v.startswith('TOO NEAR')]
    if near_a: return f'TOO NEAR ({", ".join(f"2a {k}: {a[k]}" for k in near_a)})'
    if len(near_b) >= 2 or (near_b and any(v.startswith('TOO NEAR') for v in a.values())): return 'TOO NEAR (' + ', '.join(f'2b {k}: {w2b[k]}' for k in near_b) + ')'
    runs = list(a.values())+list(w2b.values())
    if runs and all(v.startswith('AGREE') for v in runs): return 'AGREE' + (' (fetched scenes only)' if any('fetched' in v for v in runs) else '')
    return 'CANNOT SAY'


def run_summary(R, carry, c, use_per_scene, two_scene=False, fetched=None, n_usable=342):
    """RULES 3.1-3.3 after the amendment: readings 'global' (all matches) and 'table' (dominant plane whose normal lies within 30 degrees of the scene's median normal,
    in the world frame if the poses give rotations); descriptions: off-plane, naked pairs apart, explained share -median ln s / c_j, the focal run, the non-usable pairs."""
    out = []; main_ = [r for r in R if r.get('run') == 'main' and r.get('ln_s')]; sc = sorted({scene_of(r['a']) for r in main_}, key=lambda s: int(s[5:])); words = {}
    key_n = 'normal_world' if main_ and all('normal_world' in r for r in main_) else 'normal'
    med_n = {s: np.median([r[key_n] for r in main_ if scene_of(r['a']) == s], 0) for s in sc}
    def ang(r): n0 = med_n[scene_of(r['a'])]; n0 = n0/np.linalg.norm(n0); return float(np.degrees(np.arccos(np.clip(abs(np.dot(r[key_n], n0)), -1, 1))))
    out.append(f'table normals compared in the {"world" if key_n == "normal_world" else "camera"} frame; per scene, median angle to the scene median: ' + ', '.join(f'{s} {np.median([ang(r) for r in main_ if scene_of(r["a"]) == s]):.1f} deg' for s in sc))
    for key, lab, pick in (('all', 'global', lambda r: True), ('table', 'table', lambda r: ang(r) <= 30), ('off', 'off-plane (description)', lambda r: True)):
        sel = {s: [r for r in main_ if scene_of(r['a']) == s and r['ln_s'].get(key) is not None and pick(r)] for s in sc}
        lns = {s: [r['ln_s'][key] for r in v] for s, v in sel.items()}; fbs = {s: [r['fb'][key] for r in v if r['fb'].get(key) is not None] for s, v in sel.items()}
        w, med, se = scene_marks(lns, fbs, carry, use_per_scene, two_scene, fetched=fetched)
        if not lab.startswith('off'): words[lab] = w
        out.append(f'{lab}: {w}; ' + ', '.join(f'{s} {med[s]:+.3f} ({len(lns[s])} pairs; SE {se[s]:.4f}; explained share {-med[s]/c[s]:+.2f})' if s in med else f'{s} not read ({len(lns[s])} pairs)' for s in sc))
    for key in ('all', 'table'):                                                                       # the brief's literal plant line, read against the robot (C11)
        v = np.array([np.nan if r['ln_s'].get(key) is None else r['ln_s'][key] for r in main_]); hit = int((np.abs(v) <= .02).sum())
        out.append(f'brief\'s literal control, {key}: {hit} of {n_usable} usable pairs with |ln s| <= .02 (a planted x .90 would then lie within -.105 +- .02); 80% line ' + ('met' if hit >= .8*n_usable else 'NOT met'))
    lns = {s: [r['ln_s']['table'] for r in main_ if scene_of(r['a']) == s and r['ln_s'].get('table') is not None] for s in sc}; fbs = {s: [r['fb']['table'] for r in main_ if scene_of(r['a']) == s and r['ln_s'].get('table') is not None and r['fb'].get('table') is not None] for s in sc}
    w, med, se = scene_marks(lns, fbs, carry, use_per_scene, two_scene, fetched=fetched); out.append(f'table without the 30-degree rule (description): {w}; ' + ', '.join(f'{s} {med[s]:+.3f}' for s in med))
    for lab, pick in (('naked pairs', lambda r: 'naked' in r['a']), ('with-objects pairs', lambda r: 'naked' not in r['a'])):
        out.append(f'description, {lab}, all matches: ' + ', '.join(f'{s} {np.median(v):+.3f} ({len(v)})' for s in sc for v in [[r['ln_s']['all'] for r in main_ if scene_of(r['a']) == s and pick(r) and r['ln_s'].get('all') is not None]] if v))
    for run, lab in (('focal', 'at each scene\'s median X16 focal (scenes whose median is +.00 are the main run)'), ('desc', 'X16 pairs not usable for focal')):
        alt = [r for r in R if r.get('run') == run and r.get('ln_s')]
        if alt: out.append(f'description, {lab}: ' + ', '.join(f'{s} {np.median(v):+.3f} ({len(v)})' for s in sc for v in [[r['ln_s']['all'] for r in alt if scene_of(r['a']) == s and r['ln_s'].get('all') is not None]] if v))
    return out, words


def jobs_of(X, mode):
    """Main run on X16's usable pairs; in run mode also the focal description (scenes whose median X16 focal is not +.00) and the pairs not usable for focal with at least 60 depth matches."""
    U = [r for r in X if r['usable']]; J = [(r['a'], r['b'], mode, 0., 'main') for r in U]
    if mode == 'run':
        eps = {s: float(np.median([r['ln'] for r in U if scene_of(r['a']) == s])) for s in {scene_of(r['a']) for r in U}}
        J += [(r['a'], r['b'], mode, eps[scene_of(r['a'])], 'focal') for r in U if eps[scene_of(r['a'])] != 0]
        J += [(r['a'], r['b'], mode, 0., 'desc') for r in X if not r['usable'] and r.get('n', 0) >= 60]
    return J


def main(argc: int, *argv: str) -> int:
    vo, mode = argv[1:3]; assert mode in ('control', 'run')
    if mode == 'run':
        raise SystemExit('the pose reader is added by a reviewed amendment (RULES 3.1); not before')
    commit = os.environ.get('X28_COMMIT'); assert commit, 'give X28_COMMIT (the committed rules)'
    out = argv[3]; n = int(argv[4]) if argc > 4 else 8; pairs_file = f'{vo}/results/x16/hammer.jsonl'; lens = f'{vo}/code/x16/hammer_lens.py'
    print('X28 step2_pnp', mode, '; commit given:', commit, flush=True)
    for p in (os.path.abspath(__file__), pairs_file, lens): print('sha256', sha(p), p, flush=True)
    assert sha(pairs_file) == X16_SHA, 'X16 pairs changed'; assert sha(lens) == LENS_SHA, 'X16 code changed'
    X = [json.loads(l) for l in open(pairs_file)]; J = jobs_of(X, mode); ph = sorted({i for j in J for i in j[:2]})
    man = hashlib.sha256(''.join(f'{i} {sha(f"{vo}/data/moge_eval/HAMMER/{i}/depth.png")} {sha(f"{vo}/data/moge_eval/HAMMER/{i}/image.jpg")} {sha(f"{vo}/data/moge_eval/HAMMER/{i}/meta.json")}\n' for i in ph).encode()).hexdigest()
    print(f'sha256 of the manifest of {len(ph)} HAMMER photos (depth.png, image.jpg, meta.json): {man}; truth maps pass hammer_lens.load\'s equal-shape check, which stands in for require_saved here', flush=True)
    R = []
    with ProcessPoolExecutor(n, initializer=init, initargs=(vo, None)) as ex, open(out, 'w') as f:
        for r in ex.map(one, J, chunksize=2): R.append(r); f.write(json.dumps(r)+'\n'); f.flush()
    lines, fb_ok = control_summary(R, sum(j[4] == 'main' for j in J)); [print(x, flush=True) for x in lines]
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
