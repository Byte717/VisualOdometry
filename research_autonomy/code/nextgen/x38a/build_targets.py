"""X38a step 4 (CPU): teacher label shards + B's maps (+ the truth) -> per-photo scalars. After this step no map is needed.

usage: python build_targets.py --root $NG --shards A:B --out DIR [--teachers t1,t2,...] [--k 2] [--min-common 64] [--workers 4] [--no-teachers] [--redo]
                                         exit 6 while any shard of A:B still waits for B or a teacher label (rerun when labelled)
       python build_targets.py dedupe --manifest M --root $NG --shards 0:59 --out DEDUPE.json   web photos within 10 pHash bits of a dev photo (RULES §3)
       python build_targets.py merge --out DIR --root $NG --web 0:59 --dedupe DEDUPE.json   -> DIR/targets.jsonl, DIR/summary.json (complete: true only if
                                         every expected part exists, every training row has teachers and the B check passes; else exit 2)
       python build_targets.py audit-list --root $NG --out AUDIT_ROOT [--per 100] [--seed 0]   the stratified fp32 audit list -> image shard AUDIT_SHARD
       python build_targets.py audit --root $NG --fp32-root AUDIT_ROOT --out audit.json      bf16 against fp32 labels, both against the truth (RULES §12.3)
Every teacher's done lines must carry the precision of x38a_common.TEACHER_DTYPE (bf16 for the MoGe-like three, fp32 for UniK3D and UniDepthV2); else exit 2.
A shard is built when B's shard is done (base_run.py) and every listed teacher's U shard is done (label.py done.jsonl); else it is listed as waiting.
--no-teachers: truth only (C1's stop and gate shards, which teachers do not label).
One line per photo (DIR/parts/shard-%06d.jsonl): key, shard, src (c1 | web), family, part, place, place_from, role, w, h, ln_s_B, fov_B, b_valid,
  gt:   {c, n, cov, al}                                        c* against the truth ($NG/x38a/gt), C1 photos only
  cons: {c, n, cov, al, n_teachers, teachers {t: c_t}, mean_c_t, sd_c_t, log_scale}
        c = c* against the consensus map of nextgen/targets.py build_target(labels, 'consensus', teachers, k, min_common) (equal-log, per-teacher scales on the
        common valid set averaged; a pixel counts only where a teacher with its own mask accepts it, Y2's gate); c_t = c* against teacher t alone
        on t's own valid set within B's (kept so other fusions need no GPU)
  drop: {gt|cons: reason} by x38a_common.drop_reason (C1's rules: al >= .25, |c| >= 1; consensus also < 1000 shared pixels, coverage < 5%, < 3 teachers;
        truth also < 100 shared pixels, no coverage rule: lidar truth is sparse)
  b_check: median |ln D_B(base run) - ln D_B(label.py's moge2_vitb label)| on the whole photo, where that label exists (B must be run as label.py and
        evaluate.py run it; the merge refuses a group median above .01)
  crops: [{j, box, pbox, ln_s_B, fov_B, b_valid, gt, cons, drop}] one per crop view: c* of B run on the crop against the FULL-photo truth or consensus
        map cropped to the same box (IDEAS_R1 idea 2a); per-teacher c_t only for the whole photo."""
import argparse
import collections
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import x38a_common as xc  # noqa: E402
import shards  # noqa: E402
import targets  # noqa: E402


def place_of(meta, key):
    if meta.get('source') == 'c1':
        return f"{meta['family']}/{meta['place']}", 'c1 site'
    for f in ('place', 'group', 'photographer', 'author', 'owner', 'user'):
        if meta.get(f):
            return f"{meta.get('source')}/{meta[f]}", f
    return key, 'key (one photo per photographer by acquisition)'


def _get(ls, key):
    return ls.get(key) if ls is not None and f'{key}.npz' in ls.members else None


def _full(x, hw):
    """a label map (logd, valid) at the photo's label size hw"""
    L, V = x['logd'].astype(np.float32), x['valid'].astype(bool)
    return (L, V) if L.shape == tuple(hw) else targets.resize_masked(L, V, hw)


def build_shard(i, root, teachers, k, min_common):
    """-> rows of image shard i: one per photo; the whole-photo view at the top level, crop views in 'crops'"""
    from base_run import read_maps
    M, S = read_maps(root, i); img = shards.ImageShard(shards.image_shard(root, i)); gp = f'{root}/x38a/gt/shard-{i:06d}.tar'; gt = shards.LabelShard(gp) if os.path.exists(gp) else None
    T = {t: shards.LabelShard(shards.label_shard(root, t, 'U', i)) for t in teachers}; rows = []; by_key = collections.OrderedDict()
    bp = shards.label_shard(root, xc.B_NAME, 'U', i); BL = shards.LabelShard(bp) if os.path.exists(bp) else None
    for n, key in enumerate(S['key'].tolist()):
        by_key.setdefault(key, []).append(n)
    for key, idx in by_key.items():
        meta = json.loads(img.read(f'{key}.json')); place, pf = place_of(meta, key); hw = shards.label_size(int(meta['h']), int(meta['w']))
        g = _get(gt, key); G = _full(g, hw) if g is not None else None
        labels = {f'{t}_U': x for t in T if (x := _get(T[t], key)) is not None}; tg = targets.build_target(labels, 'consensus', list(T), k=k, min_common=min_common) if labels else None
        C = _full(tg, hw) if tg is not None else None; views = []
        for n in idx:
            j = int(S['j'][n]); y0, y1, x0, x1 = (int(v) for v in S['box'][n]); LB, VB = M[key, j]
            v = dict(j=j, box=[y0, y1, x0, x1], pbox=[int(q) for q in S['pbox'][n]], ln_s_B=float(S['ln_s'][n]), fov_B=float(S['fov_x'][n]), b_valid=float(S['valid_frac'][n]), gt=None, cons=None, drop={})
            if j == 0 and (bl := _get(BL, key)) is not None:
                L2, V2 = _full(bl, hw); both = V2 & VB; v['b_check'] = float(np.median(np.abs(L2[both]-LB[both]))) if both.sum() >= 100 else None
            if G is not None:
                v['gt'] = s = xc.c_star(G[0][y0:y1, x0:x1], G[1][y0:y1, x0:x1], LB, VB, xc.MIN_PX_GT); why = xc.drop_reason(s, truth=True)
                if why:
                    v['drop']['gt'] = why
            if teachers:
                if C is None:
                    v['drop']['cons'] = 'no teacher label'
                else:
                    s = xc.c_star(C[0][y0:y1, x0:x1], C[1][y0:y1, x0:x1], LB, VB)
                    if s is not None:
                        s.update(n_teachers=int(tg['n_teachers']), log_scale=float(tg['log_scale']))
                        if j == 0:          # per-teacher c* on the whole photo only (kept so other fusions need no GPU)
                            ct = {name[:-2]: q['c'] for name, x in labels.items() if (q := xc.c_star(*_full(x, hw), LB, VB)) is not None}
                            s.update(teachers=ct, mean_c_t=float(np.mean(list(ct.values()))) if ct else None, sd_c_t=float(np.std(list(ct.values()))) if len(ct) > 1 else None)
                    v['cons'] = s; why = xc.drop_reason(s, int(tg['n_teachers']))
                    if why:
                        v['drop']['cons'] = why
            views.append(v)
        views.sort(key=lambda v: v['j']); v0 = views[0]
        if v0['j'] != 0:
            continue                       # B failed on the whole photo: no row (counted in base failures.jsonl)
        rows.append(dict(key=key, shard=i, src='c1' if meta.get('source') == 'c1' else 'web', family=meta.get('family') or 'web', part=meta.get('part') or meta.get('family') or 'web',
                         place=place, place_from=pf, role=meta.get('x38a_role') or ('train' if meta.get('split') == 'train' else 'holdout'), w=int(meta['w']), h=int(meta['h']),
                         **{q: v0.get(q) for q in ('ln_s_B', 'fov_B', 'b_valid', 'gt', 'cons', 'drop', 'b_check')}, crops=views[1:]))
    return rows


def _job(args):
    i, root, teachers, k, mc, out = args
    rows = build_shard(i, root, teachers, k, mc); xc.write_atomic(f'{out}/parts/shard-{i:06d}.jsonl', ''.join(json.dumps(r, sort_keys=True)+'\n' for r in rows)); return i, len(rows)


def expected_shards(root, web):
    """the shards a complete merge needs: the web range 'a:b' and C1's train and holdout ranges ($NG/x38a/c1_shards.json)"""
    s0, s1 = (int(x) for x in web.split(':')); E = set(range(s0, s1)); C = json.load(open(f'{root}/x38a/c1_shards.json'))
    for q in ('train', 'holdout'):
        if C.get(q):
            E |= set(range(C[q][0], C[q][1]+1))
    return sorted(E)


def merge(out, root, web, dedupe):
    """Review B F4: refuses (exit 2) a merge with a missing part, a training row built without teachers, or the B check failing (a group median
    of b_check above .01, or no b_check at all); review A F8: web photos matching a dev photo (the dedupe file) are dropped (drop.cons) and counted.
    summary.json says complete: true, with the shard list and the sha256 of targets.jsonl, only when every check passes (train_tower.py needs it)."""
    exp = expected_shards(root, web); miss = [i for i in exp if not os.path.exists(f'{out}/parts/shard-{i:06d}.jsonl')]; why = []
    if miss:
        print(f'STOP: {len(miss)} of {len(exp)} expected parts missing, e.g. {miss[:5]} (targets not built yet, or waiting for labels)', flush=True); return 2
    dd = json.load(open(dedupe)); drop = set(dd['drop'])
    R = [r for i in exp for r in xc.read_jsonl(f'{out}/parts/shard-{i:06d}.jsonl')]; keys = collections.Counter(r['key'] for r in R)
    dup = [k for k, n in keys.items() if n > 1]
    if dup:
        print(f'STOP: {len(dup)} keys twice, e.g. {dup[:3]}', flush=True); return 2
    for r in R:
        if r['key'] in drop:
            r['drop']['cons'] = 'dev photo match (pHash)'
    nt = [r['key'] for r in R if r['role'] == 'train' and r.get('cons') is None and 'cons' not in r['drop']]
    if nt:
        why.append(f'{len(nt)} training photos built without teachers, e.g. {nt[:3]}')
    R.sort(key=lambda r: r['key']); xc.write_atomic(f'{out}/targets.jsonl', ''.join(json.dumps(r, sort_keys=True)+'\n' for r in R)); S = {}; groups = collections.defaultdict(list)
    for r in R:
        groups[r['src'], r['family'], r['role']].append(r)
    for (src, fam, role), G in sorted(groups.items()):
        o = dict(photos=len(G), places=len({r['place'] for r in G}))
        for t in ('gt', 'cons'):
            c = np.array([r[t]['c'] for r in G if xc.usable(r, t)])
            o[t] = dict(usable=int(len(c)), dropped=dict(collections.Counter(r['drop'][t].split(' ')[0] for r in G if t in r['drop'])),
                        c_mean=float(c.mean()) if len(c) else None, c_sd=float(c.std()) if len(c) else None, c_q=[float(v) for v in np.quantile(c, [.05, .25, .5, .75, .95])] if len(c) else None)
        both = [(r['gt']['c'], r['cons']['c']) for r in G if xc.usable(r, 'gt') and xc.usable(r, 'cons')]
        if len(both) > 2:          # label quality on training photos (reported; not an evaluation)
            x, y = np.array(both).T; o['gt_vs_cons'] = dict(n=len(both), corr=float(np.corrcoef(x, y)[0, 1]), mean_diff=float((y-x).mean()), mad=float(np.median(np.abs(y-x))))
        bc = [r['b_check'] for r in G if r.get('b_check') is not None]
        if bc:
            o['b_check'] = dict(n=len(bc), median=float(np.median(bc)), p99=float(np.quantile(bc, .99)))
        S[f'{src}/{fam}/{role}'] = o
    bc = {g: o['b_check']['median'] for g, o in S.items() if 'b_check' in o}
    if not bc:
        why.append('no b_check value: B cannot be compared with label.py\'s moge2_vitb labels (RULES §4)')
    why += [f'B check {g}: median {m:.4f} > .01 (B is not run as label.py and evaluate.py run it; RULES §4)' for g, m in bc.items() if m > .01]
    for a in xc.ARMS:
        A = xc.arm_rows(R, a); S[f'arm_{a}'] = dict(rows=len(A), places=len({r['place'] for r in A}), crop_views=sum(len(r['views'])-1 for r in A), k_own=xc.k_own(A) if A else None,
                                                    crop_c_minus_whole=(lambda x: float(np.median(x)) if x else None)([v['cstar']-r['cstar'] for r in A for v in r['views'][1:]]))
    S['dev_photo_matches'] = dict(file=os.path.abspath(dedupe), listed=len(drop), dropped=sum(r['key'] in drop for r in R), manifest_sha256=dd.get('manifest_sha256'))
    S.update(complete=not why, why=why, shards=exp, targets_sha256=xc.file_sha256(f'{out}/targets.jsonl'))
    xc.write_atomic(f'{out}/summary.json', json.dumps(S, indent=1)); print(json.dumps({k: v for k, v in S.items() if k.startswith('arm_')}), flush=True)
    if why:
        print(f'STOP: {why}', flush=True); return 2
    return 0


def dedupe(manifest, root, rng, out, threshold=None):
    """Review A F8: every web photo of image shards rng ('a:b') against every photo of the frozen dev manifest (all roles) by acquire.py's 64-bit pHash
    (also mirrored), dropped at Hamming distance <= acquire.PHASH_DROP (10); the merge drops them. Dev photos are read as dev_score.py reads them."""
    import acquire
    import dev_score
    from PIL import Image, ImageOps
    th = acquire.PHASH_DROP if threshold is None else threshold; read = dev_score.photo_reader(); ref, names = [], []
    for s, _, _, pan, pid, _ in dev_score.dev_photos([manifest]):
        im = Image.fromarray(np.ascontiguousarray(read(pan, pid)['rgb'])); ref += [acquire.phash(im), acquire.phash(ImageOps.mirror(im))]; names += [f'{s}/{pid}', f'{s}/{pid} (mirrored)']
    s0, s1 = (int(x) for x in rng.split(':')); pool = []
    for i in range(s0, s1):
        if os.path.exists(shards.image_shard(root, i)):
            img = shards.ImageShard(shards.image_shard(root, i))
            pool += [(k, int(m['phash'], 16)) for k in img.keys() if (m := json.loads(img.read(f'{k}.json'))).get('source') != 'c1']
    dmin, arg = acquire.min_distances([h for _, h in pool], ref)
    hits = [dict(key=k, distance=int(d), dev_photo=names[j]) for (k, _), d, j in zip(pool, dmin.tolist(), arg.tolist()) if d <= th]
    o = dict(manifest_sha256=xc.frozen()['MANIFEST_SHA256'], threshold=th, dev_photos=len(names)//2, web_photos=len(pool), shards=rng, drop=sorted({h['key'] for h in hits}), matches=hits)
    xc.write_atomic(out, json.dumps(o, indent=1)); print(f'DEDUPE {len(o["drop"])} of {len(pool)} web photos within {th} bits of {o["dev_photos"]} dev photos', flush=True); return 0


def audit_list(root, out, per=100, seed=0, families=xc.KEEP_FAMILIES):
    """Review B F1 (lead decision): the fp32 audit's photos, stratified: per train-site photos of each C1 family, seeded; each family's sites are
    shuffled and taken round-robin (one photo per site per round), so the photos spread over as many sites as possible. They are copied into image
    shard AUDIT_SHARD under out (label.py --root out labels them in fp32) and listed in out/audit_keys.json."""
    if os.path.islink(f'{out}/images'):
        xc.stop(f'{out}/images is a symlink (the old audit layout): remove it, never write into $NG/images')
    P = [r for r in xc.read_jsonl(f'{root}/x38a/c1_photos.jsonl') if r.get('x38a_role') == 'train']; g = np.random.default_rng(seed); pick = []
    for f in families:
        S = collections.defaultdict(list); [S[r['place']].append(r) for r in sorted(P, key=lambda r: r['key']) if r['family'] == f]
        sites = [S[q] for q in g.permutation(sorted(S)).tolist()]; sites = [[v[j] for j in g.permutation(len(v))] for v in sites]; got = []
        while len(got) < per and any(sites):
            for v in sites:
                if v and len(got) < per:
                    got.append(v.pop(0))
        if len(got) < per:
            xc.stop(f'{f}: {len(got)} train-site photos, {per} needed')
        pick += got
    os.makedirs(f'{out}/images', exist_ok=True); src = {}
    shards.write_image_shard(shards.image_shard(out, xc.AUDIT_SHARD), [(r['key'], json.loads(src.setdefault(r['shard'], shards.ImageShard(shards.image_shard(root, r['shard']))).read(f"{r['key']}.json")),
                                                                         src[r['shard']].read(f"{r['key']}.jpg")) for r in pick])
    o = dict(seed=seed, per=per, families=list(families), shard=xc.AUDIT_SHARD, keys=[dict(key=r['key'], shard=r['shard'], family=r['family'], part=r['part'], place=r['place']) for r in pick])
    xc.write_atomic(f'{out}/audit_keys.json', json.dumps(o, indent=1)); print(f'AUDIT LIST {len(pick)} photos, {per} per family, {len({(r["family"], r["place"]) for r in pick})} sites', flush=True); return 0


def site_ci(site, x, draws=2000, seed=0):
    """mean over sites of the site means of x (photos equal in a site, sites equal), 95% interval from site redraws"""
    S = sorted(set(site)); m = np.array([np.mean([v for s, v in zip(site, x) if s == q]) for q in S]); g = np.random.default_rng(seed)
    b = m[g.integers(0, len(m), (draws, len(m)))].mean(1); return dict(mean=float(m.mean()), ci=[float(np.quantile(b, .025)), float(np.quantile(b, .975))], sites=len(S), photos=len(x))


def audit(root, fp32_root, out, bf16=None):
    """RULES §12.3, the fp32 audit of the bf16 labels on truth-bearing C1 train-site photos: the stratified list of audit_list (fp32_root/audit_keys.json:
    the same count from each of the five families, seeded), labelled again in fp32 into shard AUDIT_SHARD of fp32_root. For each photo and each bf16
    teacher t: e_p = median{L_p - L_true} on pixels valid in both (>= MIN_PX_GT), p = bf16 (the labels X38a trains on, at the photo's own shard of
    $NG) or fp32; and the same for the five-teacher consensus as X38a builds it (bf16 mix) and all-fp32. Delta = site-mean of (|e_bf16| - |e_fp32|),
    95% interval from site redraws; flip = |e_bf16 - e_fp32| per photo. Mark ACCEPT if, for every t and the consensus, |Delta| <= .005, its interval
    lies inside [-.01, .01], the median flip <= .005 and the 95th percentile flip <= .02; else FLAG (X38a stops before targets; the lead decides).
    Per-family Delta and the photo list are written too."""
    bf16 = list(bf16 or [t for t, d in xc.TEACHER_DTYPE.items() if d == 'bf16']); K = json.load(open(f'{fp32_root}/audit_keys.json'))['keys']; L = {}
    lab = lambda r, t, i: L[r, t, i] if (r, t, i) in L else L.setdefault((r, t, i), shards.LabelShard(shards.label_shard(r, t, 'U', i)))
    gts = {}; F = {t: shards.LabelShard(shards.label_shard(fp32_root, t, 'U', xc.AUDIT_SHARD)) for t in bf16}
    E = collections.defaultdict(lambda: collections.defaultdict(list)); site, fam, used = [], [], []

    def err(Lm, V, G):
        s = xc.c_star(Lm, V, G[0], G[1], xc.MIN_PX_GT); return None if s is None else s['c']
    for q in K:
        k, i = q['key'], q['shard']; gt = gts.get(i) or gts.setdefault(i, shards.LabelShard(f'{root}/x38a/gt/shard-{i:06d}.tar')); g = _get(gt, k)
        if g is None:
            continue
        hw = g['logd'].shape; G = _full(g, hw); lb = {t: _get(lab(root, t, i), k) for t in xc.TEACHERS}; lf = dict(lb, **{t: _get(F[t], k) for t in bf16})
        for name, labs in (('bf16', lb), ('fp32', lf)):
            labs = {f'{t}_U': x for t, x in labs.items() if x is not None}; tg = targets.build_target(labs, 'consensus', list(xc.TEACHERS), k=2, min_common=64) if labs else None
            vals = {t: (err(*_full(labs[f'{t}_U'], hw), G) if f'{t}_U' in labs else None) for t in bf16}; vals['consensus'] = err(*_full(tg, hw), G) if tg is not None else None
            for t, e in vals.items():
                E[t][name].append(e)
        site.append(f"{q['family']}/{q['place']}"); fam.append(q['family']); used.append(k)
    o = dict(photos=len(site), listed=len(K), families=dict(collections.Counter(fam)), keys=used, teachers={}, code=xc.code_identity()[0]); ok = True
    for t, d in E.items():
        i = [j for j, (a, b) in enumerate(zip(d['bf16'], d['fp32'])) if a is not None and b is not None]
        if not i:
            o['teachers'][t] = dict(photos=0); ok = False; continue
        a, b = np.array([d['bf16'][j] for j in i]), np.array([d['fp32'][j] for j in i]); st = [site[j] for j in i]; fl = np.abs(a-b)
        r = dict(photos=len(i), size_bf16=site_ci(st, np.abs(a)), size_fp32=site_ci(st, np.abs(b)), delta=site_ci(st, np.abs(a)-np.abs(b)), flip_median=float(np.median(fl)), flip_p95=float(np.quantile(fl, .95)), flip_max=float(fl.max()),
                 delta_by_family={f: float(np.mean([abs(a[n])-abs(b[n]) for n, j in enumerate(i) if fam[j] == f])) for f in sorted(set(fam[j] for j in i))})
        r['accept'] = bool(abs(r['delta']['mean']) <= .005 and -.01 <= r['delta']['ci'][0] and r['delta']['ci'][1] <= .01 and r['flip_median'] <= .005 and r['flip_p95'] <= .02)
        o['teachers'][t] = r; ok &= r['accept']
    o['mark'] = 'ACCEPT' if ok and o['photos'] else 'FLAG'; xc.write_atomic(out, json.dumps(o, indent=1))
    print('AUDIT', o['mark'], o['families'], json.dumps({t: dict(delta=r.get('delta', {}).get('mean'), ci=r.get('delta', {}).get('ci'), flip_p95=r.get('flip_p95')) for t, r in o['teachers'].items()}), flush=True)
    return 0 if o['mark'] == 'ACCEPT' else 5


def main(argc: int, *argv: str) -> int:
    sub = argv[1] if len(argv) > 1 else None
    if sub == 'audit':
        p = argparse.ArgumentParser(prog='build_targets.py audit'); p.add_argument('--root', required=True); p.add_argument('--fp32-root', required=True); p.add_argument('--out', required=True)
        a = p.parse_args(list(argv[2:])); return audit(a.root, a.fp32_root, a.out)
    if sub == 'audit-list':
        p = argparse.ArgumentParser(prog='build_targets.py audit-list'); p.add_argument('--root', required=True); p.add_argument('--out', required=True)
        p.add_argument('--per', type=int, default=100); p.add_argument('--seed', type=int, default=0); p.add_argument('--families', default=','.join(xc.KEEP_FAMILIES)); a = p.parse_args(list(argv[2:]))
        return audit_list(a.root, a.out, a.per, a.seed, a.families.split(','))
    if sub == 'dedupe':
        p = argparse.ArgumentParser(prog='build_targets.py dedupe'); p.add_argument('--manifest', required=True); p.add_argument('--root', required=True); p.add_argument('--shards', required=True)
        p.add_argument('--out', required=True); a = p.parse_args(list(argv[2:])); return dedupe(a.manifest, a.root, a.shards, a.out)
    if sub == 'merge':
        p = argparse.ArgumentParser(prog='build_targets.py merge'); p.add_argument('--out', required=True); p.add_argument('--root', required=True); p.add_argument('--web', required=True)
        p.add_argument('--dedupe', required=True); a = p.parse_args(list(argv[2:])); return merge(a.out, a.root, a.web, a.dedupe)
    p = argparse.ArgumentParser(prog='build_targets.py'); p.add_argument('--root', required=True); p.add_argument('--shards', required=True); p.add_argument('--out', required=True)
    p.add_argument('--teachers', default=','.join(xc.TEACHERS)); p.add_argument('--k', type=int, default=2); p.add_argument('--min-common', type=int, default=64)
    p.add_argument('--workers', type=int, default=4); p.add_argument('--no-teachers', action='store_true'); p.add_argument('--redo', action='store_true'); a = p.parse_args(list(argv[1:]))
    s0, s1 = (int(x) for x in a.shards.split(':')); teachers = [] if a.no_teachers else a.teachers.split(','); os.makedirs(f'{a.out}/parts', exist_ok=True)
    bdone = {int(r['shard']) for r in shards.read_jsonl(f'{a.root}/x38a/base/done.jsonl') if r.get('complete', True)}
    D = {t: shards.read_done(shards.label_dir(a.root, t, 'U')) for t in teachers}; tdone = {t: set(D[t]) for t in teachers}; jobs, wait = [], collections.Counter()
    bad = {t: sorted({r.get('dtype', 'fp32') for r in D[t].values()}) for t in teachers if {r.get('dtype', 'fp32') for r in D[t].values()} - {xc.TEACHER_DTYPE.get(t, 'fp32')}}
    if bad:
        print(f'STOP: label precision differs from RULES (x38a_common.TEACHER_DTYPE): {bad}', flush=True); return 2
    for i in range(s0, s1):
        if not os.path.exists(shards.image_shard(a.root, i)) or (os.path.exists(f'{a.out}/parts/shard-{i:06d}.jsonl') and not a.redo):
            continue
        miss = (['B'] if i not in bdone else []) + [t for t in teachers if i not in tdone[t]]
        if miss:
            wait[','.join(miss)] += 1; continue
        jobs.append((i, a.root, teachers, a.k, a.min_common, a.out))
    print(f'{len(jobs)} shards to build; waiting (missing -> shards): {dict(wait)}; teachers {teachers or "none"}; code {xc.code_identity()[0][:16]}', flush=True)
    with ProcessPoolExecutor(a.workers) as pool:
        for i, n in pool.map(_job, jobs):
            print(f'shard {i:06d}: {n} photos', flush=True)
    if wait:            # review B F4: not done while any shard of the range lacks B or a teacher label
        print(f'NOT DONE: {sum(wait.values())} shards still waiting for {dict(wait)}; rerun this step when they are labelled (exit 6)', flush=True); return 6
    print('DONE', flush=True); return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
