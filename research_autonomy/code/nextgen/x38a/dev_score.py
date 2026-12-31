"""X38a step 6 (GPU): B and every trained tower on the dev photos (whole photo W, camera unknown U), plus a 1.5x centre zoom of each photo.

usage: python dev_score.py --manifests dev.json --runs RUN_DIR[,RUN_DIR...]|none --out DIR [--tag $RUN_TAG] [--part i/n] [--sets a,b,...] [--device auto]
         every manifest must be the frozen one (sha256 in frozen.json); --runs none: B alone (the power step's B-only pass)
       python dev_score.py files --manifests dev.json --base /freespace/local/$USER --out LIST [--sets a,b,...]
         (CPU, on the host that holds panels) the panel files the manifest's photos need, relative to --base, one per line (each panel's index.jsonl
         and the photos' npz), for `rsync --files-from`; prints counts, bytes and photos not found. Only panel dirs under --base that exist here.
Photos: prep_dev.py-style manifests ({"x38_dev_manifest": 1, "sets": {name: {"panel", "photos": [[id, place]], "role", ["family"]}}}); every role is scored;
  readout.py decides what ranks (role 'rank') and what is reported. Panel rows name an npz, or the photo's own files (InSpaceType pfm, Infinigen2 and
  ORAD-3D 16-bit PNG; read by evaluate.read_raw with the row's units and depth range: photo_reader). Camera U only: no intrinsics are used (InSpaceType has none).
Per photo, for the whole photo (W) and for its centre zoom Z (x38a_common.centre_box: the middle 1/1.5 of each side, not resized; the model resizes):
  B through models.py (moge2_vitb, U, top tokens, fp32, its own scale), scored on the truth as nextgen/evaluate.py's 'more' does: prediction resized to the
  truth with evaluate.fit (bilinear), mask = truth > 0 & finite prediction > 0, r = ln(D_B / D_true); e = median r, rel = mean |e^r - 1|, n; q = 1024
  quantiles of r (AbsRel of exp(c) D_B for any c: x38a_common.absrel_q). For Z the truth is cropped with the same fractions.
  Each run: its EMA tower on the view prepared as in training (train_c1.prep, 1,200 tokens, fp16 autocast on CUDA as C1); c = its log correction
  (train_tower.correction; for 'cat48' also the mode). ln_S0: the untrained ViT-S tower (no bias).
  Zoom follow: dz_B = median over the zoom box of ln D_B(Z) - ln D_B(W) (pixels valid in both, inside B's masks; no truth). A model whose correction
  is c follows with dz = dz_B + c(Z) - c(W); follow = 1 + dz / ln 1.5 (1 = depth on the same pixels unchanged, the ideal; 0 = the zoom read as 1.5x nearer).
Writes DIR/dev_<manifest names>[_<sets hash>]<run tag>_runs<run-list hash>_<i>of<n>.jsonl (or ..._Bonly_...; dev_score.run_list) (set, family, role, id, place, e_B, rel_B, n, ln_s_B, fov_B, ln_S0, c {run: c}, c_mode {run: mode}, and zoom: the same fields
for Z plus dz_B; or fail) and the same name .npz (set, id, q, qz, cls), atomically when the part ends, plus .meta.json. Separate manifests may run on separate hosts into one DIR."""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import x38a_common as xc  # noqa: E402


def dev_photos(paths, sets=None):
    """[(set, family, role, panel dirs, id, place)] in manifest order; sets: only these set names. Each manifest must be the frozen one (frozen.json)."""
    out = []
    for p in paths:
        M = json.load(open(xc.pinned_manifest(p))); assert M.get('x38_dev_manifest') == 1, f'{p}: not a prep_dev.py manifest'
        for s, v in M['sets'].items():
            if sets and s not in sets:
                continue
            pan = v['panel'] if isinstance(v['panel'], list) else [v['panel']]          # prep_dev.py 'family' sets list several panel dirs
            out += [(s, v.get('family', s), v['role'], tuple(os.path.expandvars(q) for q in pan), i, place) for i, place in v['photos']]
    keys = [(s, i) for s, _, _, _, i, _ in out]; assert len(keys) == len(set(keys)), 'a photo twice in the manifests'
    return out


def files(manifests, base, out, sets=None):
    base = os.path.abspath(os.path.expandvars(base)).rstrip('/'); need, ix, miss = set(), {}, 0
    for s, _, _, pan, pid, _ in dev_photos(manifests, sets):
        found = False
        for d in pan:
            if not (d.startswith(base+'/') and os.path.exists(f'{d}/index.jsonl')):
                continue
            if d not in ix:
                ix[d] = {q['id']: (lambda e: [e] if isinstance(e, str) else [e['rgb'], e['depth']])(index_entry(d, q)) for q in map(json.loads, open(f'{d}/index.jsonl'))}
            if pid in ix[d] and all(f.startswith(base+'/') for f in ix[d][pid]):
                need |= {f'{d}/index.jsonl', *ix[d][pid]}; found = True
        miss += not found
    L = sorted(os.path.relpath(f, base) for f in need); xc.write_atomic(out, ''.join(f+'\n' for f in L))
    print(f'FILES {len(L)} ({sum(os.path.getsize(f"{base}/{f}") for f in L)/1e9:.2f} GB) under {base} from {len(ix)} panel dirs; photos without a panel file under it: {miss}', flush=True); return 0


def fit_to(d, g):
    try:
        import evaluate
        return evaluate.fit(d, g)
    except ImportError:
        import torch
        import torch.nn.functional as F
        return d if d.shape == g.shape else F.interpolate(torch.from_numpy(np.nan_to_num(d))[None, None].float(), g.shape, mode='bilinear', align_corners=False)[0, 0].numpy()


def score_b(d, g):
    """-> (dict(e, rel, n), q) or (None, None) when nothing is scored"""
    d = fit_to(d, g); m = (g > 0) & np.isfinite(d) & (d > 0)
    if not m.any():
        return None, None
    r = np.log(d[m].astype(np.float64)/g[m].astype(np.float64))
    return dict(e=float(np.median(r)), rel=float(np.mean(np.abs(np.expm1(r)))), n=int(m.sum()), n_truth=int((g > 0).sum())), xc.quantiles(r)


def zoom_shift(dw, mw, dz, mz, box):
    """median ln D(Z) - ln D(W) on the zoom box's pixels (both at photo resolution)"""
    y0, y1, x0, x1 = box; a, va = dw[y0:y1, x0:x1], np.isfinite(dw[y0:y1, x0:x1]) & (dw[y0:y1, x0:x1] > 0); b = dz; vb = np.isfinite(b) & (b > 0)
    if mw is not None:
        va &= mw[y0:y1, x0:x1]
    if mz is not None:
        vb &= mz
    m = va & vb; return float(np.median(np.log(b[m]/a[m]))) if m.sum() >= 100 else None


def index_entry(d, q):
    """an index row of panel dir d -> its npz path, or the row with absolute rgb and depth paths (evaluate.Panels' rule) for a photo kept as its own files"""
    return f"{d}/{q['npz']}" if 'npz' in q else q | {k: os.path.join(d, os.path.expandvars(q[k])) for k in ('rgb', 'depth')}


def photo_reader():
    """(panel dirs, id) -> dict(rgb uint8, depth in m (0 or nan = none), K or None); each panel's index.jsonl is read once.
    npz rows: rgb, depth, K. Rows naming their own files (InSpaceType NNNN_L.jpg + NNNN.pfm, Infinigen2 and ORAD-3D 16-bit PNG): evaluate.read_raw, which
    applies the row's depth_scale (mm, value/256 m) and depth range (InSpaceType (.01, 10] m), so the truth is the one evaluate.py scores."""
    ix = {}

    def read(panel, pid):
        if panel not in ix:
            ix[panel] = {q['id']: index_entry(d, q) for d in reversed(panel) for q in map(json.loads, open(f'{d}/index.jsonl'))}
        src = ix[panel][pid]
        if isinstance(src, dict):
            import evaluate
            rgb, depth, K = evaluate.read_raw(src); return dict(rgb=rgb, depth=depth, K=K)
        z = np.load(src); return dict(rgb=z['rgb'], depth=z['depth'], K=z['K'] if 'K' in z.files else None)
    return read


def run_list(runs, tag=''):
    """(run dirs, part-name stem) for --runs (comma list; 'none' = B only, for the power step): the stem holds the run tag and the first 8 hex of
    sha256 over the sorted 'name:final.pt sha256' lines, so another run list (e.g. the _lr3 reruns) never finds an old part and skips (review B F2)."""
    dirs = [] if runs in ('', 'none') else [d for d in runs.split(',') if d]
    names = [os.path.basename(os.path.normpath(d)) for d in dirs]; assert len(names) == len(set(names)), f'two runs share a name: {names}'
    h = xc.hashlib.sha256(''.join(sorted(f'{n}:{xc.file_sha256(f"{d}/final.pt")}\n' for n, d in zip(names, dirs))).encode()).hexdigest()[:8]
    return dirs, (f'{tag}_runs{h}' if dirs else f'{tag}_Bonly')


def load_runs(run_dirs, dev):
    import torch
    import models
    from train_tower import build_tower, set_head
    base = build_tower(xc.TOWER_NAME, dev, False).eval(); towers, meta = {}, {}
    for d in run_dirs:
        name = os.path.basename(os.path.normpath(d)); ck = torch.load(f'{d}/final.pt', map_location='cpu', weights_only=True); t = set_head(copy.deepcopy(base), ck.get('head', 'reg'))
        t.load_state_dict(ck['ema'], strict=True); towers[name] = t.to(dev).eval(); cfg = json.load(open(f'{d}/config.json'))
        meta[name] = dict({k: v for k, v in cfg.items() if not isinstance(v, (dict, list))}, dir=os.path.abspath(d), final_sha256=models.sha256(f'{d}/final.pt'), step=ck['step'], head=t.head)
    return base, towers, meta


def main(argc: int, *argv: str) -> int:
    if len(argv) > 1 and argv[1] == 'files':
        p = argparse.ArgumentParser(prog='dev_score.py files'); p.add_argument('--manifests', required=True); p.add_argument('--base', required=True); p.add_argument('--out', required=True)
        p.add_argument('--sets'); a = p.parse_args(list(argv[2:])); return files(a.manifests.split(','), a.base, a.out, a.sets.split(',') if a.sets else None)
    p = argparse.ArgumentParser(prog='dev_score.py'); p.add_argument('--manifests', required=True); p.add_argument('--runs', required=True, help="run dirs (comma), or 'none' (B only)")
    p.add_argument('--out', required=True); p.add_argument('--tag', default='', help='the run tag ($RUN_TAG), part of the output name')
    p.add_argument('--part', default='0/1'); p.add_argument('--device', default='auto'); p.add_argument('--sets', help='only these sets (comma): score a manifest host by host')
    a = p.parse_args(list(argv[1:])); i, n = (int(x) for x in a.part.split('/')); sets = a.sets.split(',') if a.sets else None; run_dirs, rl = run_list(a.runs, a.tag)
    stem = '+'.join(os.path.basename(m).rsplit('.', 1)[0] for m in a.manifests.split(','))+(f'_{xc.hashlib.sha256(a.sets.encode()).hexdigest()[:8]}' if sets else '')
    os.makedirs(a.out, exist_ok=True); tag = f'{a.out}/dev_{stem}{rl}_{i}of{n}'
    if os.path.exists(f'{tag}.jsonl'):
        print(f'{tag}.jsonl exists (same manifest, sets, part and run list): nothing to do', flush=True); return 0
    import torch
    import models
    import train_c1
    from base_run import Hooked
    from train_tower import correction
    dev = xc.pick_device(a.device); P = dev_photos(a.manifests.split(','), sets)[i::n]; B = Hooked(models.load(xc.B_NAME, dev)); base, towers, meta = load_runs(run_dirs, dev)
    digest, code = xc.code_identity(); rows, Q, QZ, C, ids, t0, read = [], [], [], [], [], time.time(), photo_reader()
    print(f'X38a dev part {i}/{n}: {len(P)} photos, runs {sorted(towers)}', flush=True)

    def heads(rgb, ln_s):
        x = torch.from_numpy(np.ascontiguousarray(train_c1.prep(np.ascontiguousarray(rgb)))).permute(2, 0, 1)[None].to(dev).float()/255; c, cm = {}, {}
        with torch.inference_mode(), torch.autocast('cuda', torch.float16, enabled=xc.is_cuda(dev)):
            s0 = float(base(x, 1200).float()[0, 0])
            for name, t in towers.items():
                v, mo = correction(t(x, 1200), [ln_s], t.head); c[name] = float(v[0])
                if mo is not None:
                    cm[name] = float(mo[0])
        return s0, c, cm
    for k, (s, fam, role, panel, pid, place) in enumerate(P):
        r = dict(set=s, family=fam, role=role, id=pid, place=place)
        try:
            z = read(panel, pid); rgb = z['rgb']; g = np.where(np.isfinite(z['depth']) & (z['depth'] > 0), z['depth'], 0).astype(np.float32)
            D, mk, fov, ln_s, cls = B(rgb, f'{s} {pid}'); sc, q = score_b(D, g)
            if sc is None:
                raise ValueError('no scored pixel')
            s0, c, cm = heads(rgb, ln_s); h, w = rgb.shape[:2]; bx = xc.centre_box(h, w); gb = xc.photo_box(bx, h, w, *g.shape)
            Dz, mz, fz, lz, _ = B(rgb[bx[0]:bx[1], bx[2]:bx[3]], f'{s} {pid} zoom'); scz, qz = score_b(Dz, g[gb[0]:gb[1], gb[2]:gb[3]]); s0z, cz, cmz = heads(rgb[bx[0]:bx[1], bx[2]:bx[3]], lz)
            r.update(e_B=sc['e'], rel_B=sc['rel'], n=sc['n'], n_truth=sc['n_truth'], ln_s_B=ln_s, fov_B=fov, ln_S0=s0, c=c, c_mode=cm,
                     zoom=dict(box=list(bx), dz_B=zoom_shift(D, mk, Dz, mz, bx), e_B=scz and scz['e'], rel_B=scz and scz['rel'], n=scz and scz['n'], n_truth=scz and scz['n_truth'], ln_s_B=lz, fov_B=fz, ln_S0=s0z, c=cz, c_mode=cmz))
            Q.append(q); QZ.append(qz if qz is not None else np.full(xc.QN, np.nan, np.float32)); C.append(cls.astype(np.float16)); ids.append((s, pid))
        except Exception as e:
            r['fail'] = f'{type(e).__name__}: {e}'
        rows.append(r)
        if (k+1) % 100 == 0:
            print(f'{k+1}/{len(P)} photos, {(time.time()-t0)/(k+1):.3f} s/photo, {sum("fail" in q for q in rows)} failed', flush=True)
    xc.save_npz_atomic(f'{tag}.npz', set=np.array([s for s, _ in ids]), id=np.array([q for _, q in ids]), q=np.array(Q, np.float32).reshape(len(Q), xc.QN),
                       qz=np.array(QZ, np.float32).reshape(len(QZ), xc.QN), cls=np.array(C).reshape(len(C), -1))
    xc.write_atomic(f'{tag}.meta.json', json.dumps(dict(runs=meta, code_digest=digest, code=code, device=dev, gpu=torch.cuda.get_device_name() if xc.is_cuda(dev) else dev,
                                                        torch=torch.__version__, manifests=a.manifests, manifest_sha256=xc.frozen()['MANIFEST_SHA256'], part=a.part, sets=sets, run_list=rl,
                                                        b_tokens=B.tokens, b_params=int(sum(q.numel() for q in B.m.m.parameters())), seconds=round(time.time()-t0, 1), finished=time.time()), indent=1))
    xc.write_atomic(f'{tag}.jsonl', ''.join(json.dumps(r)+'\n' for r in rows)); print(f'DONE {len(rows)} photos, {sum("fail" in r for r in rows)} failed', flush=True); return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
