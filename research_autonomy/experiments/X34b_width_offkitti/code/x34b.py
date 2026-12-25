"""X34b: does X34's no-training W-F, with its mask frozen from 64 KITTI calibration photos, keep MoGe-2 ViT-L's error off KITTI?
RULES.md is the specification. Whole photos as in X22 (stored photo, stored depth, true camera K or none U), six exposed sets.
Arms on every test photo: full; W-F (frozen, verdict); ViT-B as released (beside); W-F-mix (W-F's rule recalibrated on a mixed dev pool,
description); CORP-code (CORP's own code, its DINOv2 example settings, MLP units only, at X32's cut, description).
usage (cluster): python x34b.py <sample_b.json> <wf_mask.npz> <x22_ref.json> <x34_wf_ref.json> <X34 sample.json> <out dir>
                 [--hard-stop-min 50] [--smoke]
"""
import copy
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import x32_copy as X  # noqa: E402   X32's frozen code (6fd4461), verbatim
import x34_copy as Z  # noqa: E402   X34's frozen code (44cfde4), verbatim

SAMPLE_B_SHA = 'b4acc0c22ea1c3f5614e5f0cf685fb71bcdeeb708469ff6fb3cc9316e2b766f9'
MASK_SHA = 'c26a1c894a810753a8a7e7a1f521ad0ead3872c343364b065d3744aaecdc1db3'
CORP_COMMIT = 'c3f2a57'
SETS = ('NYUv2', 'ETH3D', 'iBims-1', 'DDAD', 'HAMMER', 'DIODE')
SIZE = dict(NYUv2=(640, 480), KITTI=(750, 375), ETH3D=(2048, 1365), DDAD=(1400, 700), HAMMER=(1664, 832), DIODE=(1024, 768)) | {'iBims-1': (640, 480)}
ARMS = ('full', 'W-F', 'ViT-B', 'W-F-mix', 'CORP-code')
X22_REF_SHA = 'c609c319b1ff293f64f019e0a942d6f86f59892c0e6d127dc772b8e2915bfbc5'
X34_REF_SHA = 'f8aba7e824f699e74b5bd581c0ad81d3c0b050c33b9a8836b8cc98acc59faed9'
CORP_TOKENS = 1369       # CORP's subsample_tokens: the token count of its DINOv2 calibration (518 x 518 -> 37 x 37)
DESC_START_MAX = 50.0    # minutes: a description arm is not started after this (it cannot delay the verdict arms, which run first)
TOKENS = X.TOKENS


# ---------------------------------------------------------------- pure parts
def by_places(items, seed):
    """One set's photos in round-robin order over its places (seeded place order; stored order inside a place), so a run cut by time
    keeps the places of a set in step too (review round 1, finding 1)."""
    if not items:
        return []
    places = sorted({it['place'] for it in items}); order = [places[i] for i in np.random.default_rng(seed).permutation(len(places))]
    q = {p: [it for it in items if it['place'] == p] for p in places}; out = []
    for r in range(max(len(v) for v in q.values())):
        out += [q[p][r] for p in order if r < len(q[p])]
    return out


def interleave(test):
    """Test photos in round-robin order over the sets (each set already in round-robin order over its places), so a run cut by time
    keeps every set, and every set's places, in step."""
    lists = [by_places(test[s], [20261226, 34, k]) for k, s in enumerate(SETS)]; out = []
    for i in range(max(len(v) for v in lists)):
        out += [v[i] for v in lists if i < len(v)]
    return out


def corp_sparsity(units_removed, n_units):
    return units_removed/n_units


def gpu_metrics(d, g):
    """X32's metrics on the GPU in fp64 (AbsRel; e = median ln(d/g); predictions not finite or <= 0 set to 1e-3 m and counted), plus X22's
    score e22 (median ln(d/g) over pixels where the prediction is finite and > 0, nothing set). g: truth with 0 = no truth."""
    v = g > 0; p = d[v].double(); t = g[v].double()
    ok = torch.isfinite(p) & (p > 0); bad = int((~ok).sum()); q = torch.where(ok, p, torch.full_like(p, 1e-3))
    r = torch.log(q/t); r22 = torch.log(p[ok]/t[ok])
    return dict(absrel=float((q-t).abs().div(t).mean()), e=float(r.median()) if r.numel() else float('nan'), n=int(v.sum()), bad=bad,
                e22=float(r22.median()) if r22.numel() else float('nan'), n22=int(ok.sum()))


# ---------------------------------------------------------------- model parts
class Runner:
    """One network pass per photo, then MoGe's infer() for U and K on copies of it (as X22's Model and X32's Once)."""
    def __init__(self, m, dev):
        self.m, self.dev, self.net, self.kept = m, dev, m.forward, None; m.forward = self.cached

    def cached(self, *a, **k):
        if self.kept is None:
            self.kept = self.net(*a, **k)
        return {i: v.clone() if torch.is_tensor(v) else v for i, v in self.kept.items()}

    @torch.inference_mode()
    def __call__(self, x, K, w):
        """x: (3, H, W) float in [0, 1] on the device; K: 3x3 pixel matrix; w: photo width. Returns {cam: depth (H, W) on the device}."""
        self.kept = None; out = {}
        for cam, k in (('U', None), ('K', K)):
            fov = None if k is None else math.degrees(2*math.atan(w/(2*float(k[0, 0]))))
            out[cam] = self.m.infer(x, fov_x=fov, apply_mask=False, use_fp16=False, num_tokens=TOKENS)['depth'].float()
        return out


def apply_mask(m, mask, dev):
    """W-F as built in X34: zero the removed heads and units, fold the removed units' calibration means into the next bias."""
    blocks = list(m.encoder.backbone.blocks); nz = 0
    for b, blk in enumerate(blocks):
        kh = np.flatnonzero(mask['keep_heads'][b]); ku = np.flatnonzero(mask['keep_units'][b])
        Z.prune_block(blk, kh, ku, torch.from_numpy(mask['mu_proj'][b]), torch.from_numpy(mask['mu_fc2'][b]))
        M = Z.prune_masks(blk, kh, ku); nz += sum(int((~mk).sum()) for _, mk in M)
        assert all(not bool(t[~mk].any()) for t, mk in M)
    return nz


def read_whole(L, s, item):
    """X22's W frame: the photo as the benchmark stores it, its stored depth (0 = none), the true camera in pixels."""
    k = L.filenames.index(item['id']); q = L._load_instance(k); assert q['filename'] == item['id'] and q['image'].dtype == np.uint8
    rgb = q['image'].copy(); H, W = rgb.shape[:2]; K = q['intrinsics'].astype(np.float64).copy(); K[0] *= W; K[1] *= H
    d = np.where(q['depth_mask'] & np.isfinite(q['depth']), q['depth'], 0).astype(np.float32)
    return dict(item, rgb=rgb, depth=d, K=K)


def main(argc: int, *argv: str) -> int:
    sample, maskp, x22p, x34p, x34s, outdir = argv[1:7]
    hard = float(argv[argv.index('--hard-stop-min')+1]) if '--hard-stop-min' in argv else 60.0
    smoke = '--smoke' in argv
    os.makedirs(outdir, exist_ok=True); t0 = time.time()
    if os.path.exists(os.path.join(outdir, 'records.jsonl')):
        print('STOP: records.jsonl already exists in the output folder; use a new folder'); return 2
    log = open(os.path.join(outdir, 'run.out.txt'), 'a'); say = lambda *a: X.say(log, *a)
    dev = 'cuda'; torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    vo = X.setup_paths(); sys.path[:0] = [f'{vo}/code/third_party/corp_{CORP_COMMIT}', f'{vo}/code/ra']
    import prep_mogeeval as pm
    B = json.load(open(sample)); MK = dict(np.load(maskp)); x22 = json.load(open(x22p)); x34 = json.load(open(x34p)); S34 = json.load(open(x34s))
    say(f'X34b start smoke={smoke}; sample_b {X.sha(sample)}; mask {X.sha(maskp)}; x34b.py {X.sha(os.path.abspath(__file__))}; '
        f'x34_copy {X.sha(Z.__file__)}; x32_copy {X.sha(X.__file__)}')
    corp_dir = f'{vo}/code/third_party/corp_{CORP_COMMIT}'; man = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'corp_files.sha256')
    corp_ok = all(X.sha(os.path.join(corp_dir, f)) == h for h, f in (ln.split() for ln in open(man) if ln.strip()))
    if (X.sha(sample) != SAMPLE_B_SHA or X.sha(maskp) != MASK_SHA or X.sha(x34s) != X.SAMPLE_SHA or X.sha(x22p) != X22_REF_SHA
            or X.sha(x34p) != X34_REF_SHA or not corp_ok):
        say(f'STOP G0: a frozen input differs (CORP files match: {corp_ok})'); return 3
    say('gpu', torch.cuda.get_device_name(0))
    m = X.load_model(vo, dev); blocks = list(m.encoder.backbone.blocks); C, H, hd, n = Z.dims(blocks[0])
    P_bb = sum(p.numel() for p in m.encoder.backbone.parameters()); R = 6*X.block_total(blocks[0]) - 12

    # W-F, frozen from X34 (G1: size; G2: it reproduces X34's own W-F records on KITTI held-out photos)
    mWF = copy.deepcopy(m); nz = apply_mask(mWF, MK, dev)
    say(f'W-F rebuilt: zeroed entries {nz} (X34: 75589656), heads kept {int(MK["keep_heads"].sum())}, units kept {int(MK["keep_units"].sum())}')
    if nz != 75589656:
        say('STOP G1'); return 3
    kit = X.load_photos(vo, [h for h in S34['held_out'] if h['id'] in x34['photos']])
    oWF = X.Once(mWF); worst = 0.0
    for ph in kit:
        r = oWF(ph, dev); ref = x34['wf'][ph['id']]
        worst = max(worst, max(abs(r[c]['absrel']-ref[f'{c}_absrel']) for c in 'UK'))
    mWF.forward = oWF.net
    lim2 = 1e-6 if 'RTX 4500 Ada' in torch.cuda.get_device_name(0) else 1e-4      # X34 ran on an RTX 4500 Ada; another card differs in the last digits
    say(f'G2 W-F against X34\'s own records on {len(kit)} KITTI held-out photos: max |d AbsRel| {worst:.1e} (limit {lim2:.0e})')
    if not worst <= lim2:
        say('STOP G2'); return 3

    # loaders of the whole photos (X22's reader)
    L = {s: pm.EvalDataLoaderPipeline(f'{vo}/data/moge_eval/{s}', *SIZE[s]) for s in SETS+('KITTI',)}
    test = {s: B['test'][s][:3] for s in SETS} if smoke else B['test']
    order = interleave(test)

    # G3: the full model on X22's W frames gives X22's errors (median ln ratio, U and K) on the first 2 test photos of 5 sets
    rf = Runner(m, dev); worst = 0.0; cnt = 0
    for s in SETS[:5]:
        for item in B['test'][s][:2]:
            ph = read_whole(L[s], s, item); x = torch.from_numpy(ph['rgb']).to(dev).permute(2, 0, 1).float()/255; g = torch.from_numpy(ph['depth']).to(dev)
            o = rf(x, ph['K'], ph['rgb'].shape[1])
            for c in 'UK':
                key = f"{s}|{item['id']}|{c}"
                if key in x22:
                    mt = gpu_metrics(o[c], g); worst = max(worst, abs(mt['e22']-x22[key]['e'])); cnt += 1
    say(f'G3 full model against X22 on whole photos: {cnt} values, max |d e| {worst:.1e} (limit 1e-3)')
    if cnt < 16 or not worst <= 1e-3:
        say('STOP G3'); return 3
    m.forward = rf.net

    # ViT-B as released
    import glob
    from moge.model.v2 import MoGeModel
    tag, repo, h = Z.SMALL[0]
    pth = sorted(glob.glob(f'{vo}/weights/hf/hub/models--microsoft--{repo}/snapshots/*/model.pt'))
    assert pth and X.sha(pth[0]) == h, 'ViT-B weights'
    mB = MoGeModel.from_pretrained(pth[0]).to(dev).eval()
    for q in mB.parameters():
        q.requires_grad_(False)

    rec = open(os.path.join(outdir, 'records.jsonl'), 'w'); state = dict(stopped=False)

    def evaluate(models, tag):
        """Every test photo in the frozen order, the given arms; returns the number of photos done before the hard stop."""
        runners = {a: Runner(mm, dev) for a, mm in models.items()}; done = 0; ta = time.time()
        with ThreadPoolExecutor(4) as ex:
            for k in range(0, len(order), 8):
                if (time.time()-t0)/60 > hard:
                    say(f'HARD STOP in {tag} after {done} photos'); state['stopped'] = True; break
                for ph in ex.map(lambda it: read_whole(L[it['set']], it['set'], it), order[k:k+8]):
                    x = torch.from_numpy(ph['rgb']).to(dev).permute(2, 0, 1).float()/255; g = torch.from_numpy(ph['depth']).to(dev)
                    for a, rr in runners.items():
                        o = rr(x, ph['K'], ph['rgb'].shape[1]); mt = {c: gpu_metrics(o[c], g) for c in 'UK'}
                        rec.write(json.dumps(dict(arm=a, set=ph['set'], id=ph['id'], place=ph['place'], **{f'{c}_{q}': v for c in 'UK' for q, v in mt[c].items()}))+'\n')
                    rec.flush(); done += 1
                if k % 200 == 0:
                    say(f'{tag}: {done}/{len(order)} photos, {time.time()-ta:.0f}s')
        for a, rr in runners.items():
            models[a].forward = rr.net
        return done

    # pass 1: the verdict arms (and ViT-B beside them) on every test photo
    done1 = evaluate(dict(full=m, **{'W-F': mWF, 'ViT-B': mB}), 'pass 1 (full, W-F, ViT-B)')
    del mB; torch.cuda.empty_cache()
    info = dict(smoke=smoke, completed_pass1=True, gpu=torch.cuda.get_device_name(0), photos=len(order), pass1_done=done1,
                per_set_total={s_: len(v) for s_, v in test.items()})

    def write_done(d):
        tmp = os.path.join(outdir, 'done.json.tmp'); json.dump(d, open(tmp, 'w')); os.replace(tmp, os.path.join(outdir, 'done.json'))
    write_done(info)
    say(f'pass 1 done: {done1}/{len(order)} photos; {time.time()-t0:.0f}s')

    # pass 2: description arms, built only now so that they cannot delay or stop the verdict arms
    desc = {}
    if (time.time()-t0)/60 < DESC_START_MAX:
        try:      # CORP-code first, from the untouched model: CORP's own pipeline on the backbone (RULES §1)
            import logging
            logging.basicConfig(filename=os.path.join(outdir, 'corp.log'), level=logging.INFO, force=True)
            from config.schemas import CollectorConfig, CovarianceMode, FullConfig, PruneTarget, PruningConfig, RankerType, RunnerConfig, ScheduleType
            from pruning import PruneRunner
            cal = X.load_photos(vo, S34['calibration'][:4] if smoke else S34['calibration']); inputs = []
            hk = m.encoder.backbone.patch_embed.register_forward_pre_hook(lambda mod, a: inputs.append(a[0].detach().clone()))
            try:
                with torch.no_grad():
                    for ph in cal:
                        m.forward(ph['image'][None].to(dev), num_tokens=TOKENS)
            finally:
                hk.remove()
            assert len({tuple(t.shape) for t in inputs}) == 1
            batches = [torch.cat(inputs[i:i+8]) for i in range(0, len(inputs), 8)]
            u_rm = int(round(R/(2*C+1))); sp = corp_sparsity(u_rm, len(blocks)*n)
            cfg = FullConfig(collector=CollectorConfig(target=PruneTarget.MLP, covariance_mode=CovarianceMode.EXACT, subsample_tokens=CORP_TOKENS),
                             pruning=PruningConfig(target=PruneTarget.MLP, schedule=ScheduleType.GLOBAL, sparsity=sp, ranker=RankerType.ACTIVE_ENERGY,
                                                   lambda_reg=1e-3, min_channels=128),
                             runner=RunnerConfig(device=dev, dtype='float32', calib_samples=len(inputs), seed=42,
                                                 output_dir=__import__('pathlib').Path(outdir)/'corp'))
            torch.manual_seed(42)        # CORP's own seed field is unused by its code; subsample_tokens draws from torch's generator
            tc = time.time(); res = PruneRunner(cfg).run(copy.deepcopy(m.encoder.backbone), batches)
            say(f'CORP-code pruning took {time.time()-tc:.0f}s; success {res.success}; error {res.error_message}; final cosine {res.final_cosine}')
            if res.success:
                lam = [getattr(r, 'compensation_lambda', None) for r in res.step_results]; cond = [getattr(r, 'compensation_cond', None) for r in res.step_results]
                mC = copy.deepcopy(m); mC.encoder.backbone = res.pruned_model.to(dev).eval()
                for q in mC.parameters():
                    q.requires_grad_(False)
                pc = sum(p.numel() for p in mC.encoder.backbone.parameters())
                say(f'CORP-code (commit {CORP_COMMIT}, schedule global, {CORP_TOKENS} tokens per image): sparsity {sp:.5f}; backbone {P_bb} -> {pc} '
                    f'(removed {P_bb-pc}, X32 cut {R}, {100*(P_bb-pc-R)/P_bb:+.4f}% of backbone); hidden per block '
                    f'{[b.mlp.fc1.out_features for b in mC.encoder.backbone.blocks]}; lambda used {lam}; condition {cond}; {time.time()-t0:.0f}s')
                desc['CORP-code'] = mC
            del inputs, batches, cal; torch.cuda.empty_cache()
        except Exception as ex_:
            say(f'CORP-code failed ({type(ex_).__name__}: {ex_}); arm dropped')
    if (time.time()-t0)/60 < DESC_START_MAX:
        try:      # W-F-mix: W-F's rule recalibrated on the mixed dev pool (whole photos), the same counts and repair
            dev_ph = []
            for it in (B['dev_pool'][::16] if smoke else B['dev_pool']):
                w = read_whole(L[it['set']], it['set'], it); Ww = w['rgb'].shape[1]
                dev_ph.append(dict(it, image=torch.from_numpy(w['rgb']).permute(2, 0, 1).float()/255, depth=w['depth'], valid=w['depth'] > 0,
                                   fov=math.degrees(2*math.atan(Ww/(2*float(w['K'][0, 0]))))))
            per, A, Bs, mu, losses = Z.fisher_pass(m, dev_ph, dev, log)
            nm = np.array([X.lin(blocks[0], k).weight.numel() for k in X.MATS], dtype=np.float64); s_mix = ((per*nm).sum(2)/nm.sum()).mean(0)
            sal = [Z.unit_saliencies(A, Bs, mu, b, hd, True) for b in range(len(blocks))]
            kh_c, ku_c = Z.alloc_counts(s_mix, H, int(MK['keep_heads'].sum())), Z.alloc_counts(s_mix, n, int(MK['keep_units'].sum()))
            mix = dict(keep_heads=np.zeros_like(MK['keep_heads']), keep_units=np.zeros_like(MK['keep_units']),
                       mu_proj=np.stack([mu[b, 'proj'].numpy() for b in range(len(blocks))]), mu_fc2=np.stack([mu[b, 'fc2'].numpy() for b in range(len(blocks))]))
            for b in range(len(blocks)):
                mix['keep_heads'][b, Z.keep_top(sal[b][0], kh_c[b])] = True; mix['keep_units'][b, Z.keep_top(sal[b][1], ku_c[b])] = True
            mWM = copy.deepcopy(m); nzm = apply_mask(mWM, mix, dev); assert nzm == 75589656, nzm
            np.savez_compressed(os.path.join(outdir, 'mix_mask.npz'), **mix, block_score=s_mix)
            say(f'W-F-mix: dev pool {len(dev_ph)} photos {[d["set"] for d in dev_ph][:8]}...; block ranking {np.argsort(-s_mix).tolist()}; '
                f'heads per block {kh_c.tolist()}; zeroed {nzm}; {time.time()-t0:.0f}s')
            desc['W-F-mix'] = mWM; del dev_ph
        except Exception as ex_:
            say(f'W-F-mix failed ({type(ex_).__name__}: {ex_}); arm dropped')
    done2 = 0
    try:
        if desc and not state['stopped']:
            done2 = evaluate(desc, 'pass 2 (' + ', '.join(desc) + ')')
    except Exception as ex_:
        say(f'pass 2 failed ({type(ex_).__name__}: {ex_}); its records so far are kept')
    write_done(dict(info, completed=True, pass2_done=done2, pass2_arms=list(desc), seconds=time.time()-t0))
    say(f'X34b end {time.time()-t0:.0f}s; pass 1 {done1}/{len(order)}, pass 2 {done2}/{len(order)} ({list(desc)})')
    return 0

if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
