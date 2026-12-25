"""X32b addendum: F-only diagnosis of recipe v3 (../RULES.md is the specification). The full model is the student (every matrix dense, the
rank-31 residual on all 96 matrices, B = 0), and each variant trains it 50 steps on X32b's order and schedule. The F probe after step 50 is
read against the same limit tau = 1e-3. Only the training pool's first 50 order items and the 20 probe photos are loaded; no held-out photo.
Everything but the variant's settings is x32b.py's frozen code (imported; sha256 checked): groups, build_student, loss_v3, targets, probe,
u_depth, x32's k_depth and x35's train_order and lr_factor. distil_diag is distil_v3's step loop with four settings exposed (which groups
train, their learning rates, Adam's eps, bf16 autocast on or off) and no step-0 probe (F's is 0 by construction: G1b)."""
import json
import math
import os
import sys
import time
import types

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', '..', 'code')]     # cluster: x32b.py sits next to this file; repository: ../../code
import x32b as Z  # noqa: E402
X, Y = Z.X, Z.Y

X32B_SHA = '06a956787c88ac807dc1c417a9629f256ff4b764a3aae491c6ed818f545f27e7'   # X32b's frozen x32b.py (823def9)
N_STEPS = Z.GATE_STEP          # 50
TAU = Z.TAU_FULL               # 1e-3
V_CAN_BE_V4 = False            # (v) is a hypothesis check only (RULES section 3); set at the freeze from the lead's answer
VARIANTS = [                   # in the decision order (RULES section 2)
    ('i', dict(new=True, old=False, lr_new=3e-4, lr_old=3e-5, eps=1e-8, amp=True)),     # residual only
    ('ii', dict(new=False, old=True, lr_new=3e-4, lr_old=3e-5, eps=1e-8, amp=True)),    # norms, biases, LayerScales only
    ('iii', dict(new=True, old=True, lr_new=3e-5, lr_old=3e-5, eps=1e-8, amp=True)),    # residual at 3e-5
    ('iv', dict(new=True, old=True, lr_new=3e-4, lr_old=3e-5, eps=1e-4, amp=True)),     # v3 with Adam eps 1e-4
]


def best_of(res):
    """The variant among (i)-(iv) with the lowest finite step-50 probe; ties go to the earlier one; None if none ran."""
    cand = [(r['probe50'], k) for k, (name, _) in enumerate(VARIANTS) for r in [res.get(name)] if r and np.isfinite(r.get('probe50', np.nan))]
    return VARIANTS[min(cand)[1]][0] if cand else None


def decide(res, v_can_be_v4=V_CAN_BE_V4):
    """The lead's rule: v4 is the first variant, in the order (i), (ii), (iii), (iv)[, (v)], whose F probe after 50 steps is <= tau.
    Returns (v4 name or None, statement)."""
    names = [n for n, _ in VARIANTS] + (['v'] if v_can_be_v4 else [])
    for n in names:
        r = res.get(n)
        if not (r and 'probe50' in r):        # an earlier variant that did not run leaves "the first that passes" unknown
            return None, f'NOT DECIDED: variant ({n}) did not run to step {N_STEPS} ({(r or {}).get("not_run", "missing")}) and none before it passed'
        if np.isfinite(r['probe50']) and r['probe50'] <= TAU:
            return n, f'v4 = variant ({n}): F probe after {N_STEPS} steps {r["probe50"]:.6f} <= {TAU}'
    return None, 'no do-no-harm recipe found at batch 1 within this budget'


def distil_diag(m, net, student, photos, cache, order, dev, cfg, probe_set, n_steps=N_STEPS, do_probe=True):
    """distil_v3's step loop (same order, lr_factor over len(order), AdamW betas (0.9, 0.999), no decay, clip 1.0, batch 1, implicit K and U
    depth, loss_v3) for n_steps steps with cfg's groups, learning rates, eps and autocast; then the fp32 probe (unless do_probe is False).
    The groups that do not train stay frozen and are checked unchanged. step1 holds the step-1 loss and the per-group gradient RMS before
    clipping."""
    new, old = Z.groups(student)
    pg, base, train = [], [], []
    if cfg['new']:
        pg.append(dict(params=new, lr=cfg['lr_new'])); base.append(cfg['lr_new']); train += new
    if cfg['old']:
        pg.append(dict(params=old, lr=cfg['lr_old'])); base.append(cfg['lr_old']); train += old
    frozen = [p for p in new+old if all(p is not q for q in train)]
    fsnap = [p.detach().clone() for p in frozen]; osnap = [p.detach().clone() for p in old]
    for p in train:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(pg, betas=(0.9, 0.999), eps=cfg['eps'], weight_decay=0.0)
    steps, t0 = len(order), time.time()
    run, low = [], []
    skipped = nonfinite = onehead = done = 0
    nz, g1 = None, None
    for t, (i, fl) in enumerate(order[:n_steps]):
        f = Y.lr_factor(t, steps)
        for g_, b_ in zip(opt.param_groups, base):
            g_['lr'] = b_*f
        ph = photos[i]; img = ph['image'].flip(-1) if fl else ph['image']
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=(cfg['amp'] and dev == 'cuda')):
            out = net(img[None].to(dev), num_tokens=Z.TOKENS)
        dK = X.k_depth(m, out, ph, dev, implicit=True)[0]; dU = Z.u_depth(m, out, dev, implicit=True)[0]
        loss, parts, lows = Z.loss_v3(dK, dU, *cache[i][fl])
        if loss is None:
            skipped += 1
        else:
            onehead += int(any(p is None for p in parts)); low += lows
            opt.zero_grad(set_to_none=True); loss.backward()
            if t == 0:
                def nzc(ps):
                    return sum(int(p.grad is not None and float(p.grad.norm()) > 0) for p in ps)

                def rms(ps):
                    g = [p.grad.float().pow(2).sum() for p in ps if p.grad is not None]; n = sum(p.numel() for p in ps)
                    return float(torch.sqrt(sum(g)/n)) if g else 0.0
                nz = dict(B=nzc(new[1::2]), A=nzc(new[0::2]), old=nzc(old), n_res=len(new)//2, n_old=len(old))
                g1 = dict(loss=float(loss.detach()), rms_B=rms(new[1::2]), rms_old=rms(old))
            gn = torch.nn.utils.clip_grad_norm_(train, Z.CLIP)
            if t == 0 and g1 is not None:
                g1['total_norm'] = float(gn)
            if not torch.isfinite(gn):
                nonfinite += 1; opt.zero_grad(set_to_none=True)
            else:
                opt.step(); run.append(float(loss.detach()))
        done = t+1
    sec_train = time.time()-t0
    for p in train:
        p.requires_grad_(False)
    pr50 = Z.probe(m, net, probe_set, dev) if do_probe else None
    res_norm = float(torch.sqrt(sum((q.B@q.A).float().pow(2).sum() for q in student.modules() if isinstance(q, Z.LRLinear))))
    old_rel = float(torch.sqrt(sum((p.detach()-s).float().pow(2).sum() for p, s in zip(old, osnap)))
                    / torch.sqrt(sum(s.float().pow(2).sum() for s in osnap)))
    frozen_ok = all(torch.equal(p.detach(), s) for p, s in zip(frozen, fsnap))
    return dict(cfg=cfg, steps_run=done, skipped=skipped, nonfinite=nonfinite, one_head=onehead, nonzero_grads_step1=nz, step1=g1,
                loss_mean=float(np.mean(run)) if run else None, **({} if pr50 is None else dict(probe50=pr50, gate=bool(np.isfinite(pr50) and pr50 <= TAU))),
                residual_fro=res_norm, old_rel_change=old_rel, frozen_unchanged=frozen_ok, n_frozen=len(frozen),
                sec_train=sec_train, sec=time.time()-t0)


def main(argc: int, *argv: str) -> int:
    sample, outdir = argv[1], argv[2]
    hard = float(argv[argv.index('--hard-stop-sec')+1]) if '--hard-stop-sec' in argv else 168.0
    # elapsed time counts from the job's start (passed by the sbatch script), so the preamble and imports are inside the hard stop
    t0 = float(argv[argv.index('--job-start')+1]) if '--job-start' in argv else time.time()
    os.makedirs(outdir, exist_ok=True)
    if os.path.exists(os.path.join(outdir, 'diag.json')):
        print('STOP: results already exist in the output folder; use a new folder'); return 2
    log = open(os.path.join(outdir, 'run.out.txt'), 'a')
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    vo = X.setup_paths(); S = json.load(open(sample))
    shas = dict(sample=X.sha(sample), x32b=X.sha(Z.__file__), x32=X.sha(X.__file__), x35=X.sha(Y.__file__), diag=X.sha(os.path.abspath(__file__)))
    X.say(log, f'X32b F-diagnosis start dev={dev} hard stop {hard:.0f}s from job start ({time.time()-t0:.0f}s elapsed); '
               + ' '.join(f'{k} {v}' for k, v in shas.items()))
    if (shas['sample'] != X.SAMPLE_SHA or shas['x32b'] != X32B_SHA or shas['x32'] != Z.X32_SHA or shas['x35'] != Z.X35_SHA):
        X.say(log, 'STOP G0: sample, x32b.py, x32.py or x35.py is not the frozen one'); return 3
    if dev == 'cuda':
        X.say(log, 'gpu', torch.cuda.get_device_name(0), f'{torch.cuda.get_device_properties(0).total_memory/2**30:.1f} GiB')
    m = X.load_model(vo, dev); bb = m.encoder.backbone
    assert not getattr(bb, 'chunked_blocks', False) and len(bb.blocks) == Z.N_BLOCKS
    orig = list(bb.blocks)
    snap = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}

    # photos: only the pool items the first 50 order steps use (order over all 165, as X32b) and the 20 probe photos; no held-out photo
    stub = types.ModuleType('pipeline'); stub.Sequential = stub.Parallel = stub.Buffer = lambda *a, **k: None
    sys.modules.setdefault('pipeline', stub)
    from moge.test.dataloader import EvalDataLoaderPipeline as Loader
    L = Loader(os.path.join(vo, 'data/moge_eval/KITTI'), *X.KITTI_WH, depth_unit=1.0)
    pool_places = set(S['calibration_places'])
    train_items = [dict(set='KITTI', place=f.split('/')[0], id=f) for f in L.filenames if f.split('/')[0] in pool_places]
    assert not {it['place'] for it in train_items} & set(S['held_out_places'])
    if len(train_items) != Z.N_TRAIN:
        X.say(log, f'STOP G0d: {len(train_items)} pool photos, expected {Z.N_TRAIN}'); return 3
    order = Y.train_order(len(train_items), Z.STEPS)              # X32b's order and schedule length; only its first 50 items are used
    used = sorted({i for i, _ in order[:N_STEPS]})
    photos = dict(zip(used, X.load_photos(vo, [train_items[i] for i in used])))
    prb = X.load_photos(vo, S['calibration'][:Z.N_PROBE])
    for ph in list(photos.values())+prb:                            # unlabeled: their depth truth is never used
        del ph['depth'], ph['valid']
    X.say(log, f'photos: {len(used)} pool photos for {N_STEPS} order items; probe {len(prb)}; held-out 0; {time.time()-t0:.0f}s')
    net = m.forward

    tc = time.time()
    with torch.no_grad():
        probe_set = [(ph, Z.targets(m, net(ph['image'][None].to(dev), num_tokens=Z.TOKENS), ph, dev)) for ph in prb]
        cache = {i: [None, None] for i in used}
        for i, fl in order[:N_STEPS]:
            ph = photos[i]
            cache[i][fl] = Z.targets(m, net((ph['image'].flip(-1) if fl else ph['image'])[None].to(dev), num_tokens=Z.TOKENS), ph, dev)
    X.say(log, f'teacher targets: {len(probe_set)} probe photos, {N_STEPS} order items; {time.time()-tc:.0f}s')

    # G1b: the dense student with a zero residual reproduces the full model (K and U depth, probe photo 1, fp32)
    dense = [{k: -1 for k in Z.MATS} for _ in range(Z.N_BLOCKS)]
    ph = prb[0]
    with torch.no_grad():
        out = net(ph['image'][None].to(dev), num_tokens=Z.TOKENS)
        dk, du = X.k_depth(m, out, ph, dev)[0].cpu().numpy(), Z.u_depth(m, out, dev)[0].cpu().numpy()
        bb.blocks = Z.build_student(orig, dense, {}, dev)
        out = net(ph['image'][None].to(dev), num_tokens=Z.TOKENS)
        sk, su = X.k_depth(m, out, ph, dev)[0].cpu().numpy(), Z.u_depth(m, out, dev)[0].cpu().numpy()
    bb.blocks = nn.ModuleList(orig)
    g1b = max(float(np.max(np.abs(a[np.isfinite(b) & (b > 0)]-b[np.isfinite(b) & (b > 0)])/b[np.isfinite(b) & (b > 0)])) for a, b in ((sk, dk), (su, du)))
    X.say(log, f'G1b dense student with zero residual vs full: max rel diff of K and U depth {g1b:.1e} (limit 1e-5)')
    if not g1b <= 1e-5:
        X.say(log, 'STOP G1b'); return 3

    res, longest = {}, {'bf16': 0.0, 'train': 0.0, 'probe': 0.0}
    dj = open(os.path.join(outdir, 'diag.jsonl'), 'a')

    def run(name, cfg):
        # bf16: the longest variant so far (30 s before any); fp32: the longest bf16 probe time + 50 x the measured fp32 step (v1),
        # or + 3 x the longest bf16 training time if v1 did not run
        if cfg['amp']:
            est = longest['bf16'] or 30.0
        elif 'fp32_step' in longest:
            est = longest['probe'] + N_STEPS*longest['fp32_step']
        else:
            est = longest['probe']+3*longest['train'] if longest['bf16'] else 90.0
        el = time.time()-t0
        if el + 1.2*est > hard:
            X.say(log, f'variant ({name}): not run (elapsed {el:.0f}s + 1.2 x estimate {est:.0f}s > hard stop {hard:.0f}s)')
            res[name] = dict(cfg=cfg, not_run='time'); dj.write(json.dumps(dict(variant=name, **res[name]))+'\n'); dj.flush(); return
        if dev == 'cuda':
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        st = Z.build_student(orig, dense, {}, dev); bb.blocks = st
        try:
            r = distil_diag(m, net, st, photos, cache, order, dev, cfg, probe_set)
        except torch.cuda.OutOfMemoryError:
            r = dict(cfg=cfg, not_run='out of memory')
        bb.blocks = nn.ModuleList(orig); del st
        if dev == 'cuda':
            r['peak_gib'] = torch.cuda.max_memory_allocated()/2**30
        if cfg['amp'] and 'sec' in r and r['sec'] >= longest['bf16']:
            longest.update(bf16=r['sec'], train=r['sec_train'], probe=r['sec']-r['sec_train'])
        cur = m.state_dict()
        assert all(torch.equal(cur[k].detach().cpu(), v) for k, v in snap.items()), 'original weights changed'
        res[name] = r; dj.write(json.dumps(dict(variant=name, **r))+'\n'); dj.flush()
        if 'probe50' in r:
            X.say(log, f"variant ({name}) {cfg}: F probe after {r['steps_run']} steps {r['probe50']:.6f} -> "
                       f"{'PASSES' if r['gate'] else 'FAILS'} (limit {TAU}); residual {r['residual_fro']:.4f}; old tensors moved "
                       f"{100*r['old_rel_change']:.4f}% (relative); frozen groups unchanged {r['frozen_unchanged']}; step 1 {r['step1']}; "
                       f"nonzero grads at step 1 {r['nonzero_grads_step1']}; skipped {r['skipped']}, non-finite {r['nonfinite']}; "
                       f"{r['sec']:.0f}s; peak {r.get('peak_gib', float('nan')):.2f} GiB")
        else:
            X.say(log, f'variant ({name}): {r["not_run"]}')

    for name, cfg in VARIANTS:
        run(name, cfg)
    b = best_of(res)
    if b is None:
        X.say(log, 'variant (v): not run (no variant of (i)-(iv) reached step 50)'); res['v'] = dict(not_run='no best')
    else:
        cfg_v = dict(dict(VARIANTS)[b], amp=False)
        X.say(log, f'variant (v): fp32 (autocast off, TF32 off) of ({b}), the lowest step-{N_STEPS} probe of (i)-(iv)')
        # (v1) always, if 15 s remain: one fp32 step of (v), no probe; its step-1 loss and gradient RMS are the hypothesis itself
        # (zero loss and zero gradient leave AdamW without a step), and its time sets (v)'s estimate (RULES section 2)
        if time.time()-t0+15 <= hard:
            st = Z.build_student(orig, dense, {}, dev); bb.blocks = st
            r1 = distil_diag(m, net, st, photos, cache, order, dev, cfg_v, probe_set, n_steps=1, do_probe=False)
            bb.blocks = nn.ModuleList(orig); del st
            r1['of'] = b; res['v1'] = r1; dj.write(json.dumps(dict(variant='v1', **r1), default=str)+'\n'); dj.flush()
            X.say(log, f"variant (v1) one fp32 step of ({b}): step-1 loss {r1['step1']['loss'] if r1['step1'] else None}; step 1 {r1['step1']}; "
                       f"residual after it {r1['residual_fro']:.3e}; old tensors moved {100*r1['old_rel_change']:.3e}%; {r1['sec']:.1f}s")
            longest['fp32_step'] = r1['sec_train']
        else:
            res['v1'] = dict(not_run='time'); X.say(log, 'variant (v1): not run (time)')
        run('v', cfg_v)
        res['v']['of'] = b
    v4, statement = decide(res)
    X.say(log, f'DECISION (lead\'s rule, (v) {"may" if V_CAN_BE_V4 else "may not"} be v4): {statement}')
    json.dump(dict(shas=shas, tau=TAU, n_steps=N_STEPS, v_can_be_v4=V_CAN_BE_V4, used_items=order[:N_STEPS], probe_ids=[p['id'] for p in prb],
                   g1b=g1b, variants=res, best=b, v4=v4, decision=statement, elapsed=time.time()-t0),
              open(os.path.join(outdir, 'diag.json'), 'w'), indent=1, default=str)
    X.say(log, f'X32b F-diagnosis end {time.time()-t0:.0f}s')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
