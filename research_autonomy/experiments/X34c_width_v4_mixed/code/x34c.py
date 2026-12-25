"""X34c: X34's frozen W-F (mask and KITTI mean compensation, as X34b used it) trained with recipe v4 on a mixed indoor and outdoor calibration
pool, judged on X34b's six-set held-out with X34b's mark. RULES.md is the specification.
Recipe v4 = X32b's recipe v3 with variant (ii) of the X32b F-diagnosis (509f189): only the 10 small pretrained tensors of each block
(norms, biases, LayerScales) train, at 3e-5; the residual factors stay frozen with B = 0, so they are inert. Everything else is v3:
both depth heads (K and U) with the implicit shift gradient, loss_v3, x35's order and schedule over 1300 steps, AdamW, clip 1.0, batch 1,
bf16 autocast in the network, the fp32 probe and the 50-step do-no-harm gate.
Reused unchanged (verbatim copies next to this file, sha256 checked): x32b.py (X32b, 823def9: groups, build_student, LRLinear, loss_v3,
targets, probe, u_depth, teacher_cache_v3, gate_ok), x34b.py (X34b, 181ff89: read_whole, interleave, gpu_metrics, Runner, SIZE, SETS),
x34_copy.py (X34: prune_block, prune_masks), x32.py / x32_copy.py (X32: k_depth, load_model, setup_paths), x35.py (train_order, lr_factor).
usage (cluster): python x34c.py <sample_b.json> <wf_mask.npz> <X34b records.jsonl> <out dir> [--hard-stop-min 45] [--job-start <unix s>]
                 [--smoke]   (smoke: gates, timings and memory only; no loss, probe value, gate outcome or metric is printed)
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import x32b as Z  # noqa: E402   X32b's frozen job (823def9), verbatim
import x34b as B  # noqa: E402   X34b's frozen job (181ff89), verbatim
X, Y, W34 = Z.X, Z.Y, B.Z     # x32.py, x35.py, x34_copy.py

SHAS = {'x32b.py': '06a956787c88ac807dc1c417a9629f256ff4b764a3aae491c6ed818f545f27e7',
        'x34b.py': 'efd01d477fbabfa00edeb08b813b1a6e69ef386782f2794640a43e643d72ae81',
        'x32.py': '377f11dd06c504a2c252078290c23bab1b0328b3fb5c929cd3c8113750d48f28',
        'x32_copy.py': '377f11dd06c504a2c252078290c23bab1b0328b3fb5c929cd3c8113750d48f28',
        'x34_copy.py': '812e486758cd483bf894d30d89c88e52843490c940d313018cfdc7760aa74591',
        'x35.py': '7552274f13c29a9547723de5cc8a7d3c57225490cf93c9f22dbecbadf0fab439'}
SAMPLE_B_SHA = 'b4acc0c22ea1c3f5614e5f0cf685fb71bcdeeb708469ff6fb3cc9316e2b766f9'
MASK_SHA = 'c26a1c894a810753a8a7e7a1f521ad0ead3872c343364b065d3744aaecdc1db3'
X34B_RECORDS_SHA = 'cae86263a762ea826234288a8c4b4869472679f0787ac6493d72989ed692e5bf'     # X34b results/main1/records.jsonl (013103c)
LR_OLD, EPS = 3e-5, 1e-8                  # v4: norms, biases, LayerScales at 3e-5 (X32b F-diagnosis variant (ii)); Adam eps as v3
STEPS, CLIP, GATE_STEP, TAU = Z.STEPS, Z.CLIP, Z.GATE_STEP, Z.TAU_FULL      # 1300, 1.0, 50, 1e-3 (as v3)
POOL_SETS = ('KITTI', 'NYUv2', 'DDAD')    # X34b's dev pool without its DIODE photos (their scenes are in the DIODE test; RULES section 2)
N_POOL, N_PROBE = 48, 20
ZEROED = 75589656                         # entries X34's W-F zeroes (X34, X34b G1)
ARM = 'W-F+v4'
G2_TOL = 1e-4
PASS1_PER_STEP = 2.8      # smoke1 (RTX A4000): pass 1 took 1.4 s a photo (two arms) against 0.50 s a training step; used by the time guard


# ---------------------------------------------------------------- pure parts
def pool_items(dev_pool):
    """The training pool: X34b's dev pool without DIODE, in round robin over KITTI, NYUv2 and DDAD (stored order inside each source).
    The first N_PROBE items are the probe photos (7 KITTI, 7 NYUv2, 6 DDAD)."""
    lists = [[it for it in dev_pool if it['set'] == s] for s in POOL_SETS]; out = []
    for i in range(max(len(v) for v in lists)):
        out += [v[i] for v in lists if i < len(v)]
    return out


def dense_ranks(n=Z.N_BLOCKS):
    return [{k: -1 for k in Z.MATS} for _ in range(n)]


def masked_blocks(orig, MK):
    """Copies of the blocks with X34's W-F applied, block by block as x34b.apply_mask does: the removed heads and units zeroed, their KITTI
    calibration means folded into the next existing bias. The originals are not touched."""
    out = []
    with torch.no_grad():
        for b, blk in enumerate(orig):
            nb = copy.deepcopy(blk)
            W34.prune_block(nb, np.flatnonzero(MK['keep_heads'][b]), np.flatnonzero(MK['keep_units'][b]),
                            torch.from_numpy(MK['mu_proj'][b]), torch.from_numpy(MK['mu_fc2'][b]))
            out.append(nb)
    return out


def zero_count(blocks, MK):
    """The number of removed entries (x34_copy.prune_masks); stops if any of them is not exactly zero."""
    nz = 0
    for b, blk in enumerate(blocks):
        M = W34.prune_masks(blk, np.flatnonzero(MK['keep_heads'][b]), np.flatnonzero(MK['keep_units'][b]))
        assert all(not bool(t[~mk].any()) for t, mk in M), f'block {b}: a removed entry is not zero'
        nz += sum(int((~mk).sum()) for _, mk in M)
    return nz


def residual_inert(student):
    """True if every residual B is exactly zero (the residual then adds exactly 0)."""
    return all(not bool(q.B.any()) for q in student.modules() if isinstance(q, Z.LRLinear))


def export(student, plain):
    """Copies the student's 10 trained small tensors of each block into the plain (masked) blocks; the residual must still be inert."""
    assert residual_inert(student), 'residual B is not zero'
    with torch.no_grad():
        for sb, pb in zip(student, plain):
            for name in sorted(Z.OLD_NAMES):
                pb.get_parameter(name).copy_(sb.get_parameter(name))


def small_state(student):
    return {f'{b}.{name}': blk.get_parameter(name).detach().cpu().clone() for b, blk in enumerate(student) for name in sorted(Z.OLD_NAMES)}


# ---------------------------------------------------------------- training (recipe v4)
def distil_v4(m, net, student, photos, cache, order, dev, log, tag, out_jsonl, probe_set, tau=None, stop_after=None, quiet=False):
    """Recipe v4: x32b.distil_v3's loop with only the small pretrained tensors training (variant (ii) of the F-diagnosis): AdamW (0.9, 0.999),
    eps 1e-8, no decay, lr 3e-5 with x35's warm-up and cosine over len(order) steps; clip 1.0 over the trained tensors; batch 1; bf16
    autocast in the network, fp32 implicit K and U depth and loss_v3. The residual factors stay frozen (checked unchanged). The probe runs at
    step 0, after GATE_STEP steps (gate: <= step 0, or <= tau for the full-model control; training stops there if it fails) and at the end.
    quiet (smoke): no loss, probe or gate outcome is printed or returned."""
    new, old = Z.groups(student)
    fsnap = [p.detach().clone() for p in new]
    for p in old:
        p.requires_grad_(True)
    opt = torch.optim.AdamW([dict(params=old, lr=LR_OLD)], betas=(0.9, 0.999), eps=EPS, weight_decay=0.0)
    steps = len(order)
    if dev == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    tq = time.time(); pr = {'0': Z.probe(m, net, probe_set, dev)}; probe_sec = time.time()-tq
    gate, t0 = None, time.time()
    run, runK, runU, low = [], [], [], []
    skipped = nonfinite = onehead = done = 0
    gn, nz = torch.tensor(float('nan')), None
    for t, (i, fl) in enumerate(order):
        f = Y.lr_factor(t, steps)
        opt.param_groups[0]['lr'] = LR_OLD*f
        ph = photos[i]; img = ph['image'].flip(-1) if fl else ph['image']
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=(dev == 'cuda')):
            out = net(img[None].to(dev), num_tokens=Z.TOKENS)
        dK = X.k_depth(m, out, ph, dev, implicit=True)[0]; dU = Z.u_depth(m, out, dev, implicit=True)[0]
        loss, parts, lows = Z.loss_v3(dK, dU, *cache[i][fl])
        if loss is None:
            skipped += 1
        else:
            onehead += int(any(p is None for p in parts)); low += lows
            opt.zero_grad(set_to_none=True); loss.backward()
            if t == 0:
                nz = dict(old=sum(int(p.grad is not None and float(p.grad.norm()) > 0) for p in old), n_old=len(old),
                          new_with_grad=sum(int(p.grad is not None) for p in new))
            gn = torch.nn.utils.clip_grad_norm_(old, CLIP)
            if not torch.isfinite(gn):
                nonfinite += 1; opt.zero_grad(set_to_none=True)
            else:
                opt.step(); run.append(float(loss.detach()))
                runK.append(float(parts[0].detach()) if parts[0] is not None else float('nan'))
                runU.append(float(parts[1].detach()) if parts[1] is not None else float('nan'))
        done = t+1
        if done == GATE_STEP:
            pr['50'] = Z.probe(m, net, probe_set, dev); gate = Z.gate_ok(pr['0'], pr['50'], tau)
            if quiet:
                gate = None
            else:
                X.say(log, f'gate {tag}: do-no-harm {"PASSES" if gate else "FAILS (recipe harms)"} (probe step 0 {pr["0"]:.6f}, '
                           f'step {GATE_STEP} {pr["50"]:.6f}, limit {"step 0" if tau is None else tau})')
        if out_jsonl is not None and (done % 50 == 0 or done == steps) and not quiet:
            rec = dict(arm=tag, step=done, loss_mean_last50=float(np.mean(run[-50:])) if run else None,
                       lossK_last50=float(np.nanmean(runK[-50:])) if runK else None, lossU_last50=float(np.nanmean(runU[-50:])) if runU else None,
                       grad_norm=float(gn), lr_old=LR_OLD*f, below_eps_frac=float(np.mean(low[-100:])) if low else None,
                       skipped=skipped, nonfinite=nonfinite, one_head=onehead, sec=round(time.time()-t0, 1))
            out_jsonl.write(json.dumps(rec)+'\n'); out_jsonl.flush()
        if (gate is False) or (stop_after is not None and done >= stop_after):
            break
    sec_train = time.time()-t0
    if gate is not False and stop_after is None:
        pr['end'] = Z.probe(m, net, probe_set, dev)
    for p in old:
        p.requires_grad_(False)
    frozen_ok = all(torch.equal(p.detach(), s) for p, s in zip(new, fsnap)) and residual_inert(student)
    peak = torch.cuda.max_memory_allocated()/2**30 if dev == 'cuda' else float('nan')
    X.say(log, f'distil {tag}: {done} of {steps} steps in {sec_train:.0f}s; skipped {skipped}, non-finite {nonfinite}, one head {onehead}; '
               f'nonzero grads at step 1 {nz}; residual frozen and zero {frozen_ok}; peak {peak:.2f} GiB' + ('' if quiet else f'; probe {pr}'))
    return dict(steps=steps, steps_run=done, skipped=skipped, nonfinite=nonfinite, one_head=onehead, sec=time.time()-t0, sec_train=sec_train,
                probe_sec=probe_sec, step_sec=(sec_train-(probe_sec if done >= GATE_STEP else 0.0))/max(1, done),
                gate=gate, probe=(None if quiet else pr), nonzero_grads_step1=nz, residual_frozen_zero=frozen_ok, peak_gib=peak)


# ---------------------------------------------------------------- job
def rel_diff(a, b):
    ok = np.isfinite(b) & (b > 0)
    return float(np.max(np.abs(a[ok]-b[ok])/b[ok]))


def main(argc: int, *argv: str) -> int:
    sample, maskp, recp, outdir = argv[1:5]
    hard = float(argv[argv.index('--hard-stop-min')+1]) if '--hard-stop-min' in argv else 45.0
    t0 = float(argv[argv.index('--job-start')+1]) if '--job-start' in argv else time.time()     # the hard stop counts from the job's start
    smoke = '--smoke' in argv
    os.makedirs(outdir, exist_ok=True)
    if os.path.exists(os.path.join(outdir, 'records.jsonl')) or os.path.exists(os.path.join(outdir, 'done.json')):
        print('STOP: results already exist in the output folder; use a new folder'); return 2
    log = open(os.path.join(outdir, 'run.out.txt'), 'a'); say = lambda *a: X.say(log, *a)  # noqa: E731
    dev = 'cuda'; torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    vo = X.setup_paths(); sys.path[:0] = [f'{vo}/code/ra']
    import prep_mogeeval as pm
    shas = {f: X.sha(os.path.join(HERE, f)) for f in SHAS}
    say(f'X34c start smoke={smoke} hard stop {hard:.0f} min from job start ({time.time()-t0:.0f}s elapsed); x34c.py {X.sha(os.path.abspath(__file__))}; '
        f'sample_b {X.sha(sample)}; mask {X.sha(maskp)}; X34b records {X.sha(recp)}; ' + ' '.join(f'{k} {v[:8]}' for k, v in shas.items()))
    if shas != SHAS or X.sha(sample) != SAMPLE_B_SHA or X.sha(maskp) != MASK_SHA or X.sha(recp) != X34B_RECORDS_SHA:
        say('STOP G0: a frozen input differs'); return 3
    cap = torch.cuda.get_device_capability(0)
    say('gpu', torch.cuda.get_device_name(0), f'{torch.cuda.get_device_properties(0).total_memory/2**30:.1f} GiB, compute capability {cap}')
    if cap[0] < 8 or not torch.cuda.is_bf16_supported():
        say('STOP G0c: the card has no native bf16, which recipe v4 assumes (review finding 1)'); return 3
    S = json.load(open(sample)); MK = dict(np.load(maskp))
    R34 = {}
    for line in open(recp):
        r = json.loads(line); R34.setdefault(r['arm'], {})[(r['set'], r['id'])] = r
    m = X.load_model(vo, dev); bb = m.encoder.backbone; net = m.forward
    assert not getattr(bb, 'chunked_blocks', False) and len(bb.blocks) == Z.N_BLOCKS
    orig = list(bb.blocks)
    snap = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}

    def check_orig():
        bb.blocks = nn.ModuleList(orig)
        cur = m.state_dict()
        assert list(bb.blocks) == orig and all(torch.equal(cur[k].detach().cpu(), v) for k, v in snap.items()), 'original weights changed'

    # G1: W-F rebuilt from the frozen mask zeroes exactly X34's count
    wfb = masked_blocks(orig, MK); nz = zero_count(wfb, MK)
    say(f'G1 W-F rebuilt: zeroed entries {nz} (X34: {ZEROED}); heads kept {int(MK["keep_heads"].sum())}, units kept {int(MK["keep_units"].sum())}')
    if nz != ZEROED:
        say('STOP G1'); return 3
    check_orig()

    L = {s: pm.EvalDataLoaderPipeline(f'{vo}/data/moge_eval/{s}', *B.SIZE[s]) for s in B.SETS+('KITTI',)}
    test = {s: S['test'][s][:3] for s in B.SETS} if smoke else S['test']
    order_t = B.interleave(test)

    def metrics_of(ph):
        rr = B.Runner(m, dev)
        try:
            x = torch.from_numpy(ph['rgb']).to(dev).permute(2, 0, 1).float()/255; g = torch.from_numpy(ph['depth']).to(dev)
            o = rr(x, ph['K'], ph['rgb'].shape[1]); return {c: B.gpu_metrics(o[c], g) for c in 'UK'}
        finally:
            m.__dict__.pop('forward', None)          # the class's forward again (Runner patched an instance attribute)

    # G2: on the first test photo of each set, the full model and the untrained W-F reproduce X34b's own records (U and K AbsRel)
    worst, cnt = 0.0, 0
    for item in order_t[:len(B.SETS)]:
        ph = B.read_whole(L[item['set']], item['set'], item)
        for arm, blocks in (('full', orig), ('W-F', wfb)):
            bb.blocks = nn.ModuleList(blocks); mt = metrics_of(ph); ref = R34[arm][(item['set'], item['id'])]
            for c in 'UK':
                worst = max(worst, abs(mt[c]['absrel']-ref[f'{c}_absrel'])); cnt += 1
    check_orig()
    say(f'G2 full and untrained W-F against X34b\'s records on {len(B.SETS)} test photos (one per set): {cnt} values, max |d AbsRel| {worst:.1e} '
        f'(limit {G2_TOL:.0e})')
    if cnt != 4*len(B.SETS) or not worst <= G2_TOL:
        say('STOP G2'); return 3

    # the training pool (X34b's dev pool without DIODE; whole photos, true camera; no depth truth is kept) and the probe photos
    pool = pool_items(S['dev_pool'])
    test_places = {(s, it['place']) for s in B.SETS for it in S['test'][s]}
    if len(pool) != N_POOL or {(it['set'], it['place']) for it in pool} & test_places or any(it['set'] == 'DIODE' for it in pool):
        say('STOP G0d: the training pool is not the frozen one'); return 3
    photos = []
    for it in pool:
        w = B.read_whole(L[it['set']], it['set'], it); Ww = w['rgb'].shape[1]
        photos.append(dict(it, image=torch.from_numpy(w['rgb']).permute(2, 0, 1).float()/255, fov=math.degrees(2*math.atan(Ww/(2*float(w['K'][0, 0]))))))
        del w
    prb = photos[:N_PROBE]
    say(f'pool {len(photos)} photos {dict((s, sum(p["set"] == s for p in photos)) for s in POOL_SETS)}; probe {len(prb)} '
        f'{dict((s, sum(p["set"] == s for p in prb)) for s in POOL_SETS)}; sizes {sorted({tuple(p["image"].shape[1:]) for p in photos})}; '
        f'{time.time()-t0:.0f}s')

    # G1k: written-out K and U depth equal infer()'s on probe photo 1 (full model)
    ph = prb[0]
    with torch.no_grad():
        out = net(ph['image'][None].to(dev), num_tokens=Z.TOKENS)
        dk, du = X.k_depth(m, out, ph, dev)[0].cpu().numpy(), Z.u_depth(m, out, dev)[0].cpu().numpy()
        ik = m.infer(ph['image'].to(dev), num_tokens=Z.TOKENS, fov_x=ph['fov'], apply_mask=False, use_fp16=False)['depth'].cpu().numpy()
        iu = m.infer(ph['image'].to(dev), num_tokens=Z.TOKENS, fov_x=None, apply_mask=False, use_fp16=False)['depth'].cpu().numpy()
    g1k = [rel_diff(dk, ik), rel_diff(du, iu)]
    say(f'G1k written-out depth vs infer on probe photo 1, max rel diff: K {g1k[0]:.2e}, U {g1k[1]:.2e} (limit 1e-4)')
    if not max(g1k) <= 1e-4:
        say('STOP G1k'); return 3

    tc = time.time()
    probe_set = [(p, c[0]) for p, c in zip(prb, Z.teacher_cache_v3(m, net, prb, dev, flips=(0,)))]
    cache = Z.teacher_cache_v3(m, net, photos, dev)
    say(f'teacher targets: {len(probe_set)} probe photos, {len(cache)} pool photos x 2; {time.time()-tc:.0f}s')

    def depth_pair(blocks):
        bb.blocks = blocks
        with torch.no_grad():
            o = net(ph['image'][None].to(dev), num_tokens=Z.TOKENS)
            return X.k_depth(m, o, ph, dev)[0].cpu().numpy(), Z.u_depth(m, o, dev)[0].cpu().numpy()

    # G1b: the dense students with a zero residual reproduce their plain models (F: full; W-F: untrained W-F) on probe photo 1
    wk, wu = depth_pair(nn.ModuleList(wfb))
    stF = Z.build_student(orig, dense_ranks(), {}, dev); fk, fu = depth_pair(stF)
    stW = Z.build_student(wfb, dense_ranks(), {}, dev); sk, su = depth_pair(stW)
    del stW; check_orig()
    for blk in wfb:                               # the plain masked blocks wait on the CPU until the trained tensors are copied in
        blk.cpu()
    torch.cuda.empty_cache()
    g1b = dict(F=max(rel_diff(fk, dk), rel_diff(fu, du)), WF=max(rel_diff(sk, wk), rel_diff(su, wu)))
    say(f'G1b dense student with zero residual vs its plain model, max rel diff of K and U depth: F {g1b["F"]:.1e}, W-F {g1b["WF"]:.1e} (limit 1e-5)')
    if not max(g1b.values()) <= 1e-5:
        say('STOP G1b'); return 3

    order = Y.train_order(len(photos), STEPS)
    tj = None if smoke else open(os.path.join(outdir, 'train.jsonl'), 'a')
    info = dict(smoke=smoke, gpu=torch.cuda.get_device_name(0), g1=nz, g1k=g1k, g1b=g1b, g2=worst, pool=[p['id'] for p in photos],
                probe=[p['id'] for p in prb], steps=STEPS, lr_old=LR_OLD, eps=EPS, gate_step=GATE_STEP, tau_full=TAU)

    def write_done(d):
        tmp = os.path.join(outdir, 'done.json.tmp'); json.dump(d, open(tmp, 'w')); os.replace(tmp, os.path.join(outdir, 'done.json'))

    # the full-model control F: v4 for its 50 gate steps from a perfect start (limit tau)
    bb.blocks = stF
    info['F'] = distil_v4(m, net, stF, photos, cache, order, dev, log, 'F', tj, probe_set, tau=TAU, stop_after=GATE_STEP, quiet=smoke)
    del stF; check_orig(); torch.cuda.empty_cache()
    harmed = info['F']['gate'] is False
    if harmed:
        say('F FAILS its do-no-harm gate: NOT READ (recipe harms); W-F+v4 runs its 50 gate steps only and nothing is evaluated')

    # time guard (review finding 2): W-F's 1300 steps and 3 probes, plus half of pass 1, must fit inside the hard stop; else NOT DECIDED
    est = (STEPS*info['F']['step_sec'] + 3*info['F']['probe_sec'] + 0.5*len(order_t)*PASS1_PER_STEP*info['F']['step_sec'])/60
    say(f"time guard: {(time.time()-t0)/60:.1f} min elapsed; projected training plus half of pass 1 {est:.1f} min (step {info['F']['step_sec']:.2f}s, "
        f"probe {info['F']['probe_sec']:.1f}s); hard stop {hard:.0f} min")
    if not smoke and not harmed and (time.time()-t0)/60 + est > hard:
        write_done(dict(info, completed=False, evaluated=False, stopped='time guard', seconds=time.time()-t0))
        say('STOP: the projection does not fit the hard stop; W-F+v4 is not trained (NOT DECIDED)'); return 3

    # W-F + v4 (built from the plain masked blocks on the CPU; the trained small tensors are copied into them afterwards)
    stW = Z.build_student(wfb, dense_ranks(), {}, dev); bb.blocks = stW
    tr = distil_v4(m, net, stW, photos, cache, order[:20] if smoke else order, dev, log, ARM, tj, probe_set,
                   stop_after=(20 if smoke else (GATE_STEP if harmed else None)), quiet=smoke)
    info[ARM] = tr
    pth = os.path.join(outdir, 'trained_small_tensors.pt'); torch.save(small_state(stW), pth); info[ARM]['trained_sha256'] = X.sha(pth)
    read = smoke or (tr['gate'] is True and not harmed)
    if not read:
        del stW; check_orig()
        write_done(dict(info, completed=True, evaluated=False, pass1_done=0, seconds=time.time()-t0))
        say(f'{ARM}: {"F failed" if harmed else "its own gate FAILS (recipe harms)"}; nothing evaluated; X34c end {time.time()-t0:.0f}s')
        return 0

    # G4: the trained W-F keeps every removed entry at zero, its residual stays inert, and the exported plain model equals the student
    export(stW, wfb)
    for blk in wfb:
        blk.to(dev)
    try:
        nz2 = zero_count(wfb, MK)
    except AssertionError as e:                   # a removed entry became non-zero: STOP G4 below (review finding 4)
        say(f'G4: {e}'); nz2 = -1
    tk, tu = depth_pair(stW); ek, eu = depth_pair(nn.ModuleList(wfb))
    g4 = max(rel_diff(ek, tk), rel_diff(eu, tu))
    del stW; check_orig(); torch.cuda.empty_cache()
    info['g4'] = dict(zeroed=nz2, export_rel_diff=g4, residual_frozen_zero=tr['residual_frozen_zero'])
    say(f'G4 trained W-F: zeroed entries {nz2} (limit {ZEROED}, every removed entry 0); residual frozen and zero {tr["residual_frozen_zero"]}; '
        f'exported plain model vs student, max rel diff of K and U depth {g4:.1e} (limit 1e-5)')
    if nz2 != ZEROED or not tr['residual_frozen_zero'] or not g4 <= 1e-5:
        say('STOP G4'); write_done(dict(info, completed=False, evaluated=False, stopped='G4', seconds=time.time()-t0)); return 3
    del cache, probe_set; torch.cuda.empty_cache()     # the teacher targets are not needed in pass 1 (review finding 8)
    bb.blocks = nn.ModuleList()
    mT = copy.deepcopy(m)                         # the non-block part only; the trained blocks are put in
    check_orig(); mT.encoder.backbone.blocks = nn.ModuleList(wfb)
    for q in mT.parameters():
        q.requires_grad_(False)

    # pass 1: the full model and W-F+v4 on every test photo in X34b's frozen order (records flushed after every photo)
    rec = open(os.devnull if smoke else os.path.join(outdir, 'records.jsonl'), 'w'); stopped = False     # a smoke run keeps no metric
    models = {'full': m, ARM: mT}; runners = {a: B.Runner(mm, dev) for a, mm in models.items()}; done1 = 0; ta = time.time()
    with ThreadPoolExecutor(4) as ex:
        for k in range(0, len(order_t), 8):
            if (time.time()-t0)/60 > hard:
                say(f'HARD STOP in pass 1 after {done1} photos'); stopped = True; break
            for ph_ in ex.map(lambda it: B.read_whole(L[it['set']], it['set'], it), order_t[k:k+8]):
                x = torch.from_numpy(ph_['rgb']).to(dev).permute(2, 0, 1).float()/255; g = torch.from_numpy(ph_['depth']).to(dev)
                for a, rr in runners.items():
                    o = rr(x, ph_['K'], ph_['rgb'].shape[1]); mt = {c: B.gpu_metrics(o[c], g) for c in 'UK'}
                    rec.write(json.dumps(dict(arm=a, set=ph_['set'], id=ph_['id'], place=ph_['place'],
                                              **{f'{c}_{q}': v for c in 'UK' for q, v in mt[c].items()}))+'\n')
                rec.flush(); done1 += 1
            if k % 200 == 0:
                say(f'pass 1 (full, {ARM}): {done1}/{len(order_t)} photos, {time.time()-ta:.0f}s')
    for a in runners:
        models[a].__dict__.pop('forward', None)
    write_done(dict(info, completed=True, evaluated=True, stopped_by_time=stopped, photos=len(order_t), pass1_done=done1,
                    per_set_total={s: len(v) for s, v in test.items()}, pass1_sec=time.time()-ta, seconds=time.time()-t0))
    say(f'pass 1 done: {done1}/{len(order_t)} photos in {time.time()-ta:.0f}s; X34c end {time.time()-t0:.0f}s')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
