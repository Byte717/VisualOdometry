"""X23 step 1 (RULES.md section 2): MoGe-2 (moge-2-vitl-normal, X17's file, sha256 280741fd...) on X17's 40 KITTI photos, the arms of
x23_frames.py, one network pass per arm and photo, full precision. Since the G2 change (team lead, 2026-12-24; NOTES.md, "G2 in-job
reference") 10 arms go through the model (T, L, SW, MI, GR, HC, P2, P43, RC, RL; ID is input only: its input is built and G3 compares it
with T's, it gets no pass and no map), and after them, on the same photo and the same loaded network, X17's own code reruns X17's settings
T36 and Lp (X17Ref: steps.frames, steps.settings, steps.Model.__call__, steps.line; records kind 'x17ref', gate G2): 12 passes per photo,
480 in all. Runs on the cluster, one GPU, after the team lead's yes (the owner's delegation for X23); nothing is downloaded.
Per pass it stores (maps/<NN>_<arm>.npz, they stay on the cluster): the affine point map and the mask logits at half resolution (float16,
area averaging), the metric scale m; and in records.jsonl one line per photo and arm: MoGe's own U and K solves (focal, shift) and the
focal x1.10 control, infer()'s fov and its depth against (z_net + shift) m from the window solve's whole-frame shifts (G4), the frame scores
of X17 (its own `line`), the window solves (x23_solve.window_solve) on every window of the frame (L's window, HC's rows, the whole photo,
the whole frame) with v, the implied view, the shifts and the window errors e_U, e_K, e_X, v on L's window with T's mask (arms on T's
pixels; a sensitivity line), and step 0's identity repeated exactly on the full map (its mark, review round 1 R2); one input-only line for
ID (id_equals_T); and one line per X17 reference setting and camera (kind 'x17ref': setting, frame, cam, tokens, fed, hw, infer()'s fov,
fov_true and X17's line(): new, n, n_truth, old, n_old). Gates G1-G6, the determinism and cross-GPU descriptions and the identity mark are
printed at the end (x23_analyze.gates, x23_analyze.identity).
The model is loaded through models.load (depth_guard checks every map infer() returns); stored maps read back go through
depth_guard.require_saved (DEPTH_GUARD.md). The device is cuda if available, else cpu (logged with the GPU's name; torch.cuda is called only
when the device is cuda; the run start record also holds the torch and CUDA versions). Hard stop: after --hard-stop seconds (default 240)
of GPU time, the X17 reference passes included, no further pass starts; the photo in progress is not written (neither its lines nor its
maps: maps are written as .npz.part and renamed only after all the photo's lines, its reference lines included, are written); the run exits
with code 3.
usage: python x23_run.py <kitti40.json> <out dir> [--kitti <MoGe benchmark KITTI dir>] [--x17 <X17 records.jsonl>] [--hard-stop 240]
           --x17: X17's stored records (rlab7's A6000), for the cross-GPU description only (never a gate)
       python x23_run.py --dry-run <out dir> [--fake shape|camera|scene|diag|aspect] [--photos 10] [--hard-stop S]
           a fake model (no weights) that returns synthetic maps for synthetic photos; the whole program runs, records, gates, analysis
       python x23_run.py --verify <out dir>       re-read every stored map with require_saved and repeat the L-window solve at half size
                                                  (exit 5 if v moves by more than .005 or a map has no record)
The hard stop counts GPU time as the time of the network calls (one forward pass and MoGe's own infer() for U, K and the control for an
arm; one forward pass and infer() for U and K for an X17 reference setting; synchronised); the CPU solves and scores after each pass and
the time by the clock are logged. Truth is used for scoring only.
Resumable by photo (a photo's lines, arms and X17 reference, are written together when all its passes are done); RULES.md section 7 allows a
repeat only after a program error."""
import glob
import hashlib
import json
import math
import os
import sys
import time
import types
import warnings

import x23_paths

PATHS = x23_paths.setup()
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import depth_guard  # noqa: E402
import models  # noqa: E402
import steps as x17  # noqa: E402
import x23_analyze as XA  # noqa: E402
import x23_frames as XF  # noqa: E402
import x23_solve as XS  # noqa: E402

warnings.filterwarnings('ignore', message='In CPU autocast')
MODEL, REPO, WEIGHTS = 'moge2_normal', 'microsoft/moge-2-vitl-normal', x17.WEIGHTS
HERE = os.path.dirname(os.path.abspath(__file__))
INPUT_ONLY = ('ID',)                                           # built and judged on its input (G3); no pass, no map
PASS_ARMS = tuple(a for a in XF.ARMS if a not in INPUT_ONLY)    # the 10 arms fed to the model
REF_SETTINGS = ('T36', 'Lp')                                   # X17's settings rerun in the job by X17's own code (gate G2)
PASSES_PER_PHOTO = len(PASS_ARMS)+len(REF_SETTINGS)            # 12


def code_identity():
    return {os.path.basename(p): hashlib.sha256(open(p, 'rb').read()).hexdigest()[:16] for p in sorted(glob.glob(f'{HERE}/x23_*.py'))+[f'{PATHS["x17"]}/steps.py', f'{PATHS["ra"]}/models.py', f'{PATHS["ra"]}/depth_guard.py']}


def sync(dev):
    if dev == 'cuda':
        torch.cuda.synchronize()


class Net:
    """One network pass per frame: forward() is kept (X17's Model trick) and infer() runs for U, K and the x1.10 control on copies of it.
    A hook on the mask head keeps its raw output, resized to the frame exactly as forward() does, so the mask logits are stored.
    self.g is the loaded models wrapper (m, dev); X17Ref reuses it and the original bound forward self.net (no second load).
    The hook also fires during X17Ref's pass; it only sets self.low, which is cleared before each of X23's own forward passes and read right
    after it (kept_low), and X17Ref clears kept, kept_low and low again when it ends, so nothing of the reference pass reaches an arm."""
    def __init__(self, dev, fake=None):
        if fake is None:
            g = models.load(MODEL, dev); p = models.snap(REPO, '*.pt')
            assert hashlib.file_digest(open(p, 'rb'), 'sha256').hexdigest() == WEIGHTS, 'model file is not X17\'s'
            assert list(g.m.num_tokens_range) == [1200, 3600]; self.m = g.m
        else:
            self.m = fake.to(dev); g = types.SimpleNamespace(m=self.m, dev=dev)
        self.g = g; self.dev = dev; self.net = self.m.forward; self.m.forward = self.once; self.reset()
        self.m.mask_head.register_forward_hook(self._hook)

    def reset(self):
        self.kept = self.kept_low = self.low = None

    def _hook(self, mod, inp, out):
        self.low = out[-1].detach()

    def once(self, image, num_tokens):
        if self.kept is None:
            self.low = None; self.kept = self.net(image, num_tokens=num_tokens); self.kept_low = self.low
            assert self.kept_low is not None, 'the mask-head hook did not fire in X23\'s own pass'
        return {k: v.clone() for k, v in self.kept.items()}

    @torch.inference_mode()
    def __call__(self, rgb, tokens, fov, where):
        sync(self.dev); t0 = time.time()
        self.reset(); x = torch.from_numpy(np.ascontiguousarray(rgb)).to(self.dev).permute(2, 0, 1).float()/255; out = {}; h, w = rgb.shape[:2]
        for cam, v in (('U', None), ('K', fov), ('X', fov_x110(fov))):
            o = self.m.infer(x, num_tokens=tokens, fov_x=v, apply_mask=False, use_fp16=False); d = o['depth'].float().cpu().numpy(); d[~np.isfinite(d) | (d <= 0)] = np.nan
            out[cam] = depth_guard.check(d, (h, w), MODEL, where), o['mask'].cpu().numpy().astype(bool), float(np.degrees(2*np.arctan(.5/float(o['intrinsics'][0, 0]))))
        k = self.kept; lg = F.interpolate(self.kept_low.float(), (h, w), mode='bilinear', align_corners=False, antialias=False)[0, 0]
        sync(self.dev); self.seconds = time.time()-t0              # the network pass and MoGe's own infer() three times: counted as GPU time
        return out, dict(points=k['points'][0].float().cpu(), prob=k['mask'][0].float().cpu(), logits=lg.cpu(), m=float(k['metric_scale'][0]))


class X17Ref:
    """X17's own Model call (steps.Model.__call__: one forward pass kept, MoGe's infer() for U and K on copies of it, apply_mask=False,
    use_fp16=False, control=False) on the network X23 already loaded (G2, team lead 2026-12-24). The X17 Model object is made without its
    __init__ (which would load the model a second time): its g is X23's loaded models wrapper, its net the ORIGINAL bound forward, kept None.
    While the call runs, the model's forward is X17's once(); X23's wrapper (Net.once) is put back in a finally block, also if the call
    raises, and X23's cached output and hook state (Net.kept, kept_low, low) are cleared. seconds: the synchronised time of the call
    (forward and the two infer() calls), counted as GPU time and in the hard stop like an arm's pass."""
    def __init__(self, net):
        m = object.__new__(x17.Model); m.g = net.g; m.net = net.net; m.kept = None
        self.net, self.model, self.seconds = net, m, 0.

    def __call__(self, rgb, tokens, fov, where):
        n = self.net; mod = n.g.m
        sync(n.dev); t0 = time.time()
        mod.forward = self.model.once; self.model.kept = None
        try:
            out = self.model(rgb, tokens, fov, where, control=False)
        finally:
            mod.forward = n.once; self.model.kept = None; n.reset()
        sync(n.dev); self.seconds = time.time()-t0
        return out


def x17_ref_setting(ref, fx, S, s, base, where):
    """One X17 reference setting (T36 or Lp) of one photo through X17's own code: fx = steps.frames(q, loader) (the frames X23's T and L come
    from), S = steps.settings(fx) -> (frame, photo as fed, tokens), ref (X17Ref) for U and K, steps.line(d, ok, g) for the scores (no window:
    X17 scored T and L without one). Returns (rows, seconds); rows: one per camera, kind 'x17ref', with base's fields first. No timing in the
    rows, so that they repeat byte for byte."""
    f, rgb, tokens = S[s]; g, K = fx[f][1:]; fov = models.fov_from_K(K, g.shape[1])
    o = ref(rgb, tokens, fov, f'{where} {s}'); sha = hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()
    return [dict(kind='x17ref', **base, setting=s, frame=f, cam=cam, tokens=tokens, fed=list(rgb.shape[:2]), hw=list(g.shape), fov=seen, fov_true=fov, sha_fed=sha,
                 **x17.line(d, ok, g)[0]) for cam, (d, ok, seen) in o.items()], ref.seconds


def fov_x110(fov):
    """X17's control: the fov of a focal 1.10 times the true one."""
    return float(np.degrees(2*np.arctan(np.tan(np.radians(fov/2))/1.1)))


def half(t):
    """(h, w[, c]) tensor -> half resolution by area averaging, float16 numpy."""
    a = t if t.dim() == 3 else t[..., None]; h, w = a.shape[:2]
    r = F.interpolate(a.permute(2, 0, 1)[None].float(), (int(round(h/2)), int(round(w/2))), mode='area')[0].permute(1, 2, 0)
    return (r if t.dim() == 3 else r[..., 0]).numpy().astype(np.float16)


TGRID = ('T', 'SW', 'MI', 'GR', 'P2', 'P43', 'RC')   # arms fed to the model whose L window holds T's own pixels (T's mask can be laid on them)


def one_pass(net, fr, f_photo, xref, where, mask_T_win=None):
    """Run one frame; returns (record fields, maps to store, the model's mask p > .5 (h, w) bool tensor).
    mask_T_win: T's mask inside L's window (hh, ww), for the sensitivity line of review round 1 (note 2): v on L's window with T's mask in
    place of the arm's own (arms of TGRID only)."""
    rgb, g, K = fr['rgb'], fr['truth'], fr['K']; h, w = rgb.shape[:2]; fov = models.fov_from_K(K, w); t0 = time.time()
    out, raw = net(rgb, fr['tokens'], fov, where); P, prob, m = raw['points'], raw['prob'], raw['m']; M = prob > .5
    mo = {c: XS.moge_solve(P, M, None if c == 'U' else fov if c == 'K' else fov_x110(fov)) for c in 'UKX'}
    r = dict(hw=[h, w], tokens=fr['tokens'], K=[float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])], fov_true=fov, f_photo=f_photo, xref=xref,
             fov_true_ref=XS.fov_over(f_photo, xref), m=m, lnm=math.log(m), sha_image=hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest(),
             moge=dict(fov_U=mo['U']['fov'], focal_U=mo['U']['focal_n'], f_px_U=mo['U']['f_px'], shift_U=mo['U']['shift'], shift_K=mo['K']['shift'], shift_X=mo['X']['shift']),
             infer=dict(fov_U=out['U'][2], fov_K=out['K'][2], fov_X=out['X'][2]), content=np.bincount(fr['content'].ravel(), minlength=4).tolist())
    W = {}
    for name, rect in fr['windows'].items():
        u = XS.window_solve(P, M, rect, K, f_photo); k = XS.window_solve(P, M, rect, K, f_photo, K[0, 0]); x = XS.window_solve(P, M, rect, K, f_photo, 1.1*K[0, 0])
        e = {c: XS.window_error(XS.depth_from(P, s['shift'], m), g, rect) for c, s in (('U', u), ('K', k), ('X', x))}
        W[name] = dict(rect=list(rect), f_px=u['f_px'], f_orig=u['f_orig'], v=u['v'], fov=XS.fov_over(u['f_orig'], xref), fov_frame=XS.fov_over(u['f_px'], w/2), shift_U=u['shift'], shift_K=k['shift'], shift_X=x['shift'],
                       e_U=e['U'][0], e_K=e['K'][0], e_X=e['X'][0], n_truth=e['K'][1], n_solve=u['n_solve'])
    if mask_T_win is not None and 'L' in W and fr['name'] in TGRID:
        x0, y0, ww, hh = W['L']['rect']; assert tuple(mask_T_win.shape) == (hh, ww), (mask_T_win.shape, W['L']['rect'])
        Mt = M.clone(); Mt[y0:y0+hh, x0:x0+ww] = mask_T_win; W['L']['v_Tmask'] = XS.window_solve(P, Mt, W['L']['rect'], K, f_photo)['v']
    r['win'] = W
    # infer()'s depth against (z_net + shift) m. G4 (review round 1, R3) uses the window solve's own shifts on the whole frame ('rel_*', inside
    # infer()'s own mask, i.e. the depth infer() gives with its default apply_mask=True); 'rel_*_all' over every finite positive pixel and
    # 'rel_moge_*' (MoGe's solve called again here) are description.
    fe = {}; sw = dict(U=W['full']['shift_U'], K=W['full']['shift_K'], X=W['full']['shift_X'])
    for c in 'UKX':
        d = out[c][0]; ok = np.isfinite(d); inm = ok & out[c][1]
        rel = lambda sh, k: float(np.max(np.abs(XS.depth_from(P, sh, m)[k]/d[k]-1))) if k.any() else float('nan')
        fe['rel_'+c] = rel(sw[c], inm); fe['rel_'+c+'_all'] = rel(sw[c], ok); fe['rel_moge_'+c] = rel(mo[c]['shift'], ok)
        e = x17.line(d, out[c][1], g)[0]; fe['e_'+c] = e['new']; fe['n'] = e['n']
    r['frame'] = fe; r['mask_check'] = float((torch.sigmoid(raw['logits'])-prob).abs().max())
    r['ident'] = dict(D_obs=(mo['K']['shift']-mo['U']['shift'])*m, D_pred=XS.identity_full(P, M, mo['U']['shift'], mo['U']['focal_n'], m, fov), f_ratio=float(K[0, 0])/mo['U']['f_px'])
    r['time_s'] = time.time()-t0; r['gpu_s'] = net.seconds
    return r, dict(points_half=half(P), logits_half=half(raw['logits']), m=np.float32(m), hw=np.array([h, w]), K=np.asarray(K), tokens=fr['tokens']), M


def gpu_name(dev):
    """The GPU's name (review round 1, note 8); torch.cuda is called only when the device is cuda."""
    return torch.cuda.get_device_name(0) if dev == 'cuda' else dev


def say_flush(*a):
    print(*a, flush=True)


def complete(path):
    """Ids of the photos whose lines are all written: a line for every arm (ID's input-only line included) and the X17 reference lines
    (T36 and Lp, U and K). A photo's lines are written in one go, after all its passes."""
    if not os.path.exists(path):
        return set()
    need = {('arm', a) for a in XF.ARMS} | {('ref', s, c) for s in REF_SETTINGS for c in 'UK'}; have = {}
    for r in (json.loads(x) for x in open(path) if x.strip()):
        if 'arm' in r:
            have.setdefault(r['id'], set()).add(('arm', r['arm']))
        elif r.get('kind') == 'x17ref':
            have.setdefault(r['id'], set()).add(('ref', r['setting'], r['cam']))
    return {i for i, h in have.items() if need <= h}


def run(entries, get_instance, loader, out, net, dev, hard_stop, say=say_flush, x17_records=None):
    """The whole of step 1. entries: cohort entries (index, source, scene, hw, rgb_sha256); get_instance(entry) -> the loader's reading.
    Per photo: the 10 arms of PASS_ARMS (one pass each), ID's input-only line, then X17's reference settings T36 and Lp through X17's own code
    on the same network (X17Ref, gate G2): 12 passes. The hard stop is checked before every pass, the reference passes included.
    x17_records: X17's stored records (rlab7), for the cross-GPU description only (not a gate)."""
    os.makedirs(f'{out}/maps', exist_ok=True); path = f'{out}/records.jsonl'
    done = complete(path); gpu = gpu_name(dev); ref = X17Ref(net)
    with open(path, 'a') as f:
        f.write(json.dumps(dict(run='start', time=time.strftime('%Y-%m-%dT%H:%M:%S%z'), device=dev, gpu=gpu, torch=torch.__version__, cuda=torch.version.cuda, cv2_standin=PATHS['cv2_standin'],
                                code=code_identity(), hard_stop=hard_stop, arms_fed=list(PASS_ARMS), input_only=list(INPUT_ONLY), x17_reference=list(REF_SETTINGS),
                                passes_per_photo=PASSES_PER_PHOTO, done_before=len(done)))+'\n')
    say(f'device {dev}, GPU {gpu}, torch {torch.__version__}, CUDA {torch.version.cuda}')
    say(f'passes per photo: {len(PASS_ARMS)} arms ({", ".join(PASS_ARMS)}) + {len(REF_SETTINGS)} X17 reference ({", ".join(REF_SETTINGS)}, X17\'s own code, same network) = '
        f'{PASSES_PER_PHOTO}; ID is input only (no pass, no map); {PASSES_PER_PHOTO*len(entries)} passes for {len(entries)} photos; hard stop {hard_stop:g} s of passes, the reference included')
    for p in glob.glob(f'{out}/maps/*.npz.part'):     # left by a photo that was never finished (this run's own temporary files)
        os.remove(p)
    cache = {}; t0 = time.time(); used = used_ref = 0.; per_photo = []; n_pass = 0

    def stop(n, i, nxt, parts):
        msg = (f'HARD STOP: {used:.1f} s of network passes used ({used_ref:.1f} s of them the X17 reference; limit {hard_stop:g} s), {time.time()-t0:.0f} s by the clock; '
               f'next pass {nxt}; photo {n} ({i}) not written')
        say(msg)
        for p in parts:                                 # the unfinished photo leaves no map (review round 1, note 1)
            os.remove(p)
        with open(path, 'a') as f:
            f.write(json.dumps(dict(run='STOPPED', reason=msg, pass_seconds=used, ref_pass_seconds=used_ref, passes=n_pass, photos=len(per_photo), time=time.strftime('%Y-%m-%dT%H:%M:%S%z')))+'\n')
        return 3

    for n, e in enumerate(entries):
        i = e['source']
        if i in done:
            continue
        q = get_instance(e); H, W = q['image'].shape[:2]; same = [H, W] == list(e['hw']) and hashlib.sha256(q['image'].tobytes()).hexdigest() == e['rgb_sha256']
        j, flag = XF.donor_index(entries, n); dsrc = entries[j]['source']
        if dsrc not in cache:
            cache[dsrc] = x17.frames(get_instance(entries[j]), loader)['T'][0]
        Fr = XF.build(q, loader, dict(T=cache[dsrc], id=dsrc, flag=flag)); f_photo = float(Fr['_photo']['K'][0, 0]); xref = Fr['L']['rgb'].shape[1]/2*f_photo/float(Fr['L']['K'][0, 0])
        base = dict(id=i, idx=n, scene=e['scene'], day=e['scene'][:10]); rows, parts = [], []; mT = None; k = 0
        for a in XF.ARMS:
            fr = Fr[a]
            if a in INPUT_ONLY:                         # ID: input only (G3 judged on the input); no pass, no map
                rows.append(base | dict(arm=a, input_only=True, same_pixels=bool(same), donor=fr.get('donor'), donor_flag=fr.get('donor_flag'), donor_resized=fr.get('donor_resized'), device=dev, gpu=gpu,
                                        hw=list(fr['rgb'].shape[:2]), sha_image=hashlib.sha256(np.ascontiguousarray(fr['rgb']).tobytes()).hexdigest(),
                                        id_equals_T=bool(fr['rgb'].dtype == Fr['T']['rgb'].dtype and np.array_equal(fr['rgb'], Fr['T']['rgb']))))
                continue
            if used > hard_stop:
                return stop(n, i, f'arm {a}', parts)
            r, mp, M = one_pass(net, fr, f_photo, xref, f'{i} {a}', mT); used += r['gpu_s']; k += 1; n_pass += 1
            if a == 'T':
                x0, y0, ww, hh = fr['windows']['L']; mT = M[y0:y0+hh, x0:x0+ww].clone()
            r = base | dict(arm=a, same_pixels=bool(same), donor=fr.get('donor'), donor_flag=fr.get('donor_flag'), donor_resized=fr.get('donor_resized'), device=dev, gpu=gpu) | r
            p = f'{out}/maps/{n:02d}_{a}.npz.part'
            with open(p, 'wb') as fh:
                np.savez_compressed(fh, id=i, arm=a, **mp)
            rows.append(r); parts.append(p)
        fx = Fr['_photo']['x17']; S = x17.settings(fx)   # X17's frames of this photo (the ones X23's T and L are) and its settings
        for s in REF_SETTINGS:                          # gate G2: X17's own code on the same photo and network, after X23's arms
            if used > hard_stop:
                return stop(n, i, f'X17 reference {s}', parts)
            rr, sec = x17_ref_setting(ref, fx, S, s, base | dict(device=dev, gpu=gpu), i); used += sec; used_ref += sec; k += 1; n_pass += 1
            rows += rr
        with open(path, 'a') as f:                      # all the photo's lines, the reference lines included, in one write
            f.write(''.join(json.dumps(x)+'\n' for x in rows))
        for p in parts:                                 # maps get their final names only after the photo's lines are written
            os.replace(p, p[:-len('.part')])
        per_photo.append(k)
        if n % 5 == 0:
            say(f'{n+1} photos, {round(time.time()-t0)} s by the clock, {used:.1f} s in the network passes ({used_ref:.1f} s of them the X17 reference), {n_pass} passes')
    with open(path, 'a') as f:
        f.write(json.dumps(dict(run='DONE', seconds=time.time()-t0, pass_seconds=used, ref_pass_seconds=used_ref, passes=n_pass, photos=len(per_photo), passes_per_photo=sorted(set(per_photo))))+'\n')
    say(f'DONE {round(time.time()-t0)} s by the clock, {used:.1f} s in the network passes ({used_ref:.1f} s of them the X17 reference; hard stop {hard_stop:g} s); '
        f'{n_pass} passes for {len(per_photo)} photos: ' + ('/'.join(str(x) for x in sorted(set(per_photo))) or '0') + f' per photo ({len(PASS_ARMS)} arms + {len(REF_SETTINGS)} X17 reference)')
    ids, drives, days, by = XA.table(XA.load(path))
    say('\ngates from the stored records (x23_analyze.gates):')
    G = XA.gates(ids, by, XA.load_ref(path), x17_records, expect=len(entries), say=say, runs=XA.load_runs(path))
    XA.identity(ids, by, drives, days, say=say)
    return 0 if all(g for g, _ in G.values()) else 4


def verify(out, say=say_flush, tol=.005):
    """Re-read every stored map: require_saved on the half-size U depth; repeat the window solve on L's window at half size (RULES section 2
    as review round 1 proposes it, R6: within .005 of the full-size v). Maps with no record (none should exist) are counted and skipped.
    ID is input only and has no map (none is expected); the records of arms fed to the model that have no map are counted and printed."""
    R = {(r['idx'], r['arm']): r for r in XA.load(f'{out}/records.jsonl')}; worst = 0.; n = 0; orphan = []; seen = set()
    for p in sorted(glob.glob(f'{out}/maps/*.npz')):
        n_, a = os.path.basename(p)[:-4].split('_', 1); r = R.get((int(n_), a))
        if r is None or r.get('input_only'):
            orphan.append(os.path.basename(p)); continue
        seen.add((int(n_), a))
        z = np.load(p); P = z['points_half'].astype(np.float32); hw = tuple(z['hw'])
        depth_guard.require_saved((P[..., 2]+r['moge']['shift_U'])*float(z['m']), hw, MODEL, p)
        w = r['win'].get('L')
        if w is not None:
            k = P.shape[0]/hw[0]; fx, fy, cx, cy = r['K']; K = np.array([[fx*k, 0, cx*k], [0, fy*k, cy*k], [0, 0, 1]]); x0, y0, ww, hh = w['rect']
            rect = (int(round(x0*k)), int(round(y0*k)), int(round(ww*k)), int(round(hh*k))); o = XS.window_solve(P, z['logits_half'].astype(np.float32) > 0, rect, K, r['f_photo'])
            worst = max(worst, abs(o['v']-w['v']))
        n += 1
    nomap = sorted(k for k, r in R.items() if not r.get('input_only') and k not in seen)
    say(f'{n} stored maps read back through depth_guard.require_saved; L-window v at half size against full size: largest difference {worst:.4f} '
        f'({"within" if worst <= tol else "NOT within"} {tol}); {len(orphan)} map files without a record' + (f' (skipped: {orphan[:4]})' if orphan else '')
        + f'; {len(nomap)} records of arms fed to the model without a map' + (f' ({nomap[:4]})' if nomap else '') + '; ID is input only (no map expected)')
    return n, worst, orphan


# ---------------------------------------------------------------- dry run: synthetic photos and a fake model (no weights)

PERIODS = [8., 13., 21.]                       # side stripes (camera / scene cue) in the green channel, pixels
SCENE_P = [0, 0, 1, 2, 0, 0, 1, 0, 1, 2]        # 'scene' mode: period index of dry photo k, chosen so that every SW donor has another period
RULER, F0 = 8.0, 718.                          # blue channel ruler period in photo pixels; the fake's focal for an unscaled photo
DRY_DAYS = [('2011_09_26_drive_0001', 0), ('2011_09_29_drive_0071', 1), ('2011_09_26_drive_0002', 0), ('2011_09_26_drive_0003', 0), ('2011_09_30_drive_0016', 2),
            ('2011_09_26_drive_0001', 0), ('2011_09_26_drive_0004', 0), ('2011_09_29_drive_0071', 1), ('2011_09_30_drive_0018', 2), ('2011_09_26_drive_0005', 0)]
CAMS = [((375, 1242), (721.5377197265625, 721.5377197265625, 609.559326171875, 172.85400390625)), ((374, 1238), (718.3350830078126, 718.3350830078125, 600.3890991210938, 181.51220703125)),
        ((370, 1226), (707.0911865234375, 707.0911865234375, 601.8873291015625, 183.1104125976562))]


def fake_photo(k, cam, scene_period=None):
    """Synthetic street photo k: red encodes the true depth (ln scale 2..80 m) of a ground plane 1.65 m below and facades 5-9 m to the side;
    green: smooth texture, stripes of one period beyond .33 of the width from the centre (the side cue), a 24 px patch at the centre whose
    level codes k; blue: a ruler of period 8 px. Stripe period: the camera's (scene_period) or, if None, the photo's own (SCENE_P). Returns the loader's instance (truth on 20% of the pixels)."""
    (H, W), K = CAMS[cam]; rng = np.random.default_rng(100+k); y, x = np.mgrid[:H, :W].astype(np.float64); u = (x+.5-K[2])/K[0]; v = (y+.5-K[3])/K[1]
    lat = 5+4*rng.random(); Z = np.minimum(np.where(v > .004, 1.65/np.maximum(v, 1e-9), np.inf), np.where(np.abs(u) > .01, lat/np.maximum(np.abs(u), 1e-9), np.inf)); Z = np.clip(np.minimum(Z, 60), 2.5, 79)
    R = np.round(255*np.log(Z/2)/np.log(40)); P = PERIODS[SCENE_P[k % len(SCENE_P)]] if scene_period is None else scene_period
    G = 120+40*np.sin(x/90+k)*np.cos(y/70)+np.where(np.abs(x+.5-W/2) > .33*W, 55*np.sin(2*np.pi*x/P), 0); c = (np.abs(x+.5-W/2) < 12) & (np.abs(y+.5-H/2) < 12); G[c] = 20+8*k
    B = 128+60*np.sin(2*np.pi*x/RULER); rgb = np.clip(np.stack([R, G, B], -1), 0, 255).astype(np.uint8)
    q = XF.synthetic_instance(k, (H, W), K, .2, Z, rgb); q['filename'] = f'{DRY_DAYS[k % len(DRY_DAYS)][0]}/image_02/{k:010d}'
    return q


def _amp(rows, periods, band=.04):
    """Stripe amplitude in a block of rows (rows x columns): per row, linear trend removed, the amplitude at each period within +-band;
    averaged over rows (insensitive to the slight tilt of the turned frames), largest over the periods. Returns {period: amplitude}."""
    p = np.asarray(rows, np.float64); x = np.arange(p.shape[1])-(p.shape[1]-1)/2; p = p-p.mean(1, keepdims=True); p = p-np.outer(p@x/(x@x), x)
    out = {}
    for P in periods:
        e = np.exp(-2j*np.pi*np.outer(x, 1/(P*np.linspace(1-band, 1+band, 17))))
        out[P] = float((np.abs(p@e)*2/p.shape[1]).mean(0).max())
    return out


class FakeHead(nn.Module):
    def forward(self, x):
        return [x]


class FakeMoGe(nn.Module):
    """Stands in for MoGeModel (MoGe's own infer() is used unchanged): forward(image, num_tokens) gives an affine point map that is exactly a
    pinhole view at the fake's focal of the depth read from the red channel, a mask (logits through a head, so the hook works) and m.
    The fake's focal in frame pixels is F0 x (ruler period seen / 8), i.e. it follows the frame's pixel size like a network that reads
    content, times a planted factor: 'shape': (aspect / 3.312)^.12 (v linear in ln(aspect)); 'camera': exp(-.12) when no side stripes of
    any known period are seen; 'scene': exp(-.12) when the stripes of this photo's own period (coded by the centre patch) are not seen.
    Content-blind modes (review round 1, B1 and B4; the ruler is not read): 'diag': the focal is 1.0 x the half diagonal of the frame fed
    (a constant in MoGe's own unit); 'aspect': the focal is 1.13 x half diagonal x (aspect / 3.312)^-.54 (an aspect law in MoGe's unit,
    fitted by the reviewer to X17's cut). Small per-photo noise from the centre patch code."""
    num_tokens_range = [1200, 3600]
    from moge.model.v2 import MoGeModel as _M
    infer = _M.infer

    def __init__(self, mode, kappa=.12):
        super().__init__(); self.w = nn.Parameter(torch.zeros(1)); self.mask_head = FakeHead(); self.mode, self.kappa = mode, kappa

    @property
    def dtype(self):
        return self.w.dtype

    @property
    def device(self):
        return self.w.device

    def cue(self, img, code):
        H, W = img.shape[1:]; g = img[1, H//4:3*H//4].cpu().numpy().astype(np.float64); s = int(.15*W)
        per = PERIODS if self.mode == 'camera' else [PERIODS[SCENE_P[code % len(SCENE_P)]]]
        return float(np.mean([max(_amp(b, per).values()) for b in (g[:, :s], g[:, W-s:])]) > 15)

    def forward(self, image, num_tokens):
        img = image[0].float()*255; H, W = img.shape[1:]; code = int(round((float(img[1, H//2-6:H//2+6, W//2-6:W//2+6].median())-20)/8))
        noise = .004*(((code*37) % 11)-5)/5; nd = (H*H+W*W)**.5/2
        if self.mode in ('diag', 'aspect'):            # content-blind: the focal follows the frame's size only
            f = (1.0*nd if self.mode == 'diag' else 1.13*nd*((W/H)/3.312)**-.54)*math.exp(noise)
        else:
            b = img[2, H//4:3*H//4, W//4:3*W//4].mean(0).cpu().numpy().astype(np.float64); b -= b.mean(); n = 1 << 16; sp = np.abs(np.fft.rfft(b*np.hanning(len(b)), n)); fq = np.fft.rfftfreq(n)
            sel = (fq > 1/(RULER*1.15)) & (fq < 1/(RULER*.85)); j = np.flatnonzero(sel)[np.argmax(sp[sel])]; a, c, d = np.log(sp[j-1:j+2]); j = j+.5*(a-d)/(a-2*c+d); scale = 1/(j/n)/RULER
            lnf = (self.kappa*math.log((W/H)/3.312) if self.mode == 'shape' else -self.kappa*(1-self.cue(img, code)))+noise
            f = F0*scale*math.exp(lnf)
        Z = 2*torch.exp(img[0]/255*math.log(40)); m0 = 6+.3*code; s0 = .4
        yy, xx = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32), indexing='ij')
        P = torch.stack([Z*(xx+.5-W/2)/f, Z*(yy+.5-H/2)/f, Z], -1)/m0; P[..., 2] -= s0
        low = torch.full((1, 1, H//4+1, W//4+1), 6.); low[:, :, :max(1, (H//4+1)//30)] = -6.
        lg = F.interpolate(self.mask_head(low)[-1], (H, W), mode='bilinear', align_corners=False, antialias=False)
        return dict(points=P[None].to(image.device), mask=lg[:, 0].sigmoid().to(image.device), metric_scale=torch.tensor([m0], device=image.device))


def dry_entries(n, scene_mode=False):
    E, Q = [], {}
    for k in range(n):
        scene, cam = DRY_DAYS[k % len(DRY_DAYS)]; q = fake_photo(k, cam, None if scene_mode else PERIODS[cam])
        E.append(dict(index=k, source=q['filename'], scene=scene, hw=list(q['image'].shape[:2]), K_pixels=list(CAMS[cam][1]), rgb_sha256=hashlib.sha256(q['image'].tobytes()).hexdigest())); Q[q['filename']] = q
    return E, Q


def x17_reference(entries, Q, loader, mode, dev):
    """X17-format records for T36 and Lp made by X17's own Model call and `line` on a separate copy of the fake, before the run: in the dry
    run they stand in for X17's stored records from rlab7 (the cross-GPU description, not a gate). G2 uses the in-job reference instead."""
    m = x17.Model.__new__(x17.Model); fake = FakeMoGe(mode).to(dev); m.g = types.SimpleNamespace(m=fake, dev=dev); m.net = fake.forward; m.kept = None; fake.forward = m.once; rows = []
    for e in entries:
        fr = x17.frames(Q[e['source']], loader)
        for s, f, t in (('T36', 'T', x17.LONG), ('Lp', 'L', XF.tokens_like_T(fr['L'][0].shape[:2], fr['W'][0].shape[:2]))):
            rgb, g, K = fr[f]; fov = models.fov_from_K(K, g.shape[1])
            for cam, (d, ok, seen) in m(rgb, t, fov, f'{e["source"]} {s}').items():
                rows.append(dict(id=e['source'], scene=e['scene'], setting=s, frame=f, cam=cam, hw=list(g.shape), tokens=t, fov=seen, fov_true=fov, **x17.line(d, ok, g)[0]))
    return rows


def dry_run(out, mode='shape', photos=10, hard_stop=1e9, say=say_flush):
    dev = x23_paths.device(); say(f'DRY RUN: fake model ({mode}), synthetic photos, no weights; device {dev}')
    E, Q = dry_entries(photos, mode == 'scene'); L = XF.synthetic_loader(); os.makedirs(out, exist_ok=True)
    ref = x17_reference(E, Q, L, mode, dev); open(f'{out}/x17_reference.jsonl', 'w').writelines(json.dumps(r)+'\n' for r in ref)
    code = run(E, lambda e: {k: (v.copy() if hasattr(v, 'copy') else v) for k, v in Q[e['source']].items()}, L, out, Net(dev, FakeMoGe(mode)), dev, hard_stop, say, ref)
    if code == 3:
        return code, None
    vr = verify(out, say); path = f'{out}/records.jsonl'; desc = {}
    ids, drives, days, by = XA.table(XA.load(path)); G = XA.gates(ids, by, XA.load_ref(path), ref, expect=photos, say=lambda *a: None, runs=XA.load_runs(path), desc=desc)
    idn = XA.identity(ids, by, drives, days, say=lambda *a: None)
    res = XA.run(XA.estimands(ids, by), ids, drives, days, all(g for g, _ in G.values()), say, sw_other=XA.sw_other_day(ids, by))
    return code, dict(gates=G, g2_desc=desc, identity=idn, verify=vr, **res)


def main(argc: int, *argv: str) -> int:
    a = list(argv[1:]); opt = {}
    for k in ('--kitti', '--x17', '--hard-stop', '--fake', '--photos'):
        if k in a:
            j = a.index(k); opt[k] = a[j+1]; del a[j:j+2]
    hs = float(opt.get('--hard-stop', 240))
    if a[0] == '--dry-run':
        return dry_run(a[1], opt.get('--fake', 'shape'), int(opt.get('--photos', 10)), float(opt.get('--hard-stop', 1e9)))[0]
    if a[0] == '--verify':
        n, worst, orphan = verify(a[1]); return 0 if worst <= .005 and not orphan else 5
    if PATHS['cv2_standin']:
        print('refused: OpenCV is missing and the local stand-in is active; a real run needs the real cv2'); return 2
    import prep_mogeeval as pm
    dev = x23_paths.device(); print('device', dev, '| torch', torch.__version__, flush=True)
    entries = json.load(open(a[0]))['domains']['kitti']['entries']; assert len(entries) == 40
    L = pm.EvalDataLoaderPipeline(opt.get('--kitti', x17.KITTI), 750, 375); at = {s: i for i, s in enumerate(L.filenames)}
    ref = [json.loads(x) for x in open(opt['--x17'])] if '--x17' in opt else None
    return run(entries, lambda e: L._load_instance(at[e['source']]), L, a[1], Net(dev), dev, hs, x17_records=ref)


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
