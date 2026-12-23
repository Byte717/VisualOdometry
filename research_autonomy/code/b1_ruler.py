"""Block B1, the inserted ruler: an image editor adds one standing adult or one free-standing door to a photo, and the ensemble's own geometry at the object's feet says how tall that object is.
c = median over valid inserts of ln(true height / measured height); covered = at least 3 valid inserts. Truth is never read here; step `check` scores only the debug set.
Three validity levels are stored for every insert, so any of them can be recounted without a GPU (step `recount`): `literal` = found, whole, plane at the foot point no steeper than 50 degrees; `first` = literal and the base-in-view test of the first
delivery; `valid` = first and `stand`, added 2026-12-23 before any scoring because doors behind a sofa, a lamp arm or a shoulder had passed: the foot point is on the object's own outline, on a surface seen from above, with no break in depth.

usage: python b1_ruler.py fetch                                    download the pinned weights
       python b1_ruler.py dbg <vo dir> <out dir> [far]             debug panel (ARKitScenes, TUM; not on the Block B panel) in the blind format, with its truth in a separate file
       python b1_ruler.py edit <panel dir> <work dir> [--stage1] [--part=0/2] [--n=5] [--area=1048576]    4 seeds x 2 objects per image, one picture each (resumable)
       python b1_ruler.py measure <panel dir> <work dir> <out jsonl> [--stage1] [--n=5] [--draw=20] [--dev=cuda]   register, detect, segment, measure (resumable per image)
       python b1_ruler.py recount <out jsonl> <new jsonl> <valid|first|literal> [person|door]   the same measurements under another validity level, or one object only; no truth, no GPU
       python b1_ruler.py check <debug dir> '<out jsonl glob>'     error of the source against the debug truth
"""
import collections
import glob
import json
import math
import os
import sys
import time
import traceback

import cv2
import numpy as np

FREE = f"/freespace/local/{os.environ.get('USER', '')}/b1"
REPO = {'Qwen/Qwen-Image-Edit-2511': ('6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9', ['*.json', '*.txt', '*.jinja', 'text_encoder/*', 'vae/*', 'LICENSE*', 'README.md']),
        'lightx2v/Qwen-Image-Edit-2511-Lightning': ('107d238d68b8387e32843d0b4a2e24ceb0d3ad86', ['qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_4steps_v1.0.safetensors', 'README.md']),
        'IDEA-Research/grounding-dino-base': ('12bdfa3120f3e7ec7b434d90674b3396eccf88eb', ['*.json', '*.txt', 'model.safetensors', 'README.md']),
        'facebook/sam2.1-hiera-large': ('665f8e2ad61cf5f53d65644ff27c8ee525124610', ['*.json', 'model.safetensors', 'README.md'])}
SIZE = {'person': 1.70, 'door': 2.03}
ASK = {'person': 'Add one standing adult person to this photo. The person stands upright on the floor or ground where they fit naturally, fully visible from head to feet. Keep everything else in the photo exactly unchanged, with the same camera view and framing.',
       'door': 'Add one standard interior door, closed, in its door frame, standing upright and free on the floor or ground where it fits naturally, fully visible from top to bottom. Keep everything else in the photo exactly unchanged, with the same camera view and framing.'}
SEEDS = (0, 1, 2, 3)
GAP, CAM, STEP = .04, .25, .2      # limits of `gap` and `stand`


def opt(argv, k, d):
    return next((type(d)(a[len(k)+3:]) for a in argv if a.startswith(f'--{k}=')), d)


def path(repo):
    from huggingface_hub import snapshot_download
    return snapshot_download(repo, revision=REPO[repo][0], allow_patterns=REPO[repo][1], max_workers=4)


def fetch():
    for r in REPO:
        for k in range(20):
            try:
                t = time.time(); p = path(r); n = sum(os.path.getsize(f) for f in glob.glob(p+'/**', recursive=True) if os.path.isfile(f)); print(r, REPO[r][0], round(n/1e9, 2), 'GB', round(time.time()-t), 's', flush=True); break
            except Exception as e:
                print('retry', r, k, type(e).__name__, str(e)[:200], flush=True); time.sleep(60)


def dbg(vo, out, far):
    """30 images: the middle frame of each of 20 ARKitScenes videos and 10 TUM frames. With `far`: 10 more, from the 10 videos where the ensemble sees most floor beyond 2 m the frame that shows most of it, because most middle frames are close-ups without room for a standing object. No truth is used in the choice."""
    import b_panel
    os.makedirs(out, exist_ok=True); L, T = [], []
    for d, res, maps, n in (('g2/arkv', 'g2/arkv', 'g2/arkv', 1), ('tumref', 'tumref', 'dry/tumref', 10)):
        P = {m: {r['id']: r for r in map(json.loads, open(f'{vo}/results/{res}/{m}.jsonl')) if r['reg'] == 'U'} for m in b_panel.ENS}; by = collections.defaultdict(list); [by[r['scene']].append(r) for r in map(json.loads, open(f'{vo}/data/{d}/index.jsonl'))]
        if far:
            def md(r):
                z = np.exp(np.mean([np.log(cv2.resize(np.load(f"{vo}/results/{maps}/maps/{m}_U/{r['id'].replace('/', '__')}.npy").astype(np.float32), (64, 64), interpolation=cv2.INTER_NEAREST)) for m in b_panel.ENS], 0)); t = np.tan(np.radians(P['unik3d'][r['id']]['fov'])/2); y, x = np.mgrid[:64, :64]/31.5-1; p = np.stack([x*t*z, y*t*z, z], -1); n = np.cross(p[1:, :-1]-p[:-1, :-1], p[:-1, 1:]-p[:-1, :-1]); a = abs(n[..., 1])/(np.linalg.norm(n, axis=-1)+1e-9); return float(((a > .77) & (y[:-1, :-1] > 0) & (z[:-1, :-1] > 2)).mean())
            q = {s: max((md(r), r['id']) for r in by[s]) for s in by} if n == 1 else {}; by = {s: [r for r in by[s] if r['id'] == q[s][1]] for s in sorted(q, key=lambda s: -q[s][0])[:10]}
        for s in sorted(by):
            for r in ([by[s][len(by[s])//2]] if n == 1 else b_panel.even(by[s], n)):
                fn = r['id'].replace('/', '__'); z = np.load(f"{vo}/data/{d}/{r['npz']}"); w = z['rgb'].shape[1]; M = [np.load(f'{vo}/results/{maps}/maps/{m}_U/{fn}.npy').astype(np.float32) for m in b_panel.ENS]; hs, ws = M[0].shape
                with np.errstate(divide='ignore', invalid='ignore'):
                    lz = np.mean([np.log(cv2.resize(m, (ws, hs), interpolation=cv2.INTER_NEAREST)) for m in M], 0)
                g = cv2.resize(z['depth'], (ws, hs), interpolation=cv2.INTER_NEAREST); v = (g > 0) & np.isfinite(g) & np.isfinite(lz); f = float(np.exp(np.mean([np.log(w/2/np.tan(np.radians(P[m][r['id']]['fov'])/2)) for m in b_panel.ENS])))
                np.savez_compressed(f'{out}/{fn}.npz', rgb=z['rgb'], logz=lz.astype(np.float16), f=f); L.append(dict(id=r['id'], family=r['family'], scene=s, half='debug', stage1=True, npz=fn+'.npz', hw=list(z['rgb'].shape[:2])))
                T.append(dict(id=r['id'], e_ens=float(np.median(lz[v]-np.log(g[v]))), n=int(v.sum()), ln_f=float(np.log(f/z['K'][0, 0]))))
    open(f'{out}/index.jsonl', 'w').writelines(json.dumps(r)+'\n' for r in L); open(f'{out}/truth.jsonl', 'w').writelines(json.dumps(r)+'\n' for r in T); print('debug panel', collections.Counter(r['family'] for r in L), 'ensemble median |e|', np.median([abs(t['e_ens']) for t in T]))


def canvas(rgb, area):
    """Photo scaled (one factor, no stretch) so its long side is a multiple of 32 and its area is about `area`, short side mirrored out to the next multiple of 32. Returns picture, scale, x and y offset: canvas = photo*s + offset."""
    h, w = rgb.shape[:2]; L = max(h, w); s = 32*round(L*math.sqrt(area/(h*w))/32)/L; hs, ws = round(h*s), round(w*s); H, W = math.ceil(hs/32)*32, math.ceil(ws/32)*32; py, px = (H-hs)//2, (W-ws)//2
    q = cv2.resize(rgb, (ws, hs), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    return cv2.copyMakeBorder(q, py, H-hs-py, px, W-ws-px, cv2.BORDER_REFLECT_101), s, px, py


def rows(panel, argv):
    R = [json.loads(x) for x in open(f'{panel}/index.jsonl')]; R = [r for r in R if r['stage1']] if '--stage1' in argv else R
    if '--stage1' not in argv and any(r['half'] == 'judge' for r in R):
        raise SystemExit('the Block B panel may only be run with --stage1')
    n = opt(argv, 'n', 10**6); R = [R[i] for i in sorted(set(np.linspace(0, len(R)-1, n).round().astype(int)))] if n < len(R) else R
    i, k = map(int, opt(argv, 'part', '0/1').split('/')); return R[i::k]


def editor(qw, dt, dev='cuda'):
    """The Lightning authors' own fp8 transformer (LoRA already merged, one scale per row) in the diffusers class. Each float8 weight is widened to bf16 only while its layer runs. The time-modulation layers are a third of the weights but see
    nothing except the step's time embedding, and the four steps are the same for every picture: their outputs are computed once per step and kept, the weights stay in main memory. That is what makes 1 MP fit in 22 GB."""
    import torch
    from accelerate import init_empty_weights
    from diffusers import QwenImageTransformer2DModel
    from safetensors import safe_open
    step = [None]

    class Fp8(torch.nn.Module):
        def __init__(s, w, k, b, keep):
            super().__init__(); s.keep, s.got = keep, {}; c = (lambda x: x) if keep else (lambda x: x.to(dev)); s.w, s.k, s.b = c(w), c(k.to(dt)), c(b.to(dt))

        def forward(s, x):
            if not s.keep:
                return torch.nn.functional.linear(x, s.w.to(dt)*s.k, s.b)
            if step[0] not in s.got:
                s.got[step[0]] = torch.nn.functional.linear(x, s.w.to(dev).to(dt)*s.k.to(dev), s.b.to(dev))
            return s.got[step[0]]
    with init_empty_weights():
        m = QwenImageTransformer2DModel.from_config(json.load(open(f'{qw}/transformer/config.json')))
    p = glob.glob(path('lightx2v/Qwen-Image-Edit-2511-Lightning')+'/*fp8*.safetensors')[0]; mods = dict(m.named_modules())
    with safe_open(p, 'pt') as F:
        K = set(F.keys()); used = set()
        for k in sorted(K):
            if k.endswith('.weight_scale'):
                n = k[:-13]; par, leaf = n.rsplit('.', 1); q = Fp8(F.get_tensor(n+'.weight'), F.get_tensor(k), F.get_tensor(n+'.bias'), '_mod.' in n); used |= {k, n+'.weight', n+'.bias'}; setattr(mods[par], leaf, q) if not leaf.isdigit() else mods[par].__setitem__(int(leaf), q)
        for k in sorted(K-used):
            n, leaf = k.rsplit('.', 1); mods[n]._parameters[leaf] = torch.nn.Parameter(F.get_tensor(k).to(dev, dt), requires_grad=False)
    left = [n for n, x in m.named_parameters() if x.is_meta]; assert not left, left[:5]
    m.register_forward_pre_hook(lambda mod, a, kw: step.__setitem__(0, round(float(kw['timestep'][0]), 5)), with_kwargs=True); return m.eval()


def edit(panel, work, argv):
    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler, QwenImageEditPlusPipeline
    from diffusers.pipelines.qwenimage import pipeline_qwenimage_edit_plus as pm
    from PIL import Image
    R = rows(panel, argv); area = opt(argv, 'area', 1024*1024); os.makedirs(f'{work}/edit', exist_ok=True); os.makedirs(f'{work}/emb', exist_ok=True); qw = path('Qwen/Qwen-Image-Edit-2511')
    out = lambda r, o, s: f"{work}/edit/{r['npz'][:-4]}__{o}_{s}.jpg"; emb = lambda r, o: f"{work}/emb/{r['npz'][:-4]}__{o}.pt"
    todo = [r for r in R if any(not os.path.exists(out(r, o, s)) for o in ASK for s in SEEDS)]; print('images', len(R), 'to do', len(todo), flush=True)
    sch = FlowMatchEulerDiscreteScheduler.from_config(dict(base_image_seq_len=256, base_shift=math.log(3), invert_sigmas=False, max_image_seq_len=8192, max_shift=math.log(3), num_train_timesteps=1000, shift=1.0, shift_terminal=None, stochastic_sampling=False, time_shift_type='exponential', use_beta_sigmas=False, use_dynamic_shifting=True, use_exponential_sigmas=False, use_karras_sigmas=False))      # the LoRA authors' settings: fixed shift of 3
    need = [(r, o) for r in todo for o in ASK if not os.path.exists(emb(r, o))]
    if need:                       # the 16 GB text encoder runs alone, then leaves the card
        t = time.time(); p = QwenImageEditPlusPipeline.from_pretrained(qw, transformer=None, scheduler=sch, torch_dtype=torch.bfloat16); p.text_encoder.to('cuda'); print('text encoder loaded', round(time.time()-t), 's', flush=True); t = time.time()
        for r, o in need:
            im = Image.fromarray(canvas(np.load(f"{panel}/{r['npz']}")['rgb'], area)[0]); cw, ch = pm.calculate_dimensions(pm.CONDITION_IMAGE_SIZE, im.width/im.height)
            with torch.inference_mode():
                e, m = p.encode_prompt(prompt=ASK[o], image=[p.image_processor.resize(im, ch, cw)], device='cuda', num_images_per_prompt=1, max_sequence_length=1024)
            torch.save((e.cpu().clone(), None if m is None else m.cpu().clone()), emb(r, o)+'.tmp'); os.replace(emb(r, o)+'.tmp', emb(r, o))
        print('embedded', len(need), round((time.time()-t)/len(need), 2), 's each', flush=True); del p; import gc; gc.collect(); torch.cuda.empty_cache()
    t = time.time(); p = QwenImageEditPlusPipeline.from_pretrained(qw, transformer=None, text_encoder=None, scheduler=sch, torch_dtype=torch.bfloat16); p.transformer = editor(qw, torch.bfloat16); p.vae.to('cuda'); p.set_progress_bar_config(disable=True)
    print('editor loaded', round(time.time()-t), 's', 'GB', round(torch.cuda.memory_allocated()/1e9, 2), flush=True); t0 = time.time(); n = bad = 0
    for i, r in enumerate(todo):
        im = canvas(np.load(f"{panel}/{r['npz']}")['rgb'], area)[0]; H, W = im.shape[:2]; pm.VAE_IMAGE_SIZE = W*H; assert pm.calculate_dimensions(W*H, W/H) == (W, H)       # stops the pipeline from stretching the photo
        for o in ASK:
            e, m = torch.load(emb(r, o))
            for s in SEEDS:
                if os.path.exists(out(r, o, s)):
                    continue
                try:
                    q = p(image=[Image.fromarray(im)], prompt_embeds=e.to('cuda'), prompt_embeds_mask=None if m is None else m.to('cuda'), height=H, width=W, num_inference_steps=4, true_cfg_scale=1.0, generator=torch.Generator('cuda').manual_seed(s), max_sequence_length=1024).images[0]
                    q.save(out(r, o, s)+'.tmp', 'JPEG', quality=95); os.replace(out(r, o, s)+'.tmp', out(r, o, s)); n += 1
                except Exception as x:
                    bad += 1; print('FAIL', r['id'], o, s, type(x).__name__, str(x)[:200], flush=True); torch.cuda.empty_cache()
        if i % 5 == 0 or i == len(todo)-1:
            print('edit', i+1, '/', len(todo), r['id'], (W, H), 'edits', n, 'failed', bad, round((time.time()-t0)/max(n, 1), 1), 's/edit', 'peak GB', round(torch.cuda.max_memory_allocated()/1e9, 1), flush=True)
    print('DONE edit', n, 'failed', bad, round(time.time()-t0), 's', flush=True)


class Eyes:
    """Grounding DINO box, then a SAM 2.1 mask for it."""
    def __init__(self, dev='cuda'):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, Sam2Model, Sam2Processor
        self.t, self.dev = torch, dev; a, b = path('IDEA-Research/grounding-dino-base'), path('facebook/sam2.1-hiera-large'); self.dp = AutoProcessor.from_pretrained(a); self.d = AutoModelForZeroShotObjectDetection.from_pretrained(a).to(self.dev).eval(); self.sp = Sam2Processor.from_pretrained(b); self.s = Sam2Model.from_pretrained(b).to(self.dev).eval()

    def look(self, rgb, word, k=8):
        with self.t.inference_mode():
            q = self.dp(images=rgb, text=f'a {word}.', return_tensors='pt').to(self.dev); o = self.dp.post_process_grounded_object_detection(self.d(**q), q['input_ids'], threshold=.25, text_threshold=.2, target_sizes=[rgb.shape[:2]])[0]
            i = o['scores'].argsort(descending=True)[:k]; B, S = o['boxes'][i].cpu(), o['scores'][i].cpu().numpy()
            if not len(B):
                return []
            q = self.sp(images=rgb, input_boxes=[B.tolist()], return_tensors='pt').to(self.dev); m = self.s(**q, multimask_output=False); m = self.sp.post_process_masks(m.pred_masks.cpu(), q['original_sizes'].cpu())[0][:, 0].numpy().astype(bool)
        return [(b.numpy(), float(s), x) for b, s, x in zip(B, S, m)]

    def feet(self, rgb, m):
        """Are the feet in view? Looks for a shoe or foot in the lowest third of a person: a small box that ends where the person's mask ends. Furniture in front of the legs leaves none, and then the lowest visible pixel is not a contact point."""
        y, x = np.nonzero(m); y0, y1, x0, x1 = y.min(), y.max(), x.min(), x.max(); h = y1-y0; k = max(8, round(.12*h)); a, b, c, d = max(0, y1-h//3), min(len(m), y1+k), max(0, x0-k), min(m.shape[1], x1+k); q = rgb[a:b, c:d]; s = max(1, 400/max(q.shape[:2])); q = cv2.resize(q, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        with self.t.inference_mode():
            i = self.dp(images=q, text='a shoe. a foot.', return_tensors='pt').to(self.dev); o = self.dp.post_process_grounded_object_detection(self.d(**i), i['input_ids'], threshold=.2, text_threshold=.15, target_sizes=[q.shape[:2]])[0]
        B = o['boxes'].cpu().numpy()/s; return [round(float(p), 2) for p, g in zip(o['scores'].cpu().numpy(), B) if g[3]-g[1] < .2*h and abs(g[3]+a-y1) < .05*h]


def register(a, b):
    """Similarity that takes picture b (edited) onto picture a (input), from SIFT matches; the inserted object has no match in a and drops out in RANSAC. Returns 2x3 matrix, inlier count, inlier residual in pixels."""
    ga, gb = (cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in (a, b)); f = cv2.SIFT_create(6000, contrastThreshold=.02); (ka, da), (kb, db) = f.detectAndCompute(ga, None), f.detectAndCompute(gb, None)
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return None, 0, None
    m = [p[0] for p in cv2.BFMatcher().knnMatch(db, da, k=2) if len(p) == 2 and p[0].distance < .75*p[1].distance]
    if len(m) < 8:
        return None, len(m), None
    B, A = np.float32([kb[x.queryIdx].pt for x in m]), np.float32([ka[x.trainIdx].pt for x in m]); M, i = cv2.estimateAffinePartial2D(B, A, method=cv2.RANSAC, ransacReprojThreshold=3, maxIters=5000, confidence=.999)
    if M is None or i.sum() < 8:
        return None, 0 if i is None else int(i.sum()), None
    i = i[:, 0] > 0; return M, int(i.sum()), float(np.median(np.linalg.norm(B[i]@M[:, :2].T+M[:, 2]-A[i], axis=1)))


def changed(a, b, ok):
    """Per-pixel change between input and registered output after a per-channel gain and offset, in grey levels, lightly blurred."""
    a, b = (cv2.GaussianBlur(x, (0, 0), 2).astype(np.float32) for x in (a, b)); d = np.zeros(a.shape[:2], np.float32)
    for c in range(3):
        x, y = b[..., c][ok][::7], a[..., c][ok][::7]; k = np.ones(len(x), bool)
        for _ in range(4):
            p = np.polyfit(x[k], y[k], 1); r = abs(np.polyval(p, x)-y); k = r <= np.percentile(r, 70)
        d = np.maximum(d, abs(np.polyval(p, b[..., c])-a[..., c]))
    return d


def ends(m, obj):
    """Top and bottom pixel of a mask's largest piece. Person: highest row, and the middle of the lowest 3% of rows. Door: median edges of the middle fifth of its columns, so a door seen at an angle is measured along its centre line."""
    n, l, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8)); m = l == 1+np.argmax(st[1:, 4])
    if obj == 'door':              # the hull, because SAM may return the frame without the leaf
        q = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]; k = np.zeros(m.shape, np.uint8); cv2.fillConvexPoly(k, cv2.convexHull(np.vstack(q)), 1); m = k > 0
    y, x = np.nonzero(m); y0, y1 = y.min(), y.max()
    if obj == 'person':
        k = y >= y1-.03*(y1-y0); t = y <= y0+.03*(y1-y0); return (float(np.median(x[t])), float(y0)), (float((x[k].min()+x[k].max())/2), float(y1+1)), m
    c = np.arange(round(np.percentile(x, 40)), round(np.percentile(x, 60))+1); e = np.array([(np.nonzero(m[:, i])[0][[0, -1]]) for i in c if m[:, i].any()]); return (float(np.median(x)), float(np.median(e[:, 0]))), (float(np.median(x)), float(np.median(e[:, 1])+1)), m


def sill(raw, hull):
    """Is a door's lower edge in view? Share of the mask's lower profile that lies on one straight line; 0 if either side does not reach the lower half. Furniture in front of the door breaks the line. Columns that end in the upper half are a frame without its leaf and are left out."""
    y, x = np.nonzero(hull); y0, h, x0, x1 = y.min(), np.ptp(y), x.min(), x.max(); r = raw & hull; c = np.arange(x0, x1+1); b = np.where(r[:, c].any(0), len(r)-1-np.argmax(r[::-1, c], 0), -1); low = b > y0+.5*h; n = len(c); q = max(1, n//5)
    if low[:q].mean() < .3 or low[-q:].mean() < .3:
        return 0.
    c, b = c[low].astype(float), b[low].astype(float); rng = np.random.default_rng(0); best = 0.
    for _ in range(200):
        i, j = rng.choice(len(c), 2, replace=False); k = (b[j]-b[i])/(c[j]-c[i]); best = max(best, float((abs(b-b[i]-k*(c-c[i])) < .02*h).mean()))
    return best


def gap(raw, hull):
    """How far the foot point lies below the door's own lowest outlined pixel, in the middle fifth of its columns, as a share of its height. The foot point comes from the hull; where a cushion or a table hides the middle of the lower edge the hull runs across it,
    and where the door goes on below a bar in front of it the value is negative. A mask without the leaf gives nearly 1: its lower edge was not seen."""
    y, x = np.nonzero(hull); c = np.arange(round(np.percentile(x, 40)), round(np.percentile(x, 60))+1); c = c[hull[:, c].any(0)]; e = [np.where(m[:, c].any(0), len(m)-1-np.argmax(m[::-1, c], 0), 0) for m in (raw, hull)]; return float(np.median(e[1]-e[0])/max(np.ptp(y), 1))


def stand(lz, f, hw, foot, tall, z, n, H):
    """Can the object stand on the surface found at its foot point? Returns (1) the camera's height above that surface as a share of the object's height: near 0 or negative means that the surface is seen edge-on or from below, as at the top edge of a sofa
    back, a lamp arm or a shoulder, where the plane fit joins the near edge and the far background; (2) the step of log depth across the foot point beyond what that surface explains: large if the photo just behind the foot point is much farther away."""
    h, w = hw; hs, ws = lz.shape; k = ws/w; cam = -z*float(np.dot([(foot[0]-w/2)/f, (foot[1]-h/2)/f, 1], n))/H; d = max(3, .04*tall*k); q = max(1, .05*tall*k); x, y = foot[0]*k, foot[1]*k; X = slice(max(0, int(x-q)), min(ws, int(x+q)+1)); a, b = max(0, int(y-d)), min(hs-1, int(y+d)); u, v = (lz[i, X][np.isfinite(lz[i, X])] for i in (a, b))
    return cam, None if not len(u) or not len(v) or cam <= 0 else float(np.median(u)-np.median(v)-(b-a)*z/(f*k*cam*H))


def ground(lz, f, hw, foot, tall):
    """Depth at the foot point and the ground plane around it, both from the ORIGINAL photo's log depth. foot in photo pixels, tall = object height in photo pixels.
    The plane is fitted in front of the object (at and below the foot point), because behind a door there is usually a wall; at the lower picture border, or for a tiny object, too few rows are left to fix the slope, and the patch reaches up as well.
    Returns depth (median of a small patch), plane normal (towards up), share of patch pixels on the plane, angle between normal and the camera's up axis."""
    h, w = hw; hs, ws = lz.shape; k = ws/w; x, y = foot[0]*k-.5, foot[1]*k-.5; r = max(1, round(.02*tall*k)); X, Y = int(np.clip(round(x), 0, ws-1)), int(np.clip(round(y), 0, hs-1)); q = lz[max(0, Y-r):Y+r+1, max(0, X-r):X+r+1]; q = q[np.isfinite(q)]
    if not len(q):
        return None
    z = float(np.exp(np.median(q))); R = max(4, round(.15*tall*k)); lo = Y-max(1, R//8) if Y+R//2 < hs and R >= 8 else Y-R//2; ys, xs = np.mgrid[max(0, lo):min(hs, Y+R//2+1), max(0, X-R):min(ws, X+R+1)]; v = lz[ys, xs]; g = np.isfinite(v); ys, xs, v = ys[g], xs[g], np.exp(v[g].astype(np.float64))
    if len(v) < 12:
        return z, None, 0., None
    P = np.stack([((xs+.5)/k-w/2)/f*v, ((ys+.5)/k-h/2)/f*v, v], 1); rng = np.random.default_rng(0); best = None
    for _ in range(200):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]; n = np.cross(b-a, c-a); L = np.linalg.norm(n)
        if L > 1e-12:
            s = abs((P-a)@(n/L)) < .015*z
            best = s if best is None or s.sum() > best.sum() else best
    if best is None:
        return z, None, 0., None
    c = P[best].mean(0); n = np.linalg.svd(P[best]-c, full_matrices=False)[2][2]; n = n if n[1] < 0 else -n; return z, n, float(best.mean()), float(np.degrees(np.arccos(np.clip(-n[1], -1, 1))))


def height(top, foot, z, n, f, hw):
    """Metric height. Flat: both ends at depth z. Tilted: walk from the foot point along the ground normal until the picture row of the top is reached, which is exact for an upright object under any camera pitch."""
    h, w = hw; a, b = (foot[1]-h/2)/f, (top[1]-h/2)/f; flat = z*(a-b)
    return flat, None if n is None or n[1]-b*n[2] > -.2 else z*(b-a)/(n[1]-b*n[2])


def one(eyes, r, z, work, obj, seed, area):
    """Measure one edited picture. Returns the record and what is needed to draw it."""
    rgb, f, hw = z['rgb'], float(z['f']), z['rgb'].shape[:2]; d = dict(object=obj, seed=seed, valid=False, reason=None); fn = f"{work}/edit/{r['npz'][:-4]}__{obj}_{seed}.jpg"
    if not os.path.exists(fn):
        d['reason'] = 'edit missing'; return d, None
    a, s, px, py = canvas(rgb, area); b = cv2.cvtColor(cv2.imread(fn), cv2.COLOR_BGR2RGB); M, n, res = register(a, b); d.update(reg_n=n, reg_px=res)
    H, W = a.shape[:2]; mv = None if M is None else M@np.float64([W/2, H/2, 1])-np.float64([W/2, H/2]); sc = None if M is None else float(np.hypot(M[0, 0], M[1, 0])); d['reg'] = M is not None and sc > .2 and (n >= 25 or abs(sc-1) < .01 and abs(mv).max() < 5)       # few matches are trusted only if they say that nothing moved
    if M is not None:
        d.update(reg_scale=round(sc, 4), reg_shift=[round(float(x), 1) for x in mv])
    if not d['reg']:
        M = np.float64([[1, 0, 0], [0, 1, 0]])
    c = cv2.warpAffine(b, M, (W, H), flags=cv2.INTER_LINEAR); ok = cv2.warpAffine(np.ones(b.shape[:2], np.uint8), M, (W, H)) > 0; D = changed(a, c, ok); d['back'] = round(float(np.median(D[ok])), 2); C = eyes.look(b, obj); w1 = lambda m: cv2.warpAffine(m.astype(np.uint8), M, (W, H), flags=cv2.INTER_NEAREST) > 0
    C = [(q, p, m, float((D[w1(m) & ok] > 10).mean()) if (w1(m) & ok).any() else 0.) for q, p, m in C if m.sum() > 200]; d['boxes'] = [[round(p, 2), round(x, 2)] for _, p, _, x in C]; N = [q for q in C if q[3] >= .5]
    if not N:
        d['reason'] = 'not new' if C else 'not found'; return d, (c, None, None, None, s, px, py)
    q, p, m, x = max(N, key=lambda q: q[1]); d.update(score=round(p, 3), change=round(x, 2)); raw = m; (tx, ty), (bx, by), m = ends(m, obj); y, xx = np.nonzero(m); e = 3; d['aspect'] = round(float(np.ptp(xx)/max(np.ptp(y), 1)), 2); d['cut'] = bool(y.min() <= e or y.max() >= H-1-e or xx.min() <= e or xx.max() >= W-1-e)
    T, B = (((M@np.float64([u, v, 1])-[px, py])/s) for u, v in ((tx, ty), (bx, by))); tall = float(B[1]-T[1]); j = w1(m); u, v = (int(round(float(q))) for q in B*s+[px, py]); r = max(6, round(.06*tall*s)); g = np.zeros((H, W), bool); g[max(0, v-r):max(0, v+r), max(0, u-2*r):max(0, u+2*r)] = True; g &= ~cv2.dilate(j.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ok; d.update(foot_change=round(float(np.median(D[g])), 1) if g.sum() > 20 else None, top=[round(float(v), 1) for v in T], bottom=[round(float(v), 1) for v in B], frac=round(tall/hw[0], 4)); draw = (c, j, T, B, s, px, py)
    if not d['reg']:
        d['reason'] = 'not registered'; return d, draw
    if d['cut'] or T[1] < 0:
        d['reason'] = 'cut by border'; return d, draw
    if not (0 <= B[0] < hw[1] and 0 <= B[1] <= hw[0]):
        d['reason'] = 'feet outside the photo'; return d, draw
    g = ground(z['logz'].astype(np.float32), f, hw, B, tall)
    if g is None:
        d['reason'] = 'no depth at feet'; return d, draw
    Z, nv, sh, an = g; flat, tilt = height(T, B, Z, nv, f, hw); d.update(z=round(Z, 4), H_flat=round(flat, 4), H=None if tilt is None else round(tilt, 4), normal=None if nv is None else [round(float(v), 3) for v in nv], plane=round(sh, 2), angle=None if an is None else round(an, 1))
    d['c'] = None if tilt is None or tilt <= 0 else round(math.log(SIZE[obj]/tilt), 4)
    if d['c'] is None or sh < .6 or an > 50:
        d['reason'] = 'not on a surface'; return d, draw
    d['literal'] = True            # passes the protocol's three rules read literally; what follows also asks that the object's base is in view, else the lowest visible pixel is not where it stands
    if obj == 'person':
        d['feet'] = eyes.feet(b, m); base = bool(d['feet'])
    else:
        d['sill'] = round(sill(raw, m), 2); d['width_over_height'] = round(float(Z*np.ptp(xx)/s/f/tilt), 2); base = d['sill'] >= .7 and d['width_over_height'] < .65
        d['gap'] = round(gap(raw, m), 3)
    d['first'] = bool(base); cam, st = stand(z['logz'].astype(np.float32), f, hw, B, tall, Z, nv, tilt); d.update(cam=round(cam, 3), step=None if st is None else round(st, 3))
    d['reason'] = 'base hidden' if not base or abs(d.get('gap', 0)) > GAP else 'surface not seen from above' if cam < CAM else 'depth breaks at the base' if st is not None and st > STEP else 'ok'; d['valid'] = d['reason'] == 'ok'; return d, draw


def picture(d, dr, wide=640):
    c, m, T, B, s, px, py = dr; v = c.copy()
    if m is not None:
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(v, cs, -1, (255, 40, 40), 3); t, b = (tuple(int(round(float(q))) for q in np.asarray(p)*s+[px, py]) for p in (T, B)); cv2.line(v, t, b, (40, 255, 40), 4); cv2.circle(v, b, 9, (255, 255, 0), -1); cv2.circle(v, t, 9, (0, 255, 255), -1)
    v = cv2.resize(v, (wide, round(v.shape[0]*wide/v.shape[1])), interpolation=cv2.INTER_AREA); L = [f"{d['object']} seed {d['seed']}: {d['reason']}", f"z={d.get('z')} m  H={d.get('H')} m (flat {d.get('H_flat')})  c={d.get('c')}", f"reg {d['reg']} n={d['reg_n']} scale={d.get('reg_scale')} shift={d.get('reg_shift')} plane={d.get('plane')} angle={d.get('angle')} base={d.get('feet', d.get('sill'))}", f"gap={d.get('gap')} camera height/object height={d.get('cam')} depth step={d.get('step')}"]; bar = np.zeros((88, wide, 3), np.uint8)
    for i, x in enumerate(L):
        cv2.putText(bar, x, (6, 18+21*i), cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, v])


def total(r, L, level='valid', obj=None):
    v = [d['c'] for d in L if d.get(level) and obj in (None, d['object'])]; cov = len(v) >= 3; return dict(id=r['id'], family=r['family'], c=float(np.median(v)) if cov else None, covered=cov, n=len(v), details=L)


def recount(src, out, level, obj=None):
    R = [total(r, r['details'], level, obj) for r in map(json.loads, open(src))]; open(out, 'w').writelines(json.dumps(r)+'\n' for r in R); c = np.array([r['c'] for r in R if r['covered']]); f = collections.Counter(r['family'] for r in R if r['covered'])
    print(f"{level:8s} {str(obj):7s} covered {len(c)} of {len(R)}, inserts {sum(r['n'] for r in R)}, c median {np.median(c):+.3f} sd {c.std():.3f} range {c.min():+.2f} to {c.max():+.2f}", dict(f))


def measure(panel, work, out, argv):
    R = rows(panel, argv); area = opt(argv, 'area', 1024*1024); nd = opt(argv, 'draw', 20); os.makedirs(os.path.dirname(out), exist_ok=True); pic = out[:-6]+'_pictures'; os.makedirs(pic, exist_ok=True); done = {json.loads(x)['id'] for x in open(out)} if os.path.exists(out) else set()
    show = {R[i]['id'] for i in np.linspace(0, len(R)-1, min(nd, len(R))).round().astype(int)}; eyes = Eyes(opt(argv, 'dev', 'cuda')); t0 = time.time(); n = 0; why = collections.Counter()
    with open(out, 'a') as F:
        for r in R:
            if r['id'] in done:
                continue
            z = np.load(f"{panel}/{r['npz']}"); L, S = [], []
            for o in ASK:
                for s in SEEDS:
                    try:
                        d, dr = one(eyes, r, z, work, o, s, area)
                    except Exception as e:
                        d, dr = dict(object=o, seed=s, valid=False, reason=f'error {type(e).__name__}: {str(e)[:120]}'), None; traceback.print_exc()
                    L.append(d); why[(o, d['reason'])] += 1
                    if dr is not None and r['id'] in show:
                        S.append(picture(d, dr))
            F.write(json.dumps(total(r, L), default=float)+'\n'); F.flush(); n += 1
            if S:
                k = max(x.shape[0] for x in S); S = [np.vstack([x, np.zeros((k-x.shape[0], x.shape[1], 3), np.uint8)]) for x in S]; g = np.vstack([np.hstack(S[i:i+4]+[np.zeros_like(S[0])]*(4-len(S[i:i+4]))) for i in range(0, len(S), 4)]); cv2.imwrite(f"{pic}/{r['npz'][:-4]}.jpg", cv2.cvtColor(g, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
            if n % 10 == 0:
                print('measure', n, round((time.time()-t0)/n, 2), 's/image', dict(why), flush=True)
    print('DONE measure', n, round((time.time()-t0)/max(n, 1), 2), 's/image'); [print(k, v) for k, v in sorted(why.items(), key=str)]


def check(dbgd, outs):
    """Debug set only. Rows: both objects (3 inserts needed) and each alone (1 needed); the protocol's rules read literally; and the control, every object given the median share of image height."""
    T = {t['id']: t for t in map(json.loads, open(f'{dbgd}/truth.jsonl'))}; R = [json.loads(x) for o in sorted(glob.glob(outs)) for x in open(o)]; fm = {o: np.median([d['frac'] for r in R for d in r['details'] if d['valid'] and d['object'] == o]) for o in ASK}; print('images', len(R), 'covered', sum(r['covered'] for r in R), 'median share of image height', fm, 'inserts', collections.Counter((d['object'], d['reason']) for r in R for d in r['details']))
    for fam in (None, *sorted({r['family'] for r in R})):
        for name, ok, need, val in (('both', lambda d: d['valid'], 3, None), ('person', lambda d: d['valid'] and d['object'] == 'person', 1, None), ('door', lambda d: d['valid'] and d['object'] == 'door', 1, None), ('first delivery', lambda d: d.get('first'), 3, None), ('literal rules', lambda d: d.get('literal'), 3, None), ('control', lambda d: d['valid'], 3, 1)):
            q = [(T[r['id']]['e_ens'], [d['c']+(math.log(d['frac']/fm[d['object']]) if val else 0) for d in r['details'] if ok(d)]) for r in R if fam in (None, r['family'])]; q = [(e, np.median(c)) for e, c in q if len(c) >= need]
            if len(q) > 2:
                e, c = np.array(q).T; s = e+c; print(f'{str(fam):18s} {name:14s} n {len(q):3d}  ensemble mean {e.mean():+.3f} sd {e.std():.3f}  source mean {s.mean():+.3f} sd {s.std():.3f} median|.| {np.median(abs(s)):.3f}  corr of errors {np.corrcoef(e, s)[0, 1]:+.2f}')
            else:
                print(f'{str(fam):18s} {name:14s} n {len(q):3d}', [(round(float(e), 3), round(float(e+c), 3)) for e, c in q])


def main(argc, *argv):
    os.environ.update(HF_HOME=f'{FREE}/hf', HF_HUB_OFFLINE='0' if argv[1] == 'fetch' else '1', HF_HUB_DISABLE_TELEMETRY='1', HF_HUB_DISABLE_IMPLICIT_TOKEN='1')
    if argv[1] == 'fetch':
        fetch()
    elif argv[1] == 'dbg':
        dbg(*argv[2:4], 'far' in argv)
    elif argv[1] == 'edit':
        edit(argv[2], argv[3], argv)
    elif argv[1] == 'measure':
        measure(argv[2], argv[3], argv[4], argv)
    elif argv[1] == 'recount':
        recount(*argv[2:6])
    elif argv[1] == 'check':
        check(argv[2], argv[3])
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
