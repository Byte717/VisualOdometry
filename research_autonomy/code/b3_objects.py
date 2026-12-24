"""Block B3, the real ruler: known heights of objects already in the photo, against the height the ensemble's geometry gives them.
Qwen3.8-27B (4 bits, thinking off) lists up to 8 wholly visible objects with a box and a plausible range (low, high) of real height in metres; SAM 2.1 turns each box into a mask; the mask is measured with the original photo's ensemble log depth and focal. c = weighted median over valid objects of ln(sqrt(low*high)/H), weight 1/(log width of the range)^2; covered = at least 2 valid objects. No truth is read in `ask`, `hidden` or `measure`.
Hidden parts, version 2 of 2026-12-23: the lister calls almost everything "whole", and depth around the mask misses things that hide only the bottom of an object, so the same model is asked once more about every listed object, whatever its size, reason or correction (`hidden`): the photo with a red box, the enlarged surroundings of the box, one yes/no question. Yes, or no usable answer = rejected ("part_hidden"). The wording was picked on 288 ARKitScenes and TUM objects labelled by eye, by the mean of hidden objects caught and whole objects kept, before any panel answer was seen. c, covered, n follow this rule and decide; c_v1, covered_v1, n_v1 are the same without it.
Weighted median here = interpolated between objects at the middle of their weights, so with 2 objects it is close to a weighted mean. c_step is the plain weighted median, for comparison only.
H (used for c): every mask pixel's ray is cut with the upright plane that passes through the object's ground contact point and faces the camera; H = extent along gravity on that plane. Contact depth = median depth of the lowest 15% of the mask. Gravity comes from the ensemble's own depth (the direction that is parallel or perpendicular to most surface normals, preferring a level camera); if that fails, gravity = image vertical. Saved beside it: H_flat = p*z/f at the contact depth without gravity, H_ext = extent along gravity of the mask's own 3D points; if H and H_ext differ by more than 1.5 times the object lies flat or is deep, and is rejected. c_text = the same H, but ranges asked from the object's NAME alone, one name at a time, without the picture.

usage: python b3_objects.py dbg <data root> <dbg dir>          40 debug images off the panel (20 TUM, 20 ARKitScenes) -> <dbg>/full; then predict.py <member> <dbg>/full <dbg>/members U --maps --mapsize=384
       python b3_objects.py dbgpack <dbg dir>                  <dbg>/blind like the panel, <dbg>/blindgt with true depth and focal instead, <dbg>/truth.jsonl
       python b3_objects.py ask <blind dir> <raw dir> <vlm weights> [--ids=a,b]          (vLLM environment)
       python b3_objects.py hidden <blind dir> <raw dir> <vlm weights>          (vLLM environment, after ask) -> <raw dir>/hidden.jsonl
       python b3_objects.py measure <blind dir> <raw dir> <out.jsonl> <sam weights> [--pics=<dir>] [--npics=20]      (campaign environment)
       python b3_objects.py check <dbg dir> <out.jsonl> [--gt=1]      debug only: error before and after; --gt=1 if sizes were taken under the true geometry, where c itself is the error
Panel index rows with a `stage1` field are used only where it is true."""
import collections
import json
import os
import re
import sys
import time

import cv2
import numpy as np

ENS = ['metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d']
ASK = """List the objects in this photo whose real size can be judged, so that they can serve as rulers: as many as qualify, up to 8. Each object must
- be entirely visible: nothing in front of it, not cut by the edge of the photo;
- be upright, standing on its base or hanging; skip anything that lies flat, such as a book or a keyboard on a table;
- have a real height that can be judged well.
Prefer different kinds of objects over several of the same kind. For each object give
- "label": its short common name;
- "bbox_2d": [x1, y1, x2, y2], a tight box around the whole object, in coordinates from 0 to 1000 relative to the photo's width and height;
- "view": "whole", "partly hidden" or "cut by edge";
- "low" and "high": the plausible range, in metres, of the real height of this object, from its lowest to its highest point inside the box. Make the range as narrow as you honestly can, and wide if the kind varies in size.
Answer with JSON: {"objects": [...]}. If no object qualifies, answer {"objects": []}."""
NAME = """An object in a photo is described only by this name: "%s". You cannot see the photo. What is the plausible range, in metres, of the object's real height, from its lowest to its highest point? Make the range as narrow as you honestly can, and wide if the kind varies in size. Answer with JSON: {"low": ..., "high": ...}."""
HID = """The first picture is a photo with a red box around one object: "%s". The second picture is the area around that box, enlarged, without the box. Is any part of this object, especially its bottom, hidden behind something else or cut off by the edge of the photo? Answer with JSON: {"part_hidden": true or false}."""
NUM = dict(type='number')
SCH = dict(type='object', properties=dict(objects=dict(type='array', maxItems=8, items=dict(type='object', properties=dict(label=dict(type='string', maxLength=60), bbox_2d=dict(type='array', items=dict(type='integer'), minItems=4, maxItems=4), view=dict(type='string', enum=['whole', 'partly hidden', 'cut by edge']), low=NUM, high=NUM), required=['label', 'bbox_2d', 'view', 'low', 'high'], additionalProperties=False))), required=['objects'], additionalProperties=False)
SCN = dict(type='object', properties=dict(low=NUM, high=NUM), required=['low', 'high'], additionalProperties=False)
SCD = dict(type='object', properties=dict(part_hidden=dict(type='boolean')), required=['part_hidden'], additionalProperties=False)
SIDE, WMIN = 1280, .1          # long side shown to the VLM; smallest log width of a range, so that one confident object cannot take all the weight


def rd(p):
    return [json.loads(x) for x in open(p)] if os.path.exists(p) else []


def rows(d):
    return [r for r in rd(f'{d}/index.jsonl') if r.get('stage1', True)]


# ---------- ask (vLLM) ----------
def vlm(weights, images=1):
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    t0 = time.time(); m = LLM(model=weights, max_model_len=8192, gpu_memory_utilization=.93, max_num_seqs=8, limit_mm_per_prompt=dict(image=images, video=0), seed=0); print('loaded', round(time.time()-t0), 's', flush=True)
    return lambda msgs, sch, n: m.chat(msgs, SamplingParams(temperature=0, max_tokens=n, seed=0, structured_outputs=StructuredOutputsParams(json=sch)), chat_template_kwargs=dict(enable_thinking=False), use_tqdm=False)


def views(rgb, box):
    """box in thousandths -> the whole photo with a red box just outside the object, and the area around the box (margin 40% of its longer side), long side 768."""
    from PIL import Image
    h, w = rgb.shape[:2]; x0, y0, x1, y1 = np.array(box)*[w, h, w, h]/1000; k = SIDE/max(h, w); a = cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC).copy(); cv2.rectangle(a, (int(x0*k)-3, int(y0*k)-3), (int(x1*k)+3, int(y1*k)+3), (255, 0, 0), 3)
    m = .4*max(x1-x0, y1-y0)+4; b = rgb[int(max(0, y0-m)):int(min(h, y1+m)), int(max(0, x0-m)):int(min(w, x1+m))]; s = 768/max(b.shape); return Image.fromarray(a), Image.fromarray(cv2.resize(b, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA))


def hidden(d, out, weights):
    N = {r['id']: r for r in rows(d)}; p = f'{out}/hidden.jsonl'; done = {(r['id'], r['k']) for r in rd(p)}; T = [(r['id'], k, x) for r in rd(f'{out}/lists.jsonl') if r['id'] in N for k, x in enumerate(parse(r['text'])[0][:8]) if (r['id'], k) not in done]; go = vlm(weights, 2); t0 = time.time(); bad = collections.Counter()
    with open(p, 'a') as f:
        for i in range(0, len(T), 8):
            M, q = [], []
            for id_, k, x in T[i:i+8]:
                try:
                    v = views(np.load(f"{d}/{N[id_]['npz']}")['rgb'], x['bbox_2d']); M.append([dict(role='user', content=[dict(type='image_pil', image_pil=a) for a in v]+[dict(type='text', text=HID % x['label'])])]); q.append((id_, k, x))
                except Exception as e:
                    bad[type(e).__name__] += 1; f.write(json.dumps(dict(id=id_, k=k, object=x.get('label'), box=x.get('bbox_2d'), part_hidden=None, error=f'{type(e).__name__}: {str(e)[:200]}'))+'\n')
            for (id_, k, x), o in zip(q, go(M, SCD, 30) if M else []):
                a = (tryj(o.outputs[0].text) or {}).get('part_hidden'); bad['unreadable'] += a is None; f.write(json.dumps(dict(id=id_, k=k, object=x['label'], box=x['bbox_2d'], part_hidden=a, text=o.outputs[0].text, n_in=len(o.prompt_token_ids)))+'\n')
            f.flush()
    R = rd(p); print('hidden: objects', len(R), 'now', len(T), round((time.time()-t0)/max(1, len(T)), 2), 's/object; yes', sum(r['part_hidden'] is True for r in R), 'no', sum(r['part_hidden'] is False for r in R), 'none', sum(r['part_hidden'] is None for r in R), dict(bad), flush=True)


def ask(d, out, weights, ids=None):
    from PIL import Image
    os.makedirs(out, exist_ok=True); R = [r for r in rows(d) if not ids or r['id'] in ids]; done = {r['id'] for r in rd(f'{out}/lists.jsonl')}; todo = [r for r in R if r['id'] not in done]; go = vlm(weights)
    with open(f'{out}/lists.jsonl', 'a') as f:
        for i in range(0, len(todo), 8):
            b = todo[i:i+8]; M = []; t = time.time()
            for r in b:
                im = Image.fromarray(np.load(f"{d}/{r['npz']}")['rgb']); k = SIDE/max(im.size); M.append([dict(role='user', content=[dict(type='image_pil', image_pil=im.resize((round(im.width*k), round(im.height*k)), Image.BICUBIC)), dict(type='text', text=ASK)])])
            O = go(M, SCH, 1200); t = (time.time()-t)/len(b)
            for r, o in zip(b, O):
                f.write(json.dumps(dict(id=r['id'], text=o.outputs[0].text, stop=o.outputs[0].finish_reason, n_in=len(o.prompt_token_ids), n_out=len(o.outputs[0].token_ids), sec=round(t, 2)))+'\n')
            f.flush(); print('lists', i+len(b), len(todo), round(t, 2), 's/img', flush=True)
    names = sorted({x['label'].strip().lower() for r in rd(f'{out}/lists.jsonl') for x in parse(r['text'])[0]} - {r['name'] for r in rd(f'{out}/names.jsonl')}); t = time.time()
    with open(f'{out}/names.jsonl', 'a') as f:
        for i in range(0, len(names), 32):
            b = names[i:i+32]
            for n, o in zip(b, go([[dict(role='user', content=NAME % n)] for n in b], SCN, 60)):
                f.write(json.dumps(dict(name=n, text=o.outputs[0].text))+'\n')
            f.flush()
    print('names', len(names), round(time.time()-t), 's; lists not finished:', sum(r['stop'] != 'stop' for r in rd(f'{out}/lists.jsonl')), flush=True)


def parse(t):
    """objects in the answer, and an error word if the JSON is broken (the complete objects before the break are kept)."""
    try:
        return json.loads(t)['objects'], None
    except Exception:
        return [o for o in (tryj(x) for x in re.findall(r'\{[^{}]*\}', t)) if o and 'bbox_2d' in o], 'broken_json'


def tryj(t):
    try:
        return json.loads(t)
    except Exception:
        return None


# ---------- geometry ----------
def gravity(lz, f):
    """Up direction in camera axes (x right, y down, z forward) and share of surface normals it explains. lz on its own grid, f in that grid's pixels.
    In a box-shaped room three directions fit equally well, and floor + wall seen from above is the same shape as wall + ceiling seen from below. A small penalty on tilt settles it, four times larger for a camera that looks up."""
    h, w = lz.shape; z = np.exp(cv2.medianBlur(np.nan_to_num(lz, nan=0.).astype(np.float32), 5)); ok = np.isfinite(lz); v, u = np.mgrid[:h, :w]; P = np.stack([(u+.5-w/2)/f*z, (v+.5-h/2)/f*z, z], -1); s = 3
    dx, dy = P[s:-s, 2*s:]-P[s:-s, :-2*s], P[2*s:, s:-s]-P[:-2*s, s:-s]; N = np.cross(dx, dy); N /= np.linalg.norm(N, axis=-1, keepdims=True)+1e-12; l = np.log(z)
    good = (abs(l[s:-s, 2*s:]-l[s:-s, :-2*s]) < .15) & (abs(l[2*s:, s:-s]-l[:-2*s, s:-s]) < .15) & ok[s:-s, 2*s:] & ok[s:-s, :-2*s] & ok[2*s:, s:-s] & ok[:-2*s, s:-s]; N = N[good]
    if len(N) < 500:
        return np.array([0, -1., 0]), 0.
    N = N[np.random.default_rng(0).choice(len(N), min(4000, len(N)), replace=False)]
    U = lambda p, r: np.stack([np.sin(r)*np.cos(p), -np.cos(r)*np.cos(p), -np.sin(p)], -1)          # p = camera looks down by p, r = roll
    def best(p, r, sig):
        G = U(*[g.ravel() for g in np.meshgrid(p, r, indexing='ij')]); a = np.degrees(np.arcsin(np.clip(abs(N @ G.T), 0, 1))); s = np.exp(-(a/sig)**2/2).mean(0)+np.exp(-((90-a)/sig)**2/2).mean(0)-.15*(np.degrees(np.arccos(np.clip(-G[:, 1], -1, 1)))*np.where(G[:, 2] > 0, 2, 1)/50)**2; i = int(s.argmax()); return divmod(i, len(r)), a[:, i]
    p, r = np.radians(np.arange(-40, 61, 2.)), np.radians(np.arange(-30, 31, 2.)); (i, j), _ = best(p, r, 5); p, r = p[i]+np.radians(np.arange(-2, 2.1, .5)), r[j]+np.radians(np.arange(-2, 2.1, .5)); (i, j), a = best(p, r, 4)
    e = float(np.mean((a < 8) | (a > 82))); return (U(p[i], r[j]), e) if e >= .4 else (np.array([0, -1., 0]), -e)


def nearest(m, x):
    """x at every pixel, taken from the nearest pixel inside m."""
    _, l = cv2.distanceTransformWithLabels((~m).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); t = np.zeros(l.max()+1, np.float32); t[l[m]] = x[m]; return t[l]


def measure(M, lz, f, up):
    """M: mask on the photo's grid; lz: ensemble log depth on its own grid; f in photo pixels -> sizes, and a reason if the object must be rejected."""
    h, w = M.shape; n, l, st, _ = cv2.connectedComponentsWithStats(M.astype(np.uint8)); o = {}
    if n < 2:
        return dict(reason='no_mask')
    M = l == 1+int(st[1:, 4].argmax()); vs, us = np.nonzero(M); top, bot, lo, hi = int(vs.min()), int(vs.max())+1, int(us.min()), int(us.max())+1; k = max(h, w)/max(lz.shape); o.update(top=top, bottom=bot, left=lo, right=hi, p=bot-top); e = max(3, round(.005*max(h, w)))
    L = cv2.resize(np.nan_to_num(lz, nan=-9.).astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST); r = max(1, round(2*k)); I = cv2.erode(M.astype(np.uint8), np.ones((2*r+1, 2*r+1), np.uint8), borderValue=0) > 0; I = (I if I.sum() > .2*M.sum() else M) & (L > -8)
    if I.sum() < 20:
        return dict(o, reason='no_depth')
    q = np.percentile(L[I], [5, 95]); o['depth_ratio'] = round(float(np.exp(q[1]-q[0])), 3); F = nearest(I, L); zc = float(np.exp(np.median(F[M & (np.arange(h)[:, None] >= bot-max(1, .15*(bot-top)))])))
    ub = float(np.median(us[vs >= bot-max(1, .02*(bot-top))])); rb = np.array([(ub+.5-w/2)/f, (bot-h/2)/f, 1.]); B = zc*rb; nn = rb-(rb @ up)*up; nn /= np.linalg.norm(nn); X = np.stack([np.r_[us, us]+.5-w/2, np.r_[vs, vs+1]-h/2, np.full(2*len(us), f)], -1)/f; c = X @ nn
    if (c <= .05).any():
        return dict(o, z=zc, reason='geometry')
    a = (X*(B @ nn/c)[:, None]-B) @ up; b = (X*np.exp(np.r_[F[M], F[M]])[:, None]) @ up; i, j = int(a.argmax()), int(a.argmin()); px = lambda i: [round(float(X[i, 0]*f+w/2), 1), round(float(X[i, 1]*f+h/2), 1)]
    o.update(z=round(zc, 4), H=round(float(a[i]-a[j]), 4), H_flat=round(zc*(bot-top)/f, 4), H_ext=round(float(b.max()-b.min()), 4), px_top=px(i), px_bottom=px(j))
    s = cv2.resize(M.astype(np.uint8), lz.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0; g = lambda n: cv2.dilate(s.astype(np.uint8), np.ones((2*n+1, 2*n+1), np.uint8)) > 0
    if s.any():          # something in front: ring 2 to 4 cells outside the mask that is much nearer than the mask, beyond what a floor 1.2 m under the camera explains
        ring = g(4) & ~g(1) & np.isfinite(lz); near = nearest(s & np.isfinite(lz), np.nan_to_num(lz)) if (s & np.isfinite(lz)).any() else lz; o['ring_nearer'] = round(float(np.mean((lz < near-.15-np.log1p(4*np.exp(near)/(f/k*1.2)))[ring])), 3) if ring.any() else 0.
    why = 'cut_by_border' if top < e or lo < e or bot > h-e or hi > w-e else 'too_small' if (bot-top)/k < 10 else 'depth_varies' if o['depth_ratio'] > 1.3 else 'something_in_front' if o.get('ring_nearer', 0) > .2 else 'not_upright' if not 1/1.5 < o['H_ext']/o['H'] < 1.5 else None
    return dict(o, reason=why)


def iou(a, b):
    x, y = max(0, min(a[2], b[2])-max(a[0], b[0])), max(0, min(a[3], b[3])-max(a[1], b[1])); s = lambda q: (q[2]-q[0])*(q[3]-q[1]); return x*y/max(s(a)+s(b)-x*y, 1e-9)


def wmed(x, w):
    i = np.argsort(x); x, w = np.asarray(x)[i], np.asarray(w)[i]; c = np.cumsum(w)-w/2; return float(np.interp(w.sum()/2, c, x))


def wstep(x, w):
    """Plain weighted median, as in b_score.py."""
    i = np.argsort(x); c = np.cumsum(np.asarray(w)[i]); return float(np.asarray(x)[i][np.searchsorted(c, c[-1]/2)])


def rng(a):
    return a is not None and all(isinstance(a.get(k), (int, float)) for k in ('low', 'high')) and 0 < a['low'] <= a['high'] <= 1000


def one(r, z, ans, nam, seg, hid):
    rgb, lz, f = z['rgb'], z['logz'].astype(np.float32), float(z['f']); h, w = rgb.shape[:2]; objs, bad = parse(ans['text']) if ans else ([], 'no_answer'); up, ge = gravity(lz, f*max(lz.shape)/max(h, w)); D, keep = [], []
    for j, x in enumerate(objs[:8]):
        b = [x['bbox_2d'][0]*w/1000, x['bbox_2d'][1]*h/1000, x['bbox_2d'][2]*w/1000, x['bbox_2d'][3]*h/1000]; t = nam.get(x['label'].strip().lower()); d = dict(object=x['label'], seed=0, box=[round(v, 1) for v in b], view=x['view'], low=x['low'], high=x['high'], text_low=(t or {}).get('low'), text_high=(t or {}).get('high'), hidden=hid.get(j), valid=False, valid_v1=False); D.append(d)
        d['reason'] = 'bad_box' if b[2]-b[0] < 3 or b[3]-b[1] < 3 or max(b[2]-w, b[3]-h) > 1 else 'duplicate' if any(iou(b, q['box']) > .7 for q in keep) else None
        if not d['reason']:
            keep.append(d)
    for d, M in zip(keep, seg(rgb, [d['box'] for d in keep]) if keep else []):
        o = measure(M, lz, f, up); d.update(o); d['mask'] = M
        if 'top' in o:
            q, b = (o['left'], o['top'], o['right'], o['bottom']), d['box']; d['mask_box_iou'] = round(iou(q, b), 3); vi = (min(q[3], b[3])-max(q[1], b[1]))/(max(q[3], b[3])-min(q[1], b[1]))
            d['reason'] = d['reason'] or ('mask_not_box' if d['mask_box_iou'] < .5 or vi < .75 else None)
        d['reason'] = d['reason'] or ({'partly hidden': 'said_hidden', 'cut by edge': 'said_cut'}.get(d['view'])) or (None if rng(d) else 'bad_range'); d['valid_v1'] = d['reason'] is None; d['reason'] = d['reason'] or {True: 'part_hidden', None: 'no_hidden_answer'}.get(d['hidden']); d['valid'] = d['reason'] is None
        if d['valid_v1']:
            d['ln'] = round(float(np.log((d['low']*d['high'])**.5/d['H'])), 4); d['w'] = round(1/max(WMIN, float(np.log(d['high']/d['low'])))**2, 3)
    V, V1 = [[d for d in D if d[k]] for k in ('valid', 'valid_v1')]; T = [(d, dict(low=d['text_low'], high=d['text_high'])) for d in V if rng(dict(low=d['text_low'], high=d['text_high']))]; mid = lambda a: np.log(a['low']*a['high'])/2; wt = lambda a: 1/max(WMIN, float(np.log(a['high']/a['low'])))**2; cov = len(V) >= 2
    C = lambda k, V=V, med=wmed: round(med([mid(d)-np.log(d[k]) for d in V], [wt(d) for d in V]), 4) if len(V) >= 2 else None
    return dict(id=r['id'], family=r['family'], c=C('H'), covered=cov, n=len(V), c_text=round(wmed([mid(a)-np.log(d['H']) for d, a in T], [wt(a) for d, a in T]), 4) if len(T) >= 2 else None, n_text=len(T), c_flat=C('H_flat'), c_ext=C('H_ext'), c_step=C('H', med=wstep), c_v1=C('H', V1), covered_v1=len(V1) >= 2, n_v1=len(V1), listed=len(objs), answer_error=bad, up=[round(float(v), 4) for v in up], up_share=round(ge, 3)), D


def draw(z, D, line):
    im = z['rgb'][..., ::-1].copy(); k = 1280/max(im.shape); im = cv2.resize(im, None, fx=k, fy=k); T = []
    for i, d in enumerate(D):
        c = (60, 220, 60) if d['valid'] else (60, 60, 255); b = [int(v*k) for v in d['box']]; cv2.rectangle(im, b[:2], b[2:], (255, 200, 0), 1)
        if d.get('mask') is not None and d['mask'].any():
            m = cv2.resize(d['mask'].astype(np.uint8), im.shape[1::-1], interpolation=cv2.INTER_NEAREST); cv2.drawContours(im, cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, c, 2)
        if 'px_top' in d:
            p, q = [tuple(int(v*k) for v in d[a]) for a in ('px_top', 'px_bottom')]; cv2.line(im, p, q, c, 2); [cv2.circle(im, a, 5, c, -1) for a in (p, q)]
        s = f"{i+1} {d['object']}: said {d['low']}-{d['high']} m, name alone {d['text_low']}-{d['text_high']}, H {d.get('H')} flat {d.get('H_flat')} ext {d.get('H_ext')} z {d.get('z')} {'OK ln %+.2f' % d['ln'] if d['valid'] else d['reason']}"; cv2.putText(im, str(i+1), (b[0]+3, b[1]+22), 0, .8, c, 2); T.append((s, c))
    pad = np.zeros((20*len(T)+30, im.shape[1], 3), np.uint8); [cv2.putText(pad, s, (6, 18+20*i), 0, .5, c, 1, cv2.LINE_AA) for i, (s, c) in enumerate(T+[(line, (255, 255, 255))])]; return np.concatenate([im, pad])


class Sam:
    def __init__(self, path, dev='cuda'):
        import torch
        from transformers import Sam2Model, Sam2Processor
        self.t, self.p, self.m, self.d = torch, Sam2Processor.from_pretrained(path), Sam2Model.from_pretrained(path).to(dev).eval(), dev

    def __call__(self, rgb, boxes):
        from PIL import Image
        with self.t.inference_mode():
            x = self.p(images=Image.fromarray(rgb), input_boxes=[[list(map(float, b)) for b in boxes]], return_tensors='pt').to(self.d); o = self.m(**x, multimask_output=False)
            return self.p.post_process_masks(o.pred_masks.cpu(), x['original_sizes'].cpu())[0][:, 0].numpy().astype(bool)


def main(argc, *argv):
    opt = {a[2:].split('=')[0]: a.split('=', 1)[1] for a in argv if a.startswith('--') and '=' in a}; a = [x for x in argv[1:] if not x.startswith('--')]
    if a[0] == 'dbg':
        os.makedirs(f'{a[2]}/full', exist_ok=True); L = []
        for p in ('tumref', 'g2/arkv'):
            R = rd(f'{a[1]}/{p}/index.jsonl'); S = sorted({r['scene'] for r in R}); n = 20//len(S)
            for s in S:
                q = [r for r in R if r['scene'] == s]; L += [dict(q[i], npz=os.path.relpath(f"{a[1]}/{p}/{q[i]['npz']}", f'{a[2]}/full')) for i in np.linspace(0, len(q)-1, n+2).round().astype(int)[1:-1]]
        open(f'{a[2]}/full/index.jsonl', 'w').writelines(json.dumps(r)+'\n' for r in L); print(len(L), collections.Counter(r['family'] for r in L))
    elif a[0] == 'dbgpack':
        R = rd(f'{a[1]}/full/index.jsonl'); P = {m: {r['id']: r for r in rd(f'{a[1]}/members/{m}.jsonl')} for m in ENS}; T, J = [], []; [os.makedirs(f'{a[1]}/{k}', exist_ok=True) for k in ('blind', 'blindgt')]
        for r in R:
            z = np.load(f"{a[1]}/full/{r['npz']}"); rgb, g = z['rgb'], z['depth']; h, w = rgb.shape[:2]; fn = r['id'].replace('/', '__'); k = 384/max(h, w); hs, ws = round(h*k), round(w*k)
            with np.errstate(divide='ignore', invalid='ignore'):
                lz = np.mean([np.log(cv2.resize(np.load(f'{a[1]}/members/maps/{m}_U/{fn}.npy').astype(np.float32), (ws, hs), interpolation=cv2.INTER_NEAREST)) for m in ENS], 0); G = cv2.resize(g, (ws, hs), interpolation=cv2.INTER_NEAREST); lg = np.where(G > 0, np.log(G), np.nan)
            fx = float(np.exp(np.mean([np.log(w/2/np.tan(np.radians(P[m][r['id']]['fov'])/2)) for m in ENS]))); q = np.isfinite(lg) & np.isfinite(lz)
            np.savez_compressed(f'{a[1]}/blind/{fn}.npz', rgb=rgb, logz=lz.astype(np.float16), f=fx); np.savez_compressed(f'{a[1]}/blindgt/{fn}.npz', rgb=rgb, logz=lg.astype(np.float16), f=float(z['K'][0, 0])); J.append(dict(id=r['id'], family=r['family'], scene=r['scene'], npz=fn+'.npz')); T.append(dict(id=r['id'], family=r['family'], e_ens=float(np.median(lz[q]-lg[q])), ln_f=float(np.log(fx/z['K'][0, 0])), gt_share=float(q.mean())))
        [open(f'{a[1]}/{k}/index.jsonl', 'w').writelines(json.dumps(r)+'\n' for r in J) for k in ('blind', 'blindgt')]; open(f'{a[1]}/truth.jsonl', 'w').writelines(json.dumps(r)+'\n' for r in T); print('packed', len(T))
    elif a[0] == 'ask':
        ask(a[1], a[2], a[3], opt['ids'].split(',') if 'ids' in opt else None)
    elif a[0] == 'hidden':
        hidden(*a[1:4])
    elif a[0] == 'measure':
        d, raw, out, sw = a[1:5]; R = rows(d); Q = collections.defaultdict(dict); [Q[r['id']].__setitem__(r['k'], r['part_hidden']) for r in rd(f'{raw}/hidden.jsonl')]; A = {r['id']: r for r in rd(f'{raw}/lists.jsonl')}; N = {r['name']: tryj(r['text']) for r in rd(f'{raw}/names.jsonl')}; done = {r['id'] for r in rd(out)}; todo = [r for r in R if r['id'] not in done]; np.random.seed(0); fam = collections.Counter(); nf = len({r['family'] for r in R}); every = -(-int(opt.get('npics', 20))//nf); seg = Sam(sw); err = collections.Counter(); t0 = time.time()
        if 'pics' in opt:
            os.makedirs(opt['pics'], exist_ok=True)
        with open(out, 'a') as f:
            for r in todo:
                t = time.time(); z = np.load(f"{d}/{r['npz']}")
                try:
                    o, D = one(r, z, A.get(r['id']), N, seg, Q[r['id']])
                except Exception as e:
                    err[type(e).__name__] += 1; print('ERROR', r['id'], type(e).__name__, str(e)[:200], flush=True); o, D = dict(id=r['id'], family=r['family'], c=None, covered=False, n=0, c_v1=None, covered_v1=False, n_v1=0, error=f'{type(e).__name__}: {str(e)[:200]}'), []
                fam[r['family']] += 1
                if 'pics' in opt and fam[r['family']] <= every:
                    cv2.imwrite(f"{opt['pics']}/{r['npz'][:-4]}.jpg", draw(z, D, f"{r['id']}  c {o['c']}  text {o.get('c_text')}  flat {o.get('c_flat')}  ext {o.get('c_ext')}  up {o.get('up')} share {o.get('up_share')}"), [1, 88])
                [d_.pop('mask', None) for d_ in D]; f.write(json.dumps(dict(o, sec_vlm=(A.get(r['id']) or {}).get('sec'), sec_measure=round(time.time()-t, 2), details=D))+'\n'); f.flush()
        R = rd(out); W = collections.Counter(x['reason'] or 'valid' for r in R for x in r['details']); print('DONE', len(R), 'images,', len(todo), 'now,', round((time.time()-t0)/max(1, len(todo)), 2), 's/img; errors', dict(err)); print('without the hidden-part rule: covered', sum(r['covered_v1'] for r in R), 'valid objects', sum(r['n_v1'] for r in R)); print('covered', sum(r['covered'] for r in R), {k: f"{sum(r['covered'] for r in R if r['family'] == k)}/{sum(r['family'] == k for r in R)}" for k in sorted({r['family'] for r in R})}); print('objects', sum(W.values()), dict(W.most_common())); print('images with an empty list', sum(not r['details'] for r in R), 'broken answers', sum(bool(r.get('answer_error')) for r in R), 'gravity not found', sum(r.get('up_share', 0) <= 0 for r in R))
    elif a[0] == 'check':
        T = {r['id']: r for r in rd(f'{a[1]}/truth.jsonl')}; R = [r for r in rd(a[2]) if r['covered']]
        for k in ('TUM-Ref', 'ARKitScenes-video', ''):
            q = [r for r in R if k in r['family']]; e = np.array([T[r['id']]['e_ens'] for r in q])*(not opt.get('gt'))
            for c in ('c', 'c_text', 'c_flat', 'c_ext', 'c_step'):
                g = np.array([r[c] is not None for r in q], bool); s = e[g]+np.array([r[c] for r in q if r[c] is not None]); print(f'{k or "all":18s} {c:7s} n {g.sum():3d}  ensemble mean {e[g].mean():+.3f} sd {e[g].std():.3f}   source mean {s.mean():+.3f} sd {s.std():.3f}  corr {np.corrcoef(e[g], s)[0, 1] if e.any() else 0:+.2f}  median |source| {np.median(abs(s)):.3f}')
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
