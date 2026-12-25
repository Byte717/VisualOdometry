"""Claim 1, section 4: the masks of every photo, made by one fixed detector before any truth. No depth model runs here; nobody looks at a photo.
usage: python x6_masks.py make <work dir of x6_truth.py cut> <mask dir>     GPU; prints counts only
       python x6_masks.py pick <npz dir> <work dir>                         exposed Argoverse 2: one photo per drive, cut 4:3 as wide as the photo allows
       python x6_masks.py rate <work dir> <mask dir> <labels.jsonl>         exposed photos with labelled boxes: how many over 20 pixels high the detector hits
       python x6_masks.py selftest                                          made-up data, no detector, no GPU
Mask dir: <id>.png = truth mask (on foot people and vehicles; on trucks cabin and trailer only), <id>.fit.png = mask for the fit of part (b) (people and vehicles as well, in both sets); 0 = leave out, 255 = keep; size of the cut.
masks.jsonl: id, set, scene, kind, mask_sha256, fit_sha256, cut_sha256, detector, found. detector.json: models with revision and weights' SHA-256, thresholds, words, sizes, versions, SHA-256 of this file. Its own SHA-256 is the name `detector` that x6_truth.py writes into truth.jsonl.
Order: Grounding DINO finds boxes on the photo reduced to 380 pixels for 65 degrees (every cut: 380 wide; a photo that is not cut: the same scale), SAM 2.1 makes one mask per box, the union is enlarged to the photo without blending. No photo is enlarged for the detector.
Cabin and trailer: no detector and no hand-drawn mask. The truck is the box around all its sensors, prolonged 20 m backwards, from the ground to 4 m. A pixel is masked if its line of sight stays over .5 m inside this box. With the public calibration the two front cameras stand 4 cm behind the front of the box and look ahead, so no pixel of the
65-degree cut is masked; the trailer cannot be in the picture. What is left of the cabin is masked by the laser itself (x6_truth.py): a cell whose nearest point lies in the sensors' box or within .5 m of it has no truth."""
import glob
import json
import os
import sys
import tempfile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

import x6_truth as t

REPO = {'IDEA-Research/grounding-dino-base': '12bdfa3120f3e7ec7b434d90674b3396eccf88eb', 'facebook/sam2.1-hiera-large': '665f8e2ad61cf5f53d65644ff27c8ee525124610'}
BOX, TEXT, WORDS, WIDE = .25, .20, ('person', 'bicycle', 'motorcycle', 'car', 'bus', 'truck'), 380
TRAILER, TALL = 20., 4.                        # metres behind the last sensor, and above the ground
HIGH, HIT = 20, .3                             # rate: smallest labelled height in pixels of the photo the detector gets; share of a labelled box that must be masked


# ---- detector ----
class Eyes:
    """Grounding DINO boxes for all words at once, then a SAM 2.1 mask for each. Files of the pinned revisions on disk only."""
    def __init__(self, dev='cuda'):
        os.environ['HF_HUB_OFFLINE'] = '1'
        import torch, transformers
        from huggingface_hub import hf_hub_download
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, Sam2Model, Sam2Processor
        a, b = (os.path.dirname(hf_hub_download(k, 'config.json', revision=v, local_files_only=True)) for k, v in REPO.items()); assert (os.path.basename(a), os.path.basename(b)) == tuple(REPO.values()); torch.manual_seed(0); self.t, self.dev = torch, dev; self.text = ' '.join(w+'.' for w in WORDS)
        self.dp = AutoProcessor.from_pretrained(a, local_files_only=True); self.d = AutoModelForZeroShotObjectDetection.from_pretrained(a, local_files_only=True).to(dev).eval(); self.sp = Sam2Processor.from_pretrained(b, local_files_only=True); self.s = Sam2Model.from_pretrained(b, local_files_only=True).to(dev).eval()
        self.record = dict(models=[dict(name=k, revision=v, weights_sha256=t.sha(f'{p}/model.safetensors')) for (k, v), p in zip(REPO.items(), (a, b))], versions=dict(torch=torch.__version__, transformers=transformers.__version__), device=dev)

    def __call__(self, rgb):
        """Boxes (n, 4), scores, words, masks (n, h, w)."""
        with self.t.inference_mode():
            q = self.dp(images=rgb, text=self.text, return_tensors='pt').to(self.dev); o = self.dp.post_process_grounded_object_detection(self.d(**q), q['input_ids'], threshold=BOX, text_threshold=TEXT, target_sizes=[rgb.shape[:2]])[0]; B = o['boxes'].cpu()
            if not len(B):
                return np.zeros((0, 4)), np.zeros(0), [], np.zeros((0, *rgb.shape[:2]), bool)
            q = self.sp(images=rgb, input_boxes=[B.tolist()], return_tensors='pt').to(self.dev); m = self.s(**q, multimask_output=False); m = self.sp.post_process_masks(m.pred_masks.cpu(), q['original_sizes'].cpu())[0][:, 0].numpy().astype(bool)
        assert m.shape == (len(B), *rgb.shape[:2]), m.shape; return B.numpy(), o['scores'].cpu().numpy(), list(o.get('text_labels') or o['labels']), m


def record(eyes):
    return dict(**eyes.record, box_threshold=BOX, text_threshold=TEXT, words=list(WORDS), text=' '.join(w+'.' for w in WORDS), width_of_65_degrees=WIDE, reduced_by='cv2.INTER_AREA', enlarged_by='cv2.INTER_NEAREST_EXACT', opencv=cv2.__version__, numpy=np.__version__, truck=dict(behind_m=TRAILER, tall_m=TALL, inside_m=t.MARGIN), code=t.sha(__file__))


# ---- masks ----
def reduced(r):
    """Size for the detector: 380 pixels for 65 degrees. Never larger than the photo."""
    s = min(1, WIDE/(4*round(min(r['K'][0][0], r['K'][1][1])*t.HALF/2))); return tuple(round(x*s) for x in r['wh'])


def found(eyes, img, r):
    """People and vehicles: 0 on them, 255 elsewhere; and the detector's boxes in pixels of the reduced photo."""
    w = reduced(r); s = img if w == tuple(r['wh']) else cv2.resize(img, w, interpolation=cv2.INTER_AREA); B, S, L, M = eyes(cv2.cvtColor(s, cv2.COLOR_BGR2RGB)); return cv2.resize(np.where(M.any(0), 0, 255).astype(np.uint8), tuple(r['wh']), interpolation=cv2.INTER_NEAREST_EXACT), B, S, L


def truck_body(r):
    """0 where the line of sight stays over .5 m inside the truck."""
    lo, hi = np.array(r['body'][0]), np.array(r['body'][1]); lo[0] -= TRAILER; lo[2], hi[2] = min(lo[2], 0), max(hi[2], TALL); K = np.array(r['K']); v, u = np.mgrid[:r['wh'][1], :r['wh'][0]]; D = np.stack([(u-K[0, 2])/K[0, 0], (v-K[1, 2])/K[1, 1], np.ones(u.shape)], -1); D = D/np.linalg.norm(D, axis=-1)[..., None]@Rotation.from_quat(np.array(r['cam']['q'])[[1, 2, 3, 0]]).as_matrix().T
    with np.errstate(divide='ignore', invalid='ignore'):
        a, b = (lo-r['cam']['t'])/D, (hi-r['cam']['t'])/D
    into, out = np.maximum(np.fmin(a, b).max(-1), 0), np.fmax(a, b).min(-1); return np.where(out-into > t.MARGIN, 0, 255).astype(np.uint8)


def make(work, out, eyes=None):
    R = t.rows_of(f'{work}/photos.jsonl'); os.makedirs(out, exist_ok=True); eyes = eyes or Eyes(); [os.remove(f) for f in glob.glob(f'{out}/masks.jsonl')]; t.put(f'{out}/detector.json', json.dumps(record(eyes), indent=1, sort_keys=True)); D = t.sha(f'{out}/detector.json'); L = []
    for r in R:
        img = cv2.imread(f"{work}/{r['id']}.png"); assert img is not None and img.shape[:2] == tuple(r['wh'][::-1]), r['id']; m, B, S, W = found(eyes, img, r); a = truck_body(r) if r['set'] == 'trucks' else m; f = [f"{out}/{r['id']}{x}.png" for x in ('', '.fit')]; assert cv2.imwrite(f[0], a) and cv2.imwrite(f[1], np.minimum(a, m))
        L.append(dict(id=r['id'], set=r['set'], scene=r['scene'], kind=r['kind'], mask_sha256=t.sha(f[0]), fit_sha256=t.sha(f[1]), cut_sha256=t.sha(f"{work}/{r['id']}.png"), detector=D, found=len(B), own=bool((a == 0).any() and r['set'] == 'trucks'), boxes=np.round(B, 1).tolist(), scores=np.round(S, 3).tolist(), labels=W))
    t.put(f'{out}/masks.jsonl', ''.join(json.dumps(q)+'\n' for q in L)); print('photos', len(L), '| with people or vehicles found', sum(q['found'] > 0 for q in L), '| truck photos with their own cabin or trailer in the picture', sum(q['own'] for q in L), 'of', sum(q['set'] == 'trucks' for q in L), '| detector', D[:12])


# ---- exposed photos with labels ----
def pick(src, work):
    """The middle photo of each drive, cut 4:3 around the lens centre as wide as the photo allows (47 degrees, because 65 do not fit)."""
    by = {}; [by.setdefault(r['scene'], []).append(r) for r in t.rows_of(f'{src}/index.jsonl')]; os.makedirs(work, exist_ok=True); O = []
    for s in sorted(by):
        r = by[s][len(by[s])//2]; z = np.load(f"{src}/{r['npz']}"); K = z['K'].astype(float); K = np.array([[K[0, 0], 0, K[0, 2]], [0, K[0, 0], K[1, 2]], [0, 0, 1]]); h, w = z['rgb'].shape[:2]; half = (min(K[0, 2]+.5, w-.5-K[0, 2])-2)/K[0, 0]
        c, C, _ = t.cut(cv2.cvtColor(z['rgb'], cv2.COLOR_RGB2BGR), K, [0., 0, 0, 0], False, r['id'], r['npz'], half); n = f'p{len(O):02d}'; cv2.imwrite(f'{work}/{n}.png', c); O.append(dict(id=n, source=r['id'], set='wanderland', kind='exposed', scene=s, K=C.tolist(), wh=[c.shape[1], c.shape[0]]))
    t.put(f'{work}/photos.jsonl', ''.join(json.dumps(r)+'\n' for r in O)); print('photos', len(O), 'cuts', sorted({tuple(r['wh']) for r in O}))


def iou(a, b):
    w, h = (max(0, min(a[i+2], b[i+2])-max(a[i], b[i])) for i in (0, 1)); return w*h/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-w*h)


def rate(work, masks, labels):
    """labels: one line per photo, id and boxes [word, x0, y0, x1, y1] in pixels of the cut. Hit = at least .3 of the labelled box is masked; printed beside: a detector box with an overlap of .5 or more."""
    R = {r['id']: r for r in t.rows_of(f'{work}/photos.jsonl')}; M = {q['id']: q for q in t.rows_of(f'{masks}/masks.jsonl')}; O = []
    for q in t.rows_of(labels):
        r = R[q['id']]; s = reduced(r)[0]/r['wh'][0]; g = cv2.imread(f"{masks}/{q['id']}.fit.png", 0) == 0; k = r['wh'][0]/reduced(r)[0]
        for w, *b in q['boxes']:
            x0, y0, x1, y1 = (int(round(x)) for x in b); O.append(('person' if w == 'person' else 'vehicle', (y1-y0)*s, g[y0:y1, x0:x1].mean(), max([iou(b, [x*k for x in c]) for c in M[q['id']]['boxes']] or [0])))
    for w in ('person', 'vehicle'):
        X = [o for o in O if o[0] == w]; big = [o for o in X if o[1] > HIGH]; print(f'{w}: over {HIGH} px high for the detector: {len(big)}, hit {sum(o[2] >= HIT for o in big)} by mask, {sum(o[3] >= .5 for o in big)} by box | smaller: {len(X)-len(big)}, hit {sum(o[2] >= HIT for o in X if o[1] <= HIGH)}')
    return O


# ---- made-up data ----
def selftest():
    bad = []

    def say(name, ok, *a):
        print('ok  ' if ok else 'FAIL', name, *a, flush=True); bad.append(name) if not ok else None
    # sizes: every cut goes to 380 x 285; photos that are not cut keep the scale; a small one is not enlarged
    f = lambda f, w, h: reduced(dict(K=[[f, 0, 0], [0, f, 0]], wh=[w, h])); x = [f(1190.5, 1516, 1137), f(595, 760, 570), f(297.6, 380, 285), f(640, 816, 612), f(400, 508, 381), f(400, 800, 800), f(640, 1980, 943), f(150, 192, 144)]; say('sizes for the detector', x == [(380, 285)]*5+[(598, 598), (922, 439), (192, 144)], x)
    with tempfile.TemporaryDirectory() as d:
        class Fake:                            # finds everything bright in red, in two boxes: the first mask holds the upper half, the second all of it
            record = dict(models=['made up'])

            def __call__(self, rgb):
                m = rgb[..., 0] > 128; y, x = np.nonzero(m); up = m & (np.arange(len(m))[:, None] < np.median(y if len(y) else [0])); return (np.array([[x.min(), y.min(), x.max()+1, y.max()+1]]*2, float), np.array([.9, .8]), ['car', 'truck'], np.stack([up, m])) if len(x) else (np.zeros((0, 4)), np.zeros(0), [], np.zeros((0, *m.shape), bool))
        # the public calibration of the two front cameras and a rear one: nothing of the truck ahead, the trailer behind
        q = lambda yaw: Rotation.from_matrix(Rotation.from_euler('z', yaw, degrees=True).as_matrix()@t.LAY).as_quat()[[3, 0, 1, 2]].tolist(); body = [[-.86, -1.45, .57], [5.26, 1.41, 3.32]]; row = lambda n, yaw, at, wh, c: dict(id=n, set='trucks', kind='trucks', scene=n, K=[[640, 0, c[0]], [0, 640, c[1]], [0, 0, 1]], wh=list(wh), cam=dict(q=q(yaw), t=at), body=body)
        cut, wide = ((816, 612), (407.5, 305.5)), ((1980, 943), (960, 520)); F = [(n, y, at, k) for n, y, at in (('left', 7., [5.22, 1.29, 2.11]), ('right', -7.7, [5.23, -1.31, 2.09])) for k in (cut, wide)]; x = [float((truck_body(row(n, y, at, *k)) == 0).mean()) for n, y, at, k in F]; m = truck_body(row('back', 123., [5.05, 1.37, 2.12], *wide))[520] == 0
        # looking back from y = 1.37 inside a box that ends at 1.41: over .5 m inside from 180-asin(.04/.5) = 175.4 degrees on, so 640*tan(52.4 deg) = 831 pixels left of the centre
        turned = [float((truck_body(row('t', y, [5.22, 1.29, 2.11], *cut)) == 0).mean()) for y in (90., 180.)]; say('cabin and trailer: share of the two front photos that is masked, cut and wide; none', x == [0]*4, x); say('rear camera: the trailer begins where the hand calculation says', abs(int(np.flatnonzero(m).max())-(960-831)) <= 2 if m.any() else False, int(np.flatnonzero(m).max()) if m.any() else None, 960-831); say('a camera that looks to the side sees no truck, one that looks back sees it', turned[0] == 0 and turned[1] > .4, turned)
        # through the files: truth and fit mask of both sets, enlarged without blending, at the right place, read by x6_truth.py. The red patch is found, the blue one is not
        G = np.zeros((612, 816, 3), np.uint8); G[200:400, 300:500] = 0, 0, 255; G[450:550, 600:700] = 255, 0, 0; A = [dict(row('truck', 7., [5.22, 1.29, 2.11], *cut)), dict(id='foot', set='wanderland', kind='wanderland', scene='f', K=[[640, 0, 407.5], [0, 640, 305.5], [0, 0, 1]], wh=[816, 612]), dict(id='empty', set='wanderland', kind='wanderland', scene='e', K=[[640, 0, 407.5], [0, 640, 305.5], [0, 0, 1]], wh=[816, 612])]; os.makedirs(f'{d}/w')
        [cv2.imwrite(f"{d}/w/{r['id']}.png", G*(r['id'] != 'empty')) for r in A]; t.put(f'{d}/w/photos.jsonl', ''.join(json.dumps(r)+'\n' for r in A)); make(f'{d}/w', f'{d}/m', Fake()); M = {(r['id'], k): t.read_mask(r, f'{d}/m', f'{d}/w', k) for r in A for k in (False, True)}; off = lambda m: np.array([np.flatnonzero((m == 0).any(i))[j]+j for i in (0, 1) for j in (0, -1)])+[0, 1, 0, 1]; e = [off(M[k])-[300, 500, 200, 400] for k in (('truck', True), ('foot', False), ('foot', True))]
        say('trucks: people and vehicles only in the fit mask; on foot in both; nothing found, nothing masked; only 0 and 255', (M['truck', False] == 255).all() and all((M['empty', k] == 255).all() for k in (0, 1)) and np.array_equal(M['truck', True], M['foot', True]) and np.array_equal(M['foot', False], M['foot', True]) and all(set(np.unique(m)) <= {0, 255} for m in M.values())); say('the enlarged mask lies within one pixel of the reduced photo (2.1 of the cut)', max(np.abs(x).max() for x in e) <= 2.2, [x.tolist() for x in e])
        L = {q['id']: q for q in t.rows_of(f'{d}/m/masks.jsonl')}; a = json.load(open(f'{d}/m/detector.json')); say('lines and detector record', all(q['detector'] == t.sha(f'{d}/m/detector.json') and q['mask_sha256'] == t.sha(f"{d}/m/{k}.png") for k, q in L.items()) and (a['box_threshold'], a['text_threshold'], a['text'], a['width_of_65_degrees'], a['code']) == (.25, .2, 'person. bicycle. motorcycle. car. bus. truck.', 380, t.sha(__file__)))
        class Dies(Fake):                      # a second run that is cut off at the second photo
            n = 0

            def __call__(self, rgb):
                self.n += 1; assert self.n < 2, 'cut off'; return super().__call__(rgb)
        x = t.quiet(make, f'{d}/w', f'{d}/m', Dies())[1]; say('masks that are made again and cut off leave no old masks.jsonl', x == 'cut off' and not os.path.exists(f'{d}/m/masks.jsonl')); make(f'{d}/w', f'{d}/m', Fake()); t.mask_lines.cache_clear()
        t.put(f'{d}/l.jsonl', json.dumps(dict(id='foot', boxes=[['car', 300, 200, 500, 400], ['person', 600, 100, 640, 190], ['person', 0, 0, 10, 20]]))+'\n'); O = rate(f'{d}/w', f'{d}/m', f'{d}/l.jsonl'); say('rate: one car hit, one person missed, one person too small', [(o[0], o[1] > 20, o[2] >= .3, o[3] >= .5) for o in O] == [('vehicle', True, True, True), ('person', True, False, False), ('person', False, False, False)])
        d2 = open(f'{d}/w/foot.png', 'ab'); d2.write(b'x'); d2.close(); x = t.quiet(t.read_mask, A[1], f'{d}/m', f'{d}/w')[1]; say('a cut that changed after its mask was made stops', 'is not the one' in x, x)
    print('failed:', bad or 'none'); return len(bad)


def main(argc, *argv):
    cv2.setNumThreads(1); run = dict(make=make, pick=pick, rate=rate, selftest=selftest).get(argv[1] if argc > 1 else '')
    if not run:
        print(__doc__); return 2
    o = run(*argv[2:]); return o if isinstance(o, int) else 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
