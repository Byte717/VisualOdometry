"""X39 stage 0 (CPU, stored labels, no depth truth): how far each teacher's camera-unknown (U) focal is from the EXIF focal on Commons
photos, how much depth scale that focal would move, and which EXIF to trust. Rules (pre-registration, read first):
research_autonomy/experiments/X39_exif_focal/RULES.md. Nothing here is a test result: Commons photos are training-pool photos.

usage: python stage0.py --root $NG --out DIR [--manifest M] [--candidates C] [--selection S] [--exif-extra X] [--sources commons]
                        [--boot 2000] [--k-sample 2000] [--full-check] [--allow-partial]
       python stage0.py extract-exif --dump D --manifest M --out X [--sources commons]
              (optional, before the run: focus-distance, lens and macro EXIF fields of the pool photos from the Commons image-table dump;
               the acquisition's normalised EXIF does not keep them. One pass over the dump, CPU only.)
Inputs: $NG/manifests/images.jsonl (SHARD_FORMAT images contract + acquisition extras fov_rule, focal35_source, group);
        $NG/labels/<teacher>_U/ (done shards only, read with shards.py; the scalar members of each label, plus the depth map of the five
        pool teachers for photos without an EXIF focus distance (close-focus fallback), unless --full-check decodes everything);
        the acquisition candidates file $NG/stage/commons/candidates.jsonl (full normalised EXIF incl. Software and the EXIF pixel
        dimensions; needed by trust rules M5-M7); optional --exif-extra (default $NG/manifests/x39_exif_extra.jsonl, from extract-exif);
        optional $NG/labels/<teacher>_K/ for the K-direct elasticity check.
Outputs (atomic): DIR/summary.json, photos.csv, focal.csv, movement.csv, trust.csv, bins.csv, scenarios.csv, k_direct.csv, REPORT.md.
Exit: 0 = verdict GO, BIAS ONLY or DROP written; 4 = INVALID or PREVIEW (summary says why); 2 = usage or input error.

Notation (RULES section 3): lt(fov) = ln tan(fov/2); for teacher t, rho_t = lt(fov_t) - lt(fov_exif) = ln(f_exif / f_t) (> 0: the teacher's
focal is too short, its field of view too wide, its depth too small). Ensemble = equal-log mean over the five pool teachers:
rho_ens = mean_t rho_t (= the trainer's consensus focal, targets._focal). Movement of depth scale if the focal were EXIF: m = a * rho (ln units).
De-biased: r = rho_ens - b_class, b_class = the camera class's lower median of signed rho_ens on the same photos (RULES section 9).
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import os
import re
import socket
import sys
import time
import zipfile
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NEXTGEN = os.path.dirname(HERE)
if NEXTGEN not in sys.path:
    sys.path.insert(0, NEXTGEN)
import acquire  # noqa: E402  (the acquisition's EXIF conventions: fov_x_deg, aspect_class, EDIT_SW)
import shards  # noqa: E402  (SHARD_FORMAT v1.2 label readers)

VERSION = 'x39-stage0-v2'
POOL = ('moge2', 'metricanything_pointmap', 'foundationgeo', 'unik3d', 'unidepth_v2')   # = configs/p3x_exif_*.json pool_teachers_k
START = 'moge2_vitb'                                                                     # the student's initialisation, reported apart
TEACHERS = POOL + (START,)
ESTIMATORS = POOL + ('ens', START)
# Elasticity a (central, low, high): X40 analyze.out.txt, pooled six-set slope of e_K - e_U on rho, and the lowest / highest per-set slope.
ELASTICITY = {'moge2': (.76, .62, .92), 'metricanything_pointmap': (.73, .56, .86), 'foundationgeo': (.75, .57, .88),
              'unik3d': (.64, .48, .70), 'unidepth_v2': (.63, .33, .78), 'moge2_vitb': (.75, .56, .92)}   # vitb not measured: MoGe-type
A_STUDENT = (.75, .56, .92)                  # MoGe-2 ViT-B student: the MoGe-type pooled value and the MoGe-type per-set range (assumed)
LEVELS = ('central', 'low', 'high')
F_MARK = .08                                 # (i): median |r| (de-biased) on the scenario's photos; .75 x .08 = .06 ln = 6.2% depth > X38a's 5%
MOVE = math.log(1.05)                        # a 5% depth-scale movement, in ln units
SHARE_MARK = .30                             # (ii): share with |r| >= RESID_MARK
RESID_MARK = .087                            # ~ ln 1.05 / .56: a focal residual that moves depth >= 5% even at the low MoGe-type elasticity
A_MARK = A_STUDENT[1]                        # .56, the low MoGe-type elasticity: RESID_MARK ~ MOVE / A_MARK = .0871
GROSS, TEACHER_GROSS, C_AGREE = math.log(1.5), math.log(1.25), 4
MIN_T, MIN_CLUSTERS, MIN_COVERAGE, MAX_VIOLATIONS, MIN_CAND = 5000, 200, .95, .001, .99
MIN_GROUP, RATIO_TOL, MODULE_TOL, NATIVE_SHARE, SUPPORT_SHARE = 5, .03, .05, .6, .03
CLOSE_M = 1.0                                # close focus: an EXIF focus/subject distance < 1 m (review F3)
NEAR_DEPTH_M = 1.5                           # fallback without an EXIF distance: pool-ensemble median depth < 1.5 m (teacher-informed by depth)
ULTRAWIDE_F35 = 20.                          # fisheye-range sensitivity: f35 < 20 mm
SEED = 20261228
BUCKETS = ((35., 'wide'), (70., 'normal'), (float('inf'), 'tele'))   # f35 < 35, 35 <= f35 < 70, >= 70 mm
BINS = (14, 20, 24, 28, 35, 50, 70, 105, 150, 200, 300.01)
CLASSES = ('phone', 'ilc', 'compact_other', 'unknown')
CONVENTIONS = ('diagonal', 'width_43')       # the mark is computed under both; GO needs GO under both (review F1)
STATUS_ORDER = ('DROP', 'BIAS ONLY', 'GO')   # the final verdict is the lowest over the four scenarios
HARD = ('acq_breach', 'ratio_outlier', 'phone_f35_not_module', 'aspect_not_native', 'software_other', 'fisheye_lens')
SOFT = ('inferred_crop_factor', 'downsized_after_capture', 'exif_dims_missing', 'small_camera_group', 'ultrawide_lt20')
SURVIVE = ('close_focus',)                   # not a T exclusion: the verdict must survive excluding these photos
PC2_BIAS = {'phone': .15, 'ilc': -.12, 'compact_other': .10, 'unknown': .20}   # planted per-class constants of control PC2

# ---------------------------------------------------------------- cameras
_STOP = {'corporation', 'corp', 'co', 'ltd', 'inc', 'imaging', 'optical', 'company', 'electronics', 'digital', 'solutions', 'eastman',
         'mobile', 'communications', 'technology', 'technologies', 'camera', 'cameras', 'the', 'ag', 'gmbh', 'kk'}
PHONE_MAKES = re.compile(r'^(?:apple|google|huawei|honor|xiaomi|redmi|poco|oneplus|oppo|vivo|realme|motorola|htc|lge|lg|nokia|hmd|blackberry|rim|'
                         r'fairphone|meizu|zte|lenovo|asus|sony ericsson|sony mobile|nothing|essential|sharp|kyocera|alcatel|tcl|infinix|tecno|'
                         r'wiko|bq|micromax|nubia|leeco|letv|coolpad|doogee|ulefone|umidigi|oukitel)\b')
PHONE_MODEL = re.compile(r'iphone|ipad|ipod|\b(?:sm|gt|sgh|sch|shv|shw|sc)-[a-z0-9]|galaxy|pixel|nexus|xperia|lumia|\bmoto\b|redmi|\bmi \d|'
                         r'\bmi\d|\bpoco|\bcph\d|\brmx\d|zenfone|\bxq-|\bso-\d')
SONY_PHONE = re.compile(r'^(?:[a-z]\d{4}|so-\w+|sov\d+|sog\d+|xq-\w+|\d{3}so)$')
ILC_MODEL = re.compile(r'\beos\b|eos[- ]?\d|\bnikon (?:d\d|z ?\d|z ?f|df\b|1 )|\bilce|\bilca|\bnex-|\bslt-|\bdslr-|\bx-(?:t|e|pro|h|s|a|m)\d|'
                       r'\bx100|\bgfx|\be-(?:m|p|pl|pm)\d|\bom-\d|\be-\d{1,3}\b|\b(?:dmc|dc)-(?:g|gh|gx|gf|s\d)|\bpentax k|\bk-\d|\bk\d{1,2}d\b|'
                       r'\bist\b|\b645|leica (?:m|sl|cl|tl|s)\b|\bsigma (?:sd|fp)|hasselblad|\bnx\d|\bnx-|\bnx mini')
CAMERA_MAKES = re.compile(r'^(?:canon|nikon|sony|fujifilm|fuji|panasonic|olympus|om|pentax|ricoh|kodak|casio|leica|samsung|gopro|dji|minolta|'
                          r'konica|sigma|hewlett|hp|agfa|agfaphoto|benq|vivitar|polaroid|sanyo|praktica|rollei|toshiba|hasselblad|phase|epson|'
                          r'jvc|parrot|insta360|xiaoyi|yi|zeiss|nikon1)\b')
FOUR_THIRDS = re.compile(r'olympus|\bom\b|panasonic (?:dmc|dc)-g|\bgfx|hasselblad|\b645|\bphase\b')
PROCESSOR = re.compile(r'photo ?professional|\bdpp\b|view ?nx|capture ?nx|nx ?studio|image ?data ?converter|imaging ?edge|olympus (?:viewer|workspace|master)|'
                       r'workspace|camera utility|\braw\b|convert|studio|viewer|\bedit|windows|microsoft|quicktime|corel|\bnik\b|ufraw|bibble|'
                       r'imagemagick|graphicconverter|\bpreview\b|google photos|exiftool|exiv2|geosetter|jhead|batch|resiz|ps express|canva|meitu|'
                       r'facetune|prisma|gallery|open ?camera|camera ?\+|procamera|camera ?fv|halide|moment|filmic|blackmagic|vsco', re.I)
# In-camera strings only. A bare 'camera' is not enough (third-party camera apps can zoom or crop: review F5); a camera app counts as
# firmware only with a maker, chip or phone-OS name (MediaTek, Google, HDR+) or the photo's own make/model.
FIRMWARE = re.compile(r'^(?:v|ver|version|fw|firmware|build)?[\s.:_-]*\d[\w.()\s/_-]*$|^[a-z0-9]*\d[a-z0-9._()-]*$|(?:^|\W)hdr\+|'
                      r'\b(?:ios|ipados|android|miui|hyperos|emui|harmonyos|magic ?os|one ?ui|oxygenos|coloros|funtouch|originos|flyme|'
                      r'lineageos|google camera|mediatek camera|firmware)\b', re.I)
# Close focus and lens (review F3, F6). Keys are compared after lower-casing and removing non-alphanumerics (as acquire.norm_exif).
DIST_KEY = re.compile(r'^(?:subjectdistance|approximatefocusdistance|focusdistance|focusdistanceupper)$')
EXTRA_KEY = re.compile(r'subjectdistance|focusdistance|focusrange|lens|macro|magnif|closeup|scene')
MACRO_LENS = re.compile(r'macro|micro[- ]?nikkor|\bmp-e\b|\bmicro\b(?!\s*(?:four|4/3))', re.I)
FISHEYE = re.compile(r'fish[- ]?eye|circular fish', re.I)
MACRO_ON = {'1', 'on', 'macro', 'yes', 'true', 'super macro', 'supermacro', 'macro on'}


def _norm(s):
    return re.sub(r'\s+', ' ', re.sub(r'[^a-z0-9.+\- ]', ' ', str(s or '').lower())).strip()


def camera_id(make, model):
    """Cluster name of a camera model: first make word that is not a company suffix, '|', the model without a repeated make. '' if both missing."""
    mk, md = _norm(make), _norm(model)
    toks = [t for t in re.split(r'[\s.,]+', mk) if t and t not in _STOP]
    m0 = toks[0] if toks else ''
    for pre in (mk, m0):
        if pre and md.startswith(pre + ' '):
            md = md[len(pre) + 1:]
            break
    return f'{m0}|{md}' if (m0 or md) else ''


def camera_class(make, model, src):
    """'phone' | 'ilc' (interchangeable-lens: DSLR, mirrorless; also every sensor-table body) | 'compact_other' (known camera maker:
    compacts, bridge, action, drones) | 'unknown' (no make/model, or not recognised)."""
    mk, md = _norm(make), _norm(model)
    s = f'{mk} {md}'.strip()
    if not s:
        return 'unknown'
    if PHONE_MODEL.search(s) or PHONE_MAKES.match(mk) or (mk.startswith('sony') and SONY_PHONE.match(md.replace('sony ', ''))):
        return 'phone'
    if src == 'table' or ILC_MODEL.search(s):
        return 'ilc'
    if CAMERA_MAKES.match(mk) or CAMERA_MAKES.match(md):
        return 'compact_other'
    return 'unknown'


def bucket(f35):
    for hi, name in BUCKETS:
        if f35 < hi:
            return name
    return 'tele'


def software_kind(sw, make, model):
    """'none' | 'editor' (acquisition's EDIT_SW: such photos should not be in the pool) | 'firmware' (in-camera / phone OS / build id /
    a string naming the camera) | 'other' (any other program: raw converters, viewers, metadata tools, unknown)."""
    s = ' '.join(str(sw or '').split()).strip()
    if not s:
        return 'none'
    if acquire.EDIT_SW.search(s):
        return 'editor'
    if PROCESSOR.search(s):
        return 'other'
    low, mk, md = s.lower(), camera_id(make, '').split('|')[0], _norm(model)
    if FIRMWARE.search(low) or (len(mk) >= 3 and mk in low) or (len(md) >= 3 and md in _norm(low)):
        return 'firmware'
    return 'other'


def _nkey(k):
    return re.sub(r'[^a-z0-9]', '', str(k).lower())


def _distance_m(v):
    """EXIF/XMP/maker-note distance in metres (plain, a fraction, or with mm/cm/m); inf for 'infinity' codes; None if unknown (0, unparsable)."""
    s = str(v).strip().lower()
    if 'inf' in s:
        return float('inf')
    m = re.match(r'\s*(\d+(?:\.\d+)?)\s*(?:/\s*(\d+(?:\.\d+)?))?\s*(mm|cm|m)?\b', s)
    if not m:
        return None
    den = float(m.group(2)) if m.group(2) else 1.
    if den <= 0:
        return None
    x = float(m.group(1)) / den / {'mm': 1000., 'cm': 100.}.get(m.group(3), 1.)
    return None if x <= 0 else (float('inf') if x >= 4e6 else x)      # 0 = unknown; 0xFFFFFFFF (/1 or /1000) = infinity


def _magnification(v):
    s = str(v).strip().lower()
    m = re.match(r'\s*(\d+(?:\.\d+)?)\s*(?::\s*(\d+(?:\.\d+)?))?', s)
    if not m:
        return None
    return float(m.group(1)) / float(m.group(2)) if m.group(2) and float(m.group(2)) > 0 else float(m.group(1))


def focus_info(ex):
    """Raw EXIF-like dict -> (has_distance, close_exif, fisheye, lens string). close_exif: a focus/subject distance < 1 m, SubjectDistanceRange
    = macro, a macro lens name, a magnification >= .1, or a macro/close-up mode. Unknown or absent fields never flag."""
    d = {_nkey(k): v for k, v in (ex or {}).items()}
    dist = [x for x in (_distance_m(v) for k, v in d.items() if DIST_KEY.match(k)) if x is not None]
    close = bool(dist) and min(dist) < CLOSE_M
    if str(d.get('subjectdistancerange', '')).strip().lower() in ('1', 'macro'):
        close = True
    lens = ' '.join(str(v) for k, v in d.items() if 'lens' in k and 'serial' not in k and isinstance(v, (str, int, float)))
    if MACRO_LENS.search(lens):
        close = True
    for k, v in d.items():
        low = str(v).strip().lower()
        if 'magnif' in k and (_magnification(v) or 0) >= .1:
            close = True
        elif 'macro' in k and low in MACRO_ON:
            close = True
        elif ('scene' in k or 'closeup' in k) and ('macro' in low or 'close' in low):
            close = True
    fisheye = bool(FISHEYE.search(lens)) or any('fisheye' in k and str(v).strip().lower() in MACRO_ON for k, v in d.items())
    return bool(dist), close, fisheye, lens


# ---------------------------------------------------------------- math
def lt(fov_deg):
    """ln tan(fov/2), fov in degrees (vectorised, float64)."""
    return np.log(np.tan(np.radians(np.asarray(fov_deg, np.float64)) / 2))


def fov_of(lt_value):
    return np.degrees(2 * np.arctan(np.exp(np.asarray(lt_value, np.float64))))


def h01(seed, s):
    return int.from_bytes(hashlib.sha1(f'{seed}|{s}'.encode()).digest()[:8], 'big') / 2.0 ** 64


def compute_rho(fov, fov_exif):
    """fov: {teacher: array of U fov (deg, NaN = no label)}; -> {teacher: rho_t, 'ens': mean over POOL (NaN unless all five), 'spread': sd over POOL}."""
    le = lt(fov_exif)
    out = {t: lt(fov[t]) - le for t in fov}
    stack = np.stack([out[t] for t in POOL])
    ok = np.isfinite(stack).all(0)
    with np.errstate(invalid='ignore'):
        out['ens'] = np.where(ok, stack.mean(0), np.nan)
        out['spread'] = np.where(ok, stack.std(0), np.nan)
    return out


def consensus_flag(rho):
    """Gross outlier by teacher consensus: |rho_ens| > ln 1.5 and >= 4 of the 5 pool teachers individually |rho_t| > ln 1.25 on the same side.
    A FLAG only: EXIF is never changed, and the primary set keeps flagged photos (RULES section 7)."""
    e = rho['ens']
    agree = sum(((np.abs(rho[t]) > TEACHER_GROSS) & (np.sign(rho[t]) == np.sign(e))).astype(int) for t in POOL)
    return np.isfinite(e) & (np.abs(e) > GROSS) & (agree >= C_AGREE)


def lower_median(v):
    v = np.sort(np.asarray(v, np.float64))
    return float(v[(len(v) - 1) // 2]) if len(v) else float('nan')


def passes(F, S):
    return bool(F >= F_MARK and S >= SHARE_MARK)


def decide(F, S, raw_F, raw_S):
    """GO: the de-biased marks pass. BIAS ONLY: they fail but the raw marks pass (a constant per-class recalibration suffices). DROP: neither."""
    return 'GO' if passes(F, S) else ('BIAS ONLY' if passes(raw_F, raw_S) else 'DROP')


def combine(statuses):
    """The final verdict is the lowest status over the scenarios (DROP < BIAS ONLY < GO): GO needs GO everywhere."""
    return min(statuses, key=STATUS_ORDER.index) if statuses else 'DROP'


def debias(rho_ens, cls, m):
    """b = {class: lower median of signed rho_ens over m & class} (fitted on the same photos); residual r = rho_ens - b_class on m, NaN elsewhere."""
    b, r = {}, np.full(len(rho_ens), np.nan)
    for c in CLASSES:
        mc = m & (cls == c) & np.isfinite(rho_ens)
        if mc.any():
            b[c] = lower_median(rho_ens[mc])
            r[mc] = rho_ens[mc] - b[c]
    return b, r


def mark_eval(rho_ens, cls, m):
    """The marks on the photos m: raw (on rho_ens) and de-biased (on r); status by decide()."""
    m = m & np.isfinite(rho_ens)
    x = np.abs(rho_ens[m])
    b, r = debias(rho_ens, cls, m)
    y = np.abs(r[m])
    out = dict(photos=int(m.sum()), raw_F=lower_median(x), raw_S=float(np.mean(x >= RESID_MARK)) if len(x) else float('nan'),
               F=lower_median(y), S=float(np.mean(y >= RESID_MARK)) if len(y) else float('nan'), bias={c: rnd(v) for c, v in b.items()})
    out['status'] = decide(out['F'], out['S'], out['raw_F'], out['raw_S'])
    return out, r


class Boot:
    """Cluster bootstrap: each replicate draws the camera-model clusters with replacement (as many as there are); a photo weighs the number of
    times its cluster was drawn. Statistics: lower weighted median (smallest x whose cumulative weight >= half), weighted share, weighted OLS."""
    def __init__(self, codes, B, seed=SEED, chunk=200):
        self.c = np.asarray(codes, np.int64)
        nc = int(self.c.max()) + 1 if len(self.c) else 0
        rng = np.random.default_rng(seed)
        self.C = rng.multinomial(nc, np.full(nc, 1. / nc), size=B).astype(np.float32) if (nc and B) else np.zeros((0, max(nc, 1)), np.float32)
        self.B, self.chunk = int(B), int(chunk)

    def _chunks(self):
        for a in range(0, self.B, self.chunk):
            yield self.C[a:a + self.chunk]

    def median(self, v, m):
        idx = np.flatnonzero(m & np.isfinite(v))
        if not len(idx):
            return float('nan'), np.full(self.B, np.nan)
        o = idx[np.argsort(v[idx], kind='stable')]
        vs, cc, reps = v[o], self.c[o], []
        for Cb in self._chunks():
            cum = np.cumsum(Cb[:, cc], 1)
            tot = cum[:, -1]
            pos = np.minimum((cum < (tot / 2)[:, None]).sum(1), len(vs) - 1)
            reps.append(np.where(tot > 0, vs[pos], np.nan))
        return float(vs[(len(vs) - 1) // 2]), (np.concatenate(reps) if reps else np.zeros(0))

    def share(self, ind, m):
        idx = np.flatnonzero(m)
        if not len(idx):
            return float('nan'), np.full(self.B, np.nan)
        x, cc, reps = ind[idx].astype(np.float32), self.c[idx], []
        for Cb in self._chunks():
            W = Cb[:, cc]
            tot = W.sum(1)
            with np.errstate(invalid='ignore', divide='ignore'):
                reps.append(np.where(tot > 0, W @ x / tot, np.nan))
        return float(x.mean()), (np.concatenate(reps) if reps else np.zeros(0))

    def debiased(self, rho_ens, cls, m):
        """Replicates of (F, S) of the de-biased mark with the class biases refitted in every replicate (weighted lower medians)."""
        idx = np.flatnonzero(m & np.isfinite(rho_ens))
        if not len(idx):
            return np.full(self.B, np.nan), np.full(self.B, np.nan)
        x, cc, ci_ = rho_ens[idx], self.c[idx], np.array([CLASSES.index(c) for c in cls[idx]])
        breps = np.zeros((len(CLASSES), self.B))
        for j, c in enumerate(CLASSES):
            mc = np.zeros(len(rho_ens), bool)
            mc[idx[ci_ == j]] = True
            if mc.any():
                breps[j] = np.nan_to_num(self.median(rho_ens, mc)[1])        # a class not drawn has no weight in that replicate
        Fr, Sr, a = [], [], 0
        for Cb in self._chunks():
            W = Cb[:, cc]
            R = np.abs(x[None, :] - breps[ci_, a:a + len(Cb)].T)
            o = np.argsort(R, 1, kind='stable')
            Rs, Ws = np.take_along_axis(R, o, 1), np.take_along_axis(W, o, 1)
            cum = np.cumsum(Ws, 1)
            tot = cum[:, -1]
            pos = np.minimum((cum < (tot / 2)[:, None]).sum(1), len(x) - 1)
            with np.errstate(invalid='ignore', divide='ignore'):
                Fr.append(np.where(tot > 0, Rs[np.arange(len(Cb)), pos], np.nan))
                Sr.append(np.where(tot > 0, (W * (R >= RESID_MARK)).sum(1) / tot, np.nan))
            a += len(Cb)
        return np.concatenate(Fr), np.concatenate(Sr)

    def ols(self, x, y, m):
        """slope, intercept of y on x (photo weights), and replicate slopes."""
        idx = np.flatnonzero(m & np.isfinite(x) & np.isfinite(y))
        if len(idx) < 3:
            return float('nan'), float('nan'), np.full(self.B, np.nan)
        xx, yy, cc = x[idx], y[idx], self.c[idx]
        b, a = np.polyfit(xx, yy, 1)
        reps = []
        for Cb in self._chunks():
            W = Cb[:, cc].astype(np.float64)
            Sw, Sx, Sy, Sxx, Sxy = W.sum(1), W @ xx, W @ yy, W @ (xx * xx), W @ (xx * yy)
            with np.errstate(invalid='ignore', divide='ignore'):
                reps.append((Sw * Sxy - Sx * Sy) / (Sw * Sxx - Sx * Sx))
        return float(b), float(a), (np.concatenate(reps) if reps else np.zeros(0))


def ci(reps):
    r = np.asarray(reps, np.float64)
    r = r[np.isfinite(r)]
    return [round(float(np.percentile(r, 2.5)), 5), round(float(np.percentile(r, 97.5)), 5)] if len(r) else [None, None]


def rnd(x, k=5):
    return None if x is None or not np.isfinite(x) else round(float(x), k)


# ---------------------------------------------------------------- reading
class _Slice(io.RawIOBase):
    """Read-only window [off, off+size) of an open binary file: lets zipfile read one tar member's npz without reading its depth map."""
    def __init__(self, f, off, size):
        super().__init__()
        self.f, self.off, self.size, self.pos = f, off, size, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, p, whence=0):
        self.pos = {0: p, 1: self.pos + p, 2: self.size + p}[whence]
        return self.pos

    def readinto(self, b):
        n = max(0, min(len(b), self.size - self.pos))
        self.f.seek(self.off + self.pos)
        data = self.f.read(n)
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


_HDR = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}


def label_scalars(f, off, size, want_depth=False):
    """The 0-d members of one label (SHARD_FORMAT v1.2) and the shape/dtype of its maps from the npy headers; raises ValueError on a contract
    violation. The maps are decompressed only with want_depth: then 'lnd' = median of logd over valid pixels (ln metres; NaN if none)."""
    with zipfile.ZipFile(_Slice(f, off, size)) as z:
        if set(z.namelist()) != {k + '.npy' for k in shards.LABEL_KEYS}:
            raise ValueError(f'members {sorted(z.namelist())}')
        d = {}
        for k in ('fov_x', 'w', 'h', 'own_mask', 'tokens', 'teacher', 'cam'):
            with z.open(k + '.npy') as m:
                a = np.lib.format.read_array(m, allow_pickle=False)
            if a.ndim != 0 or (k in shards.LABEL_DTYPES and a.dtype != shards.LABEL_DTYPES[k]) or (k in ('teacher', 'cam') and a.dtype.kind != 'U'):
                raise ValueError(f'{k}: {a.dtype} {a.shape}')
            d[k] = a
        hw = shards.label_size(int(d['h']), int(d['w']))
        maps = {}
        for k in ('logd', 'valid'):
            with z.open(k + '.npy') as m:
                if want_depth:
                    a = np.lib.format.read_array(m, allow_pickle=False)
                    shape, dt, maps[k] = a.shape, a.dtype, a
                else:
                    ver = np.lib.format.read_magic(m)
                    if ver in _HDR:
                        shape, _, dt = _HDR[ver](m)
                    else:
                        a = np.lib.format.read_array(m, allow_pickle=False)
                        shape, dt = a.shape, a.dtype
            if tuple(shape) != hw or np.dtype(dt) != shards.LABEL_DTYPES[k]:
                raise ValueError(f'{k}: {dt} {shape}, expected {hw}')
    fov = float(d['fov_x'])
    if not 0 < fov < 180 or str(d['cam']) not in shards.CAMS:
        raise ValueError(f'fov_x {fov} cam {d["cam"]}')
    out = dict(fov=fov, w=int(d['w']), h=int(d['h']), teacher=str(d['teacher']), cam=str(d['cam']))
    if want_depth:
        v = maps['valid'] == 1
        out['lnd'] = float(np.median(maps['logd'][v].astype(np.float64))) if v.any() else float('nan')
    return out


def read_teacher(root, teacher, cam, keys, shard_of, sizes, full_check=False, depth=None):
    """-> (fov array aligned with keys (NaN = no usable label), median log depth array (NaN unless depth[j]), stats Counter, provenance dict).
    Only shards listed complete in done.jsonl."""
    ldir = shards.label_dir(root, teacher, cam)
    fov, lnd, st = np.full(len(keys), np.nan), np.full(len(keys), np.nan), Counter()
    depth = np.zeros(len(keys), bool) if depth is None else depth
    prov = dict(dir=ldir, exists=os.path.isdir(ldir))
    if not prov['exists']:
        st['no_label_dir'] = len(keys)
        return fov, lnd, st, prov
    done = shards.read_done(ldir)
    want = defaultdict(list)
    for j, k in enumerate(keys):
        want[shard_of[k]].append(j)
    for i in sorted(want):
        js = want[i]
        if i not in done:
            st['shard_not_done'] += len(js)
            continue
        p = shards.label_shard(root, teacher, cam, i)
        if not os.path.exists(p):
            st['shard_file_missing'] += len(js)
            continue
        if full_check and shards.sha256_file(p) != done[i].get('label_sha256'):
            st['shard_sha256_differs'] += len(js)
            continue
        ti = shards.TarIndex(p)
        js = sorted(js, key=lambda j: ti.members.get(keys[j] + '.npz', (-1, 0))[0])     # forward-only reads within the shard file
        with open(p, 'rb') as f:
            for j in js:
                mem = ti.members.get(keys[j] + '.npz')
                if mem is None:
                    st['no_member'] += 1
                    continue
                try:
                    if full_check:
                        d = shards.decode_label(ti.read(keys[j] + '.npz'))
                        v = d['valid'] == 1
                        s = dict(fov=float(d['fov_x']), w=int(d['w']), h=int(d['h']), teacher=str(d['teacher']), cam=str(d['cam']),
                                 lnd=float(np.median(d['logd'][v].astype(np.float64))) if v.any() else float('nan'))
                    else:
                        s = label_scalars(f, *mem, want_depth=bool(depth[j]))
                except Exception as e:                              # noqa: BLE001 - counted, never silent
                    st['contract_violation'] += 1
                    if len(prov.setdefault('violations', [])) < 5:
                        prov['violations'].append(f'{keys[j]}: {type(e).__name__}: {str(e)[:120]}')
                    continue
                if (s['teacher'], s['cam']) != (teacher, cam):
                    st['wrong_teacher_or_cam'] += 1
                    continue
                if (s['w'], s['h']) != sizes[j]:
                    st['size_differs_from_manifest'] += 1
                    continue
                fov[j] = s['fov']
                if depth[j]:
                    lnd[j] = s.get('lnd', float('nan'))
                st['labelled'] += 1
        ti.close()
    fails = {r['key'] for r in shards.read_failures(ldir)}
    st['labeller_failures'] = sum(k in fails for k in keys)
    R = list(done.values())
    prov.update(done_shards=len(done), dtype=sorted({str(r.get('dtype', 'fp32')) for r in R}), code_digest=sorted({str(r.get('code_digest')) for r in R}),
                weights=sorted({json.dumps(r.get('weights'), sort_keys=True) for r in R}), smoke_fov=sorted({str(r.get('smoke_fov')) for r in R}),
                tokens_arg=sorted({str(r.get('tokens_arg')) for r in R}))
    return fov, lnd, st, prov


def read_manifest(path, sources, excluded):
    rows, funnel, null = [], Counter(), Counter()
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            funnel['manifest_photos'] += 1
            if sources and r.get('source') not in sources:
                continue
            funnel['source_photos'] += 1
            if r['key'] in excluded:
                funnel['excluded_after_shard'] += 1
                continue
            if r.get('split', 'train') != 'train':
                funnel['dev_holdout_not_read'] += 1
                continue
            if r.get('fov_x_exif') is None:
                funnel['fov_x_exif_null'] += 1
                null[f"{r.get('fov_rule')}|{acquire.aspect_class(r['w'], r['h']) or 'other'}"] += 1
                continue
            funnel['exif_pool'] += 1
            rows.append(r)
    return rows, funnel, null


def _num(x):
    try:
        x = float(x)
        return x if math.isfinite(x) else float('nan')
    except (TypeError, ValueError):
        return float('nan')


def pool_arrays(rows):
    ex = [r.get('exif') or {} for r in rows]
    P = dict(key=[r['key'] for r in rows], shard=np.array([int(r['shard']) for r in rows], np.int64), licence=[r.get('licence') or '' for r in rows],
             w=np.array([int(r['w']) for r in rows]), h=np.array([int(r['h']) for r in rows]),
             fov_exif=np.array([float(r['fov_x_exif']) for r in rows]), f35=np.array([_num(e.get('focal35_mm')) for e in ex]),
             focal_mm=np.array([_num(e.get('focal_mm')) for e in ex]), make=[str(e.get('make') or '') for e in ex],
             model=[str(e.get('model') or '') for e in ex], src=np.array([str(r.get('focal35_source') or '') for r in rows]),
             fov_rule=[str(r.get('fov_rule')) for r in rows])
    n = len(rows)
    P['cam'] = [camera_id(P['make'][i], P['model'][i]) for i in range(n)]
    P['cls'] = np.array([camera_class(P['make'][i], P['model'][i], P['src'][i]) for i in range(n)])
    P['aspect'] = np.array([acquire.aspect_class(int(P['w'][i]), int(P['h'][i])) or 'other' for i in range(n)])
    P['bucket'] = np.array([bucket(x) if np.isfinite(x) else 'none' for x in P['f35']])
    P['cluster'] = [c if c else 'photo:' + P['key'][i] for i, c in enumerate(P['cam'])]
    names = sorted(set(P['cluster']))
    code = {c: j for j, c in enumerate(names)}
    P['code'] = np.array([code[c] for c in P['cluster']], np.int64)
    # 35 mm conventions (review F1): the width convention maps the long side to 36 mm; on 4:3 it gives a field of view 4.0% wider in tan
    width = np.array([acquire.fov_x_deg(f, int(w), int(h), 'width') if np.isfinite(f) and f > 0 else np.nan
                      for f, w, h in zip(P['f35'], P['w'], P['h'])])
    tag43 = (P['aspect'] == '4:3') & (P['src'] == 'exif')
    P['fov_exif_conv'] = {'diagonal': P['fov_exif'], 'width_43': np.where(tag43, width, P['fov_exif']),
                          'width_phone43_only': np.where(tag43 & (P['cls'] == 'phone'), width, P['fov_exif'])}
    return P


def load_extra(paths, keys):
    """{key: raw EXIF-like dict} merged from extract-exif output files (lines {key, exif}) and candidates records; only the pool's keys."""
    want, out = set(keys), {}
    for p in paths:
        if not p or not os.path.exists(p):
            continue
        with open(p) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if r.get('key') in want and isinstance(r.get('exif'), dict):
                        out.setdefault(r['key'], {}).update(r['exif'])
    return out


def close_focus_flags(P, extra, lnd_ens):
    """close_focus = EXIF close focus (distance, macro range, lens name, magnification, macro mode) | (no EXIF focus distance & pool-ensemble
    median depth < 1.5 m; this part is teacher-informed by depth, not by rho)."""
    n = len(P['key'])
    has_d, close_exif, fish = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, bool)
    lens = [''] * n
    for i, k in enumerate(P['key']):
        has_d[i], close_exif[i], fish[i], lens[i] = focus_info(extra.get(k))
    near = np.isfinite(lnd_ens) & (lnd_ens < math.log(NEAR_DEPTH_M))
    return dict(close_focus=close_exif | (~has_d & near), close_focus_exif=close_exif, near_scene_depth=near, has_distance=has_d,
                fisheye_lens=fish), lens


def exif_floor(P, lens, m):
    """EXIF noise floor from repeated settings (review F4): within groups of identical camera model, lens (if known) and focal_mm, the written
    focal35 should be identical (focal35 = focal x crop factor); spread = |ln f35 - group median| (= the spread of lt(fov_exif) at a fixed aspect).
    It sees only inconsistent writing, not a consistent error. Plus whole-mm rounding of focal35: at most .5/f35 in ln, typically .25/f35."""
    g = defaultdict(list)
    for i in np.flatnonzero(m & (P['src'] == 'exif') & (P['focal_mm'] > 0) & (P['f35'] > 0)):
        if P['cam'][i]:
            g[(P['cam'][i], lens[i], round(float(P['focal_mm'][i]), 2))].append(i)
    dev, ng, spread = [], 0, 0
    for idx in g.values():
        if len(idx) >= 2:
            lf = np.log(P['f35'][idx])
            d = np.abs(lf - np.median(lf))
            dev.extend(d.tolist())
            ng += 1
            spread += bool(d.max() > 1e-9)
    dev = np.array(dev)
    rnd_floor = .25 / P['f35'][m & (P['src'] == 'exif')]
    return dict(groups=ng, photos=len(dev), groups_with_spread=spread, median_abs_dev=rnd(lower_median(dev)) if len(dev) else None,
                p90_abs_dev=rnd(np.percentile(dev, 90)) if len(dev) else None, mean_abs_dev=rnd(dev.mean()) if len(dev) else None,
                rounding_typical_median=rnd(lower_median(rnd_floor)) if len(rnd_floor) else None,
                width_vs_diagonal_on_43=rnd(math.log(36 * 1.25 / acquire.FF_DIAG)))


# ---------------------------------------------------------------- trust rules (metadata only; RULES section 7)
def _support(vals, tol):
    s = np.sort(vals)
    return np.searchsorted(s, vals + tol, 'right') - np.searchsorted(s, vals - tol, 'left') - 1


def trust_flags(P, cand, fisheye=None):
    """-> (flags {rule: bool array}, unchecked {rule: count}). cand: {key: candidate record} or None (rules M5-M7 then unchecked).
    fisheye: the fisheye-lens flag from focus_info (lens names; unchecked where no lens name is known)."""
    n = len(P['key'])
    F = {r: np.zeros(n, bool) for r in HARD + SOFT}
    U = Counter()
    F['ultrawide_lt20'] = P['f35'] < ULTRAWIDE_F35
    if fisheye is not None:
        F['fisheye_lens'] = np.asarray(fisheye, bool).copy()
    groups = defaultdict(list)
    for i, c in enumerate(P['cam']):
        if c:
            groups[c].append(i)
    F['inferred_crop_factor'] = P['src'] == 'table'
    F['acq_breach'] |= np.array([r != 'ok' for r in P['fov_rule']])
    sizes = np.zeros(n, np.int64)
    for c, idx in groups.items():
        sizes[idx] = len(idx)
    F['small_camera_group'] = sizes < MIN_GROUP
    ev = {r: np.zeros(n, bool) for r in ('ratio_outlier', 'phone_f35_not_module', 'aspect_not_native')}
    for c, idx in groups.items():
        idx = np.array(idx)
        # M2 ratio_outlier: implied crop factor f35/focal_mm unlike the same camera model's other photos
        r = idx[(P['src'][idx] == 'exif') & (P['focal_mm'][idx] > 0) & (P['f35'][idx] > 0)]
        if len(r) >= MIN_GROUP:
            need = max(2, math.ceil(SUPPORT_SHARE * (len(r) - 1)))
            F['ratio_outlier'][r] = _support(np.log(P['f35'][r] / P['focal_mm'][r]), RATIO_TOL + .5 / P['f35'][r]) < need
            ev['ratio_outlier'][r] = True
        # M3 phone_f35_not_module: a phone focal35 that the same phone model rarely uses (digital zoom / crop between modules)
        ph = idx[(P['cls'][idx] == 'phone') & (P['f35'][idx] > 0)]
        if len(ph) >= MIN_GROUP:
            need = max(2, math.ceil(SUPPORT_SHARE * (len(ph) - 1)))
            F['phone_f35_not_module'][ph] = _support(np.log(P['f35'][ph]), np.full(len(ph), MODULE_TOL)) < need
            ev['phone_f35_not_module'][ph] = True
        # M4 aspect_not_native: the stored aspect is not the camera model's usual (native) aspect
        native = None
        if len(idx) >= MIN_GROUP:
            a, k = Counter(P['aspect'][idx]).most_common(1)[0]
            native = a if k >= NATIVE_SHARE * len(idx) else None
        if native is None:
            cl, s = P['cls'][idx[0]], f'{_norm(P["make"][idx[0]])} {_norm(P["model"][idx[0]])}'
            native = '4:3' if cl == 'phone' else ('4:3' if FOUR_THIRDS.search(s) else '3:2') if cl == 'ilc' else None
        if native is not None:
            F['aspect_not_native'][idx] = P['aspect'][idx] != native
            ev['aspect_not_native'][idx] = True
    U['ratio_outlier'] = int(((P['src'] == 'exif') & ~ev['ratio_outlier']).sum())
    U['phone_f35_not_module'] = int(((P['cls'] == 'phone') & ~ev['phone_f35_not_module']).sum())
    U['aspect_not_native'] = int((~ev['aspect_not_native']).sum())
    if cand is None:
        for rule in ('software_other', 'downsized_after_capture', 'exif_dims_missing'):
            U[rule] = n
        return F, U
    for i, k in enumerate(P['key']):
        c = cand.get(k)
        if c is None:
            for rule in ('software_other', 'downsized_after_capture', 'exif_dims_missing'):
                U[rule] += 1
            continue
        e = c.get('exif') or {}
        kind = software_kind(f"{e.get('software', '')} {e.get('software2', '')}", P['make'][i], P['model'][i])
        F['software_other'][i] = kind == 'other'
        dz = _num(e.get('digital_zoom'))
        f35c = _num(e.get('focal35_mm'))           # review F7: the manifest's focal35 must be the one the trust rules read
        mism = P['src'][i] == 'exif' and not (np.isfinite(f35c) and abs(f35c - P['f35'][i]) <= 1e-6)
        F['acq_breach'][i] |= kind == 'editor' or bool(e.get('crop_hint')) or (np.isfinite(dz) and dz > 1.001) or mism
        dims = [(e.get(a), e.get(b)) for a, b in (('px_w', 'px_h'), ('img_w', 'img_h')) if _num(e.get(a)) > 0 and _num(e.get(b)) > 0]
        F['exif_dims_missing'][i] = not dims
        wf, hf = _num(c.get('w_file')), _num(c.get('h_file'))
        if dims and wf > 0 and hf > 0:
            F['downsized_after_capture'][i] = max(wf, hf) < .98 * max(float(dims[0][0]), float(dims[0][1]))
        elif dims:
            U['downsized_after_capture'] += 1
    return F, U


# ---------------------------------------------------------------- readout
def masks(P, has, flags, rho):
    L = has['pool_all']
    hard = np.zeros(len(L), bool)
    for r in HARD:
        hard |= flags[r]
    T = L & ~hard
    C = consensus_flag(rho)
    return dict(L=L, T=T, hard=hard, C=C, T_minus_C=T & ~C, T_32=T & (P['aspect'] == '3:2'))


def strata(P, base):
    out = [('all', base)]
    out += [(f'class={c}', base & (P['cls'] == c)) for c in CLASSES]
    out += [(f'crop_factor={s}', base & (P['src'] == s)) for s in ('exif', 'table')]
    out += [(f'bucket={b}', base & (P['bucket'] == b)) for _, b in BUCKETS]
    out += [(f'aspect={a}', base & (P['aspect'] == a)) for a in ('3:2', '4:3')]
    out += [(f'class={c},crop_factor={s}', base & (P['cls'] == c) & (P['src'] == s)) for c in ('ilc',) for s in ('exif', 'table')]
    return out


def focal_table(P, rho, M, has, boot):
    rows = []
    sets = [('T', M['T']), ('L', M['L']), ('T_minus_C', M['T_minus_C'])]
    for setname, base in sets:
        for sname, m0 in (strata(P, base) if setname == 'T' else [('all', base)]):
            for est in ESTIMATORS + (('ens_resid',) if setname == 'T' else ()):   # ens_resid: rho_ens minus the T-fitted class bias
                m = m0 & np.isfinite(rho[est]) & (has[START] if est == START else True)
                v = rho[est]
                n = int(m.sum())
                row = dict(set=setname, stratum=sname, estimator=est, photos=n, clusters=int(len(np.unique(P['code'][m]))))
                if n:
                    do_ci = est in ('ens', START, 'ens_resid') or sname == 'all'
                    med, reps = boot.median(np.abs(v), m) if do_ci else (lower_median(np.abs(v[m])), None)
                    row.update(median_abs=rnd(med), median_abs_ci=ci(reps) if reps is not None else None, mean_abs=rnd(np.mean(np.abs(v[m]))),
                               median_signed=rnd(lower_median(v[m])), share_gt_ln1_10=rnd(np.mean(np.abs(v[m]) > math.log(1.1)), 4),
                               share_gt_ln1_25=rnd(np.mean(np.abs(v[m]) > TEACHER_GROSS), 4), share_gt_ln1_5=rnd(np.mean(np.abs(v[m]) > GROSS), 4))
                rows.append(row)
    return rows


def movement_table(P, rho, M, has, boot):
    rows = []
    T = M['T']
    series = []
    for t in TEACHERS:
        for j, lev in enumerate(LEVELS):
            series.append((t, lev, ELASTICITY[t][j], ELASTICITY[t][j] * rho[t], T & np.isfinite(rho[t])))
        series.append((t, 'pure_rescale', 1., rho[t], T & np.isfinite(rho[t])))
    for j, lev in enumerate(LEVELS):
        m_ens = sum(ELASTICITY[t][j] * rho[t] for t in POOL) / len(POOL)
        series.append(('ens_target', lev, None, m_ens, T & np.isfinite(m_ens)))
    for j, lev in enumerate(LEVELS):
        series.append(('h4_student', lev, A_STUDENT[j], A_STUDENT[j] * rho['ens'], T & np.isfinite(rho['ens'])))
    for name, lev, a, m, msk in series:
        n = int(msk.sum())
        row = dict(series=name, level=lev, a=a, photos=n)
        if n:
            s5, reps = boot.share(np.abs(m) >= MOVE, msk) if lev == 'central' else (float(np.mean(np.abs(m[msk]) >= MOVE)), None)
            row.update(median_abs_ln=rnd(lower_median(np.abs(m[msk]))), median_signed_ln=rnd(lower_median(m[msk])), share_ge_5pct=rnd(s5, 4),
                       share_ge_5pct_ci=ci(reps) if reps is not None else None, share_ge_10pct=rnd(np.mean(np.abs(m[msk]) >= math.log(1.1)), 4),
                       median_abs_pct=rnd(100 * (math.exp(lower_median(np.abs(m[msk]))) - 1), 2))
        rows.append(row)
    return rows


def bins_table(P, rho, M):
    rows = []
    T = M['T']
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        m = T & (P['f35'] >= lo) & (P['f35'] < hi)
        row = dict(f35_from=lo, f35_to=hi, photos=int(m.sum()))
        for est in ESTIMATORS + ('ens_resid',):
            mm = m & np.isfinite(rho[est])
            row[f'{est}_n'] = int(mm.sum())
            row[f'{est}_median_signed'] = rnd(lower_median(rho[est][mm])) if mm.any() else None
            row[f'{est}_median_abs'] = rnd(lower_median(np.abs(rho[est][mm]))) if mm.any() else None
        rows.append(row)
    return rows


def rule_test(P, rho, flag, L, boot):
    """Stratified (class x focal bucket) difference of median |rho_ens|, flagged minus unflagged, within L; strata with >= 5 of each;
    combined with the flagged counts as weights; replicate-wise renormalised over the strata present. A rule 'is supported' if the interval > 0."""
    v = np.abs(rho['ens'])
    diffs, wts = [], []
    for c in CLASSES:
        for _, b in BUCKETS:
            s = L & np.isfinite(v) & (P['cls'] == c) & (P['bucket'] == b)
            f, u = s & flag, s & ~flag
            if f.sum() >= 5 and u.sum() >= 5:
                mf, rf = boot.median(v, f)
                mu, ru = boot.median(v, u)
                diffs.append((mf - mu, rf - ru))
                wts.append(float(f.sum()))
    if not diffs:
        return None, [None, None], 0
    w = np.array(wts)
    point = float(np.dot(w, [d[0] for d in diffs]) / w.sum())
    R = np.stack([d[1] for d in diffs])
    ok = np.isfinite(R)
    with np.errstate(invalid='ignore', divide='ignore'):
        reps = (np.where(ok, R, 0) * w[:, None]).sum(0) / (ok * w[:, None]).sum(0)
    return point, ci(reps), len(diffs)


def trust_table(P, rho, flags, unchecked, M, boot, selection):
    rows = []
    L = M['L']
    allf = dict(flags)
    allf['consensus_outlier'] = M['C']
    allf['any_hard'] = M['hard']
    kinds = {'close_focus': 'survival (the verdict must survive excluding it)', 'close_focus_exif': 'close focus, EXIF part',
             'near_scene_depth': 'close focus, teacher-depth part (used only without an EXIF distance)', 'consensus_outlier': 'consensus (flag only)'}
    for rule in HARD + ('any_hard',) + SOFT + ('close_focus', 'close_focus_exif', 'near_scene_depth', 'consensus_outlier'):
        f = allf[rule]
        kind = 'hard' if rule in HARD + ('any_hard',) else 'soft' if rule in SOFT else kinds[rule]
        d, dci, ns = rule_test(P, rho, f, L, boot) if (f & L).sum() >= 30 else (None, [None, None], 0)
        row = dict(rule=rule, kind=kind, flagged_exif_pool=int(f.sum()), flagged_L=int((f & L).sum()), share_L=rnd((f & L).sum() / max(1, L.sum()), 4),
                   unchecked_exif_pool=int(unchecked.get(rule, 0)), test_diff_median_abs_rho_ens=rnd(d), test_ci=dci, test_strata=ns,
                   supported=None if d is None or dci[0] is None else bool(dci[0] > 0))
        for c in CLASSES:
            mc = L & (P['cls'] == c)
            row[f'share_{c}'] = rnd((f & mc).sum() / max(1, mc.sum()), 4)
        for _, b in BUCKETS:
            mb = L & (P['bucket'] == b)
            row[f'share_{b}'] = rnd((f & mb).sum() / max(1, mb.sum()), 4)
        rows.append(row)
    for k, v in sorted((selection or {}).get('stats', {}).items()):
        if k.startswith('drop_exif_') or k in ('jpeg', 'drop_no_focal', 'drop_size_or_aspect', 'rows'):
            rows.append(dict(rule=f'acquisition:{k}', kind='acquisition (Commons dump scan, before download)', flagged_exif_pool=int(v)))
    return rows


# ---------------------------------------------------------------- controls (RULES section 8)
def run_controls(P, fov, M, rho_fn=compute_rho):
    out, ok = {}, True
    T = M['T']
    keys = P['key']
    # C0: the manifest's fov_x_exif is the acquisition's diagonal-convention angle of focal35_mm on the stored w x h
    ref = np.array([acquire.fov_x_deg(f, int(w), int(h)) if np.isfinite(f) and f > 0 else np.nan for f, w, h in zip(P['f35'], P['w'], P['h'])])
    good = np.abs(ref - P['fov_exif']) <= .01
    out['C0_manifest_fov_consistent'] = dict(share=rnd(good.mean() if len(good) else float('nan'), 5), need='>= .999', holds=bool(len(good) and good.mean() >= .999))
    ok &= out['C0_manifest_fov_consistent']['holds']
    # C1: the width convention lowers rho_ens by exactly ln(36 hypot(w,h) / (43.27 max(w,h))) (= ln(18/17.307) = .0392 on 4:3) on the 4:3
    # photos with an EXIF-written focal35, and leaves every other photo unchanged
    rw, rd = rho_fn(fov, P['fov_exif_conv']['width_43'])['ens'], rho_fn(fov, P['fov_exif'])['ens']
    expect = np.where(P['fov_exif_conv']['width_43'] != P['fov_exif'], np.log(36 * np.hypot(P['w'], P['h']) / (acquire.FF_DIAG * np.maximum(P['w'], P['h']))), 0.)
    ph43 = (P['aspect'] == '4:3') & (P['src'] == 'exif')
    fin = np.isfinite(rd) & np.isfinite(rw)
    dev = float(np.max(np.abs((rd - rw) - expect)[fin])) if fin.any() else 0.
    c1 = dict(photos_shifted=int((ph43 & fin).sum()), max_dev=dev, holds=bool(dev <= 1e-4 and np.all(expect[ph43] > .03) and np.all(expect[~ph43] == 0)))
    out['C1_convention_shift'] = c1
    ok &= c1['holds']
    # PC1: plant +.20 on every teacher's ln tan(fov/2) for a seeded 10% of T; the readout must return rho shifted by exactly .20 there, unchanged elsewhere
    base = rho_fn(fov, P['fov_exif'])
    sub = T & np.array([h01('x39-pc1', k) < .10 for k in keys])
    planted = {t: np.where(sub, fov_of(lt(fov[t]) + .20), fov[t]) for t in fov}
    pr = rho_fn(planted, P['fov_exif'])
    dev_in = max([float(np.nanmax(np.abs(pr[t][sub] - base[t][sub] - .20))) for t in list(fov) + ['ens'] if np.isfinite(base[t][sub]).any()] or [float('inf')])
    dev_out = max(float(np.nanmax(np.abs(pr[t][~sub] - base[t][~sub]))) if np.isfinite(base[t][~sub]).any() else 0. for t in list(fov) + ['ens'])
    h4 = float(np.nanmax(np.abs(A_STUDENT[0] * (pr['ens'][sub] - base['ens'][sub]) - A_STUDENT[0] * .20))) if sub.any() else float('inf')
    pc1 = dict(photos=int(sub.sum()), max_dev_planted=dev_in, max_dev_unplanted=dev_out, max_dev_h4_movement=h4,
               holds=bool(sub.sum() >= 1 and dev_in <= 1e-9 and dev_out == 0 and h4 <= 1e-9))
    out['PC1_planted_teacher_shift'] = pc1
    ok &= pc1['holds']
    # PC2: replace every teacher's fov on T by a planted error of known structure; the readout and the three-way mark must return it
    le = lt(P['fov_exif'])
    sign = np.where(np.array([h01('x39-pc2', k) < .5 for k in keys]), 1., -1.)
    u = np.array([h01('x39-pc2u', k) for k in keys])
    tix = np.flatnonzero(T)
    n_t = max(1, len(tix))
    bias = np.array([PC2_BIAS[c] for c in P['cls']])
    rank3 = np.zeros(len(keys))                            # per class by hash rank: 45% at 0, then +.085, then -.085 -> class median 0 exactly
    for c in CLASSES:
        ic = sorted(tix[P['cls'][tix] == c], key=lambda j: h01('x39-pc2b', keys[j]))
        n0 = math.ceil(.45 * len(ic))
        npl = len(ic) - n0 - (len(ic) - n0) // 2
        rank3[ic[n0:n0 + npl]], rank3[ic[n0 + npl:]] = .085, -.085
    cases = []

    def synth(delta):
        f = {t: np.where(T, fov_of(le + delta), np.nan) for t in POOL}
        f[START] = f[POOL[0]]
        r = rho_fn(f, P['fov_exif'])
        return mark_eval(r['ens'], P['cls'], T)
    tol_u = .6 / math.sqrt(n_t) + .01                     # 4 SE of the median of |U(-.3, .3)| (+ the class-bias fit)
    for name, delta, want, check in (
            ('scatter U(-.3,.3): de-biased F ~ .15', .6 * u - .3, 'GO', lambda e, r: abs(e['F'] - .15) <= tol_u),
            ('per-class constant bias only', bias, 'BIAS ONLY',
             lambda e, r: e['F'] <= 1e-9 and np.nanmax(np.abs(r[T])) <= 1e-9 and all(abs(e['bias'][c] - PC2_BIAS[c]) <= 1e-5 for c in e['bias'])),
            ('per-class bias + scatter U(-.3,.3)', bias + .6 * u - .3, 'GO', lambda e, r: abs(e['F'] - .15) <= tol_u),
            ('small scatter U(-.08,.08)', .16 * u - .08, 'DROP', lambda e, r: abs(e['F'] - .04) <= tol_u),
            ('(i) passes, (ii) fails: 45% at 0, 55% at +-.085', rank3, 'DROP', lambda e, r: abs(e['F'] - .085) <= 1e-9 and e['S'] == 0)):
        e, r = synth(delta)
        cases.append(dict(case=name, F=rnd(e['F'], 9), S=rnd(e['S'], 4), raw_F=rnd(e['raw_F'], 5), verdict=e['status'], want=want,
                          holds=bool(len(tix) and e['status'] == want and check(e, r))))
    rng = np.random.default_rng(SEED)
    s_shared = rng.normal(0, .14656, len(keys))           # rho_ens ~ N(0, .14656^2 + .05^2/5) = N(0, .14826^2): median |rho_ens| = .6745 * .14826 = .1000
    f = {t: np.where(T, fov_of(le + s_shared + rng.normal(0, .05, len(keys))), np.nan) for t in POOL}
    f[START] = f[POOL[0]]
    e, _ = mark_eval(rho_fn(f, P['fov_exif'])['ens'], P['cls'], T)
    tol = .4666 / math.sqrt(n_t) + .005                   # 4 SE of the sample median of |N(0, .14826^2)| (+ the class-bias fit)
    cases.append(dict(case='normal, expected de-biased median .100', F=rnd(e['F'], 5), want_F=.10, tol=rnd(tol, 5), holds=bool(len(tix) and abs(e['F'] - .10) <= tol)))
    out['PC2_synthetic_recovery'] = cases
    ok &= all(c['holds'] for c in cases)
    # PC3 (description, not a gate): planted EXIF errors x1.6 and x1.25 on a seeded 5% of T; how often the consensus flag catches them
    pc3 = {}
    for factor in (1.6, 1.25):
        sub3 = T & np.array([h01(f'x39-pc3-{factor}', k) < .05 for k in keys])
        fe = np.where(sub3, fov_of(le + sign * math.log(factor)), P['fov_exif'])
        r3 = rho_fn(fov, fe)
        c3 = consensus_flag(r3)
        pc3[f'x{factor}'] = dict(photos=int(sub3.sum()), recall=rnd(c3[sub3].mean() if sub3.any() else float('nan'), 4),
                                 flagged_unplanted=rnd(c3[T & ~sub3].mean() if (T & ~sub3).any() else float('nan'), 4))
    out['PC3_consensus_flag_recall'] = pc3
    out['all_hold'] = bool(ok)
    return out


# ---------------------------------------------------------------- K-direct elasticity check (optional; RULES section 6)
def k_direct(root, P, fov, M, n_sample, B):
    """For photos of T with both U and K labels of a teacher: delta = median over pixels valid in both of (logd_K - logd_U); regress on rho_t."""
    rows, summ = [], {}
    T = M['T']
    order = sorted(np.flatnonzero(T), key=lambda j: h01('x39-k', P['key'][j]))
    for t in TEACHERS:
        kdir = shards.label_dir(root, t, 'K')
        if not os.path.isdir(kdir):
            continue
        done_k, done_u = shards.read_done(kdir), shards.read_done(shards.label_dir(root, t, 'U'))
        smoke = sorted({str(r.get('smoke_fov')) for r in done_k.values()} - {'None'})
        if smoke:
            summ[t] = dict(skipped=f'smoke_fov {smoke}')
            continue
        idx_k, cache = {}, {}
        picked = []
        for j in order:
            if len(picked) >= n_sample:
                break
            i = int(P['shard'][j])
            if i not in done_k or i not in done_u or not np.isfinite(fov[t][j]):
                continue
            if i not in idx_k:
                pk = shards.label_shard(root, t, 'K', i)
                idx_k[i] = (shards.LabelShard(pk), shards.LabelShard(shards.label_shard(root, t, 'U', i))) if os.path.exists(pk) else None
            if idx_k[i] is None or (P['key'][j] + '.npz') not in idx_k[i][0].members:
                continue
            picked.append(j)
        for j in picked:
            K, U = idx_k[int(P['shard'][j])]
            try:
                dk, du = K.get(P['key'][j]), U.get(P['key'][j])
            except Exception:                                   # noqa: BLE001
                continue
            both = (dk['valid'] == 1) & (du['valid'] == 1)
            if both.sum() < 64:
                continue
            delta = float(np.median(dk['logd'].astype(np.float64)[both] - du['logd'].astype(np.float64)[both]))
            rho_t = float(lt(fov[t][j]) - lt(P['fov_exif'][j]))
            rows.append(dict(teacher=t, key=P['key'][j], code=int(P['code'][j]), rho=rho_t, delta=delta,
                             fov_k_minus_exif=float(dk['fov_x']) - float(P['fov_exif'][j])))
        for v in idx_k.values():
            if v:
                v[0].close()
                v[1].close()
        rt = [r for r in rows if r['teacher'] == t]
        if len(rt) < 3:
            summ[t] = dict(photos=len(rt))
            continue
        x, y = np.array([r['rho'] for r in rt]), np.array([r['delta'] for r in rt])
        bt = Boot(np.unique([r['code'] for r in rt], return_inverse=True)[1], B, SEED + 1)
        b, a, reps = bt.ols(x, y, np.ones(len(x), bool))
        res = y - (a + b * x)
        lo, hi = ELASTICITY[t][1], ELASTICITY[t][2]
        summ[t] = dict(photos=len(rt), slope=rnd(b, 4), slope_ci=ci(reps), intercept=rnd(a, 4), r2=rnd(1 - res.var() / y.var() if y.var() > 0 else float('nan'), 4),
                       x40_central=ELASTICITY[t][0], x40_range=[lo, hi], within_x40_range=bool(lo <= b <= hi),
                       max_abs_fov_k_minus_exif=rnd(max(abs(r['fov_k_minus_exif']) for r in rt), 6))
    return rows, summ


# ---------------------------------------------------------------- output
def _atomic(path, text):
    tmp = f'{path}.tmp{os.getpid()}'
    with open(tmp, 'w') as f:
        f.write(text)
    os.replace(tmp, path)


def _csv(path, rows):
    cols = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, extrasaction='ignore', lineterminator='\n')
    w.writeheader()
    for r in rows:
        w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()})
    _atomic(path, buf.getvalue())


def photo_rows(P, fov, rho, flags, M, has, lnd_ens, rho_width):
    rows = []
    for i, k in enumerate(P['key']):
        r = dict(key=k, shard=int(P['shard'][i]), licence=P['licence'][i], cluster=P['cluster'][i], cam_class=P['cls'][i], make=P['make'][i],
                 model=P['model'][i], focal35_source=P['src'][i], focal_mm=rnd(P['focal_mm'][i], 3), focal35_mm=rnd(P['f35'][i], 3),
                 w=int(P['w'][i]), h=int(P['h'][i]), aspect=P['aspect'][i], bucket=P['bucket'][i], fov_x_exif=rnd(P['fov_exif'][i], 4),
                 fov_x_exif_width_43=rnd(P['fov_exif_conv']['width_43'][i], 4))
        for t in TEACHERS:
            r[f'fov_{t}'] = rnd(fov[t][i], 4)
        for t in ESTIMATORS + ('ens_resid', 'spread'):
            r[f'rho_{t}'] = rnd(rho[t][i], 5)
        r['rho_ens_width_43'] = rnd(rho_width[i], 5)
        r['m_h4_central'] = rnd(A_STUDENT[0] * rho['ens'][i], 5)
        r['ln_depth_ens'] = rnd(lnd_ens[i], 4)
        for f in HARD + SOFT + ('close_focus', 'close_focus_exif', 'near_scene_depth', 'has_distance'):
            r[f] = int(flags[f][i])
        r.update(any_hard=int(M['hard'][i]), consensus_outlier=int(M['C'][i]), in_L=int(M['L'][i]), in_T=int(M['T'][i]))
        rows.append(r)
    return rows


def report_md(S):
    m = S['mark']
    p = m['primary']
    L = [f"# X39 stage 0 readout ({S['time']}, {VERSION})", '',
         f"**Verdict: {m['status']}**" + (f" (would be {m['would_be']})" if m['status'] in ('PREVIEW', 'INVALID') else ''),
         f"- consequence: {m['consequence']}",
         f"- reasons: {'; '.join(m['reasons']) or 'none'}",
         f"- primary (diagonal, T): de-biased F = median |r| = {rnd(p['F'])} {m['F_ci']} (>= {F_MARK}); S = share |r| >= {RESID_MARK} = {rnd(p['S'], 4)} {m['S_ci']} "
         f"(>= {SHARE_MARK}); raw F {rnd(p['raw_F'])}, raw S {rnd(p['raw_S'], 4)}; class biases {p['bias']}; robust (interval lower bounds pass): {m['robust']}",
         '- scenarios (status, de-biased F/S, raw F/S, photos):']
    for s in m['scenarios']:
        L.append(f"  - {s['convention']} on {s['set']}: {s['status']}, {rnd(s['F'])}/{rnd(s['S'], 4)}, raw {rnd(s['raw_F'])}/{rnd(s['raw_S'], 4)}, n {s['photos']}")
    L += [f"- per class (E share, T share, raw F, de-biased F, bias): {json.dumps(m['by_class'])}",
          f"- notes: {'; '.join(m['notes']) or 'none'}",
          f"- sensitivities: {json.dumps(m['sensitivity'])}",
          f"- EXIF noise floor (context): {json.dumps(S['exif_floor'])}; de-biased F minus the repeated-settings floor: {m['F_minus_floor']}",
          f"- sets: E {S['sets']['E']}, L {S['sets']['L']}, T {S['sets']['T']} ({S['sets']['T_clusters']} camera models), T-C {S['sets']['T_minus_C']}, "
          f"T minus close focus {S['sets']['T_minus_close_focus']}; coverage L/E {S['coverage']}; close-focus sources {json.dumps(S['close_focus_sources'])}",
          f"- controls hold: {S['controls']['all_hold']}", '', '## Median |rho| on T (all), ln units', '']
    for r in S['focal']:
        if r['set'] == 'T' and r['stratum'] == 'all':
            L.append(f"- {r['estimator']}: {r.get('median_abs')} {r.get('median_abs_ci')}, signed {r.get('median_signed')}, n {r['photos']}")
    L += ['', '## Movement if the focal were EXIF (median |a rho| as %, share >= 5%), central a; hypothetical K-mode response (RULES section 6)', '']
    for r in S['movement']:
        if r['level'] == 'central':
            L.append(f"- {r['series']} (a {r['a']}): {r.get('median_abs_pct')}%, share {r.get('share_ge_5pct')} {r.get('share_ge_5pct_ci')}")
    L += ['', '## Trust rules (share of L flagged; test = flagged minus unflagged median |rho_ens|)', '']
    for r in S['trust']:
        if not r['rule'].startswith('acquisition:'):
            L.append(f"- {r['rule']} ({r['kind']}): {r['share_L']}, test {r['test_diff_median_abs_rho_ens']} {r['test_ci']}, unchecked {r['unchecked_exif_pool']}")
    L += ['', f"K-direct: {json.dumps(S['k_direct'])}", '']
    return '\n'.join(L)


# ---------------------------------------------------------------- extra EXIF from the Commons dump (optional, before the run)
def extract_exif(dump, manifest, out, sources=('commons',)):
    """One pass over the Commons image-table dump: for the pool's photos (key = commons_<img_sha1>), keep the EXIF fields whose normalised
    name matches EXTRA_KEY (focus/subject distance, lens, macro, magnification, scene). Writes {key, exif} lines atomically; returns counts."""
    want = {}
    with open(manifest) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r.get('source') in sources and r['key'].startswith('commons_') and r.get('fov_x_exif') is not None:
                    want[r['key'][len('commons_'):]] = r['key']
    found, st = {}, Counter()
    with (gzip.open(dump, 'rb') if dump.endswith('.gz') else open(dump, 'rb')) as f:
        for r in acquire.iter_sql_rows(f, 'image'):
            st['rows'] += 1
            k = want.get((r.get('img_sha1') or b'').decode('ascii', 'replace'))
            if k is None or k in found:
                continue
            try:
                j = json.loads(acquire.sql_unescape(r.get('img_metadata') or b''))
            except (ValueError, UnicodeDecodeError):
                j = None
            d = j.get('data', j) if isinstance(j, dict) else {}
            keep = {}
            for kk, vv in (d.items() if isinstance(d, dict) else []):
                if isinstance(vv, dict):
                    vv = vv.get('x-default', vv.get('0'))
                if EXTRA_KEY.search(_nkey(kk)) and isinstance(vv, (str, int, float)):
                    keep[kk] = vv
            found[k] = keep
            if len(found) == len(want):
                break
    for k, e in found.items():
        has_d, close, fish, lens = focus_info(e)
        st['with_distance'] += has_d
        st['with_lens'] += bool(lens)
        st['close_focus'] += close
        st['fisheye'] += fish
    st.update(wanted=len(want), found=len(found))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    _atomic(out, ''.join(json.dumps({'key': k, 'exif': e}, sort_keys=True) + '\n' for k, e in sorted(found.items())))
    return dict(st)


# ---------------------------------------------------------------- main
def parse(argv):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--root', default=os.environ.get('NG') or f"/freespace/local/{os.environ.get('USER', 'nobody')}/ng")
    p.add_argument('--out', required=True)
    p.add_argument('--manifest')
    p.add_argument('--candidates', help='default $root/stage/commons/candidates.jsonl')
    p.add_argument('--selection', help='default $root/stage/commons/selection.json')
    p.add_argument('--exif-extra', help='default $root/manifests/x39_exif_extra.jsonl (extract-exif output), if present')
    p.add_argument('--sources', default='commons')
    p.add_argument('--boot', type=int, default=2000)
    p.add_argument('--k-sample', type=int, default=2000)
    p.add_argument('--full-check', action='store_true', help='decode every label with shards.decode_label and check shard sha256 (slow)')
    p.add_argument('--allow-partial', action='store_true', help='write a PREVIEW when inputs are incomplete (never a verdict)')
    return p.parse_args(argv)


def class_table(P, E_mask, T, rho_ens, resid):
    out = {}
    for c in CLASSES:
        mc = T & (P['cls'] == c)
        out[c] = dict(E_share=rnd((E_mask & (P['cls'] == c)).sum() / max(1, E_mask.sum()), 4), T_share=rnd(mc.sum() / max(1, T.sum()), 4),
                      T_photos=int(mc.sum()), median_signed=rnd(lower_median(rho_ens[mc])) if mc.any() else None,
                      raw_F=rnd(lower_median(np.abs(rho_ens[mc]))) if mc.any() else None,
                      F=rnd(lower_median(np.abs(resid[mc]))) if mc.any() else None)
    return out


def run(a):
    t0 = time.time()
    man = a.manifest or os.path.join(a.root, 'manifests', 'images.jsonl')
    if not os.path.exists(man):
        print(f'no manifest {man}', flush=True)
        return 2, None
    candp = a.candidates or os.path.join(a.root, 'stage', 'commons', 'candidates.jsonl')
    selp = a.selection or os.path.join(a.root, 'stage', 'commons', 'selection.json')
    extrap = a.exif_extra or os.path.join(a.root, 'manifests', 'x39_exif_extra.jsonl')
    exclp = os.path.join(os.path.dirname(man), 'excluded_after_shard.txt')
    excluded = set(open(exclp).read().split()) if os.path.exists(exclp) else set()
    rows, funnel, null = read_manifest(man, set(a.sources.split(',')) if a.sources else None, excluded)
    if not rows:
        print('no photo with fov_x_exif in the manifest', flush=True)
        return 2, None
    P = pool_arrays(rows)
    n = len(rows)
    print(f'{n} photos in the EXIF pool ({dict(funnel)}); {len(set(P["cluster"]))} camera clusters', flush=True)
    cand = None
    if os.path.exists(candp):
        want = set(P['key'])
        cand = {}
        with open(candp) as f:
            for line in f:
                if line.strip():
                    c = json.loads(line)
                    if c.get('key') in want:
                        cand[c['key']] = c
    extra = load_extra([extrap], P['key'])                   # focus distance, lens, macro fields (the candidates' normalised EXIF has none)
    has_d = np.array([focus_info(extra.get(k))[0] for k in P['key']])
    shard_of = dict(zip(P['key'], P['shard'].tolist()))
    sizes = list(zip(P['w'].tolist(), P['h'].tolist()))
    fov, lnd, lstats, prov = {}, {}, {}, {}
    for t in TEACHERS:
        tt = time.time()
        fov[t], lnd[t], lstats[t], prov[t] = read_teacher(a.root, t, 'U', P['key'], shard_of, sizes, a.full_check, depth=~has_d if t in POOL else None)
        print(f'{t}_U: {dict(lstats[t])} ({time.time() - tt:.0f} s)', flush=True)
    has = {t: np.isfinite(fov[t]) for t in TEACHERS}
    has['pool_all'] = np.all([has[t] for t in POOL], 0)
    with np.errstate(invalid='ignore'):
        lnd_ens = np.mean(np.stack([lnd[t] for t in POOL]), 0)   # NaN unless all five depths were read
    rho = compute_rho(fov, P['fov_exif'])
    cf, lens = close_focus_flags(P, extra, lnd_ens)
    flags, unchecked = trust_flags(P, cand, cf['fisheye_lens'])
    flags.update(cf)
    unchecked['fisheye_lens'] = int((~np.array([bool(x) for x in lens])).sum())
    unchecked['close_focus'] = int((~has_d & ~np.isfinite(lnd_ens)).sum())
    M = masks(P, has, flags, rho)
    T = M['T']
    boot = Boot(P['code'], a.boot)
    controls = run_controls(P, fov, M)
    print(f'controls: {json.dumps(controls)}', flush=True)
    # the mark: two conventions x (T, T minus close focus); the final verdict is the lowest status (RULES section 9)
    rho_conv = {c: compute_rho(fov, P['fov_exif_conv'][c])['ens'] for c in CONVENTIONS + ('width_phone43_only',)}
    surv = np.zeros(n, bool)
    for f in SURVIVE:
        surv |= flags[f]
    sets = (('T', T), ('T_minus_close_focus', T & ~surv))
    scen = []
    for conv in CONVENTIONS:
        for sname, m in sets:
            e, _ = mark_eval(rho_conv[conv], P['cls'], m)
            scen.append(dict(convention=conv, set=sname, **e))
    final = combine([s['status'] for s in scen])
    primary, resid = mark_eval(rho['ens'], P['cls'], T)
    rho['ens_resid'] = resid
    Fr, Sr = boot.debiased(rho['ens'], P['cls'], T)
    Fci, Sci = ci(Fr), ci(Sr)
    reasons, hard_fail = [], False
    if not controls['all_hold']:
        reasons.append('a control failed')
        hard_fail = True
    coverage = float(M['L'].sum() / n)
    if coverage < MIN_COVERAGE:
        reasons.append(f'coverage L/E {coverage:.4f} < {MIN_COVERAGE}')
    nT, ncl = int(T.sum()), int(len(np.unique(P['code'][T])))
    if nT < MIN_T or ncl < MIN_CLUSTERS:
        reasons.append(f'T has {nT} photos, {ncl} camera clusters (need {MIN_T}, {MIN_CLUSTERS})')
    viol = sum(lstats[t].get('contract_violation', 0) + lstats[t].get('wrong_teacher_or_cam', 0) for t in POOL)
    if viol > MAX_VIOLATIONS * max(1, sum(lstats[t].get('labelled', 0) for t in POOL)):
        reasons.append(f'{viol} labels violate the contract')
    cand_cov = len(cand) / n if cand is not None else 0.
    if cand_cov < MIN_CAND:
        reasons.append(f'candidates file {candp} covers {cand_cov:.4f} of the EXIF pool (rules M5-M7 need >= {MIN_CAND})')
    cand_mis = int(sum(1 for i, k in enumerate(P['key']) if cand and k in cand and P['src'][i] == 'exif'
                       and not abs(_num((cand[k].get('exif') or {}).get('focal35_mm')) - P['f35'][i]) <= 1e-6))
    if cand_mis > MAX_VIOLATIONS * n:                         # review F7: they are also M1 flags; many of them mean a pipeline mismatch
        reasons.append(f'{cand_mis} photos have a candidates focal35 unlike the manifest (> {MAX_VIOLATIONS:.1%} of E)')
    status = final if not reasons else ('INVALID' if hard_fail or not a.allow_partial else 'PREVIEW')
    model_equal = None
    if nT:
        cT = P['code'][T]
        w_eq = 1. / np.bincount(cT)[cT]                  # each camera model weighs 1 in total
        vT = np.abs(resid[T])
        o = np.argsort(vT, kind='stable')
        cw = np.cumsum(w_eq[o])
        model_equal = rnd(vT[o][min(len(vT) - 1, int(np.searchsorted(cw, cw[-1] / 2)))])

    def brief(m, conv='diagonal'):
        e, _ = mark_eval(rho_conv[conv] if conv != 'diagonal' else rho['ens'], P['cls'], m)
        return dict(F=rnd(e['F']), S=rnd(e['S'], 4), raw_F=rnd(e['raw_F']), raw_S=rnd(e['raw_S'], 4), status=e['status'], photos=e['photos'])
    sens = dict(T_minus_consensus=brief(M['T_minus_C']), T_32=brief(M['T_32']), T_minus_ultrawide_lt20=brief(T & ~flags['ultrawide_lt20']),
                width_43_phones_only=brief(T, 'width_phone43_only'), T_minus_close_focus_exif_only=brief(T & ~flags['close_focus_exif']),
                model_equal_F=model_equal)
    by_class = class_table(P, np.ones(n, bool), T, rho['ens'], resid)
    notes = []
    if primary['F'] >= F_MARK and (by_class['phone']['F'] is None or by_class['phone']['F'] < F_MARK):
        notes.append('de-biased F passes overall but not on phones: the signal is ILC-driven (review F8; the mark is unchanged)')
    if final == 'BIAS ONLY':
        notes.append('BIAS ONLY: a constant per-class focal recalibration suffices, no EXIF arm')
    floor = exif_floor(P, lens, T)
    robust = bool(Fci[0] is not None and Sci[0] is not None and Fci[0] >= F_MARK and Sci[0] >= SHARE_MARK)
    conseq = {'GO': 'H4 earns its P3 arm: run the 2x2 (p3x_exif_consensus, _focal, _priv, _priv_focal) as configured.',
              'BIAS ONLY': 'BIAS ONLY: a constant per-class focal recalibration suffices, no EXIF arm. As DROP, P3 runs only p3x_exif_consensus '
                           'vs p3x_exif_priv; p3x_exif_focal, p3x_exif_priv_focal and p3_consensus_exif are not run. The class biases b_class '
                           '(mark.primary.bias) are handed to the lead as a constant recalibration of the consensus focal target; a '
                           'recalibrated-consensus control needs its own config (lead decision).',
              'DROP': 'H4 is dropped from P3: run only p3x_exif_consensus vs p3x_exif_priv (H2 with the consensus focal target); '
                      'p3x_exif_focal, p3x_exif_priv_focal and p3_consensus_exif are not run.',
              'INVALID': 'No verdict; H4 is not run in P3 until a valid stage 0 exists.',
              'PREVIEW': 'Incomplete inputs: description only, no verdict.'}
    mark = dict(status=status, would_be=final, consequence=conseq[status], reasons=reasons, primary=primary, F_ci=Fci, S_ci=Sci, robust=robust,
                scenarios=scen, by_class=by_class, notes=notes, sensitivity=sens,
                F_minus_floor=rnd(primary['F'] - floor['median_abs_dev']) if floor['median_abs_dev'] is not None else None,
                marks=dict(F_MARK=F_MARK, SHARE_MARK=SHARE_MARK, RESID_MARK=RESID_MARK, CLOSE_M=CLOSE_M, NEAR_DEPTH_M=NEAR_DEPTH_M,
                           conventions=CONVENTIONS))
    kd_rows, kd = k_direct(a.root, P, fov, M, a.k_sample, a.boot) if a.k_sample > 0 else ([], {})
    S = dict(version=VERSION, time=time.strftime('%Y-%m-%dT%H:%M:%S'), host=socket.gethostname(), argv=sys.argv,
             code={os.path.basename(p): shards.sha256_file(p) for p in (os.path.abspath(__file__), shards.__file__, acquire.__file__)},
             inputs=dict(manifest=man, manifest_sha256=shards.sha256_file(man), candidates=candp if cand is not None else None,
                         candidates_sha256=shards.sha256_file(candp) if cand is not None else None, candidates_focal35_mismatch=cand_mis,
                         exif_extra=extrap if os.path.exists(extrap) else None, exif_extra_sha256=shards.sha256_file(extrap) if os.path.exists(extrap) else None,
                         selection=selp if os.path.exists(selp) else None, excluded_after_shard=len(excluded), labels=prov, label_counts={t: dict(v) for t, v in lstats.items()}),
             funnel=dict(funnel), fov_null_by_rule_aspect=dict(null), coverage=rnd(coverage, 4),
             sets=dict(E=n, L=int(M['L'].sum()), T=nT, T_clusters=ncl, T_minus_C=int(M['T_minus_C'].sum()), T_32=int(M['T_32'].sum()),
                       T_minus_close_focus=int((T & ~surv).sum()), vitb_in_T=int((T & has[START]).sum()),
                       largest_cluster_share_T=rnd(np.bincount(P['code'][T]).max() / max(1, nT), 4) if nT else None,
                       effective_clusters_T=rnd(1. / np.sum((np.bincount(P['code'][T]) / max(1, nT)) ** 2), 1) if nT else None),
             close_focus_sources=dict(exif_distance_T=int((T & has_d).sum()), depth_fallback_T=int((T & ~has_d & np.isfinite(lnd_ens)).sum()),
                                      unchecked_T=int((T & ~has_d & ~np.isfinite(lnd_ens)).sum()), flagged_T=int((T & flags['close_focus']).sum())),
             mark=mark, controls=controls, exif_floor=floor,
             teacher_spread=dict(median_sd_rho_pool=rnd(lower_median(rho['spread'][T])) if nT else None),
             elasticity=dict(per_teacher=ELASTICITY, student=A_STUDENT), boot=dict(B=a.boot, seed=SEED, unit='camera model (make|model); no make/model: the photo'))
    S['focal'] = focal_table(P, rho, M, has, boot)
    S['movement'] = movement_table(P, rho, M, has, boot)
    S['trust'] = trust_table(P, rho, flags, unchecked, M, boot, json.load(open(selp)) if os.path.exists(selp) else None)
    S['bins'] = bins_table(P, rho, M)
    S['k_direct'] = kd
    S['runtime_s'] = round(time.time() - t0, 1)
    os.makedirs(a.out, exist_ok=True)
    _csv(os.path.join(a.out, 'photos.csv'), photo_rows(P, fov, rho, flags, M, has, lnd_ens, rho_conv['width_43']))
    _csv(os.path.join(a.out, 'focal.csv'), S['focal'])
    _csv(os.path.join(a.out, 'movement.csv'), S['movement'])
    _csv(os.path.join(a.out, 'trust.csv'), S['trust'])
    _csv(os.path.join(a.out, 'bins.csv'), S['bins'])
    _csv(os.path.join(a.out, 'scenarios.csv'), scen)
    _csv(os.path.join(a.out, 'k_direct.csv'), [{k: v for k, v in r.items() if k != 'code'} for r in kd_rows])
    _atomic(os.path.join(a.out, 'REPORT.md'), report_md(S))
    _atomic(os.path.join(a.out, 'summary.json'), json.dumps(S, indent=1, sort_keys=True, default=lambda x: x.item() if hasattr(x, 'item') else str(x)))
    print(f"VERDICT {status} (would be {final}): de-biased F {rnd(primary['F'])} {Fci}, S {rnd(primary['S'], 4)} {Sci}; "
          f"scenarios {[s['status'] for s in scen]}; reasons {reasons}; {S['runtime_s']} s", flush=True)
    return (0 if status in STATUS_ORDER else 4), S


def main(argc: int, *argv: str) -> int:
    if argc >= 2 and argv[1] == 'extract-exif':
        p = argparse.ArgumentParser(prog='stage0.py extract-exif')
        p.add_argument('--dump', required=True)
        p.add_argument('--manifest', required=True)
        p.add_argument('--out', required=True)
        p.add_argument('--sources', default='commons')
        e = p.parse_args(list(argv[2:]))
        print('EXTRACT', json.dumps(extract_exif(e.dump, e.manifest, e.out, tuple(e.sources.split(',')))), flush=True)
        return 0
    a = parse(list(argv[1:]))
    code, _ = run(a)
    return code


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
