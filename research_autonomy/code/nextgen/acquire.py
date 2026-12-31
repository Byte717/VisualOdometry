"""NEXTGEN photo acquisition (X38 distillation corpus, X39 EXIF focal) -> SHARD_FORMAT image shards. See ACQUISITION.md.

Runs on an iLab CPU host outside Slurm (see acquire_job.sh); on the Mac only test_acquire.py runs. Standard library + numpy + PIL.

usage: python acquire.py [--root $NG] fetch-meta {openimages,yfcc,commons}
       python acquire.py openimages --n N --seed S [--strata indoor=.45,urban=.25,nature=.15,other=.15]
       python acquire.py yfcc --n N --seed S [--require-exif --exif-tsv yfcc100m_exif.bz2] [--image-source s3|flickr]
       python acquire.py commons --n N --seed S                       (the only EXIF-focal source reachable without a login)
       python acquire.py dedupe --eval-lists $VO/data/moge_eval $VO/data/g1 ...   (EXPOSED sets only; fresh sets are refused)
       python acquire.py shard [--flush] [--manifest-copy /common/users/$USER/ng/manifests]
Every step is resumable: rerun the same command after a stop."""
import argparse
import bz2
import csv
import gzip
import hashlib
import heapq
import io
import json
import math
import os
import re
import shutil
import sqlite3
import tarfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import numpy as np
from PIL import ExifTags, Image, ImageOps

LONG_SIDE = 1024          # lead update 2026-12-28 (SHARD_FORMAT.md still says 1600)
JPEG_Q = 95
SHARD_SIZE = 1000
PHASH_DROP = 10           # a photo is dropped when its Hamming distance to an exposed evaluation photo is <= 10 of 64 bits
MIN_SHORT, MAX_ASPECT = 256, 2.5
FOCAL35_RANGE = (14.0, 300.0)
SENSOR_ASPECTS = {'3:2': 1.5, '4:3': 4 / 3, '16:9': 16 / 9}
FF_W, FF_H = 36.0, 24.0
FF_DIAG = math.hypot(FF_W, FF_H)          # 43.267 mm
UA = 'NEXTGEN-acquire/1.0 (non-commercial depth research, Rutgers iLab; https://github.com/Byte717/VisualOdometry)'
KEY_RE = re.compile(r'^[A-Za-z0-9_-]+$')

OI_INFO_URL = 'https://storage.googleapis.com/openimages/2018_04/train/train-images-boxable-with-rotation.csv'   # 638,407,721 B
OI_LABELS_URL = 'https://storage.googleapis.com/openimages/v7/oidv7-train-annotations-human-imagelabels.csv'    # 2,735,816,020 B
OI_IMG_URL = 'https://open-images-dataset.s3.amazonaws.com/train/{id}.jpg'          # CVDF copy, long side <= 1024, no EXIF
YFCC_DB_URL = 'https://multimedia-commons.s3.amazonaws.com/tools/etc/yfcc100m_dataset.sql'   # 65,644,027,904 B, SQLite
YFCC_S3_URL = 'https://multimedia-commons.s3.amazonaws.com/data/images/{a}/{b}/{k}.jpg'      # long side <= 500, no EXIF
COMMONS_DUMP_URL = 'https://dumps.wikimedia.org/commonswiki/latest/commonswiki-latest-image.sql.gz'  # ~18.9 GB, EXIF JSON per file
COMMONS_API = 'https://commons.wikimedia.org/w/api.php'
COMMONS_THUMB_STEPS = (20, 40, 60, 120, 250, 330, 500, 960, 1280, 1920, 3840)   # only standard widths are served (T414805)

# Open Images V7 label MIDs (oidv7-class-descriptions.csv); 'exclude' = not a camera photo of a scene, or bad geometry.
OI_GROUPS = {
    'indoor': ('/m/06ht1', '/m/03f6tq', '/m/0d4wf', '/m/02_58j', '/m/01j2bj', '/m/02rfdq', '/m/0l7_8', '/m/01c34b', '/m/03gfsp',
               '/m/0d4vn', '/m/027dwg0', '/m/04hyxm', '/g/122sgqnb', '/m/06l8d', '/m/0b3fp9', '/m/01s105', '/m/02crq1', '/m/03ssj5', '/m/0gjbg72'),
    'urban': ('/m/0cgh4', '/m/01c8br', '/m/06gfj', '/m/01n32', '/m/0dx1j', '/m/039jbq', '/m/0180xr', '/m/03jm5', '/m/0cz_0', '/m/033j3c'),
    'nature': ('/m/025s3q0', '/m/03d28y3', '/m/05h0n', '/m/09d_r', '/m/0b3yr', '/m/02zr8'),
    'exclude': ('/m/01kr8f', '/m/02csf', '/m/0215n', '/m/03g09t', '/m/02v0m2', '/m/015bv3', '/m/03gq5hm', '/m/021sdg', '/m/0dwx7', '/m/04_tb',
                '/m/05qdh', '/m/01n5jq', '/m/01zbnw', '/m/07glzq', '/m/03bdrd', '/m/017rtb', '/m/01sfb5', '/m/01w5c_', '/m/03rbf6'),
}
OI_MID2TAG = {m: t for t, ms in OI_GROUPS.items() for m in ms}

# Places of evaluation sets (lead, plan review section 5). (name, lat, lon, radius km).
GEO_CIRCLES = (
    ('Karlsruhe (KITTI)', 49.0069, 8.4037, 40.0),
    ('ETH Zurich (ETH3D)', 47.3763, 8.5480, 40.0),
    ('TUM Munich', 48.1497, 11.5679, 40.0),
    ('New York City incl. Jersey City (Wanderland)', 40.7128, -74.0060, 40.0),
    ('Southampton (SYNS; sites up to ~40 km out, so 40 km + 40 km)', 50.9097, -1.4044, 80.0),
    ('Vienna (Kappazunder)', 48.2082, 16.3738, 40.0),
    ('Oxford (Oxford Spires)', 51.7520, -1.2577, 40.0),
)
# TODO(lead): replace by the two New England TLS study-area centroids + 40 km (read the plot crosswalk CSV's coordinates only).
GEO_BOXES = (('Maine + New Hampshire (New England TLS plots; whole-state fallback)', 42.69, 47.47, -72.56, -66.88),)
# Dataset/benchmark names and place names of evaluation sets. _WORDS need a word end; _PREFIXES also match longer words (Karlsruher, Oxfordshire).
_WORDS = (r'kitti', r'vkitti', r'virtual ?kitti', r'nyu ?(?:v2|depth)?', r'ddad', r'diode', r'i ?bims(?:-1)?', r'eth3d', r'hypersim', r'tartan ?air',
          r'zedd', r'rellis(?:-3d)?', r'syns', r'wanderland', r'truck ?scenes', r'ropedia', r'ego ?depth', r'pumpire', r'snapme', r'q-?spatial',
          r'inspacetype', r'goose(?:loc)?', r'realsee', r'zenseact', r'kappazunder', r'megadepth', r'megascenes', r'scannet', r'matterport',
          r'arkit ?scenes', r'argoverse', r'waymo', r'nuscenes', r'cityscapes', r'oxford ?spires', r'newer college', r'hilti', r'spatialarena',
          r'mushroom', r'openheritage', r'holo360d?', r'realx3d', r'zuripano', r'depth ?anything', r'moge',
          r'new york', r'nyc', r'bronx', r'queens', r'staten island', r'jersey city', r'wien', r'york minster', r'maine', r'new hampshire')
_PREFIXES = (r'karlsruhe', r'z(?:u|ü|ue)rich', r'm(?:u|ü|ue)nchen', r'munich', r'manhattan', r'brooklyn', r'hoboken', r'southampton', r'vienna', r'oxford')
KEYWORD_RE = re.compile(r'(?<![a-z0-9])(?:(?:' + '|'.join(_WORDS) + r')(?![a-z0-9])|(?:' + '|'.join(_PREFIXES) + r'))', re.I)
# Fresh / closed sets: never hashed (hashing is itself a look). Protected by name and GPS only.
FRESH_GUARD = re.compile(r'fresh_test|ruler_only|claim1|wanderland|truckscenes|new_england|ropedia|egodepth|pumpire|snapme|qspatial|inspacetype|'
                         r'gooseloc|redwood|/x21(?:/|$)|syns|realsee|zod|kappazunder|vienna|mushroom|openheritage|truckdrive|rovr|spatialarena|'
                         r'rohbau|spheriverse|oxford_spires|spires|holo360|realx3d|zuripano|octosense', re.I)
EDIT_SW = re.compile(r'photoshop|lightroom|gimp|snapseed|picasa|darktable|capture one|aperture|iphoto|affinity|pixelmator|paint ?shop|acdsee|'
                     r'luminar|dxo|vsco|instagram|camera raw|rawtherapee|silkypix|faststone|irfanview|paint\.net|photo viewer|photos\b|fotor|'
                     r'befunky|pixlr|polarr|lightzone|photoscape|xnview|digikam|shotwell|hugin|ptgui|microsoft ice', re.I)
SENSORS = (  # (regex on "make model" in lower case, sensor width x height mm). Unambiguous families only; anything else gets no table focal.
    (r'canon eos[- ]?(?:5d|6d|1ds|1d x|r5|r6|r8|rp|r3)\b|canon eos r$', (36.0, 24.0)),
    (r'canon eos[- ]?(?:\d{2,4}d|7d|r7|r10|r50|r100|m\d*)\b|canon eos (?:digital )?rebel|canon eos kiss', (22.3, 14.9)),
    (r'nikon (?:corporation )?nikon (?:d3|d3s|d3x|d4|d4s|d5|d6|d600|d610|d700|d750|d780|d800e?|d810a?|d850|df|z ?5|z ?6(?:_2|ii)?|z ?7(?:_2|ii)?|z ?8|z ?9|z ?f)$', (35.9, 24.0)),
    (r'nikon (?:corporation )?nikon (?:d40x?|d50|d60|d70s?|d80|d90|d100|d200|d300s?|d500|d3[0-5]00|d5[0-6]00|d7[0-5]00|z ?50|z ?fc|z ?30)$', (23.5, 15.6)),
    (r'sony (?:ilce-7\w*|ilce-9\w*|ilce-1|dslr-a850|dslr-a900|slt-a99\w*)$', (35.8, 23.9)),
    (r'sony (?:ilce-[56]\d{3}\w*|nex-\w+|slt-a[3-7]\d\w*|dslr-a[1-7]\d\d\w*)$', (23.5, 15.6)),
    (r'fujifilm (?:x-t\d+|x-e\d+|x-pro\d+|x-h\d+\w*|x100\w*)$', (23.5, 15.6)),
    (r'olympus.* (?:e-m\d+\w*(?: mark ?\w+)?|e-p\d+|e-pl\d+|e-pm\d+)$|om digital solutions om-\d', (17.3, 13.0)),
    (r'panasonic (?:dmc|dc)-(?:g\d+\w*|gh\d+\w*|gx\d+\w*|gf\d+\w*)$', (17.3, 13.0)),
)
EXIF_KEYS = {'focallength': 'focal_mm', 'focallengthin35mmfilm': 'focal35_mm', 'focallengthin35mmformat': 'focal35_mm',
             'focallength35mmformat': 'focal35_mm', 'focallength35mm': 'focal35_mm', 'focallengthin35mm': 'focal35_mm',
             'make': 'make', 'model': 'model', 'orientation': 'orientation', 'software': 'software', 'processingsoftware': 'software2',
             'pixelxdimension': 'px_w', 'pixelydimension': 'px_h', 'exifimagewidth': 'px_w', 'exifimageheight': 'px_h', 'exifimagelength': 'px_h',
             'imagewidth': 'img_w', 'imagelength': 'img_h', 'imageheight': 'img_h', 'digitalzoomratio': 'digital_zoom'}
CONTRACT = ('key', 'source', 'licence', 'url', 'w0', 'h0', 'w', 'h', 'exif', 'fov_x_exif', 'phash', 'split')
EXTRAS = ('group', 'stratum', 'fov_rule', 'focal35_source', 'author', 'licence_url', 'landing_url')


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def default_root():
    return os.environ.get('NG') or f"/freespace/local/{os.environ.get('USER', 'nobody')}/ng"


def h01(seed, s):
    """Deterministic uniform number in [0, 1) from (seed, s)."""
    return int.from_bytes(hashlib.sha1(f'{seed}|{s}'.encode()).digest()[:8], 'big') / 2.0 ** 64


def split_of(group, dev_frac):
    """Photographer-level split, independent of the sampling seed."""
    return 'dev_holdout' if h01('dev_holdout', group) < dev_frac else 'train'


def atomic_write(path, data):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    tmp = f'{path}.tmp{os.getpid()}'
    with open(tmp, 'wb') as f:
        f.write(data if isinstance(data, bytes) else data.encode())
    os.replace(tmp, path)


def write_jsonl(path, recs):
    atomic_write(path, ''.join(json.dumps(r, sort_keys=True) + '\n' for r in recs))


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(x) for x in f if x.strip()]


# ---------------- perceptual hash (DCT pHash, 64 bit, same recipe as the imagehash package) ----------------
_DCT32 = 2.0 * np.cos(np.pi * np.arange(32)[:, None] * (2 * np.arange(32)[None, :] + 1) / 64.0)
_POP8 = np.array([bin(i).count('1') for i in range(256)], np.uint8)


def phash(img):
    a = np.asarray(img.convert('L').resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float64)
    low = (_DCT32 @ a @ _DCT32.T)[:8, :8]
    v = 0
    for b in (low > np.median(low)).ravel():
        v = (v << 1) | int(b)
    return v


def hamming(a, b):
    return bin(int(a) ^ int(b)).count('1')


def popcount64(x, force_lut=False):
    x = np.ascontiguousarray(x, dtype=np.uint64)
    if hasattr(np, 'bitwise_count') and not force_lut:
        return np.bitwise_count(x).astype(np.int16)
    return _POP8[x.view(np.uint8).reshape(*x.shape, 8)].sum(-1).astype(np.int16)


def min_distances(pool, ref):
    """For each pool hash: smallest Hamming distance to any ref hash, and its index (-1 when ref is empty)."""
    pool = np.asarray([int(v) for v in pool], dtype=np.uint64)
    ref = np.asarray([int(v) for v in ref], dtype=np.uint64)
    dmin = np.full(len(pool), 65, np.int16)
    arg = np.full(len(pool), -1, np.int64)
    if len(ref) == 0 or len(pool) == 0:
        return dmin, arg
    step = max(1, (1 << 22) // len(ref))
    for i in range(0, len(pool), step):
        d = popcount64(pool[i:i + step, None] ^ ref[None, :])
        arg[i:i + step] = d.argmin(1)
        dmin[i:i + step] = d.min(1)
    return dmin, arg


# ---------------- EXIF rules ----------------
def _num(v):
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (tuple, list)) and len(v) == 2 and all(isinstance(x, (int, float)) for x in v):
        x = v[0] / v[1] if v[1] else None
    else:
        try:
            x = float(v)
        except (TypeError, ValueError):
            m = re.match(r'\s*(-?\d+(?:\.\d+)?)\s*(?:/\s*(\d+(?:\.\d+)?))?', str(v))
            if not m:
                return None
            den = float(m.group(2)) if m.group(2) else 1.0
            x = float(m.group(1)) / den if den else None
    return x if x is not None and math.isfinite(x) else None


def norm_exif(raw):
    """Any EXIF-like mapping (PIL tag names, Commons JSON, Webscope key:value) -> our normalised dict, or None."""
    if not raw:
        return None
    out, crop = {}, False
    for k, v in raw.items():
        nk = re.sub(r'[^a-z0-9]', '', urllib.parse.unquote_plus(str(k)).lower())
        if 'crop' in nk and str(v).strip().lower() not in ('', '0', '0.0', 'false', 'none', '0/1'):
            crop = True
        f = EXIF_KEYS.get(nk)
        if f is None:
            continue
        if f in ('make', 'model', 'software', 'software2'):
            s = urllib.parse.unquote_plus(v) if isinstance(v, str) else (v.decode('latin1') if isinstance(v, bytes) else str(v))
            out[f] = s.strip().strip('\x00').strip()
        else:
            x = _num(v)
            if x is not None:
                out[f] = x
    if not out:
        return None
    out['crop_hint'] = crop
    return out


def exif_from_pil(img):
    try:
        ex = img.getexif()
    except Exception:
        return None
    if not ex:
        return None
    raw = {ExifTags.TAGS.get(k, str(k)): v for k, v in ex.items()}
    try:
        raw.update({ExifTags.TAGS.get(k, str(k)): v for k, v in ex.get_ifd(0x8769).items()})
    except Exception:
        pass
    return norm_exif(raw)


def parse_webscope_exif_line(line):
    """Yahoo Webscope yfcc100m_exif line: 'photoid<TAB>key:value,key:value' (URL-encoded; format per third-party descriptions, verify on first lines)."""
    pid, _, kv = line.rstrip('\r\n').partition('\t')
    raw = {}
    for item in kv.split(','):
        k, _, v = item.partition(':')
        if k:
            raw[k] = v
    return int(pid), norm_exif(raw)


def commons_meta(meta_bytes):
    """Commons image-table img_metadata (JSON {"data": {...}}) -> (normalised exif or None, lat, lon)."""
    try:
        j = json.loads(meta_bytes)
    except (ValueError, UnicodeDecodeError):
        return None, None, None
    d = j.get('data', j) if isinstance(j, dict) else None
    if not isinstance(d, dict):
        return None, None, None
    lat, lon = _num(d.get('GPSLatitude')), _num(d.get('GPSLongitude'))
    if lat is not None and str(d.get('GPSLatitudeRef', 'N')).upper().startswith('S') and lat > 0:
        lat = -lat
    if lon is not None and str(d.get('GPSLongitudeRef', 'E')).upper().startswith('W') and lon > 0:
        lon = -lon
    return norm_exif(d), lat, lon


def sensor_for(make, model):
    s = re.sub(r'\s+', ' ', f'{make or ""} {model or ""}'.lower()).strip()
    for pat, wh in SENSORS:
        if re.search(pat, s):
            return wh
    return None


def aspect_class(w, h, aspects=tuple(SENSOR_ASPECTS)):
    r = max(w, h) / max(1, min(w, h))
    for name in aspects:
        if abs(r / SENSOR_ASPECTS[name] - 1) <= 0.01:
            return name
    return None


def same_aspect(w1, h1, w2, h2, tol=0.01):
    r1, r2 = max(w1, h1) / max(1e-9, min(w1, h1)), max(w2, h2) / max(1e-9, min(w2, h2))
    return abs(r1 / r2 - 1) <= tol


def fov_x_deg(f35, w, h, convention='diagonal'):
    """Horizontal FOV of the stored upright photo (w x h pixels), uncropped, from a 35 mm-equivalent focal length.
    diagonal: f35 = f * 43.27 / sensor diagonal (CIPA practice) -> tan(fov_x/2) = 21.63 mm * w/hypot(w,h) / f35.
    width:    the long side is mapped to 36 mm -> tan(fov_x/2) = 18 mm * (w/long side) / f35 (= 2 atan(36/(2 f35)) for landscape)."""
    half = FF_DIAG / 2 * w / math.hypot(w, h) if convention == 'diagonal' else FF_W / 2 * w / max(w, h)
    return math.degrees(2 * math.atan(half / f35))


def fov_from_exif(exif, w, h, aspects=tuple(SENSOR_ASPECTS), convention='diagonal'):
    """-> (fov_x_exif in degrees or None, rule, focal35_mm or None, focal35 source). w, h: the STORED UPRIGHT photo."""
    if not exif:
        return None, 'no_exif', None, None
    if exif.get('crop_hint'):
        return None, 'crop_hint', None, None
    if EDIT_SW.search(f"{exif.get('software', '')} {exif.get('software2', '')}"):
        return None, 'edited_software', None, None
    dz = exif.get('digital_zoom')
    if dz is not None and dz > 1.001:
        return None, 'digital_zoom', None, None
    f35, src, native = exif.get('focal35_mm'), 'exif', None
    if not f35 or f35 <= 0:
        f35, src = None, None
        fm, sensor = exif.get('focal_mm'), sensor_for(exif.get('make'), exif.get('model'))
        if fm and fm > 0 and sensor:
            f35, src, native = fm * FF_DIAG / math.hypot(*sensor), 'table', max(sensor) / min(sensor)
    if f35 is None:
        return None, 'no_focal35', None, None
    f35 = round(f35, 3)
    if not FOCAL35_RANGE[0] <= f35 <= FOCAL35_RANGE[1]:
        return None, 'focal35_out_of_range', f35, src
    if aspect_class(w, h, aspects) is None:
        return None, 'aspect_not_sensor', f35, src
    if native and abs(max(w, h) / min(w, h) / native - 1) > 0.01:
        return None, 'aspect_not_native_sensor', f35, src
    for a, b in (('px_w', 'px_h'), ('img_w', 'img_h')):
        if exif.get(a) and exif.get(b) and not same_aspect(exif[a], exif[b], w, h):
            return None, 'aspect_mismatch_exif_dims', f35, src
    return round(fov_x_deg(f35, w, h, convention), 4), 'ok', f35, src


def exif_contract(exif, f35=None, src=None):
    if not exif:
        return None
    return {'focal_mm': exif.get('focal_mm'), 'focal35_mm': f35 if src == 'table' else exif.get('focal35_mm'),
            'make': exif.get('make'), 'model': exif.get('model')}


# ---------------- place and name filters ----------------
def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * math.asin(min(1.0, math.sqrt(a)))


def geo_excluded(lat, lon, circles=GEO_CIRCLES, boxes=GEO_BOXES):
    lat, lon = _num(lat), _num(lon)
    if lat is None or lon is None or (lat == 0 and lon == 0) or abs(lat) > 90 or abs(lon) > 180:
        return None
    for name, la, lo, r in circles:
        if haversine_km(lat, lon, la, lo) <= r:
            return name
    for name, la0, la1, lo0, lo1 in boxes:
        if la0 <= lat <= la1 and lo0 <= lon <= lo1:
            return name
    return None


def keyword_hit(*texts):
    t = ' '.join(urllib.parse.unquote_plus(x) for x in texts if isinstance(x, str) and x).replace('_', ' ')
    m = KEYWORD_RE.search(t)
    return m.group(0).lower() if m else None


# ---------------- licences ----------------
_YFCC_LIC = {'attribution license': 'CC BY 2.0', 'attribution-sharealike license': 'CC BY-SA 2.0', 'attribution-noderivs license': 'CC BY-ND 2.0',
             'attribution-noncommercial license': 'CC BY-NC 2.0', 'attribution-noncommercial-sharealike license': 'CC BY-NC-SA 2.0',
             'attribution-noncommercial-noderivs license': 'CC BY-NC-ND 2.0'}


def licence_code(s):
    s0 = (s or '').strip()
    t = urllib.parse.unquote_plus(s0).lower()
    if 'publicdomain/zero' in t or re.search(r'\bcc0\b', t):
        return 'CC0'
    if 'publicdomain' in t or 'public domain' in t or t == 'pd':
        return 'PD'
    m = re.search(r'licenses/([a-z-]+)/(\d\.\d)', t)
    if m:
        return f'CC {m.group(1).upper()} {m.group(2)}'
    m = re.search(r'\bcc[ -]by((?:-(?:nc|nd|sa))*)(?:[ -](\d\.\d))?', t)
    if m:
        return ('CC BY' + m.group(1).upper() + (' ' + m.group(2) if m.group(2) else '')).strip()
    return _YFCC_LIC.get(t, 'other:' + s0[:60])


def licence_ok(code, policy):
    if code.startswith('other'):
        return False
    nd, nc, sa = '-ND' in code, '-NC' in code, '-SA' in code
    return {'all': True, 'no-nd': not nd, 'no-nc-nd': not (nd or nc), 'permissive': not (nd or nc or sa)}[policy]


# ---------------- HTTP ----------------
class Gone(Exception):
    pass


class Limiter:
    """Polite pacing shared by all threads: at most rps requests per second and bps bytes per second (both optional)."""
    def __init__(self, rps=None, bps=None):
        self.rps, self.bps, self.lock, self.t_req, self.t_byte = rps, bps, threading.Lock(), 0.0, 0.0

    def before(self):
        with self.lock:
            now = time.monotonic()
            t = max(now, self.t_req, self.t_byte)
            if self.rps:
                self.t_req = t + 1.0 / self.rps
        if t > now:
            time.sleep(t - now)

    def after(self, nbytes):
        if self.bps:
            with self.lock:
                self.t_byte = max(time.monotonic(), self.t_byte) + nbytes / self.bps


def http_get(url, lim=None, timeout=60, max_bytes=60_000_000, retries=4, headers=None):
    err = None
    for attempt in range(retries + 1):
        if lim:
            lim.before()
        try:
            req = urllib.request.Request(url, headers={'User-Agent': UA, **(headers or {})})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                final = r.geturl()
                data = r.read(max_bytes + 1)
            if lim:
                lim.after(len(data))
            if 'photo_unavailable' in final:
                raise Gone('flickr placeholder')
            if len(data) > max_bytes:
                raise Gone('too large')
            return data
        except urllib.error.HTTPError as e:
            if e.code in (400, 401, 403, 404, 410):
                raise Gone(f'HTTP {e.code}')
            err = e
            ra = e.headers.get('Retry-After') if e.headers else None
            time.sleep(float(ra) if ra and ra.isdigit() else min(300, 5 * 2 ** attempt))
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            err = e
            time.sleep(min(60, 2 * 2 ** attempt))
    raise IOError(f'failed after {retries + 1} tries: {err}')


def remote_size(url):
    req = urllib.request.Request(url, method='HEAD', headers={'User-Agent': UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers.get('Content-Length', 0)), r.headers.get('Last-Modified')


def check_disk(path, need, keep_free=0.30):
    os.makedirs(path, exist_ok=True)
    du = shutil.disk_usage(path)
    if du.free - need < keep_free * du.total:
        raise SystemExit(f'not enough disk at {path}: need {need / 1e9:.1f} GB and keep {keep_free:.0%} free; free {du.free / 1e9:.1f} of {du.total / 1e9:.1f} GB')


def fetch_file(url, dest, ledger=None):
    """Resumable download of a metadata file (HTTP Range); verifies the size against the server's."""
    size, modified = remote_size(url)
    if os.path.exists(dest) and os.path.getsize(dest) == size:
        return dest
    part = dest + '.part'
    have = os.path.getsize(part) if os.path.exists(part) else 0
    check_disk(os.path.dirname(dest), size - have)
    log(f'fetch {url} -> {dest} ({size / 1e9:.2f} GB, resume at {have / 1e9:.2f} GB)')
    while have < size:
        req = urllib.request.Request(url, headers={'User-Agent': UA, 'Range': f'bytes={have}-'})
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(part, 'ab') as f:
                while True:
                    b = r.read(8 << 20)
                    if not b:
                        break
                    f.write(b)
                    have += len(b)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            log(f'  interrupted at {have / 1e9:.2f} GB ({e}); retrying in 30 s')
            time.sleep(30)
    if have != size:
        raise IOError(f'size mismatch {have} != {size}')
    os.replace(part, dest)
    if ledger:
        with open(ledger, 'a') as f:
            f.write(json.dumps({'url': url, 'dest': dest, 'bytes': size, 'last_modified': modified, 't': time.strftime('%Y-%m-%dT%H:%M:%S')}) + '\n')
    return dest


# ---------------- storing one photo ----------------
def stage_paths(sdir, key):
    d = os.path.join(sdir, 'img', hashlib.sha1(key.encode()).hexdigest()[:2])
    return os.path.join(d, key + '.jpg'), os.path.join(d, key + '.json')


def store_photo(raw, cand, sdir, long_side=LONG_SIDE, aspects=tuple(SENSOR_ASPECTS), convention='diagonal'):
    """Decode, make upright (Open Images 'Rotation' or EXIF Orientation), drop the orientation tag, resize to long side <= long_side
    (area filter), never crop. The stored pixels are upright, so readers must not apply EXIF Orientation (there is none left)."""
    key = cand['key']
    if not KEY_RE.match(key):
        raise ValueError(f'bad key {key!r}')
    img = Image.open(io.BytesIO(raw))
    img.load()
    fmt = img.format
    try:
        ori = int(img.getexif().get(0x0112, 1) or 1)
    except Exception:
        ori = 1
    file_exif = exif_from_pil(img)
    changed = fmt != 'JPEG' or ori != 1
    rot = cand.get('rotation_ccw') or 0
    if rot:
        img = img.transpose({90: Image.Transpose.ROTATE_90, 180: Image.Transpose.ROTATE_180, 270: Image.Transpose.ROTATE_270}[rot])
        changed = True
    elif ori != 1:
        exp = cand.get('expect_wh')
        if not (exp and tuple(img.size) == tuple(exp)):      # already upright (e.g. a Commons thumbnail that kept the tag): keep pixels
            img = ImageOps.exif_transpose(img)
    if img.mode != 'RGB':
        img = img.convert('RGB')
        changed = True
    w0, h0 = img.size
    if min(w0, h0) < MIN_SHORT or max(w0, h0) / min(w0, h0) > MAX_ASPECT:
        raise ValueError(f'size {w0}x{h0} outside limits')
    w, h = w0, h0
    if max(w0, h0) > long_side:
        s = long_side / max(w0, h0)
        w, h = (long_side, max(1, round(h0 * s))) if w0 >= h0 else (max(1, round(w0 * s)), long_side)
        img = img.resize((w, h), Image.Resampling.BOX)
        changed = True
    if changed:
        buf = io.BytesIO()
        kw = {'icc_profile': img.info['icc_profile']} if img.info.get('icc_profile') else {}
        img.save(buf, 'JPEG', quality=JPEG_Q, **kw)              # no exif= argument: the stored file carries no EXIF
        data = buf.getvalue()
    else:
        data = raw
    exif = cand.get('exif') or file_exif
    fov, rule, f35, src = fov_from_exif(exif, w, h, aspects, convention)
    rec = {'key': key, 'source': cand['source'], 'licence': cand['licence'], 'url': cand['url'], 'w0': w0, 'h0': h0, 'w': w, 'h': h,
           'exif': exif_contract(exif, f35, src), 'fov_x_exif': fov, 'phash': f'{phash(img):016x}', 'split': cand.get('split', 'train'),
           'group': cand.get('group'), 'stratum': cand.get('stratum'), 'fov_rule': rule, 'focal35_source': src,
           'author': cand.get('author'), 'licence_url': cand.get('licence_url'), 'landing_url': cand.get('landing_url')}
    jp, js = stage_paths(sdir, key)
    atomic_write(jp, data)
    atomic_write(js, json.dumps(rec, sort_keys=True))        # the json is written last: its presence marks the photo as done
    return rec


def run_downloads(sdir, cands, n, workers, lim, cpu_budget_h, retry_failed=False, long_side=LONG_SIDE,
                  aspects=tuple(SENSOR_ASPECTS), convention='diagonal'):
    """Download candidates in rank order until n photos are stored. Resumable; failures go to failures.jsonl. Returns an exit code."""
    os.makedirs(sdir, exist_ok=True)
    fail_path = os.path.join(sdir, 'failures.jsonl')
    failed = set() if retry_failed else {r['key'] for r in read_jsonl(fail_path)}
    ok = sum(os.path.exists(stage_paths(sdir, c['key'])[1]) for c in cands)
    todo = iter([c for c in cands if c['key'] not in failed and not os.path.exists(stage_paths(sdir, c['key'])[1])])
    stats, lock, t0, cpu0, last = Counter(), threading.Lock(), time.time(), time.process_time(), 0
    log(f'{sdir}: {ok} stored already, target {n}, {len(failed)} earlier failures skipped')

    def work(c):
        try:
            return c, store_photo(http_get(c['url'], lim), c, sdir, long_side, aspects, convention), None
        except Exception as e:                         # noqa: BLE001 - every failure is logged, none is silent
            return c, None, f'{type(e).__name__}: {str(e)[:200]}'

    code = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        pending = set()
        while True:
            while code == 0 and ok + len(pending) < n and len(pending) < 2 * workers:
                c = next(todo, None)
                if c is None:
                    break
                pending.add(ex.submit(work, c))
            if not pending:
                break
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for f in done:
                c, rec, err = f.result()
                if rec:
                    ok += 1
                    stats['ok'] += 1
                    stats['fov_' + rec['fov_rule']] += 1
                else:
                    stats['fail'] += 1
                    with lock, open(fail_path, 'a') as fh:
                        fh.write(json.dumps({'key': c['key'], 'url': c['url'], 'error': err, 't': time.strftime('%Y-%m-%dT%H:%M:%S')}) + '\n')
            if code == 0 and (time.process_time() - cpu0) / 3600 > cpu_budget_h:
                log(f'CPU budget {cpu_budget_h} h reached: finishing running downloads, then stopping (rerun to resume)')
                code = 3
            if stats['ok'] + stats['fail'] - last >= 500:
                last = stats['ok'] + stats['fail']
                dt = time.time() - t0
                log(f'stored {ok}/{n}  this run ok {stats["ok"]} fail {stats["fail"]}  {stats["ok"] / max(dt, 1):.1f}/s  '
                    f'cpu {(time.process_time() - cpu0) / 3600:.2f} h  {dict(stats)}')
    log(f'done: stored {ok}/{n}; this run {dict(stats)}')
    if code == 0 and ok < n:
        log('candidate list exhausted before the target: rerun with a larger --oversample')
        code = 4
    return code


class GroupSampler:
    """Keeps, per group (photographer/uploader), the k items with the smallest hash; then the n smallest overall."""
    def __init__(self, k):
        self.k, self.g = k, {}

    def can_enter(self, group, h):
        hp = self.g.get(group)
        return hp is None or len(hp) < self.k or h < -hp[0][0]

    def add(self, group, h, item):
        hp = self.g.setdefault(group, [])
        if len(hp) < self.k:
            heapq.heappush(hp, (-h, item['key'], item))
        elif h < -hp[0][0]:
            heapq.heapreplace(hp, (-h, item['key'], item))

    def top(self, n):
        allv = sorted((-nh, k, it) for hp in self.g.values() for nh, k, it in hp)
        return [it for _, _, it in allv[:n]]


def load_or_select(sdir, params, select_fn):
    """Candidates are cached with the parameters that made them; any change of parameters reselects."""
    pp, cp = os.path.join(sdir, 'selection.json'), os.path.join(sdir, 'candidates.jsonl')
    if os.path.exists(pp) and os.path.exists(cp):
        old = json.load(open(pp))
        if old.get('params') == params:
            return read_jsonl(cp)
    cands, stats = select_fn()
    write_jsonl(cp, cands)
    atomic_write(pp, json.dumps({'params': params, 'stats': stats, 'n_candidates': len(cands), 't': time.strftime('%Y-%m-%dT%H:%M:%S')},
                                indent=1, sort_keys=True))
    log(f'selected {len(cands)} candidates: {stats}')
    return cands


# ---------------- Open Images V7 ----------------
def parse_strata(s):
    out = {}
    for part in s.split(','):
        k, _, v = part.partition('=')
        out[k.strip()] = float(v)
    tot = sum(out.values())
    return {k: v / tot for k, v in out.items() if v > 0}


def select_openimages(info_csv, labels_csv, n_cand, seed, strata, max_per_author=1, policy='all', dev_frac=0.02):
    stats, rows = Counter(), {}
    with open(info_csv, newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            stats['rows'] += 1
            try:
                rot = int(float(r.get('Rotation') or 'nan'))
            except ValueError:
                rot = None
            if rot not in (0, 90, 180, 270):
                stats['drop_rotation_unknown'] += 1
                continue
            lic = licence_code(r.get('License', ''))
            if not licence_ok(lic, policy):
                stats['drop_licence'] += 1
                continue
            if keyword_hit(r.get('Title', '')):
                stats['drop_keyword'] += 1
                continue
            author = (r.get('AuthorProfileURL') or '').strip().lower().rstrip('/') or (r.get('Author') or '').strip().lower() or r['ImageID']
            rows[r['ImageID']] = (rot, lic, r.get('License', ''), r.get('Author', ''), author, r.get('OriginalLandingURL', ''))
    tags = {}
    with open(labels_csv, encoding='utf-8') as f:
        next(f)
        for line in f:
            p = line.rstrip('\r\n').split(',')
            if len(p) < 4 or p[3] not in ('1', '1.0'):
                continue
            t = OI_MID2TAG.get(p[2])
            if t and p[0] in rows:
                tags.setdefault(p[0], set()).add(t)
    buckets = {s: [] for s in strata}
    for iid in rows:
        t = tags.get(iid, ())
        if 'exclude' in t:
            stats['drop_nonphoto_label'] += 1
            continue
        s = 'indoor' if 'indoor' in t else 'urban' if 'urban' in t else 'nature' if 'nature' in t else 'other'
        stats['pool_' + s] += 1
        if s in buckets:
            buckets[s].append((h01(seed, iid), iid))
    for b in buckets.values():
        b.sort()
    idx, taken, used, out = {s: 0 for s in strata}, {s: 0 for s in strata}, Counter(), []
    active = [s for s in strata if buckets[s]]
    while len(out) < n_cand and active:
        s = min(active, key=lambda x: ((taken[x] + 1) / strata[x], x))
        while idx[s] < len(buckets[s]):
            iid = buckets[s][idx[s]][1]
            idx[s] += 1
            rot, lic, lurl, auth, akey, land = rows[iid]
            if used[akey] >= max_per_author:
                stats['skip_author_used'] += 1
                continue
            used[akey] += 1
            taken[s] += 1
            out.append({'key': f'openimages_{iid}', 'source': 'openimages', 'url': OI_IMG_URL.format(id=iid), 'licence': lic,
                        'licence_url': lurl, 'author': auth, 'landing_url': land, 'group': akey, 'stratum': s,
                        'split': split_of(akey, dev_frac), 'rotation_ccw': rot, 'exif': None})
            break
        else:
            active.remove(s)
    stats.update({'taken_' + s: v for s, v in taken.items()})
    return out, dict(stats)


def cmd_openimages(a):
    meta = os.path.join(a.root, 'meta', 'openimages')
    ledger = os.path.join(a.root, 'manifests', 'downloads.jsonl')
    os.makedirs(os.path.dirname(ledger), exist_ok=True)
    info = fetch_file(OI_INFO_URL, os.path.join(meta, os.path.basename(OI_INFO_URL)), ledger)
    labels = fetch_file(OI_LABELS_URL, os.path.join(meta, os.path.basename(OI_LABELS_URL)), ledger)
    strata = parse_strata(a.strata)
    m = math.ceil(a.n * a.oversample)
    sdir = os.path.join(a.root, 'stage', 'openimages')
    params = {'n_cand': m, 'seed': a.seed, 'strata': strata, 'max_per_author': a.max_per_author, 'policy': a.licence_policy, 'dev_frac': a.dev_frac, 'v': 1}
    cands = load_or_select(sdir, params, lambda: select_openimages(info, labels, m, a.seed, strata, a.max_per_author, a.licence_policy, a.dev_frac))
    check_disk(a.root, a.n * 320_000)
    return run_downloads(sdir, cands, a.n, a.workers, Limiter(rps=a.rps), a.cpu_budget_h, a.retry_failed, a.long_side)


# ---------------- YFCC100M ----------------
_YFCC_BYTE = {'%02x' % v: '%x' % v for v in range(256)}


def yfcc_hash(download_url):
    """multimedia-commons object name: md5 of the downloadurl, each byte in hex WITHOUT zero padding (verified on 5 objects, 2026-12-28)."""
    h = hashlib.md5(download_url.encode('utf-8')).hexdigest()
    return ''.join(_YFCC_BYTE[h[i:i + 2]] for i in range(0, 32, 2))


def yfcc_url(download_url, source='s3'):
    if source == 's3':
        k = yfcc_hash(download_url)
        return YFCC_S3_URL.format(a=k[:3], b=k[3:6], k=k)
    m = re.match(r'https?://farm\d+\.staticflickr\.com/(\d+)/(\d+_[0-9a-f]+)\.(\w+)$', download_url)
    if not m:
        raise ValueError(download_url)
    return f'https://live.staticflickr.com/{m.group(1)}/{m.group(2)}_b.{m.group(3)}'


def _open_text(path):
    if path.endswith('.bz2'):
        return bz2.open(path, 'rt', encoding='utf-8', errors='replace')
    if path.endswith('.gz'):
        return gzip.open(path, 'rt', encoding='utf-8', errors='replace')
    return open(path, encoding='utf-8', errors='replace')


def exif_focal_ids(exif_tsv):
    """Pass 1 over the Webscope EXIF pack: sorted photo ids that have a usable focal length."""
    ids = []
    with _open_text(exif_tsv) as f:
        for line in f:
            try:
                pid, ex = parse_webscope_exif_line(line)
            except ValueError:
                continue
            if ex and (ex.get('focal35_mm') or (ex.get('focal_mm') and sensor_for(ex.get('make'), ex.get('model')))):
                ids.append(pid)
    return np.unique(np.asarray(ids, dtype=np.int64))


def select_yfcc(db, n_cand, seed, max_per_user=1, policy='all', exif_ids=None, image_source='s3', dev_frac=0.02):
    con = sqlite3.connect(f'file:{db}?mode=ro', uri=True)
    q = ('SELECT photoid, uid, title, description, usertags, longitude, latitude, downloadurl, licenseurl, licensename, pageurl, marker '
         'FROM yfcc100m_dataset')
    gs, stats = GroupSampler(max_per_user), Counter()
    for pid, uid, title, desc, tags, lon, lat, durl, lurl, lname, purl, marker in con.execute(q):
        stats['rows'] += 1
        if marker not in (0, '0'):
            stats['drop_video'] += 1
            continue
        if exif_ids is not None:
            i = np.searchsorted(exif_ids, int(pid))
            if i >= len(exif_ids) or exif_ids[i] != int(pid):
                stats['drop_no_exif_focal'] += 1
                continue
        lic = licence_code(lurl or lname)
        if not licence_ok(lic, policy):
            stats['drop_licence'] += 1
            continue
        h = h01(seed, pid)
        if not gs.can_enter(uid, h):
            stats['skip_user_cap'] += 1
            continue
        if keyword_hit(title, desc, tags):
            stats['drop_keyword'] += 1
            continue
        g = geo_excluded(lat, lon)
        if g:
            stats['drop_geo'] += 1
            continue
        try:
            url = yfcc_url(durl, image_source)
        except ValueError:
            stats['drop_bad_url'] += 1
            continue
        gs.add(uid, h, {'key': f'yfcc_{pid}', 'source': 'yfcc', 'url': url, 'licence': lic, 'licence_url': lurl, 'author': uid,
                        'landing_url': purl, 'group': uid, 'stratum': None, 'split': split_of(uid, dev_frac), 'exif': None, 'photoid': int(pid)})
    con.close()
    return gs.top(n_cand), dict(stats)


def cmd_yfcc(a):
    if a.require_exif and not a.exif_tsv:
        log('--require-exif needs --exif-tsv (Yahoo Webscope yfcc100m_exif). It is not available without a Yahoo account, and the public '
            'images carry no EXIF (ACQUISITION.md section 3). Use `commons` for EXIF focal without a login.')
        return 2
    db = a.db or os.path.join(a.root, 'meta', 'yfcc', 'yfcc100m_dataset.sql')
    if not os.path.exists(db):
        fetch_file(YFCC_DB_URL, db, os.path.join(a.root, 'manifests', 'downloads.jsonl'))
    m = math.ceil(a.n * a.oversample)
    sdir = os.path.join(a.root, 'stage', 'yfcc')
    params = {'n_cand': m, 'seed': a.seed, 'max_per_user': a.max_per_user, 'policy': a.licence_policy, 'exif': bool(a.require_exif),
              'image_source': a.image_source, 'dev_frac': a.dev_frac, 'v': 1}

    def sel():
        ids = exif_focal_ids(a.exif_tsv) if a.require_exif else None
        cands, stats = select_yfcc(db, m, a.seed, a.max_per_user, a.licence_policy, ids, a.image_source, a.dev_frac)
        if a.require_exif:
            want = {c['photoid']: c for c in cands}
            with _open_text(a.exif_tsv) as f:                   # pass 2: attach the EXIF of the chosen photos
                for line in f:
                    try:
                        pid = int(line.split('\t', 1)[0])
                    except ValueError:
                        continue
                    if pid in want:
                        want[pid]['exif'] = parse_webscope_exif_line(line)[1]
        return cands, stats
    cands = load_or_select(sdir, params, sel)
    check_disk(a.root, a.n * (140_000 if a.image_source == 's3' else 350_000))
    lim = Limiter(rps=a.rps if a.image_source == 's3' else min(a.rps, 3.0))
    return run_downloads(sdir, cands, a.n, a.workers if a.image_source == 's3' else min(a.workers, 4), lim, a.cpu_budget_h, a.retry_failed,
                         a.long_side)


# ---------------- Wikimedia Commons (EXIF route) ----------------
_SQL_TOK = re.compile(rb"'([^'\\]*(?:\\.[^'\\]*)*)'|(NULL)|(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", re.S)
_SQL_ESC = {b'0': b'\0', b'n': b'\n', b'r': b'\r', b't': b'\t', b'Z': b'\x1a', b'b': b'\b'}


def sql_unescape(b):
    return re.sub(rb'\\(.)', lambda m: _SQL_ESC.get(m.group(1), m.group(1)), b, flags=re.S)


def iter_sql_rows(fh, table):
    """Rows of `table` from a mysqldump stream (binary). Values stay raw bytes (strings still escaped; use sql_unescape)."""
    names, in_create, in_insert, vals = [], False, False, []
    head = b'INSERT INTO `' + table.encode() + b'` VALUES'
    for line in fh:
        if line.startswith(b'CREATE TABLE `' + table.encode() + b'`'):
            names, in_create = [], True
            continue
        if in_create:
            m = re.match(rb'\s*`(\w+)`', line)
            if m:
                names.append(m.group(1).decode())
            if line.startswith(b')'):
                in_create = False
            continue
        start = 0
        if line.startswith(head):
            in_insert, start = True, len(head)
        if not in_insert:
            continue
        for m in _SQL_TOK.finditer(line, start):
            s, nul, num = m.groups()
            vals.append(s if s is not None else (None if nul else num))
            if len(vals) == len(names):
                yield dict(zip(names, vals))
                vals = []
        if line.rstrip().endswith(b';'):
            in_insert = False


def select_commons(dump_path, n_cand, seed, max_per_actor=1, aspects=tuple(SENSOR_ASPECTS), dev_frac=0.02, cpu_budget_h=20.0):
    gs, stats, cpu0 = GroupSampler(max_per_actor), Counter(), time.process_time()
    with (gzip.open(dump_path, 'rb') if dump_path.endswith('.gz') else open(dump_path, 'rb')) as f:
        for r in iter_sql_rows(f, 'image'):
            stats['rows'] += 1
            if stats['rows'] % 1_000_000 == 0:
                log(f'commons scan {stats["rows"]:,} rows  {dict(stats)}')
                if (time.process_time() - cpu0) / 3600 > cpu_budget_h:
                    raise SystemExit('CPU budget reached during the dump scan (the scan is not resumable; raise --cpu-budget-h)')
            if r.get('img_minor_mime') != b'jpeg':
                continue
            stats['jpeg'] += 1
            w, h = int(r['img_width'] or 0), int(r['img_height'] or 0)
            if min(w, h) < 1000 or max(w, h) < 1300 or aspect_class(w, h, aspects) is None:
                stats['drop_size_or_aspect'] += 1
                continue
            meta = r['img_metadata'] or b''
            if b'FocalLength' not in meta:
                stats['drop_no_focal'] += 1
                continue
            sha, actor = r['img_sha1'].decode(), r['img_actor'].decode()
            hh = h01(seed, sha)
            if not gs.can_enter(actor, hh):
                stats['skip_actor_cap'] += 1
                continue
            name = sql_unescape(r['img_name']).decode('utf-8', 'replace')
            if keyword_hit(name):
                stats['drop_keyword'] += 1
                continue
            exif, lat, lon = commons_meta(sql_unescape(meta))
            fov, rule, f35, src = fov_from_exif(exif, w, h, aspects)
            if rule != 'ok':
                stats['drop_exif_' + rule] += 1
                continue
            if geo_excluded(lat, lon):
                stats['drop_geo'] += 1
                continue
            gs.add(actor, hh, {'key': f'commons_{sha}', 'source': 'commons', 'title': name, 'w_file': w, 'h_file': h, 'exif': exif,
                               'group': f'commons_actor_{actor}', 'stratum': None, 'split': split_of(f'commons_actor_{actor}', dev_frac)})
    return gs.top(n_cand), dict(stats)


def _strip_html(s):
    return re.sub(r'\s+', ' ', re.sub(r'<[^>]+>', ' ', s or '')).strip()[:200]


def commons_enrich(cands, sdir, policy, lim):
    """Licence, author and a standard-width thumbnail URL for each candidate via the Action API (batches of 50, one at a time).
    Cached in api.jsonl, so a rerun does not repeat requests."""
    cache_p = os.path.join(sdir, 'api.jsonl')
    cache = {r['key']: r for r in read_jsonl(cache_p)}
    todo = [c for c in cands if c['key'] not in cache]
    for width in (1280, 960):                  # landscape -> 1280 wide, portrait -> 960 wide: both standard steps, long side >= 1280
        group = [c for c in todo if (c['w_file'] >= c['h_file']) == (width == 1280)]
        batches, cur = [], []
        for c in group:                         # at most 50 titles and about 6,000 URL characters per request
            if cur and (len(cur) == 50 or sum(len(urllib.parse.quote(x['title'])) + 10 for x in cur + [c]) > 6000):
                batches.append(cur)
                cur = []
            cur.append(c)
        batches += [cur] if cur else []
        for batch in batches:
            q = {'action': 'query', 'format': 'json', 'formatversion': '2', 'maxlag': '5', 'prop': 'imageinfo',
                 'iiprop': 'url|size|extmetadata', 'iiurlwidth': str(width),
                 'iiextmetadatafilter': 'LicenseShortName|LicenseUrl|Artist', 'titles': '|'.join('File:' + c['title'] for c in batch)}
            try:
                raw = http_get(COMMONS_API + '?' + urllib.parse.urlencode(q), lim, headers={'Accept-Encoding': 'gzip'})
                j = json.loads(gzip.decompress(raw) if raw[:2] == b'\x1f\x8b' else raw)
            except Exception as e:                                       # noqa: BLE001
                log(f'API batch failed ({e}); will retry on the next run')
                continue
            pages = {p.get('title', '').replace(' ', '_'): p for p in j.get('query', {}).get('pages', [])}
            with open(cache_p, 'a') as fh:
                for c in batch:
                    p = pages.get('File:' + c['title'].replace(' ', '_'))
                    ii = (p or {}).get('imageinfo') or [{}]
                    ii = ii[0]
                    em = ii.get('extmetadata') or {}
                    rec = {'key': c['key'], 'thumburl': ii.get('thumburl'), 'thumbwidth': ii.get('thumbwidth'), 'thumbheight': ii.get('thumbheight'),
                           'licence_name': (em.get('LicenseShortName') or {}).get('value'), 'licence_url': (em.get('LicenseUrl') or {}).get('value'),
                           'author': _strip_html((em.get('Artist') or {}).get('value')), 'landing_url': ii.get('descriptionurl'),
                           'missing': p is None or 'missing' in p}
                    cache[c['key']] = rec
                    fh.write(json.dumps(rec, sort_keys=True) + '\n')
    out, stats = [], Counter()
    for c in cands:
        e = cache.get(c['key'])
        if not e or e.get('missing') or not e.get('thumburl'):
            stats['drop_api_missing'] += 1
            continue
        lic = licence_code(e.get('licence_name') or e.get('licence_url'))
        if not licence_ok(lic, policy):
            stats['drop_licence'] += 1
            continue
        c2 = {k: v for k, v in c.items() if k not in ('w_file', 'h_file')}
        c2.update({'url': e['thumburl'], 'licence': lic, 'licence_url': e.get('licence_url'), 'author': e.get('author'),
                   'landing_url': e.get('landing_url'), 'expect_wh': [e.get('thumbwidth'), e.get('thumbheight')]})
        out.append(c2)
    return out, dict(stats)


def cmd_commons(a):
    dump = a.dump or os.path.join(a.root, 'meta', 'commons', 'commonswiki-latest-image.sql.gz')
    if not os.path.exists(dump):
        fetch_file(COMMONS_DUMP_URL, dump, os.path.join(a.root, 'manifests', 'downloads.jsonl'))
    m = math.ceil(a.n * a.oversample)
    sdir = os.path.join(a.root, 'stage', 'commons')
    params = {'n_cand': m, 'seed': a.seed, 'max_per_actor': a.max_per_user, 'aspects': a.aspects, 'dev_frac': a.dev_frac,
              'dump_bytes': os.path.getsize(dump), 'v': 1}
    cands = load_or_select(sdir, params, lambda: select_commons(dump, m, a.seed, a.max_per_user, tuple(a.aspects.split(',')), a.dev_frac,
                                                                 a.cpu_budget_h))
    cands, st = commons_enrich(cands, sdir, a.licence_policy, Limiter(rps=4.0))
    log(f'commons after the API step: {len(cands)} candidates {st}')
    check_disk(a.root, a.n * 400_000)
    # Wikimedia media rules: at most 2 concurrent requests and 25 Mbit/s in total.
    return run_downloads(sdir, cands, a.n, min(a.workers, 2), Limiter(rps=8.0, bps=2.8e6), a.cpu_budget_h, a.retry_failed, a.long_side,
                         tuple(a.aspects.split(',')))


# ---------------- dedupe against EXPOSED evaluation photos ----------------
IMG_EXT = ('.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff')
NOT_RGB_NAME = re.compile(r'depth|disp|mask|normal|conf|valid|seg|label|gt\b|_gt|gt_|sky', re.I)


def eval_files(path):
    if os.path.isfile(path) and not path.lower().endswith(IMG_EXT):
        with open(path) as f:
            return [x.strip() for x in f if x.strip()]
    if os.path.isfile(path):
        return [path]
    out = []
    for d, dirs, files in os.walk(path, followlinks=False):
        dirs.sort()
        for fn in sorted(files):
            rel = os.path.relpath(os.path.join(d, fn), path)
            if fn.lower().endswith(IMG_EXT) and not NOT_RGB_NAME.search(rel):
                out.append(os.path.join(d, fn))
    return out


def eval_hashes(path, cache_dir, rehash=False):
    slug = re.sub(r'[^A-Za-z0-9]+', '_', os.path.abspath(path)).strip('_')[-60:] + '_' + hashlib.sha1(os.path.abspath(path).encode()).hexdigest()[:8]
    cp = os.path.join(cache_dir, slug + '.jsonl')
    if os.path.exists(cp) and not rehash:
        return read_jsonl(cp)
    recs, skipped = [], Counter()
    for fp in eval_files(path):
        try:
            with Image.open(fp) as im:
                if im.mode not in ('RGB', 'RGBA', 'P', 'CMYK', 'YCbCr'):
                    skipped['mode_' + im.mode] += 1
                    continue
                im = ImageOps.exif_transpose(im).convert('RGB')
                recs.append({'path': fp, 'phash': f'{phash(im):016x}', 'phash_flip': f'{phash(ImageOps.mirror(im)):016x}'})
        except Exception as e:                                           # noqa: BLE001
            skipped[type(e).__name__] += 1
    write_jsonl(cp, recs)
    log(f'eval {path}: {len(recs)} photos hashed, skipped {dict(skipped)} -> {cp}')
    return recs


def staged_records(root, sources=None):
    out = []
    sroot = os.path.join(root, 'stage')
    for src in sorted(os.listdir(sroot)) if os.path.isdir(sroot) else []:
        if sources and src not in sources:
            continue
        idir = os.path.join(sroot, src, 'img')
        for d, _, files in os.walk(idir):
            for fn in files:
                if fn.endswith('.json'):
                    with open(os.path.join(d, fn)) as f:
                        out.append(json.load(f))
    return sorted(out, key=lambda r: r['key'])


def cmd_dedupe(a):
    bad = [p for p in a.eval_lists if FRESH_GUARD.search(os.path.abspath(p))]
    if bad:
        log(f'REFUSED: {bad} look like fresh or closed sets. Only exposed sets are hashed; fresh sets are protected by name and GPS (ACQUISITION.md).')
        return 2
    cache = os.path.join(a.root, 'manifests', 'eval_phash')
    ev, per = [], {}
    for p in a.eval_lists:
        recs = eval_hashes(p, cache, a.rehash)
        per[p] = len(recs)
        for r in recs:
            ev.append((int(r['phash'], 16), r['path']))
            ev.append((int(r['phash_flip'], 16), r['path'] + ' (mirrored)'))
    pool = staged_records(a.root)
    dmin, arg = min_distances([int(r['phash'], 16) for r in pool], [v for v, _ in ev])
    seen, out, stats = {}, [], Counter()
    for r, d, i in zip(pool, dmin.tolist(), arg.tolist()):
        drop = None
        if d <= a.threshold:
            drop = 'eval_near_copy'
        elif r['phash'] in seen:
            drop = 'pool_duplicate'
        else:
            seen[r['phash']] = r['key']
        stats[drop or 'keep'] += 1
        out.append({'key': r['key'], 'd_eval': int(d), 'nearest_eval': ev[i][1] if i >= 0 and d <= 20 else None, 'drop': drop,
                    'dup_of': seen.get(r['phash']) if drop == 'pool_duplicate' else None})
    write_jsonl(os.path.join(a.root, 'stage', 'dedupe.jsonl'), out)
    sharded = {r['key'] for r in iter_manifest_parts(a.root)}
    late = sorted(r['key'] for r in out if r['drop'] and r['key'] in sharded)
    atomic_write(os.path.join(a.root, 'manifests', 'excluded_after_shard.txt'), ''.join(k + '\n' for k in late))
    hist = Counter(min(int(d), 21) for d in dmin.tolist())
    summary = {'threshold_drop_if_le': a.threshold, 'eval_lists': per, 'n_eval_hashes': len(ev), 'n_pool': len(pool), 'counts': dict(stats),
               'hist_d_eval_0_to_20_plus': [hist.get(i, 0) for i in range(22)], 'already_sharded_now_excluded': len(late),
               't': time.strftime('%Y-%m-%dT%H:%M:%S')}
    atomic_write(os.path.join(a.root, 'manifests', 'dedupe_summary.json'), json.dumps(summary, indent=1, sort_keys=True))
    log(f'dedupe: {summary}')
    return 0


# ---------------- shards ----------------
def iter_manifest_parts(root):
    pdir = os.path.join(root, 'manifests', 'parts')
    for fn in sorted(os.listdir(pdir)) if os.path.isdir(pdir) else []:
        if fn.endswith('.jsonl'):
            yield from read_jsonl(os.path.join(pdir, fn))


def shard_json(rec):
    return {k: rec.get(k) for k in CONTRACT + EXTRAS}


def write_shard(root, idx, recs):
    idir, pdir = os.path.join(root, 'images'), os.path.join(root, 'manifests', 'parts')
    os.makedirs(idir, exist_ok=True)
    os.makedirs(pdir, exist_ok=True)
    name = f'shard-{idx:06d}.tar'
    tmp = os.path.join(idir, name + '.tmp')
    with tarfile.open(tmp, 'w', format=tarfile.USTAR_FORMAT) as tf:
        for r in recs:
            jp, _ = stage_paths(os.path.join(root, 'stage', r['source']), r['key'])
            with open(jp, 'rb') as f:
                img = f.read()
            for member, data in ((r['key'] + '.jpg', img), (r['key'] + '.json', json.dumps(shard_json(r), sort_keys=True).encode())):
                ti = tarfile.TarInfo(member)
                ti.size, ti.mtime, ti.mode = len(data), 0, 0o644
                tf.addfile(ti, io.BytesIO(data))
    sha = hashlib.sha256()
    with open(tmp, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            sha.update(b)
    write_jsonl(os.path.join(pdir, f'shard-{idx:06d}.jsonl'), [dict(shard_json(r), shard=idx) for r in recs])
    atomic_write(os.path.join(pdir, f'shard-{idx:06d}.sha256'), f'{sha.hexdigest()}  {name}\n')
    os.replace(tmp, os.path.join(idir, name))
    return sha.hexdigest()


def rebuild_manifests(root):
    mdir, pdir = os.path.join(root, 'manifests'), os.path.join(root, 'manifests', 'parts')
    names = sorted(fn for fn in os.listdir(pdir) if fn.endswith('.jsonl')) if os.path.isdir(pdir) else []
    lines, shas = [], []
    for fn in names:
        if not os.path.exists(os.path.join(root, 'images', fn.replace('.jsonl', '.tar'))):
            continue                                       # a crash between manifest and rename: that shard is rebuilt next run
        with open(os.path.join(pdir, fn)) as f:
            lines.append(f.read())
        with open(os.path.join(pdir, fn.replace('.jsonl', '.sha256'))) as f:
            shas.append(f.read())
    atomic_write(os.path.join(mdir, 'images.jsonl'), ''.join(lines))
    atomic_write(os.path.join(mdir, 'images.sha256'), ''.join(shas))


def cmd_shard(a):
    ded = {r['key']: r for r in read_jsonl(os.path.join(a.root, 'stage', 'dedupe.jsonl'))}
    pool = staged_records(a.root, a.sources.split(',') if a.sources else None)
    missing = [r['key'] for r in pool if r['key'] not in ded]
    if missing:
        log(f'{len(missing)} staged photos have no dedupe record (e.g. {missing[:3]}): run `dedupe` first')
        return 2
    pdir = os.path.join(a.root, 'manifests', 'parts')
    done_idx = sorted(int(fn[6:12]) for fn in os.listdir(pdir) if fn.endswith('.jsonl')) if os.path.isdir(pdir) else []
    for i in done_idx:                                     # drop half-written shards (manifest part present, tar missing)
        if not os.path.exists(os.path.join(a.root, 'images', f'shard-{i:06d}.tar')):
            for ext in ('.jsonl', '.sha256'):
                p = os.path.join(pdir, f'shard-{i:06d}{ext}')
                if os.path.exists(p):
                    os.remove(p)
    rebuild_manifests(a.root)
    sharded = {r['key'] for r in iter_manifest_parts(a.root)}
    nxt = 1 + max([int(fn[6:12]) for fn in os.listdir(pdir) if fn.endswith('.jsonl')] if os.path.isdir(pdir) else [-1], default=-1)
    rest = sorted((r for r in pool if r['key'] not in sharded and not ded[r['key']]['drop']), key=lambda r: h01(a.seed, r['key']))
    made = 0
    while len(rest) >= a.shard_size or (a.flush and rest):
        chunk, rest = rest[:a.shard_size], rest[a.shard_size:]
        write_shard(a.root, nxt, chunk)
        made, nxt = made + 1, nxt + 1
        rebuild_manifests(a.root)
        if a.prune_stage:                                  # the shard now holds the pixels; keep the staged .json (phash, licence)
            for r in chunk:
                jp = stage_paths(os.path.join(a.root, 'stage', r['source']), r['key'])[0]
                if os.path.exists(jp):
                    os.remove(jp)
    log(f'shard: {made} new shards; {len(rest)} photos wait for a full shard (use --flush for the last partial one)')
    if a.manifest_copy:
        os.makedirs(a.manifest_copy, exist_ok=True)
        for fn in ('images.jsonl', 'images.sha256', 'dedupe_summary.json', 'excluded_after_shard.txt', 'downloads.jsonl'):
            p = os.path.join(a.root, 'manifests', fn)
            if os.path.exists(p):
                shutil.copy2(p, os.path.join(a.manifest_copy, fn))
        for src in os.listdir(os.path.join(a.root, 'stage')):
            p = os.path.join(a.root, 'stage', src, 'selection.json')
            if os.path.exists(p):
                shutil.copy2(p, os.path.join(a.manifest_copy, f'selection_{src}.json'))
    return 0


def cmd_fetch_meta(a):
    ledger = os.path.join(a.root, 'manifests', 'downloads.jsonl')
    os.makedirs(os.path.dirname(ledger), exist_ok=True)
    urls = {'openimages': [OI_INFO_URL, OI_LABELS_URL], 'yfcc': [YFCC_DB_URL], 'commons': [COMMONS_DUMP_URL]}[a.what]
    for u in urls:
        fetch_file(u, os.path.join(a.root, 'meta', a.what, os.path.basename(u)), ledger)
    return 0


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', default=default_root(), help='$NG (default /freespace/local/$USER/ng)')
    sub = p.add_subparsers(dest='cmd', required=True)

    def common(sp, workers, rps):
        sp.add_argument('--n', type=int, required=True)
        sp.add_argument('--seed', type=int, required=True)
        sp.add_argument('--oversample', type=float, default=1.25)
        sp.add_argument('--licence-policy', choices=('all', 'no-nd', 'no-nc-nd', 'permissive'), default='all')
        sp.add_argument('--dev-frac', type=float, default=0.02, help='fraction of photographers whose photos get split=dev_holdout')
        sp.add_argument('--workers', type=int, default=workers)
        sp.add_argument('--rps', type=float, default=rps)
        sp.add_argument('--cpu-budget-h', type=float, default=20.0, help='stop cleanly before the 24 CPU-hour limit for non-Slurm processes')
        sp.add_argument('--retry-failed', action='store_true')
        sp.add_argument('--long-side', type=int, default=LONG_SIDE)
    sp = sub.add_parser('fetch-meta')
    sp.add_argument('what', choices=('openimages', 'yfcc', 'commons'))
    sp = sub.add_parser('openimages')
    common(sp, 16, 40.0)
    sp.add_argument('--strata', default='indoor=0.45,urban=0.25,nature=0.15,other=0.15')
    sp.add_argument('--max-per-author', type=int, default=1)
    sp = sub.add_parser('yfcc')
    common(sp, 16, 40.0)
    sp.add_argument('--require-exif', action='store_true')
    sp.add_argument('--exif-tsv')
    sp.add_argument('--db')
    sp.add_argument('--image-source', choices=('s3', 'flickr'), default='s3')
    sp.add_argument('--max-per-user', type=int, default=1)
    sp = sub.add_parser('commons')
    common(sp, 2, 8.0)
    sp.add_argument('--dump')
    sp.add_argument('--max-per-user', type=int, default=1)
    sp.add_argument('--aspects', default='3:2,4:3,16:9')
    sp = sub.add_parser('dedupe')
    sp.add_argument('--eval-lists', nargs='+', required=True)
    sp.add_argument('--threshold', type=int, default=PHASH_DROP)
    sp.add_argument('--rehash', action='store_true')
    sp = sub.add_parser('shard')
    sp.add_argument('--seed', type=int, default=0)
    sp.add_argument('--flush', action='store_true')
    sp.add_argument('--sources')
    sp.add_argument('--shard-size', type=int, default=SHARD_SIZE)
    sp.add_argument('--manifest-copy')
    sp.add_argument('--prune-stage', action='store_true', help='delete staged .jpg files once their shard is written (halves the disk peak)')
    return p


def main(argc: int, *argv: str) -> int:
    a = build_parser().parse_args(list(argv[1:]))
    a.root = os.path.abspath(os.path.expandvars(a.root))
    return {'fetch-meta': cmd_fetch_meta, 'openimages': cmd_openimages, 'yfcc': cmd_yfcc, 'commons': cmd_commons,
            'dedupe': cmd_dedupe, 'shard': cmd_shard}[a.cmd](a)


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
