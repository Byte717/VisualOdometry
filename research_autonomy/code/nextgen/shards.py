"""Reading and writing the NEXTGEN image and label shards (PROJECT_CONTEXT/plans/NEXTGEN/SHARD_FORMAT.md, labels v1.2). Standard library, numpy and PIL only.

Layout under the root $NG:
  images/shard-%06d.tar                  <key>.jpg + <key>.json per photo (WebDataset: members grouped by key)
  labels/<teacher>_<cam>/shard-%06d.tar  <key>.npz per labelled photo, same numbering and keys
  labels/<teacher>_<cam>/done.jsonl      one line per finished shard; a shard is done only when its line exists
  labels/<teacher>_<cam>/failures.jsonl  one line per photo without a usable map (written with the shard's done line, same `run`)

A label (<key>.npz, see encode_label):
  logd   float16 (h', w')  natural log of metric axial depth in metres; 0 where valid == 0. (h', w') = label_size(h, w): long side 512 (smaller photos are enlarged), the photo's aspect
  valid  uint8 (h', w')    1 = usable: finite, > 0, and the model's own mask where it has one (own_mask = 1), else < 1000 m (own_mask = 0)
  own_mask uint8 0-d       1 if the model's own validity mask was used
  fov_x  float32 0-d       horizontal field of view in degrees: predicted (cam U) or given from EXIF (cam K)
  teacher, cam  str 0-d    load name of models.py; 'U' or 'K'
  tokens int32 0-d         MoGe family: base ViT tokens; UniDepthV2/UniK3D: resolution level; Depth Pro 2: 0 (fixed resolution); -1: unknown
  w, h   int32 0-d         size of the photo the model saw (the stored photo)
Resizing (resize_log_depth): bilinear (triangle kernel widened when shrinking) on log depth with invalid pixels excluded (normalized convolution: R(L*v)/R(v)); valid by nearest neighbour.

usage: python shards.py check <label dir>...          every label of every done shard against the contract; counts, speed and memory from done.jsonl
       python shards.py parity <label dir A> <label dir B>   per photo: |median(logd_B - logd_A)| on pixels valid in both, |median logd_B - median logd_A|, ...
"""
import fcntl
import hashlib
import io
import json
import os
import re
import tarfile
import zipfile

import numpy as np
from PIL import Image

SIDE = 512
KEY_RE = re.compile(r'^[A-Za-z0-9_-]+$')
LABEL_KEYS = ('logd', 'valid', 'own_mask', 'fov_x', 'teacher', 'cam', 'tokens', 'w', 'h')
LABEL_DTYPES = dict(logd=np.float16, valid=np.uint8, own_mask=np.uint8, fov_x=np.float32, tokens=np.int32, w=np.int32, h=np.int32)
FAR_M = 1000.          # without a mask of the model's own, depths at or beyond this are not valid
CAMS = ('U', 'K')


# ---- paths
def image_shard(root, i):
    return os.path.join(root, 'images', f'shard-{int(i):06d}.tar')


def label_dir(root, teacher, cam):
    assert cam in CAMS and re.fullmatch(r'[A-Za-z0-9_]+', teacher), (teacher, cam)
    return os.path.join(root, 'labels', f'{teacher}_{cam}')


def label_shard(root, teacher, cam, i):
    return os.path.join(label_dir(root, teacher, cam), f'shard-{int(i):06d}.tar')


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


# ---- reading tar shards
def split_name(name):
    """'<key>.<ext>' -> (key, ext). The key holds no dot (WebDataset: the key ends at the first dot of the base name)."""
    key, dot, ext = name.partition('.')
    if not dot or not KEY_RE.match(key) or '/' in name:
        raise ValueError(f'member name {name!r} is not <key>.<ext> with key characters [A-Za-z0-9_-]')
    return key, ext


def iter_members(path):
    """Yields (key, {ext: bytes}) in shard order, one item per key. Members of one key must be adjacent; a key that comes back raises ValueError."""
    seen, key, group = set(), None, {}
    with tarfile.open(path, 'r:') as tf:
        for ti in tf:
            if not ti.isfile():
                continue
            k, ext = split_name(ti.name)
            if k != key:
                if key is not None:
                    yield key, group
                if k in seen:
                    raise ValueError(f'{path}: members of key {k} are not adjacent')
                seen.add(k); key, group = k, {}
            if ext in group:
                raise ValueError(f'{path}: {ti.name} twice')
            group[ext] = tf.extractfile(ti).read()
    if key is not None:
        yield key, group


def decode_jpg(data):
    """JPEG bytes -> RGB uint8 HxWx3 (pixels as stored; no EXIF rotation)."""
    with Image.open(io.BytesIO(data)) as im:
        return np.asarray(im.convert('RGB'))


def iter_images(path, decode=True):
    """Yields (key, meta, rgb uint8 HxWx3, or the JPEG bytes if decode is False). A photo without its .jpg or .json raises ValueError."""
    for key, g in iter_members(path):
        if 'jpg' not in g or 'json' not in g:
            raise ValueError(f'{path}: {key} lacks .jpg or .json (has {sorted(g)})')
        meta = json.loads(g['json'])
        yield key, meta, (decode_jpg(g['jpg']) if decode else g['jpg'])


class TarIndex:
    """Random access to the members of a tar shard by name. Safe to pickle into data-loader workers (the file is reopened per process)."""
    def __init__(self, path):
        self.path, self._f, self._pid = path, None, None
        with tarfile.open(path, 'r:') as tf:
            self.members = {ti.name: (ti.offset_data, ti.size) for ti in tf if ti.isfile()}

    def __getstate__(self):
        return dict(path=self.path, members=self.members, _f=None, _pid=None)

    def read(self, name):
        if self._f is None or self._pid != os.getpid():
            self._f, self._pid = open(self.path, 'rb'), os.getpid()
        off, size = self.members[name]
        self._f.seek(off)
        return self._f.read(size)

    def keys(self, ext):
        return [n[:-len(ext)-1] for n in self.members if n.endswith('.'+ext)]

    def close(self):
        if self._f is not None:
            self._f.close(); self._f = None


class ImageShard(TarIndex):
    def keys(self, ext='jpg'):
        return super().keys(ext)

    def get(self, key, decode=True):
        """-> (meta, rgb uint8 HxWx3 or JPEG bytes)"""
        meta = json.loads(self.read(f'{key}.json')); jpg = self.read(f'{key}.jpg')
        return meta, (decode_jpg(jpg) if decode else jpg)


class LabelShard(TarIndex):
    def keys(self, ext='npz'):
        return super().keys(ext)

    def get(self, key):
        """-> dict of the label's arrays (checked against the contract)"""
        return decode_label(self.read(f'{key}.npz'))


def iter_labels(path):
    """Yields (key, label dict) in shard order."""
    for key, g in iter_members(path):
        yield key, decode_label(g['npz'])


# ---- labels
def label_size(h, w, side=SIDE):
    """(height, width) of a label for a photo of h x w: long side = side, the photo's aspect, rounded half up."""
    k = side/max(h, w)
    return max(1, int(h*k + .5)), max(1, int(w*k + .5))


def _taps(n, m):
    """Bilinear resampling of n samples to m along one axis: (source indices, weights), both m x taps. Output sample i is centred at (i+.5) n/m in edge coordinates;
    triangle kernel of half-width max(1, n/m) source pixels (widened when shrinking, as PIL and torch's antialias do), cut at the borders and renormalised."""
    s = n/m; sup = max(s, 1.); c = (np.arange(m)+.5)*s; j = np.floor(c-sup).astype(np.int64)[:, None]+np.arange(int(np.ceil(2*sup))+2)[None, :]
    wt = np.maximum(0., 1-np.abs(j+.5-c[:, None])/sup); wt[(j < 0) | (j >= n)] = 0.
    return np.clip(j, 0, n-1), wt/wt.sum(1, keepdims=True)


def _resample(a, m, axis):
    j, wt = _taps(a.shape[axis], m); a = np.moveaxis(a, axis, 0); out = np.zeros((m,)+a.shape[1:])
    for k in range(j.shape[1]):
        out += wt[:, k].reshape((m,)+(1,)*(a.ndim-1))*a[j[:, k]]
    return np.moveaxis(out, 0, axis)


def resize_log_depth(logd, valid, hw):
    """Log depth (float, HxW) and its validity (bool, HxW) -> (logd float32 (h', w'), valid bool (h', w')) at hw = (h', w').
    Bilinear (_taps, separable, float64) on log depth with invalid pixels excluded (normalized convolution): R(L v)/R(v); invalid and non-finite inputs never enter a value.
    valid: the nearest source pixel (the one under the output pixel's centre) is valid. Output logd is 0 where not valid."""
    logd = np.asarray(logd, np.float64); v = np.asarray(valid, bool) & np.isfinite(logd); H, W = hw; h, w = logd.shape
    nd = _resample(_resample(np.stack([np.where(v, logd, 0.), v.astype(np.float64)], -1), H, 0), W, 1); num, den = nd[..., 0], nd[..., 1]
    rows = np.minimum(((np.arange(H)+.5)*h/H).astype(np.int64), h-1); cols = np.minimum(((np.arange(W)+.5)*w/W).astype(np.int64), w-1)
    near = v[rows[:, None], cols[None, :]]
    with np.errstate(divide='ignore', invalid='ignore'):
        out = num/den
    ok = near & (den > 1e-9) & np.isfinite(out)
    return np.where(ok, out, 0).astype(np.float32), ok


def npz_bytes(arrays):
    """np.savez_compressed with fixed member times: the same arrays give the same bytes."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as z:
        for name, a in arrays.items():
            b = io.BytesIO(); np.lib.format.write_array(b, np.asanyarray(a), allow_pickle=False)
            zi = zipfile.ZipInfo(name+'.npy', date_time=(1980, 1, 1, 0, 0, 0)); zi.compress_type = zipfile.ZIP_DEFLATED; zi.external_attr = 0o644 << 16
            z.writestr(zi, b.getvalue())
    return buf.getvalue()


def check_label(d):
    """Raises ValueError unless d is a label as SHARD_FORMAT.md v1 defines it."""
    if tuple(sorted(d)) != tuple(sorted(LABEL_KEYS)):
        raise ValueError(f'label keys {sorted(d)} != {sorted(LABEL_KEYS)}')
    for k, t in LABEL_DTYPES.items():
        if d[k].dtype != t:
            raise ValueError(f'{k}: dtype {d[k].dtype}, expected {np.dtype(t)}')
    for k in ('own_mask', 'fov_x', 'teacher', 'cam', 'tokens', 'w', 'h'):
        if d[k].ndim != 0:
            raise ValueError(f'{k}: not 0-d')
    if int(d['own_mask']) not in (0, 1):
        raise ValueError('own_mask not 0/1')
    if d['teacher'].dtype.kind != 'U' or d['cam'].dtype.kind != 'U' or str(d['cam']) not in CAMS:
        raise ValueError('teacher/cam')
    hw = label_size(int(d['h']), int(d['w']))
    if d['logd'].shape != hw or d['valid'].shape != hw:
        raise ValueError(f'map shapes {d["logd"].shape}, {d["valid"].shape}; expected {hw} for a {int(d["w"])}x{int(d["h"])} photo')
    if not np.isin(d['valid'], (0, 1)).all() or not np.isfinite(d['logd'][d['valid'] == 1]).all():
        raise ValueError('valid not 0/1, or a valid pixel is not finite')
    if not 0 < float(d['fov_x']) < 180:
        raise ValueError(f'fov_x {float(d["fov_x"])}')


def encode_label(logd, valid, own_mask, fov_x, teacher, cam, tokens, w, h):
    d = dict(logd=np.where(valid, logd, 0).astype(np.float16), valid=np.asarray(valid).astype(np.uint8), own_mask=np.array(bool(own_mask), np.uint8), fov_x=np.array(fov_x, np.float32), teacher=np.array(str(teacher)),
             cam=np.array(str(cam)), tokens=np.array(tokens, np.int32), w=np.array(w, np.int32), h=np.array(h, np.int32))
    check_label(d)
    return npz_bytes(d)


def decode_label(data):
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    check_label(d)
    return d


# ---- writing tar shards atomically
class Busy(RuntimeError):
    """Another process is writing this shard."""


def _tarinfo(name, size):
    ti = tarfile.TarInfo(name); ti.size, ti.mtime, ti.mode, ti.uid, ti.gid, ti.uname, ti.gname = size, 0, 0o644, 0, 0, '', ''
    return ti


def fsync_dir(d):
    try:
        fd = os.open(d, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


class ShardWriter:
    """Writes <path> atomically: members go to <path>.part (an exclusive lock keeps a second writer out: Busy), commit() fsyncs it and renames it to <path>.
    Used as a context manager it commits on a normal exit and removes the .part file on an exception; abort() removes it explicitly."""
    def __init__(self, path):
        self.path, self.part, self.closed = path, path+'.part', False
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        fd = os.open(self.part, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd); raise Busy(path) from None
        os.ftruncate(fd, 0)
        self.f = os.fdopen(fd, 'wb'); self.tar = tarfile.open(fileobj=self.f, mode='w', format=tarfile.PAX_FORMAT); self.names = set()

    def add(self, name, data):
        split_name(name)
        if name in self.names:
            raise ValueError(f'{name} twice')
        self.names.add(name); self.tar.addfile(_tarinfo(name, len(data)), io.BytesIO(data))

    def commit(self):
        self.tar.close(); self.f.flush(); os.fsync(self.f.fileno())
        os.replace(self.part, self.path); fsync_dir(os.path.dirname(os.path.abspath(self.path)))
        self.f.close(); self.closed = True

    def abort(self):
        if self.closed:
            return
        try:
            self.tar.close()
        except Exception:
            pass
        try:
            os.unlink(self.part)
        except FileNotFoundError:
            pass
        self.f.close(); self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is not None:
            self.abort()
        elif not self.closed:
            self.commit()
        return False


def write_image_shard(path, photos):
    """photos: iterable of (key, meta dict, JPEG bytes). Written atomically, members <key>.jpg then <key>.json."""
    with ShardWriter(path) as w:
        for key, meta, jpg in photos:
            if not KEY_RE.match(key) or meta.get('key', key) != key:
                raise ValueError(f'key {key!r}')
            w.add(f'{key}.jpg', jpg); w.add(f'{key}.json', json.dumps(meta, sort_keys=True).encode())


# ---- jsonl records (done.jsonl, failures.jsonl): appended under an exclusive lock, one write, fsynced
def append_jsonl(path, records):
    data = ''.join(json.dumps(r, sort_keys=True)+'\n' for r in records).encode()
    if not data:
        return
    fd = os.open(path, os.O_RDWR | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        n = os.fstat(fd).st_size
        if n and os.pread(fd, 1, n-1) != b'\n':        # a line cut off by a crash stays a line of its own and is skipped by read_jsonl
            data = b'\n'+data
        while data:
            data = data[os.write(fd, data):]
        os.fsync(fd)
    finally:
        os.close(fd)


def read_jsonl(path):
    """Records of a jsonl file; lines that do not parse (cut off by a crash) are skipped. A missing file has none."""
    if not os.path.exists(path):
        return []
    out = []
    with open(path) as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def read_done(ldir, complete_only=True):
    """{shard number: its latest done record}. complete_only drops shards whose latest record is partial (a --limit run)."""
    d = {}
    for r in read_jsonl(os.path.join(ldir, 'done.jsonl')):
        d[int(r['shard'])] = r
    return {k: r for k, r in d.items() if r.get('complete', True) or not complete_only}


def read_failures(ldir):
    """Failure records of the runs that finished their shard (a failure line counts only with the done line of the same run)."""
    done = read_done(ldir, complete_only=False)
    return [r for r in read_jsonl(os.path.join(ldir, 'failures.jsonl')) if int(r['shard']) in done and done[int(r['shard'])]['run'] == r['run']]


# ---- command line: check label directories, compare two runs
def check_dir(ldir):
    """-> (summary dict, problems list). Every done shard: file present, sha256 as recorded, every member a contract label of this teacher and camera, count as recorded."""
    done, problems, n, own, vals = read_done(ldir, complete_only=False), [], 0, 0, []
    teacher, _, cam = os.path.basename(os.path.normpath(ldir)).rpartition('_')
    for i, r in sorted(done.items()):
        p = os.path.join(ldir, f'shard-{i:06d}.tar')
        if not os.path.exists(p) or sha256_file(p) != r.get('label_sha256'):
            problems.append(f'shard {i:06d}: label file missing or sha256 differs from done.jsonl'); continue
        k = 0
        try:
            for key, d in iter_labels(p):
                k += 1; own += int(d['own_mask']); vals.append(float(d['valid'].mean()))
                if (str(d['teacher']), str(d['cam'])) != (teacher, cam):
                    problems.append(f'shard {i:06d} {key}: teacher/cam {d["teacher"]}/{d["cam"]} in {teacher}_{cam}')
        except ValueError as e:
            problems.append(f'shard {i:06d}: {e}')
        if k != r['labelled']:
            problems.append(f'shard {i:06d}: {k} labels, done.jsonl says {r["labelled"]}')
        n += k
    R = list(done.values()); f = read_failures(ldir); g = lambda key: [r.get(key) for r in R if r.get(key) is not None]
    s = dict(dir=os.path.basename(os.path.normpath(ldir)), shards=len(R), complete=sum(bool(r.get('complete')) for r in R), labels=n, photos=sum(g('photos')), failed=sum(g('failed')),
             skipped_no_exif=sum(g('skipped_no_exif')), own_mask=own, valid_mean=round(float(np.mean(vals)), 4) if vals else None,
             s_per_photo=g('s_per_photo'), s_per_photo_median=g('s_per_photo_median'), peak_gpu_gb=max(g('peak_gpu_gb'), default=None), gpu=sorted(set(g('gpu'))),
             dtype=sorted(set(g('dtype'))), smoke_fov=sorted(set(g('smoke_fov'))), depth_median_m=g('depth_median_m'), fov_median_deg=g('fov_median_deg'),
             failures=[f'{x["key"]}: {x["reason"][:160]}' for x in f[:3]])
    if not R:
        problems.append('no done shard')
    return s, problems


def parity(dir_a, dir_b):
    """Labels of two runs of one teacher on the same photos (e.g. fp32 = A, bf16 = B). Per photo, on pixels valid in both:
    d_size = |median(logd_B - logd_A)| (the size error B would have if A were the truth), d_logscale = |median of B's valid logd - median of A's|,
    px50/px90 = quantiles of |logd_B - logd_A|, iou of the valid masks, d_fov = |fov_B - fov_A| degrees."""
    da, db = read_done(dir_a, complete_only=False), read_done(dir_b, complete_only=False); rows, missing = [], 0
    for i in sorted(set(da) & set(db)):
        A = dict(iter_labels(os.path.join(dir_a, f'shard-{i:06d}.tar'))); B = dict(iter_labels(os.path.join(dir_b, f'shard-{i:06d}.tar')))
        missing += len(set(A) ^ set(B))
        for k in sorted(set(A) & set(B)):
            a, b = A[k], B[k]; va, vb = a['valid'] == 1, b['valid'] == 1; both = va & vb
            if not both.any():
                missing += 1; continue
            la, lb = a['logd'].astype(np.float64), b['logd'].astype(np.float64); x = np.abs(lb-la)[both]
            rows.append(dict(key=k, d_size=abs(float(np.median((lb-la)[both]))), d_logscale=abs(float(np.median(lb[vb])-np.median(la[va]))), px50=float(np.quantile(x, .5)),
                             px90=float(np.quantile(x, .9)), iou=float(both.sum()/(va | vb).sum()), d_fov=abs(float(b['fov_x'])-float(a['fov_x']))))
    out = dict(a=os.path.basename(os.path.normpath(dir_a)), b=os.path.basename(os.path.normpath(dir_b)), photos=len(rows), unmatched=missing)
    for m in ('d_size', 'd_logscale', 'px50', 'px90', 'iou', 'd_fov'):
        v = np.array([r[m] for r in rows]) if rows else np.zeros(0)
        out[m] = dict(median=round(float(np.median(v)), 6), max=round(float(v.max()), 6), min=round(float(v.min()), 6)) if rows else None
    out['identical'] = bool(rows) and all(r['px90'] == 0 and r['iou'] == 1 and r['d_fov'] == 0 for r in rows)
    return out


def main(argc: int, *argv: str) -> int:
    if argc >= 3 and argv[1] == 'check':
        bad = 0
        for d in argv[2:]:
            s, problems = check_dir(d); print('CHECK', 'OK' if not problems else 'FAILED', json.dumps(s), flush=True)
            for p in problems[:20]:
                print('   ', p, flush=True)
            bad += bool(problems)
        return 1 if bad else 0
    if argc == 4 and argv[1] == 'parity':
        o = parity(argv[2], argv[3]); print('PARITY', json.dumps(o), flush=True)
        if o['identical']:
            print('    the two runs gave identical labels: the precision setting may have had no effect', flush=True)
        return 0 if o['photos'] else 1
    print(__doc__.split('usage:')[1], flush=True)
    return 2


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
