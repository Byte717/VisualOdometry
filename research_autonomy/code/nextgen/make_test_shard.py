"""Packs N existing RGB photos from a directory tree into one image shard of SHARD_FORMAT.md (images v1.1), for smoke tests of label.py. CPU only.

usage: python make_test_shard.py <photo dir> <out root> [--n 40] [--shard 0] [--glob PATTERN] [--force]
  Photos: *.jpg, *.jpeg, *.png anywhere under <photo dir> (relative path matching --glob, default '*'), sorted by relative path; N picked evenly over that list
  (the first usable file at or after position floor(i*len/N); if too few, the first unused ones from the start), stored in path order. Only 8-bit colour files
  are used (modes RGB, RGBA, P, CMYK, YCbCr); grey or 16-bit files (depth maps, masks) are passed over and counted. Same tree and options, same shard bytes.
  Stored as the contract says: upright pixels (EXIF orientation applied), long side <= 1024 kept as is, else resized (area) to 1024; never cropped.
  A JPEG already upright and small enough is copied byte for byte; anything else is re-encoded as JPEG quality 95.
  Meta: source 'smoke', licence 'internal', url = path relative to <photo dir>, exif null, fov_x_exif null, phash (DCT hash, as imagehash.phash), split 'train'.
Writes <out root>/images/shard-%06d.tar, <out root>/manifests/images.jsonl and images.sha256. Keep <out root> apart from $NG: these are not acquisition photos.
"""
import argparse
import fnmatch
import io
import json
import os
import sys

import numpy as np
from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import shards  # noqa: E402

LONG = 1024
EXT = ('.jpg', '.jpeg', '.png')
COLOUR = ('RGB', 'RGBA', 'P', 'CMYK', 'YCbCr')


def phash(im):
    """64-bit perceptual hash as 16 hex digits: grey 32x32 (Lanczos), 2-D DCT-II, the 8x8 lowest frequencies above their median (imagehash.phash)."""
    g = np.asarray(im.convert('L').resize((32, 32), Image.LANCZOS), np.float64); n = np.arange(32)
    C = 2*np.cos(np.pi*n[:, None]*(2*n[None, :]+1)/64); low = (C @ g @ C.T)[:8, :8]
    return f'{int("".join("1" if b else "0" for b in (low > np.median(low)).ravel()), 2):016x}'


def store(path):
    """-> (JPEG bytes, w0, h0, w, h, image) as the contract stores a photo, or None if the file is not an 8-bit colour picture"""
    with Image.open(path) as im:
        if im.mode not in COLOUR:
            return None
        raw = im.format == 'JPEG' and im.mode == 'RGB' and im.getexif().get(0x0112, 1) == 1
        im = ImageOps.exif_transpose(im).convert('RGB'); w0, h0 = im.size; k = LONG/max(w0, h0)
        if k < 1:
            im = im.resize((max(1, int(w0*k+.5)), max(1, int(h0*k+.5))), Image.BOX); raw = False
        if raw:
            with open(path, 'rb') as f:
                data = f.read()
        else:
            b = io.BytesIO(); im.save(b, 'JPEG', quality=95); data = b.getvalue()
        return data, w0, h0, im.size[0], im.size[1], im


def main(argc: int, *argv: str) -> int:
    p = argparse.ArgumentParser(prog='make_test_shard.py'); p.add_argument('src'); p.add_argument('root'); p.add_argument('--n', type=int, default=40)
    p.add_argument('--shard', type=int, default=0); p.add_argument('--glob', default='*'); p.add_argument('--force', action='store_true'); a = p.parse_args(list(argv[1:]))
    out = shards.image_shard(a.root, a.shard)
    if os.path.exists(out) and not a.force:
        print(f'{os.path.relpath(out, a.root)} exists; --force to write it again', flush=True); return 2
    files = sorted(os.path.relpath(os.path.join(d, f), a.src) for d, _, fs in os.walk(a.src) for f in fs if f.lower().endswith(EXT))
    files = [f for f in files if fnmatch.fnmatch(f, a.glob)]
    if len(files) < a.n:
        print(f'only {len(files)} photo files under the directory (glob {a.glob!r}); {a.n} wanted', flush=True); return 2
    got, seen, passed = {}, set(), 0

    def take(j):
        nonlocal passed
        seen.add(j)
        try:
            s = store(os.path.join(a.src, files[j]))
        except OSError as e:
            print(f'unreadable, passed over: {files[j]}: {e}', flush=True); s = None
        if s is None:
            passed += 1
        else:
            got[j] = s
        return s is not None
    for i in range(a.n):              # evenly spread: the first usable file at or after floor(i*len/N) ...
        j = i*len(files)//a.n
        while j < len(files) and (j in seen or not take(j)):
            j += 1
    for j in range(len(files)):       # ... then, if files were passed over, the first unused ones from the start
        if len(got) >= a.n:
            break
        if j not in seen:
            take(j)
    if len(got) < a.n:
        print(f'only {len(got)} usable colour photos found ({passed} passed over); {a.n} wanted', flush=True); return 2
    photos = []
    for i, j in enumerate(sorted(got)[:a.n]):
        data, w0, h0, w, h, im = got[j]; key = f'smoke_{a.shard:06d}_{i:03d}'
        photos.append((key, dict(key=key, source='smoke', licence='internal', url=files[j], w0=w0, h0=h0, w=w, h=h, exif=None, fov_x_exif=None, phash=phash(im), split='train'), data))
    shards.write_image_shard(out, photos); os.makedirs(os.path.join(a.root, 'manifests'), exist_ok=True); sha = shards.sha256_file(out)
    with open(os.path.join(a.root, 'manifests', 'images.jsonl'), 'w') as f:
        f.writelines(json.dumps(m | dict(shard=a.shard), sort_keys=True)+'\n' for _, m, _ in photos)
    with open(os.path.join(a.root, 'manifests', 'images.sha256'), 'w') as f:
        f.write(f'{sha}  images/shard-{a.shard:06d}.tar\n')
    sizes = sorted({(m['w'], m['h']) for _, m, _ in photos})
    print(f'wrote images/shard-{a.shard:06d}.tar: {len(photos)} photos of {len(files)} files ({passed} grey/16-bit/unreadable passed over), stored sizes {sizes[:6]}'
          f'{"..." if len(sizes) > 6 else ""}, {os.path.getsize(out)/1e6:.1f} MB, sha256 {sha}', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
