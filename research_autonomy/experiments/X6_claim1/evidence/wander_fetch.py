"""Wanderland v1, FRESH TEST: per scene the laser cloud, COLMAP cameras and 3 frames. Rule fixed before any photo was seen (except the one scene in SEEN_DO_NOT_SCORE.txt):
 frames = first, middle and last whole member of the first 30 MB of images.tar.gz. Nothing is displayed; no model is run."""
import os, sys, json, csv, tarfile, zlib; sys.path.insert(0, f'/freespace/local/{os.environ["USER"]}/datasets/_scripts')
from ex_common import *
O = B + 'fresh_test/wanderland/'; H = 'https://huggingface.co/datasets/ai4ce/wanderland/resolve/2ef8b26ff077af751bb37440b5d8fc6b27f8acbc/'; seen = open(O + 'SEEN_DO_NOT_SCORE.txt').read()
rows = [r for r in csv.DictReader(open(O + 'meta/manifest.csv')) if r['release_version'] == 'v1' and r['scene_id'] not in seen]
import hashlib  # one scene per place: captures sorted by time, a gap over 10 min starts a new place, smallest sha256 of the scene id wins
_g, _last = [], -1e18
for q in sorted((q for q in json.load(open(O + 'meta/times.json')) if 't0' in q), key=lambda q: q['t0']):
    if q['t0'] - _last > 600: _g.append([])
    _g[-1].append(q['id']); _last = max(_last, q['t1'])
_r = {r['scene_id']: r for r in rows}; _pick = [min(c, key=lambda s: hashlib.sha256(s.encode()).hexdigest()) for c in ([s for s in g if s in _r] for g in _g) if c]; rows = [_r[s] for s in _pick]
json.dump(dict(rule='gap over 600 s starts a new place; smallest sha256 of scene id', places=len(_g), picked=_pick), open(O + 'picked_places.json', 'w'), indent=0)
def one(r):
    d = f"{O}scenes/{r['scene_id']}/"; P = H + r['data_path'] + '/'; os.makedirs(d, exist_ok=True)
    if os.path.exists(d + 'done.json'): return 'have'
    for n in ('cameras.bin', 'images.bin'): b = get(f'{P}sparse/0/{n}'); open(d + n, 'wb').write(b)
    with polite(direct(P + 'images.tar.gz'), 'bytes=0-29999999') as q: raw = q.read()
    t = tarfile.open(fileobj=io.BytesIO(zlib.decompressobj(31).decompress(raw)), mode='r|'); L = []
    try:
        for m in t:
            if m.isfile():
                b = t.extractfile(m).read()
                if len(b) == m.size: L.append((os.path.basename(m.name), b))
    except (tarfile.TarError, EOFError): pass
    if len(L) < 3: return f'failed: only {len(L)} whole frames in the first 30 MB'
    for i in sorted({0, len(L) // 2, len(L) - 1}): open(d + L[i][0], 'wb').write(L[i][1])
    u = direct(P + 'raw_pcd.ply')
    with polite(u, 'bytes=0-0') as q: n = int(q.headers['Content-Range'].split('/')[1])
    if n > 2.5e9: return f'failed: cloud of {n} bytes is over the 2.5 GB limit'
    p = d + 'raw_pcd.ply.part'; have = os.path.getsize(p) if os.path.exists(p) else 0
    if have < n:
        with polite(u, f'bytes={have}-{n - 1}', timeout=120) as q, open(p, 'ab') as f: shutil.copyfileobj(q, f, 1 << 22)
    if os.path.getsize(p) != n: return f'failed: cloud {os.path.getsize(p)} of {n} bytes'
    os.replace(p, d + 'raw_pcd.ply'); json.dump(dict(scene=r['scene_id'], tier=r['quality_tier'], frames=[L[i][0] for i in sorted({0, len(L) // 2, len(L) - 1})], cloud_bytes=n), open(d + 'done.json', 'w')); return dict(frames=len(L), cloud_mb=round(n / 1e6))
if __name__ == '__main__': print(len(_g), 'places,', len(rows), 'with a v1 scene', flush=True); k = sys.argv[1]; run(rows if k == 'all' else rows[:int(k)], one, O + 'scenes', 230e9, int(sys.argv[2]))
