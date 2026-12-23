import sys, os, io, json, time, shutil, subprocess, importlib.util as iu, urllib.request
U = os.environ['USER']; B = f'/freespace/local/{U}/'; sys.path.append(B + 'datasets/_pylibs')
import urllib.error
import numpy as np, cv2
cv2.setNumThreads(1)
def mod(n):
    s = iu.spec_from_file_location(n, B + f'datasets/_scripts/{n}.py'); m = iu.module_from_spec(s); a = sys.argv; sys.argv = [n]
    try: s.loader.exec_module(m)
    except IndexError: pass
    sys.argv = a; return m
Z, G = mod('rzip'), mod('geom')
import threading, re as _re
_G = dict(until=0.0, last=0.0); _L = threading.Lock(); _D = {}
def polite(u, rng=None, timeout=60, tries=7):
    '''One request. At most 6 a second to the file host; on 429 every worker waits until the host's window resets.'''
    for t in range(tries):
        with _L:
            w = max(_G['until'] - time.time(), _G['last'] + .17 - time.time() if 'huggingface.co' in u else 0, 0); _G['last'] = time.time() + w
        if w: time.sleep(w)
        try: return urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'curl/8', **({'Range': rng} if rng else {})}), timeout=timeout)
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404) or t == tries - 1: raise
            if e.code == 429: m = _re.search(r't=(\d+)', e.headers.get('ratelimit') or ''); _G['until'] = time.time() + min(int(m.group(1)) if m else int(e.headers.get('Retry-After') or 300), 600) + 3
            else: time.sleep(3 * 2 ** t)
        except Exception:
            if t == tries - 1: raise
            time.sleep(3 * 2 ** t)
def direct(u):
    '''The storage link behind a file page; reused for 40 minutes so that range reads do not repeat the lookup.'''
    if u in _D and time.time() - _D[u][1] < 2400: return _D[u][0]
    with polite(u, 'bytes=0-0') as r: _D[u] = (r.geturl(), time.time())
    return _D[u][0]
def probe(u, entries, video=False):
    p = subprocess.run(['ffprobe', '-v', 'error', *(['-select_streams', 'v:0'] if video else []), '-show_entries', entries, '-of', 'json', direct(u)], capture_output=True, timeout=90); return json.loads(p.stdout)
def get(u, tries=5):
    with polite(u) as r: return r.read()
def _get_old(u, tries=5):
    for t in range(tries):
        try: return urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'curl/8'}), timeout=60).read()
        except Exception as e:
            if t == tries - 1 or getattr(e, 'code', 0) in (401, 403, 404): raise
            time.sleep(3 * 2 ** t)
def h5(u, block=1 << 18):
    import hdf5plugin, h5py
    r = Z.R(direct(u), block); return h5py.File(io.BufferedReader(r, 1 << 16), 'r'), r
def frame(u, sec, w, h, fmt, n=1):
    bpp = {'gray16le': 2, 'bgr24': 3}[fmt]
    for t in range(4):
        try:
            p = subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-threads', '1', '-ss', f'{max(sec, 0):.5f}', '-i', direct(u), '-frames:v', str(n), '-f', 'rawvideo', '-pix_fmt', fmt, '-'], capture_output=True, timeout=120)
            if len(p.stdout) == w * h * bpp * n: return np.frombuffer(p.stdout, '<u2' if bpp == 2 else 'u1').reshape((h, w) if bpp == 2 else (h, w, 3))
        except subprocess.TimeoutExpired: pass
        time.sleep(3 * 2 ** t)
    return None
def room(d, floor=.30):
    u = shutil.disk_usage(d); return u.free > floor * u.total
def _sz(p):
    try: return os.lstat(p).st_size
    except FileNotFoundError: return 0   # a .part file renamed while we walk
def size(d): return sum(_sz(os.path.join(a, f)) for a, _, fs in os.walk(d) for f in fs)
def save(d, k, rgb, depth_u16, K, **m):
    os.makedirs(d, exist_ok=True); cv2.imwrite(f'{d}/{k}.jpg', rgb, [cv2.IMWRITE_JPEG_QUALITY, 95]); cv2.imwrite(f'{d}/{k}.png', depth_u16)
    json.dump(dict(K=np.asarray(K).tolist(), **m), open(f'{d}/{k}.json.tmp', 'w')); os.replace(f'{d}/{k}.json.tmp', f'{d}/{k}.json')
def run(todo, one, out, limit, workers):
    from concurrent.futures import ThreadPoolExecutor
    os.makedirs(out, exist_ok=True); log = open(out + '/_log.jsonl', 'a', buffering=1); st = {'n': 0, 'stop': None}
    def w(x):
        if st['stop']: return
        t = time.time()
        try: r = one(x)
        except Exception as e: r = 'failed: ' + repr(e)[:200]
        st['n'] += 1; log.write(json.dumps(dict(item=str(x)[:120], result=r, s=round(time.time() - t, 1), t=time.strftime('%F %T'))) + '\n')
        if st['n'] % 10 == 0 and (size(out) > limit or not room(out)): st['stop'] = 'limit'
    with ThreadPoolExecutor(workers) as ex: list(ex.map(w, todo))
    log.write(json.dumps(dict(item='END', result=st['stop'] or 'done', bytes=size(out), t=time.strftime('%F %T'))) + '\n')
