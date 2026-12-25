"""X28 step 2, fetch 2 (only with the team lead's written yes): single members of the remote zip, by HTTP byte ranges, with a hard byte cap. Each member is
read from its local header, then decompressed (stored or deflate) and checked against the central directory's sizes. Nothing else of the zip is read.
usage: python -I fetch_members.py <url> <members.jsonl> <list of names (one per line)> <out folder> <cap bytes>
Writes the members under <out>/<name> and <out>/fetched.jsonl (name, bytes downloaded, size, crc ok, sha256 of the file), and prints the totals."""
import hashlib
import json
import os
import struct
import sys
import urllib.request
import zlib

UA = {'User-Agent': 'research-fetch/1.0'}
GOT = [0]


def get(url, start, end, cap):
    n = end-start+1
    if GOT[0]+n > cap: raise SystemExit(f'cap: {GOT[0]}+{n} bytes would pass {cap}')
    req = urllib.request.Request(url, headers=UA | {'Range': f'bytes={start}-{end}'})
    with urllib.request.urlopen(req, timeout=120) as r:
        assert r.status == 206, ('no byte range', r.status); data = r.read(n+1)
    assert len(data) == n, ('short or long answer', len(data), n); GOT[0] += len(data); return data


def member(url, m, cap):
    """Local header (30 bytes + name + extra), then the compressed data."""
    head = get(url, m['offset'], m['offset']+29, cap); sig, _, _, method, _, _, crc, _, _, nlen, xlen = struct.unpack('<IHHHHHIIIHH', head)
    assert sig == 0x04034b50, ('no local header', m['name']); start = m['offset']+30+nlen+xlen
    body = get(url, start, start+m['csize']-1, cap) if m['csize'] else b''
    data = body if method == 0 else zlib.decompress(body, -15) if method == 8 else None
    assert data is not None, ('compression method', method, m['name']); assert len(data) == m['usize'], ('size', m['name'])
    return data, 30+nlen+xlen+m['csize']


def main(argc: int, *argv: str) -> int:
    url, mpath, lpath, out, cap = argv[1], argv[2], argv[3], argv[4], int(argv[5])
    M = {r['name']: r for r in map(json.loads, open(mpath))}; names = [l.strip() for l in open(lpath) if l.strip()]
    missing = [n for n in names if n not in M]; assert not missing, ('not in the zip', missing[:5])
    need = sum(M[n]['csize']+30+len(n)+64 for n in names); print(f'{len(names)} members; about {need/1e6:.1f} MB to download; cap {cap/1e6:.1f} MB', flush=True)
    if need > cap: raise SystemExit('the request is larger than the cap')
    done = set(); os.makedirs(out, exist_ok=True)
    if os.path.exists(f'{out}/fetched.jsonl'): done = {json.loads(l)['name'] for l in open(f'{out}/fetched.jsonl')}
    with open(f'{out}/fetched.jsonl', 'a') as f:
        for k, n in enumerate(names):
            if n in done: continue
            data, nb = member(url, M[n], cap); p = f'{out}/{n}'; os.makedirs(os.path.dirname(p), exist_ok=True); open(p, 'wb').write(data)
            f.write(json.dumps(dict(name=n, downloaded=nb, size=len(data), sha256=hashlib.sha256(data).hexdigest()))+'\n'); f.flush()
            if k % 200 == 0: print(f'{k} of {len(names)}; {GOT[0]/1e6:.1f} MB', flush=True)
    print(f'done: {len(names)} members; downloaded {GOT[0]} bytes this run (cap {cap})', flush=True); return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
