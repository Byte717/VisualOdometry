"""X28 step 2, fetch 1 (only with the team lead's written yes): the central directory of a remote zip, by HTTP byte ranges, with a hard byte cap.
It downloads the last 64 KB (end-of-central-directory record, zip64 locator and record) and then the central directory itself; nothing else.
usage: python -I fetch_zip_index.py <url> <out folder> <cap bytes>
Writes <out>/tail.bin, <out>/central_directory.bin, <out>/members.jsonl (name, compressed and uncompressed size, method, local-header offset) and prints sha256 and bytes."""
import hashlib
import json
import os
import struct
import sys
import urllib.request

UA = {'User-Agent': 'research-fetch/1.0'}
GOT = [0]


def get(url, start, end, cap):
    """Bytes start..end (inclusive), refusing to pass the cap; the server must answer 206 with exactly that range."""
    n = end-start+1
    if GOT[0]+n > cap: raise SystemExit(f'cap: {GOT[0]}+{n} bytes would pass {cap}')
    req = urllib.request.Request(url, headers=UA | {'Range': f'bytes={start}-{end}'})
    with urllib.request.urlopen(req, timeout=120) as r:
        assert r.status == 206, ('no byte range', r.status); data = r.read(n+1)
    assert len(data) == n, ('short or long answer', len(data), n); GOT[0] += len(data); return data


def size_of(url):
    req = urllib.request.Request(url, method='HEAD', headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r: return int(r.headers['Content-Length']), r.headers.get('Accept-Ranges'), r.headers.get('Last-Modified')


def main(argc: int, *argv: str) -> int:
    url, out, cap = argv[1], argv[2], int(argv[3]); os.makedirs(out, exist_ok=True)
    total, ranges, mod = size_of(url); print(f'size {total} bytes; Accept-Ranges {ranges}; Last-Modified {mod}', flush=True)
    t0 = max(0, total-65_557); tail = get(url, t0, total-1, cap); open(f'{out}/tail.bin', 'wb').write(tail)
    i = tail.rfind(b'PK\x05\x06'); assert i >= 0, 'no end-of-central-directory record'
    _, _, _, _, n_entries, cd_size, cd_off, _ = struct.unpack('<IHHHHIIH', tail[i:i+22])
    j = tail.rfind(b'PK\x06\x07', 0, i)
    if j >= 0:                                                                                       # zip64: the locator points to the zip64 record
        _, _, z64_off, _ = struct.unpack('<IIQI', tail[j:j+20]); k = z64_off-t0; assert 0 <= k < len(tail), 'zip64 record outside the tail'
        rec = struct.unpack('<IQHHIIQQQQ', tail[k:k+56]); assert rec[0] == 0x06064b50; n_entries, cd_size, cd_off = rec[7], rec[8], rec[9]
    print(f'central directory: {n_entries} entries, {cd_size} bytes at offset {cd_off}', flush=True)
    cd = tail[cd_off-t0:cd_off-t0+cd_size] if cd_off >= t0 else get(url, cd_off, cd_off+cd_size-1, cap); open(f'{out}/central_directory.bin', 'wb').write(cd)
    p, rows = 0, []
    while p < len(cd):
        assert cd[p:p+4] == b'PK\x01\x02', ('bad entry', p)
        (_, _, _, _, method, _, _, _, csize, usize, nlen, xlen, clen, _, _, _, lho) = struct.unpack('<IHHHHHHIIIHHHHHII', cd[p:p+46])
        name = cd[p+46:p+46+nlen].decode('utf-8', 'replace'); extra = cd[p+46+nlen:p+46+nlen+xlen]; q = 0
        while q+4 <= len(extra):                                                                     # zip64 extra field
            hid, hl = struct.unpack('<HH', extra[q:q+4]); body = extra[q+4:q+4+hl]
            if hid == 1:
                vals = list(struct.unpack('<'+'Q'*(hl//8), body[:8*(hl//8)])); vi = 0
                if usize == 0xFFFFFFFF: usize = vals[vi]; vi += 1
                if csize == 0xFFFFFFFF: csize = vals[vi]; vi += 1
                if lho == 0xFFFFFFFF: lho = vals[vi]; vi += 1
            q += 4+hl
        rows.append(dict(name=name, csize=csize, usize=usize, method=method, offset=lho)); p += 46+nlen+xlen+clen
    with open(f'{out}/members.jsonl', 'w') as f: f.write(''.join(json.dumps(r)+'\n' for r in rows))
    for fn in ('tail.bin', 'central_directory.bin', 'members.jsonl'): print('sha256', hashlib.sha256(open(f'{out}/{fn}', 'rb').read()).hexdigest(), fn, os.path.getsize(f'{out}/{fn}'), flush=True)
    print(f'{len(rows)} members; downloaded {GOT[0]} bytes in all (cap {cap})', flush=True); return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
