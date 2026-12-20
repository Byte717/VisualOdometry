"""Resumable, budgeted, integrity-checked HTTP access for the data-preparation tool (public, login-free URLs only).

* `Store` keeps one JSON-lines provenance record per fetched object (url, member, bytes, sha256, time) and enforces a byte cap
  that persists across processes (so a re-run cannot silently exceed the allowance).
* `get_file` downloads to `<dest>.part` and resumes with `Range` after an interruption; the final rename is atomic; size is checked
  against Content-Length / Content-Range; an optional md5/sha256 is verified.
* `get_range` / `RemoteZipMembers` read byte ranges or single zip members without downloading whole archives.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import requests

UA = {'User-Agent': 'research_reset-prep/1.0 (+local research use)', 'Accept-Encoding': 'identity'}   # identity: Content-Length must be the byte count we store


class BudgetExceeded(RuntimeError):
    pass


class Store:
    """Persistent byte budget + provenance ledger for one preparation root."""

    def __init__(self, root: Path, cap_bytes: int, shard: str = ''):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.cap = int(cap_bytes)
        self.state_path = self.root / f'download_state{shard}.json'          # one file per shard process: no write races
        self.prov_path = self.root / 'provenance.jsonl'
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {'bytes': 0, 'requests': 0}
        self.session = requests.Session()
        self.session.headers.update(UA)

    def charge(self, n: int) -> None:
        if self.state['bytes'] + n > self.cap:
            raise BudgetExceeded(f'download cap {self.cap} B would be exceeded ({self.state["bytes"]} + {n})')
        self.state['bytes'] += n
        self.state['requests'] += 1
        tmp = self.state_path.with_suffix('.tmp')
        tmp.write_text(json.dumps(self.state))
        tmp.replace(self.state_path)

    def record(self, **kw) -> None:
        kw['t'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        with open(self.prov_path, 'a') as f:
            f.write(json.dumps(kw) + '\n')

    # ------------------------------------------------------------------ primitives
    def _get(self, url: str, headers: Optional[Dict] = None, stream: bool = False, tries: int = 4):
        last = None
        for i in range(tries):
            try:
                r = self.session.get(url, headers=headers or {}, timeout=(15, 90), stream=stream)
                if r.status_code in (200, 206):
                    return r
                if r.status_code in (403, 404):
                    raise FileNotFoundError(f'{url}: HTTP {r.status_code}')
                last = f'HTTP {r.status_code}'
            except (requests.RequestException, OSError) as e:
                last = repr(e)
            time.sleep(1.5 * (i + 1))
        raise IOError(f'{url}: {last}')

    def size_of(self, url: str) -> int:
        r = self._get(url, {'Range': 'bytes=0-0'}, stream=True)
        n = int(r.headers['Content-Range'].split('/')[-1]) if 'Content-Range' in r.headers else int(r.headers.get('Content-Length', -1))
        r.close()
        self.charge(1)
        return n

    def get_range(self, url: str, start: int, end: int) -> bytes:
        """Bytes [start, end) of url."""
        self.charge(end - start)
        r = self._get(url, {'Range': f'bytes={start}-{end - 1}'})
        if r.status_code != 206 and not (start == 0 and r.status_code == 200):
            raise IOError(f'{url}: server ignored Range')
        data = r.content if r.status_code == 206 else r.content[start:end]
        if len(data) != end - start:
            raise IOError(f'{url}: short read {len(data)} != {end - start}')
        return data

    def get_file(self, url: str, dest: Path, expect_size: Optional[int] = None, md5: Optional[str] = None, sha256: Optional[str] = None,
                 note: str = '') -> Path:
        """Resumable full-file download (atomic rename).  Returns dest (skips if a complete, verified file exists)."""
        dest = Path(dest)
        if dest.exists() and (expect_size is None or dest.stat().st_size == expect_size):
            return dest
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + '.part')
        have = part.stat().st_size if part.exists() else 0
        total = expect_size if expect_size is not None else self.size_of(url)
        if have > total:
            part.unlink(); have = 0
        if have < total:
            self.charge(total - have)
            r = self._get(url, {'Range': f'bytes={have}-'} if have else {}, stream=True)
            if have and r.status_code != 206:
                have = 0; part.unlink()
            with open(part, 'ab' if have else 'wb') as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        if part.stat().st_size != total:
            raise IOError(f'{url}: size {part.stat().st_size} != {total}')
        h = hashlib.sha256(); m = hashlib.md5()
        with open(part, 'rb') as f:
            for blk in iter(lambda: f.read(1 << 22), b''):
                h.update(blk); m.update(blk)
        if md5 and m.hexdigest() != md5:
            part.unlink(); raise IOError(f'{url}: md5 mismatch (corrupted download removed)')
        if sha256 and h.hexdigest() != sha256:
            part.unlink(); raise IOError(f'{url}: sha256 mismatch (corrupted download removed)')
        part.replace(dest)
        self.record(url=url, dest=str(dest.relative_to(self.root)) if str(dest).startswith(str(self.root)) else str(dest), bytes=total, sha256=h.hexdigest(), md5=m.hexdigest(), note=note)
        return dest

    def get_bytes(self, url: str, note: str = '') -> bytes:
        r = self._get(url)
        self.charge(len(r.content))
        self.record(url=url, bytes=len(r.content), sha256=hashlib.sha256(r.content).hexdigest(), note=note)
        return r.content


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 22), b''):
            h.update(blk)
    return h.hexdigest()


class RangeFile:
    """Seekable read-only file over `Store.get_range` with a block cache (for zipfile)."""

    BLOCK = 1 << 17

    def __init__(self, store: Store, url: str):
        self.store, self.url = store, url
        self.size = store.size_of(url)
        self.pos = 0
        self._cache: Dict[int, bytes] = {}

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b''
        end, out, p = self.pos + n, [], self.pos
        while p < end:
            blk = p // self.BLOCK
            if blk not in self._cache:
                # Never cache a truncated interior block. A later zip member can
                # start in its missing tail, giving a zero-length read forever.
                span_end = min(((end + self.BLOCK - 1) // self.BLOCK) * self.BLOCK, self.size)
                data = self.store.get_range(self.url, blk * self.BLOCK, span_end)
                for i in range(0, len(data), self.BLOCK):
                    self._cache[blk + i // self.BLOCK] = data[i:i + self.BLOCK]
            chunk = self._cache[blk]; o = p - blk * self.BLOCK; take = min(len(chunk) - o, end - p)
            out.append(chunk[o:o + take]); p += take
        self.pos = end
        if len(self._cache) > 512:
            self._cache.clear()
        return b''.join(out)


class RemoteZip:
    def __init__(self, store: Store, url: str):
        import zipfile
        self.url, self.store = url, store
        self.f = RangeFile(store, url)
        self.z = zipfile.ZipFile(self.f)

    def names(self) -> List[str]:
        return self.z.namelist()

    def read(self, name: str) -> bytes:
        data = self.z.read(name)
        self.store.record(url=self.url, member=name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        return data


def deterministic_pick(items: Iterable, key, n: int, salt: str) -> list:
    """n items by SHA-256 order (independent of input order); reproducible sample selection."""
    return sorted(items, key=lambda x: hashlib.sha256(f'{salt}:{key(x)}'.encode()).hexdigest())[:n]


def prefix_file(store: Store, url: str, dest: Path, nbytes: int) -> Path:
    """Local copy of the first `nbytes` bytes of `url`, extended in place (resumable; never refetches bytes already present)."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    have = dest.stat().st_size if dest.exists() else 0
    if have < nbytes:
        data = store.get_range(url, have, nbytes)
        with open(dest, 'ab') as f:
            f.write(data)
    return dest


def tar_index(path: Path) -> Dict[str, tuple]:
    """{member name: (data_offset, size)} for every COMPLETE regular member in a (possibly truncated) tar file (ustar / GNU long names)."""
    out, size = {}, Path(path).stat().st_size
    with open(path, 'rb') as f:
        off, longname = 0, None
        while off + 512 <= size:
            f.seek(off)
            h = f.read(512)
            if h == b'\0' * 512:
                break
            name = h[:100].split(b'\0')[0].decode('utf8', 'replace')
            prefix = h[345:500].split(b'\0')[0].decode('utf8', 'replace')
            if prefix:
                name = prefix + '/' + name
            n = int(h[124:136].split(b'\0')[0].strip() or b'0', 8)
            typ = h[156:157]
            data_off = off + 512
            nxt = data_off + ((n + 511) // 512) * 512
            if typ == b'L':
                f.seek(data_off)
                longname = f.read(n).split(b'\0')[0].decode('utf8', 'replace')
            elif typ in (b'0', b'\0'):
                if data_off + n <= size:
                    out[longname or name] = (data_off, n)
                longname = None
            off = nxt
    return out


def tar_read(path: Path, entry: tuple) -> bytes:
    with open(path, 'rb') as f:
        f.seek(entry[0])
        return f.read(entry[1])
