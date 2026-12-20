"""Read individual members of a remote ZIP archive with HTTP range requests, under a hard byte budget.

Used by session 3 to validate dataset adapters on a handful of real files without downloading multi-GB archives.
Every request is counted (response body bytes) in a persistent counter; a request that would exceed the cap raises
before it is issued.  No credentials, no cookies, no interactive agreement: only plain public URLs.
"""
from __future__ import annotations

import io
import json
import time
import zipfile
from pathlib import Path
from typing import Dict, List

import requests


class BudgetExceeded(RuntimeError):
    pass


class Budget:
    def __init__(self, path: Path, cap_bytes: int):
        self.path, self.cap = Path(path), int(cap_bytes)
        self.state: Dict = json.loads(self.path.read_text()) if self.path.exists() else {'bytes': 0, 'requests': 0, 'urls': {}}

    def charge(self, url: str, n: int) -> None:
        if self.state['bytes'] + n > self.cap:
            raise BudgetExceeded(f'{self.state["bytes"]} + {n} > cap {self.cap}')
        self.state['bytes'] += n
        self.state['requests'] += 1
        u = self.state['urls'].setdefault(url, {'bytes': 0, 'requests': 0})
        u['bytes'] += n; u['requests'] += 1
        tmp = self.path.with_suffix('.tmp'); tmp.write_text(json.dumps(self.state, indent=1)); tmp.replace(self.path)


class RangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP range requests with a small block cache."""

    BLOCK = 1 << 16

    def __init__(self, url: str, budget: Budget, session: requests.Session = None):
        self.url, self.budget, self.s = url, budget, session or requests.Session()
        r = self.s.get(url, headers={'Range': 'bytes=0-0'}, timeout=60, stream=True)
        if r.status_code != 206:
            raise RuntimeError(f'{url}: server did not honour range requests (HTTP {r.status_code})')
        self.size = int(r.headers['Content-Range'].split('/')[-1])
        budget.charge(url, 1); r.close()
        self.pos = 0
        self._cache: Dict[int, bytes] = {}

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def _fetch(self, a: int, b: int) -> bytes:
        self.budget.charge(self.url, b - a)
        for attempt in range(4):
            try:
                r = self.s.get(self.url, headers={'Range': f'bytes={a}-{b - 1}'}, timeout=120)
                if r.status_code != 206:
                    raise RuntimeError(f'HTTP {r.status_code}')
                if len(r.content) != b - a:
                    raise RuntimeError(f'short read {len(r.content)} != {b - a}')
                return r.content
            except (requests.RequestException, RuntimeError):
                if attempt == 3:
                    raise
                time.sleep(1 + attempt)

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b''
        end = self.pos + n
        out = []
        p = self.pos
        while p < end:
            blk = p // self.BLOCK
            if blk not in self._cache:
                # large contiguous requests are fetched in one piece instead of 64 KiB steps
                span_end = min(max(end, (blk + 1) * self.BLOCK), self.size)
                a = blk * self.BLOCK
                data = self._fetch(a, span_end)
                for i in range(0, len(data), self.BLOCK):
                    self._cache[blk + i // self.BLOCK] = data[i:i + self.BLOCK]
            chunk = self._cache[blk]
            o = p - blk * self.BLOCK
            take = min(len(chunk) - o, end - p)
            out.append(chunk[o:o + take]); p += take
        self.pos = end
        if len(self._cache) > 256:
            self._cache.clear()
        return b''.join(out)

    def readinto(self, b):
        d = self.read(len(b)); b[:len(d)] = d
        return len(d)


class RemoteZip:
    def __init__(self, url: str, budget: Budget):
        self.f = RangeFile(url, budget)
        self.z = zipfile.ZipFile(self.f)
        self.url = url

    def names(self) -> List[str]:
        return self.z.namelist()

    def info(self, name: str) -> zipfile.ZipInfo:
        return self.z.getinfo(name)

    def read(self, name: str) -> bytes:
        return self.z.read(name)
