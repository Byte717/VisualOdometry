"""Read selected members of a remote ZIP with HTTP Range requests (no full archive download), counting every byte fetched.

`RangeFile` is a seekable read-only file object over a URL; `zipfile.ZipFile(RangeFile(url))` then reads the central directory
and individual members. Fetched bytes are accumulated in `RangeFile.bytes_fetched` for the download ledger.
"""
from __future__ import annotations

import io
import urllib.request


class RangeFile(io.RawIOBase):
    def __init__(self, url, block=131072, max_cache=64, size=None):
        self.url, self.block, self.pos = url, block, 0
        self.cache, self.order, self.max_cache = {}, [], max_cache
        self.bytes_fetched, self.requests = 0, 0
        if size is None:
            req = urllib.request.Request(url, method='HEAD')
            with urllib.request.urlopen(req, timeout=60) as r:
                size = int(r.headers['Content-Length'])
        self.size = size

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        self.pos = {io.SEEK_SET: offset, io.SEEK_CUR: self.pos + offset, io.SEEK_END: self.size + offset}[whence]
        return self.pos

    def _fetch(self, start, end):
        req = urllib.request.Request(self.url, headers={'Range': f'bytes={start}-{end - 1}'})
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
        self.bytes_fetched += len(data)
        self.requests += 1
        return data

    def _block(self, i):
        if i not in self.cache:
            start = i * self.block
            self.cache[i] = self._fetch(start, min(start + self.block, self.size))
            self.order.append(i)
            if len(self.order) > self.max_cache:
                self.cache.pop(self.order.pop(0), None)
        return self.cache[i]

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b''
        if n >= 4 * self.block:                         # large read: one exact request, bypass the block cache
            data = self._fetch(self.pos, self.pos + n)
            self.pos += n
            return data
        out = []
        end = self.pos + n
        while self.pos < end:
            i = self.pos // self.block
            b = self._block(i)
            off = self.pos - i * self.block
            take = min(len(b) - off, end - self.pos)
            out.append(b[off:off + take])
            self.pos += take
        return b''.join(out)

    def readinto(self, buf):
        data = self.read(len(buf))
        buf[:len(data)] = data
        return len(data)
