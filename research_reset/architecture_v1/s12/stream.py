"""Bounded transport for the existing selective ZIP reader."""

import hashlib
import re
from pathlib import Path

from research_reset.prep.net import BudgetExceeded, RemoteZip, Store, sha256_file

MAX_BODY = 16_000_000
TRANSFER_LIMIT = 4_800_000_000
CAMPAIGN_ROOT = Path(__file__).resolve().parents[3] / 'DepthModelMax_Research' / '.scratch' / 'research_reset_s12'
CONTENT_RANGE = re.compile(r'bytes (\d+)-(\d+)/(\d+)')


class SelectiveStore(Store):
    """Single-worker cumulative budget. Charge each declared body before reading it."""

    def __init__(self, root, cap_bytes):
        import json

        super().__init__(root, cap_bytes)
        if self.root.resolve().parent == CAMPAIGN_ROOT.resolve():
            other = sum(json.loads(p.read_text())['bytes'] for p in CAMPAIGN_ROOT.glob('*/download_state.json')
                        if p.resolve() != self.state_path.resolve())
            self.cap = min(self.cap, TRANSFER_LIMIT - other)
            if self.state['bytes'] > self.cap:
                raise BudgetExceeded('Session 12 already exceeds its cumulative transfer allowance')

    def _read(self, url, span=None):
        headers = {} if span is None else {'Range': f'bytes={span[0]}-{span[1] - 1}'}
        with self.session.get(url, headers=headers, stream=True, timeout=(12, 25)) as response:
            if span is not None:
                match = CONTENT_RANGE.fullmatch(response.headers.get('Content-Range', ''))
                if response.status_code != 206 or not match:
                    raise OSError(f'Range unsupported (HTTP {response.status_code}): {url}')
                lo, hi, total = map(int, match.groups())
                if (lo, hi + 1) != span or hi >= total:
                    raise OSError(f'Wrong returned range: {url}')
                size = hi + 1 - lo
            else:
                if response.status_code != 200:
                    raise OSError(f'Full object unavailable (HTTP {response.status_code}): {url}')
                size = int(response.headers.get('Content-Length', -1))
                total = size
            content_length = int(response.headers.get('Content-Length', size))
            if content_length != size or size < 0 or size > MAX_BODY:
                raise BudgetExceeded(f'Unbounded or oversized member body for {url}: {content_length}, {size}')
            if response.headers.get('Content-Encoding', 'identity').lower() != 'identity':
                raise OSError(f'Unexpected response encoding: {url}')
            self.charge(size)
            self.record(url=url, start=span[0] if span else None, charged_bytes=size, object_bytes=total)
            body = response.raw.read(size)
            if len(body) != size:
                raise OSError(f'Short body for {url}: {len(body)} of {size}')
        return body, total

    def size_of(self, url):
        return self._read(url, (0, 1))[1]

    def get_range(self, url, start, end):
        if not 0 <= start < end or end - start > MAX_BODY:
            raise ValueError(f'Invalid byte range [{start}, {end})')
        return self._read(url, (start, end))[0]

    def get_bytes(self, url, note=''):
        return self._read(url)[0]

    def get_file(self, url, dest, expect_size=None, md5=None, sha256=None, note=''):
        dest = Path(dest)
        if not dest.exists():
            body = self.get_bytes(url, note)
            if expect_size is not None and len(body) != expect_size:
                raise ValueError(f'Unexpected length: {url}')
            if ((md5 is not None and hashlib.md5(body).hexdigest() != md5)
                    or (sha256 is not None and hashlib.sha256(body).hexdigest() != sha256)):
                raise ValueError(f'Unexpected digest: {url}')
            dest.parent.mkdir(parents=True, exist_ok=True)
            temp = dest.with_name(dest.name + '.part')
            temp.write_bytes(body)
            temp.replace(dest)
            self.record(url=url, dest=str(dest), bytes=len(body), sha256=hashlib.sha256(body).hexdigest())
        if expect_size is not None and dest.stat().st_size != expect_size:
            raise ValueError(f'Cached object length differs: {dest}')
        if sha256 is not None and sha256_file(dest) != sha256:
            raise ValueError(f'Cached object digest differs: {dest}')
        if md5 is not None:
            with dest.open('rb') as handle:
                digest = hashlib.md5()
                for block in iter(lambda: handle.read(1 << 20), b''):
                    digest.update(block)
            if digest.hexdigest() != md5:
                raise ValueError(f'Cached object digest differs: {dest}')
        return dest


def read_member(archive: RemoteZip, name: str, limit=16_000_000):
    member = archive.z.getinfo(name)
    if member.is_dir() or member.file_size > limit or member.compress_size > limit:
        raise ValueError(f'Member outside per-file bounds: {name}')
    return archive.read(name)


def copy_member(archive: RemoteZip, name: str, dest: Path, limit: int):
    """Extract one explicitly chosen ZIP member in bounded chunks with CRC verification."""
    member = archive.z.getinfo(name)
    if member.is_dir() or not 0 < member.file_size <= limit or member.compress_size > limit:
        raise ValueError(f'Member outside per-file bounds: {name}')
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + '.part')
    digest = hashlib.sha256()
    with archive.z.open(member) as source, part.open('wb') as output:
        for block in iter(lambda: source.read(4 << 20), b''):
            output.write(block)
            digest.update(block)
        if output.tell() != member.file_size:
            raise OSError(f'Unexpected extracted length for {name}')
    part.replace(dest)
    archive.store.record(url=archive.url, member=name, dest=str(dest), bytes=member.file_size,
                         sha256=digest.hexdigest())
    return digest.hexdigest()
