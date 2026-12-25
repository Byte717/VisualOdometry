"""VO-Depth (VOD) build: scratch paths, byte caps, the single download ledger, bounded downloads and run records.

Import this module before research_reset.models.moge_adapter: it points HF_HOME and TORCH_HOME inside the campaign
scratch root, sets HF_HUB_OFFLINE, and sets RR_CKPT_VITL / RR_CKPT_VITB defaults (`default_checkpoint`: the scratch
copy if present, else a size-matched read-only reuse copy, else the scratch path; an explicit environment value wins).  Entry points call `setup()` once: it creates the folders and points TMPDIR (and
Python's tempfile) at scratch/cache/tmp.

Caps (owner approval "Approve Mac phases", 2026-12-24, REASONED_IDEAS.md l.4109 and l.4150; AGENTS.md section 4):
  DOWNLOAD_CAP 5,400,000,000 B  every HTTP response body of this build; charged to downloads.jsonl BEFORE the body is
                                read (Content-Length, or a bounded estimate when the server sends none: S7 pattern)
  DISK_CAP    25,000,000,000 B  regular files under the campaign scratch root; symlinks are never followed or counted
  MIN_FREE    20,000,000,000 B  free space kept on the volume (S7)
  OVERSIZE    1.15              an item more than 15% over its estimate is aborted (R15 P0.3, l.4251)
Ledger lines (JSON): {"t", "bytes", "kind", "family", ...}.  Budget.used() sums "bytes"; completion and reuse notes
carry bytes = 0.  The campaign-level ledger (campaigns/v5_macos_20261216/download_ledger.json) is not written here:
`python -m research_reset.vodepth.assets usage` prints the totals to copy into it.

Weights (no file is downloaded unless asked; existing verified copies are reused read-only):
  moge2_vitl     1,323,815,904 B, sha256 280741fd... (s7/assets.py VITL; depthModelMax/v5/models.py)
                 URL: HF Ruicheng/moge-2-vitl-normal at the pinned revision b135031b (VOD-PREREG section 3 table);
                 mirror microsoft/moge-2-vitl-normal main, tried only if the pinned URL answers HTTP 4xx (no body)
  moge2_vitb       419,110,160 B, sha256 16b8110e... (depthModelMax/v4/registry.py:92-94; deploy/checksums.txt);
                 HF Ruicheng/moge-2-vitb-normal rev ca5f0e07 (same mirror rule); abort ceiling 0.6e9 (R15 P0.3)
  dinov2_vitl14  size and sha256 not recorded in the repo: estimate 1.22e9 (R15 P0.3), actual sha256 recorded
  dinov2_vitb14  reused from the shared torch hub cache if present (read only, 0 bytes); never modified or deleted

CLI:  python -m research_reset.vodepth.assets usage | footprint | find NAME | weights NAME [--no-download]
"""
from __future__ import annotations

import contextlib
import dataclasses
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import parse_qsl, urlsplit, urlunsplit

from research_reset.prep.net import BudgetExceeded

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RESEARCH = REPO/'DepthModelMax_Research'
CAMPAIGN = RESEARCH/'campaigns'/'v5_macos_20261216'
EXPERIMENTS = CAMPAIGN/'experiments'
MANIFESTS = CAMPAIGN/'manifests'
SCRATCH = RESEARCH/'.scratch'/'v5_macos_20261216'   # campaign scratch: the disk footprint is measured over all of it
ROOT = SCRATCH/'vod'                                 # this build's scratch root (the only place it writes or deletes)
WEIGHTS = ROOT/'weights'
DATA = ROOT/'data'
RAW = ROOT/'raw'                                     # transient per-group raw downloads (deleted per group by prep)
CACHE = ROOT/'cache'
TMP = CACHE/'tmp'
LEDGER = ROOT/'downloads.jsonl'

DOWNLOAD_CAP = 5_400_000_000
DISK_CAP = 25_000_000_000
MIN_FREE = 20_000_000_000
OVERSIZE = 1.15
MAX_DATA_RESPONSE = 80_000_000       # one data response (S7 Meter)
UNKNOWN_LENGTH_CHARGE = 500_000      # bounded charge for a response without Content-Length (chunked S3 listings; S6/S7)
UA = {'User-Agent': 'research_reset-vodepth/1.0 (+local research use)', 'Accept-Encoding': 'identity'}
SENSITIVE_QUERY = {'x-amz-signature', 'x-amz-credential', 'x-amz-security-token', 'signature', 'policy',
                   'key-pair-id', 'token', 'expires'}
SHARED_TORCH_HUB = Path.home()/'.cache'/'torch'/'hub'/'checkpoints'   # pre-existing shared cache: READ ONLY


@dataclasses.dataclass(frozen=True)
class Asset:
    name: str
    url: str
    path: Path                       # download destination inside WEIGHTS
    size: Optional[int]              # exact byte size when recorded in the repo, else None
    estimate: int                    # bytes used for the 1.15x abort rule
    sha256: Optional[str]            # expected digest when recorded in the repo, else None (actual digest recorded)
    purpose: str
    source: str                      # where url / size / digest come from
    ceiling: Optional[int] = None    # absolute abort ceiling in bytes (applied together with 1.15 x estimate)
    reuse: tuple = ()                # read-only candidate paths checked before any download
    env: Optional[str] = None        # environment variable that may name an existing copy
    mirrors: tuple = ()              # tried in order only when the previous URL answers HTTP 4xx (nothing charged)

    @property
    def limit(self) -> int:
        lim = math.floor(OVERSIZE*self.estimate)
        return min(lim, self.ceiling) if self.ceiling else lim


ASSETS: Dict[str, Asset] = {a.name: a for a in (
    Asset('moge2_vitl', 'https://huggingface.co/Ruicheng/moge-2-vitl-normal/resolve/'
          'b135031bae30b5ac2ae141a0e68717795ce38340/model.pt',
          WEIGHTS/'moge-2-vitl-normal'/'model.pt', 1_323_815_904, 1_323_815_904,
          '280741fd09bc3f403ccff9967784c2a391b52d2c0742ae3efdb21d9f90cc1a01', 'teacher and baseline (frozen)',
          'research_reset/architecture_v1/s7/assets.py VITL; depthModelMax/v5/models.py:9-12 (repo and revision); '
          'VOD-PREREG section 3',
          reuse=(RESEARCH/'.scratch'/'research_reset_s7'/'weights'/'moge-2-vitl-normal'/'model.pt',
                 RESEARCH/'models'/'v5_continuation'/'hf_cache'/'hub'/'models--Ruicheng--moge-2-vitl-normal'/'snapshots'
                 /'b135031bae30b5ac2ae141a0e68717795ce38340'/'model.pt'),
          env='RR_CKPT_VITL',
          mirrors=('https://huggingface.co/microsoft/moge-2-vitl-normal/resolve/main/model.pt',)),
    Asset('moge2_vitb', 'https://huggingface.co/Ruicheng/moge-2-vitb-normal/resolve/'
          'ca5f0e07ff01d3e5a364c1d954ed12ee1814b368/model.pt',
          WEIGHTS/'moge-2-vitb-normal'/'model.pt', 419_110_160, 419_110_160,
          '16b8110e86d5dc5a849db120ca96ef3a223fd30b0c9146d1d81db504073da5f6', 'compact baseline row (optional)',
          'depthModelMax/v4/registry.py:92-94 (Ruicheng/moge-2-vitb-normal rev ca5f0e07); research_reset/deploy/'
          'checksums.txt (equal to the microsoft/moge-2-vitb-normal LFS oid); VOD-PREREG section 3',
          ceiling=600_000_000, reuse=(RESEARCH/'models'/'v4_a1'/'pretrained'/'model.pt',), env='RR_CKPT_VITB',
          mirrors=('https://huggingface.co/microsoft/moge-2-vitb-normal/resolve/main/model.pt',)),
    Asset('dinov2_vitl14', 'https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth',
          WEIGHTS/'dinov2'/'dinov2_vitl14_pretrain.pth', None, 1_220_000_000, None,
          'student initialisation and S0 teacher', 'REASONED_IDEAS.md R15 P0.3 table (estimate, DERIVED); '
          'hub/backbones.py:57-59 URL pattern', reuse=(SHARED_TORCH_HUB/'dinov2_vitl14_pretrain.pth',)),
    Asset('dinov2_vitb14', 'https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth',
          WEIGHTS/'dinov2'/'dinov2_vitb14_pretrain.pth', None, 346_378_731, None, 'G-B probe row',
          'estimate = size of the pre-existing shared torch hub copy (stat, 2026-12-24)',
          reuse=(SHARED_TORCH_HUB/'dinov2_vitb14_pretrain.pth',)),
)}


def default_checkpoint(asset: Asset) -> Path:
    """Path the RR_CKPT_* default should name: the scratch destination if present, else the first read-only reuse copy
    whose size equals the pinned size (a cheap stat; `find_existing` verifies the sha256 of the same path, because it
    looks at the environment variable first), else the scratch destination (where `weights` downloads to).
    Review fix: the default always named the scratch path, so a verified copy found elsewhere by `find_existing` was
    reported as reused while research_reset/models/moge_adapter.py looked at a missing file."""
    if asset.path.is_file():
        return asset.path
    for p in asset.reuse:
        try:
            if p.is_file() and asset.size is not None and p.stat().st_size == asset.size:
                return p
        except OSError:
            continue
    return asset.path


def _configure_env() -> None:
    os.environ['HF_HOME'] = str(CACHE/'hf')
    os.environ['TORCH_HOME'] = str(CACHE/'torch')
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('RR_CKPT_VITL', str(default_checkpoint(ASSETS['moge2_vitl'])))
    os.environ.setdefault('RR_CKPT_VITB', str(default_checkpoint(ASSETS['moge2_vitb'])))


_configure_env()


def setup() -> None:
    """Create the scratch folders and put temporary files inside the scratch root (call once per entry point)."""
    if SCRATCH.is_symlink() or ROOT.is_symlink():
        raise RuntimeError('Scratch root is a symlink; refusing (the footprint check never follows symlinks)')
    for p in (WEIGHTS, DATA, RAW, CACHE/'hf', CACHE/'torch', TMP):
        p.mkdir(parents=True, exist_ok=True)
    _configure_env()
    os.environ['TMPDIR'] = str(TMP)
    tempfile.tempdir = None     # recomputed from TMPDIR on next use


# --------------------------------------------------------------------------------------------------------------
# budget and footprint
# --------------------------------------------------------------------------------------------------------------
class CapExceeded(BudgetExceeded):
    """A cap would be exceeded. scope: 'total' (build download cap), 'family' (per-family guard) or 'disk'."""

    def __init__(self, message: str, scope: str):
        super().__init__(message)
        self.scope = scope


def _nearest_existing(p: Path) -> Path:
    p = Path(p)
    while not p.exists() and p != p.parent:
        p = p.parent
    return p


def footprint(root: Path = SCRATCH, cap: Optional[int] = DISK_CAP, extra: int = 0, min_free: Optional[int] = MIN_FREE) -> int:
    """Bytes of regular files under `root` (apparent size).  Symlinked files and directories are neither followed nor
    counted.  Raises CapExceeded when total + extra > cap, or when free space minus extra would drop below min_free."""
    root = Path(root)
    if root.is_symlink():
        raise CapExceeded(f'{root} is a symlink; footprint refuses to follow it', 'disk')
    total = 0
    if root.is_dir():
        for dirpath, _dirs, files in os.walk(root, followlinks=False):
            for name in files:
                try:
                    st = os.lstat(os.path.join(dirpath, name))
                except FileNotFoundError:          # removed concurrently by a per-group cleanup
                    continue
                if stat.S_ISREG(st.st_mode):
                    total += st.st_size
    if cap is not None and total + extra > cap:
        raise CapExceeded(f'Temporary disk cap: {total} + {extra} > {cap}', 'disk')
    if min_free:
        free = shutil.disk_usage(_nearest_existing(root)).free
        if free - extra < min_free:
            raise CapExceeded(f'Free space would drop below {min_free} B ({free} free, {extra} requested)', 'disk')
    return total


def redact_url(url: Optional[str]) -> Optional[str]:
    """Drop signed query strings (temporary CDN signatures); keep ordinary list parameters."""
    if not url:
        return url
    parts = urlsplit(url)
    if parts.query and any(k.lower() in SENSITIVE_QUERY for k, _ in parse_qsl(parts.query, keep_blank_values=True)):
        return urlunsplit((parts.scheme, parts.netloc, parts.path, 'redacted', ''))
    return url


class Budget:
    """One append-only JSON-lines ledger.  `charge` reserves bytes BEFORE a body is read; it is serialised across
    threads (lock) and processes (flock on <ledger>.lock), so concurrent requests cannot overshoot a cap."""
    _locks: Dict[str, threading.Lock] = {}
    _guard = threading.Lock()

    _DEFAULT = object()

    def __init__(self, ledger: Optional[Path] = None, cap: Optional[int] = None, scratch: Optional[Path] = None,
                 disk_cap=_DEFAULT, min_free=_DEFAULT):
        """Defaults (module paths and caps) are resolved at call time; pass None to disable a disk check."""
        self.ledger = Path(ledger if ledger is not None else LEDGER)
        self.cap = int(cap if cap is not None else DOWNLOAD_CAP)
        self.scratch = Path(scratch if scratch is not None else SCRATCH)
        self.disk_cap = DISK_CAP if disk_cap is Budget._DEFAULT else disk_cap
        self.min_free = MIN_FREE if min_free is Budget._DEFAULT else min_free
        with Budget._guard:
            self._lock = Budget._locks.setdefault(str(self.ledger.resolve()), threading.Lock())

    def entries(self) -> List[dict]:
        """Raw read (callers that are not already inside `_locked` should use `snapshot`)."""
        if not self.ledger.exists():
            return []
        return [json.loads(line) for line in self.ledger.read_text().splitlines() if line.strip()]

    def snapshot(self) -> List[dict]:
        """Entries read under the ledger lock.  Review fix: `used()` read the file while another worker thread (or
        process) could be appending, so a torn last line raised JSONDecodeError inside the fetch progress log."""
        if not self.ledger.exists():          # read-only callers (e.g. `assets usage`) never create the scratch root
            return []
        with self._locked():
            return self.entries()

    def used(self, family: Optional[str] = None) -> int:
        return sum(int(e.get('bytes', 0)) for e in self.snapshot() if family is None or e.get('family') == family)

    def by_family(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for e in self.snapshot():
            k = e.get('family') or e.get('kind') or 'other'
            out[k] = out.get(k, 0)+int(e.get('bytes', 0))
        return out

    @contextlib.contextmanager
    def _locked(self):
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, open(self.ledger.with_name(self.ledger.name+'.lock'), 'a') as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lk, fcntl.LOCK_UN)

    def _append(self, record: dict) -> None:
        with self.ledger.open('a') as f:
            f.write(json.dumps(record, sort_keys=True, default=str)+'\n')
            f.flush()
            os.fsync(f.fileno())

    def charge(self, n: int, *, family: Optional[str] = None, family_cap: Optional[int] = None,
               check_disk: bool = True, **record) -> int:
        n = int(n)
        if n < 0:
            raise ValueError('negative charge')
        with self._locked():
            entries = self.entries()
            total = sum(int(e.get('bytes', 0)) for e in entries)
            if total+n > self.cap:
                raise CapExceeded(f'Download cap: {total} + {n} > {self.cap}', 'total')
            if family_cap is not None:
                fam = sum(int(e.get('bytes', 0)) for e in entries if e.get('family') == family)
                if fam+n > family_cap:
                    raise CapExceeded(f'Per-family guard {family}: {fam} + {n} > {family_cap}', 'family')
            if check_disk:
                footprint(self.scratch, self.disk_cap, extra=n, min_free=self.min_free)
            self._append(dict(t=_now(), bytes=n, family=family, **record))
        return n

    def note(self, **record) -> None:
        """Informational line (bytes = 0): completion, reuse, abort."""
        record.pop('bytes', None)
        with self._locked():
            self._append(dict(t=_now(), bytes=0, **record))


def _now() -> str:
    return time.strftime('%Y-%m-%dT%H:%M:%S%z')


def _content_length(r) -> int:
    try:
        return int(r.headers.get('Content-Length', -1))
    except (TypeError, ValueError):
        return -1


def _session():
    import requests
    s = requests.Session()
    s.headers.update(UA)
    return s


try:
    import requests as _requests
    _SessionBase = _requests.Session
except ImportError:                                    # pragma: no cover
    _SessionBase = object


class Meter(_SessionBase):
    """requests.Session that charges every response to a Budget before reading its body (S7 `Meter` pattern).
    Responses without Content-Length are charged a bounded estimate and read eagerly up to that bound."""

    def __init__(self, budget: Budget, family: Optional[str] = None, family_cap: Optional[int] = None,
                 purpose: str = 'data', max_response: int = MAX_DATA_RESPONSE, unknown_length: int = UNKNOWN_LENGTH_CHARGE):
        super().__init__()
        self.headers.update(UA)
        self.budget, self.family, self.family_cap, self.purpose = budget, family, family_cap, purpose
        self.max_response, self.unknown_length = int(max_response), int(unknown_length)

    def get(self, url, **kw):
        stream = kw.pop('stream', False)
        r = super().get(url, stream=True, **kw)
        try:
            n = _content_length(r)
            known = n >= 0
            if not known:
                n = self.unknown_length
            if n > self.max_response:
                raise BudgetExceeded(f'Response of {n} B exceeds the per-response bound {self.max_response}: {redact_url(url)}')
            history = sum(max(_content_length(h), 0) for h in getattr(r, 'history', ()))
            self.budget.charge(n+history, kind='data', family=self.family, family_cap=self.family_cap,
                               purpose=self.purpose, url=redact_url(url),
                               final_url=redact_url(r.url) if r.url != url else None,
                               range=r.request.headers.get('Range') if r.request is not None else None,
                               status=r.status_code, length='content-length' if known else 'bounded-estimate')
        except BaseException:
            r.close()
            raise
        if stream and known:
            return r
        body = r.raw.read(n+1)
        r._content = body
        r._content_consumed = True
        r.close()
        if len(body) > n:      # not an OSError: prep Store._get must not retry (and re-charge) it
            raise BudgetExceeded(f'Oversize response ({len(body)} > {n} charged): {redact_url(url)}')
        return r


# --------------------------------------------------------------------------------------------------------------
# bounded download and asset reuse
# --------------------------------------------------------------------------------------------------------------
def sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def _inside(path: Path, root: Path) -> bool:
    """`path` lies inside `root` both lexically and after resolving symlinks (realpath of its parent folder; realpath
    resolves the existing prefix and keeps the rest).  Review fix: the check was lexical only, so a symlinked folder
    under the scratch root (e.g. weights/ -> elsewhere) let a download write outside it; setup() only refused a
    symlinked SCRATCH or ROOT."""
    try:
        Path(os.path.abspath(path)).relative_to(os.path.abspath(root))
        Path(os.path.realpath(Path(os.path.abspath(path)).parent)).relative_to(os.path.realpath(root))
        return True
    except ValueError:
        return False


class HTTPStatusError(IOError):
    """Non-200/206 answer, raised before anything is charged or read."""

    def __init__(self, message: str, status: int):
        super().__init__(message)
        self.status = status


def download(url: str, dest: Path, *, purpose: str, expected: Optional[int] = None, exact: bool = False,
             limit: Optional[int] = None, sha256: Optional[str] = None, budget: Optional[Budget] = None,
             session=None, kind: str = 'weights', family: Optional[str] = None, root: Optional[Path] = None,
             chunk: int = 1 << 22) -> dict:
    """Download `url` to `dest` (inside `root`, default ROOT at call time), resumable through `<dest>.part`.

    The response is charged to the ledger before its body is read.  The transfer is aborted (nothing charged) when the
    announced size exceeds `limit` (default floor(1.15 x expected)), or differs from `expected` when `exact`.  A body
    longer than announced, or than `limit`, is aborted while streaming.  A digest mismatch keeps the bytes as
    `<dest>.sha_mismatch` and raises (no automatic re-download loop).  A non-200/206 answer raises HTTPStatusError
    before anything is charged or read.  A complete `.part` (exact size known, or a 416 whose Content-Range confirms
    the size) is verified and renamed without reading any body."""
    dest = Path(dest)
    root = Path(root) if root is not None else ROOT      # resolved at call time (module paths can be redirected)
    if not _inside(dest, root):
        raise PermissionError(f'{dest} is outside the scratch root {root}')
    budget = budget or Budget()
    if limit is None:
        if expected is None:
            raise ValueError('limit or expected size required')
        limit = math.floor(OVERSIZE*expected)
    if dest.exists():
        size, digest = dest.stat().st_size, sha256_file(dest)
        if (exact and expected is not None and size != expected) or (sha256 and digest != sha256) or size > limit:
            raise IOError(f'Existing {dest} does not match the expected size/digest; inspect it manually')
        budget.note(kind='reuse', url=redact_url(url), dest=str(dest), size=size, sha256=digest, purpose=purpose)
        return dict(path=str(dest), downloaded=0, size=size, sha256=digest, reused=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name+'.part')
    have = part.stat().st_size if part.exists() else 0
    if have > limit:
        raise IOError(f'Partial file {part} already exceeds the limit {limit}')
    if exact and expected is not None and have > expected:
        raise IOError(f'Partial file {part} ({have} B) is longer than the exact size {expected}; inspect it manually')
    # Review fix: a run interrupted after the last byte but before the rename (e.g. during the sha256 pass) left a
    # complete .part; the resume then asked for `bytes=<size>-`, the server answered 416 and the item was stuck.
    complete_part = exact and expected is not None and have == expected
    written, total, status = 0, None, None
    if complete_part:
        total = have                                       # verified below without any request (nothing charged)
    else:
        session = session or _session()
        headers = {'Range': f'bytes={have}-'} if have else {}
        r = session.get(url, stream=True, timeout=(15, 120), headers=headers)
        try:
            status = r.status_code
            if r.status_code == 200 and have:
                have = 0                                   # server ignored Range: restart
            elif r.status_code == 206:
                cr = r.headers.get('Content-Range', '')
                if not cr.startswith(f'bytes {have}-'):
                    raise IOError(f'Unexpected Content-Range {cr!r} for resume at {have}')
            elif r.status_code == 416 and have and r.headers.get('Content-Range', '') == f'bytes */{have}':
                complete_part = True                       # size not known in advance: the server confirms the .part
            elif r.status_code != 200:
                raise HTTPStatusError(f'HTTP {r.status_code} for {redact_url(url)}', r.status_code)
            if complete_part:
                total = have
            else:
                written, total = _stream_to_part(r, part, have, budget, url=url, dest=dest, purpose=purpose, kind=kind,
                                                 family=family, expected=expected, exact=exact, limit=limit, chunk=chunk)
        finally:
            r.close()
    size = part.stat().st_size
    if total is not None and size != total:
        raise IOError(f'Short transfer: {size} of {total} B (kept {part} for resume)')
    if exact and expected is not None and size != expected:
        raise IOError(f'Size {size} != expected {expected}')
    if size > limit:
        raise IOError(f'Size {size} > limit {limit}')
    digest = sha256_file(part)
    if sha256 and digest != sha256:
        bad = dest.with_name(dest.name+'.sha_mismatch')
        part.replace(bad)
        budget.note(kind='sha_mismatch', url=redact_url(url), dest=str(bad), size=size, sha256=digest, expected_sha256=sha256)
        raise IOError(f'sha256 mismatch for {redact_url(url)}: {digest} != {sha256} (kept {bad})')
    part.replace(dest)
    budget.note(kind='complete', url=redact_url(url), dest=str(dest), size=size, sha256=digest, purpose=purpose,
                status=status, completed_from_part=bool(complete_part))
    return dict(path=str(dest), downloaded=written, size=size, sha256=digest, reused=False)


def _stream_to_part(r, part: Path, have: int, budget: Budget, *, url, dest, purpose, kind, family, expected, exact,
                    limit, chunk) -> Tuple[int, Optional[int]]:
    """Charge the announced (or bounded) body to the ledger BEFORE reading it, then stream it into `part`.
    Returns (bytes written, expected total size or None)."""
    n = _content_length(r)
    total = have+n if n >= 0 else None
    if n < 0:
        n = limit-have                                     # bounded charge; the stream is cut at the limit
    problem = None
    if total is not None and total > limit:
        problem = f'announced size {total} > limit {limit}'
    elif exact and expected is not None and total is not None and total != expected:
        problem = f'announced size {total} != expected {expected}'
    if problem:
        budget.note(kind='abort', url=redact_url(url), dest=str(dest), purpose=purpose, reason=problem)
        raise IOError(f'Aborted before reading the body: {problem} ({redact_url(url)})')
    history = sum(max(_content_length(h), 0) for h in getattr(r, 'history', ()))
    budget.charge(n+history, kind=kind, family=family, purpose=purpose, url=redact_url(url),
                  final_url=redact_url(getattr(r, 'url', None)), dest=str(dest), resume_from=have,
                  expected=expected, limit=limit, status=r.status_code)
    written = 0
    with open(part, 'ab' if have else 'wb') as f:
        for block in r.iter_content(chunk):
            if not block:
                continue
            written += len(block)
            if written > n or have+written > limit:
                raise IOError(f'Oversize transfer: more than {n} B announced / {limit} B limit')
            f.write(block)
    return written, total


def find_existing(asset: Asset, verify: bool = True) -> Optional[dict]:
    """First existing copy (env override, destination, known read-only locations) whose size and digest match.
    Files are only read.  Assets without a recorded digest accept a regular file of 0 < size <= limit."""
    cands = []
    if asset.env and os.environ.get(asset.env):
        cands.append(Path(os.environ[asset.env]))
    cands += [asset.path, *asset.reuse]
    seen = set()
    for p in cands:
        if str(p) in seen or not p.is_file():
            continue
        seen.add(str(p))
        size = p.stat().st_size
        if asset.size is not None and size != asset.size:
            continue
        if asset.size is None and not 0 < size <= asset.limit:
            continue
        digest = sha256_file(p) if (verify or asset.sha256) else None
        if asset.sha256 and digest != asset.sha256:
            continue
        return dict(path=str(p), size=size, sha256=digest, shared=not _inside(p, ROOT))
    return None


def ensure_asset(name: str, allow_download: bool = True, budget: Optional[Budget] = None, session=None) -> dict:
    asset = ASSETS[name]
    budget = budget or Budget()
    found = find_existing(asset)
    if found:
        budget.note(kind='reuse', asset=name, path=found['path'], size=found['size'], sha256=found['sha256'],
                    shared_read_only=found['shared'], purpose=asset.purpose)
        return dict(found, asset=name, downloaded=0, reused=True)
    if not allow_download:
        raise FileNotFoundError(f'{name}: no verified copy found and downloads are disabled')
    urls = (asset.url, *asset.mirrors)
    for i, url in enumerate(urls):
        try:
            out = download(url, asset.path, purpose=f'{name}: {asset.purpose}', expected=asset.size or asset.estimate,
                           exact=asset.size is not None, limit=asset.limit, sha256=asset.sha256, budget=budget,
                           session=session)
            return dict(out, asset=name, url=redact_url(url))
        except HTTPStatusError as e:     # 4xx: nothing was charged or read; a 5xx is not retried on another host
            if not (400 <= e.status < 500) or i == len(urls)-1:
                raise
            budget.note(kind='mirror', asset=name, url=redact_url(url), status=e.status, next=redact_url(urls[i+1]))
    raise AssertionError('unreachable')


# --------------------------------------------------------------------------------------------------------------
# run records (experiment folders)
# --------------------------------------------------------------------------------------------------------------
def write_json_atomic(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.tmp')
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=1, sort_keys=True, default=str)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _git(*args) -> str:
    try:
        return subprocess.run(['git', *args], cwd=REPO, capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError) as e:
        return f'unavailable: {e!r}'


def vodepth_digest() -> dict:
    files = {p.name: sha256_file(p) for p in sorted(HERE.glob('*.py'))}
    return dict(files=files, combined=hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest())


def environment(budget: Optional[Budget] = None) -> dict:
    import platform
    env = dict(time=_now(), python=sys.version.split()[0], platform=platform.platform(), machine=platform.machine(),
               executable=sys.executable, git_head=_git('rev-parse', 'HEAD'),
               git_status_vodepth=_git('status', '--porcelain', '--', 'research_reset/vodepth').splitlines(),
               vodepth_sha256=vodepth_digest(), scratch_root=str(ROOT), campaign_scratch=str(SCRATCH),
               download_cap=DOWNLOAD_CAP, disk_cap=DISK_CAP,
               env={k: os.environ.get(k) for k in ('HF_HOME', 'TORCH_HOME', 'TMPDIR', 'HF_HUB_OFFLINE', 'RR_CKPT_VITL', 'RR_CKPT_VITB')})
    try:
        from depthModelMax.v5.config import code_identity
        env['code_identity'] = code_identity()
    except Exception as e:  # noqa: BLE001
        env['code_identity'] = f'unavailable: {e!r}'
    for mod in ('numpy', 'torch', 'requests', 'PIL'):
        try:
            env[f'{mod}_version'] = __import__(mod).__version__
        except Exception as e:  # noqa: BLE001
            env[f'{mod}_version'] = f'unavailable: {e!r}'
    if budget is not None:
        env['downloaded_bytes'] = budget.used()
        env['downloaded_by_family'] = budget.by_family()
    try:
        env['scratch_footprint'] = footprint(SCRATCH, cap=None, min_free=None)
    except Exception as e:  # noqa: BLE001
        env['scratch_footprint'] = f'unavailable: {e!r}'
    return env


class _Tee(io.TextIOBase):
    def __init__(self, stream, path: Path):
        self.stream, self.file = stream, open(path, 'a', buffering=1)

    def write(self, s):
        self.stream.write(s)
        self.file.write(s)
        self.file.flush()
        return len(s)

    def flush(self):
        self.stream.flush()
        self.file.flush()

    def isatty(self):
        return False


class Experiment:
    """campaigns/v5_macos_20261216/experiments/VOD-E###_<name>/: command.txt, config.json, environment.json,
    stdout.txt, stderr.txt (tee), invocations.jsonl, summary.json, exit.json.  Re-running into the same folder appends.
    Set `exp.rc` to the command's exit code; on leaving the context the exit status (or the uncaught exception and its
    traceback) is appended to invocations.jsonl, written to exit.json and, for an exception, to stderr.txt.
    Review fix: an uncaught exception's traceback was printed only after the tee was removed, so the experiment folder
    held no error record, and early exits (e.g. a refused plan, rc 2) left no exit status at all (AGENTS section 7)."""

    def __init__(self, path: Path, argv: Sequence[str], config: dict, budget: Optional[Budget] = None):
        self.path = Path(path)
        if self.path.parent.resolve() == EXPERIMENTS.resolve():
            import re
            if not re.fullmatch(r'VOD-E\d{3}_[A-Za-z0-9_.\-]+', self.path.name):
                raise ValueError(f'experiment folder must be named VOD-E###_<name>: {self.path.name}')
        self.argv, self.config, self.budget = list(argv), config, budget
        self._streams = None
        self.rc: Optional[int] = None
        self._t0 = time.time()

    def __enter__(self):
        self.path.mkdir(parents=True, exist_ok=True)
        cmd = 'cd ' + shlex.quote(os.getcwd()) + ' && ' + ' '.join(shlex.quote(a) for a in [sys.executable, *self.argv])
        with open(self.path/'command.txt', 'a') as f:
            f.write(f'# {_now()}\n{cmd}\n')
        env = environment(self.budget)
        write_json_atomic(self.path/'config.json', self.config)
        write_json_atomic(self.path/'environment.json', env)
        with open(self.path/'invocations.jsonl', 'a') as f:
            f.write(json.dumps(dict(t=_now(), argv=self.argv, config=self.config, environment=env), default=str)+'\n')
        self._streams = sys.stdout, sys.stderr
        sys.stdout = _Tee(sys.stdout, self.path/'stdout.txt')
        sys.stderr = _Tee(sys.stderr, self.path/'stderr.txt')
        return self

    def write(self, name: str, obj) -> Path:
        p = self.path/name
        write_json_atomic(p, obj)
        return p

    def __exit__(self, exc_type, exc, tb):
        record = dict(t=_now(), seconds=round(time.time()-self._t0, 1), argv=self.argv)
        if exc_type is not None:
            import traceback
            text = ''.join(traceback.format_exception(exc_type, exc, tb))
            record.update(exit='exception', error=f'{exc_type.__name__}: {exc}', traceback=text)
            try:
                with open(self.path/'stderr.txt', 'a') as f:
                    f.write(text)
            except OSError:
                pass
        else:
            record.update(exit=self.rc)
        try:
            with open(self.path/'invocations.jsonl', 'a') as f:
                f.write(json.dumps(dict(record, kind='exit'), default=str)+'\n')
            write_json_atomic(self.path/'exit.json', record)
        except OSError:
            pass
        if self._streams:
            for t in (sys.stdout, sys.stderr):
                if isinstance(t, _Tee):
                    t.file.close()
            sys.stdout, sys.stderr = self._streams
        return False


# --------------------------------------------------------------------------------------------------------------
def main(argc: int, *argv: str) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog='python -m research_reset.vodepth.assets')
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('usage')
    sub.add_parser('footprint')
    f = sub.add_parser('find')
    f.add_argument('name', choices=sorted(ASSETS))
    w = sub.add_parser('weights')
    w.add_argument('name', choices=sorted(ASSETS))
    w.add_argument('--no-download', action='store_true')
    a = ap.parse_args(list(argv[1:argc]))
    budget = Budget()
    if a.cmd == 'usage':
        print(json.dumps(dict(downloaded=budget.used(), cap=DOWNLOAD_CAP, remaining=DOWNLOAD_CAP-budget.used(),
                              by_family=budget.by_family(), ledger=str(LEDGER),
                              scratch_footprint=footprint(SCRATCH, cap=None, min_free=None), disk_cap=DISK_CAP), indent=1))
    elif a.cmd == 'footprint':
        print(footprint(SCRATCH))
    elif a.cmd == 'find':
        print(json.dumps(find_existing(ASSETS[a.name]), indent=1))
    elif a.cmd == 'weights':
        setup()
        print(json.dumps(ensure_asset(a.name, allow_download=not a.no_download, budget=budget), indent=1))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
