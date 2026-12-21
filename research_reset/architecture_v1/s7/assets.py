"""Session-7 paths, byte caps and the single download ledger. Import before research_reset.models.moge_adapter.

Caps (owner, RULES.md): 6 GB downloaded in total (weights + data, all requests counted), 25 GB temporary disk.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import threading

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ROOT = REPO/'DepthModelMax_Research'/'.scratch'/'research_reset_s7'
WEIGHTS = ROOT/'weights'
DATA = ROOT/'data'           # compact per-frame npz (rgb, depth, K) after conversion; raw files are deleted per group
RAW = ROOT/'raw'
CACHE = ROOT/'cache'         # frozen MoGe-2 outputs and encoder features
LEDGER = ROOT/'downloads.jsonl'
DOWNLOAD_CAP = 6_000_000_000
DISK_CAP = 25_000_000_000
VITL = ('https://huggingface.co/microsoft/moge-2-vitl-normal/resolve/main/model.pt', 1_323_815_904,
        '280741fd09bc3f403ccff9967784c2a391b52d2c0742ae3efdb21d9f90cc1a01')
VITL_PATH = WEIGHTS/'moge-2-vitl-normal'/'model.pt'

os.environ.setdefault('RR_CKPT_VITL', str(VITL_PATH))
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('HF_HOME', str(ROOT/'hf'))
os.environ.setdefault('TORCH_HOME', str(ROOT/'torch'))


class Budget:
    """Every response is charged before its body is read (Content-Length, or a bounded estimate)."""
    lock = threading.Lock()

    @staticmethod
    def used():
        if not LEDGER.exists():
            return 0
        return sum(json.loads(line)['bytes'] for line in LEDGER.read_text().splitlines() if line.strip())

    @classmethod
    def charge(cls, n, **record):
        with cls.lock:
            if cls.used()+n > DOWNLOAD_CAP:
                raise RuntimeError(f'Download cap: {cls.used()} + {n} > {DOWNLOAD_CAP}')
            footprint()
            LEDGER.parent.mkdir(parents=True, exist_ok=True)
            with LEDGER.open('a') as f:
                print(json.dumps(dict(bytes=int(n), **record)), file=f, flush=True)


def footprint():
    """Temporary bytes under the session scratch root; stop before the disk cap, never follow symlinks out."""
    total = 0
    if ROOT.exists():
        for p in ROOT.rglob('*'):
            try:
                if p.is_file() and not p.is_symlink():
                    total += p.stat().st_size
            except FileNotFoundError:   # removed concurrently by a per-group cleanup
                pass
    if total > DISK_CAP:
        raise RuntimeError(f'Temporary disk cap reached: {total}')
    if shutil.disk_usage(REPO).free < 20_000_000_000:
        raise RuntimeError('Less than 20 GB free on the volume')
    return total


def weights():
    import hashlib
    import requests
    url, size, sha = VITL
    if VITL_PATH.exists() and VITL_PATH.stat().st_size == size:
        pass
    else:
        VITL_PATH.parent.mkdir(parents=True, exist_ok=True)
        part = VITL_PATH.with_suffix('.part')
        Budget.charge(size, kind='weights', url=url)
        with requests.get(url, stream=True, timeout=(15, 120)) as r:
            r.raise_for_status()
            if int(r.headers.get('Content-Length', size)) != size:
                raise IOError('Unexpected size')
            with part.open('wb') as f:
                for block in r.iter_content(1 << 22):
                    if f.tell()+len(block) > size:
                        raise IOError('Oversize transfer')
                    f.write(block)
        part.replace(VITL_PATH)
    h = hashlib.sha256()
    with VITL_PATH.open('rb') as f:
        for block in iter(lambda: f.read(1 << 24), b''):
            h.update(block)
    if h.hexdigest() != sha:
        raise IOError('ViT-L checksum mismatch')
    return VITL_PATH


def main(argc: int, *argv: str) -> int:
    if argv[1] == 'weights':
        print(weights(), 'verified')
    elif argv[1] == 'usage':
        print(json.dumps(dict(downloaded=Budget.used(), cap=DOWNLOAD_CAP, scratch=footprint(), disk_cap=DISK_CAP)))
    else:
        raise ValueError(argv[1])
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
