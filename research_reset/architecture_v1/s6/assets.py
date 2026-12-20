"""Session-owned paths, bounded public downloads. No model hub, shared cache or environment writes."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sys
import zipfile

import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]/'DepthModelMax_Research'/'.scratch'/'research_reset_s6'
WEIGHTS = ROOT/'weights'
TEMP = ROOT/'temp'
DA3 = '3d835ec1a5802d64a8b8b15f817a1ab54809bfe4'
PRO = '9e65e4dbe9568d23c546fcec53302b10445e109e'
FILES = {
    'da3': ('https://huggingface.co/depth-anything/DA3METRIC-LARGE/resolve/4010e39f3634a45bc60553321fb49fb760bd594e/model.safetensors',
            1336734448, 'bbea5b0b3ee389849cffa7ddae89de064a90abd2b055fc5aa99aac68db324776'),
    'pro': ('https://ml-site.cdn-apple.com/models/depth-pro/depth_pro.pt', 1904446787,
            '3eb35ca68168ad3d14cb150f8947a4edf85589941661fdb2686259c80685c0ce'),
}


def setup():
    for path in ('tmp', 'hf', 'torch'):
        (TEMP/path).mkdir(exist_ok=True, parents=True)
    os.environ.update(RR_DA3_WEIGHTS=str(WEIGHTS/'da3'), RR_DEPTH_PRO_WEIGHTS=str(WEIGHTS/'pro'),
                      HF_HUB_OFFLINE='1', HF_HOME=str(TEMP/'hf'), TORCH_HOME=str(TEMP/'torch'),
                      TMPDIR=str(TEMP/'tmp'))
    sys.path[:0] = [str(TEMP/'libs'), str(TEMP/'src')]


def download(url, path, cap, kind, expected=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix('.part')
    # Checked-in acquisition records are evidence, never the quota state of a replay.
    ledger = ROOT/'downloads.jsonl'
    if not path.exists():
        offset = part.stat().st_size if part.exists() else 0
        if shutil.disk_usage(ROOT).free < cap + 8_000_000_000:
            raise OSError('Insufficient working space')
        previous = sum(r['bytes'] for r in map(json.loads, ledger.read_text().splitlines())
                       if r['kind'] == kind) if ledger.exists() else 0
        if previous+cap-offset > {'weights': 4_000_000_000, 'source': 150_000_000}[kind]:
            raise ValueError('Transfer exceeds remaining budget')
        headers = {'Accept-Encoding': 'identity'}
        if offset:
            headers['Range'] = f'bytes={offset}-'
        with requests.get(url, headers=headers, stream=True, timeout=(15, 100)) as r:
            if r.status_code != (206 if offset else 200):
                raise IOError(f'HTTP {r.status_code} on {url}')
            if offset and not r.headers.get('Content-Range', '').startswith(f'bytes {offset}-'):
                raise IOError('Resume mismatch')
            if int(r.headers.get('Content-Length', 0))+offset > cap:
                raise IOError('Oversize transfer')
            try:
                with part.open('ab') as f:
                    for block in r.iter_content(1 << 20):
                        if len(block)+f.tell() > cap:
                            raise IOError('Exceeded byte limit')
                        f.write(block)
            finally:
                with ledger.open('a') as f:
                    print(json.dumps(dict(kind=kind, url=url, path=str(path.relative_to(ROOT)),
                                          limit=cap, bytes=part.stat().st_size-offset)), file=f)
        part.rename(path)
    from research_reset.prep.net import sha256_file
    sha = sha256_file(path)
    if (kind == 'weights' and path.stat().st_size != cap) or (expected and sha != expected):
        raise IOError(f'Failed integrity check: {path}')
    print(path.name, path.stat().st_size, sha, flush=True)
    with ledger.open('a') as f:
        print(json.dumps(dict(kind='verified', path=str(path.relative_to(ROOT)), sha256=sha,
                              size=path.stat().st_size)), file=f)


def main(argc: int, *argv: str) -> int:
    setup()
    if argv[1] == 'weights':
        for name, (url, size, sha) in FILES.items():
            download(url, WEIGHTS/name, size, 'weights', sha)
    elif argv[1] == 'source':
        for repo, rev, sha in [
            ('ByteDance-Seed/Depth-Anything-3', DA3, 'a19b31f64ed11d5c38438ea0f3e0864eecc299044967026749304c3a03dcf053'),
            ('apple/ml-depth-pro', PRO, '12371b8026598bc64594c07595935945778a17f9af1909f19c481d58aa95318e'),
        ]:
            path = TEMP/f'{rev}.zip'
            download(f'https://codeload.github.com/{repo}/zip/{rev}', path, 75_000_000, 'source', sha)
            with zipfile.ZipFile(path) as z:
                total = 0
                for ent in z.infolist():
                    parts = Path(ent.filename).parts
                    if len(parts) < 3 or parts[1] != 'src' or not ent.filename.endswith(('.py', '.yaml')):
                        continue
                    total += ent.file_size
                    if '..' in parts or total > 10_000_000:
                        raise ValueError(ent.filename)
                    dest = (TEMP/'src').joinpath(*parts[2:])
                    dest.parent.mkdir(exist_ok=True, parents=True)
                    dest.write_bytes(z.read(ent))
    else:
        raise ValueError(argv[1])
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
