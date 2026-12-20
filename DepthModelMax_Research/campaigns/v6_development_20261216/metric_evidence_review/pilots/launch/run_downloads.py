"""Authorised, capped, checksummed, retrying downloads for pilot PA or PB into <scratch>/metric_evidence_pilots/. NOT RUN until authorised.

  python -B -m pilots.launch.run_downloads PA     # GeoCalib weights (116 MB), pinned-commit source archive (extracted), kornia 0.8.2 / kornia_rs wheels (offline pip --target install)
  python -B -m pilots.launch.run_downloads PB     # GroundingDINO-base and SAM 2.1-large files listed in DEPENDENCY_MANIFEST.json (safetensors only; pickles are skipped)
Every file goes through fetch_asset.fetch (preflight, per-attempt budget check, byte cap, SHA-256 where pinned, attempt logging, reuse of complete files). The shared ledger is NOT written:
proposals go to runs/ledger_proposals.jsonl, every attempt to runs/download_attempts.jsonl (see launch/accounting.py). Mock mode serves file:// URLs from <mock root>/remote/assets.json
and skips the pip install; real mode never contacts anything unless authorised.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

from ..common import runtime as RT
from . import fetch_asset as FA

HF = 'https://huggingface.co/{repo}/resolve/{rev}/{name}'


def hf_files(man, key, repo_dir):
    e = man['external'][key]
    base = RT.pilot_base()
    return [(HF.format(repo=e['hf_repo'], rev=e['revision'], name=f['name']), base / 'weights' / repo_dir / f['name'], f['bytes'], f.get('sha256'), 'download_groundingdino_sam2', e['license'])
            for f in e['files']]


def pypi_wheel(pkg, version, tag_hint):
    meta = json.load(urllib.request.urlopen(f'https://pypi.org/pypi/{pkg}/{version}/json'))
    for u in meta['urls']:
        if u['filename'].endswith('.whl') and tag_hint in u['filename']:
            return u['url'], u['filename'], u['size'], u['digests']['sha256']
    raise RuntimeError(f'no wheel for {pkg} {version} {tag_hint}')


def fetch_geocalib_source(commit, base):
    """Only the python package + licences of the pinned commit (the repository archive is ~28 MB of demo media; a first attempt at the zip hit the 5 MB cap and is accounted as a failed attempt).
    Each file is fetched from raw.githubusercontent.com at the pinned commit and verified against the git blob SHA-1 listed in the commit's tree (integrity without trusting the transport)."""
    import hashlib
    dest = base / 'src' / 'GeoCalib'
    if (dest / 'geocalib' / '__init__.py').exists():
        return dest
    tree = json.load(urllib.request.urlopen(f'https://api.github.com/repos/cvg/GeoCalib/git/trees/{commit}?recursive=1'))
    want = [t for t in tree['tree'] if t['type'] == 'blob' and (t['path'].startswith('geocalib/') or t['path'] in ('LICENSE', 'LICENSE-WEIGHTS', 'pyproject.toml', 'README.md'))]
    assert sum(t['size'] for t in want) < 2_000_000 and any(t['path'] == 'geocalib/__init__.py' for t in want), 'unexpected source tree'
    for t in want:
        f = dest / t['path']
        FA.fetch(f"https://raw.githubusercontent.com/cvg/GeoCalib/{commit}/{t['path']}", f, t['size'], None, 'download_geocalib', f"GeoCalib source {t['path']} @ {commit[:8]}", 'Apache-2.0')
        data = f.read_bytes()
        if hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest() != t['sha']:
            raise RuntimeError(f"git blob SHA-1 mismatch for {t['path']}")
    (dest / 'SOURCE_COMMIT.txt').write_text(commit + '\n')
    return dest


def extract_source_zip(zip_path, dest):
    """Unzip a GitHub archive (single top-level directory) into dest/, stripping the top directory. Idempotent."""
    dest = Path(dest)
    if (dest / 'geocalib' / '__init__.py').exists():
        return dest
    tmp = dest.with_name(dest.name + '.extract')
    shutil.rmtree(tmp, ignore_errors=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(tmp)
    top = next(p for p in tmp.iterdir() if p.is_dir())
    shutil.rmtree(dest, ignore_errors=True)
    top.rename(dest)
    shutil.rmtree(tmp, ignore_errors=True)
    return dest


def main(argc, *argv):
    which = argv[1] if argc > 1 else ''
    base = RT.pilot_base()
    if which not in ('PA', 'PB'):
        print('usage: run_downloads PA|PB')
        return 2
    if RT.is_mock():
        assets = json.loads((RT.mock_root() / 'remote' / 'assets.json').read_text())[which]
        for a in assets:
            FA.fetch(a['url'], base / a['dest_rel'], a['bytes'], a['sha256'], a['action'], f"mock {a['dest_rel']}", a['license'])
        if which == 'PA':
            z = next(base.glob('src/GeoCalib-*.zip'))
            extract_source_zip(z, base / 'src' / 'GeoCalib')
        return 0
    man = json.loads((v6_pilots() / 'DEPENDENCY_MANIFEST.json').read_text())
    if which == 'PA':
        g = man['external']['GeoCalib']
        FA.fetch(g['weights'][0]['url'], base / 'weights' / 'geocalib-pinhole.tar', g['weights'][0]['bytes'], None, 'download_geocalib', 'GeoCalib pinhole weights', 'CC BY 4.0')
        fetch_geocalib_source(g['source']['verified_commit'], base)
        wheels = []
        for pkg, ver, tag in (('kornia', '0.8.2', 'none-any'), ('kornia_rs', '0.2.0', 'cp39-cp39-macosx_11_0_arm64')):
            url, name, size, sha256 = pypi_wheel(pkg, ver, tag)
            FA.fetch(url, base / 'wheels' / name, size, sha256, 'download_kornia_target', f'{pkg} {ver} wheel for GeoCalib import', 'Apache-2.0')
            wheels.append(str(base / 'wheels' / name))
        (base / 'pylibs').mkdir(parents=True, exist_ok=True)
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--no-deps', '--no-index', '--target', str(base / 'pylibs'), *wheels])
    else:
        for key, d in (('GroundingDINO-base', 'grounding-dino-base'), ('SAM-2.1-hiera-large', 'sam2.1-hiera-large')):
            for url, dest, nbytes, sha, action, lic in hf_files(man, key, d):
                FA.fetch(url, dest, nbytes, sha, action, f'{key} {dest.name}', lic)
    return 0


def v6_pilots():
    return RT.PILOTS


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
