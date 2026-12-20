"""Verify the vendored MoGe / utils3d sources against third_party/THIRD_PARTY.json (tree digests of files; byte-identical to the upstream commits, checked 2026-12-20)."""
import hashlib
import json
import pathlib
import sys

root = pathlib.Path(__file__).resolve().parents[1] / 'third_party'
meta = json.loads((root / 'THIRD_PARTY.json').read_text())


def tree(p):
    h = hashlib.sha256()
    for f in sorted(pathlib.Path(p).rglob('*')):
        if f.is_file() and '__pycache__' not in f.parts and not f.name.startswith('LICENSE.upstream'):
            h.update(str(f.relative_to(p)).encode()); h.update(hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()


ok = True
for name, sub in (('moge_pinned', 'moge_pinned/moge'), ('utils3d_moge_pinned', 'utils3d_moge_pinned/utils3d_moge')):
    got = tree(root / sub)
    good = got == meta[name]['tree_sha256']
    ok &= good
    print(f'{name}: {"OK" if good else "MISMATCH " + got}')
sys.exit(0 if ok else 1)
