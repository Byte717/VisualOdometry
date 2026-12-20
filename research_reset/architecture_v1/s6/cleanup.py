"""Inventory and remove only disposable S6 files, after verifying saved results."""
from __future__ import annotations

import json

from .assets import HERE, ROOT, TEMP, DA3, PRO, WEIGHTS, FILES
from .verify import check
from research_reset.prep.net import sha256_file


def main(argc: int, *argv: str) -> int:
    if argc != 2 or '/' in argv[1] or not argv[1].startswith('results'):
        raise ValueError('Supply a completed results directory name')
    check(HERE/argv[1])
    if ROOT.resolve() != ROOT or TEMP.is_symlink() or TEMP.parent != ROOT:
        raise ValueError('Unexpected scratch location')
    if argv[1] == 'resultsPaired':
        # Release low-resolution dense maps before creating the transfer cache.
        paths = [TEMP/'features'/name/str(i) for name in ('vitb', 'vitl', 'da3', 'pro') for i in range(288)]
        if not all(p.resolve() == p and p.is_file() for p in paths):
            raise ValueError('Unexpected low-resolution cache')
        ledger = ROOT/'low_features.json'
        with ledger.open('x') as f:
            json.dump({str(p.relative_to(TEMP)): p.stat().st_size for p in paths}, f)
        for p in paths:
            p.unlink()
        assert not any(p.exists() for p in paths)
        info = dict(manifest_sha256=sha256_file(ledger), count=len(paths),
                    removed_bytes=sum(json.loads(ledger.read_text()).values()))
        (HERE/'released.json').write_text(json.dumps(info))
        print(info)
        return 0
    allowed = {'features', 'predictions', 'data', 'src', 'libs', 'torch', 'hf', 'tmp', 'audit.jsonl', DA3+'.zip', PRO+'.zip'}
    files, dirs, totals = {}, [], {}
    for p in TEMP.rglob('*'):
        rel = p.relative_to(TEMP)
        if rel.parts[0] not in allowed or p.is_symlink() or TEMP not in p.resolve().parents:
            raise ValueError(p)
        if p.is_dir():
            dirs.append(p)
        elif p.is_file():
            files[str(rel)] = p.stat().st_size
            totals[rel.parts[0]] = totals.get(rel.parts[0], 0) + files[str(rel)]
        else:
            raise ValueError(p)
    for name, (_, size, sha) in FILES.items():
        if (WEIGHTS/name).stat().st_size != size or sha256_file(WEIGHTS/name) != sha:
            raise ValueError(name)
    manifest = ROOT/'disposable.json'
    manifest.write_text(json.dumps(files, sort_keys=True))
    record = dict(disposable_files=len(files), bytes_by_path=totals, manifest_sha256=sha256_file(manifest),
                  retained={name: [size, sha] for name, (_, size, sha) in FILES.items()},
                  base='DepthModelMax_Research/.scratch/research_reset_s6')
    ledger = HERE/'storage.json'
    ledger.write_text(json.dumps(record, indent=1))
    for rel, size in json.loads(manifest.read_text()).items():
        path = TEMP/rel
        if path.is_symlink() or TEMP not in path.resolve().parents or not path.is_file() or path.stat().st_size != size:
            raise ValueError(path)
        path.unlink()
    for d in sorted(dirs, key=lambda p: -len(p.parts)):
        d.rmdir()
    TEMP.rmdir()
    record.update(removed=not TEMP.exists(), removed_bytes=sum(files.values()))
    ledger.write_text(json.dumps(record, indent=1))
    print('Verified cleanup', record['removed_bytes'])
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
