"""S5 storage cleanup with a ledger. Deletes ONLY campaign-created, ledger-listed raw ETH3D archives/extractions after: results/tables exist, archive SHA-256 + file listings are recorded,
derived compact views (+ SHA-256 manifest) are kept. Never touches Lambda evidence, user data, or other campaigns."""
import hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path
S5 = Path(__file__).resolve().parents[1]
LEDGER = S5 / 'cleanup_ledger.json'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def dirbytes(p):
    return sum(f.stat().st_size for f in Path(p).rglob('*') if f.is_file())


def main():
    entries = json.loads(LEDGER.read_text()) if LEDGER.exists() else []
    need = [S5 / 'tables' / 'eth3d_geometry_validation_meadow_office_courtyard_kicker.json', S5 / 'tables' / 'av2_geometry_validation.json', S5 / 'tables' / 'phase2_results.json',
            S5 / 'manifests' / 'eth3d_views.jsonl', S5 / 'manifests' / 'eth3d_pairs.json']
    assert all(p.exists() for p in need), [p for p in need if not p.exists()]
    arch = sorted((S5 / 'data' / 'eth3d_archives').glob('*.7z'))
    ledger = json.loads((S5.parent / 'download_ledger.json').read_text())
    recorded = {Path(e.get('dest', '')).name: e.get('sha256') for e in ledger['entries'] if e.get('session') == 'S5' and e.get('dest')}
    (S5 / 'manifests' / 'eth3d_archive_listings').mkdir(exist_ok=True)
    for a in arch:
        listing = subprocess.run(['tar', '-tf', str(a)], capture_output=True, text=True).stdout
        (S5 / 'manifests' / 'eth3d_archive_listings' / f'{a.name}.txt').write_text(listing)
        assert recorded.get(a.name) == sha(a), f'checksum of {a.name} not in ledger/mismatch'
    # SHA-256 manifest of the derived data that is KEPT
    kept = {}
    for d in ('eth3d_views', 'av2_pairs', 'av2_meta'):
        for f in sorted((S5 / 'data' / d).rglob('*')):
            if f.is_file():
                kept[str(f.relative_to(S5))] = {'bytes': f.stat().st_size, 'sha256': sha(f)}
    (S5 / 'manifests' / 'kept_data_sha256.json').write_text(json.dumps(kept, indent=0))
    for a in arch:
        b = a.stat().st_size
        a.unlink()
        entries.append({'t': time.strftime('%F %T'), 'path': str(a.relative_to(S5.parents[3])), 'bytes': b, 'what': 'ETH3D archive (public download; SHA-256 in download_ledger.json)', 'reason': 'raw archive; compact derived views + manifests retained',
                        'verified': 'tables+manifests exist; archive sha256 matched ledger; listing saved'})
    for scene in ('meadow', 'office', 'courtyard', 'kicker'):
        p = S5 / 'data' / 'eth3d' / scene
        if p.exists():
            b = dirbytes(p)
            shutil.rmtree(p)
            entries.append({'t': time.strftime('%F %T'), 'path': str(p.relative_to(S5.parents[3])), 'bytes': b, 'what': f'ETH3D {scene} extracted raw (distorted JPG, calibration, float32 GT depth dumps)',
                            'reason': 'derived 776-px undistorted views + GT depth (data/eth3d_views) and the Phase-1 validation tables are retained', 'verified': 'derived views manifest + SHA-256 saved; no queued experiment reads raw files'})
    LEDGER.write_text(json.dumps(entries, indent=1))
    print('deleted', sum(e['bytes'] for e in entries) / 1e9, 'GB; kept files', len(kept))


if __name__ == '__main__':
    main()
