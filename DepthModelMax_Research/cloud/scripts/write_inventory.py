"""Write the research package bill of materials from verified transfer receipts."""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
MANIFESTS = ROOT / 'manifests'
OUT = {MANIFESTS / 'inventory.csv', MANIFESTS / 'SHA256SUMS'}


def hash_file(file):
    digest = hashlib.sha256()
    with file.open('rb') as source:
        for block in iter(lambda: source.read(4 * 2**20), b''):
            digest.update(block)
    return digest.hexdigest()


def known_hashes(file, prefix):
    return {f'{prefix}/{path.strip()}': sha for line in file.read_text().splitlines()
            for sha, path in [line.split(maxsplit=1)]}


def purpose(name):
    if name.startswith('models/v4_a1/export/'):
        return 'original V4 A1 accuracy export on Lambda', 'verified standalone inference'
    if name.startswith('models/v4_a1/training/'):
        return 'original V4 train_A1 checkpoint store on Lambda', 'training checkpoint and optimizer recovery'
    if name.startswith('models/v4_a1/pretrained/'):
        return 'pinned official MoGe-2 ViT-B checkpoint in the Lambda cache', 'frozen initialization and matched baseline'
    if name.startswith('models/v5_continuation/'):
        return 'verified Lambda V5 continuation package', 'model, training or benchmark reproducibility'
    if name.startswith('benchmarks/raw/'):
        return 'Lambda saved experiment receipts and historical artifacts', 'source evidence'
    if name.startswith('benchmarks/consolidated/'):
        return 'computed from checksum-verified saved receipts', 'cross-campaign numerical analysis'
    if name.startswith('paper/'):
        return 'saved measurements and research closeout', 'publication figure, table, data or analysis'
    if name.startswith('cloud/source/'):
        return 'A1 recorded source commit and deployed compatibility adapters', 'portable model and training implementation'
    if name.startswith('cloud/'):
        return 'research closeout preparation', 'portable execution, configuration or offline reporting'
    return 'research closeout receipt', 'package navigation and verification'


def main(argc: int, *argv: str) -> int:
    raw_receipt = MANIFESTS / 'verify-raw-evidence.log'
    v5_receipt = MANIFESTS / 'verify-v5-files.log'
    verified = known_hashes(MANIFESTS / 'lambda-evidence.sha256', 'benchmarks/raw')
    verified_v5 = known_hashes(ROOT / 'models/v5_continuation/SHA256SUMS', 'models/v5_continuation')
    assert len(verified) == len(raw_receipt.read_text().splitlines())
    assert len(verified_v5) == len(v5_receipt.read_text().splitlines())
    verified.update(verified_v5)
    paths = sorted(file for file in ROOT.rglob('*') if file.is_file() and file not in OUT
                   and '__pycache__' not in file.relative_to(ROOT).parts[:2])
    with (MANIFESTS / 'inventory.csv').open('w', newline='') as inventory, (MANIFESTS / 'SHA256SUMS').open('w') as checksums:
        writer = csv.writer(inventory)
        writer.writerow(['path', 'bytes', 'sha256', 'provenance', 'purpose'])
        for file in paths:
            name = file.relative_to(ROOT).as_posix()
            sha = verified.get(name) or hash_file(file)
            writer.writerow([name, file.stat().st_size, sha, *purpose(name)])
            checksums.write(f'{sha}  {name}\n')
    print(f'Inventoried {len(paths):,} files')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
