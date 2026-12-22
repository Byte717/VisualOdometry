"""Verify named WildDepth calibration records at the previously audited offsets."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from depthModelMax.v5.config import code_identity
from research_reset.architecture_v1.s12.probe import save
from research_reset.architecture_v1.s12.stream import SelectiveStore
from research_reset.prep.net import sha256_file
from .distribution_queue import verify_source
from .wilddepth_audit import HERE, SCRATCH, SOURCES


CALIBRATION = ('calibration/intrinsic_1080p_rectified.txt', 'calibration/extrinsic.txt')


def inspect(site, audit, store):
    record, name, length, _ = SOURCES[site]
    url = f'https://zenodo.org/api/records/{record}/files/{name}/content'
    if audit['zenodo_record'] != record or store.size_of(url) != length:
        raise ValueError(f'Unexpected WildDepth record identity: {site}')
    needed = (*CALIBRATION, 'README.txt') if site == 'Bubye_Valley' else CALIBRATION
    headers = {m['path']: m for m in audit['members']}
    assets = {}
    for key in needed:
        header = headers[key]
        start, size = header['payload_offset'], header['bytes']
        if header['kind'] != 'file' or not 0 < size < 4096:
            raise ValueError(f'Unexpected named metadata payload: {key}')
        data = store.get_range(url, start, start+size)
        text = data.decode('utf-8')
        assets[key] = dict(sha256=hashlib.sha256(data).hexdigest(), text=text)
    try:
        intrinsics, extrinsics = [np.loadtxt(io.StringIO(assets[k]['text'])) for k in CALIBRATION]
    except ValueError as error:
        return dict(status='unresolved_matrix_format', detail=str(error), assets=assets)
    if intrinsics.shape != (3, 3) or extrinsics.shape not in ((3, 4), (4, 4)):
        return dict(status='unresolved_matrix_format', assets=assets, intrinsics_shape=list(intrinsics.shape),
                    extrinsics_shape=list(extrinsics.shape))
    rotation = extrinsics[:3, :3]
    return dict(status='decoded_metadata', assets=assets, intrinsics_shape=list(intrinsics.shape),
                extrinsics_shape=list(extrinsics.shape),
                focal_xy=[float(intrinsics[0, 0]), float(intrinsics[1, 1])],
                rotation_max_orthogonality_error=float(abs(rotation.T @ rotation-np.eye(3)).max()),
                rotation_determinant=float(np.linalg.det(rotation)))


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', required=True, type=Path)
    args = parser.parse_args(argv[1:])
    verify_source(args.snapshot)
    audit_path = HERE/'experiments'/'E031'/'audit.json'
    audit = json.loads(audit_path.read_text())
    out = HERE/'experiments'/'E032'/'audit.json'
    if out.exists():
        raise FileExistsError('E032 already produced metadata evidence')
    store = SelectiveStore(SCRATCH.with_name('E032'), 10_000)
    results = dict(source_sha256=sha256_file(args.snapshot), code_identity=code_identity(),
                   archived_offsets_sha256=sha256_file(audit_path), sites={}, model_outputs=0)
    for site in SOURCES:
        results['sites'][site] = inspect(site, audit['sites'][site], store)
        results['charged_bytes'] = store.state['bytes']
        save(out, results)
        print(site, results['sites'][site]['status'], store.state['bytes'], flush=True)
    return 0 if all(s['status'] == 'decoded_metadata' for s in results['sites'].values()) else 2


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
