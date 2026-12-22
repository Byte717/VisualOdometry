"""Read and validate a small pinned EgoDepth-Bench starter archive."""

import argparse
from collections import Counter
import io
import json
from pathlib import Path, PurePosixPath
import tarfile

import cv2
import numpy as np

from depthModelMax.v5.config import code_identity
from research_reset.architecture_v1.s12.probe import save
from research_reset.architecture_v1.s12.stream import SelectiveStore
from research_reset.prep.net import BudgetExceeded, sha256_file
from .distribution_queue import verify_source


HERE = Path(__file__).resolve().parent
SCRATCH = HERE.parents[1]/'DepthModelMax_Research'/'.scratch'/'research_reset_extended'/'E049'
REVISION = '71f67b86653d6c2923ba331f771ac365667f2095'
SHA256 = '46f36b1a334310325e4a1e98b8d54b9589e2ef7f81521fc0c5497d01442d34ad'
URL = f'https://huggingface.co/datasets/genrobot2025/EgoDepth-Bench/resolve/{REVISION}/downloads/egodepth-starter.tar.gz'
AUDIT_SITES = {'site_017': 3, 'site_024': 3, 'site_025': 3, 'site_031': 3}
SIDE = 384


def opened_members(path):
    result = {}
    expanded = 0
    with tarfile.open(path, 'r:gz') as archive:
        for entry in archive:
            name = PurePosixPath(entry.name)
            if name.is_absolute() or '..' in name.parts or (not entry.isfile() and not entry.isdir()):
                raise ValueError(f'Unexpected starter archive path or member type: {name}')
            if not entry.isfile():
                continue
            expanded += entry.size
            if expanded > 32_000_000 or name in result:
                raise ValueError('Starter archive exceeds the bound or contains duplicate paths')
            result[name] = archive.extractfile(entry).read()
    return result


def project(x, y, z, c):
    distal = np.sqrt(x*x+y*y+z*z)
    z2 = c['xi']*distal+z
    denom = c['alpha']*np.sqrt(x*x+y*y+z2*z2)+(1-c['alpha'])*z2
    return np.stack((c['fx']*x/denom+c['cx'], c['fy']*y/denom+c['cy']))


def rectify(c):
    axis = (np.arange(SIDE)+.5-SIDE/2)/(SIDE/2)
    x, y = np.meshgrid(axis,axis)
    source_x, source_y = project(x,y,np.ones_like(x),c)
    i, j = (source_x-c['cx'])/c['fx'], (source_y-c['cy'])/c['fy']
    r2 = i*i+j*j
    a, xi = c['alpha'], c['xi']
    ratio = 1-(2*a-1)*r2
    if np.min(ratio) <= 0:
        raise ValueError('Requested perspective corner is outside the double-sphere inverse domain')
    mz = (1-a*a*r2)/(a*np.sqrt(ratio)+1-a)
    lift = (mz*xi+np.sqrt(mz*mz+(1-xi*xi)*r2))/(mz*mz+r2)
    nx, ny, nz = lift*i, lift*j, lift*mz-xi
    error = float(max(abs(nx/nz-x).max(),abs(ny/nz-y).max()))
    if error > 1e-7:
        raise ValueError(f'Unexpected camera-2 rectification round-trip residual {error}')
    return source_x.astype(np.float32), source_y.astype(np.float32), error


def inspect(members):
    index = [name for name in members if name.parts[-2:] == ('metadata','samples.jsonl')]
    if len(index) != 1:
        raise ValueError('Expected the published starter sample index')
    path = index[0]
    root = path.parent.parent
    records = [json.loads(line) for line in members[path].splitlines() if line.strip()]
    calibration = json.loads(members[root/'metadata/calibrations.json'])
    if (len(records) != 12 or dict(Counter(r['physical_site_id'] for r in records)) != AUDIT_SITES
            or any(r['split'] != 'train' or r['target_camera_id'] != 2 for r in records)):
        raise ValueError('Unexpected starter split or physical-site identities')

    def read(locator):
        relative, span = locator.rsplit('::',1)
        name = PurePosixPath(relative)
        if name.is_absolute() or '..' in name.parts:
            raise ValueError('Invalid nested tar locator')
        start, length = map(int,span.split(':'))
        body = members[root/name]
        if start < 0 or length <= 0 or start+length > len(body):
            raise ValueError('Nested shard range is out of bounds')
        return body[start:start+length]

    rows = []
    maps = {}
    for r in records:
        rgb = cv2.imdecode(np.frombuffer(read(r['rgb_rel_paths']['2']),np.uint8),cv2.IMREAD_COLOR)
        depth = np.load(io.BytesIO(read(r['depth_rel_path'])),allow_pickle=False)
        valid = np.load(io.BytesIO(read(r['valid_mask_rel_path'])),allow_pickle=False)
        hw = (416,512)
        if rgb is None or rgb.shape != (*hw,3) or depth.shape != hw or valid.shape != hw:
            raise ValueError('Camera-2 rasters do not match the released shape')
        if depth.dtype != np.float16 or valid.dtype != bool or np.any(valid & ~(np.isfinite(depth)&(depth>0))):
            raise ValueError('Invalid depth data type or nonpositive reference-valid support')
        c = calibration[r['calibration_id']]['2']
        if r['calibration_id'] not in maps:
            maps[r['calibration_id']] = rectify(c)
        x, y, error = maps[r['calibration_id']]
        cropped_rgb = cv2.remap(rgb, x, y, cv2.INTER_LINEAR)
        cropped_z = cv2.remap(np.where(valid, depth.astype(np.float32), np.nan), x, y, cv2.INTER_NEAREST,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
        assert cropped_rgb.shape == (SIDE,SIDE,3)
        rows.append(dict(token=r['sample_token'], site=r['physical_site_id'], roundtrip_max_norm_axis=error,
                         native_valid=int(valid.sum()), native_official_range=int((valid & (depth>=.25) & (depth<=2)).sum()),
                         pinhole_valid=int(np.isfinite(cropped_z).sum()),
                         pinhole_official_range=int(((cropped_z>=.25)&(cropped_z<=2)).sum())))
    return rows


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    args = parser.parse_args(argv[1:])
    verify_source(args.snapshot)
    cv2.setNumThreads(1)
    out = HERE/'experiments'/'E049'/'audit.json'
    if out.exists():
        raise FileExistsError('E049 already has an audit receipt')
    store = SelectiveStore(SCRATCH, 7_000_000)
    try:
        path = store.get_file(URL, SCRATCH/'starter.tar.gz', expect_size=6_532_205, sha256=SHA256)
        result = dict(status='decoded', rows=inspect(opened_members(path)))
    except (OSError, ValueError, BudgetExceeded, tarfile.TarError, cv2.error) as error:
        result = dict(status='blocked', detail=str(error))
    save(out, dict(role='audit_only', source_sha256=sha256_file(args.snapshot), code_identity=code_identity(),
                   starter_sha256=SHA256, revision=REVISION, sites=AUDIT_SITES, model_outputs=0,
                   charged_bytes=store.state['bytes'], **result))
    print(f'E049 {result["status"]}, {store.state["bytes"]:,} bytes charged', flush=True)
    return 0 if result['status'] == 'decoded' else 2


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
