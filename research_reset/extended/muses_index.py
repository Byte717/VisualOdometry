"""Read MUSES ZIP catalogs and the publisher license without decoding sensor data."""

import argparse
from collections import Counter
import hashlib
from pathlib import Path, PurePosixPath
import re
from zipfile import BadZipFile

from depthModelMax.v5.config import code_identity
from research_reset.architecture_v1.s12.probe import save
from research_reset.architecture_v1.s12.stream import SelectiveStore, read_member
from research_reset.prep.net import BudgetExceeded, RemoteZip, sha256_file
from .distribution_queue import verify_source


HERE = Path(__file__).resolve().parent
SCRATCH = HERE.parents[1]/'DepthModelMax_Research'/'.scratch'/'research_reset_extended'/'E054'
BASE = 'https://muses.ethz.ch/MUSES_packages/'
SIZES = {'frame_camera': 5_662_843_611, 'lidar': 2_338_314_695, 'gnss': 1_093_942}
SUFFIXES = {'frame_camera': 'png', 'lidar': 'bin', 'gnss': 'txt'}


def catalog(store, modality, result):
    url = BASE + f'{modality}_trainvaltest.zip'
    archive = RemoteZip(store, url)
    if archive.f.size != SIZES[modality]:
        raise ValueError(f'Unexpected publisher length for {modality}')
    suffix = SUFFIXES[modality]
    pattern = re.compile(rf'(REC\d+)_frame_(\d{{6}})_{modality}\.{suffix}')
    keys, metadata = set(), {}
    for info in archive.z.infolist():
        path = PurePosixPath(info.filename)
        parsed = pattern.fullmatch(path.name)
        if parsed:
            split, weather, light = path.parts[-4:-1]
            key = (split, weather, light, *parsed.groups())
            if split not in ('train', 'val', 'test') or key in keys:
                raise ValueError(f'Unexpected or repeated capture key: {info.filename}')
            keys.add(key)
        elif path.name.lower() in ('license.pdf', 'meta.json', 'calib.json'):
            metadata[path.name.lower()] = dict(member=info.filename, bytes=info.file_size, crc32=f'{info.CRC:08x}')
    if not keys:
        raise ValueError(f'No capture keys decoded for {modality}')
    result['packages'][modality] = dict(url=url, bytes=archive.f.size, capture_keys=len(keys), metadata=metadata)
    if modality == 'gnss':
        license_info = metadata['license.pdf']
        license_body = read_member(archive, license_info['member'], limit=500_000)
        if not license_body.startswith(b'%PDF-'):
            raise ValueError('Archive license is not a PDF')
        path = SCRATCH/'publisher-license.pdf'
        path.write_bytes(license_body)
        result['license'] = dict(path=str(path), sha256=hashlib.sha256(license_body).hexdigest())
    return keys


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    args = parser.parse_args(argv[1:])
    verify_source(args.snapshot)
    out = HERE/'experiments'/'E054'/'audit.json'
    if out.exists():
        raise FileExistsError('E054 already produced an index receipt')
    store = SelectiveStore(SCRATCH, 4_000_000)
    result = dict(source_sha256=sha256_file(args.snapshot), code_identity=code_identity(), packages={},
                  model_outputs=0, sensor_payloads_decoded=0)
    try:
        inventories = {key: catalog(store, key, result) for key in SIZES}
        shared = set.intersection(*inventories.values())
        counts = Counter(key[:3] for key in shared)
        result.update(status='matched_index', matched=len(shared),
                      unmatched={k:len(v-shared) for k,v in inventories.items()},
                      conditions=[dict(split=s, weather=w, light=l, samples=counts[s,w,l],
                                       sequences=len({k[3] for k in shared if k[:3] == (s,w,l)}))
                                  for s,w,l in sorted(counts)])
    except (OSError, ValueError, KeyError, BadZipFile, BudgetExceeded) as error:
        result.update(status='blocked', detail=str(error))
    save(out, dict(result, charged_bytes=store.state['bytes']))
    print(f'E054 {result["status"]}, {store.state["bytes"]:,} bytes', flush=True)
    return 0 if result['status'] == 'matched_index' else 2


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
