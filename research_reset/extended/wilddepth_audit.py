"""Read the first bounded tar headers from pinned public WildDepth records."""

import argparse
import itertools
from pathlib import Path
import tarfile

from depthModelMax.v5.config import code_identity
from research_reset.architecture_v1.s12.probe import save
from research_reset.architecture_v1.s12.stream import SelectiveStore
from research_reset.prep.net import BudgetExceeded, RangeFile, sha256_file
from .distribution_queue import verify_source


HERE = Path(__file__).resolve().parent
SCRATCH = HERE.parents[1] / 'DepthModelMax_Research' / '.scratch' / 'research_reset_extended' / 'E031'
SOURCES = {
    'Bubye_Valley': (19371340, 'zim_record1.tar', 41_928_099_840, '7bdc75f2e3e9d08f2cee800168128061'),
    'Longleat': (19152060, 'morphocam_record1.tar', 36_491_520_000, 'c83faa58bfa1c3016d78f0cecb0c17b3'),
}


def inspect(store, record, filename, length):
    url = f'https://zenodo.org/api/records/{record}/files/{filename}/content'
    source = RangeFile(store, url)
    if source.size != length:
        raise ValueError(f'Deposited length {source.size} differs from expected {length}')
    with tarfile.open(fileobj=source, mode='r:') as archive:
        headers = [dict(path=m.name, offset=m.offset, payload_offset=m.offset_data,
                        bytes=m.size, kind='file' if m.isfile() else 'other')
                   for m in itertools.islice(archive, 24)]
    return dict(status='readable_headers', members=headers)


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', required=True, type=Path)
    args = parser.parse_args(argv[1:])
    verify_source(args.snapshot)
    store = SelectiveStore(SCRATCH, 8_000_000)
    out = HERE/'experiments'/'E031'/'audit.json'
    if out.exists():
        raise FileExistsError('E031 already produced its evidence')
    result = dict(source_sha256=sha256_file(args.snapshot), code_identity=code_identity(),
                  role='audit_only', model_outputs=0, sites={})
    for site, (record, name, size, md5) in SOURCES.items():
        entry = dict(zenodo_record=record, archive=name, published_bytes=size, published_md5=md5,
                     license='CC-BY-4.0')
        try:
            entry.update(inspect(store, record, name, size))
        except (OSError, ValueError, BudgetExceeded, tarfile.TarError) as error:
            entry.update(status='archive_blocked', detail=str(error))
        result['sites'][site] = entry
        result['charged_bytes'] = store.state['bytes']
        save(out, result)
        print(f'{site}: {entry["status"]}, charged {store.state["bytes"]:,} bytes', flush=True)
    return 0 if all(s['status'] == 'readable_headers' for s in result['sites'].values()) else 2


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
