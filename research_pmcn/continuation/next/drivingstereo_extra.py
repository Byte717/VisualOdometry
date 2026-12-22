"""Stage the two unused official DrivingStereo test routes without touching H53."""

from hashlib import sha256
import json
from urllib.parse import urlparse

from ..run import RUNS, save
from .drivingstereo import ANCHORS, OUT as ORIGINAL, ROUTES as ORIGINAL_ROUTES
from .drivingstereo import acquire, read_drivingstereo

OUT = RUNS/'fresh_drivingstereo_extra_v1'
ROUTES = ('2018-08-07-13-46-08','2018-10-11-16-03-19')
CAP = 22_000_000


def stage():
    original = ORIGINAL/'manifest.json'
    untouched = sha256(original.read_bytes()).hexdigest()
    if set(ROUTES) & set(ORIGINAL_ROUTES):
        raise ValueError('Follow-up routes intersect the original confirmation')
    checks = json.loads((OUT/'official_range_preflight.json').read_text())
    publisher = json.loads((OUT/'publisher_members.json').read_text())
    wanted = {f'test/half-size/{kind}/{route}.zip' for route in ROUTES
              for kind in ('left-image','depth-map','disparity-map')}
    sources = {row['path']:row['download_url'] for row in publisher['matches'] if row['path'] in wanted}
    if set(sources)!=wanted or any(not checks[p]['ready'] for p in sources):
        raise ValueError('The official archives did not clear the range preflight')
    if any(urlparse(url).hostname!='drive.usercontent.google.com' or urlparse(url).scheme!='https'
           for url in sources.values()):
        raise ValueError('Unexpected original archive source')
    spec = dict(routes=list(ROUTES), anchors=list(ANCHORS), byte_cap=CAP, archive_sources=sources,
                original_manifest_sha256=untouched, publisher_index_sha256=publisher['sha256'],
                mechanism='Use the frozen H14 readout exactly once on prospective separate routes.')
    path = OUT/'acquisition_protocol.json'
    if path.is_file() and json.loads(path.read_text())!=spec:
        raise ValueError('The prospective DrivingStereo protocol changed')
    if not path.is_file():
        save(path,spec)
    acquire(directory=OUT,routes=ROUTES,sources=sources,cap=CAP)
    if sha256(original.read_bytes()).hexdigest()!=untouched:
        raise ValueError('Original DrivingStereo confirmation changed')


def read_extra():
    return read_drivingstereo(directory=OUT,routes=ROUTES)


def main(argc: int, *argv: str) -> int:
    if argc!=1:
        raise ValueError('Use the frozen supplementary DrivingStereo protocol')
    stage()
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
