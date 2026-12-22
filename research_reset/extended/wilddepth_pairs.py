"""Find and verify one public WildDepth RGB/depth pair per audit snippet."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile
import time

import cv2
import numpy as np

from depthModelMax.v5.config import code_identity
from research_reset.architecture_v1.s12.probe import save
from research_reset.architecture_v1.s12.stream import SelectiveStore
from research_reset.prep.net import BudgetExceeded, sha256_file
from .distribution_queue import verify_source
from .wilddepth_audit import HERE, SCRATCH, SOURCES


BLOCK = 512
WINDOW = 1_572_864
CODECS = {'Bubye_Valley': ('donkey_1', .01), 'Longleat': ('July07/grysbok_1', .001)}


def headers(body, start, length):
    """Return real TAR headers, rejecting incidental magic strings inside payloads."""
    for offset in range(0, len(body)-BLOCK+1, BLOCK):
        if body[offset+257:offset+262] != b'ustar':
            continue
        try:
            member = tarfile.TarInfo.frombuf(body[offset:offset+BLOCK], 'utf-8', 'strict')
        except (tarfile.HeaderError, UnicodeError):
            continue
        path = PurePosixPath(member.name)
        address = start+offset
        if (not path.is_absolute() and '..' not in path.parts and member.size >= 0
                and address+BLOCK+member.size <= length and (member.isfile() or member.isdir())):
            yield address, member


def read_pair(store, site, audit):
    record, name, length, _ = SOURCES[site]
    snippet, unit = CODECS[site]
    url = f'https://zenodo.org/api/records/{record}/files/{name}/content'
    if audit['zenodo_record'] != record or store.size_of(url) != length:
        raise ValueError('Unexpected archive identity')
    rgb_dir = f'{snippet}/rgb/'
    rgb = {PurePosixPath(m['path']).stem: m for m in audit['members'] if m['path'].startswith(rgb_dir)}
    low = max(m['offset'] for m in rgb.values())
    high = None
    probes = []
    deadline = time.monotonic()+110

    def body(start, size):
        if time.monotonic() >= deadline:
            raise TimeoutError('Reached site search time bound')
        return store.get_range(url, start, start+size)

    def probe(start):
        found = list(headers(body(start, WINDOW), start, length))
        if not found:
            return None
        offset, member = found[0]
        probes.append(dict(offset=offset, path=member.name))
        return offset, member.name.startswith(rgb_dir)

    for power in range(10):
        observed = probe((8 << 20)*2**power)
        if observed is None:
            continue
        offset, inside_rgb = observed
        if inside_rgb:
            low = max(low, offset)
        else:
            high = offset
            break
    if high is None or high <= low:
        return dict(status='unresolved_rgb_bracket', probes=probes)
    while high-low > 4*WINDOW:
        middle = ((low+high)//(2*BLOCK))*BLOCK
        observed = probe(middle)
        if observed is None:
            # A large intervening member can hide a header. Keep the bound open.
            observed = probe(middle-WINDOW)
        if observed is None or not low < observed[0] < high:
            return dict(status='unresolved_rgb_transition', probes=probes)
        offset, inside_rgb = observed
        if inside_rgb:
            low = offset
        else:
            high = offset

    depth_dir = f'{snippet}/depthm/'
    offset = low
    for _ in range(48):
        parsed = list(headers(body(offset, BLOCK), offset, length))
        if len(parsed) != 1:
            return dict(status='unresolved_header', offset=offset, probes=probes)
        _, member = parsed[0]
        payload = offset+BLOCK
        offset = payload + ((member.size+BLOCK-1)//BLOCK)*BLOCK
        stem = PurePosixPath(member.name).stem
        if member.name.startswith(depth_dir) and member.name.endswith('.png') and stem in rgb:
            return decode(body, rgb[stem], payload, member, unit, probes)
        if not member.name.startswith(f'{snippet}/'):
            break
    return dict(status='no_exact_pair_in_bounded_walk', probes=probes)


def decode(body, rgb, payload, member, unit, probes):
    if not 0 < member.size < 3_000_000 or not 0 < rgb['bytes'] < 3_000_000:
        raise ValueError('Pair exceeds the per-asset cap')
    image = body(rgb['payload_offset'], rgb['bytes'])
    raster = body(payload, member.size)
    color = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
    codes = cv2.imdecode(np.frombuffer(raster, np.uint8), cv2.IMREAD_UNCHANGED)
    if (color is None or codes is None or color.shape != (1080, 1920, 3)
            or codes.shape != (1080, 1920) or codes.dtype != np.uint16):
        raise ValueError('Named pair does not match the released raster or depth type')
    positive = codes[codes > 0]
    if len(positive) == 0:
        raise ValueError('Paired raster has no positive reference support')
    axis = (0, 5, 10, 20, 30, 50, float('inf'))
    counts = np.histogram(positive*unit, bins=axis)[0]
    return dict(status='decoded_named_pair', rgb=dict(rgb, sha256=hashlib.sha256(image).hexdigest()),
                depth=dict(path=member.name, bytes=member.size, payload_offset=payload,
                           sha256=hashlib.sha256(raster).hexdigest()),
                raster_shape=list(codes.shape), metres_per_code=unit, projected_convention='unverified',
                positive_pixels=len(positive), saturated_pixels=int((positive == 65535).sum()),
                bins_m=[0, 5, 10, 20, 30, 50, None], code_value_bin_counts=counts.tolist(),
                median_code_metres=float(np.median(positive)*unit), probes=probes)


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    args = parser.parse_args(argv[1:])
    verify_source(args.snapshot)
    cv2.setNumThreads(1)
    origin = HERE/'experiments'/'E031'/'audit.json'
    audit = json.loads(origin.read_text())
    out = HERE/'experiments'/'E051'/'audit.json'
    if out.exists():
        raise FileExistsError('E051 already audited the pinned records')
    store = SelectiveStore(SCRATCH.with_name('E051'), 110_000_000)
    result = dict(code_identity=code_identity(), source_sha256=sha256_file(args.snapshot),
                  prior_audit_sha256=sha256_file(origin), role='audit_only', model_outputs=0, sites={})
    for site in SOURCES:
        start = store.state['bytes']
        try:
            entry = read_pair(store, site, audit['sites'][site])
        except (OSError, ValueError, BudgetExceeded, cv2.error) as error:
            entry = dict(status='blocked', detail=str(error))
        result['sites'][site] = dict(entry, charged_bytes=store.state['bytes']-start)
        result['charged_bytes'] = store.state['bytes']
        save(out, result)
        print(f'E051 {site}: {entry["status"]}, cumulative {store.state["bytes"]:,} bytes', flush=True)
    return 0 if all(s['status'] == 'decoded_named_pair' for s in result['sites'].values()) else 2


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
