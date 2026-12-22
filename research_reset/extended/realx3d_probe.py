"""Bounded RealX3D TAR prefix audit; this does not stage a training cohort."""

import io
from pathlib import Path, PurePosixPath
import tarfile
import zlib

import cv2
import numpy as np

from depthModelMax.v5.config import code_identity
from research_reset.architecture_v1.s12.probe import save
from research_reset.architecture_v1.s12.stream import SelectiveStore
from research_reset.prep.net import sha256_file


HERE = Path(__file__).resolve().parent
SCRATCH = HERE.parents[1] / 'DepthModelMax_Research' / '.scratch' / 'research_reset_extended' / 'realx3d'
REVISION = '64e24d43fcb8cc7ee5ebdb8d5ecf2980c36b431f'
BASE = f'https://huggingface.co/datasets/ToferFish/RealX3D/resolve/{REVISION}/data_4/'
SIZES = {'mild': 854_392_279, 'strong': 843_458_798}
PREFIX = 4_194_304


def members(blob, limit=32 * 1024**2):
    data = zlib.decompressobj(31).decompress(blob, limit)
    complete = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:') as archive:
        try:
            for member in archive:
                path = PurePosixPath(member.name)
                if path.is_absolute() or '..' in path.parts:
                    raise ValueError('Unsafe member path in official archive')
                end = member.offset_data + member.size
                if end > len(data):
                    break
                if member.isfile():
                    complete[str(path)] = (member.offset_data, end)
        except tarfile.ReadError as error:
            if str(error) != 'unexpected end of data':
                raise
    return data, complete


def compare_cameras(contents):
    import json

    records = {}
    for level, (data, files, _) in contents.items():
        manifests = {}
        for name, (begin, end) in files.items():
            if not PurePosixPath(name).name.startswith('transforms_') or not name.endswith('.json'):
                continue
            key = '/'.join(PurePosixPath(name).parts[-2:])
            manifests[key] = json.loads(data[begin:end])
        records[level] = manifests
    comparisons = {}
    intrinsics = ('w', 'h', 'fl_x', 'fl_y', 'cx', 'cy', 'k1', 'k2', 'k3', 'k4', 'p1', 'p2')
    for key in sorted(set(records['mild']) & set(records['strong'])):
        a, b = (records[level][key] for level in ('mild', 'strong'))
        x, y = ({frame['file_path']: np.array(frame['transform_matrix']) for frame in r['frames']} for r in (a, b))
        paths = sorted(set(x) & set(y))
        comparisons[key] = dict(mild_views=len(x), strong_views=len(y), matched_pose_names=len(paths),
                                max_pose_difference=max(float(abs(x[p] - y[p]).max()) for p in paths) if paths else None,
                                intrinsics_equal=all(a.get(k) == b.get(k) for k in intrinsics),
                                quarter_grid=[a['h'], a['w']])
    return comparisons


def main(argc: int, *argv: str) -> int:
    store = SelectiveStore(SCRATCH, 10_000_000)
    summaries, contents = {}, {}
    for level, total in SIZES.items():
        path = SCRATCH / f'{level}.prefix'
        source = BASE + f'data4_defocus_{level}.tar.gz'
        if not path.exists():
            if store.size_of(source) != total:
                raise ValueError('Archive size differs from frozen index')
            body = store.get_range(source, 0, PREFIX)
            temp = path.with_suffix('.part')
            temp.write_bytes(body)
            temp.replace(path)
        blob = path.read_bytes()
        if len(blob) != PREFIX:
            raise ValueError('Unexpected size of cached archive prefix')
        data, files = members(blob)
        rgb = {}
        for name in files:
            parts = PurePosixPath(name).parts
            if len(parts) >= 3 and parts[-1].lower().endswith(('.jpg', '.jpeg')) and parts[-2] in ('train', 'val', 'test'):
                rgb['/'.join(parts[-3:])] = name
        summaries[level] = dict(source=source, archive_bytes=total, fetched_prefix_bytes=len(blob),
                                local_name=path.name, prefix_sha256=sha256_file(path), members=len(files),
                                rgb_members=len(rgb), first_members=list(files)[:10],
                                known_scenes=sorted({name.split('/')[0] for name in rgb}),
                                camera_manifests=[k for k in files if 'transforms_' in k])
        contents[level] = data, files, rgb
    paired = sorted(set(contents['mild'][2]) & set(contents['strong'][2]))
    example = {}
    if paired:
        for level, (data, files, rgb) in contents.items():
            start, end = files[rgb[paired[0]]]
            image = cv2.imdecode(np.frombuffer(data[start:end], np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f'Decode failed in complete member for {level}')
            example[level] = list(image.shape)
    result = dict(status='complete', role='archive_audit_only', source_revision=REVISION,
                  code_identity=code_identity(), script_sha256=sha256_file(Path(__file__)),
                  archives=summaries, matched_rgb_names=len(paired), first_decoded_pair=paired[0] if paired else None,
                  first_pair_shapes=example, camera_manifest_comparisons=compare_cameras(contents),
                  charged_bytes=store.state['bytes'])
    save(HERE / 'experiments' / 'E007' / 'audit.json', result)
    print(result, flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
