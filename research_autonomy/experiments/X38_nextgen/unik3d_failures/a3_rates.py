"""Failure rates of unik3d_U by source, stratum and EXIF field of view, over every photo of its done shards. CPU, json members only."""
import collections
import json
import sys


def main(argc: int, *argv: str) -> int:
    ng, code = argv[1], argv[2]
    sys.path.insert(0, f'{code}/nextgen'); import shards
    ld = shards.label_dir(ng, 'unik3d', 'U'); done = shards.read_done(ld); f = shards.read_failures(ld)
    nv = {(int(r['shard']), r['key']) for r in f if r['reason'].startswith('no valid pixel')}; fv = {(int(r['shard']), r['key']) for r in f if r['reason'].startswith('field of view')}
    tot, bad, badf = collections.Counter(), collections.Counter(), collections.Counter()
    for s in sorted(done):
        im = shards.ImageShard(shards.image_shard(ng, s))
        for k in im.keys():
            m = json.loads(im.read(f'{k}.json')); fe = m.get('fov_x_exif')
            fb = 'none' if fe is None else '<15' if fe < 15 else '15-30' if fe < 30 else '30-50' if fe < 50 else '>=50'
            for g in (('src', m.get('source')), ('stratum', f'{m.get("source")}/{m.get("stratum")}'), ('exif_fov', fb), ('shards', '0-59' if s < 60 else '60-95' if s < 900000 else 'dev')):
                tot[g] += 1; bad[g] += (s, k) in nv; badf[g] += (s, k) in fv
        im.close()
    for g in sorted(tot):
        print(g, 'photos', tot[g], 'no_valid', bad[g], f'{100*bad[g]/tot[g]:.2f}%', 'fov>180', badf[g], flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
