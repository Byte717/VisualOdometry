"""Copy the selected photos (jpg + json) out of the image shards into DIR/photos."""
import json
import os
import sys


def main(argc: int, *argv: str) -> int:
    ng, code, d = argv[1], argv[2], argv[3]
    sys.path.insert(0, f'{code}/nextgen'); import shards
    sel = json.load(open(f'{d}/a2_sel.json')); os.makedirs(f'{d}/photos', exist_ok=True); n = 0
    for s in sorted({r['shard'] for r in sel}):
        im = shards.ImageShard(shards.image_shard(ng, s))
        for r in sel:
            if r['shard'] == s:
                for ext in ('jpg', 'json'):
                    with open(f'{d}/photos/{r["key"]}.{ext}', 'wb') as f:
                        f.write(im.read(f'{r["key"]}.{ext}'))
                n += 1
        im.close()
    print('copied', n, flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
