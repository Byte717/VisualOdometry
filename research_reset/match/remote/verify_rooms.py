"""Before a queue that trains on the rooms lists starts: every photo the lists name exists, and the list is the one the earlier runs used.

    python -m research_reset.match.remote.verify_rooms

Reads merged_train_20261230 (the lists every "rooms" run trains on) and checks, for ARKit and Hypersim, that each image and depth file
exists and is not empty, that the photo count and the hash of the sorted photo ids equal the ones recorded in its summary.json when
the lists were made, and that no photo is listed twice.  Exit 0 = safe to train; anything else prints what is wrong.  The contents of
files that were fetched again (the tilted-lens rooms) cannot be compared with the deleted ones: only their names, sizes > 0 and
the ids are checked.
"""
from __future__ import annotations

import hashlib
import json
import os

from research_reset.match import bench

MERGED = bench.REPO / 'DepthModelMax_Research/.scratch/merged_train_20261230'


def main(argc: int, *argv: str) -> int:
    summary = json.loads((MERGED / 'summary.json').read_text())
    bad = 0
    for source in ('arkit', 'hypersim'):
        rows = [json.loads(line) for line in (MERGED / source / 'frames.jsonl').read_text().splitlines() if line.strip()]
        ids = [r['id'] for r in rows]
        digest = hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest()
        missing = [r['id'] for r in rows if not all(os.path.isfile(r[k]) and os.path.getsize(r[k]) > 0 for k in ('image', 'depth'))]
        expect = summary[source]
        problems = []
        if len(ids) != len(set(ids)):
            problems.append('a photo is listed twice')
        if len(ids) != expect['photos']:
            problems.append('%d photos, the lists recorded %d' % (len(ids), expect['photos']))
        if digest != expect['ids_sha256']:
            problems.append('the id hash differs from the recorded one')
        if missing:
            problems.append('%d files missing or empty, first %s' % (len(missing), missing[:3]))
        print(json.dumps({'source': source, 'photos': len(ids), 'missing': len(missing), 'problems': problems}), flush=True)
        bad += bool(problems)
    print('ROOMS OK' if not bad else 'ROOMS CHECK FAILED', flush=True)
    return 1 if bad else 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
