"""Applies Amendment 3's exclusions to the C1 training families. Writes <out>/<key>/index.jsonl and <out>/<key>/files.txt (frames kept), prints counts.
usage: python c1_data.py <train dir> <ms within.jsonl> <out dir>"""
import collections
import json
import multiprocessing as mp
import os
import sys

import numpy as np

DROP = {'hs': {'ai_039_010', 'ai_021_010'}, 'ta': {'OldIndustrialCity', 'SoulCity'}}      # by scene
PHOTO = {'ms_146', 'ms_042', 'ms_366', 'ms_300'}                                             # MetricScenes photo folders


def med(p):
    d = np.load(p)['depth']; return float(np.median(d[d > 0]))


def main(argc, *argv):
    src, within, out = argv[1:4]; bad = {r['folder'] for r in map(json.loads, open(within)) if abs(r['e']) > .2}
    for k in ('ca', 'hs', 'pi', 'ta', 'ms'):
        R = [json.loads(x) for x in open(f'{src}/{k}/index.jsonl')]; why = collections.Counter(); keep = []
        if k == 'ms':
            with mp.Pool(16) as pool:
                z = dict(zip([r['id'] for r in R], pool.map(med, [f"{src}/ms/{r['npz']}" for r in R], 32)))
        for r in R:
            f = r['id'].split('/')[0]; v = r['family'] == 'MetricScenes-video'; w = 'scene' if r['scene'] in DROP.get(k, ()) else 'photo folder' if f in PHOTO else 'video inconsistent' if v and f in bad else 'video far' if k == 'ms' and v and z[r['id']] >= 10 else None
            if w:
                why[w] += 1
            else:
                keep.append(r)
        os.makedirs(f'{out}/{k}', exist_ok=True); open(f'{out}/{k}/index.jsonl', 'w').writelines(json.dumps(r)+'\n' for r in keep); open(f'{out}/{k}/files.txt', 'w').writelines(r['npz']+'\n' for r in keep)
        print(k, 'kept', len(keep), 'of', len(R), 'sites', {f: len({r['scene'] for r in keep if r['family'] == f}) for f in sorted({r['family'] for r in keep})}, 'left out', dict(why), flush=True)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
