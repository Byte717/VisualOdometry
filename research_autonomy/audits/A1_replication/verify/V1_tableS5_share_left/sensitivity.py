"""Sensitivity of the DDAD / iBims-1 cells: per-camera breakdown, 'middle photo' read as the photo of median turn,
weighting by camera instead of by photo, and the three panel sets (ZEDD, RELLIS-3D, FIORD) for completeness.
Uses verify_shares.py (same folder). usage: python sensitivity.py"""
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import verify_shares as V  # noqa: E402

PANEL = f'{V.RA}/audits/A1_replication/recompute/G09_s8_cuts__a/ilab/panel_K.jsonl'


def main(argc: int, *argv: str) -> int:
    Ks = defaultdict(list)
    for ln in open(V.TSV):
        path, js = ln.rstrip('\n').split('\t'); s = path.split('/')[1]
        if s == 'ETH3D' and any(x in path for x in V.LOCKED): continue
        Ks[s].append(json.dumps(json.loads(js)['intrinsics']))
    out = {}
    for s in ('DDAD', 'iBims-1'):
        cnt = Counter(Ks[s]); per = {k: V.shares(np.array(json.loads(k), dtype=np.float32), V.ASPECT[s]) for k in cnt}
        rows = sorted(((per[k]['turn'], per[k]['pixel'], per[k]['mixed'], per[k]['turned_plane'], cnt[k]) for k in cnt))
        print(f'{s}: per camera, sorted by turn: turn | pixel % | source mixed % | turned-plane % | photos')
        for r in rows: print(f'  {r[0]:.3f} | {100*r[1]:.2f} | {100*r[2]:.2f} | {100*r[3]:.2f} | {r[4]}')
        photos = [r for r in rows for _ in range(r[4])]; n = len(photos)
        turns = np.array([p[0] for p in photos]); mid = np.argsort(turns)[[(n-1)//2, n//2]]
        by_turn = [photos[i] for i in mid]
        cam_med = float(np.median([r[1] for r in rows]))
        print(f'  photo(s) of median turn: pixel {[round(100*p[1], 2) for p in by_turn]}, mixed {[round(100*p[2], 2) for p in by_turn]}')
        print(f'  median over cameras (each camera once): pixel {100*cam_med:.2f}; median over photos: pixel {100*np.median([p[1] for p in photos]):.2f}, mixed {100*np.median([p[2] for p in photos]):.2f}')
        print(f'  share of photos whose pixel share rounds to 84 (DDAD) / 91 (iBims-1) or more: {np.mean([round(100*p[1]) >= (84 if s=="DDAD" else 91) for p in photos]):.3f}')
        out[s] = dict(per_camera=rows, median_turn_photo_pixel=[p[1] for p in by_turn], median_over_cameras_pixel=cam_med)
    print('panels (target shape = the photo itself, as code/x16/cutouts.py does):')
    fam = defaultdict(list)
    for r in map(json.loads, open(PANEL)): fam[r['family']].append(r)
    for f, rs in fam.items():
        vals = []
        for r in rs:
            H, W = r['hw']; K = np.array(r['K'], float); K[0] /= W; K[1] /= H
            vals.append(V.shares(K.astype(np.float32), W / H))
        med = {k: float(np.median([v[k] for v in vals])) for k in ('turn', 'mixed', 'pixel', 'turned_plane', 'solid')}
        out[f] = dict(photos=len(rs), median=med)
        print(f"  {f}: {len(rs)} photos | turn {med['turn']:.2f} | mixed {100*med['mixed']:.2f} | pixel {100*med['pixel']:.2f} | turned-plane {100*med['turned_plane']:.2f} | solid {100*med['solid']:.2f}")
    json.dump(out, open(f'{HERE}/sensitivity.json', 'w'), indent=1, default=float)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
