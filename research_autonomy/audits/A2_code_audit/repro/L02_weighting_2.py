"""L02_weighting_2: Table S6, last row 'MoGe-2, mean signed error on KITTI' (code/x16/same_photos.py:27) averages the 40 KITTI photos with photos equal.
Section 3.1 counts photos equally within a place and places within a set ('exceptions are named'; none is named for this row); every other number of Table S6,
the HAMMER signed mean of the same script (line 43) and S8's X17 paragraph on the same 40 photos (code/x17/judge.py, 'drives counted equally') count places/drives equally.
(a) original logic: same_photos.main, run unchanged, stdout captured; the KITTI values of its 'mean signed error' lines must equal the printed -.182 | -.097 | -.001 | -.080.
(b) fixed: the same arrays (same photo matching, same places pl from e28.read_public = KITTI drives), mean over places of the place means.
Read-only; no repo file is written. usage: python L02_weighting_2.py"""
import contextlib
import io
import json
import os
import re
import sys

import numpy as np

RA = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../..'))
sys.path.insert(0, f'{RA}/code/x16'); sys.path.insert(0, f'{RA}/code/x12')
import same_photos as SP  # noqa: E402
import e28_without_diode as D  # noqa: E402


def main(argc: int, *argv: str) -> int:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        SP.main(1, 'same_photos.py')
    out = buf.getvalue()
    stored = open(f'{RA}/experiments/X16_benchmark_cutouts/same_photos.out.txt').read()
    print('same_photos.main rerun equals the stored output (part without own cut-out runs):', out.strip() == stored.split('\nour own runs of MoGe-2')[0].strip())
    orig = {}
    for ln in out.splitlines():
        m = re.match(r'(camera unknown|true camera): .*KITTI \((\d+) photos, (\d+) places\) ([+-][\d.]+) \| ([+-][\d.]+) \|', ln)
        if m: orig[m[1]] = (m[2], m[3], m[4], m[5])
    print('\n(a) ORIGINAL LOGIC (same_photos.py:27, photos equal)')
    for c, v in orig.items(): print(f'   {c}: {v[0]} photos in {v[1]} places; cut (published) {v[2]} | uncut (ours) {v[3]}')
    printed = ('-0.182', '-0.097', '-0.001', '-0.080')
    got = (orig['camera unknown'][2], orig['camera unknown'][3], orig['true camera'][2], orig['true camera'][3])
    print('   paper Table S6: -.182 | -.097 | -.001 | -.080 ; reproduced:', ' | '.join(got), '; equal:', got == printed); assert got == printed

    # rebuild the same arrays as same_photos.main lines 20-25 (KITTI only)
    os.chdir(RA); E, ds, pl, own, _ = D.read_public(); z = np.load('results/dimed_errors/errors_44runs.npz'); fn = z['fn'].astype(str); at = {k: i for i, k in enumerate(zip(ds, fn))}
    man = json.load(open(SP.MAN))['domains']; src = {f'{d}_{e["index"]:03d}': (SP.SET[d], e['source']) for d in man for e in man[d]['entries']}
    rec = {m: {src[r['sample_id']]: r for r in map(json.loads, open(f'{SP.E020}{m}.jsonl'))} for m in SP.PAIR}
    keys = [k for k in rec['moge2_vitl'] if k in at and all(k in rec[m] for m in SP.PAIR)]
    s = np.array([k[0] for k in keys]); p = pl[[at[k] for k in keys]]; q = s == 'KITTI'
    res = {}
    for c, suf in (('U', ''), ('K', '_withK')):
        e1 = np.array([E['moge2_vitl_normal'+suf][at[k]] for k in keys])[q]; e2 = np.array([rec['moge2_vitl'][k]['full_'+c]['log_scale'] for k in keys])[q]; pk = p[q]
        pm = lambda x: np.mean([x[pk == u].mean() for u in np.unique(pk)])
        res[c] = (e1.mean(), e2.mean(), pm(e1), pm(e2), len(np.unique(pk)), q.sum())
    print('\n(b) FIXED (places = KITTI drives equal, as section 3.1 and the rest of Table S6)')
    print(f"   photos {res['U'][5]}, places {res['U'][4]}; drives with >1 photo: photo counts per drive {sorted(np.unique(p[q], return_counts=True)[1].tolist(), reverse=True)[:6]} ...")
    print(f"   photos equal (as printed): {res['U'][0]:+.3f} | {res['U'][1]:+.3f} | {res['K'][0]:+.3f} | {res['K'][1]:+.3f}")
    print(f"   places equal (fixed):      {res['U'][2]:+.3f} | {res['U'][3]:+.3f} | {res['K'][2]:+.3f} | {res['K'][3]:+.3f}")
    print(f"   implied cut minus uncut gap, photos equal: U {res['U'][0]-res['U'][1]:+.3f}, K {res['K'][0]-res['K'][1]:+.3f}; places equal: U {res['U'][2]-res['U'][3]:+.3f}, K {res['K'][2]-res['K'][3]:+.3f}")
    j = open(f'{RA}/experiments/X17_feeding_steps/judge.out.txt').read()
    for m in re.finditer(r'(camera unknown|true camera): mean signed error, old feeding ([+-][\d.]+), published feeding ([+-][\d.]+); gap ([+-][\d.]+)', j):
        print(f'   X17 judge.out.txt (drives equal, same 40 photos, printed in S8 "What does it"): {m[1]}: old (uncut) {m[2]}, published (cut) {m[3]}, gap {m[4]}')
    print('\nPRINTED -> CORRECTED: Table S6 last row -.182 | -.097 | -.001 | -.080  ->  '
          f"{res['U'][2]:+.3f} | {res['U'][3]:+.3f} | {res['K'][2]:+.3f} | {res['K'][3]:+.3f}  (the true-camera cut value changes sign)")
    print('No gain of Table S6 changes (they already count places equally).')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
