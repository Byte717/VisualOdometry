"""LS2 sensitivity at PU1's units (UNITS_NOTE.md): NYUv2's primary cells with the place labels swapped; ls2.py itself unchanged. CPU only.
usage (from research_autonomy/): ~/.venvs/orin/bin/python -I experiments/LS2_truthfree_channel/units_sens.py ROOM_IDS_JSON > experiments/LS2_truthfree_channel/units_sens.out.txt"""
import hashlib
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ls2                                                                  # noqa: E402

ROOM_SHA = '6598677c305a580ee49b6d2a25854d705cd414de04fb8d7810f317b00bf7bd4b'  # PU1 registered/r0.json, commit cc44a8d
UNITS = [('paper (index // 8)', 8), ('real rooms', 'rooms'), ('2x (index // 16)', 16), ('4x (index // 32)', 32), ('B* (index // 256)', 256)]


def nyu_number(name: str) -> int:                                           # as PU1's pu_lib.nyu_number
    return int(re.findall(r'\d+', name)[-1])


def main(argc: int, *argv: str) -> int:
    if argc < 2:
        print('usage: units_sens.py ROOM_IDS_JSON'); return 2
    if hashlib.sha256(open(argv[1], 'rb').read()).hexdigest() != ROOM_SHA:
        raise SystemExit('room-id file is not the one PU1 registered')
    d = json.load(open(argv[1])); rooms = dict(zip(d['photos'], d['room_id']))
    orig = ls2.stores(); P, ds, pl, fn, R = orig; k = np.flatnonzero(ds == 'NYUv2'); num = np.array([nyu_number(f) for f in fn[k]])
    if sorted(rooms) != sorted(num.tolist()) or len(num) != 654:
        raise SystemExit('room ids do not hold exactly our 654 NYUv2 photos')
    reg = {c['feeding']: c for c in json.load(open(os.path.join(HERE, 'ls2.json')))['cells'] if c['set'] == 'NYUv2' and c['centring'] == 'calib'}
    ddad = [c for c in json.load(open(os.path.join(HERE, 'ls2.json')))['cells'] if c['set'] == 'DDAD']
    print("LS2 sensitivity: NYUv2 at PU1's units (commit cc44a8d). Primary cells (calib centring = set centring on NYUv2), registered controls, seed and redraws; DDAD as registered.")
    rows = []
    for name, u in UNITS:
        lab = np.array([f'room{rooms[n]:04d}' if u == 'rooms' else str(n // u) for n in num])
        if u == 8:                                                          # identity: same partition as the stored places
            a, b = np.unique(pl[k], return_inverse=True)[1], np.unique(lab, return_inverse=True)[1]
            if not np.array_equal(a, b):
                raise SystemExit('paper unit does not reproduce the stored NYUv2 places')
        pl2 = pl.astype(object).copy(); pl2[k] = lab
        ls2.stores = lambda pl2=pl2: (P, ds, pl2, fn, R)
        rng = np.random.default_rng(ls2.SEED); cells = []
        for feeding in ('cut', 'whole'):
            c = ls2.cell('NYUv2', feeding, 'calib', rng); cells.append(c)
            if u == 8:
                bad = [q for q in c['point'] if abs(c['point'][q]-reg[feeding]['point'][q]) > 1e-12]
                if bad:
                    raise SystemExit(f'paper unit does not reproduce the registered points: {bad}')
        m = ls2.marks(cells+ddad); ny = m['per set']['NYUv2']
        print(f'\n{name}: {cells[0]["places"]} places')
        for c in cells:
            p, ci = c['point'], c['ci']; ctl = c['controls']
            print(f"  {c['feeding']:5s} N {p['N']:+.5f} [{ci['N'][0]:+.5f}, {ci['N'][1]:+.5f}]  Ncc {p['Ncc']:+.5f} [{ci['Ncc'][0]:+.5f}, {ci['Ncc'][1]:+.5f}]"
                  f"  F_pure {p['F_pure']:+.3f} [{ci['F_pure'][0]:+.3f}, {ci['F_pure'][1]:+.3f}]  F_id {p['F_id']:+.3f} [{ci['F_id'][0]:+.3f}, {ci['F_id'][1]:+.3f}]")
            print('        controls:', json.dumps(ctl) if isinstance(ctl, dict) else ctl)
        print('  NYUv2 mark:', json.dumps(ny), '| word with DDAD as registered:', m['word'])
        rows.append({'unit': name, 'cells': cells, 'NYUv2': ny, 'word': m['word']})
    json.dump(rows, open(os.path.join(HERE, 'units_sens.json'), 'w'), indent=1, default=float)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
