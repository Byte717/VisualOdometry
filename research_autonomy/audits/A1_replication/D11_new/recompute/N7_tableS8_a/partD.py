# Line 737/739 counts: DDAD blocks vs scenes, drives by start times, NYUv2 blocks of 256.
import json
import numpy as np

ROOT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
HERE = ROOT + '/audits/A1_replication/D11_new/recompute/N7_tableS8_a'


def main(argc, *argv):
    z = np.load(ROOT + '/results/dimed_errors/errors_44runs.npz', allow_pickle=False)
    ds, fn = z['ds'], z['fn']
    out = {}
    # NYUv2 blocks
    nyu = np.array([int(x) for x in fn[ds == 'NYUv2']])
    out['nyu_photos'] = int(len(nyu))
    for b in (8, 16, 32, 64, 128, 256):
        out['nyu_blocks_%d' % b] = int(len(np.unique(nyu // b)))
    # DDAD
    sl = json.load(open(ROOT + '/experiments/X20_ddad_second_truth/scene_list.json'))['scenes']
    firsts = sorted((s['first'], s['scene']) for s in sl)
    dd = [str(x) for x in fn[ds == 'DDAD']]
    steps = np.array([int(x.split('/')[1]) for x in dd])

    def scene_of(step):
        sc = None
        for fst, name in firsts:
            if fst <= step:
                sc = name
        return sc
    scn = [scene_of(t) for t in steps]
    out['ddad_photos'] = len(dd)
    out['ddad_scenes_in_list'] = len(sl)
    out['ddad_scenes_with_our_photos'] = len(set(scn))
    # check against our_photos counts of the list
    cnt = {}
    for s in scn:
        cnt[s] = cnt.get(s, 0) + 1
    out['ddad_map_matches_our_photos'] = all(cnt.get(s['scene'], 0) == s['our_photos'] for s in sl)
    blk = steps // 80
    out['ddad_blocks_80'] = int(len(np.unique(blk)))
    per = {}
    for b, s in zip(blk, scn):
        per.setdefault(int(b), set()).add(s)
    k = [len(v) for v in per.values()]
    out['ddad_blocks_mixing'] = int(sum(1 for x in k if x > 1))
    out['ddad_scenes_per_block_hist'] = {str(n): int(sum(1 for x in k if x == n)) for n in sorted(set(k))}
    out['ddad_mixing_min'] = int(min(x for x in k if x > 1))
    out['ddad_mixing_max'] = int(max(k))
    # alternative: the duplicate photo val/001879/CAMERA_05 gets the scene of val/000148/CAMERA_05
    scn2 = list(scn)
    if 'val/001879/CAMERA_05' in dd and 'val/000148/CAMERA_05' in dd:
        scn2[dd.index('val/001879/CAMERA_05')] = scn[dd.index('val/000148/CAMERA_05')]
    per2 = {}
    for b, s in zip(blk, scn2):
        per2.setdefault(int(b), set()).add(s)
    out['ddad_blocks_mixing_dup_reassigned'] = int(sum(1 for v in per2.values() if len(v) > 1))
    # drives: scenes sorted by start; a new group when a scene starts more than 60 s after the end of all earlier ones
    sd = json.load(open(ROOT + '/experiments/X20_ddad_second_truth/scene_drives.json'))['scenes']
    sd = sorted(sd, key=lambda r: r['start'])
    groups = 0
    last_end = -1e18
    for r in sd:
        if r['start'] - last_end > 60:
            groups += 1
        last_end = max(last_end, r['end'])
    out['ddad_drives_rule'] = groups
    # alternative reading: start times at most 60 s apart (consecutive starts)
    g2 = 1
    for a, b in zip(sd, sd[1:]):
        if b['start'] - a['start'] > 60:
            g2 += 1
    out['ddad_drives_consecutive_starts_60s'] = g2
    out['ddad_drive_group_field_distinct'] = len(set(r['drive_group'] for r in sd))
    with open(HERE + '/partD.json', 'w') as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
