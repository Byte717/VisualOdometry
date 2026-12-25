"""DDAD: scenes of our 1000 photos, blocks (step // 80) that mix scenes, drives by start times."""
import csv, json, sys
import numpy as np
X20 = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/X20_ddad_second_truth/'


def main(argc, *argv):
    z = np.load('/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/results/dimed_errors/errors_44runs.npz')
    fns = [str(f) for f, s in zip(z['fn'], z['ds']) if s == 'DDAD']
    m = {r['frame_id']: r['scene_id'] for r in csv.DictReader(open(X20 + 'ddad_val_scene_map.csv'))}
    sl = json.load(open(X20 + 'scene_list.json'))['scenes']
    firsts = sorted((s['first'], s['scene']) for s in sl)

    def scene_by_list(fn):
        st = int(fn.split('/')[1])
        sc = None
        for f, s in firsts:
            if f <= st:
                sc = s
        return sc
    out = {}
    for name, fmap in [('csv', lambda f: m[f]), ('scene_list', scene_by_list)]:
        scenes = [fmap(f) for f in fns]
        blocks = {}
        for f, s in zip(fns, scenes):
            blocks.setdefault(int(f.split('/')[1]) // 80, set()).add(s)
        nmix = [len(v) for v in blocks.values()]
        out[name] = {'n_photos': len(fns), 'n_scenes': len(set(scenes)), 'n_blocks': len(blocks),
                     'n_blocks_mixing': sum(1 for k in nmix if k > 1), 'max_scenes_in_block': max(nmix),
                     'hist_scenes_per_block': {str(k): nmix.count(k) for k in sorted(set(nmix))}}
        out[name + '_scene_set'] = sorted(set(scenes))
    out['csv_vs_list_disagree'] = sum(1 for f in fns if m[f] != scene_by_list(f))
    # drives: per-scene start / end from scene_drives.json (raw per-scene fields only)
    sd = json.load(open(X20 + 'scene_drives.json'))['scenes']
    ours = set(out['csv_scene_set'])
    rows = sorted((s['start'], s['end'], s['scene']) for s in sd if s['scene'] in ours)
    groups = []
    last_end = -1e18
    for st, en, sc in rows:
        if st - last_end > 60.0:
            groups.append([sc])
        else:
            groups[-1].append(sc)
        last_end = max(last_end, en)
    # alternative rule: consecutive starts at most 60 s apart
    groups2 = []
    prev = None
    for st, en, sc in rows:
        if prev is None or st - prev > 60.0:
            groups2.append([sc])
        else:
            groups2[-1].append(sc)
        prev = st
    out['drives_rule_end'] = len(groups)
    out['drive_sizes_rule_end'] = sorted(len(g) for g in groups)
    out['drives_rule_starts_60s'] = len(groups2)
    out['n_scenes_with_times'] = len(rows)
    print(json.dumps({k: v for k, v in out.items() if not k.endswith('_scene_set')}, indent=1))
    json.dump(out, open('ddad_counts.json', 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
