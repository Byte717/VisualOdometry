"""Counts of G07_network from raw records: gate.jsonl (roles), leaks.json (ids), the per-view
training index copied from iLab (/freespace/local/$USER/train/c1/*/index.jsonl -> ilab_index/),
panel files and the published per-photo file.

Drop rule (R4_final PROTOCOL Amendment 2): a view is dropped if frozen MoGe-2's aligned error
'al' >= .25 or |e| >= 1 (a factor e). Checked: it reproduces exactly which views of the check and
stop places are missing from gate.jsonl.
"""
import sys
import json
import collections
import numpy as np
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/recompute/G07_network')
from common import RA, HERE, SETS7

FILES = ['ark', 'av2', 'ca', 'hs', 'ms1', 'ms2', 'pi', 'ta']


def fam(p):
    return 'MetricScenes' if p.startswith('Metric') else p


def main(argc, *argv):
    out = {}
    G = [json.loads(l) for l in open(RA + 'results/r4_C1/runs/b0/gate.jsonl')]
    role = {(r['part'], r['scene']): r['role'] for r in G}
    present = set((r['part'], r['id'], r['v']) for r in G)
    I = []
    for f in FILES:
        I += [json.loads(l) for l in open(HERE + 'ilab_index/%s.index.jsonl' % f)]
    drop = lambda r: (r['al'] >= .25) or (abs(r['e']) >= 1)
    out['drop_rule_mismatch_vs_gate'] = sum(
        1 for r in I if role.get((r['family'], r['scene']), 'train') != 'train'
        and ((r['family'], r['id'], r['v']) in present) == drop(r))
    out['stop_places'] = len(set(k for k, v in role.items() if v == 'stop'))
    out['gate_places_by_family'] = dict(collections.Counter(fam(k[0]) for k, v in role.items() if v == 'gate'))
    out['families'] = sorted(set(fam(r['family']) for r in I))
    out['n_families'] = len(out['families'])
    # training places
    sc = collections.defaultdict(list)
    for r in I:
        sc[(r['family'], r['scene'])].append(r)
    tr = [k for k in sc if role.get(k, 'train') == 'train']
    out['train_places_raw'] = len(tr)
    out['train_places_with_kept_view'] = sum(1 for k in tr if any(not drop(r) for r in sc[k]))
    out['train_places_with_kept_full_view'] = sum(1 for k in tr if any((not drop(r)) and r['v'] == 0 for r in sc[k]))
    out['train_places_by_family_kept'] = dict(collections.Counter(fam(k[0]) for k in tr if any(not drop(r) for r in sc[k])))
    out['all_places_ark_av2'] = {f: len(set(r['scene'] for r in I if r['family'] == f)) for f in ['ARKitScenes', 'Argoverse2']}
    # views left out at check places (full views), per family
    share = {}
    for f in out['families']:
        for tag, rl, vs in [('gate_v0', ('gate',), (0,)), ('gate_all', ('gate',), (0, 1)),
                            ('heldout_v0', ('gate', 'stop'), (0,)), ('all_views_all_roles', ('gate', 'stop', 'train'), (0, 1))]:
            rr = [r for r in I if fam(r['family']) == f and role.get((r['family'], r['scene']), 'train') in rl and r['v'] in vs]
            share.setdefault(f, {})[tag] = 100.0 * sum(drop(r) for r in rr) / len(rr)
    out['share_views_left_out_pct'] = share
    counted = [f for f in out['families'] if out['gate_places_by_family'][f] > 1]
    out['counted_families'] = counted
    for tag in ['gate_v0', 'gate_all', 'heldout_v0', 'all_views_all_roles']:
        fams_any = [f for f in out['families'] if share[f][tag] > 0]
        fams_any_c = [f for f in counted if share[f][tag] > 0]
        out['families_with_left_out_' + tag] = fams_any
        out['families_with_left_out_counted_' + tag] = fams_any_c
    # leaks
    lk = json.load(open(RA + 'results/r4_C1/leaks.json'))
    out['n_leaks'] = len([k for k in lk if k != 'source'])
    out['av2_gate_drives'] = len(set(r['scene'] for r in G if r['family'] == 'Argoverse2' and r['role'] == 'gate'))
    out['av2_near_gate_drives'] = len(set(lk['Argoverse2_within_30m']['gate']))
    # benchmarks: photos of the published per-photo file missing from the panel
    z = np.load(RA + 'results/dimed_errors/errors_44runs.npz', allow_pickle=False)
    miss = {}
    for s in SETS7:
        pub = set(z['fn'][z['ds'] == s])
        pan = set(json.loads(l)['id'] for l in open(RA + 'results/r4_C1/runs/b0/panel/%s.jsonl' % s))
        miss[s] = len(pub - pan)
    out['benchmark_photos_missing_from_panel'] = miss
    out['benchmark_photos_missing_total'] = sum(miss.values())
    # Block D training places from R2 PROTOCOL Amendment 4 (453 ARKitScenes visits + 396 Argoverse 2 logs)
    out['blockD_train_places'] = 453 + 396
    json.dump(out, open(HERE + 'out_counts.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
