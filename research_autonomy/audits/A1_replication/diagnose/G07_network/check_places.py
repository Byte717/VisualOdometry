"""Diagnosis of L263.1 / L316.1 (2,295 training places) and L478.4/.5/.w2 (7 to 11% of views left out, three families).

Re-implements, without importing torch, the site logic of research_autonomy/code/train_c1.py: load() (drop rule
al >= .25 or |e| >= 1), fam() (MetricScenes-photo and -video form ONE family 'MetricScenes'), roles() (sites keyed by
(family group, scene), ordered by sha256('c1:<family>:<scene>'), first 10% gate, next 6% stop, rest train).
Reads the iLab index copy the replicator made (recompute/G07_network/ilab_index/*.index.jsonl).
"""
import collections
import hashlib
import json
import sys

A1 = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/'
RA = A1 + '../../'
IDX = A1 + 'recompute/G07_network/ilab_index/'
FILES = ['ark', 'av2', 'ca', 'hs', 'ms1', 'ms2', 'pi', 'ta']
GROUP = {'MetricScenes-photo': ('MetricScenes', 2), 'MetricScenes-video': ('MetricScenes', 1)}


def fam(r):
    return GROUP.get(r['family'], (r['family'], 1))[0]


def roles(rows):
    S = collections.defaultdict(set)
    for r in rows:
        S[fam(r)].add(r['scene'])
    o = {}
    for f, s in S.items():
        q = sorted(s, key=lambda x: hashlib.sha256(f'c1:{f}:{x}'.encode()).hexdigest())
        a = max(1, round(.10 * len(q)))
        b = max(1, round(.06 * len(q)))
        o.update({(f, x): 'gate' if i < a else 'stop' if i < a + b else 'train' for i, x in enumerate(q)})
    return o


def main(argc, *argv):
    I = []
    for f in FILES:
        I += [json.loads(l) for l in open(IDX + f + '.index.jsonl')]
    drop = lambda r: r['al'] >= .25 or abs(r['e']) >= 1
    R = [r for r in I if not drop(r)]
    ro = roles(R)
    out = {}
    out['views_before_drops'] = len(I)
    out['views_dropped_by_family'] = dict(collections.Counter(fam(r) for r in I if drop(r)))
    out['views_before_by_family'] = dict(collections.Counter(fam(r) for r in I))
    out['sites_by_family_source_method'] = {f: dict(collections.Counter(v for (g, _), v in ro.items() if g == f)) for f in sorted({g for g, _ in ro})}
    out['sites_total_by_role_source_method'] = dict(collections.Counter(ro.values()))
    # agreement of these roles with the roles stored in gate.jsonl
    G = [json.loads(l) for l in open(RA + 'results/r4_C1/runs/b0/gate.jsonl')]
    st = {(r['family'], r['scene']): r['role'] for r in G}
    out['gate_jsonl_sites_vs_recomputed_roles_mismatch'] = sum(1 for k, v in st.items() if ro.get(k) != v)
    out['gate_jsonl_sites'] = len(st)
    # replicator's key: (part, scene): MetricScenes scenes in both parts
    ms_photo = {r['scene'] for r in R if r['family'] == 'MetricScenes-photo'}
    ms_video = {r['scene'] for r in R if r['family'] == 'MetricScenes-video'}
    both = ms_photo & ms_video
    out['MetricScenes_scenes_in_both_parts_after_drop'] = len(both)
    out['MetricScenes_scenes_in_both_parts_roles'] = dict(collections.Counter(ro[('MetricScenes', s)] for s in both))
    part_keys_train = {(r['family'], r['scene']) for r in R if ro[(fam(r), r['scene'])] == 'train'}
    out['train_sites_keyed_by_part_scene'] = len(part_keys_train)
    # shares of views left out (dropped), per family, under several readings
    allrole = {}
    for r in I:   # role of a dropped view = role of its site if the site survives; else 'train' (site absent)
        allrole[id(r)] = ro.get((fam(r), r['scene']), 'none')
    sh = {}
    for f in sorted({fam(r) for r in I}):
        rr = [r for r in I if fam(r) == f]
        sh[f] = {
            'all_views_all_roles': 100 * sum(map(drop, rr)) / len(rr),
            'gate_full_views': (lambda q: 100 * sum(map(drop, q)) / len(q) if q else None)([r for r in rr if allrole[id(r)] == 'gate' and r['v'] == 0]),
            'gate_all_views': (lambda q: 100 * sum(map(drop, q)) / len(q) if q else None)([r for r in rr if allrole[id(r)] == 'gate']),
            'gate_stop_full_views': (lambda q: 100 * sum(map(drop, q)) / len(q) if q else None)([r for r in rr if allrole[id(r)] in ('gate', 'stop') and r['v'] == 0]),
            'stop_full_views': (lambda q: 100 * sum(map(drop, q)) / len(q) if q else None)([r for r in rr if allrole[id(r)] == 'stop' and r['v'] == 0]),
            'views_in_sites_lost_entirely': sum(1 for r in rr if allrole[id(r)] == 'none'),
        }
    out['share_left_out_pct'] = sh
    csv = open(RA + 'reports/c1_training_data.csv').read().splitlines()
    out['csv_shares_dropped_over_before_pct'] = {l.split(',')[0]: round(100 * int(l.split(',')[2]) / int(l.split(',')[1]), 2) for l in csv[1:]}
    json.dump(out, open(A1 + 'diagnose/G07_network/out_check_places.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
