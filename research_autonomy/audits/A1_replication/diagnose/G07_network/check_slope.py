"""Diagnosis of L499.3 (slope .48 inside data sets at the check places).

1. Runs the project's own audit (research_autonomy/code/c1_audit.py, imported read-only) on the stored gate.jsonl of the three
   starts, as results/r4_C1/audit.json was made: expect within_family slope .4834.
2. Re-runs it with places keyed (part, scene) instead of scene, the replicator's keying: MetricScenes photo and video places
   that share a scene name become two places.
"""
import collections
import json
import sys

RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/'
sys.path.insert(0, RA + 'code')
import numpy as np  # noqa: E402
import c1_audit  # noqa: E402
import c1_score as c  # noqa: E402

RUNS = [RA + 'results/r4_C1/runs/%s' % b for b in ('b0', 'b1', 'b2')]


def main(argc, *argv):
    out = {}
    G = c.rows([f'{d}/gate.jsonl' for d in RUNS], lambda r: r['role'] == 'gate')
    out['gate_sites_per_family_source'] = {f: len({r['site'] for r in R}) for f, R in G.items()}
    a = c1_audit.audit(G, draws=10)
    out['source_method_within_family'] = a['within_family']
    out['source_method_family_average'] = a['family_average']
    out['stored_audit_json_within_family'] = json.load(open(RA + 'results/r4_C1/audit.json'))['gate']['within_family']
    # replicator's keying: (part, scene)
    part = {}
    for r in map(json.loads, open(RUNS[0] + '/gate.jsonl')):
        if r['v'] == 0 and r['role'] == 'gate':
            part[(r['family'], r['id'])] = r['part']
    G2 = {f: [dict(r, site=part[(f, r['id'])] + '|' + r['site']) for r in R] for f, R in G.items()}
    out['gate_sites_per_family_part_scene'] = {f: len({r['site'] for r in R}) for f, R in G2.items()}
    a2 = c1_audit.audit(G2, draws=10)
    out['part_scene_keying_within_family'] = a2['within_family']
    # MetricScenes scenes present in both parts at the check places
    ms = collections.defaultdict(set)
    for r in G['MetricScenes']:
        ms[r['site']].add(part[('MetricScenes', r['id'])])
    out['MetricScenes_check_scenes_in_both_parts'] = sorted(s for s, p in ms.items() if len(p) > 1)
    json.dump(out, open(RA + 'audits/A1_replication/diagnose/G07_network/out_check_slope.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
