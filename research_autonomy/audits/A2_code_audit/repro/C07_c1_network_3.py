"""C07_c1_network candidate 3: 'In three families the held-out places leave out the views on which MoGe-2 is worst (7 to 11% of the views)' (PAPER_DRAFT S3, N284).
The number is copied from PROTOCOL.md Amendment 5; context/driver/X3_ideas.md calls it a share of the GATE views.
(a) shares over ALL views of a family (train+stop+gate) from reports/c1_training_data.csv (the only stored drop counts);
(b) what gate.jsonl can say about gate views: frames with one of two views missing give only a lower bound,
    since a frame whose two views are both dropped leaves no trace; full views (v0) present per family.
What cannot be done here: the gate-only share, which needs per-role drop counts from the targets index.jsonl files on the cluster."""
import collections
import csv
import json
import os

RA = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def main(argc: int, *argv: str) -> int:
    print('(a) all views, train_c1.load rule (al >= .25 or |e| >= 1):')
    for r in csv.DictReader(open(f'{RA}/reports/c1_training_data.csv')):
        n, d = int(r['views_before_drops']), int(r['views_dropped'])
        print('    %-34s %5d of %5d = %5.2f%%' % (r['family'], d, n, 100*d/n))
    R = [json.loads(x) for x in open(f'{RA}/results/r4_C1/runs/b0/gate.jsonl')]
    F = collections.defaultdict(lambda: collections.defaultdict(set))
    for r in R:
        F[r['family'], r['role']][r['id']].add(r['v'])
    print('(b) gate.jsonl, role gate: frames, one view missing, lower bound of the dropped share of views')
    for f in ('MetricScenes', 'PanoInfinigen', 'TartanAirV2'):
        v = F[f, 'gate']; one = sum(len(x) == 1 for x in v.values()); v0miss = sum(x == {1} for x in v.values())
        print('    %-14s frames %4d, views %4d, frames with one view missing %3d -> >= %.1f%% of views; full views missing in surviving frames %d -> >= %.1f%% of full views'
              % (f, len(v), sum(len(x) for x in v.values()), one, 100*one/(2*len(v)), v0miss, 100*v0miss/len(v)))
    print('    an upper bound needs the number of gate frames before drops, which is not stored')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
