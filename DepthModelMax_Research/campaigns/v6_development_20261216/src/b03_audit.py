"""Gate B audit: group disjointness across partitions, exact-duplicate images, exposure notes. Writes manifests/audit_v6_cohort.json."""
import collections
import hashlib
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
from depthModelMax.v6 import campaign as C, data as D  # noqa: E402
from depthModelMax.v5 import selection  # noqa: E402

R = D.manifest()
groups = collections.defaultdict(set)
for r in R:
    groups[r['bucket']].add((r['dataset'], r['group']))
overlap = {f'{a}&{b}': len(groups[a] & groups[b]) for a in groups for b in groups if a < b}
hashes = collections.defaultdict(list)
for r in R:
    hashes[hashlib.sha256((D.sample_dir(r) / f"{r['id']}.jpg").read_bytes()).hexdigest()].append((r['id'], r['bucket']))
dups = {h: v for h, v in hashes.items() if len(v) > 1}
cross = {h: v for h, v in dups.items() if len({b for _, b in v}) > 1}
try:
    selection.check_disjoint({b: {g for _, g in s} for b, s in groups.items()})
    disjoint_ok = True
except Exception as e:  # noqa
    disjoint_ok = repr(e)
audit = {'n_samples': len(R), 'buckets': {b: len(s) for b, s in groups.items()}, 'group_overlap_between_partitions': overlap,
         'selection.check_disjoint': disjoint_ok, 'exact_duplicate_rgb_groups': len(dups), 'exact_duplicates_across_partitions': len(cross),
         'frame_adjacency': 'AV2: 3 lidar sweeps per log at 20/50/80 % of a ~15 s log (>= 3 s apart) and always inside one partition; SUN RGB-D: single captures, '
                            'group = sensor/subset/date-hour proxy (b3do: each image its own group, scene identity UNKNOWN); adjacent captures of one room can '
                            'share a proxy group or, for b3do, be split across partitions (unknown).',
         'exposed_benchmarks_overlap': 'NYU Depth v2 (kv1/NYUdata) excluded by construction. No KITTI/DIODE/ETH3D/DDAD/etc. in this cohort. AV2 and SUN RGB-D are '
                                       'NEW TO THIS PROJECT; pretraining exposure of MoGe-2 / FoundationGeo / Depth Pro 2 to them is UNKNOWN (SUN RGB-D is a common '
                                       'training/eval set in the literature; FoundationGeo-type models may have seen it).',
         'locked_final': 'bucket rule assigns ~10 % of groups to `final`; none were fetched, cached, or evaluated.'}
C.save_json(C.CAMPAIGN / 'manifests' / 'audit_v6_cohort.json', audit)
print(audit)
