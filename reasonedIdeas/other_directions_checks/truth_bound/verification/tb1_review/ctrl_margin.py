import csv, numpy as np, collections
P='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/reasonedIdeas/other_directions_checks/truth_bound/controls.csv'
d=collections.defaultdict(list)
for r in csv.DictReader(open(P)):
    d[r['set']].append((float(r['planted_sd']), float(r['U']), int(r['covered'])))
for s,v in d.items():
    a=np.array(v); ratio=a[:,1]/a[:,0]
    print(f"{s}: n={len(a)} covered={int(a[:,2].sum())} U/planted min {ratio.min():.2f} 1% {np.percentile(ratio,1):.2f} median {np.median(ratio):.2f}; planted sd mean {a[:,0].mean():.4f}; U mean {a[:,1].mean():.4f}")
