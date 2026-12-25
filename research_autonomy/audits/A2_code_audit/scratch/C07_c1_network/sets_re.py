import json, sys
RA='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, RA+'/reports'); sys.path.insert(0, RA+'/code')
import c1_sets
d = c1_sets.data(); s = json.load(open(RA+'/reports/figures/c1_sets.json'))
print('identical to stored c1_sets.json:', json.dumps(d, sort_keys=True) == json.dumps(s, sort_keys=True))
print({k: round(v['constant_alone'][0], 1) for k, v in d['sets'].items()})
print(d['averages']['Without KITTI'])
