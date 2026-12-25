import json, collections, sys
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/code')
import c1_score as c1
R = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/results/r4_C1/runs/'
for s in c1.SETS + c1.FRESH:
    rows = [json.loads(l) for l in open(R+'b0/panel/'+s+'.jsonl')]
    v0 = [r for r in rows if r['v'] == 0]
    sites = collections.Counter(c1.site(s, r) for r in v0)
    print(s, len(rows), len(v0), 'sites', len(sites), 'keys', sorted(rows[0].keys())[:20], 'ex', v0[0]['id'], v0[0].get('scene'))
S = c1.rows([R+f'b{i}/gate.jsonl' for i in range(3)], lambda r: r['role'] == 'stop')
print({f: (len(v), len({r['site'] for r in v})) for f, v in S.items()}, c1.shift(S))
G = c1.rows([R+f'b{i}/gate.jsonl' for i in range(3)], lambda r: True)
print({f: (len(v), len({r['site'] for r in v})) for f, v in G.items()})
