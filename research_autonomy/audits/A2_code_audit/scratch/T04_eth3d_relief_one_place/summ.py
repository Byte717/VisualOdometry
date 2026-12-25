import json, sys
f = lambda v: '%.1f [%.1f, %.1f]' % tuple(v)
D = [json.load(open(p)) for p in sys.argv[1:]]
print('files', sys.argv[1:])
print('shift mean7', ' || '.join(f(d['shift']['mean7']['U'])+' / K '+f(d['shift']['mean7']['K']) for d in D))
cnt = [[0, 0, 0] for _ in D]
for m in D[0]['gain']:
    row = []
    for i, d in enumerate(D):
        o = d['gain'][m]['mean7']; s = []
        for j, k in enumerate(('U', 'Ushift', 'K')):
            if k in o: s.append(k+' '+f(o[k])); cnt[i][j] += o[k][1] > 0
        row.append('; '.join(s))
    print(f'{m:24s}', ' || '.join(row))
print('counts lower>0 (U, Ushift, K):', cnt)
