import json, sys, os, csv
import numpy as np
X = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/X14_old_truth'
sys.path.insert(0, X)
import count as C
K = json.load(open(f'{X}/result/key.json'))
R = [C.table(','.join(f'{X}/answers/{q}{p}.csv' for p in range(1, 6))) for q in 'ab']
U = {r['set']: r for r in json.load(open(f'{X}/units.json'))}
T = {r['set']: r for r in json.load(open(f'{X}/shift_test.json'))}
prog = json.load(open(f'{X}/result/shift.json'))
o = C.judge(K, R, prog, U, T)
W = json.load(open(f'{X}/result/words.json'))
for s in o:
    a, b = o[s], W[s]
    diff = {k: (a[k], b[k]) for k in a if a[k] != b[k]}
    print(s, a['word'], 'DIFF' if diff else 'same', diff)
ans = lambda k: tuple(R[i][k[f'r{i+1}']] for i in (0, 1))
for k in K:
    if k['set'] == 'RELLIS-3D' and k['role'] == 'real':
        print('RELLIS real', k['id'], ans(k))
for k in K:
    if k['set'] == 'FIORD':
        print('FIORD', k['role'], k['fault'], ans(k))
# alternative share: size = mean of two notes, then share (the SPEC's words)
read, push = C.weigher('RELLIS-3D')
for k in K:
    if k['set'] == 'RELLIS-3D' and k['role'] == 'real':
        a = ans(k)
        if a[0][0] == a[1][0] == 'wrong' and C.near(a[0][1], a[1][1]):
            r = [read(*x[1:]) for x in a]
            xm = np.mean([x for x, _ in r])
            # share of the mean size, with each reader's side
            alt = [read(x[1], np.mean([y[2] for y in a]))[1] for x in a]
            print(k['id'], a, 'px', [round(x, 2) for x, _ in r], 'shares', [round(y, 3) for _, y in r], 'mean of shares', round(np.mean([y for _, y in r]), 3), 'share at mean size (each side)', [round(v, 3) for v in alt])
print('made-up:')
for k in K:
    if k['set'] == 'made-up':
        print(k['id'], k['role'], k['fault'], ans(k))
print('per reader, per planted fault:')
for s in ('KITTI', 'DDAD', 'RELLIS-3D', 'ETH3D', 'HAMMER', 'ZEDD', 'FIORD'):
    for k in K:
        if k['set'] == s and k['role'] == 'plant':
            a = ans(k); f = k['fault']
            print(s, f['kind'], f['times'], f['direction'], ['found' if x[0] == 'wrong' and C.near(x[1], f['direction']) else x[0] + ('' if x[1] is None else ' ' + str(x[1])) for x in a])
print('left-right share at size 1 (turn), and up-down share at size 1:')
for s in U:
    read, push = C.weigher(s); u1 = U[s]['unit']['turn']
    print(s, 'size1', u1, 'left-right share %.3f' % push(u1, 0), 'up-down share %.3f' % push(0, u1), 'units share', U[s].get('share'), 'along', U[s].get('along'))
print('second count (D134: reader a 069 and 044 as cannot say):')
R2 = [dict(R[0]), R[1]]; R2[0]['069'] = ('cannot say', None, None); R2[0]['044'] = ('cannot say', None, None)
o2 = C.judge(K, R2, prog, U, T); W2 = json.load(open(f'{X}/result/words_second_count.json'))
for s in o2:
    print(s, o2[s]['word'], 'same as stored' if all(o2[s][k] == W2[s][k] for k in o2[s]) else {k: (o2[s][k], W2[s][k]) for k in o2[s] if o2[s][k] != W2[s][k]})
print('which drawings:', [(k['set'], k['role'], k['id']) for k in K if k['r1'] in ('069', '044')])
