"""The table and the counts that the paper prints, from result/ and answers/. Written after the count; it changes no word.
usage: python table.py > result/table.txt"""
import csv
import json
import os

from count import SIDE, near

HERE = os.path.dirname(os.path.abspath(__file__)); S = {'NYUv2': .053, 'KITTI': .046, 'ETH3D': .041, 'iBims-1': .129, 'DDAD': .034, 'DIODE': .047, 'HAMMER': .149, 'ZEDD': .286, 'RELLIS-3D': .039, 'FIORD': .076}          # code/paper_numbers_3.out.txt, part A


def main(argc: int, *argv: str) -> int:
    js = lambda f: json.load(open(f'{HERE}/{f}')); W, W2, K, U, T = js('result/words.json'), js('result/words_second_count.json'), js('result/key.json'), {u['set']: u for u in js('units.json')}, {t['set']: t for t in js('shift_test.json')}
    A = [{r['number'].strip().zfill(3): r['verdict'].strip() for p in range(1, 6) for r in csv.DictReader(open(f'{HERE}/answers/{q}{p}.csv'))} for q in 'ab']; ans = lambda k: (A[0][k['r1']], A[1][k['r2']])
    X = [{r['number'].strip().zfill(3): r['side'].strip() for p in range(1, 6) for r in csv.DictReader(open(f'{HERE}/answers/{q}{p}.csv'))} for q in 'ab']; FOUND = lambda k, h: near(SIDE.get(X[h][k[f'r{h+1}']]), k['fault']['direction'])
    print('set | photos | right by both | cannot say by both | wrong by both | wrong by one, cannot say by the other | planted size 1 found, of 4 readings | double size, of 4 | common up-down move by program, px | half of size 1, px | word')
    for s, w in W.items():
        if s == 'notes':
            continue
        both = w['wrong_both_same_side']+w['wrong_both_other_sides']; assert w['right_both']+w['cannot_say_both']+both+w['wrong_one_only']+w['right_one_other_cannot_say'] == w['photos'] and not w['right_one_other_cannot_say'] and w['word'] == W2[s]['word']
        c = w['program_common_move']; print(f"{s} | {w['photos']} | {w['right_both']} | {w['cannot_say_both']} | {both} | {w['wrong_one_only']} | {w['found_size_1_of_4']} | {w['found_size_2_of_4']} | {'not used' if c is None else c} | {U[s]['unit']['turn']/2:.1f} | {w['word']}")
    R = [k for k in K if k['role'] == 'real' and k['set'] != 'made-up']; P = [k for k in K if k['role'] == 'plant' and k['set'] != 'made-up']; same = lambda q: sum(ans(k)[0] == ans(k)[1] for k in q)
    print(f"photos as filed {len(R)}, with a planted fault {len(P)}, made-up {len(K)-len(R)-len(P)}; the two readers gave the same verdict on {same(K)} of {len(K)} drawings: as filed {same(R)} of {len(R)}, planted {same(P)} of {len(P)}")
    M = [k for k in K if k['set'] == 'made-up']; print('made-up pictures called wrong:', [sum(ans(k)[i] == 'wrong' for k in M if k['role'] == 'real') for i in (0, 1)], 'of 8 exact,', [sum(ans(k)[i] == 'wrong' for k in M if k['role'] == 'plant') for i in (0, 1)], 'of 2 with a fault')
    f = lambda t: sum(W[s][f'found_size_{t}_of_4'] for s in S); print(f'planted faults found on photos, all sets: size 1 in {f(1)} of 40 readings, double size in {f(2)} of 40')
    hit = lambda k: [h for h in (0, 1) if ans(k)[h] == 'wrong' and FOUND(k, h)]; n = [len(hit(k)) for k in P]; print(f'planted faults on photos: found by both {n.count(2)}, by one {n.count(1)}, by neither {n.count(0)}')
    Z = [{r['number'].strip().zfill(3): r for p in range(1, 6) for r in csv.DictReader(open(f'{HERE}/answers/{q}{p}.csv'))} for q in 'ab']; px = lambda k, h: float(Z[h][k[f'r{h+1}']]['size'])/100*U[k['set']]['width']/9
    for k in [k for k in R if ans(k) == ('wrong', 'wrong')]+[k for k in P if k['set'] == 'FIORD' and ans(k) == ('wrong', 'wrong') and not hit(k)]:
        print(f"called wrong by both: {k['set']}, {'as published' if k['role'] == 'real' else 'planted '+{270: 'up', 90: 'down'}[k['fault']['direction']]}: sides", ', '.join(Z[h][k[f'r{h+1}']]['side'] for h in (0, 1)), f'; mean noted size {(px(k, 0)+px(k, 1))/2:.1f} px')
    print('noted over planted size, faults that move all points alike:', '; '.join(f"reader {q}: {n['found']} of {n['of']} found, {n['noted_over_planted']:.2f}" for q, n in zip('ab', W['notes']))); print('RELLIS-3D share by the noted sizes, first and second count:', *(f"{w['RELLIS-3D']['share']:.2f}" for w in (W, W2)))
    print('width of the photos, px:', ', '.join(f"{s} {U[s]['width']}" for s in S)); print('size 1 at the near quarter where near things move more, px:', ', '.join(f"{s} {U[s]['unit']['shift']}" for s in S))
    print('words in the second count (two doubtful answers as "cannot say"): the same on all ten sets'); print('RELLIS-3D, wrong by both in the second count:', W2['RELLIS-3D']['wrong_both_same_side']+W2['RELLIS-3D']['wrong_both_other_sides'], 'of 13')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
