"""E9 built-in check 3: byte functions on hand-computed cases (bias and rank-metadata bytes included), widths of the
small rivals, the selection rule's tie order, and the mark function.

Run: cd code && OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python e9_test_bytes.py
Prints one line per check and 'ALL PASS' at the end; the exit code is 0 only if every check passes.
"""
import e7b_lib as E
import e8b_lib as Q
import e9_lib as L

FAILS = []


def check(name, got, want):
    ok = got == want
    print(('PASS ' if ok else 'FAIL ') + name + f': got {got}, want {want}', flush=True)
    if not ok:
        FAILS.append(name)


def main(argc: int, *argv: str) -> int:
    sh_d = E.mlp_shapes(64, [64] * 5, 10)
    sh_p = E.mlp_shapes(20, [64] * 5, 1)
    # shapes and budgets (E7b's definition)
    check('digits10 shapes', sh_d, [(64, 64)] * 5 + [(10, 64)])
    check('planted shapes', sh_p, [(64, 20)] + [(64, 64)] * 4 + [(1, 64)])
    check('digits10 weights', E.dense_weight_values(sh_d), 5 * 4096 + 640)  # 21120
    check('planted weights', E.dense_weight_values(sh_p), 1280 + 4 * 4096 + 64)  # 17728
    check('budget digits10 1/32', E.budget_bytes(sh_d, 1 / 32), 2640)  # 0.03125 x 84480
    check('budget digits10 0.05', E.budget_bytes(sh_d, 0.05), 4224)
    check('budget digits10 0.1', E.budget_bytes(sh_d, 0.1), 8448)
    check('budget planted 1/32', E.budget_bytes(sh_p, 1 / 32), 2216)  # floor(2216.0)
    check('budget planted 0.05', E.budget_bytes(sh_p, 0.05), 3545)  # floor(3545.6)
    check('budget planted 0.1', E.budget_bytes(sh_p, 0.1), 7091)  # floor(7091.2)
    # bias bytes: 4 x (5 x 64 + n_out)
    check('bias digits10', E.bias_bytes(sh_d), 4 * 330)
    check('bias planted', E.bias_bytes(sh_p), 4 * 321)
    # overheads per arm and accounting: (seed, bias counted, rank metadata counted)
    check('overheads W-q all digits10', L.arm_overheads(sh_d, 'W-q', 'all'), (0, 1320, 6))
    check('overheads seed-q all digits10', L.arm_overheads(sh_d, 'seed-q', 'all'), (8, 1320, 6))
    check('overheads seedA-q all planted', L.arm_overheads(sh_p, 'seedA-q', 'all'), (8, 1284, 6))
    check('overheads W-q weights', L.arm_overheads(sh_p, 'W-q', 'weights'), (0, 0, 0))
    check('overheads seed-q weights', L.arm_overheads(sh_p, 'seed-q', 'weights'), (8, 0, 0))
    # bytes left for factors
    check('avail seed-q all digits10 0.05', L.arm_avail(sh_d, 0.05, 'seed-q', 'all'), (4224, 8, 1320, 6, 2890))
    check('avail W-q all digits10 0.05', L.arm_avail(sh_d, 0.05, 'W-q', 'all'), (4224, 0, 1320, 6, 2898))
    check('avail seed-q weights digits10 0.05', L.arm_avail(sh_d, 0.05, 'seed-q', 'weights'), (4224, 8, 0, 0, 4216))
    check('avail W-q weights digits10 0.05', L.arm_avail(sh_d, 0.05, 'W-q', 'weights'), (4224, 0, 0, 0, 4224))
    check('avail seed-q all digits10 1/32', L.arm_avail(sh_d, 1 / 32, 'seed-q', 'all')[4], 2640 - 8 - 1320 - 6)
    check('avail seedA-q all planted 0.05', L.arm_avail(sh_p, 0.05, 'seedA-q', 'all')[4], 3545 - 8 - 1284 - 6)
    check('avail W-q all planted 1/32', L.arm_avail(sh_p, 1 / 32, 'W-q', 'all')[4], 2216 - 1284 - 6)
    check('avail seed-q weights equals E8b weights mode', L.arm_avail(sh_p, 0.1, 'seed-q', 'weights')[4],
          Q.avail_bytes(sh_p, 0.1, False)[2])
    # component bytes (E8b): 64 x 64 at b = 3 / 4 / 8 is 56 / 72 / 136; 10 x 64 at 4 bits 5 + 32 + 8 = 45
    check('factor bytes digits10 ranks 1 b4', L.factor_bytes(sh_d, [1] * 6, 4), 5 * 72 + 45)  # 405
    check('factor bytes digits10 ranks [2,1,0,0,0,3] b3', L.factor_bytes(sh_d, [2, 1, 0, 0, 0, 3], 3),
          3 * 56 + 3 * (4 + 24 + 8))  # 168 + 108 = 276
    # planted: 64 x 20 at 8 bits 64 + 20 + 8 = 92; 1 x 64 at 8 bits 1 + 64 + 8 = 73
    check('factor bytes planted [3,1,1,1,1,1] b8', L.factor_bytes(sh_p, [3, 1, 1, 1, 1, 1], 8), 3 * 92 + 4 * 136 + 73)
    check('arm bytes seed-q all digits10 ranks 1 b4', L.arm_bytes(sh_d, [1] * 6, 4, 'seed-q', 'all'), 405 + 8 + 1320 + 6)
    check('arm bytes W-q all digits10 ranks 1 b4', L.arm_bytes(sh_d, [1] * 6, 4, 'W-q', 'all'), 405 + 1320 + 6)
    check('arm bytes seed-q weights digits10 ranks 1 b4', L.arm_bytes(sh_d, [1] * 6, 4, 'seed-q', 'weights'), 413)
    check('arm bytes W-q weights digits10 ranks 1 b4', L.arm_bytes(sh_d, [1] * 6, 4, 'W-q', 'weights'), 405)
    check('arm bytes seedA-q all planted [3,1,1,1,1,1] b8',
          L.arm_bytes(sh_p, [3, 1, 1, 1, 1, 1], 8, 'seedA-q', 'all'), 893 + 8 + 1284 + 6)
    # small rivals: digits10 width w: weights 64w + 4w^2 + 10w, biases 5w + 10, rows 5w + 10
    check('small weights digits10 w9', L.small_bytes(64, 10, 9, 'small', 'weights'), 4 * (576 + 324 + 90))  # 3960
    check('small all digits10 w9', L.small_bytes(64, 10, 9, 'small', 'all'), 3960 + 4 * 55)  # 4180
    check('small all digits10 w10', L.small_bytes(64, 10, 10, 'small', 'all'), 4 * (640 + 400 + 100) + 4 * 60)  # 4800
    check('small-q8 weights digits10 w22', L.small_bytes(64, 10, 22, 'small-q8', 'weights'),
          (1408 + 1936 + 220) + 4 * 120)  # 4044, E7b's
    check('small-q8 all digits10 w20', L.small_bytes(64, 10, 20, 'small-q8', 'all'),
          (1280 + 1600 + 200) + 4 * 110 + 4 * 110)  # 3960
    check('small-q8 all digits10 w21', L.small_bytes(64, 10, 21, 'small-q8', 'all'),
          (1344 + 1764 + 210) + 8 * 115)  # 4238 > 4224
    # planted width w: weights 20w + 4w^2 + w, rows 5w + 1
    check('small weights planted w12', L.small_bytes(20, 1, 12, 'small', 'weights'), 4 * (240 + 576 + 12))  # 3312
    check('small all planted w12', L.small_bytes(20, 1, 12, 'small', 'all'), 3312 + 4 * 61)  # 3556 > 3545
    check('small all planted w11', L.small_bytes(20, 1, 11, 'small', 'all'), 4 * (220 + 484 + 11) + 4 * 56)  # 3084
    check('small-q8 weights planted w25', L.small_bytes(20, 1, 25, 'small-q8', 'weights'), 3025 + 4 * 126)  # 3529
    check('small-q8 all planted w23', L.small_bytes(20, 1, 23, 'small-q8', 'all'), 2599 + 8 * 116)  # 3527
    check('small-q8 all planted w24', L.small_bytes(20, 1, 24, 'small-q8', 'all'), 2808 + 8 * 121)  # 3776
    # widths: hand-computed above
    check('width small all digits10 0.05', L.small_width(64, 10, 4224, 'small', 'all'), 9)
    check('width small weights digits10 0.05', L.small_width(64, 10, 4224, 'small', 'weights'), 9)
    check('width small-q8 weights digits10 0.05', L.small_width(64, 10, 4224, 'small-q8', 'weights'), 22)
    check('width small-q8 all digits10 0.05', L.small_width(64, 10, 4224, 'small-q8', 'all'), 20)
    check('width small all planted 0.05', L.small_width(20, 1, 3545, 'small', 'all'), 11)
    check('width small weights planted 0.05', L.small_width(20, 1, 3545, 'small', 'weights'), 12)
    check('width small-q8 weights planted 0.05', L.small_width(20, 1, 3545, 'small-q8', 'weights'), 25)
    check('width small-q8 all planted 0.05', L.small_width(20, 1, 3545, 'small-q8', 'all'), 23)
    # weights accounting widths equal E7b's at every beta (both tasks' shapes)
    for d_in, n_out, sh in ((64, 10, sh_d), (20, 1, sh_p)):
        for beta in E.BETAS:
            bud = E.budget_bytes(sh, beta)
            check(f'E7b width small d{d_in} beta {beta}', L.small_width(d_in, n_out, bud, 'small', 'weights'),
                  E.small_dense_width(d_in, n_out, bud))
            check(f'E7b width small-q8 d{d_in} beta {beta}', L.small_width(d_in, n_out, bud, 'small-q8', 'weights'),
                  E.small_dense_q8_width(d_in, n_out, bud))
            check(f'E7b bytes small-q8 d{d_in} beta {beta}',
                  L.small_bytes(d_in, n_out, E.small_dense_q8_width(d_in, n_out, bud), 'small-q8', 'weights'),
                  E.small_dense_q8_bytes(d_in, n_out, E.small_dense_q8_width(d_in, n_out, bud)))
            for kind in L.KINDS:
                for acct in L.ACCTS:
                    w = L.small_width(d_in, n_out, bud, kind, acct)
                    ok = L.small_bytes(d_in, n_out, w, kind, acct) <= bud < L.small_bytes(d_in, n_out, w + 1, kind,
                                                                                         acct)
                    check(f'width is the largest that fits d{d_in} {beta} {kind} {acct}', ok, True)
    # params of a small net: weights + biases
    check('params digits10 w9', L.small_params(64, 10, 9), 990 + 55)
    # selection: count first, then smaller lambda, then fewer bytes, then order
    c = [dict(count=10, lam=1e-2, bytes=100, order=0, mean_val=0.5, n='a'),
         dict(count=10, lam=0.0, bytes=200, order=5, mean_val=0.5, n='b'),
         dict(count=10, lam=0.0, bytes=150, order=7, mean_val=0.5, n='c'),
         dict(count=10, lam=0.0, bytes=150, order=6, mean_val=0.5, n='d'),
         dict(count=9, lam=0.0, bytes=1, order=0, mean_val=0.45, n='e')]
    check('tie order', [x['n'] for x in L.rank_configs(c)], ['d', 'c', 'b', 'a', 'e'])
    p, ru, gap, near = L.pick_with_runner(c)
    check('pick and runner', (p['n'], ru['n'], gap, near), ('d', 'c', 0.0, True))
    c2 = [dict(arm='seed-q', lam=0.0, b=4, count=10, bytes=1, order=4, mean_val=0.9),
          dict(arm='seedA-q', lam=0.0, b=4, count=10, bytes=1, order=7, mean_val=0.9),
          dict(arm='W-q', lam=0.0, b=4, count=9, bytes=1, order=1, mean_val=0.8985)]
    p, ru, gap, near = L.pick_with_runner(c2, same=L.comp_identical)
    check('runner skips the identical seedA-q at lambda 0', (p['arm'], ru['arm'], round(gap, 6), near),
          ('seed-q', 'W-q', 0.15, False))
    check('count_of', L.count_of(0.9303621053695679, 359), 334)
    # marks
    check('mark WORKS', L.mark(dict(mean=0.6, lo=0.1, hi=1.0)), 'WORKS')
    check('mark FAILS', L.mark(dict(mean=0.1, lo=-0.2, hi=0.4)), 'FAILS')
    check('mark HURTS', L.mark(dict(mean=-0.6, lo=-1.0, hi=-0.1)), 'FAILS, HURTS')
    check('mark UNCLEAR', L.mark(dict(mean=0.4, lo=-0.1, hi=0.9)), 'UNCLEAR')
    check('mark UNCLEAR (mean >= 0.5, CI lower <= 0)', L.mark(dict(mean=0.7, lo=0.0, hi=1.2)), 'UNCLEAR')
    print('ALL PASS' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}', flush=True)
    return 0 if not FAILS else 1


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
