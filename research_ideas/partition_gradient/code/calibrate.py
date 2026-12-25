"""Calibration: how fast the weak base reaches 80% val, where full training ends, and time per step."""
import sys
import time

import common as C


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    rec = C.Recorder('calibrate', [__file__, C.__file__])
    cfgs = [('planted', [32, 32], 0.05), ('global', [32, 32], 0.05), ('digits2', [16], 0.02),
            ('digits10', [64, 64, 64, 64, 64], 0.05)]
    for task, widths, lr in cfgs:
        for seed in range(2):
            D = C.TASKS[task](seed)
            m = C.MLP(D['d_in'], widths, D['n_out'], seed=seed)
            t0 = time.time()
            steps80, acc80 = C.train_to_target(m, D, 0.80, lr=lr, seed=seed, max_steps=6000)
            t80 = time.time() - t0
            m2 = C.MLP(D['d_in'], widths, D['n_out'], seed=seed)
            b = C.Batches(len(D['Xtr']), 64, seed)
            curve = []
            t0 = time.time()
            for k in range(8):
                C.sgd_steps(m2, D['Xtr'], D['ytr'], D['n_out'], b, 500, lr)
                curve.append(round(C.evaluate(m2, D['Xva'], D['yva'], D['n_out'])[0], 4))
            t4k = time.time() - t0
            rec.write(task=task, seed=seed, widths=widths, lr=lr, steps_to_80=steps80, acc_at_stop=acc80,
                      val_curve_per500=curve, sec_per_1k_steps=round(t4k / 4, 3), params=C.n_params(m2))
            print(task, seed, 'steps80', steps80, 'curve', curve, 'sec/1k', round(t4k / 4, 2), flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
