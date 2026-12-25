"""E4 for the CNN under the time budget (the shared machine made one CNN fine-tuning run take ~4 s).

Same code path as e4_allocate.py (run_one), with three declared reductions (deviations from the SPEC):
  - 3 random allocations instead of 10 (control arm, mean over the draws);
  - final seeds 0-5 (6 seeds) instead of 0-9;
  - fine-tuning lr = the CNN's training lr (0.01), NOT tuned on the tuning seeds (the MLPs' tuning picked
    lr_train for one net and lr_train/3 for two; lr_train/10 was never picked).
Rows go to results/e4_allocate.jsonl with kind='arm', split='final', and note='cnn_reduced'.
"""
import time

import common as C
import e3_importance as E3
import e4_allocate as E4

NET = 'cnn_digits10'
N_RANDOM_CNN = 3
LR_FT = 0.01


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    seeds = tuple(int(s) for s in argv[1].split(',')) if argc > 1 else tuple(range(6))
    E4.N_RANDOM = N_RANDOM_CNN  # allocations() reads this module global at call time
    rec = C.Recorder('verify_E34_r1', [__file__, E4.__file__, E3.__file__, C.__file__])
    assert E3.read_choice()[NET]['lr'] == LR_FT
    for seed in seeds:
        t0 = time.time()
        E4.run_one(NET, seed, LR_FT, read_test=True, rec=rec,
                   extra={'split': 'final', 'note': 'cnn_reduced', 'n_random': N_RANDOM_CNN})
        print(f'{NET} seed {seed} done {time.time() - t0:.1f}s', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
