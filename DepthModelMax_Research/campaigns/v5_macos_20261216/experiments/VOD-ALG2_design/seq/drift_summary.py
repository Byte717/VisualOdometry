import csv, sys
import numpy as np
def main(argc, *argv):
    for lab in argv[1:]:
        rows = list(csv.DictReader(open(f'out/drift_{lab}.csv')))
        B = 24
        inj = np.zeros(B); acc = np.zeros(B); den = np.zeros(B)
        for r in rows:
            k = int(r['block']) - 1
            inj[k] += float(r['inj']); acc[k] += float(r['acc']); den[k] += float(r['den'])
        cum = np.cumsum(inj)
        print(f'== {lab}: block, inj_rel, acc_rel, acc/cum_inj, acc_k/acc_(k-1) growth')
        for k in range(B):
            g = acc[k] / acc[k-1] if k else float('nan')
            print(f'{k+1:2d} inj {inj[k]/den[k]:.3e} acc {acc[k]/den[k]:.3e} amp {acc[k]/cum[k]:6.2f} growth {g:5.2f}')
        print('amplification at 24 (acc_24 / sum inj):', acc[-1] / cum[-1])
    return 0
if __name__ == '__main__':
    exit(main(len(sys.argv), *sys.argv))
