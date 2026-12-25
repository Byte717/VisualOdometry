"""Leave-one-out words over 20 further sets of draws (rules scheme, seeds 1000..1019, 10,000 draws):
all seven sets for rows without own constants; KITTI and HAMMER for rows 2, 8, 9 (own constants)."""
import json, sys, time
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/D11_new/recompute/N6_S9_text')
from s9lib import SETS, Data, Engine
from run_all import build_rows, eval_row, jw, OUT


def main(argc, *argv):
    t0 = time.time(); d = Data(); R = build_rows(d.runs18); res = {}
    for sd in range(1000, 1020):
        en = Engine(d); D = d.draws('rules', sd, 10000); res[sd] = {}
        for r in sorted(R):
            sl = ['KITTI', 'HAMMER'] if r in (2, 8, 9) else SETS
            res[sd][r] = {}
            for s in sl:
                w, cls, vals = eval_row(en, R[r], D, [x for x in SETS if x != s])
                res[sd][r][s] = {'word': jw(w), 'changes': w != R[r]['stmt']}
        print('seed', sd, round(time.time() - t0, 1), 's', flush=True)
        json.dump(res, open(OUT + 'partC.json', 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
