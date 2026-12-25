"""Alternative for the 'Draws' counts of the three edge rows: 100 independent seeds of this replicator
(scheme 'mine', 10,000 draws), share of seeds giving the statement's word for rows 9, 12, 15."""
import json, sys, time
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/D11_new/recompute/N6_S9_text')
from s9lib import SETS, Data, Engine
from run_all import build_rows, eval_row, jw, OUT


def main(argc, *argv):
    t0 = time.time(); d = Data(); R = build_rows(d.runs18); res = {}
    for sd in range(20001, 20101):
        en = Engine(d); D = d.draws('mine', sd, 10000); res[sd] = {}
        for r in (9, 12, 15, 7):
            w, cls, vals = eval_row(en, R[r], D, SETS)
            res[sd][r] = {'word': jw(w), 'eq_stmt': w == R[r]['stmt']}
        w, cls, vals = eval_row(en, R[7], D, [x for x in SETS if x != 'KITTI'])
        res[sd]['7noKITTI'] = {'word': jw(w)}
        w, cls, vals = eval_row(en, R[20], D, [x for x in SETS if x != 'HAMMER'])
        res[sd]['20noHAMMER'] = {'word': jw(w)}
        if sd % 10 == 0:
            print('seed', sd, round(time.time() - t0, 1), 's', flush=True)
            json.dump(res, open(OUT + 'partD.json', 'w'), indent=1)
    json.dump(res, open(OUT + 'partD.json', 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
