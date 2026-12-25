"""Alternative for L261.w1: one benchmark left out, LOBO constants refitted inside each draw."""
import sys
import json
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/recompute/G07_network')
from common import HERE, SETS7, load_published, SetData
from lobo import lobo_refit


def main(argc, *argv):
    pub = load_published('moge2')
    E = {s: pub[s]['e'] for s in SETS7}
    SD = {s: SetData(pub[s]['places']) for s in SETS7}
    out = {}
    for x in SETS7:
        out[x] = lobo_refit(E, SD, [s for s in SETS7 if s != x])
    out['count_not_shown_other_than_DIODE'] = sum(1 for x in SETS7 if x != 'DIODE' and out[x]['lo'] <= 0)
    json.dump(out, open(HERE + 'out_lobo_drop_refit.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
