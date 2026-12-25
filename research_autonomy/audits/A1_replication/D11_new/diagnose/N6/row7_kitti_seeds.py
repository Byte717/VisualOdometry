"""Row 7 without KITTI over seeds 1000-1019 (rules scheme, 10,000 draws), X29 place order: lower ends of DPH and MA."""
import json
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verify_n6 import make_data, build_rows, eval_row, Engine, SETS, DPH, MA  # noqa: E402


def main(argc: int, *argv: str) -> int:
    out = {}
    for order in ('x29_string', 'numeric'):
        d = make_data(order); R = build_rows(d.runs18); sets = [x for x in SETS if x != 'KITTI']; o = {}
        for sd in range(1000, 1020):
            w, cls, vals = eval_row(Engine(d), R[7], d.draws('rules', sd, 10000), sets)
            o[sd] = {DPH: round(vals[DPH][0], 3), MA: round(vals[MA][0], 3)}
        out[order] = o
        print(order, 'DPH lo<=0:', sum(v[DPH] <= 0 for v in o.values()), 'MA lo<=0:', sum(v[MA] <= 0 for v in o.values()),
              'either:', sum(min(v.values()) <= 0 for v in o.values()), flush=True)
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'row7_kitti_seeds.json'), 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
