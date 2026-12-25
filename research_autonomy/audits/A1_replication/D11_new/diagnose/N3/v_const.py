"""M273.5/.6: the constant as the source computes it (code/c1_score.py shift(), rows() keeps v == 0 only), and the replicator's reading (v = 0 and 1).
usage: OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I -B v_const.py"""
import collections
import json
import os
import sys

RA = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../../../..'))
sys.path.insert(0, f'{RA}/code')
import c1_score as C  # noqa: E402  read-only


def main(argc: int, *argv: str) -> int:
    runs = [f'{RA}/results/r4_C1/runs/b{i}' for i in range(3)]
    T = C.rows([f'{d}/gate.jsonl' for d in runs], lambda r: r['role'] == 'stop')
    k = C.shift(T)
    places = sum(len({r['site'] for r in R}) for R in T.values())
    stored = json.load(open(f'{RA}/results/r4_C1/verdict.json'))['shift']
    # replicator's reading: both stored views; one view = one row, same weights rule (families equal, sites equal, rows equal in a site)
    allv = collections.defaultdict(list)
    for r in map(json.loads, open(f'{runs[0]}/gate.jsonl')):
        if r['role'] == 'stop':
            allv[r['family']].append(dict(id=(r['id'], r['v']), site=C.site(r['family'], r), old=r['e_old']))
    k01 = C.shift(allv)
    out = dict(source_shift_v0=k, verdict_json_shift=stored, equal=abs(k-stored) < 1e-12, stop_places=places, stop_photos_v0=sum(len(R) for R in T.values()),
               families=sorted(T), shift_v0_and_v1=k01, rows_v0_and_v1=sum(len(R) for R in allv.values()))
    print(json.dumps(out, indent=1)); json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'v_const.out.json'), 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
