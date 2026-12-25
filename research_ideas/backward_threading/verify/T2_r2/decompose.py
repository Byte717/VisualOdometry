"""Review round 2: HT6b = HT5 + (plain-param - plain-train), per seed (an identity). Paired CIs of the second
term on test, mlp64 planted and global, seeds 0-9 and 10-19. Read-only on the records.
Usage: cd verify/T2_r2 && ~/.venvs/orin/bin/python decompose.py > decompose.log"""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(ROOT), 'partition_gradient', 'code'))
import common as C  # noqa: E402


def main(argc: int, *argv: str) -> int:
    for phase in ('final', 'fresh'):
        rs = [json.loads(l) for p in glob.glob(os.path.join(ROOT, 'results', f't2_{phase}_mlp64_s*.jsonl'))
              for l in open(p) if l.strip()]
        for t in ('planted', 'global'):
            g = {a: {r['seed']: r for r in rs if r['task'] == t and r['arm'] == a}
                 for a in ('loop', 'plain-param', 'plain-train')}
            ss = sorted(g['loop'])
            d = [100 * (g['plain-param'][s]['test'] - g['plain-train'][s]['test']) for s in ss]
            ci = C.paired_ci(d)
            tr = [100 * (g['plain-train'][s]['train'] - g['plain-param'][s]['train']) for s in ss]
            print(f"{phase} {t}: plain-param - plain-train (test points) {ci['mean']:+.2f} [{ci['lo']:+.2f}, "
                  f"{ci['hi']:+.2f}] {ci['wins']}/{ci['n']}; plain-train - plain-param train accuracy "
                  f"{sum(tr) / len(tr):+.2f} points")
    print('EXIT=0')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
