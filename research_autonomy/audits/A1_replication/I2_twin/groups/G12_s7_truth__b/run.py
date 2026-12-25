"""Pinned twin of A1 task G12_s7_truth__b: s7_counts -> s7_outcome -> along_interp -> assemble."""
import argparse
import json
import os
import sys
import types


def _load(name, preset=None):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), name + '.py')
    mod = types.ModuleType(name)
    mod.__file__ = path
    mod.__dict__.update(preset or {})
    sys.modules[name] = mod
    exec(compile(open(path).read(), path, 'exec'), mod.__dict__)
    return mod


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser()
    for a in ('--root', '--bundle', '--out'):
        ap.add_argument(a, required=True)
    args = ap.parse_args(argv[1:])
    x14 = os.path.join(os.path.abspath(args.root), 'research_autonomy/experiments/X14_old_truth')
    out = os.path.abspath(args.out)
    work = os.path.join(out, 'work')
    os.makedirs(work, exist_ok=True)
    c = _load('s7_counts')
    c.ROOT, c.OUT = x14, work
    c.main()
    o = _load('s7_outcome')
    o.OUT = work
    o.main()
    al = _load('along_interp')
    al.ROOT, al.OUT = x14, work
    al.main()
    a = _load('assemble', {'HERE': work, 'X14': x14})
    with open(os.path.join(out, 'recomputed.json'), 'w') as f:
        json.dump({'group': 'G12_s7_truth', 'task': 'G12_s7_truth__b', 'items': a.items}, f, indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
