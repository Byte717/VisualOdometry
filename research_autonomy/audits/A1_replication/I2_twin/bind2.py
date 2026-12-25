"""A1-I2: complete the binding of the frozen A1 rows to a new draft with quote bindings.

usage: python -I bind2.py NEW_PAPER AUTO_LIST.json OUT_LIST.json BINDINGS.jsonl [BINDINGS2.jsonl ...]
AUTO_LIST.json comes from rebind.py. A binding line is {"row", "status": found|removed|unclear, "quote", "point",
"lo", "hi", "note"}. A 'found' binding is accepted only if its quote occurs exactly once in the new draft (HTML comments
removed) and every printed string it gives (point, lo, hi) occurs inside the quote. Accepted rows get the printed
values; 'removed' rows get kind 'GONE'; anything else stays kind 'U'. On a later draft, rerun rebind.py and this
program with the same bindings: quotes that no longer match are listed for rebinding."""
import json
import os
import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('xn', os.path.join(os.path.dirname(HERE), 'tools', 'extract_numbers.py'))
xn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(xn)


def main(argc: int, *argv: str) -> int:
    paper, auto, out = argv[1:4]
    text = '\n'.join(xn.strip_comments(open(paper, encoding='utf-8').read().split('\n')))
    B = {}
    for f in argv[4:]:
        for ln in open(f, encoding='utf-8'):
            if ln.strip():
                b = json.loads(ln)
                B[b['row']] = b
    L = json.load(open(auto))
    K0 = {r['id']: r['kind'] for r in json.load(open(os.path.join(os.path.dirname(HERE), 'LIST.json')))['items']}
    acc, gone, bad, left = [], [], [], []
    items = []
    for r in L['items']:
        r = dict(r)
        if r['kind'] == 'U':
            b = B.get(r['id'])
            if b and b.get('status') == 'found':
                q = b.get('quote') or ''
                vals = [b.get(k) for k in ('point', 'lo', 'hi') if b.get(k) not in (None, '')]
                shown = [b['word']] if b.get('word') else vals   # a number word is checked by the word itself
                if q and text.count(q) == 1 and vals and all(str(v) in q for v in shown):
                    r.update(kind=K0[r['id']], point=b.get('point'), lo=b.get('lo') or None,
                             hi=b.get('hi') or None, rebind=dict(quote=q, by='binding'))
                    acc.append(r['id'])
                else:
                    bad.append(dict(row=r['id'], why='quote not unique or printed value not in quote', n=text.count(q)))
                    left.append(r['id'])
            elif b and b.get('status') == 'removed':
                r['kind'] = 'GONE'
                gone.append(r['id'])
            else:
                left.append(r['id'])
        items.append(r)
    json.dump(dict(L, items=items, bound=acc, gone=gone, unbound=left, rejected=bad), open(out, 'w'), indent=1, ensure_ascii=False)
    print(f'bound {len(acc)}, removed {len(gone)}, still unbound {len(left)}, rejected {len(bad)}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
