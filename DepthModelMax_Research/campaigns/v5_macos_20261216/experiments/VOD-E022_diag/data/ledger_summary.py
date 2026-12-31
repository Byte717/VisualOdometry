import json, collections
from pathlib import Path
p = Path('/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/.scratch/v5_macos_20261216/vod/downloads.jsonl')
recs = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
tot = sum(int(r.get('bytes') or 0) for r in recs)
by = collections.Counter(); n = collections.Counter()
for r in recs:
    k = (r.get('kind'), r.get('family')); by[k] += int(r.get('bytes') or 0); n[k] += 1
print('records', len(recs), 'sum bytes', tot, 'cap 5.4e9 remaining', 5_400_000_000 - tot)
for k, v in sorted(by.items(), key=lambda x: -x[1]): print(k, n[k], v)
print('first t', recs[0].get('t'), 'last t', recs[-1].get('t'))
print('keys', sorted(set(k for r in recs for k in r)))
# any other ledger-like fields (charge)?
ch = [r for r in recs if 'charge' in r or 'charged' in r]
print('charge recs', len(ch))
L = Path('/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/campaigns/v5_macos_20261216/download_ledger.json')
if L.exists():
    d = json.loads(L.read_text())
    print('ledger type', type(d).__name__, list(d.keys())[:20] if isinstance(d, dict) else len(d))
    if isinstance(d, dict):
        for k in ('downloaded_bytes_total', 'remaining_bytes', 'cap', 'vod', 'vod_cap', 'header'):
            if k in d: print(' ', k, json.dumps(d[k])[:400])
