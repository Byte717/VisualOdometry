import csv, sys, statistics as st
for d in sys.argv[1:]:
    rows = list(csv.DictReader(open(d + '/train_log.csv')))
    keys = [k for k in rows[0] if k in ('loss', 'points', 'mask', 'scale', 'normal', 'h_points', 'h_mask', 'h_scale', 'h_normal') or k.startswith('loss_') or k.startswith('head_')]
    def win(a, b):
        sel = [r for r in rows if a <= int(r['update']) <= b]
        return {k: st.mean(float(r[k]) for r in sel if r[k] not in ('', None)) for k in keys if any(r[k] not in ('', None) for r in sel)}
    print(d.split('/')[-1], 'n', len(rows), 'keys', keys)
    for a, b in ((1, 25), (101, 125), (226, 250)):
        print('  u%d-%d' % (a, b), {k: round(v, 5) for k, v in win(a, b).items()})
    sec = [float(r['seconds']) for r in rows if r.get('seconds')] if 'seconds' in rows[0] else []
    if sec: print('  sec/update median', round(st.median(sec), 2))
