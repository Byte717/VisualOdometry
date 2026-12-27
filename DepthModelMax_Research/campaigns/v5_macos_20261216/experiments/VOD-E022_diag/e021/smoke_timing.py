import csv, sys, statistics as st
d = sys.argv[1]
rows = list(csv.DictReader(open(d + '/train_log.csv')))
by = {}
for r in rows:
    by.setdefault(r['subject'], []).append(r)
for s, rs in by.items():
    secs = [float(r['seconds']) for r in rs]
    drv = [int(r['mps_driver_bytes']) for r in rs]
    rss = [int(r['rss_max_bytes']) for r in rs]
    phys = [int(r['phys_footprint_bytes']) for r in rs]
    print(s, 'n', len(rs), 'sec/update median %.2f mean %.2f min %.2f max %.2f' % (st.median(secs), st.mean(secs), min(secs), max(secs)),
          'driver max %.2f GB' % (max(drv) / 1e9), 'rss max %.2f GB' % (max(rss) / 1e9), 'phys max %.2f GB' % (max(phys) / 1e9),
          'first', rs[0]['time'], 'last', rs[-1]['time'])
