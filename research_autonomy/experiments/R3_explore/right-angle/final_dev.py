"""Dev half, nominal settings (tau_model .01, sigma .05): writes result.json. The judge half is not touched."""
import numpy as np, json
exec(open('test.py').read().replace('\nmain()\n', '\n').replace('Path(__file__).resolve().parent', 'Path.cwd()'))
dev = prepare('dev'); st = stats_from_dev(dev); fit_planes(dev, CFG); run(dev, st, CFG)
res = dict(idea='physics-2', verdict='killed', half='dev', judge_looks=0, protocol='common pack, raw e, no intrinsics (U) unless marked K', cfg=CFG, stats=st,
           scenes={h: {f: len({r['scene'] for d in lib.VIDEO for r in lib.pack(d, h) if r['family'] == f}) for f in sorted({i['fam'] for i in dev})} for h in ('dev', 'judge')},
           focal={s: focal_report(dev, s) for s in ('truth', 'U', 'K')}, follow=follow(dev),
           score=lib.compare(*scores(dev, st, 'fused')), control_truefocal_ceiling=lib.compare(*scores(dev, st, 'true')))
json.dump(res, open('result.json', 'w'), indent=1)
print(json.dumps({k: res[k] for k in ('scenes', 'score', 'control_truefocal_ceiling')}))
print(res['follow'])
