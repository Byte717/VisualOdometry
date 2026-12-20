import json, re
from pathlib import Path
S4 = Path(__file__).resolve().parent
parts = S4 / 'report_parts'
tables = (S4 / 'tables' / 'report_tables.md').read_text()
sec = {}
for m in re.finditer(r'^## (T[\w-]+)\. .*?(?=^## T|\Z)', tables, re.S | re.M):
    sec[m.group(1)] = m.group(0).split('\n', 1)[1].strip()
ctrl = json.loads((S4 / 'tables' / 'controls_lofo.json').read_text())
rows = ['| family | groups | T0 AbsRel (U) | const | T1 (session 2) | ViT-L | FoundationGeo | ViT-L+FG ensemble | ensemble AbsRel (U) |', '|---|---|---|---|---|---|---|---|---|']
pc = lambda x: f'{100 * x:+.1f}%'
for f, r in ctrl['U']['families'].items():
    rows.append(f"| {f} | {r['n_groups']} | {r['T0_absrel']:.4f} | {pc(r['const_rel'])} | {pc(r['T1_rel'])} | {pc(r['vitl_rel'])} | {pc(r['fg_rel'])} | {pc(r['ens_rel'])} | {r['ens_absrel']:.4f} |")
a = ctrl['U']['aggregate_geomean']; k = ctrl['K']['aggregate_geomean']
rows.append(f"| **aggregate (geo-mean)** | | composite {a['T0_composite_absrel']:.4f} | {pc(a['const_rel'])} | {pc(a['T1_rel'])} | {pc(a['vitl_rel'])} | {pc(a['fg_rel'])} | {pc(a['ens_rel'])} | composite {a['ens_composite_absrel']:.4f} |")
rows.append(f"\nKnown intrinsics (K) aggregate vs T0: constant {pc(k['const_rel'])}, T1 {pc(k['T1_rel'])}, ViT-L {pc(k['vitl_rel'])}, FoundationGeo {pc(k['fg_rel'])}, ensemble {pc(k['ens_rel'])} (composite AbsRel T0 {k['T0_composite_absrel']:.4f} → ensemble {k['ens_composite_absrel']:.4f}). Controls recomputed from caches (`src/controls.py`); they reproduce the session-2 composites (T0 ViT-B 0.1292, ensemble 0.0959).")
dec = json.loads((S4 / 'tables' / 'decomposition_indist_vs_lofo.json').read_text())
d = ['| family | dev views | in-distribution T3 | LOFO T3 (family held out) | domain-specific part (in-dist − LOFO) |', '|---|---|---|---|---|']
for r in dec:
    d.append(f"| {r['family']} | {r['dev_views']} | {pc(r['in_distribution_rel'])} | {pc(r['lofo_rel_same_dev_views'])} | {100 * r['domain_specific_part']:+.1f} pp |")
subs = {'CONTROLS': '\n'.join(rows), 'DECOMP': '\n'.join(d)}
for k_, v in sec.items():
    subs[k_] = v
order = ['00_summary.md', '01_protocol.md', '02_architecture.md', '03_verification.md', '04_results.md', '05_discussion.md', '06_conclusions.md', '07_appendix.md']
txt = '\n\n'.join((parts / f).read_text() for f in order)
for k_, v in subs.items():
    txt = txt.replace('{{' + k_ + '}}', v)
assert '{{' not in txt, re.findall(r'\{\{.*?\}\}', txt)
txt = re.sub(r'(?<![/\w.])(figures|tables|experiments|checkpoints|logs|queue|aborted)/', r'session4/\1/', txt)
out = S4.parent / 'V6_REPRESENTATION_LEARNING_REPORT.md'
out.write_text(txt)
print(len(txt), 'chars ->', out)
