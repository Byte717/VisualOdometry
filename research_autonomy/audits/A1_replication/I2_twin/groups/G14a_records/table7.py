"""Recompute Table 7 (three other sources of size) from per-photo stage-1 records.

Method (paper section 5.6 + R4_final/PROTOCOL.md Amendment 1, Block B common rules,
read only for the method detail the paper leaves out):
  source error = ensemble error e_ens + c   (c = log correction proposed by the source)
  coverage     = share of the 100 stage-1 photos with covered == True
  spread       = sd(source error) / sd(e_ens), both on covered photos
  correlation  = Pearson corr(source error, e_ens) on covered photos
Primary: photos equal (plain per-photo statistics, as the protocol's Stage 1 says).
Alternatives: sd_ens over all 100 photos; families-equal weighting; B2 using e_centre.
"""


def main(argc: int, *argv: str) -> int:
    import json
    import os
    import numpy as np

    root, bundle, out_dir = argv[1:4]
    here = os.path.join(out_dir, 'work')
    ra = os.path.join(root, 'research_autonomy')
    rb = os.path.join(ra, 'results', 'r4_B')
    raw = os.path.join(bundle, 'G14a_records', 'raw')

    truth = {}
    for line in open(os.path.join(raw, 'r4B_truth.jsonl')):
        if line.strip():
            r = json.loads(line)
            truth[r['id']] = r
    index = {}
    for line in open(os.path.join(raw, 'r4B_index.jsonl')):
        if line.strip():
            r = json.loads(line)
            index[r['id']] = r
    stage1_ids = sorted(i for i, r in index.items() if r.get('stage1') is True)

    def load(path):
        return [json.loads(l) for l in open(path) if l.strip()]

    sources = {
        'B1_painted_final': (os.path.join(rb, 'b1_stage1.jsonl'), 'c', 'covered'),
        'B2_molmo': (os.path.join(rb, 'b2_stage1.jsonl'), 'c', 'covered'),
        'B2_qwen': (os.path.join(rb, 'b2_qwen_stage1.jsonl'), 'c', 'covered'),
        'B3_objects_final': (os.path.join(rb, 'b3_stage1.jsonl'), 'c', 'covered'),
        'B1_painted_first': (os.path.join(raw, 'b1_variants_first.jsonl'), 'c', 'covered'),
        'B3_objects_first': (os.path.join(rb, 'b3_stage1.jsonl'), 'c_v1', 'covered_v1'),
    }

    def wstats(x, y, w):
        w = w / w.sum()
        mx = (w * x).sum(); my = (w * y).sum()
        vx = (w * (x - mx) ** 2).sum(); vy = (w * (y - my) ** 2).sum()
        cxy = (w * (x - mx) * (y - my)).sum()
        return np.sqrt(vx), np.sqrt(vy), cxy / np.sqrt(vx * vy)

    out = {'stage1_ids_in_index': len(stage1_ids)}
    for name, (path, ck, cov) in sources.items():
        rows = load(path)
        ids = [r['id'] for r in rows]
        fam = {r['id']: r['family'] for r in rows}
        res = {'n_records': len(rows),
               'ids_equal_index_stage1': sorted(ids) == stage1_ids,
               'families': dict(sorted(__import__('collections').Counter(fam.values()).items()))}
        covered = [r for r in rows if r.get(cov) is True and r.get(ck) is not None]
        flagged_cov_no_c = [r['id'] for r in rows if r.get(cov) is True and r.get(ck) is None]
        res['n_covered'] = len(covered)
        res['covered_flag_but_no_c'] = flagged_cov_no_c
        res['coverage_pct'] = 100.0 * len(covered) / len(rows)
        e = np.array([truth[r['id']]['e_ens'] for r in covered])
        c = np.array([r[ck] for r in covered])
        s = e + c
        res['sd_ens_cov_ddof0'] = float(e.std())
        res['sd_src_cov_ddof0'] = float(s.std())
        res['spread_ratio'] = float(s.std() / e.std())
        res['corr'] = float(np.corrcoef(s, e)[0, 1])
        # alternative: sd of ensemble over all 100 photos
        e_all = np.array([truth[i]['e_ens'] for i in ids])
        res['alt_spread_ratio_sd_ens_all100'] = float(s.std() / e_all.std())
        # alternative: families equal (photos equal within a family), on covered photos
        fams = np.array([fam[r['id']] for r in covered])
        cnt = {f: (fams == f).sum() for f in set(fams)}
        w = np.array([1.0 / cnt[f] for f in fams])
        sx, sy, rr = wstats(s, e, w)
        res['alt_families_equal_spread_ratio'] = float(sx / sy)
        res['alt_families_equal_corr'] = float(rr)
        # alternative for B2: ensemble error at the centre (the quantity B2 answers about)
        if name.startswith('B2'):
            ok = [k for k, r in enumerate(covered) if truth[r['id']].get('e_centre') is not None]
            ec = np.array([truth[covered[k]['id']]['e_centre'] for k in ok])
            sc = ec + c[ok]
            res['alt_centre_n'] = len(ok)
            res['alt_centre_spread_ratio'] = float(sc.std() / ec.std())
            res['alt_centre_corr'] = float(np.corrcoef(sc, ec)[0, 1])
        out[name] = res

    with open(os.path.join(here, 'table7_out.json'), 'w') as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
