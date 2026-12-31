"""Independent recompute of the VOD-E037 comparisons from per_image.csv files. Read-only; no harness or scorer import.

lp = 100 * ln(mean A / mean B) per family, then the equal-weight mean over families.
Bootstrap: groups resampled with replacement inside each family, frames weight 1, families independent, draws aligned.
"""
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

DRAWS, SEED = 10000, 20261224
FAMS = ('ARKitScenes', 'Argoverse2', 'Taskonomy')


def main(argc: int, *argv: str) -> int:
    x = Path(argv[1])
    out_path = Path(argv[2])
    e37 = x / 'VOD-E037_hyb221_heal_gt' / 'harness_reads'
    e32 = x / 'VOD-E032_hyb221_heal_heads_tielr' / 'harness_reads'
    n37, n32 = 'VOD-E037_hyb221_heal_gt', 'VOD-E032_hyb221_heal_heads_tielr'
    paths = {
        'u0': e37 / f'{n37}@u0000_dev',
        'u250': e37 / f'{n37}@u0250_dev',
        'u500': e37 / f'{n37}@u0500_dev',
        'vitl': e37 / 'L1200_dev',
        'vitb': e37 / 'B1200_dev',
        'hyb': x / 'VOD-E034_g34b_device' / 'hyb221pkg_dev',
        'e32u250': e32 / f'{n32}@u0250_dev',
        'e32u0': e32 / f'{n32}@u0000_dev',
        'e32vitl': e32 / 'L1200_dev',
        'e32vitb': e32 / 'B1200_dev',
    }
    json_name = {'u0': f'{n37}@u0000', 'u250': f'{n37}@u0250', 'u500': f'{n37}@u0500', 'vitl': 'vitl',
                 'vitb': 'vitb', 'hyb': 'hyb221pkg', 'e32u250': f'{n32}@u0250'}

    # ---- load and integrity ------------------------------------------------------------------------------------
    data, integrity = {}, {}
    for k, d in paths.items():
        rows = list(csv.DictReader((d / 'per_image.csv').open()))
        seen, modes = {}, {}
        for r in rows:
            key = (r['id'], r['mode'])
            assert key not in seen, (k, 'duplicate', key)
            seen[key] = r
            modes[r['mode']] = modes.get(r['mode'], 0) + 1
        data[k] = seen
        uk = [r for r in rows if r['mode'] in ('U', 'K')]
        ids = {r['id'] for r in uk}
        integrity[k] = dict(
            path=str(d / 'per_image.csv'), sha256=hashlib.sha256((d / 'per_image.csv').read_bytes()).hexdigest(),
            rows=len(rows), modes=modes, frames=len(ids),
            splits=sorted({r['split'] for r in rows}), tokens=sorted({r['tokens'] for r in rows}),
            models=sorted({r['model'] for r in rows}),
            not_ok=sum(r['status'] != 'ok' for r in rows),
            coverage_not_1=sum(float(r['coverage']) != 1.0 for r in rows),
            excluded_pixels=sum(int(r['n_excluded']) for r in rows),
            n_ne_ngt=sum(int(r['n']) != int(r['n_gt']) for r in rows),
            non_finite=sum(not (math.isfinite(float(r['raw_absrel'])) and math.isfinite(float(r['oracle_absrel'])))
                           for r in uk),
            fam_frames={f: len({r['id'] for r in uk if r['family'] == f}) for f in sorted({r['family'] for r in uk})},
            fam_groups={f: len({r['group'] for r in uk if r['family'] == f})
                        for f in sorted({r['family'] for r in uk})})

    ref = data['u500']
    ids = sorted({i for i, m in ref if m == 'U'})
    mismatch_frames = []
    for k, seen in data.items():
        for m in ('U', 'K'):
            got = sorted(i for i, mm in seen if mm == m)
            if got != ids:
                mismatch_frames.append((k, m, 'id set differs', len(got)))
                continue
            for i in ids:
                a, b = seen[(i, m)], ref[(i, m)]
                for fld in ('family', 'group', 'split', 'bucket', 'n_gt', 'gt_fx_n', 'img_h', 'img_w'):
                    if a[fld] != b[fld]:
                        mismatch_frames.append((k, m, i, fld, a[fld], b[fld]))
    fam_of = {i: ref[(i, 'U')]['family'] for i in ids}
    grp_of = {i: ref[(i, 'U')]['group'] for i in ids}
    assert all(int(ref[(i, 'U')]['bucket']) in range(80, 90) for i in ids), 'bucket outside dev_select range'

    # ---- reference identity checks -----------------------------------------------------------------------------
    def same_metrics(a, b):
        diff = {}
        for m in ('U', 'K'):
            for i in ids:
                for fld in ('raw_absrel', 'oracle_absrel', 'focal_log_err', 'pred_fx_n', 's_i'):
                    d = abs(float(data[a][(i, m)][fld]) - float(data[b][(i, m)][fld]))
                    diff[fld] = max(diff.get(fld, 0.0), d)
        return diff

    identity = {f'{a} vs {b}': same_metrics(a, b)
                for a, b in (('u0', 'hyb'), ('e32u0', 'hyb'), ('e32vitl', 'vitl'), ('e32vitb', 'vitb'))}

    # ---- comparisons -------------------------------------------------------------------------------------------
    rng = np.random.default_rng(SEED)
    picks = {}
    for f in FAMS:
        fi = [i for i in ids if fam_of[i] == f]
        groups = sorted({grp_of[i] for i in fi})
        member = np.array([[grp_of[i] == g for i in fi] for g in groups], float)          # (G, n)
        draw = rng.integers(len(groups), size=(DRAWS, len(groups)))
        counts = np.stack([(draw == g).sum(1) for g in range(len(groups))], axis=1)       # (draws, G)
        picks[f] = (fi, groups, counts.astype(float) @ member if False else
                    np.einsum('dg,gn->dn', counts.astype(float), member, optimize=False))

    def values(label, mode, metric, fi):
        return np.array([float(data[label][(i, mode)][metric]) for i in fi])

    def harness_seed_draws(a, b, mode, metric, f, fi):
        """Second pass only: the harness's per-comparison RNG, re-written here from its definition."""
        km = lambda lab: ((json_name[lab], 1200, 'dev_select'), mode)
        label = f'ratio|{km(a)}|{km(b)}|{f}|{metric}'
        key = int(hashlib.sha256(label.encode()).hexdigest()[:8], 16)
        g = np.random.default_rng(np.random.SeedSequence(SEED, spawn_key=(key,)))
        uniq, inv = np.unique(np.asarray([grp_of[i] for i in fi]), return_inverse=True)
        n = len(uniq)
        pick = g.integers(n, size=(DRAWS, n))
        c = np.stack([(pick == j).sum(1) for j in range(n)], axis=1).astype(float)
        return c[:, inv]

    def compare(a, b, mode, metric, families=FAMS):
        per, boots, hboots, n = {}, [], [], 0
        for f in families:
            fi, groups, w = picks[f]
            va, vb = values(a, mode, metric, fi), values(b, mode, metric, fi)
            n += len(fi)
            point = 100 * math.log(va.mean() / vb.mean())
            boot = 100 * np.log(np.einsum('dn,n->d', w, va, optimize=False) / np.einsum('dn,n->d', w, vb,
                                                                                       optimize=False))
            hw = harness_seed_draws(a, b, mode, metric, f, fi)
            hb = 100 * np.log(np.einsum('dn,n->d', hw, va, optimize=False) / np.einsum('dn,n->d', hw, vb,
                                                                                      optimize=False))
            boots.append(boot)
            hboots.append(hb)
            per[f] = dict(point=point, lb95=float(np.quantile(boot, 0.05)), ub95=float(np.quantile(boot, 0.95)),
                          h_lb95=float(np.quantile(hb, 0.05)), h_ub95=float(np.quantile(hb, 0.95)))
        pooled = np.mean(boots, axis=0)
        hp = np.mean(hboots, axis=0)
        return dict(point_lp=float(np.mean([per[f]['point'] for f in families])),
                    lb95_lp=float(np.quantile(pooled, 0.05)), ub95_lp=float(np.quantile(pooled, 0.95)),
                    se_lp=float(np.std(pooled, ddof=1)), h_lb95_lp=float(np.quantile(hp, 0.05)),
                    h_ub95_lp=float(np.quantile(hp, 0.95)), h_se_lp=float(np.std(hp, ddof=1)), n_frames=n,
                    per_family=per)

    def verdict(c):
        return 'supported' if c['ub95_lp'] < 0 else 'refuted' if c['lb95_lp'] > 0 else 'inconclusive'

    score = json.loads((x / 'VOD-E037_logs' / 'score_u500.json').read_text())
    inv = {v: k for k, v in json_name.items()}
    mismatches, checked = [], 0
    worst = dict(point=0.0, bound_independent=0.0, bound_harness_seed=0.0, fam_bound_independent=0.0, se=0.0,
                 level=0.0, focal=0.0)

    def check(name, mine, theirs, tol, key):
        nonlocal checked
        checked += 1
        d = abs(mine - theirs)
        worst[key] = max(worst[key], d)
        if not d <= tol:
            mismatches.append(f'{name}: mine {mine:.6f} json {theirs:.6f} (tol {tol})')

    def check_cmp(name, c, j):
        check(name + ' point', c['point_lp'], j['point_lp'], 0.01, 'point')
        for s in ('lb95', 'ub95'):
            check(f'{name} {s}', c[f'{s}_lp'], j[f'{s}_lp'], 0.5, 'bound_independent')
            check(f'{name} {s} (harness seed)', c[f'h_{s}_lp'], j[f'{s}_lp'], 0.01, 'bound_harness_seed')
        check(name + ' se', c['se_lp'], j['se_lp'], 0.25, 'se')
        assert c['n_frames'] == j['n_frames'], (name, c['n_frames'], j['n_frames'])
        assert sorted(c['per_family']) == sorted(j['per_family']), name
        for f, pf in c['per_family'].items():
            jf = j['per_family'][f]
            check(f'{name} {f} point', pf['point'], jf['point'], 0.01, 'point')
            for s in ('lb95', 'ub95'):
                check(f'{name} {f} {s}', pf[s], jf[s], 0.5,
                      'fam_bound_independent')
                check(f'{name} {f} {s} (harness seed)', pf['h_' + s], jf[s], 0.01, 'bound_harness_seed')

    mine_cmp = {}
    for name, j in score['comparisons'].items():
        pair, mode, metric = name.split('|')
        a, b = (inv[s] for s in pair.split(' - '))
        c = compare(a, b, mode, metric)
        mine_cmp[name] = c
        check_cmp(name, c, j)

    mine_h37b = {}
    for tname, table in score['h37b'].items():
        fams = FAMS if tname.endswith('|all') else ('ARKitScenes', 'Taskonomy')
        for name, j in table.items():
            pair, mode, metric = name.split('|')
            a, b = (inv[s] for s in pair.split(' - '))
            c = compare(a, b, mode, metric, fams)
            mine_h37b[f'[{tname}] {name}'] = c
            check_cmp(f'[{tname}] {name}', c, j)

    # ---- levels and focal --------------------------------------------------------------------------------------
    levels = {}
    for lab in ('vitl', 'vitb', 'hyb', 'e32u250', 'u250', 'u500', 'u0'):
        for mode in ('U', 'K'):
            for metric in ('raw_absrel', 'oracle_absrel'):
                per = {f: float(values(lab, mode, metric, picks[f][0]).mean()) for f in FAMS}
                levels[f'{lab}|{mode}|{metric}'] = dict(family_mean=float(np.mean(list(per.values()))),
                                                        frame_mean=float(values(lab, mode, metric, ids).mean()),
                                                        per_family=per)
    for name, j in score['levels'].items():
        lab, mode, metric = name.split('|')
        m = levels[f'{inv[lab]}|{mode}|{metric}']
        check(f'level {name}', m['family_mean'], j['mean'], 5e-6, 'level')
        for f in FAMS:
            check(f'level {name} {f}', m['per_family'][f], j['per_family'][f], 5e-6, 'level')
        assert j['n'] == len(ids)

    focal = {}
    for lab in ('u0', 'u250', 'u500', 'hyb', 'vitl', 'vitb', 'e32u250'):
        focal[lab] = {}
        for f in FAMS:
            v = [float(data[lab][(i, 'U')]['focal_log_err']) for i in picks[f][0]]
            focal[lab][f] = dict(mean=sum(v) / len(v), mean_abs=sum(map(abs, v)) / len(v), n=len(v))
            j = score['focal'][json_name[lab]][f]
            for s in ('mean', 'mean_abs'):
                check(f'focal {lab} {f} {s}', focal[lab][f][s], j[s], 1e-9, 'focal')
            assert j['n'] == len(v)

    # ---- verdicts and use rule ---------------------------------------------------------------------------------
    u5h = f'{n37}@u0500 - hyb221pkg'
    h37a = verdict(mine_cmp[f'{u5h}|U|raw_absrel'])
    k_raw = mine_cmp[f'{u5h}|K|raw_absrel']
    u_or = mine_cmp[f'{u5h}|U|oracle_absrel']
    h37b = verdict(mine_h37b[f'[common|all] {n37}@u0250 - {n32}@u0250|U|raw_absrel'])
    ident = json.loads((paths['u500'] / 'identity.json').read_text())
    params = int(ident['row_identity']['identity']['backbone_params']) + 26_532_904
    checks = dict(h37a_supported=h37a == 'supported', k_raw_ub=k_raw['ub95_lp'] <= 3, u_oracle_ub=u_or['ub95_lp'] <= 2,
                  params=params <= 248_176_158)
    drop = h37a == 'refuted' or u_or['lb95_lp'] > 0
    for nm, a, b in (('H37a', h37a, score['H37a']), ('K raw', verdict(k_raw), score['secondary']['K raw']),
                     ('U oracle', verdict(u_or), score['secondary']['U oracle']),
                     ('H37b', h37b, score['H37b']['verdict']), ('use checks', checks, score['use']['checks']),
                     ('params', params, score['use']['total_params']),
                     ('drop rule', drop, score['use']['use'].startswith('do not carry'))):
        checked += 1
        if a != b:
            mismatches.append(f'{nm}: mine {a} json {b}')

    res = dict(integrity=integrity, mismatch_frames=mismatch_frames, identity=identity, comparisons=mine_cmp,
               h37b=mine_h37b, levels=levels, focal=focal, checked=checked, mismatches=mismatches, worst=worst,
               verdicts=dict(h37a=h37a, k_raw=verdict(k_raw), u_oracle=verdict(u_or), h37b=h37b, checks=checks,
                             params=params, drop=drop),
               json_h37b_tables=sorted(score['h37b']), frames_excluded_main=score['frames_excluded_main'])
    out_path.write_text(json.dumps(res, indent=1))

    print('frame/meta mismatches across reads:', len(mismatch_frames), mismatch_frames[:5])
    for k, v in integrity.items():
        print(k, {kk: vv for kk, vv in v.items() if kk not in ('path', 'sha256')})
    print('identity max abs diffs:', json.dumps(identity))
    print('checked', checked, 'mismatches', len(mismatches))
    for m in mismatches[:40]:
        print('  MISMATCH', m)
    print('worst abs differences', worst)
    print('verdicts', res['verdicts'])
    for name, c in list(mine_cmp.items()) + list(mine_h37b.items()):
        s = name.replace('VOD-', '').replace('_hyb221_heal_gt', '').replace('_hyb221_heal_heads_tielr', '')
        print(f'{s:62s} {c["point_lp"]:+7.2f} [{c["lb95_lp"]:+7.2f},{c["ub95_lp"]:+7.2f}] se {c["se_lp"]:.2f} '
              f'n={c["n_frames"]} ' + ' '.join(f'{f[:4]} {d["point"]:+.2f} [{d["lb95"]:+.2f},{d["ub95"]:+.2f}]'
                                               for f, d in c['per_family'].items()))
    print('levels: label|mode|metric  family_mean  frame_mean  per family')
    for k, v in levels.items():
        print(f'{k:28s} {v["family_mean"]:.5f} {v["frame_mean"]:.5f} ' +
              ' '.join(f'{f[:4]} {p:.5f}' for f, p in v['per_family'].items()))
    print('focal mean signed log error (mode U)')
    for k, v in focal.items():
        print(f'  {k:8s} ' + ' '.join(f'{f[:4]} {d["mean"]:+.4f} (abs {d["mean_abs"]:.4f})' for f, d in v.items()))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
