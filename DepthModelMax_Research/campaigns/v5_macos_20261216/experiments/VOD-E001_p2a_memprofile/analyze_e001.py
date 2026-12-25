"""VOD-E001 analysis: per-config peaks, NW/A fit (M1 vs M3, VOD-PREREG E001), strips/D2 rules, ratios vs the teacher at equal tokens."""
import glob, json, os, sys
import numpy as np


def main(argc: int, *argv: str) -> int:
    E = os.path.dirname(os.path.abspath(__file__))
    rows = []
    for p in sorted(glob.glob(os.path.join(E, '*', '*', 'profile.json'))):
        d = json.load(open(p))
        if d.get('status') != 'ok':
            rows.append(dict(tag=d.get('tag'), status=d.get('status'))); continue
        s, m, c = d['summary'], d['model'], d.get('config', {})
        tag = d['tag']
        tok = int(c.get('tokens') or tag.split('_t')[1].split('_')[0])
        rows.append(dict(tag=tag, run_dir=os.path.relpath(os.path.dirname(p), E), tokens=tok,
                         teacher=tag.startswith('teacher_'), params=m['unique_params'], W=m['weight_bytes'],
                         alloc=s['forward_alloc_max'], driver=s['forward_driver_max'], peak_phase=s['peak_phase'],
                         driver_phase=s['peak_by_metric']['driver_phase'],
                         decoder_is_peak=s.get('decoder_is_peak_phase')))
    ok = [r for r in rows if 'alloc' in r]
    # one row per distinct tag (repeats are identical or near-identical; keep the first)
    seen, uniq = set(), []
    for r in ok:
        if r['tag'] in seen:
            continue
        seen.add(r['tag']); uniq.append(r)
    for r in uniq:
        r['A'] = r['alloc'] - r['W']; r['NW'] = r['driver'] - r['W']
    A = np.array([r['A'] for r in uniq], float); NW = np.array([r['NW'] for r in uniq], float)
    X = np.c_[np.ones_like(A), A]; (c0, k), *_ = np.linalg.lstsq(X, NW, rcond=None)
    tchA = np.array([r['A'] for r in uniq if r['teacher']]); tchNW = np.array([r['NW'] for r in uniq if r['teacher']])
    (c0t, kt), *_ = np.linalg.lstsq(np.c_[np.ones_like(tchA), tchA], tchNW, rcond=None)
    verdict = 'M1' if k <= 0.5 else ('M3' if k >= 1.5 else 'mixed')
    teach = {(r['tag'].split('_')[2], r['tokens']): r for r in uniq if r['teacher']}  # ('vitl', 1200)
    table = []
    for r in uniq:
        if r['teacher']:
            continue
        t = teach.get(('vitl', r['tokens']))
        table.append(dict(tag=r['tag'], tokens=r['tokens'], params=r['params'], weights_GB=r['W'] / 1e9,
                          alloc_GB=r['alloc'] / 1e9, driver_GB=r['driver'] / 1e9,
                          alloc_vs_L=r['alloc'] / t['alloc'] if t else None,
                          driver_vs_L=r['driver'] / t['driver'] if t else None,
                          peak_phase=r['peak_phase'], driver_phase=r['driver_phase']))
    # strips rule: per (config, expansion, tokens) pair dense vs strips
    strips = []
    for r in uniq:
        if '_dense_e' in r['tag'] and not r['teacher']:
            st = next((x for x in uniq if x['tag'] == r['tag'].replace('_dense_e', '_strips8_e')), None)
            if st:
                strips.append(dict(pair=r['tag'], driver_drop_MB=(r['driver'] - st['driver']) / 1e6,
                                   alloc_drop_MB=(r['alloc'] - st['alloc']) / 1e6,
                                   rule_pass=(r['driver'] - st['driver']) >= 150e6))
    out = dict(
        experiment='VOD-E001', status='complete',
        n_profiles=len(rows), n_unique=len(uniq), failures=[r for r in rows if 'alloc' not in r],
        fit_all=dict(c0_GB=c0 / 1e9, k=k, n=len(uniq), verdict=verdict),
        fit_teacher_only=dict(c0_GB=c0t / 1e9, k=kt, n=len(tchA)),
        d2_rule=dict(decoder_is_peak_phase_all_students=all(r['peak_phase'] == 'decoder' for r in uniq if not r['teacher']),
                     verdict='D2 survives' if all(r['peak_phase'] == 'decoder' for r in uniq if not r['teacher']) else 'KILL D2'),
        strips_rule=strips,
        students_vs_teacher=table,
        teachers=[dict(tag=r['tag'], tokens=r['tokens'], weights_GB=r['W'] / 1e9, alloc_GB=r['alloc'] / 1e9,
                       driver_GB=r['driver'] / 1e9, peak_phase=r['peak_phase']) for r in uniq if r['teacher']],
        notes=['random weights; input 480x640, batch 1, MPS fp32; driver memory grows in coarse heaps (values cluster '
               'near 1.31/2.32-2.42/3.73-3.94/4.8 GB), so alloc is reported beside it',
               'untied24 is the VO-Depth decoder on an untied ViT-L-size trunk, not the teacher; the teacher rows use '
               'MoGe-2 with its own neck and heads',
               'untied DINOv2-B-size trunk: not run, code absent (registered rule)'])
    json.dump(out, open(os.path.join(E, 'summary.json'), 'w'), indent=1)
    print(json.dumps(dict(fit=out['fit_all'], fit_teacher=out['fit_teacher_only'], d2=out['d2_rule']['verdict']), indent=1))
    for t in table:
        print(f"{t['tag'][:46]:46s} t{t['tokens']} alloc {t['alloc_GB']:.3f} ({t['alloc_vs_L']:.2f}x) driver {t['driver_GB']:.3f} ({t['driver_vs_L']:.2f}x) {t['peak_phase']}")
    for s in strips:
        print('strips', s['pair'][:40], f"driver -{s['driver_drop_MB']:.0f} MB alloc -{s['alloc_drop_MB']:.0f} MB pass={s['rule_pass']}")
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
