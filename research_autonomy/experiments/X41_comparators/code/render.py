"""X41: markdown tables for RESULT.md from x41_table.py's out.json and a parameter file. No model is run.
usage: python render.py <out.json> <params.json {model: count}> > tables.md"""
import json

NAME = dict(moge2_vits='MoGe-2 ViT-S', moge2_vitb='**MoGe-2 ViT-B** (start)', unik3d_s='UniK3D ViT-S', unik3d_b='UniK3D ViT-B', unidepth_v2_s='UniDepthV2 ViT-S',
            unidepth_v2_b='UniDepthV2 ViT-B', da3metric_l='DA3METRIC-L (K only)', moge3='MoGe-3 ViT-L', moge2='MoGe-2 ViT-L', metricanything_pointmap='MetricAnything PointMap',
            foundationgeo='FoundationGeo-1.1', unik3d='UniK3D ViT-L', unidepth_v2='UniDepthV2 ViT-L', depthpro2_h='Depth Pro 2 H', const='MoGe-2 L + .0407 ln (const)')
SAME = ['moge2_vits', 'moge2_vitb', 'unik3d_s', 'unik3d_b', 'unidepth_v2_s', 'unidepth_v2_b']; NEW = ['da3metric_l', 'moge3']
STORED = ['moge2', 'metricanything_pointmap', 'foundationgeo', 'unik3d', 'unidepth_v2', 'depthpro2_h', 'const']
SIX = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'HAMMER']; LABEL = dict(e='size error \\|e\\|', rel='AbsRel', d1='δ1'); LOWER = dict(e=True, rel=True, d1=False)


def ci(q, n=3): return f'{q[0]:.{n}f} [{q[1]:.{n}f}, {q[2]:.{n}f}]'


def gain(o):
    if not o or not o.get('sets'): return 'n/a'
    w = {'ahead': ' ▲', 'behind': ' ▼'}.get(o['word'], ''); left = f" (without {', '.join(o['left_out'])})" if o['left_out'] else ''
    return f"{o['gain'][0]:+.1f} [{o['gain'][1]:+.1f}, {o['gain'][2]:+.1f}]{w}{left}"


def table(O, P, cam, metric, rows, tag=''):
    A = O['absolute']; out = [f"| Model | Params (M) | {' | '.join(SIX)} | six-set mean [95% CI] | over ViT-B, {'points' if metric == 'd1' else '%'} [CI] |" + (' over const, % [CI] |' if metric == 'e' else ''),
                             '|---|---:|' + '---:|'*len(SIX) + '---|---|' + ('---|' if metric == 'e' else '')]
    for m in rows:
        a = A.get(f'{cam}/{metric}/{m}{tag}')
        if a is None: continue
        bs = ' | '.join(f"{a['by_set'][s][0]:.3f}" if s in a['by_set'] else '–' for s in SIX); p = P.get(m); p = f'{p/1e6:.1f}' if isinstance(p, (int, float)) else (p or ('–' if m == 'const' else '?'))
        note = []
        if a['lost']: note.append('lost ' + ', '.join(f'{s} {n}' for s, n in a['lost'].items()))
        if a['missing'] and m != 'const': note.append('missing ' + ', '.join(f'{s} {n}' for s, n in a['missing'].items()))
        vb = '—' if m == 'moge2_vitb' else gain(O['over_vitb'].get(f'{cam}/{metric}/{m}{tag}'))
        vc = ('—' if m in ('moge2', 'const') else gain(O['over_const'].get(f'{cam}/e/{m}{tag}'))) if metric == 'e' else None
        out.append(f"| {NAME[m]}{' (' + '; '.join(note) + ')' if note else ''} | {p} | {bs} | {ci(a['mean6']) if 'mean6' in a else 'n/a'} | {vb} |" + (f' {vc} |' if vc is not None else ''))
    return '\n'.join(out)


def best(O, cam, metric):
    A = O['absolute']; have = {m: A[f'{cam}/{metric}/{m}']['mean6'][0] for m in SAME if f'{cam}/{metric}/{m}' in A and 'mean6' in A[f'{cam}/{metric}/{m}']}
    if not have: return None
    b = (min if LOWER[metric] else max)(have, key=have.get); ties = [m for m in have if m != b and O['same_size_pairs'][f'{cam}/{metric}/{b}/{m}']['word'] != 'ahead']
    nm = lambda m: NAME[m].replace('**', '')
    return f"{LABEL[metric]}, camera {cam}: **{nm(b)}** ({have[b]:.3f}) " + ('is clearly best (ahead of every other same-size model).' if not ties else f"is best on the point estimate, not separated from {', '.join(nm(m) for m in ties)}.")


def main(argc: int, *argv: str) -> int:
    O = json.load(open(argv[1])); P = json.load(open(argv[2])); out = []
    for cam in ('U', 'K'):
        for metric in ('e', 'rel', 'd1'):
            out += [f'\n#### Camera {cam}: {LABEL[metric]} (raw, metres; frame W, level top; all 3,554 photos)\n', table(O, P, cam, metric, SAME+NEW+STORED)]
    if O.get('moge3_photos'):
        for cam in ('U', 'K'):
            for metric in ('e', 'rel', 'd1'):
                out += [f"\n#### MoGe-3's {O['moge3_photos']} photos, camera {cam}: {LABEL[metric]}\n", table(O, P, cam, metric, ['moge3']+SAME+['da3metric_l']+STORED, '@moge3')]
    if O.get('moge3_pairs'):
        out += ['\n#### MoGe-3 ViT-L against MoGe-2 L and the same-size models (gain of MoGe-3, > 0 = MoGe-3 better; size error and AbsRel %, δ1 points)\n',
                '| Camera | Mark | MoGe-3 six-set mean | vs ' + ' | vs '.join(NAME[b].replace('**', '') for b in ['moge2']+SAME) + ' |', '|---|---|---|' + '---|'*(1+len(SAME))]
        for cam in ('U', 'K'):
            for metric in ('e', 'rel', 'd1'):
                a = O['absolute'].get(f'{cam}/{metric}/moge3')
                if a: out.append(f"| {cam} | {LABEL[metric]} | {ci(a['mean6']) if 'mean6' in a else 'n/a'} | " + ' | '.join(gain(O['moge3_pairs'].get(f'{cam}/{metric}/{b}')) if f'{cam}/{metric}/{b}' in O['moge3_pairs'] else 'not measured' for b in ['moge2']+SAME) + ' |')
    out += ['\n#### Best same-size model\n'] + [f'- {x}' for cam in ('U', 'K') for metric in ('e', 'rel', 'd1') if (x := best(O, cam, metric))]
    out += ['\n#### X camera (focal × 1.10) minus K, median e over the X photos (ln 1.1 = .0953 if metres are proportional to the focal)\n', '| Model | photos | median | 10% | 90% | max \\|· − ln 1.1\\| |', '|---|---:|---:|---:|---:|---:|']
    out += [f"| {NAME.get(m, m)} | {v['n']} | {v['median']:.4f} | {v['q10']:.4f} | {v['q90']:.4f} | {v['max_from_ln11']:.4f} |" for m, v in O['control_x'].items()]
    print('\n'.join(out)); return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
