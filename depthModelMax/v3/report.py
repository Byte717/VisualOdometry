"""Comparison report of the V3 experiments: _v3/report.md and _v3/report.json. Standard library only.

Sections (every number is labelled with what it is):
* step-matched: the three runs at identical optimizer steps (same images seen, same LR curve);
* time-matched: at identical training wall-clock (different step counts; NOT step-matched);
* best checkpoints (internal validation = training-side holdouts; selection metric);
* official held-out splits (standard protocol, internal reproduction -- not leaderboard results);
* historical V2 baselines on the same internal validation images (different training settings);
* the extension run (more training of one architecture);
* a diagnosis per run: optimisation time / overfitting / data diversity / scale / geometry / numerics.
"""

from __future__ import annotations

import math
from pathlib import Path

from . import procs as Pr
from .budget import improving
from .config import EXPERIMENTS, SELECTION_CORE

V2_BASELINES = ('teacher_v2', 'query_teacher', 'query_teacher_v2', 'ray_query', 'spatial_query', 'geospatial_query',
                'query_control')
SETS = (('nyu', 'NYU'), ('diode_indoor', 'DIODE-in'), ('diode_outdoor', 'DIODE-out'))
TIME_MARKS_H = (2.0, 4.0, 6.0, 8.0)


def f(v, d: int = 4) -> str:
    return '-' if v is None or (isinstance(v, float) and not math.isfinite(v)) else f'{v:.{d}f}'


def val_rows(run: Path) -> list[dict]:
    return [r for r in Pr.tail_jsonl(run / 'logs' / 'validation.jsonl', 2000, 32 * 2**20) if 'splits' in r]


def row_metrics(r: dict) -> dict:
    s = r.get('splits', {})
    out = {'step': r.get('step'), 'elapsed_h': r.get('elapsed_h'), 'score': r.get('score'), 'score_core': r.get('score_core')}
    for key, _ in SETS:
        m = s.get(key, {})
        out[f'{key}_abs_rel'], out[f'{key}_d1'], out[f'{key}_rmse'] = m.get('abs_rel'), m.get('d1'), m.get('rmse')
    return out


def v2_best(run: Path) -> dict | None:
    rows = Pr.tail_jsonl(run / 'logs' / 'validation.jsonl', 5000, 32 * 2**20)
    best = None
    for r in rows:
        vals = [r.get(k, {}).get('abs_rel') for k in ('nyu', 'diode_indoor', 'diode_outdoor', 'hypersim', 'vkitti2')
                if isinstance(r.get(k), dict)]
        vals = [v for v in vals if isinstance(v, (int, float)) and v > 0]
        if not vals:
            continue
        geo = math.exp(sum(math.log(v) for v in vals) / len(vals))
        if best is None or geo < best['score']:
            best = {'step': r.get('step'), 'score': geo, **{f'{k}_abs_rel': (r.get(k) or {}).get('abs_rel') for k, _ in SETS},
                    **{f'{k}_d1': (r.get(k) or {}).get('d1') for k, _ in SETS}}
    return best


def diagnose(name: str, rows: list[dict], status: dict, job: dict | None) -> list[str]:
    out = []
    if not rows:
        return ['no validation yet']
    scores = [r['score'] for r in rows if isinstance(r.get('score'), (int, float))]
    last = rows[-1]
    sp = last.get('splits', {})
    if job and job.get('status') in ('running', 'queued'):
        out.append('in progress: interim diagnosis from the latest validation')
    elif job and job.get('status') not in ('finished', None):
        out.append(f'run status {job["status"]}: {job.get("reason") or ""} -- results are from an incomplete run')
    if improving(scores):
        out.append('OPTIMISATION TIME: validation still improving at the end (best of the last 4 validations beats '
                   'everything before by > 1%); more steps are likely to help -- not an architectural verdict')
    gaps = last.get('generalisation_gap') or {}
    nyu_gap = (gaps.get('nyu') or {}).get('ratio')
    trend_up = len(scores) >= 6 and min(scores[-3:]) > min(scores) * 1.03
    if nyu_gap and nyu_gap > 2.0:
        out.append(f'OVERFITTING / DATA DIVERSITY: NYU validation AbsRel is {nyu_gap:.1f}x the training-probe AbsRel '
                   '(795 labelled frames, repeated ~100x)' + (' and validation worsened after its best' if trend_up else ''))
    elif trend_up:
        out.append('OVERFITTING: validation got worse after its best checkpoint (best_infer.pt keeps the best)')
    for key, label in SETS:
        m = sp.get(key) or {}
        if m.get('abs_rel') and m.get('aligned_abs_rel'):
            ratio = m['abs_rel'] / max(1e-6, m['aligned_abs_rel'])
            if ratio > 1.6 or abs(m.get('scale_bias') or 0) > 0.15:
                out.append(f'SCALE ESTIMATION ({label}): raw AbsRel {m["abs_rel"]:.3f} vs median-aligned '
                           f'{m["aligned_abs_rel"]:.3f} (x{ratio:.1f}), scale bias {f(m.get("scale_bias"), 3)}, '
                           f'spread {f(m.get("scale_spread"), 3)}')
            if m['aligned_abs_rel'] > (0.12 if key != 'diode_outdoor' else 0.25):
                out.append(f'GEOMETRY / SHAPE ({label}): even after median scaling AbsRel is {m["aligned_abs_rel"]:.3f}')
        if key == 'nyu' and m.get('focal_sensitivity') is not None and m['focal_sensitivity'] < 0.3:
            out.append(f'CAMERA USE: focal sensitivity {m["focal_sensitivity"]:.2f} (1 = depth scales with focal length; '
                       '0 = the camera input is ignored)')
        if m.get('gate_mean') is not None:
            if m['gate_mean'] < 0.03 or m['gate_mean'] > 0.97:
                out.append(f'GATE COLLAPSE ({label}): mean gate {m["gate_mean"]:.2f}')
            if (m.get('active_tokens') or 99) <= 2 or (m.get('token_entropy') or 1) < 0.25:
                out.append(f'TOKEN COLLAPSE ({label}): {f(m.get("active_tokens"), 1)} active tokens, usage entropy '
                           f'{f(m.get("token_entropy"), 2)}')
    nf = status.get('nonfinite') or 0
    if nf or (job and int(job.get('attempts', 1)) > 1):
        out.append(f'NUMERICS / IMPLEMENTATION: {nf} skipped non-finite steps, {int((job or {}).get("attempts", 1))} launch '
                   'attempt(s); see logs/events.jsonl')
    return out or ['no dominant limitation detected by the heuristics']


def build(P: Pr.Paths, st: dict) -> dict:
    rep: dict = {'time': Pr.now(), 'budget_hours': st.get('budget_hours'), 'deadline': st.get('deadline_epoch'),
                 'plan': {k: st.get('plan', {}).get(k) for k in ('steps', 'val_every', 'layout', 'sharing', 'usable_hours')},
                 'runs': {}, 'extension': st.get('extension'), 'v2': {}}
    for e in EXPERIMENTS:
        for name in (e.name, e.name + '_ext'):
            run = P.run(name)
            if not run.is_dir():
                continue
            rows = val_rows(run)
            status = Pr.read_json(run / 'status.json', {}) or {}
            ev = Pr.read_json(run / 'eval' / 'official_eval.json', None)
            best = min(rows, key=lambda r: r.get('score', float('inf'))) if rows else None
            abl = (Pr.read_json(run / 'config.json', {}) or {}).get('ablation')
            rep['runs'][name] = {'title': e.title + (' (extension)' if name.endswith('_ext') else '')
                                 + (f' [ABLATION {abl}]' if abl else ''), 'arch': e.arch, 'ablation': abl,
                                 'status': status.get('state'), 'step': status.get('step'),
                                 'best': row_metrics(best) if best else None, 'last': row_metrics(rows[-1]) if rows else None,
                                 'rows': [row_metrics(r) for r in rows], 'official': ev,
                                 'diagnosis': diagnose(name, rows, status, (st.get('jobs') or {}).get(name)),
                                 'diag_last': {k: {m: v.get(m) for m in ('g_err', 'local_abs', 'focal_sensitivity',
                                                                          'rel_aligned_abs_rel', 'gate_mean', 'active_tokens',
                                                                          'token_entropy', 'surface_abs_rel', 'freeform_abs_rel',
                                                                          'normal_err_deg', 'edge_abs_rel', 'aligned_abs_rel',
                                                                          'scale_bias') if v.get(m) is not None}
                                               for k, v in (rows[-1].get('splits', {}) if rows else {}).items()},
                                 'pooled': rows[-1].get('pooled') if rows else None,
                                 'gap': rows[-1].get('generalisation_gap') if rows else None}
    for n in V2_BASELINES:
        b = v2_best(P.run(n)) if P.run(n).is_dir() else None
        if b:
            rep['v2'][n] = b
    initial = [e.name for e in EXPERIMENTS if e.name in rep['runs']]
    steps = [set(r['step'] for r in rep['runs'][n]['rows']) for n in initial]
    rep['common_steps'] = sorted(set.intersection(*steps)) if steps else []
    return rep


def at_time(rows: list[dict], hours: float) -> dict | None:
    c = [r for r in rows if r.get('elapsed_h') is not None and r['elapsed_h'] <= hours + 1e-6]
    return c[-1] if c else None


def markdown(rep: dict) -> str:
    L = ['# DepthModelMax V3 experiment report', '', f'Written {rep["time"]}. Internal validation = scene-disjoint holdouts '
         'of the training caches (the same images as the V2 experiments). It selects checkpoints and is **not** an '
         'official benchmark result.', '']
    pl = rep['plan']
    L += [f'Plan: {pl.get("steps")} optimizer steps per architecture (16 images/step), validation every '
          f'{pl.get("val_every")} steps, layout {pl.get("layout")}, GPU sharing {pl.get("sharing")}.', '']
    hdr = '| run | step | h | geomean | core | ' + ' | '.join(f'{lab} AbsRel | {lab} d1' for _, lab in SETS) + ' |'
    sep = '|' + '---|' * (5 + 2 * len(SETS))

    def line(name, m):
        return (f'| {name} | {m.get("step")} | {f(m.get("elapsed_h"), 2)} | {f(m.get("score"))} | {f(m.get("score_core"))} | '
                + ' | '.join(f'{f(m.get(k + "_abs_rel"))} | {f(m.get(k + "_d1"), 3)}' for k, _ in SETS) + ' |')
    L += ['## Step-matched comparison (identical optimizer steps and images)', '']
    cs = rep.get('common_steps') or []
    marks = sorted(set([s for s in cs if cs and s in (cs[len(cs) // 4], cs[len(cs) // 2], cs[(3 * len(cs)) // 4])] + cs[-1:]))
    if marks:
        L += [hdr, sep]
        for s in marks:
            for n, r in rep['runs'].items():
                if n.endswith('_ext'):
                    continue
                m = next((x for x in r['rows'] if x['step'] == s), None)
                if m:
                    L.append(line(r['title'], m))
        L.append('')
    else:
        L += ['No common validation step yet.', '']
    L += ['## Time-matched comparison (identical training wall-clock; step counts differ -- NOT step-matched)', '']
    ends = [r['rows'][-1]['elapsed_h'] for n, r in rep['runs'].items() if r['rows'] and not n.endswith('_ext')]
    tm = [t for t in TIME_MARKS_H if ends and t <= min(ends)] + ([round(min(ends), 2)] if ends else [])
    if tm:
        L += [hdr, sep]
        for t in tm:
            for n, r in rep['runs'].items():
                if n.endswith('_ext'):
                    continue
                m = at_time(r['rows'], t)
                if m:
                    L.append(line(f'{r["title"]} @ {t:g} h', m))
        L.append('')
    L += ['## Best checkpoint per run (selection: geometric-mean AbsRel over the validation sets)', '', hdr, sep]
    for n, r in rep['runs'].items():
        if r['best']:
            L.append(line(r['title'], r['best']))
    L.append('')
    if rep['v2']:
        L += ['## Historical V2 baselines (same internal validation images; different training settings)', '',
              '| run | step | geomean (recomputed) | ' + ' | '.join(f'{lab} AbsRel' for _, lab in SETS) + ' |',
              '|---|---|---|' + '---|' * len(SETS)]
        for n, b in rep['v2'].items():
            L.append(f'| {n} | {b.get("step")} | {f(b.get("score"))} | ' + ' | '.join(f(b.get(k + '_abs_rel')) for k, _ in SETS) + ' |')
        L.append('')
    L += ['## Official held-out splits (standard protocol; internal reproduction, not a leaderboard result)', '']
    any_off = False
    for n, r in rep['runs'].items():
        ev = r.get('official')
        if not ev:
            continue
        any_off = True
        L.append(f'**{r["title"]}** ({ev.get("checkpoint")})')
        for sp, v in (ev.get('splits') or {}).items():
            if isinstance(v, dict):
                m, z = v.get('metric_native') or {}, v.get('metric_zoedepth') or {}
                L.append(f'- {sp}: AbsRel {f(m.get("abs_rel"))}, d1 {f(m.get("d1"), 3)}, RMSE {f(m.get("rmse"), 3)} '
                         f'(capped protocol: AbsRel {f(z.get("abs_rel"))}, d1 {f(z.get("d1"), 3)}); scale bias '
                         f'{f(v.get("scale_bias"), 3)}; latency {f(v.get("latency_ms_median"), 1)} ms')
            else:
                L.append(f'- {sp}: {v}')
        L.append('')
    if not any_off:
        L += ['Not evaluated yet.', '']
    if rep.get('extension'):
        L += ['## Extension', '', f'{rep["extension"]}', '']
    L += ['## Diagnostics (last validation)', '']
    for n, r in rep['runs'].items():
        L.append(f'### {r["title"]} ({r["status"]}, step {r["step"]})')
        for d in r['diagnosis']:
            L.append(f'- {d}')
        for k, v in (r.get('diag_last') or {}).items():
            if k in SELECTION_CORE and v:
                L.append(f'- {k}: ' + ', '.join(f'{a}={f(b, 3) if isinstance(b, float) else b}' for a, b in v.items()))
        if r.get('pooled'):
            L.append(f'- pooled: corr(g, mean log z*) {f(r["pooled"].get("corr_g_gt"), 3)}, corr(g, log f) '
                     f'{f(r["pooled"].get("corr_g_logf"), 3)} ({r["pooled"].get("note")})')
        L.append('')
    L += ['Long-term targets (not promised within 20 h): NYU AbsRel < 0.08 meaningful, < 0.06 competitive, ~0.045 '
          'ambitious; a large DIODE-outdoor improvement.', '']
    return '\n'.join(L)


def write(P: Pr.Paths, st: dict) -> Path:
    rep = build(P, st)
    Pr.write_json(P.state / 'report.json', rep)
    out = P.state / 'report.md'
    tmp = out.with_name('report.md.tmp')
    tmp.write_text(markdown(rep))
    tmp.replace(out)
    return out


if __name__ == '__main__':
    P = Pr.Paths()
    print(write(P, Pr.read_json(P.state / 'state.json', {}) or {}))
