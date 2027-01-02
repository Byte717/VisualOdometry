#!/usr/bin/env python3
"""Progress of the runs on the GPU machine, seen from this computer.

  ./progress           one look
  ./progress -w        refresh every 60 s (-w 20 for every 20 s); Ctrl+C stops.  A short window shows the top part.

The machine's address is read from box.local beside this file, which is not in git:
  host=user@address
  port=22
  folder=/path/to/the/copy/of/this/repository

Nothing is changed on the GPU machine: this file is piped to its python, which reads the run folders and prints JSON.
Standard library only.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

CAMPAIGNS = (('Side-by-side', 'depthpro75_20261227/rtx4080'), ('New designs', 'why_20261228/rtx4080'),
             ('Overnight', 'overnight_20261229/rtx4080'), ('Study', 'recurrent_depth_20261228/rtx4080'))
TIMED_AS = {'detail12_moge5_blur_vitb': 'detail_vitb',     # never timed yet: same encoder, older decoder
            'detail12_moge5_blur_fine': 'detail12_moge5_blur', 'moge_s_blur_fine': 'moge_s_blur',
            'moge_b_blur': 'moge_s_blur', 'detail12_moge5_blur_taught': 'detail12_moge5_blur',
            'detail12_moge5_blur_1600': 'detail12_moge5_blur'}
SLOWER = {'moge_b_blur': 1.5, 'detail12_moge5_blur_taught': 1.5, 'detail12_moge5_blur_1600': 1.3}   # guesses until run
LOOPS = {'lt2': ('blocks 9-12 twice, tied', 1.1), 'lu2': ('blocks 9-12 twice, untied', 1.1), 'lt4': ('blocks 9-12 four times, tied', 1.2),
         'lu4': ('blocks 9-12 four times, untied', 1.2), 'lt4v': ('four passes, random count', 1.15), 'lm2': ('blocks 5-8 twice, tied', 1.1),
         'lt4i': ('four passes, every pass supervised', 1.3), 'lt4a': ('four passes, residual to pass 1', 1.2), 'lmu2': ('blocks 5-8 twice, untied', 1.1)}
for _key, (_label, _slower) in LOOPS.items():                    # stage 27: timed as the baseline until run (measured step times, synthetic)
    TIMED_AS['detail12_moge5_blur_' + _key] = 'detail12_moge5_blur'
    SLOWER['detail12_moge5_blur_' + _key] = _slower
HELD = ('Study',)                 # paused on the owner's word (2026-12-30): nothing resumes it until asked
COSTS = ('recurrent_depth_20261228/manifests/cost.json', 'why_20261228/manifests/cost.json')   # for the time estimates
DOWNLOAD = 'DepthModelMax_Research/.scratch/more_data_20261228'     # written by more_data.py
BAR = 'moge_s'        # the design to beat
MARGIN = 0.05         # under 5 % counts as no difference (the screen rule in PREREG.md)
OURS, THEIRS = 'detail12_moge5_blur_all', ('moge_s_blur_all', 'reference_fit_blur_all')   # today's recipe, and its MoGe-2
STALE = 6 * 60        # a running job that has not logged for this long is flagged

NAMES = {
    **{'detail12_moge5_blur_' + k: 'Ours: ' + v[0] for k, v in LOOPS.items()},
    'moge_s': 'MoGe-2 copy, own readout', 'depthpro_s': 'Depth Pro copy',
    'depthpro_s_nofov': 'Depth Pro copy, no focal net', 'depthpro_s_one': 'Depth Pro copy, one shared ViT',
    'detail_depth': 'Ours: base design', 'ray_range': 'Ours: ray range', 'tile_depth': 'Ours: tiles',
    'detail_shared': 'Ours: layers looped x4', 'detail_once': 'Ours: same layers run once',
    'detail_untied': 'Ours: separate layers', 'detail_loop': 'Ours: loop replay', 'detail12': 'Ours: 12 encoder layers',
    'detail_depth_8700': 'Ours: base, 8700 steps', 'detail_local': 'Ours: MoGe-like shape loss',
    'detail_depth_wide': 'Ours: zoom crops 1-2x', 'detail_depth_narrow': 'Ours: zoom crops 1-1.25x',
    'detail_ray_wide': 'Ours: camera rays as input', 'detail_focal_wide': 'Ours: separate focal branch',
    'detail_depth_jepa_mask': 'Ours: JEPA pretraining (mask)', 'detail_depth_jepa_dense': 'Ours: JEPA pretraining (dense)',
    'detail_pyramid': 'Ours: pyramid decoder', 'detail_patches': 'Ours: MoGe-like losses',
    'detail12_affine': 'Ours: 12 layers + shape loss', 'reference_simple': 'MoGe-2 copy, our simple loss',
    'reference_fit': 'MoGe-2 copy, better readout',
    'reference_fit_all': 'MoGe-2 better readout, all photos', 'detail_vitb': 'Ours: bigger encoder (ViT-B)',
    'detail12_all': 'Ours: 12 layers, all photos', 'moge_s_all': 'MoGe-2 copy, all photos',
    'detail12_all16k': 'Ours: 12 layers, all, 2x steps', 'detail12_patches': 'Ours: 12 layers, MoGe losses',
    'detail12_split': 'Ours: 12 layers, split losses',
    'detail12_moge': 'Ours: 12 layers, MoGe-2 loss', 'detail12_moge5': 'Ours: 12 layers, MoGe-2 loss x5',
    'detail12_moge5_split': 'Ours: MoGe loss x5, size apart',
    'detail12_moge5_all': 'Ours: MoGe loss x5, all photos',
    'detail12_blur_all': 'Ours: blurred training, all', 'detail12_metric_all': 'Ours: no focal in depth, all',
    'detail12_moge5_blur_all': 'Ours: MoGe x5, blurred, all',
    'moge_s_blur_all': 'MoGe-2 copy, blurred, all', 'reference_fit_blur_all': 'MoGe-2 better, blurred, all',
    'detail12_moge5_blur_all16k': 'Ours: blurred, twice as long', 'reference_fit_blur_all_ema': 'MoGe-2 better, weights averaged',
    'detail12_moge5_blur_all_ema': 'Ours: weights averaged', 'moge_s_blur_all_ema': 'MoGe copy, weights averaged',
    'detail12_moge5_blur_all_centred': 'Ours: blurred, centred', 'moge_s_blur_all_centred': 'MoGe copy, centred',
    'reference_fit_blur_all_centred': 'MoGe-2 better, centred',
    'detail12_moge5_blur_all_still': 'Ours: some photos untouched', 'detail12_moge5_blur_all_still_centred': 'Ours: untouched, centred',
    'detail12_moge5_blur_all_still_ema': 'Ours: untouched, averaged', 'moge_s_blur_all_still': 'MoGe copy, untouched photos',
    'reference_fit_blur_all_still': 'MoGe-2 better, untouched', 'moge_s_blur_all_still_ema': 'MoGe copy, untouched, avg.',
    'reference_fit_blur_all_still_ema': 'MoGe better, untouched, avg.', 'moge_s_blur_all_still_centred': 'MoGe copy, untouched, centred',
    'reference_fit_blur_all_still_centred': 'MoGe better, untouched, centr.',
    'detail12_moge5_blur_all_still16k': 'Ours: untouched, 2x steps', 'detail12_moge5_blur_all_still_lr3e5': 'Ours: encoder rate x3',
    'detail12_moge5_blur_all_still_lr1e4': 'Ours: encoder rate x10', 'detail12_moge5_blur_all_still_rooms': 'Ours: more rendered rooms', 'detail12_moge5_blur_all_still_lr3e6': 'Ours: encoder rate /3',
    'moge_s_blur_all_still_rooms': 'MoGe copy, more rooms', 'detail12_moge5_blur_all_still_rooms16k': 'Ours: more rooms, 2x steps',
    'detail12_moge5_blur_vitb_all_still_rooms': 'Ours: bigger encoder, more rooms', 
    'moge_b_blur_all_still_rooms': 'MoGe copy, bigger (ViT-B)', 'moge_b_blur_all_still_rooms_ema': 'MoGe copy bigger, averaged',
    'reference_fit_b_blur_all_still_rooms': 'MoGe better, bigger', 'reference_fit_b_blur_all_still_rooms_ema': 'MoGe better, bigger, avg.',
    'detail12_moge5_blur_taught_all_still_rooms': 'Ours: taught by bigger one', 'detail12_moge5_blur_1600_all_still_rooms': 'Ours: 1600 tokens',
    'detail12_moge5_blur_fine_all_still_rooms': 'Ours: finest loss switched on', 'moge_s_blur_fine_all_still_rooms': 'MoGe copy: finest loss on',
   'gate_still': 'Check: keep untouched photos?',
    'moge_s_all_s1': 'MoGe copy, all photos, repeat', 'reference_fit_all_s1': 'MoGe copy read better, repeat',
    'detail12_moge5_rel_all': 'Ours: size trained as scored', 'detail12_moge5_rel': 'Ours: size trained as scored',
}
# (A, B, question, kind): "better" asks whether A beats B, "same" whether A keeps up with B.  From PREREG.md.
QUESTIONS = (
    ('detail12_all', 'reference_fit_all', 'Equal photos, MoGe-2 read its best way: keeping up?', 'same'),
    ('detail12_patches_all', 'detail12_all', 'Do the MoGe-like losses help on 12 layers?', 'better'),
    ('detail12_moge5', 'detail12', "Does MoGe-2's loss help our design?", 'better'),
    ('detail12_moge5', 'reference_fit', 'With its loss, does our design keep up with MoGe-2?', 'same'),
    ('detail12_moge5_split', 'detail12_moge5', 'Does judging size apart help further?', 'better'),
    ('detail12_moge5_all', 'reference_fit_all', 'Best loss, equal photos: keeping up with MoGe-2?', 'same'),
    ('detail12_all', 'detail12', 'Do 4x more photos help our design?', 'better'),
    ('moge_s_all', 'moge_s', 'Do 4x more photos help the MoGe-2 copy?', 'better'),
    ('detail12_all', 'moge_s_all', 'On equal photos, does our design keep up with MoGe-2?', 'same'),
    ('detail12_all16k', 'detail12_all', 'Does training twice as long help?', 'better'),
    ('detail_vitb', 'detail12', 'Does a bigger encoder help?', 'better'),
    ('detail_pyramid', 'detail12', 'Does the new pyramid decoder help?', 'better'),
    ('detail_patches', 'detail_depth', 'Do MoGe-like losses help our design?', 'better'),
    ('detail12_affine', 'detail12', 'Does a shape-only loss help?', 'better'),
    ('reference_simple', 'reference_fit', 'Is our simple loss as good as MoGe-2\'s, on its own network?', 'same'),
    ('detail_shared', 'detail_once', 'Does looping the layers 4 times beat running them once?', 'better'),
    ('detail_shared', 'detail_untied', 'Do looped layers keep up with separate ones (fewer weights)?', 'same'),
    ('detail_shared', 'detail_depth', 'Does the looped design beat our base design?', 'better'),
    ('detail12', 'detail_depth', 'Do four more encoder layers help?', 'better'),
    ('detail_local', 'detail_depth', 'Does a MoGe-like shape loss help our design?', 'better'),
    ('detail_loop', 'detail_depth', 'Does loop replay help?', 'better'),
    ('detail_loop', 'detail12', 'Is replay as good as real extra layers?', 'same'),
    ('detail_focal_wide', 'detail_depth_wide', 'Does a separate focal branch help?', 'better'),
    ('detail_ray_wide', 'detail_depth_wide', 'Does giving it camera rays help?', 'better'),
    ('detail_depth_wide', 'detail_depth_narrow', 'Does training on wider zooms help?', 'better'),
    ('detail_depth_jepa_mask', 'detail_depth_8700', 'Does JEPA pretraining beat more labelled steps?', 'better'),
    ('detail_depth_jepa_dense', 'detail_depth_jepa_mask', 'Is dense JEPA better than mask JEPA?', 'better'),
)


# ---------------------------------------------------------------- runs on the GPU machine

def _read(path: Path) -> str:
    try:
        return path.read_text(errors='replace')
    except OSError:
        return ''


def _json(path: Path, default):
    try:
        return json.loads(_read(path))
    except ValueError:
        return default


def _lines(path: Path) -> list:
    out = []
    for line in _read(path).splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass                                    # a half-written last line
    return out


def _processes() -> list:
    found = []
    for d in Path('/proc').iterdir():
        if d.name.isdigit():
            cmd = _read(d / 'cmdline').replace('\0', ' ')
            if 'research_reset.match' in cmd:
                state = re.search(r'^State:\s+(\S)', _read(d / 'status'), re.M)
                found.append((int(d.name), cmd, state.group(1) if state else '?'))
    return found


def _gpu():
    for exe in ('/usr/lib/wsl/lib/nvidia-smi', 'nvidia-smi'):
        try:
            out = subprocess.run([exe, '--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu',
                                  '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=15)
            if out.returncode == 0:
                return [int(float(x)) for x in out.stdout.splitlines()[0].split(',')]
        except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
            pass
    return None


def _job(base: Path, job: dict, procs: list, ended: dict) -> dict:
    run = job['run']
    args = [str(a) for a in job.get('args', [])]
    after = dict(zip(args, args[1:]))
    folder = base / 'experiments' / run
    item = {'run': run, 'model': after.get('--model'), 'steps': int(after.get('--steps', 0))}
    result = _json(folder / 'result.json', {})
    mine = [p for p in procs if ' --run %s ' % run in p[1] + ' ']
    end = ended.get(run)
    if result.get('status') == 'complete' or (end and end.get('exit') == 0):
        item['status'] = 'done'
    elif mine:
        item['status'] = 'paused' if mine[0][2] in 'Tt' else 'running'
    else:
        item['status'] = 'failed' if end else 'waiting'
    log = folder / 'train.jsonl'
    rows = [r for r in _lines(log) if 'step' in r and 'seconds' in r]
    if rows:
        first, last = rows[-min(11, len(rows))], rows[-1]
        item['step'] = last['step']
        item['age'] = max(0.0, time.time() - log.stat().st_mtime)
        span = last['step'] - first['step']
        recent = (last['seconds'] - first['seconds']) / span if span > 0 else last['seconds'] / max(1, last['step'])
        item['sps'] = recent if item['status'] != 'done' else last['seconds'] / max(1, last['step'])
        losses = [r['loss'] for r in rows if 'loss' in r]
        item['bad_loss'] = any(not math.isfinite(x) for x in losses[-20:])
        tail = [x for x in losses[3:] if math.isfinite(x)]
        if len(tail) >= 8:
            n = min(40, len(tail))
            item['curve'] = [statistics.median(tail[i * len(tail) // n:(i + 1) * len(tail) // n]) for i in range(n)]
        if len(losses) >= 40:
            item['loss_early'], item['loss_now'] = statistics.median(losses[5:25]), statistics.median(losses[-20:])
    if item['status'] == 'done' and result.get('splits'):
        item['splits'] = {k: {m: v.get(m) for m in ('absrel', 'absrel_si')} for k, v in result['splits'].items()}
        item['params'] = result.get('params')
    if item['status'] == 'failed':
        item['tail'] = _read(base / 'logs' / (run + '.log')).strip().splitlines()[-2:]
    return item


def collect() -> dict:
    root = Path('DepthModelMax_Research/campaigns')
    procs = _processes()
    out = {'now': time.time(), 'gpu': _gpu(), 'disk_free_gb': shutil.disk_usage('.').free / 1e9,
           'cost': {}, 'queues': []}
    for table in COSTS:
        out['cost'].update({k: v for k, v in _json(root / table, {}).items() if isinstance(v, dict)})
    for title, sub in CAMPAIGNS:
        base = root / sub
        jobs = _json(base / 'manifests/jobs.json', [])
        jobs = jobs.get('jobs', []) if isinstance(jobs, dict) else jobs
        ended = {}
        for e in _lines(base / 'events.jsonl'):
            if e.get('event') == 'job_start':
                ended.pop(e.get('run'), None)
            elif e.get('event') == 'job_end':
                ended[e.get('run')] = e
        queue = [p for p in procs if re.search(r'research_reset\.match\.(queue|remote\.nightqueue)\b', p[1]) and sub + '/manifests/jobs.json' in p[1]
                 and not p[1].startswith('sh ')]
        launcher = 'run_d.sh' if (base / 'run_d.sh').exists() else 'run_after.sh'      # brief D's launcher never continues the paused study
        wrapper = _read(base / ('logs/pid_d' if launcher == 'run_d.sh' else 'logs/pid')).strip()
        out['queues'].append({'title': title, 'folder': str(base), 'alive': bool(queue),
                              'starting': not queue and wrapper.isdigit() and Path('/proc', wrapper).exists(),
                              'begun': bool(queue or wrapper) or (base / 'events.jsonl').exists(),
                              'own_script': (base / launcher).exists(), 'launcher': launcher,
                              'paused': bool(queue) and queue[0][2] in 'Tt',
                              'jobs': [_job(base, j, procs, ended) for j in jobs]})
    out['downloads'] = []
    for source in ('arkit', 'hypersim'):
        status = _json(Path(DOWNLOAD) / ('status_%s.json' % source), None)
        if status:
            status['alive'] = any('remote.more_data %s' % source in p[1] for p in procs)
            out['downloads'].append(status)
    return out


# ---------------------------------------------------------------- picture on this computer

COLOUR = True


def paint(text: str, *styles: str) -> str:
    codes = {'bold': '1', 'dim': '2', 'red': '31', 'green': '32', 'yellow': '33', 'blue': '34', 'cyan': '36'}
    return '\033[%sm%s\033[0m' % (';'.join(codes[s] for s in styles), text) if COLOUR and styles else text


def meter(share: float, width: int, colour: str = 'cyan') -> str:
    filled = int(round(min(1.0, max(0.0, share)) * width))
    return paint('\u2588' * filled, colour) + paint('\u2591' * (width - filled), 'dim')


def chart_bar(value: float, scale: float, width: int, colour: str, mark=None) -> str:
    """A bar from zero, in eighths of a character; mark draws the value to beat as a dotted line."""
    full, rest = divmod(int(round(min(1.0, value / scale) * width * 8)), 8)
    cells = ['\u2588'] * full + ([' \u258f\u258e\u258d\u258c\u258b\u258a\u2589'[rest]] if rest else [])
    cells = (cells + [' '] * width)[:width]
    if mark is None:
        return paint(''.join(cells), colour)
    at = min(width - 1, int(mark / scale * width))
    return paint(''.join(cells[:at]), colour) + paint('\u250a', 'bold') + paint(''.join(cells[at + 1:]), colour)


def sparkline(curve: list) -> str:
    high, low = max(curve), min(curve)
    low = min(low, high - 0.1 * abs(high) - 1e-9)             # a flat loss must look flat
    return ''.join('\u2581\u2582\u2583\u2584\u2585\u2586\u2587\u2588'[int(7.999 * (x - low) / (high - low))] for x in curve)


def design_of(run: str):
    m = re.match(r'^(.*?)(?:_s(\d))?__long$', run)
    return (m.group(1), int(m.group(2) or 0)) if m else (None, 0)


def span(minutes: float) -> str:
    minutes = max(1, int(round(minutes)))
    return '%d min' % minutes if minutes < 60 else '%d h %02d min' % (minutes // 60, minutes % 60)


def clock(seconds_from_now: float) -> str:
    return time.strftime('%a %H:%M', time.localtime(time.time() + seconds_from_now))


def seconds_per_gflop(data: dict) -> float:
    rates = [j['sps'] / data['cost'][j['model']]['train_GFLOP_per_photo'] for q in data['queues'] for j in q['jobs']
             if j['status'] == 'done' and j.get('sps') and j.get('model') in data['cost']]
    return statistics.median(rates) if rates else 0.0009


def minutes_left(job: dict, data: dict, rate: float) -> float:
    if job['status'] == 'done':
        return 0.0
    cost = data['cost'].get(job.get('model') or '', {}).get('train_GFLOP_per_photo')
    took = lambda model: [j['sps'] for q in data['queues'] for j in q['jobs']
                         if model and j['status'] == 'done' and j.get('sps') and j.get('model') == model]
    same = took(job.get('model')) or took(TIMED_AS.get(job.get('model')))        # what this model, or its like, took before
    scale = 1.0 if took(job.get('model')) else SLOWER.get(job.get('model'), 1.0)
    guess = statistics.median(same) * scale if same else rate * cost if cost else 0.05
    sps = job['sps'] if job.get('sps') and job['status'] == 'running' else guess
    return max(0, job['steps'] - job.get('step', 0)) * sps / 60 + 3          # about 3 min to score a run


def current_lines(job: dict, data: dict, rate: float) -> list:
    design, seed = design_of(job['run'])
    name = NAMES.get(design, job['run'].replace('__long', ''))
    done = job.get('step', 0) / max(1, job['steps'])
    lines = ['  now   %s  %s' % (paint(name, 'bold'), paint('seed %d' % seed, 'dim')),
             '        %s %3.0f%%  step %d of %d  %s' % (meter(done, 30), 100 * done, job.get('step', 0), job['steps'],
                                                   paint('%.2f s/step' % job['sps'], 'dim') if job.get('sps') else '')]
    if not job.get('steps'):
        return [lines[0], '        ' + paint('scoring saved weights, a few minutes', 'dim')]
    if job.get('curve'):
        lines.append('        %s %s' % (paint(sparkline(job['curve']), 'yellow'), paint('loss since the start', 'dim')))
    health = []
    if job['status'] == 'paused':
        health.append(paint('paused on purpose', 'yellow'))
    elif job.get('age', 0) > STALE:
        health.append(paint('NO UPDATE for %s: may be stuck' % span(job['age'] / 60), 'red', 'bold'))
    elif done >= 0.999:
        health.append(paint('trained, now scoring', 'green'))
    else:
        health.append('%s left' % span(minutes_left(job, data, rate)))
    if job.get('bad_loss'):
        health.append(paint('LOSS IS NOT A NUMBER: bad', 'red', 'bold'))
    elif 'loss_now' in job:
        falling = job['loss_now'] < 0.9 * job['loss_early']
        health.append(paint('loss %.2f -> %.2f, %s' % (job['loss_early'], job['loss_now'],
                                                       'learning' if falling else 'barely falling'),
                            'green' if falling else 'yellow'))
    lines.append('        ' + '  |  '.join(health))
    return lines


def results_by_design(data: dict) -> dict:
    out: dict = {}
    for queue in data['queues']:
        for job in queue['jobs']:
            design, seed = design_of(job['run'])
            s = job.get('splits')
            if design and s and 'arkit_dev_U' in s and 'hypersim_dev_U' in s:
                def mean(metric, kind):
                    return (s['arkit_dev_%s' % kind][metric] + s['hypersim_dev_%s' % kind][metric]) / 2
                out.setdefault(design, {}).setdefault(seed, {
                    'dev': mean('absrel', 'U'), 'shape': mean('absrel_si', 'U'), 'known': mean('absrel', 'K'),
                    'params': job.get('params'),
                    'arkit': s['arkit_dev_U']['absrel'], 'hyp': s['hypersim_dev_U']['absrel'],
                    'nyu': s.get('nyu_U', {}).get('absrel'), 'nyu_known': s.get('nyu_K', {}).get('absrel')})
    return out


def average(runs: dict, key: str):
    values = [r[key] for r in runs.values() if r.get(key) is not None]
    return sum(values) / len(values) if values else None


def size_of(runs: dict) -> int:
    """The weights of a design, 0 if no result says."""
    return max((r.get('params') or 0 for r in runs.values()), default=0)


def against(value: float, reference: float):
    change = (value - reference) / reference
    if change <= -MARGIN:
        return change, 'green', '%.0f%% better' % (-100 * change)
    if change >= MARGIN:
        return change, 'red', '%.0f%% worse' % (100 * change)
    return change, 'yellow', 'level (%+.0f%%)' % (100 * change)


def photos(design: str) -> str:
    """Which runs may be compared: '_all' runs had four times the photos; untouched-photo, centred and averaged runs are
    compared only with MoGe-2 runs that had the same."""
    return '_all' + ''.join(t for t in ('_still', '_rooms', '_centred', '_ema') if t in design) if '_all' in design else ''


def bar_of(res: dict, group: str = ''):
    """The score to beat: the MoGe-2 copy trained on the same photos, read whichever way is better for it."""
    found = [d for d in (BAR + group, 'reference_fit' + group, BAR + '_blur' + group, 'reference_fit_blur' + group) if d in res]
    return min(found, key=lambda d: average(res[d], 'dev')) if found else None


def results_lines(res: dict) -> list:
    if not res:
        return ['  none finished yet']
    lines = []
    for key, title in (('dev', 'error'), ('shape', 'shape only (each picture\'s size fixed)')):
        bars = {g: bar_of(res, g) for g in {''} | {photos(d) for d in res}}
        scale = max(average(runs, key) for runs in res.values()) * 1.02
        lines.append(paint('  %s, shorter is better%s' % (title, ', \u250a = MoGe-2 trained on the same photos'
                                                            if bars[''] else ''), 'dim'))
        for design, runs in sorted(res.items(), key=lambda kv: average(kv[1], key)):
            value = average(runs, key)
            best_bar = bars[photos(design)]
            bar = average(res[best_bar], key) if best_bar else None
            verdict, colour = 'to beat' if design == best_bar else '', 'cyan'
            if bar and design != best_bar and size_of(runs) > size_of(res[best_bar]) > 0:
                colour, verdict = 'dim', 'bigger model'          # the goal is a smaller one: no green for a larger one
            elif bar and design != best_bar:
                _, colour, verdict = against(value, bar)
            elif not bar:
                verdict = 'no fair MoGe-2 yet'
            name = NAMES.get(design, design).replace(' (the one to beat)', '')
            if len(runs) > 1:
                name += ' x%d' % len(runs)
            lines.append('  %-31s %s %s %s' % (name[:31], chart_bar(value, scale, 26, colour, None if design == best_bar else bar),
                                             paint('%.3f' % value, 'bold'), paint(verdict, colour)))
        lines.append('')
    return lines[:-1]


def like_for_like(data: dict, res: dict) -> list:
    """The one fair comparison: same photos, same blur, same repeats.  MoGe-2 gets its better readout in each repeat.

    Untouched photos are the newer recipe: shown as soon as both models have a repeat with them, otherwise the old one."""
    for tail, what in (('_still_rooms', 'same training, more rendered rooms'), ('_still', 'same training, untouched photos too'),
                       ('', 'same training')):
        ours, theirs = res.get(OURS + tail, {}), [d + tail for d in THEIRS]
        pairs = [(ours[k], min((res[d][k] for d in theirs if k in res.get(d, {})), key=lambda r: r['dev'])) for k in sorted(ours)
                 if any(k in res.get(d, {}) for d in theirs)]
        if pairs:
            break
    if not pairs:
        return []
    lines = ['', paint('OURS AGAINST MOGE-2', 'bold', 'blue') + paint('   same photos, %s, %d repeat%s each'
                                                                      % (what, len(pairs), 's' if len(pairs) > 1 else ''), 'dim'),
             paint('  %-30s %7s %7s' % ('lower is better', 'ours', 'MoGe-2'), 'dim')]
    for key, title in (('dev', 'error'), ('shape', 'shape only'), ('nyu', 'a camera never trained on')):
        a, b = (sum(p[i][key] for p in pairs) / len(pairs) for i in (0, 1))
        change = a / b - 1
        word, colour = (('level', 'yellow') if abs(change) < MARGIN else
                        ('%.0f%% ahead' % (-100 * change), 'green') if change < 0 else ('%.0f%% behind' % (100 * change), 'red'))
        lines.append('  %-30s %7.3f %7.3f   %s' % (title, a, b, paint(word, colour, 'bold')))
    mine, copy = data['cost'].get(OURS.replace('_all', ''), {}), data['cost'].get(BAR, {})
    if mine and copy:
        lines.append('  %-30s %6.1fM %6.1fM   %s' % ('weights', mine['params_M'], copy['params_M'],
                                                    paint('ours %.0f%% of the size, %.0f%% of the computation'
                                                          % (100 * mine['params_M'] / copy['params_M'],
                                                             100 * mine['inference_GFLOP'] / copy['inference_GFLOP']), 'green')))
    if not tail:
        lines += centred_line(res)
    if len(pairs) == 1:
        lines.append(paint('  One run each: a hint, not a result.', 'yellow', 'bold'))
    lines.append(paint('  Under 5% apart is level.  Identical repeats can differ by 0.025 in error.', 'dim'))
    return lines


def centred_line(res: dict) -> list:
    """The same comparison after the size correction fitted on training photos, applied to both."""
    ours = res.get(OURS + '_centred', {})
    pairs = [(ours[k], min((res[d + '_centred'][k] for d in THEIRS if k in res.get(d + '_centred', {})), key=lambda r: r['dev']))
             for k in sorted(ours) if any(k in res.get(d + '_centred', {}) for d in THEIRS)]
    if not pairs:
        return []
    a, b = (sum(p[i]['dev'] for p in pairs) / len(pairs) for i in (0, 1))
    change = a / b - 1
    word, colour = (('level', 'yellow') if abs(change) < MARGIN else
                    ('%.0f%% ahead' % (-100 * change), 'green') if change < 0 else ('%.0f%% behind' % (100 * change), 'red'))
    return ['  %-30s %7.3f %7.3f   %s' % ('error, size corrected (both)', a, b, paint(word, colour, 'bold')),
            paint('  (corrected: a size fix fitted on training photos, %d repeat%s each)' % (len(pairs), 's' if len(pairs) > 1 else ''), 'dim')]


def question_lines(res: dict) -> list:
    lines, waiting = [], 0
    for a, b, question, kind in QUESTIONS:
        seeds = sorted(set(res.get(a, {})) & set(res.get(b, {})))
        if not seeds:
            waiting += 1
            continue
        runs_a, runs_b = {s: res[a][s] for s in seeds}, {s: res[b][s] for s in seeds}
        change = sum((runs_a[s]['dev'] - runs_b[s]['dev']) / runs_b[s]['dev'] for s in seeds) / len(seeds)
        both = all(average(runs_a, k) < average(runs_b, k) for k in ('arkit', 'hyp'))
        if change >= MARGIN:
            answer = paint('\u2718 NO, %.0f%% worse' % (100 * change), 'red')
        elif change <= -MARGIN and (both or kind == 'same'):
            answer = paint('\u2714 YES, %.0f%% better' % (-100 * change), 'green')
        elif kind == 'same':
            answer = paint('\u2714 YES, level (%+.0f%%)' % (100 * change), 'green')
        elif change <= -MARGIN:
            answer = paint('\u2248 mixed (%+.0f%% overall, but one of the two test sets got worse)' % (100 * change), 'yellow')
        else:
            answer = paint('\u2248 not so far (%+.0f%%, too small to call)' % (100 * change), 'yellow')
        weight = {1: '1 run each: a hint', 2: '2 runs each'}.get(len(seeds), '3 runs each')
        lines += ['  ' + question, '      ' + answer + paint('   ' + weight, 'dim')]
    if waiting:
        lines.append(paint('  %d more questions are waiting for their runs' % waiting, 'dim'))
    return lines


def reading_lines(data: dict, res: dict, problems: list) -> list:
    lines = [paint('  Something needs you: ' + '; '.join(problems), 'red', 'bold') if problems else
             paint('  Health: fine. Nothing needs you.', 'green')]
    ours = {d: r for d, r in res.items() if not d.startswith(('moge', 'depthpro', 'reference')) and '16k' not in d}   # longer runs have no like-for-like copy
    weights = lambda d: data['cost'].get(d.replace('_all16k', '').replace('_all', ''), {}).get('params_M')
    limit = data['cost'].get(BAR, {}).get('params_M')
    if limit:                                           # the goal is a smaller model: larger ones are not "ours to beat with"
        ours = {d: r for d, r in ours.items() if weights(d) is None or weights(d) < limit}
    group = '_all' if bar_of(res, '_all') and any(photos(d) for d in ours) else ''
    newest = {d: r for d, r in ours.items() if photos(d)}
    if newest and not group:
        first = min(newest, key=lambda d: average(newest[d], 'dev'))
        lines.append('  With 4x more photos our best reaches %.3f. MoGe-2 has not run on those yet,'
                     % average(newest[first], 'dev'))
        lines.append('  so that number cannot be compared with it.')
    best_bar = bar_of(res, group)
    ours = {d: r for d, r in ours.items() if photos(d) == group
            and not (best_bar and size_of(r) > size_of(res[best_bar]) > 0)}
    if best_bar and ours:
        best = min(ours, key=lambda d: average(ours[d], 'dev'))
        bar, mine = average(res[best_bar], 'dev'), average(ours[best], 'dev')
        _, colour, verdict = against(mine, bar)
        lines.append('  %s, our best smaller model is "%s":' % ('On all photos' if group else 'On the same photos',
                                                     NAMES.get(best, best).replace('Ours: ', '')))
        lines.append('  %.3f against MoGe-2\'s %.3f, %s.' % (mine, bar, paint(verdict, colour)))
        shape, bar_shape = average(ours[best], 'shape'), average(res[best_bar], 'shape')
        if shape > bar_shape * (1 + MARGIN):
            lines.append('  It trails most on shape: %.3f against %.3f with each picture\'s size fixed.'
                         % (shape, bar_shape))
        cost, mine_model = data['cost'], 'detail12' if best.startswith('detail12') else best
        if BAR in cost and mine_model in cost:
            lines.append(paint('  MoGe-2 has %.1fx the weights and %.1fx the computation of that design.'
                               % (cost[BAR]['params_M'] / cost[mine_model]['params_M'],
                                  cost[BAR]['inference_GFLOP'] / cost[mine_model]['inference_GFLOP']), 'yellow'))
    hurt = []
    for design, runs in res.items():
        nyu, known = average(runs, 'nyu'), average(runs, 'nyu_known')
        if nyu and known and nyu > known * 1.10:
            hurt.append('%s %.3f -> %.3f' % (NAMES.get(design, design).replace(' (the one to beat)', ''), nyu, known))
    if hurt:
        lines.append('  Guessing the camera costs accuracy on a new one (NYU, guessed -> told):')
        lines += ['      ' + h for h in hurt]
    lines.append(paint('  Error: average relative depth error, camera unknown. Lower is better.', 'dim'))
    lines.append(paint('  Shape: the same with each picture\'s size fixed. Under 5% apart is a tie.', 'dim'))
    return lines


def download_lines(data: dict, problems: list) -> list:
    lines = []
    for d in data.get('downloads', []):
        name = {'arkit': 'ARKit (real rooms)', 'hypersim': 'Hypersim (rendered)'}.get(d['source'], d['source'])
        share = d['done'] / max(1, d['planned'])
        if d.get('finished'):
            state = paint('finished', 'green')
        elif d['alive']:
            took = max(1.0, data['now'] - d['started'])
            left = took / d['done'] * (d['planned'] - d['done']) / 60 if d['done'] else None
            state = paint('downloading', 'green') + ('' if left is None else ', about %s left' % span(left))
        else:
            state = paint('STOPPED before finishing', 'red', 'bold')
            problems.append('%s download stopped' % d['source'])
        lines.append('  %-20s %s %s' % (name, meter(share, 20), state))
        skipped = ', %d skipped' % d['failed'] if d.get('failed') else ''
        lines.append(paint('  %-20s %d/%d %s, %d photos, %.1f/%.0f GB%s' % (
            '', d['done'], d['planned'], 'videos' if d['source'] == 'arkit' else 'scenes', d['frames'],
            d['bytes'] / 1e9, d['cap'] / 1e9, skipped), 'dim'))
    return lines


def render(data: dict, config: dict) -> str:
    rate = seconds_per_gflop(data)
    gpu = data.get('gpu')
    top = paint('Depth runs on the GPU machine', 'bold') + paint('   ' + time.strftime('%a %H:%M:%S'), 'dim')
    if gpu:
        top += '\n  card %s %3d%% busy  memory %s %.1f/%.0f GB  %s  disk %.0f GB free' % (
            meter(gpu[0] / 100, 10, 'green'), gpu[0], meter(gpu[1] / gpu[2], 8), gpu[1] / 1024, gpu[2] / 1024,
            paint('%d C' % gpu[3], 'red' if gpu[3] >= 85 else 'green'), data['disk_free_gb'])
    lines, problems, ahead, timeline = [top], [], 0.0, []
    for queue in data['queues']:
        jobs = queue['jobs']
        if not jobs:
            continue
        done = sum(j['status'] == 'done' for j in jobs)
        left = sum(minutes_left(j, data, rate) for j in jobs)
        if jobs and done == len(jobs):
            state = paint('FINISHED', 'green', 'bold')
        elif queue['paused'] and queue['title'] in HELD:
            state = paint('ON HOLD: paused, kept, and will not restart by itself', 'yellow', 'bold')
        elif queue['paused']:
            state = paint('PAUSED until the runs above end', 'yellow', 'bold')
        elif queue['alive']:
            state = paint('RUNNING', 'green', 'bold')
        elif queue['starting']:
            state = paint('NEXT IN LINE' if queue['own_script'] else 'NOT STARTED YET (waiting or checking)', 'yellow', 'bold')
        elif not queue['begun']:
            state = paint('READY, waiting for your go-ahead', 'yellow', 'bold')
        else:
            state = paint('STOPPED with %d runs left' % (len(jobs) - done), 'red', 'bold')
            problems.append('%s queue stopped' % queue['title'])
        lines += ['', '%s  %s   %d of %d runs done' % (paint(queue['title'].upper(), 'bold', 'blue'), state, done, len(jobs))]
        looks = {'done': ('\u2588', 'green'), 'running': ('\u2593', 'yellow'), 'paused': ('\u2593', 'yellow'),
                 'failed': ('\u2588', 'red'), 'waiting': ('\u2591', 'dim')}
        lines.append('  ' + ''.join(paint(*looks[j['status']]) * (3 if len(jobs) <= 20 else 1)
                                    + (' ' if len(jobs) <= 20 else '') for j in jobs))
        if done < len(jobs) and (queue['begun'] or queue['starting']) and not (queue['paused'] and queue['title'] in HELD):
            total = left + (ahead if queue['paused'] else 0)
            if queue['alive']:
                lines.append('  ends in about %s, around %s %s' % (span(total), clock(total * 60), paint('(rough)', 'dim')))
            elif not queue['starting']:
                command = ('nohup setsid sh %s/' + queue.get('launcher', 'run_after.sh') + ' > /dev/null 2>&1 &' if queue['own_script']
                           else 'sh research_reset/match/remote/run.sh .venv/bin/python %s') % queue['folder']
                lines.append(paint('  restart: ssh -p %s %s "cd %s && %s"'
                                   % (config['port'], config['host'], config['folder'], command), 'yellow'))
            timeline.append((queue['title'], ahead, left, queue['alive'] and not queue['paused']))
            ahead += left
        for job in jobs:
            if job['status'] in ('running', 'paused'):
                lines += current_lines(job, data, rate)
                if job['status'] == 'running' and job.get('age', 0) > STALE:
                    problems.append('%s looks stuck' % job['run'])
                if job.get('bad_loss'):
                    problems.append('%s loss is broken' % job['run'])
            if job['status'] == 'failed':
                lines.append(paint('  FAILED %s: %s' % (job['run'], ' / '.join(job.get('tail', []))[:150]), 'red'))
                problems.append('%s failed' % job['run'])
    if timeline and ahead > 0:
        chart = ['', paint('WHAT RUNS WHEN', 'bold', 'blue') + paint('   rough estimate', 'dim')]
        for title, start, length, running in timeline:
            left_edge = int(start / ahead * 40)
            width = max(1, int(round((start + length) / ahead * 40)) - left_edge)
            when = ('until %s' % clock((start + length) * 60) if start < 1 else
                    '%s to %s' % (clock(start * 60), clock((start + length) * 60)))
            chart.append('  %-13s %s%s%s %s' % (title, ' ' * left_edge, paint('\u2588' * width, 'green' if running else 'cyan'),
                                             ' ' * max(0, 40 - left_edge - width), paint(when, 'dim')))
        lines[1:1] = chart
    fetching = download_lines(data, problems)
    if fetching:
        lines += ['', paint('MORE TRAINING PHOTOS', 'bold', 'blue')] + fetching
    res = results_by_design(data)
    lines[1:1] = like_for_like(data, res)                    # first, where a short window still shows it
    lines += ['', paint('FINISHED RUNS, best first', 'bold', 'blue')] + results_lines(res)
    asked = question_lines(res)
    if asked:
        lines += ['', paint('QUESTIONS BEING ASKED', 'bold', 'blue')] + asked
    lines += ['', paint('WHAT IT MEANS', 'bold', 'blue')] + reading_lines(data, res, problems)
    if problems:                                  # also at the top, where a short window cannot hide it
        lines.insert(1, paint('  Something needs you: ' + '; '.join(problems), 'red', 'bold'))
    return '\n'.join(lines)


def fit(text: str, height: int) -> str:
    """Keep the top of the page when the window is too short for all of it."""
    rows = text.split('\n')
    if len(rows) <= height:
        return text
    return '\n'.join(rows[:height] + [paint('  ... %d more lines: make the window taller, or run ./progress once'
                                           % (len(rows) - height), 'dim')])


# ---------------------------------------------------------------- command line

def settings() -> dict:
    path = Path(__file__).resolve().with_name('box.local')
    config = {'port': '22'}
    for line in _read(path).splitlines():
        if '=' in line and not line.lstrip().startswith('#'):
            key, value = line.split('=', 1)
            config[key.strip()] = value.strip()
    if 'host' not in config or 'folder' not in config:
        raise SystemExit('Write host=, port= and folder= lines in %s' % path)
    return config


def fetch(config: dict) -> dict:
    source = Path(__file__).read_bytes()
    out = subprocess.run(['ssh', '-p', config['port'], '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12', config['host'],
                          "cd '%s' && python3 -I - --collect" % config['folder']],
                         input=source, capture_output=True, timeout=90)
    if out.returncode != 0:
        raise OSError((out.stderr.decode(errors='replace').strip().splitlines() or ['no message'])[-1])
    return json.loads(out.stdout)


def main(argc: int, *argv: str) -> int:
    global COLOUR
    args = list(argv[1:])
    if '--collect' in args:
        print(json.dumps(collect()))
        return 0
    COLOUR = '--no-color' not in args and 'NO_COLOR' not in os.environ
    every = 0
    for i, a in enumerate(args):
        if a in ('-w', '--watch'):
            every = int(args[i + 1]) if i + 1 < len(args) and args[i + 1].isdigit() else 60
    config = settings()
    try:
        while True:
            try:
                text = render(fetch(config), config)
                code = 0
            except (OSError, ValueError, subprocess.TimeoutExpired) as error:
                text = paint('Cannot read the GPU machine: %s' % error, 'red', 'bold') + \
                    '\n  Is the Windows PC on, awake and on this network? Runs continue from their checkpoints once restarted.'
                code = 1
            if not every:
                print(text)
                return code
            text = fit(text, max(10, shutil.get_terminal_size((80, 1000)).lines - 4))
            print('\033[2J\033[3J\033[H' + text + paint('\n\n  refreshing every %d s, Ctrl+C to stop' % every, 'dim'), flush=True)
            time.sleep(every)
    except KeyboardInterrupt:
        return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
