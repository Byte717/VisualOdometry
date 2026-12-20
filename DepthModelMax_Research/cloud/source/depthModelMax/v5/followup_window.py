"""Persistent allocation for guarded pretrained-weight adaptation."""
from __future__ import annotations

import shutil
import time
from pathlib import Path

from ..v4.common import sha256_file, write_json
from .config import digest
from .recovery_inputs import read


ARCHIVES = {
    'kitti_reserved': ('KITTI.zip', (0.1, 80.), '598d2c9a722b8acefaad6eddb52dc4586678f5bec21de121587b8f5e62cb001a'),
    'gso_reserved': ('GSO.zip', (0.01, 10.), 'a176dde54ec8a26bec7cbb269c6514987dd781cfa8d335e46120b2f25051cace'),
}
# Pair single-group and joint adaptations with distinct conservative optimizer recipes.
TRIALS = (
    ('decoder', .5, 2.), ('lora', .75, 2.), ('joint', .65, 2.),
    ('decoder', 1., 3.), ('lora', 1.25, 3.), ('joint', 1., 3.),
    ('decoder', .35, 1.), ('lora', .5, 1.), ('joint', .4, 1.),
)


def source_run(folder, source_data, internal):
    saved = read(folder / 'selection.json')
    snapshot = read(folder / 'protocol.json')
    if (digest(saved['selection']) != saved['digest'] or digest(snapshot['plan']) != snapshot['digest']
            or saved['selection']['protocol'] != snapshot['digest'] or snapshot['plan']['source_data'] != source_data
            or snapshot['plan']['internal'] != internal):
        raise ValueError('the initialization run used different training cohorts or lacks an immutable selection')
    entry = saved['selection']['roster'][saved['selection']['accuracy']]
    if (entry.get('kind') != 'guarded' or entry.get('capacity') != 'vitl' or entry.get('method') != 'scale'
            or sha256_file(Path(entry['checkpoint'])) != entry['sha256']):
        raise ValueError('the selected ViT-L scale calibration failed verification')
    result_path = folder / 'pilots' / entry['id'] / 'result.json'
    result = read(result_path)
    if not all(result.get(part, {}).get('passed') for part in ('development', 'confirmation')):
        raise ValueError('the calibration initialization lacks both development gates')
    excluded = [sha for domain in snapshot['plan']['final'].values() for sha in domain['record']['rgb_sha256']]
    return {'run': str(folder), 'selection_digest': saved['digest'], 'calibration': entry,
            'prior_test_hashes': excluded, 'trial_recipes': TRIALS}


def reuse_development(out, protocol):
    prior = Path(protocol['plan']['window']['run'])
    for capacity in ('vitb', 'vitl'):
        source = prior / 'development' / f'{capacity}.json'
        destination = out / 'development' / source.name
        if destination.exists():
            continue
        item = read(source)
        if not all(c.get('status') == 'ok' for role in ('pilot', 'confirmation') for c in item[role].values()):
            raise ValueError(f'{capacity} has incomplete development reference')
        destination.parent.mkdir(exist_ok=True)
        shutil.copy2(source, destination)


def _results(out):
    return [read(f) for f in (out / 'sustained').glob('*/result.json')]


def qualified(results):
    return [r for r in results if r.get('checkpoint') and (r.get('development') or {}).get('passed')
            and (r.get('confirmation') or {}).get('passed')]


def next_window(out, plan, deadline):
    """Alternate qualified continuations with independent recipe and seed trials."""
    if deadline - time.time() < 180:
        return None
    directory = out / 'window_jobs'
    tasks = [read(f) for f in sorted(directory.glob('*.json'))]
    used = {task['parent_name'] for task in tasks if task.get('parent_name')}
    viable = [r for r in qualified(_results(out)) if r['name'] not in used and
              (not r.get('window', {}).get('parent') or r['termination'] != 'development plateau')]
    index = len(tasks)
    base = plan['window']['calibration']
    if viable and index % 2 == 0:
        result = min(viable, key=lambda r: (r['development']['point'], r['name']))
        prior = result['window']
        method, seed, factor, anchor = result['method'], result['seed'], prior['rate_factor'], prior['anchor']
        parent, steps, parent_name = result['checkpoint'], 2048, result['name']
    else:
        trial = sum(not task.get('parent') for task in tasks)
        method, factor, anchor = TRIALS[trial % len(TRIALS)]
        seed = trial // len(TRIALS)
        parent, steps, parent_name = None, 512, None
    name = f'vitl.{method}.w{index:04d}'
    task = {'name': name, 'method': method, 'seed': seed, 'rate_factor': factor, 'anchor': anchor,
            'steps': steps, 'interval': 128, 'calibration': base, 'parent': parent, 'parent_name': parent_name}
    write_json(directory / f'{name}.json', task)
    return name


def wait_for_existing(out, plan, deadline, phase):
    """Let the existing, already-frozen benchmark pass finish on its assigned GPUs."""
    previous = Path(plan['window']['run'])
    progress = read(previous / 'status.json')
    supervisor = read(previous / 'supervisor.json')
    if not progress.get('phase', '').startswith('finished') and supervisor.get('pid'):
        phase(out, 'waiting for previous final evaluation', previous=str(previous), deadline=deadline)
    while time.time() < deadline and not progress.get('phase', '').startswith('finished'):
        pid = supervisor.get('pid')
        process = Path(f'/proc/{pid}/cmdline')
        if not pid or not process.is_file():
            break
        try:
            command = process.read_bytes().split(b'\0')
        except OSError:
            break
        if str(previous).encode() not in command:
            break
        time.sleep(15)
        progress = read(previous / 'status.json')
        supervisor = read(previous / 'supervisor.json')


def shortlist(out, rows):
    """Bound final evaluation to one representative per adaptation family."""
    rank = lambda r: ((r.get('confirmation') or {}).get('point', float('inf')),
                      (r.get('development') or {}).get('point', float('inf')), r['name'])
    verified = qualified(rows)
    families = sorted({r['method'] for r in rows})
    winners = []
    for family in families:
        group = [r for r in verified if r['method'] == family]
        if group:
            winners.append(min(group, key=rank))
            continue
        measured = [r for r in rows if r['method'] == family and r.get('latest_validated_step')]
        if measured:
            winners.append(min(measured, key=rank))
    write_json(out / 'window_shortlist.json', {'evaluated': [r['name'] for r in winners],
                                               'qualified': [r['name'] for r in verified],
                                               'all_trials': len(rows)})
    return winners

