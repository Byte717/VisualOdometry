"""Finalize an unmodified V5 follow-up run without entering its training scheduler."""

import argparse
import os
import time
from pathlib import Path

from depthModelMax.v4.common import FileLock, write_json
from depthModelMax.v5.config import Paths, code_identity, digest
from depthModelMax.v5.followup import phase, schedule, select
from depthModelMax.v5.followup_final import summarize
from depthModelMax.v5.recovery_inputs import read


def freeze(paths, out, protocol, gpus, deadline):
    location = out / 'selection.json'
    saved = read(location)
    if saved is not None:
        if digest(saved['selection']) != saved['digest'] or saved['selection']['protocol'] != protocol['digest']:
            raise ValueError('existing frozen selection does not match the protocol')
        return saved
    if any((out / 'final').glob('*/*/*.json')):
        raise ValueError('reserved measurements already exist without a frozen selection')
    provisional = select(paths, out, protocol)
    write_json(out / 'provisional_selection.json', provisional)
    phase(out, 'development inference profiling', deadline=deadline)
    if not (out / 'development_profiles.json').is_file():
        schedule(paths, out, 'profile', ['selection'], gpus, min(deadline, time.time() + 900))
    selection = provisional['selection']
    proof = read(out / 'development_profiles.json', {})
    best = selection['eligible'][selection['accuracy']]
    eligible = {name: profile['latency_ms_median'] for name, profile in proof.get('models', {}).items()
                if profile.get('status') == 'ok' and best is not None
                and selection['eligible'].get(name) is not None and selection['eligible'][name] <= 1.05 * best}
    if not eligible:
        raise RuntimeError('no eligible benchmarked efficiency finalists')
    selection['efficiency'] = min(eligible, key=lambda name: (eligible[name], name))
    saved = {'selection': selection, 'digest': digest(selection)}
    write_json(location, saved)
    return saved


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--gpus', default='0,1')
    args = parser.parse_args(argv[1:argc])
    out = args.output.resolve()
    gpus = tuple(map(int, args.gpus.split(',')))
    paths = Paths()
    protected = [(paths.runs / name).resolve() for name in ('_v4', '_v5', '_v5_recovery')]
    if not gpus or min(gpus) < 0 or len(set(gpus)) != len(gpus):
        parser.error('expected unique physical GPU indices')
    if any(out.is_relative_to(root) or root.is_relative_to(out) for root in protected):
        parser.error('expected a separate follow-up directory')
    lock = FileLock(out / 'controller.lock')
    if not lock.acquire():
        raise RuntimeError('follow-up controller already running')
    try:
        protocol = read(out / 'protocol.json')
        if digest(protocol['plan']) != protocol['digest'] or protocol['plan']['code'] != code_identity():
            raise ValueError('frozen follow-up protocol or its implementation changed')
        timeline_file = out / 'timeline.json'
        timeline = read(timeline_file)
        stop = read(out / 'training_stop.json')
        timeline.setdefault('training_stopped', stop['drained_at'])
        deadline = timeline['finish_by'] - 600
        write_json(out / 'supervisor.json', {'pid': os.getpid(), 'session': os.getsid(0), 'started': time.time(),
                                             'gpus': gpus, 'mode': 'final evaluation only'})
        frozen = freeze(paths, out, protocol, gpus, deadline)
        selection = frozen['selection']
        names = [selection['accuracy'], selection['efficiency'], 'A.vitl', 'V5-calibration-reference', *selection['roster']]
        jobs = [name for name in dict.fromkeys(names) if name in selection['roster']]
        final_began = timeline.setdefault('final_started', time.time())
        write_json(timeline_file, timeline)
        phase(out, 'reserved final evaluation', selection=selection['accuracy'], finish_by=timeline['finish_by'])
        schedule(paths, out, 'final', jobs, gpus, deadline)
        write_json(out / 'gpu_work_finished.json', {'at': time.time(), 'selection': frozen['digest']})
        result = summarize(out, protocol, frozen, timeline['started'], timeline['training_started'], final_began)
        phase(out, 'finished' if result == 0 else 'finished with incomplete coverage', report=str(out / 'REPORT.md'))
        return result
    finally:
        lock.release()


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
