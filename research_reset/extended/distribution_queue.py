"""Queue the preregistered architecture experiments after existing MPS jobs."""

import argparse
from contextlib import closing
import errno
from pathlib import Path
import select
import subprocess
import sys
import tarfile
import time

from research_reset.architecture_v1.s12.probe import save
from research_reset.prep.net import sha256_file


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STUDIES = ('E020', 'E021')


def wait_for_processes(pids):
    """Observe registered process exits without sleeping or making lock requests."""
    with closing(select.kqueue()) as queue:
        pending = set()
        for pid in pids:
            event = select.kevent(pid, filter=select.KQ_FILTER_PROC,
                                  flags=select.KQ_EV_ADD | select.KQ_EV_ONESHOT, fflags=select.KQ_NOTE_EXIT)
            try:
                queue.control([event], 0)
            except ProcessLookupError:
                continue
            pending.add(pid)
        while pending:
            for event in queue.control(None, len(pending)):
                if event.flags & select.KQ_EV_ERROR and event.data != errno.ESRCH:
                    raise OSError(event.data, f'Could not watch process {event.ident}')
                pending.discard(event.ident)


def verify_source(snapshot):
    """Refuse to execute working code that differs from the archived queue source."""
    with tarfile.open(snapshot, 'r:gz') as source:
        for member in source:
            if member.isfile():
                live = ROOT / member.name
                if not live.is_file() or live.read_bytes() != source.extractfile(member).read():
                    raise ValueError(f'Queued source changed: {live}')


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--after-pid', action='append', type=int, default=[])
    parser.add_argument('--snapshot', type=Path, required=True)
    args = parser.parse_args(argv[1:])
    out = HERE / 'experiments' / 'architecture_queue.json'
    state = dict(phase='verifying', predecessor_pids=args.after_pid, source_sha256=sha256_file(args.snapshot),
                 experiments={study: 'queued' for study in STUDIES}, started_unix=time.time())

    def verified():
        try:
            verify_source(args.snapshot)
            return True
        except (OSError, ValueError, tarfile.TarError) as error:
            state.update(phase='invalid_source', detail=str(error), ended_unix=time.time())
            save(out, state)
            print(f'Queue stopped before executing study: {error}', flush=True)
            return False

    if not verified():
        return 2
    state['phase'] = 'waiting'
    save(out, state)
    print(f'Queued {", ".join(STUDIES)} behind existing PIDs {args.after_pid}', flush=True)
    wait_for_processes(args.after_pid)
    for study in STUDIES:
        if not verified():
            return 2
        state.update(phase='shared_slot', active=study)
        state['experiments'][study] = 'waiting_or_running'
        save(out, state)
        log = HERE / 'logs' / f'{study}.log'
        command = [sys.executable, '-u', '-m', 'research_reset.extended.depth_distributions',
                   '--study', study, '--snapshot', str(args.snapshot), '--wait-turn']
        if (HERE / 'experiments' / study / 'done.json').exists():
            state['experiments'][study] = 'already_complete'
            continue
        with log.open('a') as stream:
            status = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=False).returncode
        exit_path = HERE / 'logs' / f'{study}.exit'
        exit_path.write_text(f'{status}\n')
        state['experiments'][study] = status
        print(f'{study} exited {status}; see {log}', flush=True)
        save(out, state)
        if status:
            state.update(phase='stopped_on_error', ended_unix=time.time())
            save(out, state)
            return status
    state.update(phase='complete', active=None, ended_unix=time.time())
    save(out, state)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
