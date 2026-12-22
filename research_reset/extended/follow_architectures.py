"""Apply the synthetic gates after their workers exit and schedule eligible RGB transfer."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from research_reset.architecture_v1.s12.probe import save
from research_reset.prep.net import sha256_file
from .architecture_decision import HERE
from .distribution_queue import verify_source, wait_for_processes


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--after-pid', action='append', type=int, required=True)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--transfer-source', type=Path, required=True)
    args = parser.parse_args(argv[1:])
    verify_source(args.snapshot)
    verify_source(args.transfer_source)
    out = HERE/'experiments'/'E028'/'queue.json'
    if out.exists():
        raise FileExistsError('E028 follow-up queue is already registered')
    state = dict(phase='waiting', predecessor_pids=args.after_pid, started_unix=time.time(),
                 source_sha256=sha256_file(args.snapshot), transfer_sha256=sha256_file(args.transfer_source),
                 decisions={}, transfers={})
    save(out, state)
    print(f'E028 verifies synthetic runs after worker PIDs {args.after_pid} exit', flush=True)
    wait_for_processes(args.after_pid)
    state['phase'] = 'verifying_synthetic_results'
    failed = False
    for study in ('E020', 'E021', 'E030'):
        print(f'Checking {study} study receipt and gate', flush=True)
        decision = [sys.executable, '-u', '-m', 'research_reset.extended.architecture_decision', '--study', study]
        status = subprocess.run(decision, cwd=HERE.parents[1], check=False).returncode
        if status:
            state['decisions'][study] = 'study_incomplete_or_unverified'
            failed = True
        else:
            result = json.loads((HERE/'experiments'/study/'decision.json').read_text())
            state['decisions'][study] = 'pass' if result['gate_passed'] else 'does_not_advance'
        save(out, state)
    for study in ('E020', 'E021'):
        if state['decisions'][study] != 'pass':
            continue
        verify_source(args.transfer_source)
        state.update(phase='transfer', active=study)
        save(out, state)
        command = [sys.executable, '-u', '-m', 'research_reset.extended.train_natural_depth',
                   '--mechanism', study, '--snapshot', str(args.transfer_source), '--wait-turn']
        log = HERE/'logs'/f'E028-{study}.log'
        with log.open('a') as handle:
            status = subprocess.run(command, cwd=HERE.parents[1], check=False,
                                    stdout=handle, stderr=subprocess.STDOUT).returncode
        (HERE/'logs'/f'E028-{study}.exit').write_text(f'{status}\n')
        state['transfers'][study] = status
        failed |= bool(status)
        save(out, state)
        print(f'E028/{study} exited {status}; see {log}', flush=True)
    state.update(phase='needs_review' if failed else 'complete', active=None, ended_unix=time.time())
    save(out, state)
    return 1 if failed else 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
