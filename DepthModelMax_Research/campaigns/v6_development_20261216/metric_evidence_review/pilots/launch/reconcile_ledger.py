"""Merge the pilots' unmerged download records into the authoritative campaign ledger WITHOUT double counting (session 3; the owner authorised the ledger update).
  * each successful proposal in runs/ledger_proposals.jsonl whose (dest, bytes) is not yet an entry of the shared ledger is appended as an entry;
  * bytes received by FAILED attempts (runs/download_attempts.jsonl, status != ok) are appended as ONE aggregate entry (kind 'failed_transfers'), once;
  * downloaded_bytes_total / remaining_bytes are recomputed as (previous total + appended bytes); a pre-merge copy is kept next to the ledger; re-running is a no-op.
Usage: python -B -m pilots.launch.reconcile_ledger [--apply]   (default: dry run, prints what would change)"""
from __future__ import annotations

import json
import shutil
import sys
import time

from ..common import runtime as RT, stage as ST
from . import accounting as AC


def plan():
    f = RT.ledger_file()
    led = json.loads(f.read_text())
    have = {(e.get('dest'), int(e.get('actual_bytes') or 0)) for e in led['entries']}
    add = []
    for p in AC.read_jsonl(AC.proposals_file()):
        if (p['dest'], int(p['actual_bytes'])) in have:
            continue
        add.append({'t': p['t'], 'kind': 'download', 'what': p.get('purpose'), 'source': p['source'], 'dest': p['dest'], 'actual_bytes': int(p['actual_bytes']), 'expected_bytes': p.get('expected_bytes'),
                    'sha256': p.get('sha256'), 'purpose': p.get('purpose'), 'license': p.get('license'), 'cleanup': p.get('cleanup'), 'session': 'v6 session 3 (metric evidence pilots)'})
    bad = [a for a in AC.read_jsonl(AC.attempts_file()) if a['status'] != 'ok']
    already = any(e.get('kind') == 'failed_transfers' and e.get('session') == 'v6 session 3 (metric evidence pilots)' for e in led['entries'])
    if bad and not already:
        add.append({'t': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'kind': 'failed_transfers', 'what': f'{len(bad)} failed/capped download attempt(s) (wasted bytes, counted)', 'actual_bytes': sum(a['bytes'] for a in bad),
                    'detail': [{'url': a['url'], 'status': a['status'], 'bytes': a['bytes'], 'error': a.get('error')} for a in bad], 'purpose': 'metric evidence pilots', 'cleanup': 'nothing stored', 'session': 'v6 session 3 (metric evidence pilots)'})
    return led, add


def main(argc, *argv):
    sys.dont_write_bytecode = True
    led, add = plan()
    n = sum(e['actual_bytes'] for e in add)
    print(f"ledger total {led['downloaded_bytes_total']} B; {len(add)} entries to append ({n} B) -> {led['downloaded_bytes_total'] + n} B; limit {led['limit_bytes']}")
    if '--apply' not in argv:
        print('DRY RUN (add --apply)')
        return 0
    if not add:
        print('nothing to merge')
        return 0
    f = RT.ledger_file()
    shutil.copyfile(f, f.with_name('download_ledger.pre_session3.json')) if not f.with_name('download_ledger.pre_session3.json').exists() else None
    led['entries'].extend(add)
    led['downloaded_bytes_total'] += n
    led['remaining_bytes'] = led['limit_bytes'] - led['downloaded_bytes_total']
    ST.atomic_write_text(f, json.dumps(led, indent=1))
    print(f"merged; ledger total now {led['downloaded_bytes_total']} B, remaining {led['remaining_bytes']} B")
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
