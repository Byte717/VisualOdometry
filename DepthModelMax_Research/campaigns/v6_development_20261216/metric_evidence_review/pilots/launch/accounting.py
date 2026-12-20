"""Cumulative download accounting for the pilots. READ-ONLY with respect to the shared ledger (campaign/download_ledger.json is never written).

cumulative = shared ledger total (read)
           + every pilot-side byte that is NOT already merged into the shared ledger:
               * bytes of successful downloads whose proposal has not been merged (a proposal counts as merged when a shared-ledger entry has the same destination and byte count),
               * bytes received by FAILED attempts (network error, byte-cap abort, checksum mismatch, abandoned partial file),
               * bytes of retries (each retry is its own attempt record),
               * bytes of orphaned `*.part` files left by a crash and not yet logged.
remaining  = ledger limit - cumulative. `fetch_asset.fetch` re-evaluates `remaining` before EVERY attempt, so a retry loop cannot exceed the budget.
"""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

from ..common import runtime as RT


def attempts_file():
    return RT.runs_dir() / 'download_attempts.jsonl'


def proposals_file():
    return RT.runs_dir() / 'ledger_proposals.jsonl'


def log_attempt(**rec):
    f = attempts_file()
    f.parent.mkdir(parents=True, exist_ok=True)
    rec = {'id': uuid.uuid4().hex[:12], 't': time.strftime('%Y-%m-%dT%H:%M:%S%z'), **rec}
    with open(f, 'a') as fh:
        fh.write(json.dumps(rec) + '\n')
    return rec


def read_jsonl(p):
    p = Path(p)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def shared_ledger():
    p = RT.ledger_file()
    d = json.loads(p.read_text())
    failed = {}
    for e in d.get('entries', []):
        for x in e.get('detail', []) if e.get('kind') == 'failed_transfers' else []:
            k = (x['url'], x['status'], int(x['bytes']))
            failed[k] = failed.get(k, 0) + 1
    return {'total': int(d['downloaded_bytes_total']), 'limit': int(d['limit_bytes']), 'dests': {(e.get('dest'), int(e.get('actual_bytes') or 0)) for e in d.get('entries', [])}, 'failed_merged': failed}


def orphan_part_bytes():
    base = RT.pilot_base()
    return sum(p.stat().st_size for p in base.rglob('*.part')) if base.exists() else 0


def breakdown():
    led = shared_ledger()
    att = read_jsonl(attempts_file())
    ok = [a for a in att if a['status'] == 'ok']
    bad_all = [a for a in att if a['status'] != 'ok']
    budget, bad = dict(led['failed_merged']), []
    for a in bad_all:                                                           # failed attempts already merged into the shared ledger (kind 'failed_transfers') are not counted twice
        k = (a['url'], a['status'], int(a['bytes']))
        if budget.get(k, 0) > 0:
            budget[k] -= 1
        else:
            bad.append(a)
    merged = [a for a in ok if (a['dest'], a['bytes']) in led['dests']]
    unmerged_ok = [a for a in ok if (a['dest'], a['bytes']) not in led['dests']]
    orph = orphan_part_bytes()
    out = {'shared_ledger_bytes': led['total'], 'limit_bytes': led['limit'], 'successful_unmerged_bytes': sum(a['bytes'] for a in unmerged_ok),
           'failed_attempt_bytes': sum(a['bytes'] for a in bad), 'failed_attempts': len(bad_all), 'failed_attempts_merged': len(bad_all) - len(bad), 'retries': sum(1 for a in att if a.get('retry_index', 0) > 0),
           'merged_proposals': len(merged), 'unmerged_proposals': len(unmerged_ok), 'orphan_part_bytes': orph}
    out['pilot_side_unmerged_bytes'] = out['successful_unmerged_bytes'] + out['failed_attempt_bytes'] + orph
    out['cumulative_bytes'] = out['shared_ledger_bytes'] + out['pilot_side_unmerged_bytes']
    out['remaining_bytes'] = out['limit_bytes'] - out['cumulative_bytes']
    out['session_bytes'] = sum(a['bytes'] for a in att) + orph                         # everything this pilot campaign has pulled: successes (merged or not), failures, retries, partials
    cap = session_cap()
    out['session_cap_bytes'] = cap
    out['session_remaining_bytes'] = None if cap is None else cap - out['session_bytes']
    out['remaining_bytes'] = out['remaining_bytes'] if cap is None else min(out['remaining_bytes'], out['session_remaining_bytes'])
    return out


def session_cap():
    """Owner-granted bounded allowance for this pilot campaign (AUTHORIZATION.json: session_download_cap_bytes), counted in addition to the overall ledger limit."""
    f = RT.auth_file()
    if not f.exists():
        return None
    try:
        c = json.loads(f.read_text()).get('session_download_cap_bytes')
    except Exception:
        return None
    return int(c) if c is not None else None


def remaining_bytes():
    return int(breakdown()['remaining_bytes'])
