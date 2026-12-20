"""Preflight + authorisation gate for every pilot step that downloads, installs, or runs a model. READ-ONLY (ps, vm_stat, sysctl, df, ledger JSON).

A step may run only if (a) the owner wrote pilots/AUTHORIZATION.json granting that action, (b) no other V6 / session-2 compute process is running, (c) memory pressure,
swap and disk are acceptable, (d) the planned download fits the remaining ledger budget. There is deliberately no override flag for (b).
Nothing in this module starts a model, downloads, or installs.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

from ..common import runtime as RT

PILOTS = RT.PILOTS
ACTIONS = ('cpu_analysis', 'download_geocalib', 'download_groundingdino_sam2', 'download_kornia_target', 'inference_cpu', 'inference_mps', 'foundation_dense_pass', 'foundation_weights_read')

PRIMARY_PATTERNS = (r'v6_development', r'depthModelMax/v6', r'depthModelMax\.v6', r's2_\d+', r'session2/src', r'pytest.*v6', r'v6\d\d_')
OWN_PATTERN = r'metric_evidence_review/pilots/(tests|launch/preflight)'


def running_primary(ps_text):
    """Lines of `ps -axo pid,etime,command` output whose EXECUTABLE is python/pytest and whose arguments look like V6/session-2 compute. Shell wrappers, editors and this pilot's own
    tests/preflight are ignored (a shell merely mentioning a V6 path is not a compute job)."""
    hits = []
    for line in ps_text.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) < 3:
            continue
        cmd = parts[2]
        exe = cmd.split()[0].rsplit('/', 1)[-1].lower() if cmd.split() else ''
        if not (exe.startswith('python') or exe == 'pytest'):
            continue
        if re.search(OWN_PATTERN, cmd) or 'vscode' in cmd or 'pylance' in cmd or 'pilots.launch' in cmd or 'pilots/tests' in cmd:
            continue
        if any(re.search(p, cmd) for p in PRIMARY_PATTERNS):
            hits.append(line.strip()[:200])
    return hits


def ps_snapshot():
    return subprocess.run(['ps', '-axo', 'pid,etime,command'], capture_output=True, text=True).stdout


def memory_status():
    vm = subprocess.run(['vm_stat'], capture_output=True, text=True).stdout
    page = int(re.search(r'page size of (\d+)', vm).group(1))
    pages = {k: int(v.strip('. ')) for k, v in re.findall(r'^Pages ([a-z ]+):\s+(\d+)\.?', vm, flags=re.M)}
    avail_gb = (pages.get('free', 0) + pages.get('inactive', 0) + pages.get('speculative', 0)) * page / 1e9
    swap = subprocess.run(['sysctl', '-n', 'vm.swapusage'], capture_output=True, text=True).stdout
    m = re.search(r'used = ([\d.]+)([MG])', swap)
    swap_used_gb = float(m.group(1)) / (1024 if m.group(2) == 'M' else 1) if m else float('nan')
    return {'available_gb': avail_gb, 'swap_used_gb': swap_used_gb}


def ledger_remaining():
    """Remaining budget = shared ledger remainder (read-only) minus every pilot-side byte not yet merged into it (see launch/accounting.py)."""
    from . import accounting
    return accounting.remaining_bytes()


def read_authorization():
    f = RT.auth_file()
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    ok = isinstance(d.get('actions'), list) and d.get('granted_by') and d.get('date') and d.get('primary_session_idle_confirmed') is True
    return d if ok else None


def authorised(action, auth=None):
    auth = read_authorization() if auth is None else auth
    return bool(auth) and action in auth['actions']


def preflight(actions, planned_download_bytes=0, ps_text=None, min_available_gb=8.0, max_swap_gb=4.0, min_free_disk_gb=20.0, mem=None, auth=None, ledger_bytes=None):
    """Returns (ok, report). Every failed check is listed; there is no partial pass."""
    rep = {'actions': list(actions), 'checks': {}}
    unknown = [a for a in actions if a not in ACTIONS]
    rep['checks']['known_actions'] = not unknown
    auth = read_authorization() if auth is None else auth
    rep['checks']['authorization'] = bool(auth) and all(a in auth['actions'] for a in actions)
    hits = [] if (RT.is_mock() and ps_text is None) else running_primary(ps_snapshot() if ps_text is None else ps_text)    # mock mode: no real model/data can be reached
    rep['mock_mode'] = RT.is_mock()
    rep['checks']['no_other_v6_compute_running'] = not hits
    rep['other_processes'] = hits
    mem = memory_status() if mem is None else mem
    rep['memory'] = mem
    nothing_heavy = RT.is_mock() and mem is not None and ps_text is None and auth is None      # mock mode: no real model/data is reachable, resource gates are informational
    rep['checks']['memory_available'] = nothing_heavy or mem['available_gb'] >= min_available_gb
    rep['checks']['swap_ok'] = nothing_heavy or (mem['swap_used_gb'] != mem['swap_used_gb']) or mem['swap_used_gb'] <= max_swap_gb
    rep['checks']['disk_free'] = nothing_heavy or shutil.disk_usage(PILOTS).free / 1e9 >= min_free_disk_gb
    rem = ledger_remaining() if ledger_bytes is None else ledger_bytes
    rep['ledger_remaining_bytes'] = rem
    rep['checks']['ledger_budget'] = planned_download_bytes <= rem
    return all(rep['checks'].values()), rep


def main(argc, *argv):
    import sys
    acts = [a for a in argv[1:argc] if a in ACTIONS] or ['inference_cpu']
    ok, rep = preflight(acts)
    print(json.dumps(rep, indent=1))
    print('PREFLIGHT', 'PASS' if ok else 'FAIL (no step may run)')
    return 0 if ok else 1


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
