"""Download accounting (actual bytes, failed attempts, retries, unmerged proposals, orphan partials; shared ledger never written) and source-snapshot identification."""
import hashlib
import io
import json
import subprocess
import urllib.error
from pathlib import Path

import pytest

from pilots.common import records, runtime as RT, snapshot
from pilots.launch import accounting as AC, fetch_asset as FA, preflight as PF


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _serve(monkeypatch, plan):
    """plan: list of per-attempt behaviours: ('ok', bytes) | ('drop_after', bytes, n) | ('error',)."""
    calls = {'n': 0}

    class Dropping(_Resp):
        def __init__(self, data, n):
            super().__init__(data)
            self.n, self.sent = n, 0

        def read(self, k=-1):
            if self.sent >= self.n:
                raise ConnectionError('connection reset')
            b = super().read(min(k, self.n - self.sent) if k and k > 0 else self.n - self.sent)
            self.sent += len(b)
            return b

    def fake(url):
        step = plan[min(calls['n'], len(plan) - 1)]
        calls['n'] += 1
        if step[0] == 'error':
            raise urllib.error.URLError('unreachable')
        if step[0] == 'drop_after':
            return Dropping(step[1], step[2])
        return _Resp(step[1])
    monkeypatch.setattr(FA.urllib.request, 'urlopen', fake)
    return calls


def _ledger(world):
    return (world / 'campaign' / 'download_ledger.json').read_bytes()


def test_success_is_counted_and_shared_ledger_is_untouched(world, monkeypatch):
    before = _ledger(world)
    data = b'a' * 5000
    _serve(monkeypatch, [('ok', data)])
    FA.fetch('http://x/f', world / 'dest' / 'f.bin', 5000, hashlib.sha256(data).hexdigest(), action='download_geocalib', check=False)
    b = AC.breakdown()
    assert b['successful_unmerged_bytes'] == 5000 and b['failed_attempt_bytes'] == 0 and b['unmerged_proposals'] == 1
    assert b['cumulative_bytes'] == 1_000_000 + 5000 and b['remaining_bytes'] == 50_000_000 - 1_005_000
    assert _ledger(world) == before
    again = FA.fetch('http://x/f', world / 'dest' / 'f.bin', 5000, hashlib.sha256(data).hexdigest(), action='download_geocalib', check=False)
    assert again['reused'] and AC.breakdown()['cumulative_bytes'] == 1_005_000                      # an existing complete file is not downloaded (or counted) again


def test_failed_attempts_and_retries_count_actual_bytes(world, monkeypatch):
    data = b'b' * 8000
    calls = _serve(monkeypatch, [('drop_after', data, 3000), ('error',), ('ok', data)])
    r = FA.fetch('http://x/g', world / 'g.bin', 8000, None, action='download_geocalib', check=False, retries=3)
    assert r['attempts'] == 3 and calls['n'] == 3
    att = AC.read_jsonl(AC.attempts_file())
    assert [a['status'] for a in att] == ['network_error', 'network_error', 'ok'] and [a['bytes'] for a in att] == [3000, 0, 8000] and [a['retry_index'] for a in att] == [0, 1, 2]
    b = AC.breakdown()
    assert b['failed_attempt_bytes'] == 3000 and b['failed_attempts'] == 2 and b['retries'] == 2
    assert b['cumulative_bytes'] == 1_000_000 + 3000 + 8000                                          # wasted bytes are part of the cumulative total
    assert AC.read_jsonl(AC.proposals_file())[0]['wasted_bytes_failed_attempts'] == 3000


def test_byte_cap_checksum_and_exhausted_retries_are_all_accounted(world, monkeypatch):
    _serve(monkeypatch, [('ok', b'c' * 9000)])
    with pytest.raises(RuntimeError, match='byte cap'):
        FA.fetch('http://x/h', world / 'h.bin', 5000, None, action='download_geocalib', check=False, retries=3)
    att = AC.read_jsonl(AC.attempts_file())
    assert len(att) == 1 and att[0]['status'] == 'capped' and att[0]['bytes'] > 5100                  # not retried; the received bytes are counted
    assert not (world / 'h.bin').exists() and not (world / 'h.bin.part').exists()
    _serve(monkeypatch, [('ok', b'd' * 2000)])
    with pytest.raises(RuntimeError, match='sha256_mismatch'):
        FA.fetch('http://x/i', world / 'i.bin', 2000, '0' * 64, action='download_geocalib', check=False, retries=2)
    assert sum(a['bytes'] for a in AC.read_jsonl(AC.attempts_file()) if a['dest'].endswith('i.bin')) == 6000      # three failed full transfers
    b = AC.breakdown()
    assert b['failed_attempts'] == 4 and b['failed_attempt_bytes'] == att[0]['bytes'] + 6000 and b['successful_unmerged_bytes'] == 0


def test_retries_cannot_overrun_the_budget(world, monkeypatch):
    led = json.loads((world / 'campaign' / 'download_ledger.json').read_text())
    led['limit_bytes'] = led['downloaded_bytes_total'] + 20_000
    (world / 'campaign' / 'download_ledger.json').write_text(json.dumps(led))
    data = b'e' * 9000
    _serve(monkeypatch, [('drop_after', data, 8000)])                                                # every attempt wastes 8000 bytes
    with pytest.raises(RuntimeError, match='budget would be exceeded'):
        FA.fetch('http://x/j', world / 'j.bin', 9000, None, action='download_geocalib', check=False, retries=5)
    att = AC.read_jsonl(AC.attempts_file())
    assert len(att) == 2 and AC.breakdown()['remaining_bytes'] == 4000                                # a third attempt (9000 expected) was refused before starting
    ok, rep = PF.preflight(['download_geocalib'], planned_download_bytes=9000)
    assert not ok and not rep['checks']['ledger_budget'] and rep['ledger_remaining_bytes'] == 4000     # preflight sees the same unmerged waste


def test_orphan_partial_files_and_merged_proposals(world, monkeypatch):
    dest = world / 'scratch' / 'metric_evidence_pilots' / 'weights' / 'k.bin'
    dest.parent.mkdir(parents=True)
    (dest.parent / 'k.bin.part').write_bytes(b'z' * 1234)                                            # a crash left a partial download behind
    assert AC.breakdown()['orphan_part_bytes'] == 1234 and AC.breakdown()['cumulative_bytes'] == 1_001_234
    data = b'f' * 3000
    _serve(monkeypatch, [('ok', data)])
    FA.fetch('http://x/k', dest, 3000, hashlib.sha256(data).hexdigest(), action='download_geocalib', check=False)
    att = AC.read_jsonl(AC.attempts_file())
    assert att[0]['status'] == 'abandoned_partial' and att[0]['bytes'] == 1234 and not (dest.parent / 'k.bin.part').exists()
    b = AC.breakdown()
    assert b['orphan_part_bytes'] == 0 and b['failed_attempt_bytes'] == 1234 and b['cumulative_bytes'] == 1_000_000 + 1234 + 3000                    # counted once, not twice
    # the owner merges the proposal into the shared ledger: it stops counting as pilot-side bytes (no double counting)
    led = json.loads((world / 'campaign' / 'download_ledger.json').read_text())
    led['entries'].append({'dest': str(dest), 'actual_bytes': 3000}); led['downloaded_bytes_total'] += 3000
    (world / 'campaign' / 'download_ledger.json').write_text(json.dumps(led))
    b2 = AC.breakdown()
    assert b2['merged_proposals'] == 1 and b2['unmerged_proposals'] == 0 and b2['cumulative_bytes'] == 1_003_000 + 1234


def test_no_network_error_means_zero_bytes_and_clear_failure(world, monkeypatch):
    _serve(monkeypatch, [('error',)])
    with pytest.raises(RuntimeError, match='download failed after 3 attempt'):
        FA.fetch('http://x/l', world / 'l.bin', 100, None, action='download_geocalib', check=False, retries=2)
    b = AC.breakdown()
    assert b['failed_attempts'] == 3 and b['failed_attempt_bytes'] == 0 and b['retries'] == 2


# ---------------------------------------------------------------- source snapshot
def _git(root, *a):
    subprocess.run(['git', '-C', str(root), *a], check=True, capture_output=True)


def test_snapshot_identifies_dirty_tree_without_modifying_it(tmp_path):
    repo = tmp_path / 'repo'
    (repo / 'depthModelMax' / 'v6').mkdir(parents=True)
    (repo / 'depthModelMax' / 'v6' / 'a.py').write_text('X = 1\n')
    _git(repo, 'init', '-q'); _git(repo, 'config', 'user.email', 'a@b'); _git(repo, 'config', 'user.name', 'n')
    _git(repo, 'add', '.'); _git(repo, 'commit', '-q', '-m', 'c0')
    clean = snapshot.identify(repo)
    assert clean['commit'] and clean['dirty'] is False and clean['modified_vs_head'] == [] and clean['untracked'] == []
    (repo / 'depthModelMax' / 'v6' / 'a.py').write_text('X = 2\n')
    (repo / 'depthModelMax' / 'v6' / 'b.py').write_text('Y = 1\n')
    snap = lambda: {str(p.relative_to(repo)): p.read_bytes() for p in repo.rglob('*') if p.is_file()}
    before = snap()
    dirty = snapshot.identify(repo)
    assert snap() == before                                                                      # working tree and .git (index included) byte-identical after identification
    assert dirty['dirty'] and dirty['modified_vs_head'] == ['depthModelMax/v6/a.py'] and dirty['untracked'] == ['depthModelMax/v6/b.py']
    assert dirty['tree_digest'] != clean['tree_digest'] and dirty['commit'] == clean['commit']
    arch = snapshot.archive(dirty, tmp_path / 'snap.tar.gz')
    import tarfile
    with tarfile.open(arch) as tf:
        names = tf.getnames()
        assert {'depthModelMax/v6/a.py', 'depthModelMax/v6/b.py', 'SNAPSHOT_IDENTITY.json'} <= set(names)
        assert tf.extractfile('depthModelMax/v6/a.py').read() == b'X = 2\n'                       # the WORKING-tree version that the experiment used
    assert snap() == before


def test_snapshot_of_the_real_tree_is_read_only():
    root = RT.REAL_REPO
    idx = root / '.git' / 'index'
    before = idx.read_bytes() if idx.exists() else None
    ident = snapshot.identify(root)
    assert (idx.read_bytes() if idx.exists() else None) == before                                # the primary session's git index was not rewritten
    assert ident['n_files'] > 10 and ident['commit'] and len(ident['tree_digest']) == 64


def test_resume_records_whether_the_source_changed(world):
    run = records.RunDir('probe')
    run.write_config(kind='x')
    first = json.loads((run.path / 'config.json').read_text())['source_snapshot']
    (world / 'repo' / 'depthModelMax' / 'v6' / 'mock_module.py').write_text('VALUE = 2\n')       # the working tree changes between invocations
    run2 = records.RunDir('probe')
    run2.write_config(kind='x')
    res = records.read_jsonl(run.path / 'resumes.jsonl')
    assert len(res) == 1 and res[0]['source_changed_since_start'] is True and res[0]['source_snapshot']['tree_digest'] != first['tree_digest']
    assert json.loads((run.path / 'config.json').read_text())['source_snapshot'] == first          # the original identity is never overwritten


def test_session_download_cap_is_enforced_in_addition_to_the_ledger(world, monkeypatch):
    (world / 'AUTH.json').write_text(json.dumps({'granted_by': 'o', 'date': 'd', 'primary_session_idle_confirmed': True, 'actions': ['download_geocalib'], 'session_download_cap_bytes': 12_000}))
    monkeypatch.setattr(RT, 'auth_file', lambda: world / 'AUTH.json')
    data = b'g' * 7000
    _serve(monkeypatch, [('ok', data)])
    FA.fetch('http://x/m', world / 'm.bin', 7000, hashlib.sha256(data).hexdigest(), action='download_geocalib', check=False)
    b = AC.breakdown()
    assert b['session_bytes'] == 7000 and b['session_remaining_bytes'] == 5000 and b['remaining_bytes'] == 5000          # the cap binds long before the 49 MB ledger remainder
    with pytest.raises(RuntimeError, match='budget would be exceeded'):
        FA.fetch('http://x/n', world / 'n.bin', 7000, None, action='download_geocalib', check=False)


def test_reconcile_ledger_merges_once_without_double_counting(world, monkeypatch):
    import hashlib
    from pilots.launch import reconcile_ledger as RL
    data = b'h' * 4000
    _serve(monkeypatch, [('drop_after', data, 1500), ('ok', data)])
    FA.fetch('http://x/r', world / 'dest' / 'r.bin', 4000, hashlib.sha256(data).hexdigest(), action='download_geocalib', check=False)
    before = AC.breakdown()['cumulative_bytes']
    assert RL.main(1, 'x') == 0 and json.loads((world / 'campaign' / 'download_ledger.json').read_text())['downloaded_bytes_total'] == 1_000_000      # dry run writes nothing
    assert RL.main(2, 'x', '--apply') == 0
    led = json.loads((world / 'campaign' / 'download_ledger.json').read_text())
    assert led['downloaded_bytes_total'] == 1_000_000 + 4000 + 1500 and led['remaining_bytes'] == led['limit_bytes'] - led['downloaded_bytes_total']
    assert (world / 'campaign' / 'download_ledger.pre_session3.json').exists()
    assert AC.breakdown()['cumulative_bytes'] == before == led['downloaded_bytes_total']                 # the pilots' own accounting agrees: nothing counted twice after the merge
    RL.main(2, 'x', '--apply')                                                                          # idempotent
    assert json.loads((world / 'campaign' / 'download_ledger.json').read_text())['downloaded_bytes_total'] == led['downloaded_bytes_total']
