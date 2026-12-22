"""Regression check for a rejected source manifest before a blocked queue wait."""

import io
import json
import tarfile

from . import distribution_queue as queue


def test_invalid_source_is_reported_before_wait(tmp_path, monkeypatch):
    snapshot = tmp_path/'source.tar.gz'
    payload = b'metadata sidecar'
    with tarfile.open(snapshot, 'w:gz') as archive:
        entry = tarfile.TarInfo('._depth_distributions.py')
        entry.size = len(payload)
        archive.addfile(entry, io.BytesIO(payload))
    (tmp_path/'experiments').mkdir()
    monkeypatch.setattr(queue, 'ROOT', tmp_path)
    monkeypatch.setattr(queue, 'HERE', tmp_path)

    def unexpected_wait(_):
        raise AssertionError('Invalid sources must be rejected before observing process exits')

    monkeypatch.setattr(queue, 'wait_for_processes', unexpected_wait)
    argv = ('distribution_queue', '--snapshot', str(snapshot), '--after-pid', '1')
    assert queue.main(len(argv), *argv) == 2
    state = json.loads((tmp_path/'experiments'/'architecture_queue.json').read_text())
    assert state['phase'] == 'invalid_source'
    assert '._depth_distributions.py' in state['detail']
