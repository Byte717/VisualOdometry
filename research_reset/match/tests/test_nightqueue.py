"""remote/nightqueue.py: which failed jobs are tried a second time."""
from research_reset.match.remote import nightqueue as q


def end(run, code):
    return {'event': 'job_end', 'run': run, 'exit': code}


def why(run, kind):
    return {'event': 'job_diagnosis', 'run': run, 'kind': kind}


def test_a_finished_job_is_settled():
    assert q.settled([end('a', 0)]) == {'a'}


def test_a_failure_that_a_retry_can_cure_is_tried_once_more():
    events = [end('a', 1), why('a', 'unknown')]
    assert q.settled(events) == set()
    assert q.settled(events + [end('a', 1), why('a', 'unknown')]) == {'a'}                  # two tries: stop


def test_a_failure_a_retry_would_repeat_is_not_tried_again():
    for kind in ('non_finite', 'assertion', 'import_error'):
        assert q.settled([end('a', 1), why('a', kind)]) == {'a'}


def test_an_old_failure_without_a_diagnosis_is_not_retried():
    assert q.settled([end('a', 1)]) == {'a'}


def test_failure_kinds():
    assert q.classify('torch.cuda.OutOfMemoryError: CUDA out of memory', 1) == 'out_of_memory'
    assert q.classify('', -9) == 'killed'
    assert q.classify('step 40 loss is nan', 1) == 'non_finite'
    assert q.classify('ModuleNotFoundError: No module named x', 1) == 'import_error'
    assert q.classify('AssertionError: skipped', 1) == 'assertion'
    assert q.classify('FileNotFoundError: a.png', 1) == 'file_or_device'
    assert q.classify('something else', 1) == 'unknown'
