"""Reviewer helper (T5 round 1): append-only JSONL recorder writing inside verify/T5_r1/ only, plus read-only
access to the builder's code and records. Same row format as common.Recorder (code identity and time stamp).

`name` is set to a name that does not exist in the builder's results folder, so that the builder's
"already done" lookups (t4cd_lib.read(rec.name)) find nothing and never skip a rerun."""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))          # research_ideas/backward_threading
CODE_DIR = os.path.join(ROOT, 'code')
RES = os.path.join(ROOT, 'results')
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

import tcommon as T  # noqa: E402  (frozen)
from tcommon import C  # noqa: E402  (frozen common.py)


class VRec:
    def __init__(self, name, code_paths):
        self.path = os.path.join(HERE, f'{name}.jsonl')
        self.code = C.code_identity(*code_paths)
        self.f = open(self.path, 'a', buffering=1)
        self.name = f'zz_verify_T5_r1_{name}_not_in_builder_results'
        assert not os.path.exists(os.path.join(RES, f'{self.name}.jsonl'))

    def write(self, **row):
        row.setdefault('code', self.code)
        row.setdefault('t', time.strftime('%Y-%m-%dT%H:%M:%S'))
        self.f.write(json.dumps(row) + '\n')
        self.f.flush()
        os.fsync(self.f.fileno())


def read(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def builder(name):
    return read(os.path.join(RES, f'{name}.jsonl'))


def mine(name):
    return read(os.path.join(HERE, f'{name}.jsonl'))
