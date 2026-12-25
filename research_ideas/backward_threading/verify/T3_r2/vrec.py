"""Reviewer helper (T3 round 2): append-only JSONL recorder writing inside verify/T3_r2/ only, plus paths to the
builder's code and records (read-only). Same row format as common.Recorder (code identity and time stamp)."""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))          # research_ideas/backward_threading
CODE_DIR = os.path.join(ROOT, 'code')
RES = os.path.join(ROOT, 'results')
R1 = os.path.join(ROOT, 'verify', 'T3_r1')
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

import tcommon as T  # noqa: E402  (frozen)
from tcommon import C  # noqa: E402  (frozen common.py)


class VRec:
    def __init__(self, name, code_paths):
        self.path = os.path.join(HERE, f'{name}.jsonl')
        self.code = C.code_identity(*code_paths)
        self.f = open(self.path, 'a', buffering=1)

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


def r1(name):
    return read(os.path.join(R1, f'{name}.jsonl'))
