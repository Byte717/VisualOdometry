"""Shared helpers. Lightweight tests run anywhere (Mac included): pure Python, numpy, and torch on tiny CPU tensors.
Tests that need CUDA, the official model packages or real datasets are Lambda-only (``lambda_only``): the Lambda preflight
(``cli preflight``) is the authoritative check for those."""

from __future__ import annotations

import os
import platform
import tempfile
import unittest
from pathlib import Path

HEAVY = os.environ.get('V4_LAMBDA_TESTS') == '1' and platform.system() != 'Darwin'
lambda_only = unittest.skipUnless(HEAVY, 'needs the Lambda workstation (GPU, official packages, datasets): covered by `cli preflight`')
REPO = Path(__file__).resolve().parents[3]


class TempHome:
    """A throwaway $MAX_HOME / runs directory; restores the environment afterwards."""

    def __enter__(self) -> Path:
        self.tmp = tempfile.TemporaryDirectory()
        self.old = {k: os.environ.get(k) for k in ('MAX_HOME', 'MAX_RUNS', 'MAX_DATA', 'MAX_VENV', 'HF_HOME')}
        home = Path(self.tmp.name)
        os.environ['MAX_HOME'] = str(home)
        for k in ('MAX_RUNS', 'MAX_DATA', 'MAX_VENV', 'HF_HOME'):
            os.environ.pop(k, None)
        (home / 'runs').mkdir()
        return home

    def __exit__(self, *exc) -> None:
        for k, v in self.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tmp.cleanup()
