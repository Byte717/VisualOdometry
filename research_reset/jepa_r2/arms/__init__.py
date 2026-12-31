"""Arm registry: every module here may define ARMS = {name: constructor(encoder) -> Arm}."""
from __future__ import annotations

import importlib
import pkgutil

from research_reset.jepa_r2.arms.base import Arm, DenseDepth


def registry() -> dict:
    arms = {'plain': DenseDepth}
    for info in pkgutil.iter_modules(__path__):
        if info.name != 'base':
            for name, ctor in getattr(importlib.import_module(f'{__name__}.{info.name}'), 'ARMS', {}).items():
                if name in arms:
                    raise ValueError(f'duplicate arm name {name}')
                arms[name] = ctor
    return arms
