"""Loads the V5-archive MoGe-2 checkpoints (A.vitl/A.vitb) through the V5 backend (weight-only, SHA-256 verified)."""
from __future__ import annotations

from pathlib import Path

from . import campaign as C

EXPORTS = C.RESEARCH / 'models' / 'v5_continuation' / 'exports'
PATHS = {
    'A.vitl': ('export', EXPORTS / 'A.vitl'),
    'A.vitb': ('pretrained', C.RESEARCH / 'models' / 'v4_a1' / 'pretrained' / 'model.pt'),
    'V4-A1': ('export', C.RESEARCH / 'models' / 'v4_a1' / 'export'),
    'vitl.scale.s1': ('export', EXPORTS / 'vitl.scale.s1'),
    'vitl.decoder.w0411': ('export', EXPORTS / 'vitl.decoder.w0411'),
}


def load(name, device, tokens='common'):
    from depthModelMax.v5 import backend
    backend.add_pinned_moge(C.V5_CAMPAIGN)
    kind, path = PATHS[name]
    if kind == 'pretrained':
        return backend.load_pretrained_moge(path, device, tokens=1800, name=name)
    return backend.load_export(path, device, tokens=tokens)
