"""Single switch between REAL model backends and MOCK backends. Real backends import torch / transformers / the V6 package lazily (never at import time of this module).
In mock mode (PILOTS_MOCK_ROOT set) none of those is ever imported and no weights are read.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from . import runtime as RT

TOKENS = {'A.vitl': 1800, 'A.vitb': 1800, 'foundationgeo': 1378, 'depthpro2-l': None}


def geocalib_runner(weights, source, device, allow_kornia_stub=False, expected_sha256=None):
    from ..pa import geocalib_wrapper as GW
    if RT.is_mock():
        from ..launch import mock_models as MM
        GW.verify_weights(weights, expected_sha256)                       # the (mock) weights file must exist and match when a hash is pinned
        return MM.MockGeoCalib()
    pylibs = RT.pilot_base() / 'pylibs'
    if pylibs.exists() and str(pylibs) not in sys.path:
        sys.path.insert(0, str(pylibs))
    return GW.GeoCalibRunner(weights, source, device, allow_kornia_stub, expected_sha256)


def detector(model_dir, device):
    if RT.is_mock():
        from ..launch import mock_models as MM
        _require(Path(model_dir) / 'model.safetensors')
        return MM.MockDetector()
    from ..pb import detect_segment as DS
    return DS.Detector(model_dir, device)


def segmenter(model_dir, device):
    if RT.is_mock():
        from ..launch import mock_models as MM
        _require(Path(model_dir) / 'model.safetensors')
        return MM.MockSegmenter()
    from ..pb import detect_segment as DS
    return DS.Segmenter(model_dir, device)


def _require(p):
    if not Path(p).exists():
        raise FileNotFoundError(p)


def load_foundation(name, device):
    """Returns (fm, feed, tokens): fm.raw(img, tokens) / fm.metric(raw, K, solver, focal=...) as the V6 Foundation; feed(rgb_u8, K) -> (img, K_fed)."""
    if RT.is_mock():
        from ..launch import mock_models as MM
        return MM.MockFoundation(name), MM.mock_feed, TOKENS.get(name)
    sys.path.insert(0, str(RT.REAL_REPO))
    sys.dont_write_bytecode = True
    from depthModelMax.v5 import backend
    from depthModelMax.v6 import cache as CA, foundations as FD
    fm = FD.load(name, backend.select_device(device))

    def feed(rgb, K):
        img, Kf = CA.feed(rgb, np.zeros(rgb.shape[:2], np.float32), tuple(K))
        return img, Kf
    return fm, feed, TOKENS[name]
