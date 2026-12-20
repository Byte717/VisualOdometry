"""Import shims that let the UNMODIFIED pinned MoGe training modules run in the shared Python 3.9 environment.

* puts the pinned `moge` and `utils3d_moge` sources on sys.path and aliases `utils3d` -> `utils3d_moge`;
* `typing.ParamSpec` (3.10+) is taken from `typing_extensions` (already installed) before utils3d's torch helpers load;
* a minimal synchronous stand-in for MoGe's `pipeline` threading package (not installed), sufficient to construct
  `moge.train.dataloader.TrainDataLoaderPipeline`; batches are then produced by calling the upstream per-sample
  methods (`_sample_batch`, `_load_instance`, `_process_instance`, `_collate_batch`) in the upstream order
  (see `research_reset/training/data.py`).  No third-party file is edited.
"""
from __future__ import annotations

import sys
import types
import typing


REAL_PIPELINE = [False]   # True when the genuine `pipeline` package (not the stub) is in use


class _FutureAnnotationsLoader:
    """Compiles pinned third-party modules with `from __future__ import annotations` semantics (PEP 563), so that
    PEP 604 unions in signatures (`float | None`) are not evaluated at import time on Python 3.9."""

    PREFIXES = ('moge', 'utils3d_moge')

    def find_spec(self, fullname, path, target=None):
        if fullname.split('.')[0] not in self.PREFIXES:
            return None
        import importlib.machinery
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or not str(spec.origin or '').endswith('.py'):
            return spec
        spec.loader = _Loader(fullname, spec.origin)
        return spec


class _Loader:
    def __init__(self, name, origin):
        import importlib.machinery
        self._inner = importlib.machinery.SourceFileLoader(name, origin)
        self.origin = origin

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        import __future__
        src = self._inner.get_source(module.__name__)
        code = compile(src, self.origin, 'exec', flags=__future__.annotations.compiler_flag, dont_inherit=True)
        exec(code, module.__dict__)

    def get_source(self, name):
        return self._inner.get_source(name)

    def is_package(self, name):
        return self._inner.is_package(name)


def install() -> None:
    from research_reset.models import moge_adapter as MA
    if sys.version_info < (3, 10) and not any(isinstance(f, _FutureAnnotationsLoader) for f in sys.meta_path):
        sys.meta_path.insert(0, _FutureAnnotationsLoader())
    if not hasattr(types, 'EllipsisType'):
        types.EllipsisType = type(Ellipsis)                       # type: ignore[attr-defined]  (3.10+)
    if not hasattr(types, 'NoneType'):
        types.NoneType = type(None)                               # type: ignore[attr-defined]  (3.10+)
    import typing_extensions
    for name in ('ParamSpec', 'Concatenate', 'Unpack'):           # 3.10/3.11 typing names; `from typing import *` needs __all__
        if not hasattr(typing, name):
            setattr(typing, name, getattr(typing_extensions, name))
        if name not in typing.__all__:
            typing.__all__.append(name)
    MA.add_pinned_moge()
    import utils3d_moge
    sys.modules.setdefault('utils3d', utils3d_moge)
    if 'pipeline' not in sys.modules:
        try:
            import pipeline  # noqa: F401  (the real MoGe `pipeline` package, when installed in the active environment)
            REAL_PIPELINE[0] = True
        except ImportError:
            sys.modules['pipeline'] = _pipeline_stub()
    elif getattr(sys.modules['pipeline'], '__file__', None):
        REAL_PIPELINE[0] = True


def _pipeline_stub() -> types.ModuleType:
    mod = types.ModuleType('pipeline')

    class Node:
        def __init__(self, *args, **kwargs):
            self.args, self.kwargs = args, kwargs

    class Batch(Node):
        def __init__(self, batch_size: int = 1, patience=None, name=None):
            self.batch_size, self.patience, self.name = batch_size, patience, name

    class Sequential(Node):
        def __init__(self, nodes):
            self.nodes = nodes

        def get(self):
            raise RuntimeError('research_reset stub: use research_reset.training.data.UpstreamBatches instead')

    for n in ('Unbatch', 'Parallel', 'Filter', 'Buffer'):
        setattr(mod, n, type(n, (Node,), {}))
    mod.Batch, mod.Sequential, mod.Node = Batch, Sequential, Node
    comps = types.ModuleType('pipeline.components'); comps.EndOfInput = type('EndOfInput', (), {}); comps.ExceptionInNode = type('ExceptionInNode', (Exception,), {})
    queue = types.ModuleType('pipeline.queue'); queue.ShutDown = type('ShutDown', (Exception,), {})
    mod.components, mod.queue = comps, queue
    sys.modules['pipeline.components'], sys.modules['pipeline.queue'] = comps, queue
    return mod
