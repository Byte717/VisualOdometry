# X38a runtime fix (2026-12-30, lead): train_tower.py saves torch.__version__ (a TorchVersion, a str subclass) in final.pt,
# which torch.load(weights_only=True) rejects. Allowlisting that one safe type keeps weights-only loading on and leaves the
# X38a code (and so every run's code digest) unchanged. Used only via PYTHONPATH on the X38a dev jobs.
try:
    import torch
    from torch.torch_version import TorchVersion
    torch.serialization.add_safe_globals([TorchVersion])
except Exception:
    pass
