"""Export a consolidated, portable inference checkpoint (no optimizer, no FSDP/DDP wrappers).

  python -m depthModelMax.v2.export --run-dir RUN [--source best|latest] [--dtype fp16|bf16|fp32] [--out FILE]

Load it anywhere (Mac MPS, Windows/Linux CUDA, or CPU) with:

  from depthModelMax.v2.model import load_inference
  model = load_inference('depthmax_v2.pt', device='mps')   # or 'cuda' / 'cpu'
  depth_m = model.predict(rgb01)                           # (B,3,H,W) in [0,1] -> (B,H,W) meters

Only ``timm`` and ``torch`` are needed; the pretrained backbone weights are
included, so nothing is downloaded at load time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

from .train import FULL_FORMAT, INFER_FORMAT, atomic_save


def export(run_dir: Path, source: str = 'best', dtype: str = 'fp16', out: Path | None = None) -> Path:
    ckpt_dir = run_dir / 'checkpoints'
    src = ckpt_dir / ('best_infer.pt' if source == 'best' else 'latest.pt')
    blob = torch.load(src, map_location='cpu', weights_only=False)
    if blob.get('format') == FULL_FORMAT:
        state, step, val = blob['model'], blob['step'], blob.get('best')
        model_config = {**blob['model_config'], 'pretrained': False}
    elif blob.get('format') == INFER_FORMAT:
        state, step, val, model_config = blob['state_dict'], blob['step'], blob.get('val'), blob['model_config']
    else:
        raise ValueError(f'{src} is not a DepthModelMax V2 checkpoint')
    cast = {'fp16': torch.float16, 'bf16': torch.bfloat16, 'fp32': torch.float32}[dtype]
    state = {k: (v.to(cast) if v.is_floating_point() else v) for k, v in state.items()}
    out = out or run_dir / 'export' / f'depthmax_v2_{run_dir.name}_step{step}_{dtype}.pt'
    portable = {'format': INFER_FORMAT, 'state_dict': state, 'model_config': model_config,
                'backbone_id': blob.get('backbone_id'), 'step': step, 'val': val, 'dtype': dtype,
                'input': 'RGB in [0,1]; use model.predict(), which resizes and normalizes',
                'output': 'metric depth in meters'}
    atomic_save(portable, out)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    (out.with_suffix('.json')).write_text(json.dumps({'file': out.name, 'sha256': digest, 'step': step, 'val': val,
                                                      'model_config': model_config, 'backbone_id': blob.get('backbone_id'),
                                                      'bytes': out.stat().st_size}, indent=2, default=str))
    print(f'exported {out} ({out.stat().st_size / 2**20:.1f} MiB, sha256 {digest})')
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--source', choices=('best', 'latest'), default='best')
    p.add_argument('--dtype', choices=('fp16', 'bf16', 'fp32'), default='fp16')
    p.add_argument('--out', type=Path)
    a = p.parse_args(argv)
    export(a.run_dir, a.source, a.dtype, a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
