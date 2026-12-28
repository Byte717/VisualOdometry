"""The one interface every model in the level-field comparison follows (campaign depthpro75_20261227 / "match").

Batch (dict of tensors, all on one device):
    image  (B, 3, 480, 640)  RGB in [0, 1], upright.  Each model normalises and resizes internally as its design asks.
    depth  (B, 480, 640)     planar z-depth in metres, 0 where unknown
    valid  (B, 480, 640)     bool
    K      (B, 3, 3)         pinhole intrinsics of `image`, pixels
    sharp  (B,)              bool: the depth is dense and pixel-exact (synthetic), so normal / edge losses may use it
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
from torch import nn


class MetricModel(nn.Module):
    name = ''
    encoder_name = 'dinov2_vits14'        # every model starts from the same public DINOv2-S weights

    def loss(self, batch: Dict[str, torch.Tensor], step: int) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Training loss on one labelled batch, and numbers to log."""
        raise NotImplementedError

    @torch.no_grad()
    def predict(self, image: torch.Tensor, K: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """{'depth': (B, H, W) metres at the input resolution, 'K': (B, 3, 3) the camera used or estimated}.
        With K None the model must estimate the camera itself; that is the main protocol."""
        raise NotImplementedError

    def param_groups(self) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
        """(pretrained encoder parameters, everything else): they get different learning rates."""
        raise NotImplementedError

    def load_encoder(self, state_dict: Dict[str, torch.Tensor]) -> None:
        """Load the official DINOv2 ViT-S/14 state dict (facebookresearch key names) into every ViT of the model,
        adapting patch size or position embedding where the design differs.  Raise if any backbone weight is left random."""
        raise NotImplementedError
