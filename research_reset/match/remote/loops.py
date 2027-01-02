"""Looped (weight-shared) and untied blocks on the pretrained ViT (PREREG stage 27), as configuration options.

A group of the pretrained blocks (blocks[start:stop], zero-based) is run `k` times.  Pass 1 is the pretrained network; a later pass j
starts from the previous tokens x and changes them by a gated step

    x_j = x_(j-1) + g_j * (G(x_(j-1) + e_j + a_j * (x_1 - x_(j-1))) - x_(j-1)),        g_j = tanh(GAIN * gate_j),

where G is the group (the same blocks for every pass when `tied`, a separate copy of the group for each later pass when not), e_j an
iteration embedding, a_j a blend back to the first pass's tokens (the global residual to the original encoder features, `anchor`), and
gate_j, e_j, a_j start at zero.  So at step 0 every option outputs exactly what the baseline outputs, whatever k is (tests/test_loops.py),
and training decides how much of the later passes to use.  The pretrained blocks, and the untied copies made from them, keep the
encoder learning rate; the gates, embeddings and blends use the decoder's.

  tied    same weights every pass: parameters of the baseline, compute of the extra passes
  untied  the extra passes use their own copies of the group (initialised from the pretrained blocks): the compute of `tied`, more parameters
  vary    training draws the pass count 1..k at random for each photo batch; evaluation can use any count (`rollout`), passes beyond k
          reuse the last gate and embedding
  inter   weight of an extra loss on every earlier pass's own depth (the tail placement only): the decoder reads each pass's tokens
  start/stop  (8, 12) loops blocks 9-12 (the encoder output); (4, 8) loops blocks 5-8 (intermediate features); taps 2, 4, 6 and 12 are
          always read from the last pass

    python -m research_reset.match.remote.loops --run NAME --model detail12_moge5_blur_lt2 ...        # train.py's arguments
"""
from __future__ import annotations

import sys
from copy import deepcopy
from dataclasses import dataclass
from typing import List, Optional

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from research_reset.match import candidates as c
from research_reset.match import variants, variants_moge
from research_reset.match.remote import train_tilt, vitb

BASE = 'detail12_moge5_blur'
GAIN = 4.0                        # a gate of 1 is a parameter of 0.25: the decoder's learning rate reaches it
TAPS = (2, 4, 6, 12)              # one-based block counts read by the decoder


@dataclass(frozen=True)
class Spec:
    start: int = 8
    stop: int = 12
    k: int = 2
    tied: bool = True
    vary: bool = False
    emb: bool = True
    anchor: bool = False
    inter: float = 0.0


SPECS = {
    'lt2': Spec(k=2), 'lt4': Spec(k=4), 'lu2': Spec(k=2, tied=False), 'lu4': Spec(k=4, tied=False),
    'lt4v': Spec(k=4, vary=True), 'lt4i': Spec(k=4, inter=0.3), 'lt4a': Spec(k=4, anchor=True),
    'lm2': Spec(start=4, stop=8, k=2), 'lmu2': Spec(start=4, stop=8, k=2, tied=False),
    'lt8v': Spec(k=8, vary=True), 'lt2n': Spec(k=2, emb=False),
}


class LoopEncoder(nn.Module):
    def __init__(self, backbone, spec: Spec):
        super().__init__()
        self.backbone, self.spec = backbone, spec
        assert len(backbone.blocks) == 12 and 0 < spec.start < spec.stop <= 12
        assert not (spec.inter and spec.stop != 12), 'intermediate supervision reads the tail'
        assert not (spec.vary and not spec.tied), 'untied copies exist for one fixed pass count'
        group = list(backbone.blocks)[spec.start:spec.stop]
        self.copies = nn.ModuleList()
        if not spec.tied:
            self.copies = nn.ModuleList(nn.ModuleList(deepcopy(b) for b in group) for _ in range(spec.k - 1))
        self.gate = nn.Parameter(torch.zeros(spec.k - 1))
        self.blend = nn.Parameter(torch.zeros(spec.k - 1)) if spec.anchor else None
        self.width = getattr(backbone, 'embed_dim', 384)
        self.emb = nn.Parameter(torch.zeros(spec.k - 1, self.width)) if spec.emb else None
        self.rollout: Optional[int] = None          # evaluation: another number of passes
        self.train_k: Optional[int] = None          # training with vary: the count drawn for this call
        self.collect = False
        self.trace: List[torch.Tensor] = []         # x after each pass (tail placement), when `collect`

    def passes(self) -> int:
        if self.rollout is not None:
            return self.rollout
        if self.spec.vary and self.training and self.train_k is not None:
            return self.train_k
        return self.spec.k

    def forward(self, image, size):
        net, s = self.backbone, self.spec
        h, w = size
        x = net.prepare_tokens_with_masks((c._resize(image, (14 * h, 14 * w)) - net.mean) / net.std)
        taps = {}
        recompute = getattr(net, 'checkpoint_blocks', False) and self.training and torch.is_grad_enabled()
        blocks = [(lambda b: (lambda t: checkpoint(b, t, use_reentrant=False)))(b) for b in net.blocks] if recompute else list(net.blocks)

        def tap(count, tokens):
            if count in TAPS:
                taps[count] = net.norm(tokens)[:, 1:].transpose(1, 2).reshape(-1, self.width, h, w)

        for i in range(s.start):
            x = blocks[i](x)
            tap(i + 1, x)
        self.trace = []
        first = None
        for j in range(1, self.passes() + 1):
            assert s.tied or j <= s.k, 'untied copies exist for %d passes' % s.k
            index = min(j, s.k)
            group = list(net.blocks)[s.start:s.stop] if (s.tied or j == 1) else self.copies[min(j, s.k) - 2]
            inp = x
            if j > 1 and self.blend is not None:
                inp = inp + (self.blend[index - 2] * GAIN).tanh() * (first - x)
            if j > 1 and self.emb is not None:                  # pass 1 is the pretrained network, always
                inp = inp + self.emb[index - 2].to(x.dtype)
            y = inp
            now = {}
            for n, block in enumerate(group):
                y = block(y) if not recompute else checkpoint(block, y, use_reentrant=False)
                count = s.start + n + 1
                if count < s.stop and count in TAPS:
                    now[count] = net.norm(y)[:, 1:].transpose(1, 2).reshape(-1, self.width, h, w)
            if j == 1:
                x = first = y
                taps.update(now)
            else:
                g = (self.gate[index - 2] * GAIN).tanh()
                x = x + g * (y - x)
                for count, value in now.items():                    # a tap inside the group moves by the same step
                    taps[count] = taps[count] + g * (value - taps[count])
            if self.collect:
                self.trace.append(x)
        tap(s.stop, x)
        for i in range(s.stop, 12):
            x = blocks[i](x)
            tap(i + 1, x)
        tokens = net.norm(x)
        self.final_tokens = tokens
        return torch.cat([taps[t] for t in TAPS], 1), torch.cat((tokens[:, 0], tokens[:, 1:].mean(1)), 1)


class LoopDepth(variants_moge.Detail12Moge5Blur):
    """detail12_moge5_blur with the group of `spec` run several times."""
    spec = Spec()
    wide = False                                    # True: DINOv2-B, whose encoder is the network itself

    def __init__(self):
        super().__init__()
        self.encoder = LoopEncoder(getattr(self.encoder, 'backbone', self.encoder), self.spec)
        self._image = None
        self._last_maps = None

    # ------------------------------------------------------------------ the scan's interface (remote/loopscan.py)
    def set_rollout(self, k):
        self.encoder.rollout = k

    def can_run(self, k) -> bool:
        return self.spec.tied or k <= self.spec.k

    def trained_passes(self) -> int:
        return self.spec.k

    def loop_report(self):
        """The gates after training: a loop whose gates are all near 0 was not used."""
        return [float(g) for g in (self.encoder.gate * GAIN).tanh().detach().cpu()]

    # ------------------------------------------------------------------ parameters
    def load_encoder(self, state_dict):
        if self.wide:
            self.encoder.backbone.load_state_dict(state_dict, strict=True)
        else:
            merged = dict(state_dict)
            for k, v in self.encoder.backbone.state_dict().items():
                merged.setdefault(k, v)
            super().load_encoder(merged)
        self.sync_copies()

    def sync_copies(self):
        """The untied copies start as the pretrained group (the same compute and the same function as the tied passes)."""
        group = list(self.encoder.backbone.blocks)[self.spec.start:self.spec.stop]
        for copy in self.encoder.copies:
            for mine, pretrained in zip(copy, group):
                mine.load_state_dict(pretrained.state_dict())

    def param_groups(self):
        old = list(self.encoder.backbone.parameters()) + list(self.encoder.copies.parameters())
        ids = {id(p) for p in old}
        return old, [p for p in self.parameters() if id(p) not in ids]

    # ------------------------------------------------------------------ forward
    def _decode(self, image, maps, pooled):
        """DetailDepth.forward after the encoder (candidates.py), so that the passes can be decoded one by one."""
        h, w = c._grid(image, 1200)
        rgb = F.pixel_unshuffle(c._resize(image, (16 * h, 16 * w)), 4)
        fine = self.rgb(rgb - .5)
        mid = self.mid(F.avg_pool2d(fine, 2))
        features, _ = self.decoder([fine, mid, self.project(maps)])
        out = self.head(features)
        b, _, rows, cols = out.shape
        weights = out[:, 1:].reshape(b, 9, 16, rows, cols).softmax(1)
        z = F.pad(out[:, :1], (1, 1, 1, 1), mode='replicate')
        neighbours = torch.cat([z[:, :, y:y + rows, x:x + cols] for y in range(3) for x in range(3)], 1)
        raw = F.pixel_shuffle((weights * neighbours[:, :, None]).sum(1), 4)
        return self._canonical(image, raw, pooled)

    def forward(self, image):
        h, w = c._grid(image, 1200)
        self._image = image
        maps, pooled = self.encoder(image, (h, w))
        self._last_maps = maps
        return self._decode(image, maps, pooled)

    # ------------------------------------------------------------------ loss
    def loss(self, batch, step):
        enc, spec = self.encoder, self.spec
        if spec.vary and self.training:
            enc.train_k = int(torch.randint(1, spec.k + 1, ()))
        enc.collect = bool(spec.inter) and self.training
        used = float(spec.k if enc.train_k is None else enc.train_k)
        try:
            total, logs = super().loss(batch, step)
            extra = None
            if enc.collect and len(enc.trace) > 1:
                extra = self._earlier_passes(batch)
        finally:
            enc.collect = False
            enc.train_k = None
        logs['passes'] = used
        if extra is not None:
            total = total + spec.inter * extra
            logs['inter'] = float(extra.detach())
            logs['loss'] = logs.get('loss', 0.) + spec.inter * logs['inter']
        return total, logs

    def _earlier_passes(self, batch):
        """Robust log-depth error of the decoded tokens of each pass before the last (camera estimated, as the main term)."""
        enc = self.encoder
        image, target = self._image, batch['depth'].float()
        valid = batch['valid'].bool() & torch.isfinite(target) & (target > 0)
        log_z = torch.where(valid, target, 1.).log()
        h, w = c._grid(image, 1200)
        taps = self._last_maps
        terms = []
        for x in enc.trace[:-1]:
            tokens = enc.backbone.norm(x)
            maps = torch.cat((taps[:, :3 * enc.width], tokens[:, 1:].transpose(1, 2).reshape(-1, enc.width, h, w)), 1)
            pooled = torch.cat((tokens[:, 0], tokens[:, 1:].mean(1)), 1)
            field, estimate, _ = self._decode(image, maps, pooled)
            error = self._log_z(image, field, estimate) - log_z
            terms.append(c._masked(c._robust(error), valid))
        return torch.stack(terms).mean()


class LoopDepthB(LoopDepth, vitb.Detail12Moge5BlurViTB):
    """The same on DINOv2-B (768 wide, blocks recomputed in the backward pass as in the ViT-B baseline)."""
    wide = True


def builders():
    out = {}
    for key, spec in SPECS.items():
        name = '%s_%s' % (BASE, key)
        out[name] = type('Loop_' + key, (LoopDepth,), {'name': name, 'spec': spec})
        name = '%s_vitb_%s' % (BASE, key)
        out[name] = type('LoopB_' + key, (LoopDepthB,), {'name': name, 'spec': spec})
    return out


BUILDERS = builders()


def main(argc: int, *argv: str) -> int:
    variants.BUILD.update(BUILDERS)
    return train_tilt.main(argc, *argv)


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
