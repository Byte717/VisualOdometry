"""Adapt the online DINOv2-S prefix by predicting full-image EMA patch tokens."""
import argparse
import copy
import json
import math
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from research_reset.match import candidates, data, train

H, W = 18, 24
TAIL = tuple(f'blocks.{i}.' for i in range(8, 12))


def mask_indices(batch, seed, step, device):
    """Permute 48 contiguous 3x3 tiles per image; keep 19 and hide 29."""
    rng = np.random.default_rng([seed, step, 1])
    tiles = torch.arange(H * W).reshape(H // 3, 3, W // 3, 3).transpose(1, 2).reshape(-1, 9)
    order = np.stack([rng.permutation(len(tiles)) for _ in range(batch)])
    patches = tiles[torch.from_numpy(order)].flatten(1).to(device)
    return patches.split((19 * 9, 29 * 9), dim=1)


def gather(tokens, indices):
    return tokens.gather(1, indices.unsqueeze(-1).expand(-1, -1, tokens.size(-1)))


def encode(net, rgb, visible=None, taps=(8,)):
    # At this point patches have disjoint pixel support and CLS is still image-independent.
    x = net.prepare_tokens_with_masks((rgb - net.mean) / net.std)
    if visible is not None:
        x = torch.cat((x[:, :1], gather(x[:, 1:], visible)), 1)
    outputs = {}
    for depth, block in enumerate(net.blocks, 1):
        x = block(x)
        if depth in taps:
            outputs[depth] = net.norm(x[:, 1:])
    return outputs


class Predictor(nn.Module):
    def __init__(self, taps):
        super().__init__()
        self.pos = nn.Parameter(torch.randn(1, H * W, 128) * .02)
        self.project = nn.Linear(384, 128)
        self.blocks = nn.ModuleList(nn.TransformerDecoderLayer(
            128, 4, 512, dropout=0., batch_first=True, norm_first=True) for _ in range(2))
        self.heads = nn.ModuleDict({str(i): nn.Linear(128, 384) for i in taps})
        self.position_only = nn.Parameter(torch.zeros(1, H * W, 384))

    def forward(self, context, visible):
        queries = self.pos.expand(len(context), -1, -1)
        memory = self.project(context) + gather(queries, visible)
        for block in self.blocks:
            queries = block(queries, memory)
        return {int(i): head(queries) for i, head in self.heads.items()}


def objective(student, teacher, predictor, image, seed, step, weight, taps):
    rgb = candidates._resize(image, (14 * H, 14 * W))
    visible, hidden = mask_indices(len(rgb), seed, step, rgb.device)
    with torch.no_grad():
        targets = {i: F.layer_norm(x, (384,)) for i, x in encode(teacher, rgb, taps=taps).items()}
    predictions = predictor(encode(student, rgb, visible)[8], visible)
    loss, stats = 0., {}
    for i in taps:
        error = (predictions[i] - targets[i]).abs().mean(-1)
        masked, dense = error.gather(1, hidden).mean(), error.gather(1, visible).mean()
        stats[f'masked_{i}'], stats[f'visible_{i}'] = masked.detach(), dense.detach()
        loss = loss + masked + weight * dense
    baseline = predictor.position_only.expand_as(targets[8])
    position_loss = F.l1_loss(gather(baseline, hidden), gather(targets[8], hidden))
    stats.update(loss=loss.detach(), position_only=position_loss.detach(),
                 token_variance=targets[8].flatten(0, 1).var(0, unbiased=False).mean())
    return loss + position_loss, stats


def atomic_save(path, state):
    tmp = path.with_suffix('.tmp')
    torch.save(state, tmp)
    tmp.replace(path)


def export_encoder(path, student, original):
    state = {k: v for k, v in original.items() if k.startswith(TAIL)}
    state.update({k: v.cpu() for k, v in student.state_dict().items()})
    atomic_save(path, state)


def dev_batch(device):
    """Small fixed, unaugmented dev probe; never used for an optimizer update."""
    frames = []
    for source, count in (('arkit', 6), ('hypersim', 2)):
        rows = data.rows(source, 'dev')
        for i in range(count):
            rgb, _, _ = data.load(rows[i * len(rows) // count])
            frames.append(torch.from_numpy(rgb).permute(2, 0, 1))
    return torch.stack(frames).to(device)


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--steps', type=int, required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--visible-weight', type=float, default=0., help='dense loss coefficient (try 0.25)')
    parser.add_argument('--inter', action='store_true')
    a = parser.parse_args(argv[1:argc])
    if a.steps < 1 or not 0 <= a.seed < 2**32 or not math.isfinite(a.visible_weight) or a.visible_weight < 0:
        parser.error('expected positive steps, a uint32 seed and finite nonnegative visible weight')
    torch.manual_seed(a.seed)
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    taps = (4, 8) if a.inter else (8,)
    stream = data.Stream(['arkit', 'hypersim'], 8, a.seed)
    config = dict(vars(a), data=stream.manifest())
    original = torch.load(train.DINO, map_location='cpu', weights_only=True)
    student = candidates._Prefix()
    student.load_state_dict({k: v for k, v in original.items() if not k.startswith(TAIL)}, strict=True)
    student.to(device).train()
    teacher = copy.deepcopy(student).eval().requires_grad_(False)
    predictor = Predictor(taps).to(device)
    groups = []
    for module, lr in ((student, 1e-5), (predictor, 2e-4)):
        for decay in (False, True):
            params = [p for p in module.parameters() if p.requires_grad and (p.ndim > 1) == decay]
            groups.append(dict(params=params, base_lr=lr, lr=lr, weight_decay=.05 if decay else 0.))
    opt = torch.optim.AdamW(groups, foreach=False)
    scratch, out = train.RUNS / a.run, train.CAMPAIGN / 'experiments' / a.run
    scratch.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint, log_path = scratch / 'last.pt', out / 'train.jsonl'
    start = log_offset = 0
    if checkpoint.exists():
        ck = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if ck['config'] != config:
            raise ValueError('Checkpoint configuration or training data changed; use another run name')
        for name, obj in (('student', student), ('teacher', teacher), ('predictor', predictor), ('optimizer', opt)):
            obj.load_state_dict(ck[name])
        start, log_offset = ck['step'], ck['log_offset']
        del ck
    dev = dev_batch(device)
    with log_path.open('a+b') as log:
        if log.tell() < log_offset:
            raise ValueError('Training log is shorter than the checkpoint')
        log.truncate(log_offset)  # Drop uncommitted steps before replaying their deterministic batches/masks.
        for step in range(start, a.steps):
            for group in opt.param_groups:
                group['lr'] = group['base_lr'] * train.schedule(step, a.steps, min(200, max(1, a.steps // 10)))
            image = stream(step, device)['image']
            opt.zero_grad(set_to_none=True)
            loss, stats = objective(student, teacher, predictor, image, a.seed, step, a.visible_weight, taps)
            loss.backward()
            for module in (student, predictor):
                torch.nn.utils.clip_grad_norm_(module.parameters(), 1., error_if_nonfinite=True, foreach=False)
            opt.step()
            with torch.no_grad():
                for ema, online in zip(teacher.parameters(), student.parameters()):
                    ema.mul_(.996).add_(online, alpha=.004)
            save = (step + 1) % 200 == 0 or step + 1 == a.steps
            if save:
                with torch.no_grad():
                    _, probe = objective(student, teacher, predictor, dev, a.seed, 0, a.visible_weight, taps)
                stats.update({f'dev_{k}': v for k, v in probe.items()})
            if save or step % 20 == 0:
                record = dict(step=step + 1, **{k: float(v) for k, v in stats.items()})
                log.write((json.dumps(record) + '\n').encode())
                log.flush()
            if save:
                atomic_save(checkpoint, dict(config=config, step=step + 1, log_offset=log.tell(),
                                             student=student.state_dict(), teacher=teacher.state_dict(),
                                             predictor=predictor.state_dict(), optimizer=opt.state_dict()))
    export_encoder(scratch / 'encoder.pt', student, original)
    train.write(out / 'result.json', {'status': 'complete', 'config': config, 'code_sha256': train.code_digest()})
    return 0


if __name__ == '__main__':
    raise SystemExit(main(len(sys.argv), *sys.argv))
