"""Run a frozen coverage arm with S11's optimizer, losses and MPS repair."""

import argparse
from collections import Counter, OrderedDict
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import subprocess
import tarfile
import time

import cv2
import torch

from depthModelMax.v5.backend import select_device
from depthModelMax.v5.config import code_identity
from research_reset.architecture_v1.s11.train import (
    Fit as Fit11, MPSDinoLayerNorm, WEIGHT_SHA, atomic_json, digest, mac_memory,
)
from research_reset.models import moge_adapter as ma
from research_reset.training import compat
from .data import ARMS, RECIPE, Corpus, slot
from .probe import HERE, ROOT, SCRATCH, scratch_headroom

STEPS = 384
RESOLUTION_AT = 97
TOKENS = (1200, 1728)
QUEUE = ROOT / 'research_pmcn' / 'continuation' / 'runs' / '.queue.lock'
SNAPSHOT = SCRATCH / 'training_source.tar'


@contextmanager
def numerical_slot(wait=False):
    # The shared lock file is retained; never unlink or replace it.
    with QUEUE.open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('The independent camera worker has the numerical slot') from exc
        yield


def schedule(arm):
    counts = Counter()
    for draw in range(STEPS):
        source, _, view = slot(draw, arm)
        high = draw + 1 >= RESOLUTION_AT and (draw//4 + draw//2 + draw%2) % 2 == 0
        counts[source, view, TOKENS[int(high)]] += 1
    return [dict(stream=source, view=view, tokens=tokens, images=n, image_tokens=n * tokens)
            for (source, view, tokens), n in sorted(counts.items())]


def source_files():
    files = subprocess.check_output(
        ['git', 'ls-files', '-z', '--', 'depthModelMax', 'research_reset'], cwd=ROOT
    ).decode().split('\0')
    files = {ROOT / name for name in files if name.endswith('.py')}
    for dirname in ('s9', 's10', 's11', 's12'):
        files.update((HERE.parent / dirname).glob('*.py'))
    files.update((RECIPE, HERE.parent / 's10' / 'dataset_manifest.json',
                  HERE.parent / 's10' / 'cohort_plan.json', HERE.parent / 's11' / 'extra_manifest.json',
                  HERE / 'spectra_frames.json', HERE / 'spectra_route_blocks.json',
                  HERE / 'campaign.sh', HERE / 'PROTOCOL.md'))
    files.update(HERE.glob('*_plan.json'))
    return sorted(files)


def snapshot():
    SCRATCH.mkdir(parents=True, exist_ok=True)
    files = source_files()
    source = {str(p.relative_to(ROOT)): ma.sha256_file(p) for p in files}
    identity = dict(revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                                                     text=True).strip(),
                    code_identity=code_identity(), files=source)
    marker = SNAPSHOT.with_suffix('.json')
    if marker.exists():
        frozen = json.loads(marker.read_text())
        if frozen['identity'] != identity or frozen['sha256'] != ma.sha256_file(SNAPSHOT):
            raise ValueError('The current source does not match the frozen Session 12 training snapshot')
        return frozen
    part = SNAPSHOT.with_suffix('.part')
    with tarfile.open(part, 'w') as archive:
        for path in files:
            archive.add(path, arcname=str(path.relative_to(ROOT)), recursive=False)
    part.replace(SNAPSHOT)
    record = dict(identity=identity, sha256=ma.sha256_file(SNAPSHOT))
    atomic_json(marker, record)
    return record


class Fit(Fit11):
    """Initialize the existing numerical loop with the coverage corpus."""

    def __init__(self, args, workspace, source):
        self.args, self.ws = args, workspace
        self.start = time.monotonic()
        self.start_swap, free = mac_memory()
        self.device = select_device('auto')
        if self.device.type != 'mps' or free < 25:
            raise RuntimeError(f'Session 12 setup requires MPS and 25% free memory: {self.device}, {free}%')
        self.recipe = json.loads(RECIPE.read_text())['loss']
        self.corpus = Corpus(workspace, args.seed, args.run)
        self.model, info = ma.load_moge2('moge2_vitl', str(self.device))
        backbone = self.model.encoder.backbone
        layers = [(backbone, 'norm')]
        layers += [(block, name) for block in backbone.blocks[-2:] for name in ('norm1', 'norm2')]
        for module, name in layers:
            norm = getattr(module, name)
            repaired = MPSDinoLayerNorm(norm.normalized_shape, eps=norm.eps, device=self.device)
            repaired.load_state_dict(norm.state_dict())
            setattr(module, name, repaired)
        self.params = dict(self.model.named_parameters())
        self.block = backbone.blocks
        compartments = [[], [], []]
        for name, param in self.params.items():
            group = 0 if name.startswith('encoder.') else (2 if name.startswith('scale_head.') else 1)
            compartments[group].append(param)
        self.optimizer = torch.optim.AdamW([dict(params=group) for group in compartments])
        self.lrates = (5e-7, 2.5e-5, 1e-5)
        self.cache = OrderedDict()
        self.cache_hits = self.cache_requests = self.step = 0
        self.mode = self.best = None
        self.stop_signal = False
        self.attempt = time.time_ns()
        identity = dict(args={k: v for k, v in vars(args).items()
                              if k not in ('resume', 'seconds', 'stop_at', 'wait_for_slot')},
                        device=str(self.device), torch=str(torch.__version__), losses=self.recipe,
                        source_sha256=source['sha256'], code_identity=source['identity']['code_identity'],
                        weights=WEIGHT_SHA, data_digests=self.corpus.dataset_digests,
                        training_ids=self.corpus.training, dev_ids=list(self.corpus.dev), schedule=schedule(args.run),
                        model=info['name'], model_config=info['config'], params=info['params'])
        self.signature = digest(identity)
        self.info = dict(identity, arguments=vars(args), signature=self.signature, initial_swap_mib=self.start_swap,
                         source_snapshot=str(SNAPSHOT))

    def check(self, step, system=False):
        record = super().check(step, system)
        if system:
            # Leave room for the next atomic optimizer checkpoint.
            record['scratch_bytes'] = scratch_headroom(1_600_000_000)
        return record


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', choices=(*ARMS, 'schedule'))
    parser.add_argument('--stop-at', type=int)
    parser.add_argument('--seconds', type=float, default=2400)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--wait-for-slot', action='store_true')
    args = parser.parse_args(argv[1:])
    if args.run == 'schedule':
        print(json.dumps({arm: schedule(arm) for arm in ARMS}, indent=2))
        return 0
    if args.stop_at is not None and (args.stop_at not in range(64, STEPS + 1, 64)):
        parser.error('Stop at a planned 64-update checkpoint')
    if not 0 < args.seconds <= 2400:
        parser.error('A numerical attempt must have a positive time cap of at most 2400 seconds')
    # Fixed through the ordinary study. These field names are used throughout
    # S11's numerical loop and checkpoint/resume implementation.
    vars(args).update(steps=STEPS, accum=1, interval=64, seed=11117, encoder='late', scale_lr=1e-5,
                      unfreeze_at=64, resolution_at=RESOLUTION_AT, low_tokens=TOKENS[0], high_tokens=TOKENS[1],
                      cache=False, synthetic=False, repeat_view=False, bench=False, bf16=False, mixture='real')
    workspace = SCRATCH / 'runs' / args.run
    if args.wait_for_slot:
        print('Waiting for the shared numerical slot', flush=True)
    with numerical_slot(wait=args.wait_for_slot):
        source = snapshot()
        if ma.sha256_file(ma.CHECKPOINTS['moge2_vitl']) != WEIGHT_SHA:
            raise ValueError('Unexpected initial weights')
        if args.resume != (workspace / 'latest.pt').is_file():
            raise ValueError('Use --resume exactly when a completed checkpoint exists')
        workspace.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault('HF_HUB_OFFLINE', '1')
        torch.set_num_threads(4)
        cv2.setNumThreads(1)
        compat.install()
        torch.manual_seed(args.seed)
        return 0 if Fit(args, workspace, source).run() else 2


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
