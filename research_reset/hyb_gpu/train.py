"""VOD-E038 trainer: arms S and SD, gates G38c and G38d, the shared step count, and the final read (Amendments 38, 39).

    python -m research_reset.hyb_gpu.train gate-c --work W          exit 0 pass, 1 fail; writes W/g38c.json
    python -m research_reset.hyb_gpu.train gate-d --work W          same, W/g38d.json (one per GPU: use one W per GPU)
    python -m research_reset.hyb_gpu.train steps --probe W/g38d.json ... --hours 24 [--steps N] --out plan.json
    python -m research_reset.hyb_gpu.train arm --arm SD --data-config R/data_config.json --steps N --batch B --work DIR
    python -m research_reset.hyb_gpu.train final --data-root R --arm SD=DIR --arm S=DIR --out DIR

`arm` resumes from DIR by itself. Exit codes: 0 finished, 10 futility stop, 11 non-finite stop, 12 stopped by SIGTERM
(saved, start again to go on), anything else is a crash. Pick the GPU with CUDA_VISIBLE_DEVICES.

Every random draw depends only on (seed, step, micro-batch), and the data order only on (seed, batch size). So both arms
see the same images and the same ground-truth patches, and a resumed run repeats an uninterrupted one.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import gc
import hashlib
import json
import math
import os
import random
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from research_reset.hyb_gpu import config as C
from research_reset.hyb_gpu import evaluate as E
from research_reset.hyb_gpu import model as M
from research_reset.models import moge_adapter as MA
from research_reset.training import compat
from research_reset.training import trainer as UT
from research_reset.training.data import ThreadedBatches, UpstreamBatches

FAMILIES = ('ARKitScenes', 'Argoverse2', 'Taskonomy')
EFFECTIVE_BATCH = 8
MIN_STEPS, MAX_STEPS = 4000, 40_000
MIN_FREE = 2 * 1024 ** 3
WORST_AREA, WORST_ASPECTS, TOKEN_RANGE = 500_000, (0.5, 2.0), (1200, 1800)
EXIT = {'done': 0, 'futility': 10, 'nonfinite': 11, 'sigterm': 12}
DATA_TIMEOUT_S = 900
MIN_COMMON = 98                  # per cent of the scoreable frames, below which a set gives no verdict


# ---------------------------------------------------------------- configuration
def make_config(arm: str, data_config: dict, steps: int, batch: int, seed: int = 0, **over) -> dict:
    """The registered settings. `over` replaces top-level entries (tests and local checks only)."""
    if arm not in ('S', 'SD'):
        raise ValueError(f'unknown arm {arm}')
    if EFFECTIVE_BATCH % batch:
        raise ValueError(f'batch {batch} does not divide {EFFECTIVE_BATCH}')
    up = json.loads((C.REPO / 'research_reset/configs/upstream_moge2_train_v2.json').read_text())['loss']
    points = up['B']['points']
    for name in ('global', 'patch_4'):                              # sparse LiDAR: average over the labelled pixels
        up['C']['points'][name]['params']['sparsity_aware'] = True
    cfg = dict(experiment='VOD-E038', arm=arm, seed=seed, steps=steps, batch=batch, accum=EFFECTIVE_BATCH // batch,
               tokens=list(TOKEN_RANGE), lr=dict(head=2.5e-5, backbone=5e-6, tie=2e-6), warmup=1000, lr_floor=0.1,
               clip=1.0, ema=0.999, precision='mixed_bf16', gradient_checkpointing=True,
               shape_weight=1.0 if arm == 'SD' else 0.0, min_teacher_fraction=0.01, own_focal=['Argoverse2'],
               loss={k: up[k] for k in ('B', 'C')},
               shape_loss={'T': {'points': {k: copy.deepcopy(points[k]) for k in ('global', 'patch_4', 'patch_16')}},
                           'skip': {}},
               read_every=1000, checkpoint_every=250, futility_from=0.25, futility_lp=10.0, max_nonfinite=10,
               data=data_config)
    unknown = set(over) - set(cfg)
    if unknown:
        raise ValueError(f'unknown settings {unknown}')
    cfg.update(over)
    cfg['index_sha256'] = {d['name']: MA.sha256_file(Path(d['path'], d['index'])) for d in cfg['data'].get('datasets', [])}
    return cfg


def lr_factor(step: int, steps: int, warmup: int, floor: float) -> float:
    """Factor for the update that follows `step` finished updates."""
    if step < warmup:
        return (step + 1) / warmup
    t = min(1.0, (step - warmup) / max(1, steps - 1 - warmup))
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * t))


def make_optimizer(model, lr: Dict[str, float]) -> torch.optim.Optimizer:
    from moge.train.utils import build_optimizer
    tie = ['*.lora_A', '*.lora_B']
    groups = [dict(name='head', include=['*'], exclude=['*.backbone.*']),
              dict(name='backbone', include=['*.backbone.*'], exclude=tie), dict(name='tie', include=tie)]
    return build_optimizer(model, dict(weight_decay=0.0, foreach=False, params=[
        dict(name=g.pop('name'), type='AdamW', lr=rate, base_lr=rate, params=g) for g, rate in
        zip(groups, (lr['head'], lr['backbone'], lr['tie']))]))


# ---------------------------------------------------------------- data
class StuckLoader(TimeoutError):
    """The threaded loader gave no batch in time, so one of its threads may never end."""


class Batches:
    """The upstream loader with an exact position: `seek(n)` continues after source batch n of the same stream."""

    def __init__(self, data_config: dict, batch: int, seed: int, workspace, threaded: bool):
        compat.install()
        from moge.train.dataloader import TrainDataLoaderPipeline

        class Pipeline(TrainDataLoaderPipeline):
            def _collate_batch(self, instances):
                out = super()._collate_batch(instances)
                out['batch_id'] = instances[0]['batch_id']
                return out
        self.loader = (ThreadedBatches if threaded else UpstreamBatches)(data_config, batch, seed=seed, workspace=workspace)
        self.loader.pipe = Pipeline(copy.deepcopy(data_config), batch, workspace=workspace, seed=seed)
        self.threaded, self.offset, self.position, self.dropped = threaded, 0, 0, 0
        self.stuck = False

    def seek(self, position: int) -> None:
        source = self.loader.pipe._sample_batch()                   # advances the sampler's random stream, reads no file
        for _ in range(position):
            next(source)
        self.offset = self.position = position

    def get(self) -> dict:
        for _ in range(50):
            try:
                with _alarm(DATA_TIMEOUT_S if self.threaded else 0):
                    batch = self.loader.get()
            except StuckLoader:
                self.stuck = True
                raise
            position = self.offset + batch.pop('batch_id')
            self.dropped += position - self.position - 1            # source batches lost to unusable images
            self.position = position
            if 'invalid' not in batch['label_type']:
                return batch
            self.dropped += 1
        raise RuntimeError('50 unusable batches in a row')

    def close(self) -> None:
        if not self.stuck:                                          # close joins every thread without a time limit
            self.loader.close()


@contextlib.contextmanager
def _alarm(seconds: int):
    """Turn a hung loader into an error, so that the run is restarted instead of waiting for ever.
    The process must then leave with os._exit (see main): a normal exit would wait for the loader's threads."""
    if not seconds or threading.current_thread() is not threading.main_thread():
        yield
        return

    def ring(*_):
        raise StuckLoader(f'no training batch within {seconds} s')
    old = signal.signal(signal.SIGALRM, ring)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


# ---------------------------------------------------------------- teacher
def teacher_depth(out: dict, batch: dict, own_focal: Sequence[str] = ('Argoverse2',),
                  min_fraction: float = 0.01) -> Tuple[torch.Tensor, List[bool]]:
    """The teacher's planar depth, NaN where it gives none, and per image whether enough pixels are left.

    The shift is solved at the image's true field of view, or at the teacher's own focal for the datasets in own_focal."""
    depth = torch.full_like(batch['depth'], float('nan'))
    usable = []
    for i, info in enumerate(batch['info']):
        mask = out['mask'][i:i + 1]
        ok = bool((mask > 0.5).float().mean() >= min_fraction)
        if ok:
            fov = None
            if info['dataset'] not in own_focal:
                fov = torch.rad2deg(2 * torch.atan(0.5 / batch['intrinsics'][i, 0, 0]))
            r = MA.recover_depth(out['points'][i:i + 1], mask, out['metric_scale'][i:i + 1].float().log(), fov)
            valid = (r['valid'] & torch.isfinite(r['depth']))[0]
            ok = bool(valid.float().mean() >= min_fraction)
            if ok:
                depth[i] = torch.where(valid, r['depth'][0], depth[i])
        usable.append(ok)
    return depth, usable


def arm_loss(output: dict, teacher: dict, batch: dict, cfg: dict, device) -> Tuple[torch.Tensor, dict]:
    """Mean over the images of the arm's loss, and {dataset: sums over its images} for the log.

    Ground-truth terms come first for the whole batch, so S and SD draw the same ground-truth patches."""
    n = len(batch['label_type'])
    is_valid = teacher['mask'] > 0.5
    batch = {**batch, 'depth_mask_fin': is_valid, 'depth_mask_inf': ~is_valid}      # used by the mask loss only

    def one(b, i):
        return {k: v[i:i + 1] for k, v in b.items()}
    logs, losses = {}, []
    for i in range(n):
        loss, terms = UT.compute_loss(one(output, i), one(batch, i), cfg['loss'], device)
        losses.append(loss)
        d = logs.setdefault(batch['info'][i]['dataset'], {'images': 0})
        d['images'] += 1
        for k, v in {**terms, 'gt_total': float(loss.detach()), 'teacher_valid': float(is_valid[i].float().mean())}.items():
            d[k] = d.get(k, 0.0) + v
    if cfg['shape_weight']:
        depth, usable = teacher_depth(teacher, batch, cfg['own_focal'], cfg['min_teacher_fraction'])
        shape = {**batch, 'depth': depth, 'label_type': ['T' if u else 'skip' for u in usable]}
        for i in range(n):
            loss, terms = UT.compute_loss(one(output, i), one(shape, i), cfg['shape_loss'], device)
            losses[i] = losses[i] + cfg['shape_weight'] * loss
            d = logs[batch['info'][i]['dataset']]
            for k, v in {**terms, 'total': float(loss.detach()), 'skipped': float(not usable[i])}.items():
                k = 'shape/' + k.replace('loss/', '')
                d[k] = d.get(k, 0.0) + v
    return sum(losses) / n, logs


# ---------------------------------------------------------------- arm
def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + '.part')
    part.write_text(json.dumps(obj, indent=1) + '\n')
    os.replace(part, path)


def _empty_cache(device) -> None:
    gc.collect()
    kind = torch.device(device).type
    if kind == 'cuda':
        torch.cuda.empty_cache()
    elif kind == 'mps':
        torch.mps.empty_cache()


def _sync(device) -> None:
    kind = torch.device(device).type
    if kind == 'cuda':
        torch.cuda.synchronize()
    elif kind == 'mps':
        torch.mps.synchronize()


class Arm:
    """One training run in one folder. model, teacher and check are given only by tests with a stand-in model."""

    def __init__(self, cfg: dict, workspace, device: str, model=None, teacher=None, check=M.check_student):
        compat.install()
        self.cuda = torch.device(device).type == 'cuda'
        if self.cuda:
            if not compat.REAL_PIPELINE[0]:
                raise RuntimeError("the 'pipeline' package is missing, so only the slow single-thread loader would work")
            UT.cuda_setup()
        self.cfg, self.ws, self.device, self.check = cfg, Path(workspace), device, check
        self.ws.mkdir(parents=True, exist_ok=True)
        self.hash = UT.config_hash(cfg)
        # The upstream local loss can crash in Metal (torch.multinomial), so on a Mac the losses run on the CPU.
        self.loss_device = 'cpu' if torch.device(device).type == 'mps' else device
        self.model = (model if model is not None else M.build_student()[0]).to(device).train()
        self.teacher = (teacher if teacher is not None else M.load_teacher('vitl')).to(device).eval()
        self.plain = copy.deepcopy(self.model).cpu().eval()         # evaluation copy without autocast hooks
        self.optimizer = make_optimizer(self.model, cfg['lr'])
        rate = cfg['ema']
        self.ema = torch.optim.swa_utils.AveragedModel(self.model, device=device,
                                                       avg_fn=lambda a, p, _: rate * a + (1 - rate) * p)
        for m in (self.model, self.plain, self.ema):
            check(m)
        names = {id(p): n for n, p in self.model.named_parameters()}
        self.names = [[names[id(p)] for p in g['params']] for g in self.optimizer.param_groups]
        self.trainable = [p for g in self.optimizer.param_groups for p in g['params']]
        runtime = dict(research=dict(gradient_checkpointing=cfg['gradient_checkpointing'], precision=cfg['precision']))
        UT.enable_runtime_features(self.model, runtime, device)     # after the copies, as upstream
        if cfg['precision'] == 'mixed_bf16':
            self.teacher.enable_mixed_precision()
        self.step = self.nonfinite = self.skipped = 0
        self.data: Optional[Batches] = None
        self.stop = False
        self.untrained: Optional[List[dict]] = None

    # ------------------------------------------------------------ one step
    def tokens(self, acc: int) -> int:
        return random.Random(f"num_tokens-{self.cfg['seed']}-{self.step}-{acc}").randint(*self.cfg['tokens'])

    def forward_loss(self, batch: dict, acc: int, tokens: Optional[int] = None) -> Tuple[torch.Tensor, dict]:
        def move(d, device):
            return {k: v.to(device) if torch.is_tensor(v) else v for k, v in d.items()}
        seed = int(hashlib.sha256(f"{self.cfg['seed']}-{self.step}-{acc}".encode()).hexdigest()[:8], 16)
        tokens = tokens or self.tokens(acc)
        batch = move(batch, self.device)
        with torch.no_grad():
            teacher = self.teacher(batch['image'], num_tokens=tokens)
        output = self.model(batch['image'], num_tokens=tokens)
        random.seed(seed), np.random.seed(seed), torch.manual_seed(seed)
        d = self.loss_device
        return arm_loss(move(output, d), move(teacher, d), move(batch, d), self.cfg, d)

    def accumulate(self, batches=None, tokens: Optional[int] = None) -> dict:
        """Gradients of one effective batch; batches: ready micro-batches instead of the loader's next ones."""
        logs, total, wait = {}, 0.0, 0.0
        for acc in range(self.cfg['accum']):
            t = time.time()
            batch = self.data.get() if batches is None else batches[acc]
            wait += time.time() - t
            loss, terms = self.forward_loss(batch, acc, tokens)
            (loss / self.cfg['accum']).backward()
            total += float(loss.detach()) / self.cfg['accum']
            for ds, d in terms.items():
                into = logs.setdefault(ds, {})
                for k, v in d.items():
                    into[k] = into.get(k, 0.0) + v
        for d in logs.values():                                     # sums over images -> means over the dataset's images
            for k in d:
                d[k] = d[k] if k in ('images', 'shape/skipped') else d[k] / d['images']
        return dict(loss=total, wait_s=wait, datasets=logs)

    def apply(self) -> dict:
        """Clip, update (skipped when the gradient is not finite), average."""
        norm = float(torch.nn.utils.clip_grad_norm_(self.trainable, self.cfg['clip']))
        factor = lr_factor(self.step, self.cfg['steps'], self.cfg['warmup'], self.cfg['lr_floor'])
        for g in self.optimizer.param_groups:
            g['lr'] = g['base_lr'] * factor
        finite = math.isfinite(norm)
        if finite:
            self.optimizer.step()
            self.nonfinite = 0
        else:
            self.nonfinite += 1
            self.skipped += 1
        self.optimizer.zero_grad(set_to_none=True)
        self.ema.update_parameters(self.model)
        self.step += 1
        return dict(step=self.step, grad_norm=norm, updated=finite, lr=[g['lr'] for g in self.optimizer.param_groups])

    def train_step(self) -> dict:
        t = time.time()
        logs = self.accumulate()
        logs.update(self.apply())
        _sync(self.device)
        logs.update(step_s=time.time() - t, position=self.data.position, dropped=self.data.dropped, time=time.time())
        if self.cuda:
            logs['peak_gb'] = torch.cuda.max_memory_reserved() / 1024 ** 3
        self._append('metrics.jsonl', logs)
        return logs

    def _append(self, name: str, record: dict) -> None:
        with open(self.ws / name, 'a') as f:
            f.write(json.dumps(record) + '\n')

    # ------------------------------------------------------------ checkpoints
    def _checkpoints(self) -> List[Path]:
        return sorted((self.ws / 'checkpoints').glob('step_*.pt'), reverse=True)

    def save(self) -> Path:
        path = self.ws / 'checkpoints' / f'step_{self.step:08d}.pt'
        path.parent.mkdir(exist_ok=True)
        part = path.with_suffix('.part')
        state = dict(step=self.step, config_hash=self.hash, names=self.names, position=self.data.position,
                     dropped=self.data.dropped, nonfinite=self.nonfinite, skipped=self.skipped,
                     model=self.model.state_dict(), ema=self.ema.state_dict(), optimizer=self.optimizer.state_dict())
        try:
            with open(part, 'wb') as f:
                torch.save(state, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(part, path)
        finally:
            part.unlink(missing_ok=True)
        for old in self._checkpoints()[2:]:
            old.unlink()
        return path

    def resume(self) -> bool:
        """Load the newest readable checkpoint; a checkpoint of another configuration is refused."""
        found = self._checkpoints()
        for path in found:
            try:
                state = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
            except Exception as e:  # noqa: BLE001  (a damaged file: use the one before it)
                self._append('events.jsonl', dict(event='unreadable checkpoint', path=str(path), error=str(e)[:300]))
                path.replace(path.with_suffix('.bad'))              # so that it does not count as one of the last two
                continue
            if state['config_hash'] != self.hash:
                raise RuntimeError(f'{path} was written with a different configuration')
            if state['names'] != self.names:
                raise RuntimeError(f'{path} lists the parameters in another order')
            self.model.load_state_dict(state['model'], strict=True)
            self.ema.load_state_dict(state['ema'], strict=True)
            self.optimizer.load_state_dict(state['optimizer'])
            self.step, self.nonfinite, self.skipped = state['step'], state['nonfinite'], state['skipped']
            self.check(self.model), self.check(self.ema)
            self.open_data(state['position'])
            self.data.dropped = state['dropped']
            return True
        if found:
            raise RuntimeError('no checkpoint is readable')
        return False

    def open_data(self, position: int = 0) -> None:
        self.data = Batches(self.cfg['data'], self.cfg['batch'], self.cfg['seed'], self.ws, threaded=self.cuda)
        self.data.seek(position)

    # ------------------------------------------------------------ dev_select reads
    def _read(self, weights, label: str) -> List[dict]:
        """dev_select rows of a state_dict on the plain copy, saved as reads/<label>.csv; pixels stay in reads/<label>/."""
        self.plain.load_state_dict(weights, strict=True)
        self.check(self.plain)
        _empty_cache(self.device)
        out = self.ws / 'reads' / label
        rows = E.read(self.plain, E.dev_frames(), self.device, C.TOKENS, dump_dir=out)
        self.plain.to('cpu')
        _empty_cache(self.device)
        E.write_rows(out.with_suffix('.csv'), rows)
        return rows

    def dev_read(self) -> Tuple[dict, bool]:
        """Read the EMA and the raw weights at this step against untrained; True: the futility rule stops the arm."""
        summary = self.ws / 'reads' / f'step_{self.step:06d}.json'
        if summary.is_file():
            r = json.loads(summary.read_text())
            return r, r['futile']
        t = time.time()
        r = dict(step=self.step, versus='untrained HYB221, dev_select, lp')
        for kind, weights in (('ema', self.ema.module.state_dict()), ('raw', self.model.state_dict())):
            label = f'step_{self.step:06d}_{kind}'
            rows = self._read(weights, label)
            versus = E.compare(rows, self.untrained)
            r[kind] = dict(summary=E.summarise(rows), versus_untrained=versus)
            shutil.rmtree(self.ws / 'reads' / label, ignore_errors=True)
        lb = r['ema']['versus_untrained']['U']['lb95']
        r['futile'] = bool(self.cfg['futility_from'] * self.cfg['steps'] <= self.step < self.cfg['steps']
                           and lb > self.cfg['futility_lp'])
        r['seconds'] = time.time() - t
        _write_json(summary, r)
        return r, r['futile']

    def _load_untrained(self) -> None:
        """Call before resume, while the plain copy still holds the untrained weights."""
        path = self.ws / 'reads/untrained.csv'
        dumps = self.ws / 'reads/untrained'

        def complete(rows):                                         # every futility decision uses this read
            return bool(rows) and all(r['status'] == 'ok' for r in rows)
        rows = E.read_rows(path) if path.is_file() and dumps.is_dir() else []
        if not complete(rows):
            rows = self._read(self.plain.state_dict(), 'untrained')
        if not complete(rows):
            raise RuntimeError(f'the untrained model did not read every dev_select frame; see {path}')
        self.untrained = rows

    # ------------------------------------------------------------ run
    def status(self, state: str, **more) -> None:
        _write_json(self.ws / 'status.json', dict(arm=self.cfg['arm'], state=state, step=self.step, steps=self.cfg['steps'],
                                                  skipped=self.skipped, pid=os.getpid(), time=time.time(), **more))

    def run(self) -> str:
        """Train to the last step or a registered stop; returns the outcome (a key of EXIT)."""
        done = self.ws / 'result.json'
        if done.is_file():
            r = json.loads(done.read_text())
            if r['config_hash'] != self.hash:
                raise RuntimeError(f'{done} belongs to a different configuration')
            return r['outcome']
        try:
            return self._run()
        except BaseException as e:
            with contextlib.suppress(OSError):                      # a full disk must not hide the error (main looks for StuckLoader)
                self.status('crashed', error=f'{type(e).__name__}: {e}'[:500])
            raise

    def _run(self) -> str:
        reads = bool(self.cfg['read_every'])
        self.status('starting')
        if reads:
            self._load_untrained()
        if not self.resume():
            self.open_data()
        self._append('events.jsonl', dict(event='start', step=self.step, time=time.time(), pid=os.getpid(),
                                          config_hash=self.hash, torch=torch.__version__, device=str(self.device)))
        _write_json(self.ws / 'config.json', self.cfg)
        old = {s: signal.signal(s, self._on_signal) for s in (signal.SIGTERM, signal.SIGINT)} \
            if threading.current_thread() is threading.main_thread() else {}
        outcome, pace = None, None
        try:
            while outcome is None:
                last = self.step >= self.cfg['steps']
                if reads and self.step and (last or self.step % self.cfg['read_every'] == 0):
                    self.status('reading dev_select')
                    if self.dev_read()[1]:
                        outcome = 'futility'
                        break
                if self.nonfinite >= self.cfg['max_nonfinite']:
                    outcome = 'nonfinite'
                elif last:
                    outcome = 'done'
                elif self.stop:
                    outcome = 'sigterm'
                else:
                    logs = self.train_step()
                    pace = logs['step_s'] if pace is None else 0.95 * pace + 0.05 * logs['step_s']
                    if self.step % self.cfg['checkpoint_every'] == 0 or self.step == self.cfg['steps']:
                        self.save()
                    if self.step % 10 == 0 or self.step < 10:
                        self.status('training', loss=logs['loss'], step_s=pace,
                                    hours_left=pace * (self.cfg['steps'] - self.step) / 3600)
            if outcome != 'done':
                self.save()
            self.status(outcome)
        finally:
            self.data.close()
            for s, handler in old.items():
                signal.signal(s, handler)
        if outcome != 'sigterm':
            self.finish(outcome)
        self._append('events.jsonl', dict(event=outcome, step=self.step, time=time.time()))
        return outcome

    def finish(self, outcome: str) -> None:
        """Export the EMA of the last step and record the outcome."""
        path = self.export()
        _write_json(self.ws / 'result.json', dict(arm=self.cfg['arm'], outcome=outcome, step=self.step, steps=self.cfg['steps'],
                                                  skipped=self.skipped, config_hash=self.hash, package=str(path)))
        shutil.rmtree(self.ws / 'reads/untrained', ignore_errors=True)

    def export(self) -> Path:
        return M.export_package(self.ema, self.ws / 'final')

    def _on_signal(self, *_) -> None:
        self.stop = True


# ---------------------------------------------------------------- gates before the download
def _native_config(work: Path) -> dict:
    """Data config of the shipped train-role frames in the loader's format; converted anew, because a gate that is repeated
    for changed code must not test the files and settings of the old code."""
    from research_reset.hyb_gpu import data as D
    shutil.rmtree(work / 'native_moge', ignore_errors=True)
    return D.native_to_moge(C.NATIVE, work / 'native_moge', 'train')


def _mixed_batch(data: Batches, accum: int) -> List[dict]:
    """Micro-batches of one effective batch that holds all three datasets."""
    for _ in range(50):
        batches = [data.get() for _ in range(accum)]
        if {i['dataset'] for b in batches for i in b['info']} == set(FAMILIES):
            return batches
    raise RuntimeError('no effective batch with all three datasets')


def gate_g38c(work, device: str, data_config: Optional[dict] = None, make=Arm, **over) -> Tuple[bool, dict]:
    """G38c on a throwaway copy with the SD loss. bf16 can only be compared with fp32 on CUDA; elsewhere it fails."""
    work = Path(work)
    over = {'warmup': 1, **over}                    # full learning rate, otherwise the first update is below fp32 resolution
    cfg = make_config('SD', data_config or _native_config(work), MIN_STEPS, over.pop('batch', 1), **over)
    arm = make(cfg, work / 'g38c', device)
    arm.open_data()
    try:
        batches = _mixed_batch(arm.data, cfg['accum'])
    finally:
        arm.data.close()
    logs = arm.accumulate(batches)
    named = {n: p for n, p in arm.model.named_parameters() if p.requires_grad}
    missing = [n for n, p in named.items() if p.grad is None]
    bad = [n for n, p in named.items() if p.grad is not None and not torch.isfinite(p.grad).all()]
    zero = [n for n, p in named.items() if p.grad is not None and not p.grad.any()]
    details = dict(loss=logs['loss'], datasets=logs['datasets'], trainable=sum(p.numel() for p in named.values()),
                   without_gradient=missing[:20], non_finite_gradient=bad[:20], all_zero_gradient=zero[:20])
    patches = {k: sum(d.get(f'shape/{k}', 0.0) for d in logs['datasets'].values()) for k in ('patch_4', 'patch_16')}
    checks = dict(finite_loss=math.isfinite(logs['loss']), gradients=not missing and not bad,
                  teacher_patches=all(v > 0 for v in patches.values()))
    if cfg['precision'] == 'mixed_bf16':
        for m in (arm.model, arm.teacher):
            for handle in m._autocast_handles:
                handle.remove()
        with torch.no_grad():
            fp32 = sum(float(arm.forward_loss(b, i)[0]) for i, b in enumerate(batches)) / len(batches)
        details.update(loss_fp32=fp32, precision_difference=abs(logs['loss'] / fp32 - 1))
        checks['precision'] = details['precision_difference'] <= 0.05
    else:
        checks['precision'] = False
    before = {n: p.detach().to('cpu', copy=True) for n, p in named.items()}
    arm.apply()
    details['unchanged_by_step'] = [n for n, p in named.items() if torch.equal(before[n], p.detach().cpu())][:20]
    try:
        arm.check(arm.model), arm.check(arm.ema)
        checks['sharing'] = True
    except AssertionError as e:
        checks['sharing'], details['sharing_error'] = False, str(e)
    details.update(checks=checks, teacher_patch_losses=patches, device=str(device))
    return all(checks.values()), details


def gpu_processes() -> List[str]:
    """Compute processes of other programs on the current CUDA device."""
    uuid = str(torch.cuda.get_device_properties(0).uuid)
    out = subprocess.run(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,process_name', '--format=csv,noheader'],
                         capture_output=True, text=True, timeout=60, check=True).stdout
    rows = [line.strip() for line in out.splitlines() if uuid in line]
    return [r for r in rows if r.split(',')[1].strip() != str(os.getpid())]


def _worst_case(arm: Arm, data_config: dict, batch: int, work: Path) -> None:
    """Two full SD steps at each extreme image shape with the heaviest loss table (dense labels)."""
    dense = [d for d in data_config['datasets'] if d['label_type'] == 'B']
    arm.cfg = {**arm.cfg, 'batch': batch, 'accum': EFFECTIVE_BATCH // batch}
    for aspect in WORST_ASPECTS:
        shaped = {**data_config, 'datasets': dense, 'area_range': [WORST_AREA] * 2, 'aspect_ratio_range': [aspect] * 2}
        data = Batches(shaped, batch, arm.cfg['seed'], work, threaded=False)
        one = data.get()
        for _ in range(2):
            arm.accumulate([one] * arm.cfg['accum'], TOKEN_RANGE[1])
            arm.apply()


def gate_g38d(work, device: str, data_config: Optional[dict] = None, make=Arm, batches: Sequence[int] = (4, 2, 1),
              timed_steps: int = 8, **over) -> Tuple[bool, dict]:
    """G38d: largest forward batch whose worst case leaves 2 GB, and the SD step time on ordinary batches at that size."""
    work = Path(work)
    cuda = torch.device(device).type == 'cuda'
    details = dict(device=str(device), tried={}, batch=None, step_s=None)
    if cuda:
        details['gpu'] = torch.cuda.get_device_name(0)
        details['other_processes'] = gpu_processes()
        if details['other_processes']:
            return False, dict(details, reason='another program computes on this GPU')
    data_config = data_config or _native_config(work)
    arm = make(make_config('SD', data_config, MIN_STEPS, batches[0], **over), work / 'g38d', device)
    for batch in batches:
        fits, free = True, None
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        try:
            _worst_case(arm, data_config, batch, work)
        except torch.cuda.OutOfMemoryError:
            fits = False
        if cuda:
            now, total = torch.cuda.mem_get_info()
            outside = total - now - torch.cuda.memory_reserved()    # CUDA context, desktop
            free = total - outside - torch.cuda.max_memory_reserved() if fits else 0
            fits = fits and free >= MIN_FREE
        details['tried'][str(batch)] = dict(fits=fits, free_gb=None if free is None else free / 1024 ** 3)
        arm.optimizer.zero_grad(set_to_none=True)
        _empty_cache(device)
        if fits:
            details['batch'] = batch
            break
    if details['batch'] is None:
        return False, dict(details, reason='the worst case leaves less than 2 GB at batch 1')
    arm.open_data()
    try:
        times = [arm.train_step()['step_s'] for _ in range(timed_steps + 2)][2:]    # the loader's queue fills first
    finally:
        arm.data.close()
    details.update(step_s=sum(times) / len(times), step_s_max=max(times))
    if not cuda:
        return False, dict(details, reason='memory was not measured: not a CUDA device')
    return True, details


def shared_steps(probes: Sequence[dict], hours: float = 24.0, steps: Optional[int] = None,
                 read_s: float = 0.0) -> Tuple[bool, dict]:
    """One batch size and step count for both arms from the G38d details of every GPU used.

    read_s: seconds of one dev_select read; two are taken every 1,000 steps and count toward `hours`."""
    batch = min(p['batch'] for p in probes)
    step_s = max(p['step_s'] for p in probes if p['batch'] == batch)
    cost = step_s + 2 * read_s / 1000
    fit = int(hours * 3600 / cost) // 500 * 500
    out = dict(batch=batch, step_s=step_s, read_s=read_s, hours=hours, steps_that_fit=fit)
    if steps is not None:
        return True, dict(out, steps=steps, source='--steps', hours_needed=steps * cost / 3600)
    if fit < MIN_STEPS:
        need = MIN_STEPS * cost / 3600
        return False, dict(out, steps=None, hours_needed=need, reason=f'{MIN_STEPS} steps need {need:.1f} hours')
    steps = min(fit, MAX_STEPS)
    return True, dict(out, steps=steps, source='--hours', hours_needed=steps * cost / 3600)


# ---------------------------------------------------------------- final read
def verdict(c: Optional[dict]) -> str:
    if c is None or not math.isfinite(c['U']['ub95']):
        return 'not measured'
    return 'supported' if c['U']['ub95'] < 0 else 'refuted' if c['U']['lb95'] > 0 else 'inconclusive'


def _coverage(raw: Dict[str, List[dict]], common: Sequence[dict], frames: int) -> dict:
    """What one set lost, and whether it still gives a verdict (Amendment 39 item 1)."""
    scoreable = len({r['id'] for rows in raw.values() for r in rows if r['status'] == 'ok'})
    lost_families = [f for f in FAMILIES if f not in {r['family'] for r in common}]
    why = None
    if lost_families:
        why = f'no common frame of {", ".join(lost_families)}'
    elif 100 * len(common) < MIN_COMMON * scoreable:
        why = f'only {len(common)} of {scoreable} scoreable frames were read by every model (at least {MIN_COMMON} % needed)'
    return dict(frames=frames, scoreable=scoreable, common_frames=len(common), lost_frames=frames - len(common),
                complete=why is None, why_incomplete=why, by_model={n: E.losses(rows, FAMILIES) for n, rows in raw.items()})


def final_read(data_root, arms: Dict[str, Path], out, device: str, frames: Optional[Dict[str, list]] = None,
               load=None) -> dict:
    """Holdout and dev_select for untrained HYB221, ViT-L, ViT-B and each arm's final EMA, on one common mask per set.

    arms: {'S': run folder, 'SD': run folder}; an arm without result.json is reported as missing. A finished model read
    is kept, so an interrupted call goes on where it stopped; a finished final read is returned as is. A holdout that is
    not complete (`_coverage`) gives no verdict and no candidate."""
    out, data_root = Path(out), Path(data_root)
    done = out / 'final.json'
    if done.is_file():
        return json.loads(done.read_text())
    results = {a: json.loads((Path(d) / 'result.json').read_text()) for a, d in arms.items() if (Path(d) / 'result.json').is_file()}
    if frames is None:
        rels = (data_root / 'holdout.txt').read_text().split()
        frames = dict(holdout=E.moge_frames(data_root / 'holdout', rels), dev_select=E.dev_frames())
    load = load or (lambda name: M.build_student()[0] if name == 'untrained' else
                    M.load_teacher(name) if name in ('vitl', 'vitb') else M.build_student(package=results[name]['package'])[0])
    names = ['untrained', 'vitl', 'vitb', *results]
    for name in names:
        todo = [s for s in frames if not (out / s / f'{name}.csv').is_file()]
        if todo:
            model = load(name)
            for s in todo:
                E.write_rows(out / s / f'{name}.csv', E.read(model, frames[s], device, C.TOKENS, dump_dir=out / s / name))
            del model
            _empty_cache(device)
    report = dict(experiment='VOD-E038', unit='lp, negative: the first model is better', tokens=C.TOKENS, arms=results,
                  missing_arms=[a for a in arms if a not in results],
                  stopped_early={a: {k: r[k] for k in ('outcome', 'step', 'steps')} for a, r in results.items()
                                 if r['outcome'] != 'done'}, sets={})
    for s in frames:
        raw = {n: E.read_rows(out / s / f'{n}.csv') for n in names}
        tables = dict(zip(names, E.common(*raw.values())))
        pairs = [(a, b) for a in results for b in ('untrained', 'vitl', 'vitb')] + [('untrained', 'vitl'), ('untrained', 'vitb')]
        if {'S', 'SD'} <= set(results):
            pairs.append(('SD', 'S'))
        cover = _coverage(raw, tables['untrained'], len(frames[s]))
        report['sets'][s] = dict(
            **cover,
            failed={n: {r['id']: r['reason'] for r in rows if r['status'] != 'ok'} for n, rows in raw.items()},
            summary={n: E.summarise(t, FAMILIES) for n, t in tables.items()},
            comparisons={f'{a} - {b}': dict(E.compare(tables[a], tables[b], expected=FAMILIES), dropped=cover['lost_frames'])
                         for a, b in pairs})
    held = report['sets']['holdout']
    comparisons = held['comparisons']
    report['hypotheses'] = {h: verdict(comparisons.get(pair) if held['complete'] else None) for h, pair in
                            (('H38a', 'SD - untrained'), ('H38b', 'S - untrained'), ('H38c', 'SD - S'))}
    rule = {}
    for a, r in results.items():
        c = comparisons[f'{a} - untrained']
        rule[a] = dict(reached_last_step=r['outcome'] == 'done', U=c['U']['ub95'] < 0, oracle=c['oracle']['ub95'] <= 2,
                       K=c['K']['ub95'] <= 3, complete_read=held['complete'])
    passing = [a for a in rule if all(rule[a].values())]
    report.update(candidate_rule=rule, candidate=min(passing, key=lambda a: held['summary'][a]['U']) if passing else None)
    _write_json(done, report)
    for s in frames:
        for n in names:
            shutil.rmtree(out / s / n, ignore_errors=True)          # per-pixel dumps
    return report


# ---------------------------------------------------------------- command line
def _gate(name: str, fn, work: Path, device: str) -> int:
    work.mkdir(parents=True, exist_ok=True)
    ok, details = fn(work, device)
    _write_json(work / f'{name}.json', dict(gate=name, ok=ok, **details))
    print(json.dumps(dict(gate=name, ok=ok, **details), indent=1), flush=True)
    return 0 if ok else 1


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser(prog='hyb_gpu.train', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--device', default='cuda')
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('gate-c', 'gate-d'):
        sub.add_parser(name).add_argument('--work', type=Path, required=True)
    p = sub.add_parser('steps')
    p.add_argument('--probe', type=Path, nargs='+', required=True)
    p.add_argument('--hours', type=float, default=24.0)
    p.add_argument('--steps', type=int)
    p.add_argument('--read-s', type=float, default=0.0)
    p.add_argument('--out', type=Path, required=True)
    p = sub.add_parser('arm')
    p.add_argument('--arm', choices=('S', 'SD'), required=True)
    p.add_argument('--data-config', type=Path, required=True)
    p.add_argument('--steps', type=int, required=True)
    p.add_argument('--batch', type=int, required=True)
    p.add_argument('--work', type=Path, required=True)
    p = sub.add_parser('final')
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--arm', action='append', required=True, metavar='NAME=DIR')
    p.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(argv[1:])
    try:
        return _command(a)
    except StuckLoader:                     # a normal exit would join the loader's threads and hang
        traceback.print_exc()
        sys.stdout.flush(), sys.stderr.flush()
        os._exit(1)


def _command(a) -> int:
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')    # image sizes vary: less fragmentation
    if a.cmd == 'gate-c':
        return _gate('g38c', gate_g38c, a.work, a.device)
    if a.cmd == 'gate-d':
        return _gate('g38d', gate_g38d, a.work, a.device)
    if a.cmd == 'steps':
        ok, d = shared_steps([json.loads(f.read_text()) for f in a.probe], a.hours, a.steps, a.read_s)
        _write_json(a.out, dict(ok=ok, **d))
        print(json.dumps(d), flush=True)
        return 0 if ok else 1
    if a.cmd == 'arm':
        cfg = make_config(a.arm, json.loads(a.data_config.read_text()), a.steps, a.batch)
        return EXIT[Arm(cfg, a.work, a.device).run()]
    report = final_read(a.data_root, {k: Path(v) for k, v in (x.split('=', 1) for x in a.arm)}, a.out, a.device)
    print(json.dumps({k: report[k] for k in ('hypotheses', 'stopped_early', 'candidate_rule', 'candidate')}, indent=1), flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
