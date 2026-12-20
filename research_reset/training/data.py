"""Synchronous driver for the UNMODIFIED upstream MoGe data pipeline.

`moge.train.dataloader.TrainDataLoaderPipeline` implements dataset sampling with the published weights, per-batch
aspect/area sampling, the camera-aware perspective augmentation (virtual rotation + FoV + crop, depth re-projected
to planar z of the new camera), disparity-space depth interpolation, normals from depth, colour augmentation,
metric/relative handling and masks.  Its threading comes from the `pipeline` package, which is not installed here;
`UpstreamBatches` calls the same bound methods in the same order:

    _sample_batch -> (per instance) _load_instance -> _process_instance -> drop 'invalid'
    -> keep only complete source batches (as `_SourceBatchGroup`) -> _collate_batch

Only the concurrency differs (no worker threads, no prefetch buffer); the random streams are the upstream ones
(`random.Random(seed)` for sampling, per-instance seeds for processing), so batches are identical to upstream's for
a given seed when the upstream pipeline preserves order (its Parallel nodes are FIFO).
"""
from __future__ import annotations

from copy import deepcopy
from typing import Dict, Optional

from research_reset.training import compat


def pipeline_class(alt_view: bool = False):
    """`TrainDataLoaderPipeline`, or (alt_view) a subclass that samples the SAME instances in the same order but re-seeds the per-instance augmentation, giving an
    independently augmented view (aspect/area, FoV, crop, rotation, flip, colour) of every image: the second supervised view of the equal-compute control B1x."""
    compat.install()
    from moge.train.dataloader import TrainDataLoaderPipeline
    if not alt_view:
        return TrainDataLoaderPipeline

    class AltViewPipeline(TrainDataLoaderPipeline):
        def _process_instance(self, instance):
            instance = dict(instance)
            instance['seed'] = (int(instance['seed']) * 2654435761 + 97) % (2 ** 31)
            return super()._process_instance(instance)
    return AltViewPipeline


class ThreadedBatches:
    """The upstream threaded loader (real `pipeline` package: load workers, process workers, prefetch buffer), as `train_moge12.py` uses it.  Worker counts:
    MOGE_NUM_LOAD_WORKERS (default 4) / MOGE_NUM_PROCESS_WORKERS (default 8).  Batch contents/order equal the synchronous driver's (verified in session 3).  Resume restores the
    sampler RNG only, so data order restarts a few batches later than the consumed position - the same approximation as upstream's checkpoints."""

    def __init__(self, data_config: dict, batch_size: int, seed: Optional[int] = 0, workspace=None, alt_view: bool = False, buffer_size: int = 8):
        self.pipe = pipeline_class(alt_view)(deepcopy(data_config), batch_size, buffer_size=buffer_size, workspace=workspace, seed=seed)
        self.batch_size, self._started = batch_size, False
        self.incomplete_batches = 0
        self.dropped_instances = 0

    def _start(self):
        if not self._started:
            self.pipe.__enter__()
            self._started = True

    def get(self, max_failed_batches: int = 50) -> Dict:
        self._start()
        return self.pipe.get()

    def state_dict(self) -> dict:
        return self.pipe.state_dict()

    def load_state_dict(self, state: dict) -> None:
        if self._started:
            raise RuntimeError('load the data state before the first batch is requested')
        self.pipe.load_state_dict(state)

    def close(self) -> None:
        if self._started:
            self.pipe.__exit__(None, None, None)
            self._started = False


class UpstreamBatches:
    def __init__(self, data_config: dict, batch_size: int, seed: Optional[int] = 0, workspace=None, alt_view: bool = False):
        compat.install()
        self.pipe = pipeline_class(alt_view)(deepcopy(data_config), batch_size, workspace=workspace, seed=seed)
        self.batch_size = batch_size
        self._gen = None
        self.incomplete_batches = 0
        self.dropped_instances = 0

    def _next_source_batch(self):
        if self._gen is None:
            self._gen = self.pipe._sample_batch()
        return next(self._gen)

    def get(self, max_failed_batches: int = 50) -> Dict:
        for _ in range(max_failed_batches):
            batch = self._next_source_batch()
            done = []
            for inst in batch:
                inst = self.pipe._process_instance(self.pipe._load_instance(inst))
                if inst['label_type'] != 'invalid':
                    done.append(inst)
            if len(done) == self.batch_size:
                return self.pipe._collate_batch(done)
            self.incomplete_batches += 1
            self.dropped_instances += len(done)
        raise RuntimeError(f'{max_failed_batches} consecutive incomplete batches: the data or the processing is broken')

    def state_dict(self) -> dict:
        return self.pipe.state_dict()

    def load_state_dict(self, state: dict) -> None:
        self.pipe.load_state_dict(state)
        self._gen = None

    def close(self) -> None:
        return None
