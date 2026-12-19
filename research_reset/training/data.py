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


class UpstreamBatches:
    def __init__(self, data_config: dict, batch_size: int, seed: Optional[int] = 0, workspace=None):
        compat.install()
        from moge.train.dataloader import TrainDataLoaderPipeline
        self.pipe = TrainDataLoaderPipeline(deepcopy(data_config), batch_size, workspace=workspace, seed=seed)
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
