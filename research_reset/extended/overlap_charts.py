"""E013: use overlapping inverse-depth charts in a single RGB pass."""

import argparse
from pathlib import Path
import resource
import time

import cv2
import torch
import torch.nn.functional as F

from depthModelMax.v5.config import code_identity
from research_reset.architecture_v1.s10.score import write_csv
from research_reset.architecture_v1.s12.probe import save
from research_reset.prep.net import sha256_file
from research_reset.training import compat
from .chart_phase import seam_metrics
from .plane_charts import ARMS as SINGLE_ARMS
from .plane_charts import BATCH, CELL, SEEDS, STEPS, ChartNet, scenes, score, summarize, train


HERE = Path(__file__).resolve().parent
SCRATCH = HERE.parents[1] / 'DepthModelMax_Research' / '.scratch' / 'research_reset_extended' / 'E013'
ARMS = (*SINGLE_ARMS, 'overlap_constant', 'overlap_plane')
PANELS = (('familiar', 21429), ('fov_texture_shift', 93161), ('curved', 13271))
SEAM_READOUTS = tuple(f'{axis}_{part}_slope_mae' for axis in ('x', 'y') for part in ('seam', 'interior'))


def overlap_project(surfaces, chart):
    """Project two dense inverse-depth fields and average all local estimates."""
    n, c, height, width = surfaces.shape
    stride = CELL // 2
    padded = F.pad(surfaces, (stride,) * 4, mode='replicate')
    patches = F.unfold(padded, kernel_size=CELL, stride=stride)
    projected = torch.einsum('ij,bcjk->bcik', chart, patches.reshape(n, c, CELL**2, -1))
    field = F.fold(projected.flatten(1, 2), padded.shape[-2:], kernel_size=CELL, stride=stride)
    # Every retained pixel in these even-sized fields belongs to two windows per axis.
    return field[:, :, stride:stride + height, stride:stride + width] / 4


class OverlapChartNet(ChartNet):
    def __init__(self, arm):
        super().__init__(arm.removeprefix('overlap_'))

    def forward(self, image):
        rgb_readout = F.pixel_shuffle(self.head(self.backbone(image)), CELL)
        inverse_depth_fields = F.softplus(rgb_readout[:, :2]) + .03
        surfaces = overlap_project(inverse_depth_fields, self.chart).clamp_min(.02)
        mix = rgb_readout[:, 2:].sigmoid()
        return (mix * surfaces[:, :1] + (1 - mix) * surfaces[:, 1:]).reciprocal()


def build_model(arm):
    return ChartNet(arm) if arm in SINGLE_ARMS else OverlapChartNet(arm)


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', required=True, type=Path)
    args = parser.parse_args(argv[1:])
    out = HERE / 'experiments' / 'E013'
    if (out / 'done.json').exists():
        raise FileExistsError('E013 is already complete')
    start = time.monotonic()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    compat.install()
    SCRATCH.mkdir(parents=True, exist_ok=True)
    plan = dict(protocol_sha256=sha256_file(out / 'protocol.md'), code_identity=code_identity(),
                snapshot_sha256=sha256_file(args.snapshot), torch=str(torch.__version__), device='cpu',
                precision='float32', train_seed=18773, train_count=64, panel_seeds=dict(PANELS),
                seeds=list(SEEDS), batch=BATCH, steps=STEPS, inputs='E011 synthetic development only')
    save(out / 'plan.json', plan)
    training = scenes(plan['train_seed'], 'training', plan['train_count'])
    panels = {name: scenes(seed, name, 24) for name, seed in PANELS}
    rows, runs = [], []
    for arm in ARMS:
        for seed in SEEDS:
            model, init, params, path = train(arm, seed, training, plan, start, model_factory=build_model,
                                              scratch=SCRATCH)
            runs.append(dict(arm=arm, seed=seed, initial_parameters=init, params=params,
                             checkpoint=str(path), sha256=sha256_file(path)))
            run_rows = []
            with torch.inference_mode():
                for family, (rgb, gt, _, cameras, attributes) in panels.items():
                    for index, (prediction, target) in enumerate(zip(model(rgb)[:, 0].numpy(), gt[:, 0].numpy())):
                        camera = cameras[index]
                        seam = seam_metrics(prediction, target, camera)
                        run_rows.append(dict(arm=arm, seed=seed, family=family, scene=index, regime='synthetic_U',
                                             **attributes[index], **score(prediction, target, camera), **seam))
            write_csv(out / f'{arm}_{seed}.csv', run_rows)
            rows.extend(run_rows)
    if len({r['params'] for r in runs}) != 1 or any(
            len({r['initial_parameters'] for r in runs if r['seed'] == seed}) != 1 for seed in SEEDS):
        raise ValueError('Chart training arms are not matched at initialization')
    if len(rows) != len(ARMS) * len(SEEDS) * len(PANELS) * 24:
        raise ValueError('Incomplete paired development results')
    summary, changes = summarize(rows, 'overlap_plane', ('ordinary', 'plane', 'constant', 'overlap_constant'),
                                 SEAM_READOUTS)
    for name, records in (('per_scene', rows), ('summary', summary), ('paired_changes', changes)):
        write_csv(out / f'{name}.csv', records)
    save(out / 'done.json', dict(plan, status='complete', rows=len(rows), runs=runs,
                                 seconds=time.monotonic() - start,
                                 peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
