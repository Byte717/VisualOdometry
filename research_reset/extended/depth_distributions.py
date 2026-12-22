"""Train and evaluate coherent scene hypotheses and hierarchical ray termination."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from depthModelMax.v5.backend import memory_report, select_device
from depthModelMax.v5.config import code_identity
from research_reset.architecture_v1.s10.score import write_csv
from research_reset.architecture_v1.s10.train import mac_memory
from research_reset.architecture_v1.s12.analysis.diagnostics import masked_jumps
from research_reset.architecture_v1.s12.probe import save
from research_reset.architecture_v1.s12.train import numerical_slot
from research_reset.prep.net import sha256_file
from research_reset.training import compat
from .plane_charts import checkpoint, score, weights_hash
from .replay import within


HERE = Path(__file__).resolve().parent
SCRATCH = HERE.parents[1] / 'DepthModelMax_Research' / '.scratch' / 'research_reset_extended'
HEIGHT, WIDTH = 40, 56
RAYS = 32
SEEDS = (11117, 27311, 61817)
BATCH = 8
NOISE = .10
LOG_MIN, LOG_MAX = math.log(.35), math.log(16.)
BINS = 16
STUDIES = {
    'E020': (('ordinary', 'ray_independent', 'scene_mixture'), 192, 14921,
             ('familiar', 'texture_shift', 'uninformative')),
    'E021': (('ordinary', 'flat', 'tree_full', 'tree_hierarchical'), 160, 86329,
             ('familiar', 'thin', 'wide')),
}


class DepthDecoder(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.local = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.SiLU())
        self.context = nn.Sequential(
            nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=2, dilation=2), nn.SiLU(),
        )
        self.fused = nn.Sequential(nn.Conv2d(48, 24, 3, padding=1), nn.SiLU(), nn.Conv2d(24, channels, 1))
        if channels == 3:
            # Both hypotheses start near the same metric gauge but not at an identical field.
            with torch.no_grad():
                self.fused[-1].bias[:2] += torch.tensor([.65, 1.05])

    def forward(self, image):
        local = self.local(image)
        context = F.interpolate(self.context(local), local.shape[-2:], mode='bilinear', align_corners=False)
        return self.fused(torch.cat((local, context), dim=1))


def laplace_log_prob(centres, target):
    return -(centres - target).abs() / NOISE - math.log(2 * NOISE)


def mixture_nll(centres, logits, target, joint):
    """One log likelihood per scene, normalized by number of scored rays after marginalizing."""
    likelihood = laplace_log_prob(centres, target[:, None])
    weights = F.log_softmax(logits, dim=1)
    if joint:
        return -torch.logsumexp(weights + likelihood.sum(dim=-1), dim=1) / target.shape[-1]
    return -torch.logsumexp(weights[..., None] + likelihood, dim=1).mean(dim=-1)


def tree_log_probs(nodes):
    """Breadth-first logits, left child uses sigmoid(node), all leaf mass is retained."""
    mass = torch.zeros_like(nodes[:, :1])
    start = 0
    for size in (1, 2, 4, 8):
        split = nodes[:, start:start + size]
        left = mass + F.logsigmoid(split)
        right = mass + F.logsigmoid(-split)
        mass = torch.stack((left, right), dim=2).flatten(1, 2)
        start += size
    return mass


def readout(raw, study, arm):
    if study == 'E020':
        mix_logit = raw[:, 2].mean(dim=(1, 2))
        logits = torch.stack((mix_logit, torch.zeros_like(mix_logit)), dim=1)
        centres = raw[:, :2]
        point = (centres * logits.softmax(dim=1)[..., None, None]).sum(dim=1)
        return point, centres, logits
    if arm == 'ordinary':
        return .65 + raw.sum(dim=1) / math.sqrt(BINS-1), None, None
    if arm == 'tree_hierarchical':
        coarsened = F.avg_pool2d(raw[:, :3], kernel_size=4, stride=4)
        coarse = F.interpolate(coarsened, raw.shape[-2:], mode='bilinear', align_corners=False)
        raw = torch.cat((coarse, raw[:, 3:]), dim=1)
    if arm == 'flat':
        log_probs = torch.cat((raw, torch.zeros_like(raw[:, :1])), dim=1).log_softmax(dim=1)
    else:
        log_probs = tree_log_probs(raw)
    bins = bin_centres(raw.device)
    return (log_probs.exp() * bins[None, :, None, None]).sum(dim=1), log_probs, None


def bin_centres(device):
    return LOG_MIN + (torch.arange(BINS, device=device) + .5) * ((LOG_MAX - LOG_MIN) / BINS)


def mask_for(rng, index):
    if index % 3 == 1:
        return rng.random((HEIGHT, WIDTH)) < .25
    if index % 3 == 2:
        return np.broadcast_to(np.arange(HEIGHT)[:, None] % 4 == index % 4, (HEIGHT, WIDTH))
    return np.ones((HEIGHT, WIDTH), dtype=bool)


def render(study, seed, family, count):
    """Freeze identical RGB inputs, labels, masks, and ray draws for all arms."""
    rng = np.random.default_rng(seed)
    y, x = np.indices((HEIGHT, WIDTH), dtype=np.float32)
    x = 2*(x+.5)/WIDTH - 1
    y = 2*(y+.5)/HEIGHT - 1
    descriptions = []
    for index in range(count):
        focal = float(rng.uniform(.75, 1.25))
        sx, sy = rng.uniform(-.06, .06, size=2)
        convergence = rng.uniform(.8, 1.2)
        phase = rng.uniform(0., 2*np.pi, size=3)
        texture = .09*np.sin(11*x + 7*y + phase[0]) + .05*np.cos(8*y + phase[1])
        noise = .025
        if family == 'texture_shift':
            texture = .13*np.sin(29*x + phase[0])*np.cos(23*y + phase[1]) + .05*np.sin(18*(x+y))
            noise = .045
        if study == 'E020':
            left = ((x + .47 + sx) / .32)**2 + ((y - sy) / .50)**2 < 1
            right = (abs(x - .45 + sx) < .27) & (abs(y + sy) < .43)
            near = 1.2*convergence*(1+.16*x/focal)
            far = 3.4*convergence*(1-.11*y/focal)
            background = 5.4*convergence*(1+.055*y/focal)
            worlds = np.stack((np.where(left, near, np.where(right, far, background)),
                               np.where(left, far, np.where(right, near, background))))
            probability = .5 if family == 'uninformative' else (.2 if index % 2 else .8)
            image = np.stack((.29 + .44*left + texture, .26 + .46*right + .8*texture,
                              .18 + .62*probability + .04*(convergence-1.) + texture))
            diagnostic = left | right
            probes = np.array([np.flatnonzero(region)[len(np.flatnonzero(region)) // 2] for region in (left, right)])
        else:
            # Constant-colour occluders leave little local texture for identifying thin silhouette edges.
            narrow = family == 'thin'
            half_width = (rng.integers(1, 4)/WIDTH if narrow else rng.uniform(.065, .20))
            left = (abs(x + .38 + sx) < half_width) & (abs(y - sy) < .77)
            right = (abs(x - .43 + sx) < half_width) & (abs(y + sy) < .73)
            bottom = y > .20 + sy
            span = 1.85 if family == 'wide' else 1.
            background = np.where(bottom, 3.6*convergence/(1 + .37*y), 6.*convergence*(1+.08*x))
            depth = np.where(left, .86*convergence*(1+.1*y), np.where(right, 2.*convergence, background))
            worlds = (depth * span)[None]
            probability = 1.
            inverse = 1. / worlds[0]
            image = np.stack((.20 + .51*inverse + texture, .34 + .19*(left | right) + texture,
                              .22 + .48*bottom + .08*(convergence-1) + texture))
            diagnostic = left | right
            probes = np.zeros(2, dtype=np.int64)
        image = np.clip(image + rng.normal(0., noise, size=image.shape), 0., 1.)
        available = np.flatnonzero(mask_for(rng, index))
        rays = rng.choice(available, size=RAYS, replace=False)
        camera = np.array([[focal/2., 0, .5], [0, focal*WIDTH/(2*HEIGHT), .5], [0, 0, 1.]], dtype=np.float32)
        descriptions.append((image.astype(np.float32), worlds.astype(np.float32), probability,
                             rays, camera, diagnostic, probes))
    return descriptions


def batch_tensors(data):
    rgb, worlds, weights, rays, *_ = zip(*data)
    return (torch.tensor(np.stack(rgb)), torch.tensor(np.stack(worlds)).log(),
            torch.tensor(weights, dtype=torch.float32), torch.tensor(np.stack(rays)))


def selected(values, indices):
    if values.ndim == 4:
        return values.flatten(-2).gather(-1, indices[:, None].expand(-1, values.shape[1], -1))
    return values.flatten(-2).gather(-1, indices)


def objective(raw, target, indices, study, arm):
    point, distributions, logits = readout(raw, study, arm)
    target = selected(target, indices)
    if arm == 'ordinary':
        return F.smooth_l1_loss(selected(point, indices), target, beta=.10)
    if study == 'E020':
        return mixture_nll(selected(distributions, indices), logits, target, arm == 'scene_mixture').mean()
    step = (LOG_MAX - LOG_MIN) / BINS
    truth_bin = ((target - LOG_MIN) / step).long().clamp(0, BINS-1)
    log_probs = selected(distributions, indices)
    return -log_probs.gather(1, truth_bin[:, None]).mean()


def train(study, arm, seed, dataset, plan, device, started, deadline, initial_swap):
    torch.manual_seed(seed)
    channels = 3 if study == 'E020' else BINS-1
    model = DepthDecoder(channels)
    init = weights_hash(model)
    count = sum(p.numel() for p in model.parameters())
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    random = torch.Generator().manual_seed(seed + 701)
    scratch = SCRATCH / study
    scratch.mkdir(parents=True, exist_ok=True)
    path = scratch / f'{arm}_{seed}.pt'
    step, trace = 0, []
    if path.exists():
        state = torch.load(path, map_location='cpu', weights_only=True)
        if state['plan'] != plan or state['init'] != init:
            raise ValueError('Refusing to reuse a checkpoint from a different study plan')
        model.load_state_dict(state['weights'])
        optimizer.load_state_dict(state['optimizer'])
        random.set_state(state['sampler'])
        step, trace = state['step'], state['trace']
    images, targets, weights, rays = dataset
    budget = plan['steps']

    def preserve():
        checkpoint(path, plan=plan, init=init, step=step, trace=trace, sampler=random.get_state(),
                   weights=model.state_dict(), optimizer=optimizer.state_dict())

    while step < budget:
        if time.monotonic() > deadline:
            preserve()
            raise TimeoutError('Depth architecture experiment reached its fixed numerical limit')
        if step % 32 == 0:
            swap, free = mac_memory()
            if free < 25 or swap - initial_swap > 512:
                preserve()
                raise RuntimeError(f'Memory limit: free {free}%, additional swap {swap-initial_swap} MiB')
        ids = torch.randint(len(images), (BATCH,), generator=random)
        choice = torch.rand(BATCH, generator=random) >= weights[ids]
        target = targets[ids, choice.long()].to(device)
        loss = objective(model(images[ids].to(device)), target, rays[ids].to(device), study, arm)
        if not torch.isfinite(loss):
            preserve()
            raise ArithmeticError(f'Nonfinite {arm} objective')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        step += 1
        trace.append(float(loss.detach()))
        if step % (budget // 2) == 0:
            preserve()
            print(f'{study} {arm} seed={seed} step={step}: loss={trace[-1]:.5f} elapsed={time.monotonic()-started:.1f}s',
                  flush=True)
    return model.eval(), dict(arm=arm, seed=seed, params=count, init=init, path=str(path), sha256=sha256_file(path))


def log_cdf_laplace(value, location):
    offset = (value - location) / NOISE
    tail = .5 * np.exp(-np.abs(offset))
    return np.where(offset <= 0, tail, 1.-tail)


def mixture_intervals(centres, weights):
    low = np.min(centres, axis=0) - 1.5
    high = np.max(centres, axis=0) + 1.5
    quantiles = []
    for probability in (.05, .95):
        lower, upper = low.copy(), high.copy()
        for _ in range(19):
            point = (lower + upper) * .5
            cdf = (weights[:, None, None] * log_cdf_laplace(point, centres)).sum(axis=0)
            lower = np.where(cdf < probability, point, lower)
            upper = np.where(cdf >= probability, point, upper)
        quantiles.append((lower + upper) * .5)
    return quantiles


def mixture_scores(centres, weight, worlds, rays, probes, arm):
    probabilities = weight.softmax(0).numpy()
    hypotheses = centres.numpy()
    true_log = np.log(worlds)
    target = torch.from_numpy(true_log.reshape(2, -1)[:, rays])
    if arm == 'ordinary':
        hypotheses = np.sum(probabilities[:, None, None] * hypotheses, axis=0, keepdims=True)
        probabilities = np.ones(1, dtype=np.float32)
        centres = torch.from_numpy(hypotheses)
        weight = torch.zeros(1)
    like = mixture_nll(centres.flatten(1)[:, rays].expand(2, -1, -1), weight.expand(2, -1), target,
                       joint=(arm == 'scene_mixture')).numpy()
    two_rays = hypotheses.reshape(len(probabilities), -1)[:, probes]
    midpoint = true_log.reshape(2, -1)[:, probes].mean(axis=0)
    near = log_cdf_laplace(midpoint, two_rays)
    far = 1. - near
    joint = arm == 'scene_mixture'
    if joint:
        bad = probabilities @ (np.prod(near, axis=1) + np.prod(far, axis=1))
        mean = probabilities @ two_rays
        covariance = probabilities @ ((two_rays[:, 0]-mean[0])*(two_rays[:, 1]-mean[1]))
    else:
        bad = np.prod(probabilities @ near) + np.prod(probabilities @ far)
        covariance = 0.
    low, high = mixture_intervals(hypotheses, probabilities)
    return dict(mode=hypotheses[int(probabilities.argmax())], low=low, high=high, nll=like,
                incoherent_mass=float(bad), object_log_cov=float(covariance))


def localized_f1(prediction, truth, region):
    valid = np.ones_like(region)
    band = within(region, 2)
    estimate = band & (masked_jumps(prediction, valid) > .1)
    target = band & (masked_jumps(truth, valid) > .1)
    precision = float(within(target, 1)[estimate].mean()) if estimate.any() else 0.
    recall = float(within(estimate, 1)[target].mean()) if target.any() else 0.
    return 2 * precision * recall / max(precision + recall, 1e-9)


@torch.inference_mode()
def evaluate(study, arm, model, panel, seed, family, device):
    result = []
    for scene, (image, worlds, probability, rays, camera, diagnostic, probes) in enumerate(panel):
        raw = model(torch.from_numpy(image)[None].to(device)).cpu()
        point, predictions, logits = readout(raw, study, arm)
        point_depth = point[0].exp().numpy()
        entropy, saturation = None, None
        if study == 'E020':
            details = mixture_scores(predictions[0], logits[0], worlds, rays, probes, arm)
            mode = details.pop('mode')
            low, high, nll = (details.pop(key) for key in ('low', 'high', 'nll'))
        else:
            details, nll = {}, None
            if predictions is None:
                mode = point[0].numpy()
                low, high = mode - NOISE*math.log(10), mode + NOISE*math.log(10)
            else:
                probs = predictions[0].exp().numpy()
                centres = bin_centres('cpu').numpy()
                mode = centres[probs.argmax(axis=0)]
                entropy = float(np.median(-(probs * predictions[0].numpy()).sum(axis=0)))
                cumulative = probs.cumsum(axis=0)
                edges = np.linspace(LOG_MIN, LOG_MAX, BINS + 1)
                low = edges[(cumulative < .05).sum(axis=0)]
                high = edges[1+(cumulative < .95).sum(axis=0)]
                labels = np.log(worlds[0])
                saturation = float(((labels < LOG_MIN) | (labels > LOG_MAX)).mean())
        for world_index, gt in enumerate(worlds):
            truth_log = np.log(gt)
            direct = score(point_depth, gt, camera)
            categorical = score(np.exp(mode), gt, camera)
            posterior_mass = float(probability if world_index == 0 else 1.-probability)
            apparent = np.count_nonzero(diagnostic)
            record = dict(arm=arm, seed=seed, family=family, scene=scene, world=world_index,
                          probability=posterior_mass, regime='synthetic_U', **direct, **details,
                          mode_abs_rel=categorical['abs_rel'], mode_edge_f1=categorical['edge_f1'],
                          mode_normal_mae_deg=categorical['normal_mae_deg'],
                          interval_coverage=float(((truth_log >= low) & (truth_log <= high)).mean()),
                          interval_log_width=float((high-low).mean()), ray_entropy=entropy, bin_saturation=saturation,
                          diagnostic_pixels=apparent,
                          diagnostic_abs_rel=float(np.abs(point_depth[diagnostic] / gt[diagnostic] - 1).mean())
                          if apparent else None,
                          diagnostic_edge_f1=localized_f1(point_depth, gt, diagnostic) if apparent else None,
                          nll_per_ray=float(nll[world_index]) if nll is not None else None)
            result.append(record)
    return result


def aggregate(rows, study):
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        groups[row['arm'], row['family']][row['seed'], row['scene']].append(row)
    metrics = ('abs_rel', 'aligned_abs_rel', 'rmse_m', 'edge_precision', 'edge_recall', 'edge_f1',
               'normal_mae_deg', 'wide_error', 'mode_abs_rel', 'mode_edge_f1', 'mode_normal_mae_deg',
               'interval_coverage', 'interval_log_width', 'ray_entropy', 'bin_saturation', 'diagnostic_abs_rel',
               'diagnostic_edge_f1',
               'nll_per_ray', 'incoherent_mass', 'object_log_cov')
    endpoints = {}
    summary, intervals = [], []
    for (arm, family), groups_by_seed in groups.items():
        data = {}
        for name in metrics:
            vectors = [sum(r[name] * r['probability'] for r in groups_by_seed[seed, scene])
                       for seed in SEEDS for scene in range(24)
                       if all(r.get(name) is not None for r in groups_by_seed[seed, scene])]
            if len(vectors) == len(SEEDS) * 24:
                data[name] = np.reshape(vectors, (len(SEEDS), 24))
        endpoints[arm, family] = data
        summary.append(dict(arm=arm, family=family, scene_groups=24, seeds=len(SEEDS),
                            **{name: float(v.mean()) for name, v in data.items()}))
    candidate = 'scene_mixture' if study == 'E020' else 'tree_hierarchical'
    rng = np.random.default_rng(71117)
    seeds = rng.integers(len(SEEDS), size=(4000, len(SEEDS), 1))
    views = rng.integers(24, size=(4000, 1, 24))
    for (arm, family), baseline in endpoints.items():
        if arm == candidate:
            continue
        values = endpoints[candidate, family]
        for metric in values.keys() & baseline.keys():
            difference = values[metric] - baseline[metric]
            low, high = np.quantile(difference[seeds, views].mean(axis=(1, 2)), [.025, .975])
            intervals.append(dict(arm=candidate, reference=arm, family=family, metric=metric,
                                  delta=difference.mean(), low=low, high=high))
    return summary, intervals


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', choices=tuple(STUDIES), required=True)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--wait-turn', action='store_true')
    args = parser.parse_args(argv[1:])
    out = HERE / 'experiments' / args.study
    if (out / 'done.json').exists():
        raise FileExistsError(f'{args.study} is already complete')
    if args.wait_turn:
        print(f'{args.study}: queued on the shared numerical slot, no model is loaded', flush=True)
    with numerical_slot(wait=args.wait_turn):
        start = time.monotonic()
        cv2.setNumThreads(1)
        torch.set_num_threads(1)
        compat.install()
        device = select_device('mps')
        swap, free = mac_memory()
        if device.type != 'mps' or free < 25:
            raise RuntimeError(f'Expected MPS and 25% free memory: {device}, {free}% available')
        arms, steps, train_seed, families = STUDIES[args.study]
        panel_seeds = dict(zip(families, (38321, 71843, 19531)))
        plan = dict(study=args.study, source_sha256=sha256_file(args.snapshot), code_identity=code_identity(),
                    protocol_sha256=sha256_file(out / 'protocol.md'), torch=str(torch.__version__),
                    seeds=list(SEEDS), train_seed=train_seed, train_count=96, panels=panel_seeds,
                    steps=steps, batch=BATCH, device=str(device), precision='float32')
        plan_path = out / 'plan.json'
        if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
            raise ValueError('Existing study plan differs')
        save(plan_path, plan)
        dataset = batch_tensors(render(args.study, train_seed, 'train', plan['train_count']))
        panels = {family: render(args.study, seed, family, 24) for family, seed in panel_seeds.items()}
        rows, runs = [], []
        for arm in arms:
            for seed in SEEDS:
                model, record = train(args.study, arm, seed, dataset, plan, device, start, start+600, swap)
                run_rows = [r for family, cases in panels.items()
                            for r in evaluate(args.study, arm, model, cases, seed, family, device)]
                save(out / f'{arm}_{seed}.json', dict(record, rows=run_rows))
                rows.extend(run_rows)
                runs.append(record)
                del model
        if len({r['params'] for r in runs}) != 1 or any(
                len({r['init'] for r in runs if r['seed'] == seed}) != 1 for seed in SEEDS):
            raise ValueError('Control and candidate implementations differ at initialization')
        summary, comparisons = aggregate(rows, args.study)
        for name, data in (('per_world', rows), ('summary', summary), ('paired_changes', comparisons)):
            write_csv(out / f'{name}.csv', data)
        save(out / 'done.json', dict(plan, status='complete', runs=runs, rows=len(rows),
                                     wall_seconds=time.monotonic()-start, **memory_report(device)))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
