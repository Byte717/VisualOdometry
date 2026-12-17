"""Frozen selection, fresh benchmark measurements, and verified standalone packaging."""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from ..v4.common import sha256_file, write_json, write_text
from ..v4.integrity import export_is_verified
from .config import CONTROLLED_TOKENS, NATIVE_TOKENS, STUDENTS, digest
from .followup_data import internal_sets
from .paper import _table
from .recovery_inputs import read
from .statistics import paired


def load(paths, entry, device):
    import torch
    from .followup_training import ADAPTATION, build, restore_adaptation
    from .worker import load_entry

    if entry['kind'] != 'guarded':
        return load_entry(paths, entry, device, 'common')
    checkpoint = Path(entry['checkpoint'])
    if sha256_file(checkpoint) != entry['sha256']:
        raise ValueError('selected follow-up weights have changed')
    est, spec, _ = build(paths, entry['capacity'], entry['method'], device)
    item = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if item['spec'] != spec:
        raise ValueError('follow-up checkpoint head configuration changed')
    restore_adaptation(est.model, entry['method'], item)
    if entry['method'] in ADAPTATION and ADAPTATION[entry['method']]['lora']:
        from .decomposition import merge_lora
        merge_lora(est.model)
    return est


def export_selected(paths, out, entry, est, frozen, rgb, camera, device, deadline):
    import numpy as np
    import torch
    from . import models

    destination = out / 'exports' / entry['id']
    if destination.is_dir() and export_is_verified(destination):
        prior = read(destination / 'PROVENANCE.json')
        if prior['selection'] != frozen['digest'] or prior['entry'] != entry:
            raise ValueError('existing export differs from frozen follow-up selection')
        return str(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.verify-', dir=destination.parent))
    code = Path(__file__).resolve().parent
    for source, name in ((code / 'standalone.py', 'inference.py'), (code / 'decomposition.py', 'decomposition.py'),
                         (code.parent / 'v4/estimators.py', 'estimators.py'), (code.parent / 'v4/gpsd.py', 'gpsd_model.py')):
        shutil.copyfile(source, stage / name)
    pretrained = entry['kind'] == 'pretrained'
    capacity = next(cap for cap, model in STUDENTS.items() if model == entry['model']) if pretrained else entry['capacity']
    base = models.verified_checkpoint(paths, STUDENTS[capacity])
    cfg = {'kind': 'moge' if pretrained else 'gpsd', 'name': entry['id'], 'weights': 'model.pt',
           'tokens': {'common': CONTROLLED_TOKENS, 'native': NATIVE_TOKENS[capacity]}}
    if pretrained:
        shutil.copyfile(base, stage / 'model.pt')
    else:
        original = torch.load(base, map_location='cpu', weights_only=True, mmap=True)
        item = torch.load(entry['checkpoint'], map_location='cpu', weights_only=True)
        cfg.update(spec=item['spec'], arm='C' if entry['method'] in ('scalar', 'scale') else 'G')
        torch.save({'model': est.model.state_dict(), 'moge_model_config': original['model_config']}, stage / 'model.pt')
        del original, item
    write_json(stage / 'config.json', cfg)
    write_json(stage / 'units.json', {'depth': 'planar metric z', 'unit': 'meters', 'invalid': 0})
    write_json(stage / 'camera.json', {'known': ['fx', 'fy', 'cx', 'cy'], 'unknown': 'estimated focal'})
    write_json(stage / 'PROVENANCE.json', {'entry': entry, 'selection': frozen['digest'], 'base_sha256': models.SPECS[STUDENTS[capacity]].sha256})
    write_text(stage / 'README.txt', 'Run python inference.py INPUT.jpg --output depth.npy --mask valid.npy.\n'
               'Use the existing Lambda inference environment with the pinned MoGe runtime.\n')
    parity = []
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        temp = Path(tmp)
        np.save(temp / 'rgb.npy', rgb)
        for K in (None, camera):
            if K is None and parity:
                break
            pred = est.predict(rgb, K)
            expected, support = pred.depth.cpu().numpy(), pred.valid.cpu().numpy()
            cmd = [str(paths.python), '-I', '-B', str(stage / 'inference.py'), str(temp / 'rgb.npy'),
                   '--resolution', 'common', '--device', str(device), '--output', str(temp / 'depth.npy'),
                   '--mask', str(temp / 'valid.npy')]
            if K:
                cmd += ['--intrinsics', *map(str, K)]
            subprocess.run(cmd, timeout=min(600., max(1., deadline - time.time())), check=True)
            observed = np.load(temp / 'depth.npy', allow_pickle=False)
            valid = np.load(temp / 'valid.npy', allow_pickle=False)
            if (observed.dtype != np.float32 or valid.dtype != np.bool_ or not support.any()
                    or not np.array_equal(valid, support) or not np.allclose(observed, expected, atol=.001, rtol=.002)):
                raise RuntimeError('follow-up standalone verification differs from the selected estimator')
            parity.append({'camera': 'known' if K else 'unknown', 'scored_pixels': int(support.sum()),
                           'maximum_absolute_difference_m': float(np.abs(observed - expected).max())})
    write_json(stage / 'verification.json', {'passed': True, 'checks': parity, 'clean_process': True})
    write_json(stage / 'artifact_manifest.json', {'files': {f.name: sha256_file(f) for f in stage.iterdir()}})
    if not export_is_verified(stage):
        raise RuntimeError('follow-up standalone manifest did not verify')
    stage.rename(destination)
    return str(destination)


def development_profiles(paths, out, source_data, plan, device, gpu, deadline):
    import torch
    from . import benchmark

    chosen = read(out / 'provisional_selection.json')['selection']
    ds, _ = next((ds, receipt) for ds, receipt in internal_sets(source_data, plan, 'confirmation') if ds.name == 'nyu')
    rgb, _, _ = benchmark.sample(ds)
    profiles = {}
    for name, value in chosen['eligible'].items():
        if value is None or time.time() >= deadline:
            continue
        try:
            estimator = load(paths, chosen['roster'][name], device)
            profiles[name] = benchmark.profile(estimator, rgb, None, 'common', device, flops=False)
        except Exception as error:
            profiles[name] = {'status': 'failed', 'reason': f'{type(error).__name__}: {error}'}
        finally:
            estimator = None
            torch.cuda.empty_cache()
    write_json(out / 'development_profiles.json', {'models': profiles, 'gpu': gpu})
    return 0


def evaluate_final(paths, out, source_data, plan, name, device, gpu, deadline):
    from . import adapters, benchmark, data
    from .worker import _preflight_images

    frozen = read(out / 'selection.json')
    if digest(frozen['selection']) != frozen['digest']:
        raise ValueError('follow-up selection is not frozen')
    entry = frozen['selection']['roster'][name]
    est = load(paths, entry, device)
    if entry['kind'] in ('frontier', 'pretrained'):
        checks = adapters.verify_parity(est, _preflight_images(paths, source_data))
        write_json(out / 'parity' / f'{name}.json', {'entry': entry, 'checks': checks})
    sample, _ = next((ds, identity) for ds, identity in internal_sets(source_data, plan, 'confirmation') if ds.name == 'nyu')
    rgb, _, camera = benchmark.sample(sample)
    adapters.set_resolution(est, 'common')
    stop = lambda: time.time() >= deadline
    prof = {}
    for mode in ('unknown', 'known'):
        prof[mode] = benchmark.profile(est, rgb, camera if mode == 'known' else None, 'common', device, flops=False)
    write_json(out / 'profiles' / f'{name}.json', {'profiles': prof, 'gpu': gpu, 'selection': frozen['digest']})
    if name in (frozen['selection']['accuracy'], frozen['selection'].get('efficiency'),
                frozen['selection'].get('pretrained_weight_adaptation')):
        try:
            export_selected(paths, out, entry, est, frozen, rgb, camera, device, deadline)
        except Exception as error:
            write_json(out / 'failures' / f'export-{name}.json', {'reason': f'{type(error).__name__}: {error}'})
            print(f'{name}: standalone verification failed: {error}', flush=True)
    for mode in ('unknown', 'known'):
        for domain, item in plan['final'].items():
            if stop():
                raise InterruptedError('reserved evaluation ceiling reached')
            path = out / 'final' / name / mode / (domain + '.json')
            prior = read(path, {})
            if prior.get('selection') == frozen['digest'] and prior['cell']['status'] in ('ok', 'not_applicable'):
                continue
            file = item['archive']
            if data._signature(Path(file['path'])) != file['stat']:
                raise ValueError('fresh archive no longer matches the frozen asset')
            dataset = data.ArchiveSet(item['record'], item)
            print(name, mode, domain, flush=True)
            qualitative = out / 'qualitative' / name if mode == 'unknown' and (
                name in (frozen['selection']['accuracy'], frozen['selection'].get('efficiency'))
                or entry['kind'] == 'pretrained') else None
            result = benchmark.evaluate(est, dataset, 'common', mode, device, stopper=stop, recovery=True,
                                        samples_dir=qualitative,
                                        rgb_hashes=dict(zip(dataset.rows, item['record']['rgb_sha256'])))
            write_json(path, {'selection': frozen['digest'], 'entry': entry, 'cell': result, 'gpu': gpu})
    return 0


def _paper_package(out, selected, data, profiles):
    target = out / 'paper_artifacts'
    if target.is_dir():
        return
    stage = Path(tempfile.mkdtemp(prefix='.paper-', dir=out))
    for name in ('REPORT.md', 'summary.json', 'protocol.json', 'selection.json', 'accuracy.csv',
                 'paired.csv', 'comparisons.json', 'training.csv', 'timeline.json', 'admitted.json', 'window_shortlist.json'):
        path = out / name
        if path.is_file():
            os.link(path, stage / name)
    for name in ('final', 'exports', 'parity', 'failures', 'qualitative'):
        if (out / name).is_dir():
            shutil.copytree(out / name, stage / name, copy_function=os.link)
    curves = []
    for name in ('pilots', 'sustained'):
        for file in sorted((out / name).glob('*/training.jsonl')):
            for line in file.read_text().splitlines():
                try:
                    curves.append({'candidate': file.parent.name, **json.loads(line)})
                except ValueError:
                    continue
    _table(stage / 'training_curves.csv', curves)
    failures = [{'name': name, 'mode': mode, 'domain': domain, **item}
                for (name, mode), rows in data.items() for domain, row in rows.items()
                for item in row.get('coverage', {}).get('failures', [])]
    _table(stage / 'image_failures.csv', failures)
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import numpy as np

        winner = selected['accuracy']
        fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
        for name, receipt in profiles.items():
            latency = receipt.get('profiles', {}).get('unknown', {}).get('latency_ms_median')
            cells = list(data[name, 'unknown'].values())
            if latency and cells and all(r.get('status') == 'ok' and r['abs_rel'] > 0 for r in cells):
                accuracy = math.exp(sum(math.log(r['abs_rel']) for r in cells) / len(cells))
                ax.scatter(latency, accuracy)
                ax.annotate(name, (latency, accuracy), fontsize=7)
        ax.set(xlabel='Batch-one inference (ms, RTX 3090)', ylabel='Reserved AbsRel', xscale='log')
        fig.savefig(stage / 'accuracy_vs_compute.png', dpi=160)
        plt.close(fig)
        for domain, row in data[winner, 'unknown'].items():
            example_ids = set(row.get('qualitative_ids', []))
            scored = [r for r in row.get('per_image', []) if r['id'] in example_ids]
            if not scored:
                continue
            samples = [min(scored, key=lambda r: r['abs_rel']), max(scored, key=lambda r: r['abs_rel'])]
            fig, axes = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
            for ax, sample in zip(axes, samples):
                with np.load(out / 'qualitative' / winner / f'{domain}-{sample["id"]}.npz', allow_pickle=False) as img:
                    shown = ax.imshow(np.where(img['valid'], img['depth'], np.nan), cmap='viridis')
                ax.set_title(f'Image {sample["id"]}, AbsRel {sample["abs_rel"]:.3f}')
                ax.axis('off')
                fig.colorbar(shown, ax=ax, label='Meters')
            fig.savefig(stage / f'{domain}_examples.png', dpi=160)
            plt.close(fig)
    except Exception as error:
        write_text(stage / 'figure_failure.txt', f'{type(error).__name__}: {error}\n')
    stage.rename(target)


def summarize(out, protocol, saved, began, training_started, final_started):
    selected = saved['selection']
    domains = tuple(protocol['plan']['final'])
    data = {}
    rows = []
    for name in selected['roster']:
        for mode in ('unknown', 'known'):
            data[name, mode] = {}
            for d in domains:
                result = read(out / 'final' / name / mode / f'{d}.json', {}).get('cell', {})
                data[name, mode][d] = result
                row = {'name': name, 'mode': mode, 'domain': d, 'status': result.get('status', 'missing'),
                       'eligible_on_development': name in selected['eligible'],
                       'expected': result.get('coverage', {}).get('expected'), 'scored': result.get('images'),
                       'failed_ids': result.get('coverage', {}).get('missing_ids'),
                       'calibration_excluded': len(result.get('missing_camera_ids', []))}
                if result.get('status') == 'ok':
                    row.update({k: result.get(k) for k in ('abs_rel', 'aligned_abs_rel', 'rmse', 'mae', 'd1', 'd2', 'd3',
                                                           'sq_rel', 'log_rmse', 'edge_abs_rel', 'normal_err_deg')})
                rows.append(row)
    _table(out / 'accuracy.csv', rows)
    winner = selected['accuracy']
    efficiency = selected.get('efficiency')
    adapted = selected.get('pretrained_weight_adaptation')
    profiles = {name: read(out / 'profiles' / f'{name}.json', {}) for name in selected['roster']}
    comparisons = []
    pairs = [(a, b, 'frozen selection vs comparator') for a in dict.fromkeys((winner, efficiency, adapted)) if a
             for b in selected['roster'] if a != b]
    for capacity in STUDENTS:
        for left, right in (('scale_local', 'scale'), ('scale', 'scalar')):
            a, b = (f'{capacity}.{method}.s0' for method in (left, right))
            if a in selected['roster'] and b in selected['roster']:
                first, second = (selected['roster'][n] for n in (a, b))
                label = 'matched ablation' if first['step'] == second['step'] else 'retrospective unequal exposure'
                pairs.append((a, b, label))
    for candidate, name, scope in pairs:
        for mode in ('unknown', 'known'):
            p, q = (profiles[n].get('profiles', {}).get(mode, {}) for n in (candidate, name))
            physical = p.get('gpu_uuid') and p['gpu_uuid'] == q.get('gpu_uuid')
            speedup = q['latency_ms_median'] / p['latency_ms_median'] if physical and p.get('status') == q.get('status') == 'ok' else None
            for metric in ('abs_rel', 'aligned_abs_rel'):
                comparisons.append({'candidate': candidate, 'reference': name, 'scope': scope, 'mode': mode, 'metric': metric,
                                    'same_physical_gpu': bool(physical), 'profile_speedup': speedup,
                                    **paired(data[candidate, mode], data[name, mode], domains, metric=metric)})
    _table(out / 'paired.csv', comparisons)
    write_json(out / 'comparisons.json', {'intervals': comparisons, 'profiles': profiles})
    accounting = [read(p) for p in sorted((out / 'accounting').glob('*.json'))]
    train = [read(p) for subdirectory in ('pilots', 'sustained') for p in sorted((out / subdirectory).glob('*/result.json'))]
    _table(out / 'training.csv', train)
    end = time.time()
    summary = {'prep_wall_hours': (training_started - began) / 3600,
               'training_wall_hours': (final_started - training_started) / 3600, 'final_wall_hours': (end - final_started) / 3600,
               'total_wall_hours': (end - began) / 3600, 'training_worker_gpu_hours': sum(r['gpu_seconds']
                 for r in accounting if r['kind'] != 'final') / 3600,
               'total_worker_gpu_hours': sum(r['gpu_seconds'] for r in accounting) / 3600,
               'optimizer_steps': sum(r['new_optimizer_steps'] for r in train), 'training_draws': sum(r['images_processed'] for r in train),
               'incomplete': [r for r in rows if r['status'] in ('missing', 'incomplete')], 'selection': selected,
               'export_verified': export_is_verified(out / 'exports' / winner),
               'efficiency_export_verified': export_is_verified(out / 'exports' / efficiency) if efficiency else None,
               'adapted_export_verified': export_is_verified(out / 'exports' / adapted) if adapted else None,
               'workers': accounting}
    write_json(out / 'summary.json', summary)
    text = ['# V5 follow-up', '', f'Development-selected export **{winner}**.',
            f'Development-selected efficiency export **{efficiency or "unavailable"}**.',
            '', f'{summary["total_wall_hours"]:.2f} elapsed hours and {summary["total_worker_gpu_hours"]:.2f} worker GPU-hours.',
            '', 'The reserved HAMMER and DDAD measurements use the frozen selection. Pretraining overlap remains unknown.',
            '', 'See accuracy.csv, paired.csv, training.csv, summary.json, and verified standalone exports.']
    write_text(out / 'REPORT.md', '\n'.join(text) + '\n')
    _paper_package(out, selected, data, profiles)
    return int(bool(summary['incomplete'] or not summary['export_verified'] or summary['efficiency_export_verified'] is False))
