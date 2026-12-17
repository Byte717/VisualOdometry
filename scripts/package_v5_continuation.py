"""Build a checksummed, data-free portable copy of a finalized V5 follow-up."""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict
from importlib import metadata
from pathlib import Path
from urllib.parse import urlsplit

from depthModelMax.v4.common import sha256_file, write_json, write_text
from depthModelMax.v4.integrity import export_is_verified
from depthModelMax.v5.config import STUDENTS, Paths, code_identity, digest
from depthModelMax.v5.models import SPECS, verified_checkpoint
from depthModelMax.v5.recovery_inputs import read


def relocate_text(text, replacements):
    for old, new in replacements:
        text = text.replace(old, new)
    text = re.sub(r'(https?://)[^/\s@"<>]+@', r'\1', text)
    text = re.sub(r'([?&](?:token|access_token|signature|x-amz-signature)=)[^&#\s"<>]+', r'\1<redacted>',
                  text, flags=re.IGNORECASE)
    return re.sub(r'(?<![\w:/])/(?:home|Users|mnt|tmp|var/tmp)/[^\s"\],;]+', '<external-path>', text)


def safe_json(value, replacements):
    return json.loads(relocate_text(json.dumps(value), replacements))


def runtime_inventory(destination, core=False):
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    roots = ('moge', 'utils3d-moge', 'torch', 'torchvision', 'opencv-python-headless', 'h5py',
             'numpy', 'scipy', 'matplotlib', 'timm', 'einops', 'pillow', 'safetensors', 'huggingface-hub', 'tqdm')
    installed = {canonicalize_name(d.metadata['Name']): d for d in metadata.distributions() if d.metadata['Name']}
    selected = set(installed)
    missing = set()
    if core:
        selected = set()
        queue = list(roots)
        while queue:
            name = canonicalize_name(queue.pop())
            if name in selected or name in missing:
                continue
            if name not in installed:
                missing.add(name)
                continue
            selected.add(name)
            if name in ('torch', 'torchvision'):
                continue
            requirements = [Requirement(value) for value in installed[name].requires or []]
            queue.extend(requirement.name for requirement in requirements
                         if requirement.marker is None or requirement.marker.evaluate({'extra': ''}))
    pins = []
    for key in selected:
        if core and key in ('torch', 'torchvision', 'opencv-python'):
            continue
        dist = installed[key]
        name = dist.metadata['Name']
        if not name or not re.fullmatch(r'[A-Za-z0-9_.-]+', name):
            continue
        direct = json.loads(dist.read_text('direct_url.json') or '{}')
        if direct:
            url = urlsplit(direct['url'])
            commit = direct.get('vcs_info', {}).get('commit_id', '')
            if (url.scheme == 'https' and url.hostname == 'github.com'
                    and re.fullmatch(r'/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', url.path)
                    and re.fullmatch(r'[0-9a-f]{40}', commit)):
                pins.append(f'{name} @ git+https://github.com{url.path}@{commit}')
            else:
                pins.append(f'# {name}=={dist.version} was installed from a local or nonportable source')
        else:
            pins.append(f'{name}=={dist.version}')
    notes = [f'# Declared but not installed in the original base environment. {name}' for name in sorted(missing)]
    write_text(destination, '\n'.join([*notes, *sorted(set(pins), key=str.casefold)]) + '\n')


def copy_checkpoint(source, target):
    import torch

    source = source.resolve()
    sha = source.with_suffix(source.suffix + '.sha256').read_text().strip()
    if sha256_file(source) != sha:
        raise ValueError(f'checkpoint digest mismatch for {source.name}')
    # A new copy protects the campaign artifacts if the package is later edited.
    shutil.copyfile(source, target)
    if sha256_file(target) != sha:
        raise IOError(f'checkpoint copy digest mismatch for {target.name}')
    write_text(target.with_suffix(target.suffix + '.sha256'), sha + '\n')
    payload = torch.load(target, map_location='cpu', weights_only=True, mmap=True)
    return {'sha256': sha, 'step': payload['step'], 'keys': sorted(payload),
            'optimizer_groups': len(payload['optimizer']['param_groups']),
            'optimizer_state_entries': len(payload['optimizer']['state'])}


def copy_export(source, target, replacements):
    if not export_is_verified(source):
        raise ValueError(f'cannot package an unverified export {source.name}')
    target.mkdir(parents=True)
    for name in read(source / 'artifact_manifest.json')['files']:
        old = source / name
        if name == 'README.txt':
            write_text(target / name, 'See the portable package README.md for setup and inference.\n')
        elif old.suffix == '.json':
            write_json(target / name, safe_json(read(old), replacements))
        else:
            shutil.copyfile(old, target / name)
    write_json(target / 'artifact_manifest.json', {'files': {p.name: sha256_file(p) for p in sorted(target.iterdir())}})
    if not export_is_verified(target):
        raise ValueError(f'relocated export manifest failed verification for {source.name}')


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, nargs='?')
    parser.add_argument('output', type=Path, nargs='?')
    parser.add_argument('--drained-candidate', action='append', default=[])
    parser.add_argument('--runtime-inventory', type=Path)
    args = parser.parse_args(argv[1:argc])
    if args.runtime_inventory:
        runtime_inventory(args.runtime_inventory)
        return 0
    if args.run is None or args.output is None:
        parser.error('run and package output are required')
    paths = Paths()
    run, output = args.run.resolve(), args.output.resolve()
    if output.exists() or run.is_relative_to(output) or paths.state.is_relative_to(output) or output.is_relative_to(paths.state):
        parser.error('choose an unused package directory outside the original campaign')
    protocol = read(run / 'protocol.json')
    frozen = read(run / 'selection.json')
    summary = read(run / 'summary.json')
    if (digest(protocol['plan']) != protocol['digest'] or code_identity() != protocol['plan']['code']
            or digest(frozen['selection']) != frozen['digest'] or not summary):
        raise ValueError('final benchmark evidence or evaluator identity is missing')
    plan, selection = protocol['plan'], frozen['selection']
    old = Path(plan['window']['run'])
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.v5-portable-', dir=output.parent))
    deployment = Path.cwd().resolve()
    replacements = sorted([(str(root), tag) for root, tag in (
        (run, '${RUN}'), (old, '${CALIBRATION_RUN}'), (paths.data, '${DATA_CACHE}'),
        (paths.runs, '${EXPERIMENTS}'), (deployment, '${SOURCE}'), (paths.home, '${RUNTIME}'),
        (Path.home(), '${USER_HOME}'))], key=lambda pair: -len(pair[0]))
    state = read(paths.frozen_data)
    if digest(state['manifest']) != state['digest'] or state['digest'] != plan['source_data']:
        raise ValueError('source data manifest digest mismatch')
    training_names = {entry['record'] for entry in plan['internal'].values()}
    manifests = {'protocol.json': protocol, 'selection.json': frozen, 'original_data_manifest.json': state,
                 'continuation_data.json': {'splits': {'train': [r for r in state['manifest']['splits']['train']
                                                               if r['name'] in training_names]}},
                 'model_identities.json': {name: asdict(spec) for name, spec in SPECS.items()}}
    for name, item in manifests.items():
        write_json(stage / 'manifests' / name, safe_json(item, replacements))
    for record in manifests['continuation_data.json']['splits']['train']:
        source_metadata = Path(record['path']) / 'meta.json'
        target = stage / 'manifests' / 'cache_metadata' / f'{record["name"]}.json'
        text = source_metadata.read_text()
        if relocate_text(text, replacements) == text and sha256_file(source_metadata) == record['files']['meta.json']['sha256']:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source_metadata, target)
    write_json(stage / 'manifests' / 'provenance.json', {'original_protocol_digest': protocol['digest'],
               'original_selection_digest': frozen['digest'], 'original_dataset_manifest_digest': state['digest'],
               'original_code_digest': plan['code'], 'paths_relocated': True})

    source = deployment / 'depthModelMax'
    for version in ('v2', 'v3', 'v4', 'v5'):
        for file in (source / version).rglob('*.py'):
            if 'tests' not in file.relative_to(source).parts:
                target = stage / 'depthModelMax' / file.relative_to(source)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(file, target)
    script_dir = Path(__file__).resolve().parent
    shutil.copyfile(script_dir / 'resume_v5_portable.py', stage / 'resume.py')
    shutil.copyfile(script_dir / 'V5_CONTINUATION.md', stage / 'README.md')
    for file in sorted((run / 'development').glob('*.json')):
        write_json(stage / 'history' / 'development' / file.name, safe_json(read(file), replacements))
    saved_history = ('result.json', 'training.jsonl', 'best_development.json', 'confirmation.json')
    for folder in [run / 'sustained', run / 'window_jobs', run / 'accounting', old / 'pilots']:
        for file in folder.rglob('*'):
            if file.name not in saved_history and (
                    folder.name not in ('window_jobs', 'accounting') or file.suffix != '.json'):
                continue
            if file.is_file():
                top = 'calibration_trials' if folder.name == 'pilots' else folder.name
                write_text(stage / 'history' / top / file.relative_to(folder), relocate_text(file.read_text(), replacements))

    branches = {name: run / 'sustained' / name for name, entry in selection['roster'].items()
                if entry['kind'] == 'guarded' and name != 'V5-calibration-reference'}
    calib = plan['window']['calibration']['id']
    branches[calib] = old / 'pilots' / calib
    for candidate in args.drained_candidate:
        if (run / 'sustained' / candidate / 'result.json').is_file():
            branches[candidate] = run / 'sustained' / candidate
    for worker in (read(run / 'training_stop.json', {}) or {}).get('workers', []):
        branches[worker['candidate']] = run / 'sustained' / worker['candidate']
    resumes = {}
    for name, folder in branches.items():
        result = read(folder / 'result.json')
        if result is None:
            continue
        target = stage / 'checkpoints' / name
        target.mkdir(parents=True)
        candidate = {key: result[key] for key in ('capacity', 'method')}
        candidate.update(window=safe_json(result.get('window'), replacements), baseline=STUDENTS[result['capacity']], inventory={})
        for kind in ('best', 'latest', 'best.pt.prev', 'latest.pt.prev'):
            filename = kind if kind.endswith('.prev') else f'{kind}.pt'
            if (folder / filename).is_file():
                candidate['inventory'][kind] = copy_checkpoint(folder / filename, target / filename)
                if kind in ('latest', 'best'):
                    candidate[kind] = (target / filename).relative_to(stage).as_posix()
        for filename in ('best_development.json', 'confirmation.json', 'result.json'):
            file = folder / filename
            if file.is_file():
                write_json(target / filename, safe_json(read(file), replacements))
                if filename == 'best_development.json':
                    candidate['best_development'] = (target / filename).relative_to(stage).as_posix()
        resumes[name] = candidate

    used_bases = {candidate['baseline'] for candidate in resumes.values()} | {STUDENTS['vitl']}
    for model in used_bases:
        spec = SPECS[model]
        base = verified_checkpoint(paths, model)
        destination = stage / 'hf_cache' / 'hub' / f'models--{spec.hf_repo.replace("/", "--")}' / 'snapshots' / spec.hf_revision
        destination.mkdir(parents=True)
        shutil.copyfile(base, destination / spec.hf_file)
        if sha256_file(destination / spec.hf_file) != spec.sha256:
            raise ValueError(f'portable pretrained checkpoint copy failed for {model}')

    candidates = [*(run / 'exports').glob('*'), old / 'exports' / calib, old / 'exports' / 'A.vitl']
    for export in candidates:
        destination = stage / 'exports' / export.name
        if export.is_dir() and not export.name.startswith('.') and not destination.exists() and export_is_verified(export):
            copy_export(export, destination, replacements)
    for name in ('summary.json', 'comparisons.json', 'accuracy.csv', 'paired.csv', 'training.csv', 'timeline.json',
                 'training_stop.json', 'development_profiles.json', 'provisional_selection.json', 'window_shortlist.json', 'REPORT.md'):
        file = run / name
        if file.is_file():
            write_text(stage / 'benchmarks' / name, relocate_text(file.read_text(), replacements))
    for name in ('final', 'profiles', 'parity', 'failures', 'publication'):
        for file in (run / name).rglob('*'):
            if not file.is_file():
                continue
            target = stage / 'benchmarks' / name / file.relative_to(run / name)
            target.parent.mkdir(parents=True, exist_ok=True)
            if file.suffix in ('.json', '.md', '.csv', '.txt', '.svg'):
                write_text(target, relocate_text(file.read_text(), replacements))
            elif file.suffix in ('.pdf', '.png'):
                shutil.copyfile(file, target)

    runtime_inventory(stage / 'requirements_observed.txt')
    runtime_inventory(stage / 'requirements_v5_core.txt', core=True)
    environments = paths.runs / '_v5_recovery' / 'envs'
    for name in ('da3_metric_large', 'unidepth_v2_vitl14', 'metric3d_v2_vit_large'):
        python = environments / name / 'bin' / 'python'
        if python.is_file():
            subprocess.run([str(python), __file__, '--runtime-inventory',
                            str(stage / f'requirements_{name}_observed.txt')], check=True)
    write_json(stage / 'resume.json', {'candidates': resumes, 'internal': plan['internal'], 'code_digest': plan['code'],
                                       'python': '.'.join(map(str, sys.version_info[:3])), 'original_selection': frozen['digest']})
    write_text(stage / 'SHA256SUMS', ''.join(f'{sha256_file(file)}  {file.relative_to(stage).as_posix()}\n'
                                            for file in sorted(stage.rglob('*')) if file.is_file()))
    subprocess.run(['sha256sum', '--quiet', '-c', 'SHA256SUMS'], check=True, cwd=stage)
    os.rename(stage, output)
    print(f'Portable package verified at {output}', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
