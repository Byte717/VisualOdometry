"""Build portable bindings and predeclared A1 calibration recipes from the saved evidence."""
from __future__ import annotations

import json
import shutil
import sys
from dataclasses import replace
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / 'benchmarks/raw'
OUT = ROOT / 'cloud/configurations'
sys.path.insert(0, str(ROOT / 'cloud/source'))

from depthModelMax.v4.config import freeze, load_frozen
from depthModelMax.v5.config import digest


def read(file):
    return json.loads(file.read_text())


def write(file, value):
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(value, indent=2) + '\n')


def main(argc: int, *argv: str) -> int:
    original = load_frozen(OUT / 'A1.original.json')
    v4 = read(RAW / '_v4/dataset_audit.json')['caches']
    v5 = read(RAW / '_v5/data_manifest.json')['manifest']
    data = {}
    for entry in v5['splits']['train']:
        name = entry['dataset']
        key = f'{name}/{entry["split"]}'
        if name not in ('nyu', 'diode', 'hypersim', 'vkitti2'):
            continue
        hashes = {field: info['sha256'] for field, info in entry['files'].items()}
        if hashes['meta.json'] != v4[key]['meta_sha256'] or hashes['manifest.jsonl'] != v4[key]['manifest_sha256']:
            raise ValueError(f'the V5 cache digests do not bind to A1 evidence for {key}')
        data[key] = hashes
        old = ROOT / f'models/v5_continuation/manifests/cache_metadata/{name}.json'
        location = OUT / f'cache_metadata/{name}.json'
        if old.is_file():
            location.parent.mkdir(exist_ok=True)
            shutil.copy2(old, location)
    write(OUT / 'a1_cache_identity.json', data)
    archives = {}
    for campaign in ('_v5_followup_20261213', '_v5_followup_vitl_fullwindow'):
        protocol = read(RAW / campaign / 'protocol.json')
        assert digest(protocol['plan']) == protocol['digest'], campaign
        for name, asset in protocol['plan']['final'].items():
            record = {key: value for key, value in asset['record'].items() if key != 'path'}
            upstream = asset['archive']
            archive = {key: upstream[key] for key in ('sha256', 'url', 'revision', 'repo')}
            archive['filename'] = Path(upstream['path']).name
            archives[name] = dict(record=record, archive=archive, rows=asset['rows'], source_protocol_sha256=protocol['digest'])
    write(OUT / 'archives.json', {'role': 'historical replication (already open)', 'domains': archives})
    variants = {
        'B_a1': (original.model, original.data, 'A1 recipe replication with the original data mixture'),
        'C_camera': (replace(original.model, known_camera_prob=.8), original.data,
                     'Camera-conditioned training with availability changed from 0.5 to 0.8'),
        'D_range': (original.model, original.data, 'Range-balanced metric loss with the existing depth summary features'),
        'E_real': (original.model, replace(original.data, datasets='nyu:1,diode:2'),
                   'Real indoor and outdoor supervision, keeping the existing domain-balanced sampler'),
    }
    recipes = []
    for name, (model, data_spec, title) in variants.items():
        for seed in (17, 29, 41):
            candidate = replace(original, id=f'{name}_s{seed}', title=title, model=model, data=data_spec,
                                train=replace(original.train, seed=seed), derived_from='A1 recipe')
            path = freeze(OUT / 'next', candidate)
            recipes.append({'id': candidate.id, 'config': path.relative_to(OUT).as_posix(), 'seed': seed,
                            'optimizer_steps': candidate.train.steps, 'effective_batch': candidate.train.batch * candidate.train.accum,
                            'range_balanced': name == 'D_range', 'initialization': 'pinned pretrained ViT-B'})
    write(OUT / 'next_campaign.json', {'state': 'prepared only', 'primary_metric': 'depth AbsRel at matched common input and camera mode',
                                      'A': 'unmodified MoGe-2 ViT-B (0 optimizer steps)',
                                      'recipes': recipes, 'F': 'disabled pending replicated gains and a predeclared geometry margin'})
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
