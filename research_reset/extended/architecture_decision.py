"""Verify completed numerical contrasts and apply frozen architecture gates."""

import argparse
import csv
import json
import math
from pathlib import Path

from research_reset.architecture_v1.s12.probe import save
from research_reset.prep.net import sha256_file
from .depth_distributions import SEEDS, STUDIES
from .relative_depth_graph import ARMS


HERE = Path(__file__).resolve().parent
EXPECTED_ARMS = {study: specification[0] for study, specification in STUDIES.items()}
EXPECTED_ARMS['E030'] = ARMS


def load_rows(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def verified_study(study, snapshots):
    out = HERE / 'experiments' / study
    if (HERE / 'logs' / f'{study}.exit').read_text().strip() != '0':
        raise ValueError(f'{study} has no successful exit')
    receipt = json.loads((out / 'done.json').read_text())
    name = 'E030-v2.tar.gz' if study == 'E030' else 'E020-E021-v2.tar.gz'
    snapshot = snapshots / name
    if (receipt['status'] != 'complete' or receipt['source_sha256'] != sha256_file(snapshot)
            or receipt['protocol_sha256'] != sha256_file(out / 'protocol.md')):
        raise ValueError(f'{study} receipt does not match the preserved implementation and protocol')
    runs = receipt['runs']
    identities = {(run['arm'], run['seed']) for run in runs}
    expected = {(arm, seed) for arm in EXPECTED_ARMS[study] for seed in SEEDS}
    if identities != expected or len(runs) != len(expected):
        raise ValueError(f'{study} does not contain the exact matched runs')
    if len({r['params'] for r in runs}) != 1 or any(
            len({r['init'] for r in runs if r['seed'] == seed}) != 1 for seed in SEEDS):
        raise ValueError(f'{study} initialization or capacity differs across arms')
    for run in runs:
        if run['sha256'] != sha256_file(Path(run['path'])):
            raise ValueError(f'Checkpoint changed: {run["path"]}')
    raw = out / ('per_scene.csv' if study == 'E030' else 'per_world.csv')
    rows = load_rows(raw)
    found = {(r['arm'], int(r['seed']), r['family'], int(r['scene']), int(r.get('world', 0))) for r in rows}
    required = {(arm, seed, family, scene, world) for arm, seed in expected for family in receipt['panels']
                for scene in range(24) for world in range(2 if study == 'E020' else 1)}
    if found != required or len(rows) != len(required) or receipt['rows'] != len(required):
        raise ValueError(f'{study} per-scene evidence is incomplete')
    return out, receipt


def read_gates(study, out):
    summary = {(r['arm'], r['family']): r for r in load_rows(out / 'summary.csv')}
    pairs = {(r.get('reference', r.get('ref')), r['family'], r['metric']): r
             for r in load_rows(out / 'paired_changes.csv')}

    def compare(reference, family, metric, endpoint='delta'):
        value = float(pairs[reference, family, metric][endpoint])
        if not math.isfinite(value):
            raise ValueError(f'Nonfinite {endpoint}: {reference}, {family}, {metric}')
        return value

    evidence = {}
    if study == 'E020':
        panels = ('familiar', 'texture_shift')
        for family in panels:
            evidence[family] = dict(
                nll=compare('ray_independent', family, 'nll_per_ray'),
                incoherent_mass=compare('ray_independent', family, 'incoherent_mass'),
                mode_abs_rel=compare('ordinary', family, 'mode_abs_rel'))
        passed = (all(v['nll'] < 0 and v['incoherent_mass'] < 0 for v in evidence.values())
                  and any(v['mode_abs_rel'] < 0 for v in evidence.values()))
    elif study == 'E021':
        for control in ('tree_full', 'ordinary'):
            evidence[control] = dict(thin_f1=compare(control, 'thin', 'diagnostic_edge_f1'),
                                     thin_abs_rel=compare(control, 'thin', 'abs_rel'))
        wide = ('abs_rel', 'aligned_abs_rel', 'rmse_m', 'edge_f1', 'normal_mae_deg',
                'diagnostic_edge_f1', 'wide_error', 'interval_coverage', 'interval_log_width', 'bin_saturation')
        wide_record = summary['tree_hierarchical', 'wide']
        evidence['wide_finite'] = all(wide_record.get(k) and math.isfinite(float(wide_record[k])) for k in wide)
        passed = (all(evidence[key]['thin_f1'] > 0 and evidence[key]['thin_abs_rel'] <= 0
                      for key in ('tree_full', 'ordinary')) and evidence['wide_finite'])
    else:
        for control in ('ordinary', 'one_round'):
            evidence[control] = dict(remote_abs_rel_upper=compare(control, 'corner_gauge', 'remote_abs_rel', 'high'),
                                     thin_f1=compare(control, 'thin_texture', 'occluder_f1'),
                                     corner_normal_deg=compare(control, 'corner_gauge', 'normal_mae_deg'))
        passed = all(v['remote_abs_rel_upper'] < 0 and v['thin_f1'] >= 0 and v['corner_normal_deg'] <= 1.
                     for v in evidence.values())
    return bool(passed), evidence


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', action='append', choices=tuple(EXPECTED_ARMS), required=True)
    args = parser.parse_args(argv[1:])
    snapshots = HERE.parents[1] / 'DepthModelMax_Research' / '.scratch' / 'research_reset_extended' / 'sources'
    for study in args.study:
        out, receipt = verified_study(study, snapshots)
        passed, evidence = read_gates(study, out)
        save(out / 'decision.json', dict(study=study, gate_passed=passed, deltas_candidate_minus_control=evidence,
                                        source_sha256=receipt['source_sha256'],
                                        gate_source_sha256=sha256_file(Path(__file__)),
                                        receipt_sha256=sha256_file(out/'done.json'),
                                        scores_sha256=sha256_file(out/'summary.csv'),
                                        comparisons_sha256=sha256_file(out/'paired_changes.csv')))
        print(f'{study} transfer screen: {"pass" if passed else "does not advance"} {evidence}', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
