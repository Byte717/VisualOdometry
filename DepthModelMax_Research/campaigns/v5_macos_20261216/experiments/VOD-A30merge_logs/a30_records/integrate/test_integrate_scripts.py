"""CPU tests of the merge-check scripts (heal_reread.py, rows_eq.py) on the tiny synthetic MoGe-2 world of the staged
test_headfit / test_heal (no real weights, no MPS, no download).
Run: source /Users/Shared/Code/Globals/globalEnv/bin/activate && cd <staging root> && PYTHONPATH=<staging root>:<repo>
     python -m pytest -q -p no:cacheprovider <this file>
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

import pytest

STAGE_TESTS = Path('/private/tmp/claude-502/s/825626827942/scratchpad/vodstage6/research_reset/vodepth/tests')
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(STAGE_TESTS))
sys.path.insert(0, '/private/tmp/claude-502/s/825626827942/scratchpad/a26/integrate')
import test_heal as TH  # noqa: E402
import test_headfit as THF  # noqa: E402
from test_headfit import hw  # noqa: E402,F401  (fixture)
import heal_reread as RR  # noqa: E402
import rows_eq as RE  # noqa: E402
from research_reset.vodepth import harness as HA  # noqa: E402
from research_reset.vodepth import heal as H  # noqa: E402


def _tree_sha(root: Path) -> dict:
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob('*')) if p.is_file()}


@pytest.mark.parametrize('controls', ['on', 'off'])
def test_heal_reread_reproduces_heals_own_reads_bit_for_bit_and_writes_nothing_in_the_run(hw, monkeypatch, controls):
    monkeypatch.setattr(RR, 'USE_ASSETS', False)
    common = ('--updates', '2', '--reads', '0,2', '--harness-reads', '--no-probe-reads')
    rc, dh = TH._mheal(hw, 'VOD-E9RR_T', '--layout', 'F9', '--rank', '2', '--init', 'aligned+split', '--whiten', 'on',
                       '--stats-images', '4', '--objective', 'heads', *common)
    assert rc == 0, json.loads((dh / 'summary.json').read_text()).get('error')
    ckpt_dir = Path(json.loads((dh / 'config.json').read_text())['ckpt_dir'])
    before, before_ck = _tree_sha(dh), _tree_sha(ckpt_dir)
    out = hw['tmp'] / 'merge_check' / f'b1u0_{controls}'
    argv = ['heal_reread.py', '--exp', str(dh), '--update', '0', '--out', str(out), '--device', 'cpu', '--controls',
            controls]
    assert RR.main(len(argv), *argv) == 0, json.loads((out / 'reread.json').read_text())
    doc = json.loads((out / 'reread.json').read_text())
    assert doc['status'] == 'complete' and doc['build']['heal_read']['match'] is True
    assert doc['code_identity'] == HA.code_identity()
    hr = dh / H.HARNESS_DIR
    lab = f'{dh.name}@u0000'
    pairs = [str(out / f'{lab}_dev'), str(hr / f'{lab}_dev')]
    if controls == 'on':
        pairs += [str(out / 'L20_dev'), str(hr / 'L20_dev'), str(out / 'B20_dev'), str(hr / 'B20_dev')]
    else:
        assert not (out / 'L20_dev').exists()
    assert RE.main(1 + len(pairs), 'rows_eq.py', *pairs) == 0
    # the u2 read differs from u0 (the comparator is not vacuous)
    assert RE.main(3, 'rows_eq.py', str(out / f'{lab}_dev'), str(hr / f'{dh.name}@u0002_dev')) == 1
    # the run and its checkpoints are untouched
    assert _tree_sha(dh) == before and _tree_sha(ckpt_dir) == before_ck
    # a second invocation into the same folder is refused before anything is read
    assert RR.main(len(argv), *argv) == 2


def test_heal_reread_refuses_a_checkpoint_whose_bytes_changed(hw, monkeypatch):
    monkeypatch.setattr(RR, 'USE_ASSETS', False)
    rc, dh = TH._mheal(hw, 'VOD-E9RR_X', '--layout', 'F9', '--rank', '2', '--init', 'aligned+split', '--whiten', 'on',
                       '--stats-images', '4', '--updates', '2', '--reads', '0,2', '--harness-reads', '--no-probe-reads')
    assert rc == 0
    p0 = Path([r for r in THF._csv(dh / 'checkpoints.csv') if r['path'].endswith('u0000.pt')][-1]['path'])
    good = p0.read_bytes()
    p0.write_bytes(good + b'\0')
    out = hw['tmp'] / 'mc_bad'
    argv = ['heal_reread.py', '--exp', str(dh), '--update', '0', '--out', str(out), '--device', 'cpu']
    assert RR.main(len(argv), *argv) == 1
    doc = json.loads((out / 'reread.json').read_text())
    assert doc['status'] == 'failed' and 'sha256' in doc['error'] and 'results' not in doc
    p0.write_bytes(good)


def _write(path: Path, header, rows):
    path.mkdir(parents=True, exist_ok=True)
    with (path / 'per_image.csv').open('w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def test_rows_eq_scored_columns_volatile_columns_and_the_model_label(tmp_path):
    h = ['id', 'mode', 'model', 'raw_absrel', 'forward_s', 'readout_s', 'rss_max', 'mps_current_peak',
         'mps_driver_peak', 'score_grid']
    a = [['f1', 'U', 'A@u0000', '0.1', '1.0', '0.1', '5', '6', '7', 'joint'],
         ['f1', 'K', 'A@u0000', 'nan', '1.0', '0.1', '5', '6', '7', 'joint']]
    _write(tmp_path / 'a', h, a)
    _write(tmp_path / 'b', h, [r[:4] + ['9', '9', '9', '9', '9'] + r[9:] for r in a])        # volatile only
    _write(tmp_path / 'c', h, [r[:2] + ['B@u0000'] + r[3:] for r in a])                       # label only
    _write(tmp_path / 'd', h, [a[0][:3] + ['0.10000000000000002'] + a[0][4:], a[1]])           # 1 ulp in a scored col
    _write(tmp_path / 'e', h, [a[1], a[0]])                                                    # order
    _write(tmp_path / 'f', h[:-1], [r[:-1] for r in a])                                        # header
    _write(tmp_path / 'g', h, [a[0][:-1] + ['image'], a[1]])                                   # non-numeric
    T = str(tmp_path)
    assert RE.main(3, 'x', f'{T}/b', f'{T}/a') == 0
    assert RE.main(3, 'x', f'{T}/c', f'{T}/a') == 1
    assert RE.main(4, 'x', '--ignore-model', f'{T}/c', f'{T}/a') == 0
    r = RE.compare(tmp_path / 'd', tmp_path / 'a', False)
    assert not r['identical'] and r['differing_cells'] == 1 and 0 < r['max_abs_diff']['raw_absrel'] < 1e-16
    assert not RE.compare(tmp_path / 'e', tmp_path / 'a', False)['keys_equal']
    assert RE.compare(tmp_path / 'f', tmp_path / 'a', False)['identical'] is False
    assert RE.compare(tmp_path / 'g', tmp_path / 'a', False)['nonnumeric_mismatch'] == {'score_grid': 1}
    assert RE.main(5, 'x', '--json', f'{T}/o.json', f'{T}/b', f'{T}/a') == 0
    assert json.loads((tmp_path / 'o.json').read_text())['all_identical'] is True
    assert RE.main(2, 'x', f'{T}/a') == 2
