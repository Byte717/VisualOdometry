"""remote/advance.py: the registered screen and verification rules, and the jobs they append."""
import json

import pytest

from research_reset.match.remote import advance

B0 = {'absrel': 0.1868, 'absrel_si': 0.1022, 'size': 0.1370}


def test_thresholds_are_the_ones_written_in_prereg():
    t = advance.thresholds(B0)
    assert round(t['shape'], 4) == 0.0971 and round(t['raw'], 4) == 0.1775 and round(t['size'], 4) == 0.1260
    assert {k: round(v, 4) for k, v in t['guard'].items()} == {'absrel': 0.1905, 'absrel_si': 0.1042, 'size': 0.1397}
    t3 = advance.thresholds({'absrel': 0.1936, 'absrel_si': 0.1021, 'size': 0.1397})
    assert (round(t3['shape'], 4), round(t3['raw'], 4), round(t3['size'], 4)) == (0.0970, 0.1839, 0.1285)


def arm(**kw):
    return {**B0, **kw}


def test_screen_rules():
    assert not advance.screen(B0, arm())['pass']                                                   # the same: nothing gained
    assert advance.screen(B0, arm(absrel_si=0.0965))['pass']                                       # shape -5.6 %, raw unchanged
    assert not advance.screen(B0, arm(absrel_si=0.0965, absrel=0.1910))['pass']                   # ... but raw worse than the guard
    assert advance.screen(B0, arm(absrel=0.1770))['pass']                                          # raw -5.2 %
    assert advance.screen(B0, arm(size=0.1255))['pass']                                            # size -8.4 %
    assert not advance.screen(B0, arm(size=0.1255, absrel_si=0.1050))['pass']                      # size gain, shape worse than +2 %
    hurt = advance.screen(B0, arm(absrel_si=0.1060))
    assert 'shape' in hurt['hurt'] and not hurt['pass']


def seeds(deltas):
    return [{'absrel': 0.19 + d[0], 'absrel_si': 0.1 + d[1], 'size': 0.14 + d[2]} for d in deltas]


def test_verification_needs_the_mean_and_the_pairs():
    base = seeds([(0, 0, 0)] * 3)
    good = seeds([(0, -0.006, 0)] * 3)
    assert advance.verify(base, good)['verified']
    mixed = seeds([(0, -0.012, 0), (0, -0.012, 0), (0, +0.004, 0)])                                # mean -0.0067 (-6.7 %), one pair wrong
    assert advance.verify(base, mixed)['verified']
    two_wrong = seeds([(0, -0.02, 0), (0, +0.004, 0), (0, +0.004, 0)])                             # mean -0.0040 (-4 %) and two wrong
    assert not advance.verify(base, two_wrong)['verified']
    few = advance.verify(base[:2], good[:2])
    assert not few['verified']                                                                     # fewer than three seeds is never verified


def folder_with(tmp_path, runs):
    (tmp_path / 'manifests').mkdir()
    (tmp_path / 'manifests' / 'jobs.json').write_text('[]')
    for run, m in runs.items():
        d = tmp_path / 'experiments' / run
        d.mkdir(parents=True)
        splits = {'%s_U' % s: dict(m) for s in advance.SETS}
        (d / 'result.json').write_text(json.dumps({'status': 'complete', 'splits': splits}))
    return tmp_path


RULES = {'stages': [{'stage': '27', 'module': 'remote.loops', 'prefix': 'detail12_moge5_blur_', 'wide_prefix': 'detail12_moge5_blur_vitb_',
                     'run': 'detail12_moge5_blur_{key}_all_still_rooms{seed}__long', 'wide_run': 'detail12_moge5_blur_vitb_{key}_all_still_rooms{seed}__long',
                     'baseline': 'detail12_moge5_blur_all_still_rooms{seed}__long', 'wide_baseline': 'detail12_moge5_blur_vitb_all_still_rooms{seed}__long',
                     'args': ['--sources', 'arkit,hypersim', '--steps', '8000', '--still', '0.5'], 'arms': [{'key': 'lt2'}, {'key': 'lu2'}]}]}


def test_a_passing_screen_queues_seeds_one_and_two_and_a_failing_one_nothing(tmp_path):
    base = {'absrel': 0.1868, 'absrel_si': 0.1022, 'size': 0.1370}
    runs = {'detail12_moge5_blur_all_still_rooms__long': base,
            'detail12_moge5_blur_lt2_all_still_rooms__long': {**base, 'absrel_si': 0.0950},
            'detail12_moge5_blur_lu2_all_still_rooms__long': dict(base)}
    folder = folder_with(tmp_path, runs)
    made = advance.step(folder, RULES)
    by = {m['arm']: m for m in made}
    assert by['lt2']['decision'] == 'advance' and by['lu2']['decision'] == 'stop'
    jobs = json.loads((folder / 'manifests' / 'jobs.json').read_text())
    assert [j['run'] for j in jobs] == ['detail12_moge5_blur_lt2_all_still_rooms_s1__long', 'detail12_moge5_blur_lt2_all_still_rooms_s2__long']
    assert jobs[0]['args'][:2] == ['--model', 'detail12_moge5_blur_lt2'] and '--seed' in jobs[0]['args']
    assert jobs[0]['args'][-1] == 'detail12_moge5_blur_lt2_all_still_rooms_ema_s1__long'
    assert advance.step(folder, RULES) == []                                                       # nothing is decided twice
    assert len(json.loads((folder / 'manifests' / 'jobs.json').read_text())) == 2


def test_a_verified_arm_goes_to_vit_b_and_an_unfinished_one_waits(tmp_path):
    base = {'absrel': 0.19, 'absrel_si': 0.1, 'size': 0.14}
    better = {**base, 'absrel_si': 0.092}
    runs = {}
    for s in ('', '_s1', '_s2'):
        runs['detail12_moge5_blur_all_still_rooms%s__long' % s] = base
        runs['detail12_moge5_blur_lt2_all_still_rooms%s__long' % s] = better
    del runs['detail12_moge5_blur_lt2_all_still_rooms_s2__long']                                   # seed 2 not finished
    folder = folder_with(tmp_path, runs)
    advance.step(folder, RULES)                                                                    # screen: advance, seeds queued
    assert advance.step(folder, RULES) == []                                                       # seed 2 missing: wait
    d = folder / 'experiments' / 'detail12_moge5_blur_lt2_all_still_rooms_s2__long'
    d.mkdir()
    (d / 'result.json').write_text(json.dumps({'status': 'complete', 'splits': {'%s_U' % s: dict(better) for s in advance.SETS}}))
    made = advance.step(folder, RULES)
    assert [m['decision'] for m in made] == ['verified']
    jobs = [j['run'] for j in json.loads((folder / 'manifests' / 'jobs.json').read_text())]
    assert 'detail12_moge5_blur_vitb_lt2_all_still_rooms_s2__long' in jobs
    assert json.loads((folder / 'manifests' / 'jobs.json').read_text())[-1]['args'][1] == 'detail12_moge5_blur_vitb_lt2'


def test_an_arm_whose_loop_was_unused_is_not_advanced(tmp_path):
    base = {'absrel': 0.1868, 'absrel_si': 0.1022, 'size': 0.1370}
    runs = {'detail12_moge5_blur_all_still_rooms__long': base, 'detail12_moge5_blur_lt2_all_still_rooms__long': {**base, 'absrel_si': 0.0950}}
    folder = folder_with(tmp_path, runs)
    rules = json.loads(json.dumps(RULES))
    rules['stages'][0]['scan'] = {'run': 'scan_{key}__long', 'min_gate': 0.05}
    rules['stages'][0]['arms'] = [{'key': 'lt2'}]
    assert advance.step(folder, rules) == []                                                       # waits for the scan
    d = folder / 'experiments' / 'scan_lt2__long'
    d.mkdir()
    (d / 'result.json').write_text(json.dumps({'status': 'complete', 'gates': [0.01]}))
    made = advance.step(folder, rules)
    assert made[0]['decision'] == 'unused' and made[0]['added'] == []


def test_a_verified_arm_also_gets_the_jobs_the_rules_attach(tmp_path):
    base = {'absrel': 0.19, 'absrel_si': 0.1, 'size': 0.14}
    better = {**base, 'absrel_si': 0.092}
    runs = {}
    for s in ('', '_s1', '_s2'):
        runs['detail12_moge5_blur_all_still_rooms%s__long' % s] = base
        runs['detail12_moge5_blur_lt2_all_still_rooms%s__long' % s] = better
    folder = folder_with(tmp_path, runs)
    rules = json.loads(json.dumps(RULES))
    rules['stages'][0]['arms'] = [{'key': 'lt2'}]
    rules['stages'][0]['on_verified'] = [{'run': 'consistency_{key}__long', 'module': 'remote.consistency', 'args': ['--runs', '{base_runs},{arm_runs}']}]
    advance.step(folder, rules)
    advance.step(folder, rules)
    jobs = {j['run']: j for j in json.loads((folder / 'manifests' / 'jobs.json').read_text())}
    assert 'consistency_lt2__long' in jobs
    listed = jobs['consistency_lt2__long']['args'][1].split(',')
    assert len(listed) == 6 and listed[0] == 'detail12_moge5_blur_all_still_rooms__long' and listed[-1] == 'detail12_moge5_blur_lt2_all_still_rooms_s2__long'


def test_a_screen_pass_queues_its_controls_and_next_round_with_their_scans(tmp_path):
    base = {'absrel': 0.1868, 'absrel_si': 0.1022, 'size': 0.1370}
    runs = {'detail12_moge5_blur_all_still_rooms__long': base, 'detail12_moge5_blur_lt2_all_still_rooms__long': {**base, 'absrel_si': 0.0950}}
    folder = folder_with(tmp_path, runs)
    rules = json.loads(json.dumps(RULES))
    stage = rules['stages'][0]
    stage['arms'] = [{'key': 'lt2', 'on_advance': [{'key': 'lu2', 'seeds': [1, 2]}, {'key': 'lt4', 'seeds': [0]}]}]
    stage['scan'] = {'run': 'scan_{key}__long', 'module': 'remote.routing_report'}
    (folder / 'experiments' / 'scan_lt2__long').mkdir()
    (folder / 'experiments' / 'scan_lt2__long' / 'result.json').write_text(json.dumps({'status': 'complete'}))
    advance.step(folder, rules)
    jobs = [j['run'] for j in json.loads((folder / 'manifests' / 'jobs.json').read_text())]
    assert jobs == ['detail12_moge5_blur_lt2_all_still_rooms_s1__long', 'detail12_moge5_blur_lt2_all_still_rooms_s2__long',
                    'detail12_moge5_blur_lu2_all_still_rooms_s1__long', 'detail12_moge5_blur_lu2_all_still_rooms_s2__long',
                    'detail12_moge5_blur_lt4_all_still_rooms__long', 'scan_lt4__long']
    job = [j for j in json.loads((folder / 'manifests' / 'jobs.json').read_text()) if j['run'] == 'scan_lt4__long'][0]
    assert job['module'] == 'remote.routing_report' and job['args'] == ['--source', 'detail12_moge5_blur_lt4_all_still_rooms__long']
