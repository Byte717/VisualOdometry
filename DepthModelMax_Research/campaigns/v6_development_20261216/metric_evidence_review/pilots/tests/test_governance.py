"""Exposure vocabulary, session-2 gate preservation, partitions, authorisation/preflight/fetch, and the no-GT-in-deployment static scan."""
import ast
import json
from pathlib import Path

import numpy as np
import pytest

from pilots.common import exposure as EX, gate as G, units as U
from pilots.launch import preflight as PF

PILOTS = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- exposure wording
def test_no_status_claims_unseen_or_clean():
    for s, d, st, ev in EX.all_labels():
        EX.check_vocabulary(st)
    with pytest.raises(ValueError):
        EX.check_vocabulary('clean for this model')
    assert EX.label('moge2', 'arkitscenes')[0] == EX.DOC and EX.label('moge2', 'sunrgbd')[0] == EX.NOT_LISTED
    assert 'not_proof' in EX.NOT_LISTED


def test_foundation_exposure_is_separate_from_v6_head_exposure():
    assert EX.label('foundationgeo', 'av2')[0] == EX.DOC                       # documented pretraining exposure of the foundation
    assert EX.v6_head_status('arkit_ipad') == 'not_in_session1_head_training_data'   # a different fact: V6 head training
    assert EX.v6_head_status('av2_ring') == 'in_session1_head_training_data'
    assert EX.v6_head_status('sun_kv1', fold_held_out='sun_kv1') == 'held_out_of_this_fold'
    s = EX.strata(['moge2', 'foundationgeo'])
    assert set(sum(s.values(), [])) == {'av2', 'sunrgbd', 'arkitscenes', 'tum'}
    assert all('unseen' not in k and 'clean' not in k for k in s)


# ---------------------------------------------------------------- partitions
def test_confirm_and_final_are_refused(tmp_path):
    with pytest.raises(PermissionError):
        U.check_buckets(['train', 'confirm'])
    with pytest.raises(PermissionError):
        U.check_buckets(['final'])
    (tmp_path / 'av2_samples.jsonl').write_text('\n'.join(json.dumps({'id': f'a{i}', 'dataset': 'av2', 'camera_id': 'av2/ring_front_center', 'group': f'g{i % 3}', 'bucket': b})
                                                          for i, b in enumerate(['train', 'dev', 'confirm', 'train'])))
    rows = U.read_view_table(tmp_path, ('av2',))
    assert [r['id'] for r in rows] == ['a0', 'a1', 'a3'] and rows[0]['family'] == 'av2_ring'
    assert U.family_of('sunrgbd', 'sunrgbd/kv1/520.5') == 'sun_kv1' and U.family_of('tum', 'tum/fr3/535.4') == 'tum_fr3'


# ---------------------------------------------------------------- session-2 gate G preserved
def _fam(name, groups, r):
    return G.FamilyResult(name, groups, r, r - 0.02, r + 0.02)


def test_gate_g_all_seven_criteria_and_incomplete_semantics():
    fams = [_fam(f'f{i}', 30, -0.15) for i in range(5)] + [_fam('small', 4, +0.30)]            # unresolved family is excluded
    base = dict(families=fams, aggregate=-0.15, aggregate_ci=(-0.2, -0.1), vs_constant_ci=(-0.2, -0.05), fullmap_ok=True, seeds=3, foundations_ok=True)
    res = G.session2_gate(G.GateInputs(**base))
    assert res['verdict'] == 'PASS' and res['unresolved_families'] == ['small']
    assert G.session2_gate(G.GateInputs(**{**base, 'aggregate': -0.09}))['verdict'] == 'FAIL'            # criterion 3: needs <= -10 %
    assert G.session2_gate(G.GateInputs(**{**base, 'aggregate_ci': (-0.2, 0.01)}))['criteria'][3] is False
    assert G.session2_gate(G.GateInputs(**{**base, 'families': fams[:4] + [_fam('bad', 30, 0.06)]}))['criteria'][2] is False  # > +5 % regression
    many_bad = [_fam(f'f{i}', 30, -0.15 if i < 3 else 0.01) for i in range(5)]
    assert G.session2_gate(G.GateInputs(**{**base, 'families': many_bad}))['criteria'][1] is False         # 60 % < 70 %
    assert G.session2_gate(G.GateInputs(**{**base, 'vs_constant_ci': (-0.1, 0.02)}))['criteria'][4] is False
    assert G.session2_gate(G.GateInputs(**{**base, 'seeds': 2}))['criteria'][6] is False
    assert G.session2_gate(G.GateInputs(**{**base, 'foundations_ok': False}))['verdict'] == 'FAIL'
    inc = G.session2_gate(G.GateInputs(**{**base, 'fullmap_ok': None, 'seeds': 'deterministic'}))
    assert inc['verdict'] == 'INCOMPLETE' and set(inc['not_measured_or_not_applicable']) == {5, 6}          # never silently counted as met


def test_frozen_thresholds_present():
    t = json.loads((PILOTS / 'thresholds.json').read_text())
    assert t['HB1']['_note'] and t['global']['bootstrap_resamples'] == 2000 and t['HA3']['agg_rel_max'] == -0.03


# ---------------------------------------------------------------- authorisation / preflight / fetch
PS_IDLE = '  101 05:00 /usr/bin/python3 -m http.server\n  102 01:00 /Applications/Visual Studio Code.app/Code Helper pylance python'
PS_BUSY = PS_IDLE + '\n  84894       05:11 /Library/.../Python DepthModelMax_Research/campaigns/v6_development_20261216/session2/src/s2_08_ensemble.py'
MEM_OK = {'available_gb': 20.0, 'swap_used_gb': 0.0}


def _auth(actions):
    return {'granted_by': 'owner', 'date': '2026-12-17', 'primary_session_idle_confirmed': True, 'actions': actions}


def test_primary_process_detection():
    assert PF.running_primary(PS_IDLE) == []
    assert len(PF.running_primary(PS_BUSY)) == 1
    shell = '  777 00:01 /bin/zsh -c cd DepthModelMax_Research/campaigns/v6_development_20261216/metric_evidence_review && python -B -m pytest'
    assert PF.running_primary(shell) == []                       # a shell wrapper that merely mentions a V6 path is not a compute job
    assert len(PF.running_primary('  778 01:00 /usr/bin/python3 depthModelMax/v6/foo.py')) == 1


def test_preflight_requires_authorisation_and_idle_machine():
    ok, rep = PF.preflight(['inference_cpu'], ps_text=PS_IDLE, mem=MEM_OK, auth=None, ledger_bytes=10 ** 10)
    assert not ok and not rep['checks']['authorization']
    ok, rep = PF.preflight(['inference_cpu'], ps_text=PS_BUSY, mem=MEM_OK, auth=_auth(['inference_cpu']), ledger_bytes=10 ** 10)
    assert not ok and not rep['checks']['no_other_v6_compute_running']
    ok, rep = PF.preflight(['inference_cpu'], ps_text=PS_IDLE, mem=MEM_OK, auth=_auth(['inference_cpu']), ledger_bytes=10 ** 10)
    assert ok
    ok, rep = PF.preflight(['inference_mps'], ps_text=PS_IDLE, mem=MEM_OK, auth=_auth(['inference_cpu']), ledger_bytes=10 ** 10)
    assert not ok                                                                 # a grant for CPU is not a grant for MPS
    ok, rep = PF.preflight(['download_geocalib'], planned_download_bytes=10 ** 9, ps_text=PS_IDLE, mem=MEM_OK, auth=_auth(['download_geocalib']), ledger_bytes=5 * 10 ** 8)
    assert not ok and not rep['checks']['ledger_budget']
    ok, rep = PF.preflight(['inference_cpu'], ps_text=PS_IDLE, mem={'available_gb': 2.0, 'swap_used_gb': 9.0}, auth=_auth(['inference_cpu']), ledger_bytes=10 ** 10)
    assert not ok and not rep['checks']['memory_available'] and not rep['checks']['swap_ok']
    assert PF.read_authorization() is None or isinstance(PF.read_authorization(), dict)    # template is not an authorisation


def test_authorisation_template_grants_nothing():
    t = json.loads((PILOTS / 'AUTHORIZATION.template.json').read_text())
    assert t['primary_session_idle_confirmed'] is False and t['granted_by'].startswith('<')


# ---------------------------------------------------------------- static scan: no GT / true intrinsics / GT-valid locations in deployment code
FORBIDDEN_TOKENS = {'gt', 'true', 'oracle', 'ystar', 'yx', 'eval', 'truth'}
FORBIDDEN_IMPORTS = ('v6io', 'eval_pass', 'audit', 'evaluate', 'dp2_cached')
DEPLOY = {'common/deploy_geometry.py': '*', 'common/geometry.py': '*', 'common/resolve.py': '*', 'common/weights.py': '*', 'pb/fuse.py': '*', 'pb/objects.py': '*', 'pb/pipeline.py': '*',
          'pb/measure_fuse.py': '*', 'pb/detect_segment.py': '*', 'pa/geocalib_wrapper.py': '*', 'pc/dav2_selector.py': '*',
          'pa/consensus.py': ['apply', 'constant_correlation_shrink']}


def _identifiers(node):
    for n in ast.walk(node):
        if isinstance(n, ast.Name):
            yield n.id
        elif isinstance(n, ast.Attribute):
            yield n.attr
        elif isinstance(n, ast.arg):
            yield n.arg
        elif isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            yield n.name
        elif isinstance(n, ast.keyword) and n.arg:
            yield n.arg


@pytest.mark.parametrize('rel', sorted(DEPLOY))
def test_deployment_modules_never_touch_ground_truth_names(rel):
    tree = ast.parse((PILOTS / rel).read_text())
    nodes = [tree] if DEPLOY[rel] == '*' else [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in DEPLOY[rel]]
    assert nodes
    for node in nodes:
        for ident in _identifiers(node):
            if ident == 'eval':                     # torch Module.eval() (inference mode), not 'evaluation'
                continue
            toks = set(ident.lower().split('_'))
            assert not (toks & FORBIDDEN_TOKENS), f'{rel}: identifier {ident!r} suggests ground-truth access in a deployment module'
    for n in ast.walk(tree):
        mods = [n.module or ''] + [a.name for a in n.names] if isinstance(n, ast.ImportFrom) else [a.name for a in n.names] if isinstance(n, ast.Import) else []
        assert not any(f in m for m in mods for f in FORBIDDEN_IMPORTS), f'{rel}: imports an evaluation module'


def test_scan_actually_detects_a_violation():
    bad = ast.parse('def f(depth, gt_depth):\n    return depth - gt_depth')
    assert any(set(i.lower().split('_')) & FORBIDDEN_TOKENS for i in _identifiers(bad))
