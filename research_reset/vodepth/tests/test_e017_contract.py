"""VOD-E017 cross-track contract test (integration of tracks H2 = harness.py and HL = heal.py; VOD-PREREG Amendment 15).

heal.py's `--trunk-source moge-vitl --harness-reads` path is run end to end against the REAL harness.py contract
functions: harness.load_teacher(device), harness.teacher_backbone(teacher), harness.controls(...) and
harness.read_backbone(...). None of them is monkeypatched or wrapped (heal calls them with exactly the arguments it
passes in a live run, including the default row options). Then the REAL `harness analyze --rows ... --controls ...
--h17 ...` reads both arms' reads.

Faked: only the weight loading. teacher_eval.resolve_weights returns the record of a tiny checkpoint file (one per
teacher key) and moge_adapter.load_moge2 builds the tiny MoGe-2-shaped model of test_heal.tiny_moge and loads its state
from that file (torch.load weights_only, strict). Hermeticity (not part of the contract): teacher_eval.DUMP_ROOT points
into tmp_path, the macOS memory readings of the teacher_eval / p1 guards are fixed, and the assets environment is off.

CPU only, tiny synthetic models (tiny_teacher: test_heal.tiny_moge with the points head's x, y signs flipped) and a
tiny cohort (_cohort_k: test_heal._cohort plus dev_select intrinsics), no real weights, no downloads. Parametrised over
the two E018 outcomes for the width arm (W-bc plan + T-meanC tied arm, W-ridge plan + T-ps tied arm).
Run: source /Users/Shared/Code/Globals/globalEnv/bin/activate && python -m pytest
     research_reset/vodepth/tests/test_e017_contract.py -q
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_heal as TH  # noqa: E402  (tiny MoGe teacher, synthetic cohort and the heal CLI helper; no tests imported)
from research_reset.vodepth import harness as HA  # noqa: E402
from research_reset.vodepth import heal as H  # noqa: E402
from research_reset.vodepth import p1 as P  # noqa: E402
from research_reset.vodepth import teacher_eval as TE  # noqa: E402
from research_reset.models import moge_adapter as ma  # noqa: E402
from research_reset.data.interface import group_bucket  # noqa: E402

TOK = 20
SEEDS = {'moge2_vitl': 0, 'moge2_vitb': 1}       # tiny stand-ins for the pinned MoGe-2 ViT-L / ViT-B checkpoints
KEYS = {'vitl': 'moge2_vitl', 'vitb': 'moge2_vitb'}
VERDICTS = {'supported', 'refuted', 'inconclusive'}


def tiny_teacher(seed):
    """test_heal.tiny_moge(seed) with the sign of the points head's x, y outputs flipped. The random tiny heads
    otherwise predict a negative focal on these frames, and teacher_eval's K readout (math.log(fx / gt_fx)) then fails
    every frame; a real MoGe-2 focal is positive. Only the frozen heads change; the backbone (the contract's subject)
    is test_heal's."""
    m = TH.tiny_moge(seed)
    out = m.points_head.output_blocks[-1]
    with torch.no_grad():
        out.weight[:2].neg_()
        out.bias[:2].neg_()
    return m


def _cohort_k(tmp_path):
    """test_heal._cohort (2 families; dev_select 3 groups x 2 frames, train 2 groups x 2 frames; train files hold rgb
    ONLY) with pinhole intrinsics `k` added to the dev_select labels, so that the K / Kc readouts score and the common
    mask of `harness analyze` keeps the frames (without k every frame fails K and the common mask is empty)."""
    rng = np.random.default_rng(0)
    k = np.array([[0.8, 0, 0.5], [0, 0.8 * 56 / 42, 0.5], [0, 0, 1.0]])
    recs = []
    for fam in ('ARKitScenes', 'Taskonomy'):
        (tmp_path / fam).mkdir(exist_ok=True)
        for role, (lo, hi), n in (('dev_select', (80, 89), 3), ('train', (0, 79), 2)):
            for g in TH._groups(fam, lo, hi, n):
                for j in range(2):
                    fid = f'{fam[:3]}_{g}_{j}'
                    yy, xx = np.mgrid[0:42, 0:56]
                    depth = (1.0 + 0.05 * yy + 0.03 * xx * (1 + j) + rng.random((42, 56))).astype(np.float32)
                    rgb = np.clip(np.stack([depth * 40, 255 - depth * 30, rng.random((42, 56)) * 255], -1), 0, 255)
                    valid = rng.random(depth.shape) > 0.2
                    labels = {} if role == 'train' else dict(depth=np.where(valid, depth, 0).astype(np.float32),
                                                             valid=valid, k=k)
                    np.savez_compressed(tmp_path / fam / f'{fid}.npz', rgb=rgb.astype(np.uint8), **labels)
                    recs.append(dict(id=fid, dataset=fam, family=fam, group=g, scene=g,
                                     bucket=group_bucket(fam, g, 'vod1'), role=role, split=role,
                                     npz=f'{fam}/{fid}.npz', status='ok'))
    man = tmp_path / 'frames.jsonl'
    man.write_text('\n'.join(json.dumps(r) for r in recs))
    return man


@pytest.fixture()
def cworld(tmp_path, monkeypatch):
    for key in ('HF_HOME', 'TORCH_HOME', 'TMPDIR', 'HF_HUB_OFFLINE', 'RR_CKPT_VITL', 'RR_CKPT_VITB'):
        monkeypatch.setenv(key, 'x')           # harness._env_setup / assets write these; monkeypatch restores them
    for mod in (P, H, HA):
        monkeypatch.setattr(mod, 'USE_ASSETS', False)
    monkeypatch.setattr(P, 'SCRATCH', tmp_path / 'scratch')
    monkeypatch.setattr(P, 'DEFAULT_L', ())
    monkeypatch.setattr(P, 'DEFAULT_B', ())
    monkeypatch.delenv('VOD_DINOV2_L', raising=False)
    monkeypatch.delenv('VOD_DINOV2_B', raising=False)
    monkeypatch.setattr(TE, 'DUMP_ROOT', tmp_path / 'dumps')
    monkeypatch.setattr(TE, 'mac_memory', lambda: (100.0, 50))
    monkeypatch.setattr(P, 'mac_memory', lambda: (100.0, 50))
    man = _cohort_k(tmp_path)
    (tmp_path / 'exp').mkdir()
    # --- the faked weight loading: tiny checkpoint files, their records, and the loader --------------------------
    recs, loads = {}, []
    for key, name in KEYS.items():
        f = tmp_path / f'{name}_tiny.pt'
        torch.save(tiny_teacher(SEEDS[name]).state_dict(), f)
        sha = H.sha256_file(f)
        recs[key] = dict(path=str(f), sha256=sha, expected_sha256=sha, source='test: fake teacher_eval.resolve_weights')

    def fake_resolve_weights(model, weights, expect):
        assert weights is None and expect == 'pinned', (model, weights, expect)    # the live-run call form
        return dict(recs[model])

    def fake_load_moge2(name, device='cpu', verify=False):
        m = TH.tiny_moge(99)                    # same tiny architecture, other weights: the file must overwrite them
        key = {v: k for k, v in KEYS.items()}[name]
        m.load_state_dict(torch.load(recs[key]['path'], map_location='cpu', weights_only=True), strict=True)
        loads.append((name, str(device)))
        m = m.to(device).eval()
        return m, dict(name=name, path=recs[key]['path'], params=sum(p.numel() for p in m.parameters()), sha256=None)

    monkeypatch.setattr(TE, 'resolve_weights', fake_resolve_weights)
    monkeypatch.setattr(ma, 'load_moge2', fake_load_moge2)
    return dict(tmp=tmp_path, man=man, exp=tmp_path / 'exp', recs=recs, loads=loads)


PLANS = {   # the two E018 width rows E017's width arm can be (Amendment 15): W-bc (E014's plan) and W-ridge
    'bc': ('--criteria', 'act,flap'),                                       # bias-comp default 'both': + and +bc
    'ridge': ('--criteria', 'flap,obs', '--bias-comp', 'ridge', '--ridge-grid', '1e-4,1e-2,inf'),
}


def _width_plan(w, kind):
    """A real `harness plan` (E014's W-bc plan or E018's W-ridge plan) on the tiny teacher. The plan command refuses a
    non-ViT-L teacher it loads itself (require_vitl), so the tiny teacher is injected through execute's `models` (as
    in test_harness / test_heal); its trunk identity is then 'injected:<backbone sha256>', which heal accepts as its
    trunk_sha256. The plan is an input of the contract, not part of it."""
    root = w['tmp'] / 'hplans'
    argv = ['plan', '--manifest', str(w['man']), '--tokens', str(TOK), '--device', 'cpu', '--n-images', '4',
            '--pool', '4', '--fid-n-images', '4', '--keep', str(TH.W_KEEP), '--allocations', 'uniform,global',
            '--exp-id', 'VOD-E918', '--name', f'wplan_{kind}', '--experiments-root', str(root), '--scratch',
            str(root / 'scratch'), '--min-free-pct', '-1', '--max-swap-growth-mib', '-1', *PLANS[kind]]
    model = tiny_teacher(SEEDS['moge2_vitl'])
    assert HA.execute(HA.build_parser().parse_args(argv), argv, {'vitl': model}) == 0
    d = root / f'VOD-E918_wplan_{kind}'
    assert json.loads((d / 'environment.json').read_text())['teacher']['identity'] == \
        f'injected:{HA.backbone_digest(model.encoder.backbone)}'
    return d


def _csv(path):
    with Path(path).open() as fh:
        return list(csv.DictReader(fh))


def _check_arm(w, d: Path, kind: str) -> dict:
    """The heal run `d` (exit 0 already checked) read u0000 and u0002 and both controls through the real harness, with
    every identity recorded. Returns {label: identity.json} of its two reads."""
    s = json.loads((d / 'summary.json').read_text())
    assert s['status'] == 'complete', s.get('error')
    name, code = d.name, HA.code_identity()
    vitl_sha, vitb_sha = w['recs']['vitl']['sha256'], w['recs']['vitb']['sha256']
    reads = [f'{name}@u0000', f'{name}@u0002']
    want = ['controls:vitb', 'controls:vitl'] + reads
    rows = {r['label']: r for r in s['harness_reads']['rows']}
    assert sorted(rows) == sorted(want) and all(rows[k]['status'] == 'complete' for k in want), rows
    assert s['harness_reads']['csv'] == str(d / H.HARNESS_CSV) and s['harness_reads']['dir'] == str(d / H.HARNESS_DIR)
    csv_rows = _csv(d / H.HARNESS_CSV)
    assert sorted(r['label'] for r in csv_rows) == sorted(want) and all(r['error'] in ('', None) for r in csv_rows)
    # heal passed dump_root (a harness ROW_OPTION): this arm's dumps are its own, so a second arm never collides
    assert s['harness_reads']['row_options']['controls'] == s['harness_reads']['row_options']['read_backbone'] == \
        dict(dump_root=str(w['tmp'] / 'dumps' / 'heal' / name))
    for sub in ('L20_dev', 'B20_dev', f'{name}@u0000_dev', f'{name}@u0002_dev'):
        dump = w['tmp'] / 'dumps' / 'heal' / name / f'{H.HARNESS_DIR}__{sub}'
        assert dump.is_dir() and any(dump.iterdir()), dump
    # controls: real controls(); vitl = the teacher heal loaded through load_teacher (pinned record), vitb loaded by
    # teacher_eval from its own pin (through the faked loader); same code identity as the reads
    for key, sub in (('vitl', 'L20_dev'), ('vitb', 'B20_dev')):
        rd = d / H.HARNESS_DIR / sub
        assert Path(rows[f'controls:{key}']['row_dir']) == rd
        idj = json.loads((rd / 'identity.json').read_text())
        assert idj['api'] == 'harness.controls' and idj['label'] == key and idj['code'] == code
        assert idj['teacher'] == (f'sha256:{vitl_sha}' if key == 'vitl' else
                                  'teacher_eval resolve_weights (pinned sha256)')
        assert idj['registered'] is False and idj['deviations'] == [f'tokens {TOK} != {HA.TOKENS}']
        assert HA.row_code_identity(rd) == code and HA._row_status(rd) == 'complete'
        assert {r['model'] for r in _csv(rd / 'per_image.csv')} == {key}
        if key == 'vitb':
            assert json.loads((rd / 'environment.json').read_text())['weights']['sha256'] == vitb_sha
    ckpts = {r['path']: r for r in _csv(d / 'checkpoints.csv')}
    out = {}
    for lab, upd in zip(reads, (0, 2)):
        rd = Path(rows[lab]['row_dir'])
        assert rd == d / H.HARNESS_DIR / f'{lab}_dev'
        idj = json.loads((rd / 'identity.json').read_text())
        ident = idj['identity']
        assert idj['api'] == 'harness.read_backbone' and idj['label'] == lab and idj['restored'] is True
        assert idj['code'] == code and HA.row_code_identity(rd) == code and HA._row_status(rd) == 'complete'
        assert idj['teacher'] == f'sha256:{vitl_sha}'       # load_teacher(device): the pinned record, not 'injected:'
        assert idj['registered'] is False and idj['deviations'] == [f'tokens {TOK} != {HA.TOKENS}']
        assert idj['row_identity']['student_sha256'] == idj['student_sha256'] and len(idj['student_sha256']) == 64
        assert idj['row_identity']['identity'] == ident
        assert ident['experiment'] == name and ident['update'] == upd and ident['trunk_source'] == 'moge-vitl'
        assert ident['teacher_weights_sha256'] == vitl_sha and ident['vodepth_sha256'] == code
        assert ident['trunk_sha256'] == s['trunk_source']['trunk_sha256'] and len(ident['trunk_sha256']) == 64
        assert ident['backbone_params'] == idj['student']['params']
        assert ident['ckpt_sha256'] and rows[lab]['ckpt_sha256'] == ident['ckpt_sha256']
        assert H.sha256_file(Path(ident['ckpt'])) == ident['ckpt_sha256']
        assert ckpts[ident['ckpt']]['sha256'] == ident['ckpt_sha256'] and Path(ident['ckpt']).name == f'u{upd:04d}.pt'
        if kind == 'W':
            assert ident['width_plan_digest'] and ident['stats_sha256'] is None
        else:
            assert ident['stats_sha256'] == s['whiten']['stats_sha256'] and ident['width_plan_digest'] is None
        assert {r['model'] for r in _csv(rd / 'per_image.csv')} == {lab}
        assert sum(r['mode'] == 'U' and r['status'] == 'ok' for r in _csv(rd / 'per_image.csv')) == \
            int(rows[lab]['n_ok']) > 0
        out[lab] = idj
    assert out[reads[0]]['student_sha256'] != out[reads[1]]['student_sha256']     # two updates moved the student
    # the reads scored the student inside the teacher (not the teacher itself): every read differs from the vitl
    # control on most frames, and the u0002 read from the u0000 read
    raw = {lab: {(r['id'], r['mode']): r['raw_absrel'] for r in _csv(Path(rows[lab]['row_dir']) / 'per_image.csv')}
           for lab in reads + ['controls:vitl']}
    assert all(raw[lab].keys() == raw['controls:vitl'].keys() and len(raw[lab]) == 36 for lab in reads)
    for a, b in ((reads[0], 'controls:vitl'), (reads[1], 'controls:vitl'), (reads[1], reads[0])):
        assert sum(raw[a][k] != raw[b][k] for k in raw[b]) >= 18, (a, b)
    return out


_CONTRACT = {n: getattr(HA, n) for n in ('load_teacher', 'teacher_backbone', 'read_backbone', 'controls')}
_TIMING = {'forward_s', 'readout_s', 'rss_max', 'mps_current_peak', 'mps_driver_peak', 'model'}


def _analyze(w, name, rows, controls, h17, *extra):
    out = w['tmp'] / name
    argv = ['analyze', '--rows', ','.join(str(r) for r in rows), '--controls', str(controls), '--h17', h17,
            '--h17-early', 'u0000', '--out', str(out), '--draws', '400', *extra]
    assert HA.main(len(argv) + 1, 'harness', *argv) == 0
    s = json.loads((out / 'summary.json').read_text())
    assert s['status'] == 'complete', s['result'].get('error')
    return s['result'], out


@pytest.mark.parametrize('wkind, tie', [('bc', 'meanC'), ('ridge', 'ps')])
def test_e017_heal_arms_read_through_the_real_harness_contract_and_analyze_h17(cworld, wkind, tie):
    """Tied arm (F9 i3split+w, tie metric `tie`) then width arm (the harness W-bc or W-ridge plan, LoRA rank matched to
    the tied arm's trainable count, as Amendment 15 registers), each `heal run --trunk-source moge-vitl --updates 2
    --reads 0,2 --harness-reads --no-probe-reads`, then `harness analyze --rows <T reads>,<W reads> --controls <T reads>
    --h17 W@u0002,T@u0002 --h17-early u0000` and, per arm, the single-run template `--rows <exp>/harness_reads
    --controls <exp>/harness_reads`: rows exist, every identity is recorded, the H17 verdict strings are produced."""
    w = cworld
    assert all(getattr(HA, n) is f for n, f in _CONTRACT.items())      # the real contract, nothing swapped in
    plan_dir = _width_plan(w, wkind)
    common = ('--updates', '2', '--reads', '0,2', '--harness-reads', '--no-probe-reads')
    rc_t, d_t = TH._mheal(w, 'VOD-E917_T', '--layout', 'F9', '--rank', '2', '--init', 'aligned+split', '--whiten', 'on',
                          '--stats-images', '4', *(('--tie-metric', tie) if tie != 'meanC' else ()), *common)
    assert rc_t == 0, json.loads((d_t / 'summary.json').read_text()).get('error')
    tied_trainable = json.loads((d_t / 'summary.json').read_text())['model']['trainable']
    rc_w, d_w = TH._mheal(w, 'VOD-E917_W', '--layout', 'W', '--width-plan', str(plan_dir), '--match-trainable',
                          str(tied_trainable), *common)
    assert rc_w == 0, json.loads((d_w / 'summary.json').read_text()).get('error')
    sw = json.loads((d_w / 'summary.json').read_text())
    mt = sw['model']['width']['match_trainable']
    assert mt['target'] == tied_trainable and sw['model']['trainable'] == mt['trainable'] <= tied_trainable
    assert sw['rank'] == mt['rank'] >= 1 and sw['rank_argument'] == '64'     # the trained rank, not --rank
    plan_sel = json.loads((plan_dir / 'summary.json').read_text())['result']['selected']
    assert sw['width_plan']['name'] == plan_sel
    if wkind == 'ridge':        # the compensated fc2 arrays came from the plan's sidecar (widthprune.plan_comp)
        assert sw['width_plan']['comp'] and sw['width_plan']['comp_digest']
    else:
        assert sw['width_plan']['comp'] is None and sw['width_plan']['bias_comp'] is True
    reads = {**_check_arm(w, d_t, 'T'), **_check_arm(w, d_w, 'W')}
    # the teachers came only through the faked loader: per arm, heal's trunk setup and one load_teacher per read
    # point (2), and teacher_eval's own load of the vitb control (once per arm)
    names = [n for n, _ in w['loads']]
    assert names.count('moge2_vitb') == 2 and names.count('moge2_vitl') == 2 * (1 + 2)
    assert all(dev == 'cpu' for _, dev in w['loads'])
    # the two arms' controls (same teacher, same code, scored sequentially) are the same rows
    for sub in ('L20_dev', 'B20_dev'):
        a, b = (_csv(d / H.HARNESS_DIR / sub / 'per_image.csv') for d in (d_t, d_w))
        cols = [c for c in a[0] if c not in _TIMING]
        assert len(a) == len(b) == 36 and [[r[c] for c in cols] for r in a] == [[r[c] for c in cols] for r in b]

    # --- harness analyze over both arms' reads, controls from the tied arm's run ----------------------------------
    ta, wa = f'{d_t.name}@u0002', f'{d_w.name}@u0002'
    res, out = _analyze(w, 'heal_analysis', [d_t / H.HARNESS_DIR, d_w / H.HARNESS_DIR], d_t / H.HARNESS_DIR,
                        f'{wa},{ta}')
    assert res['experiment'] == 'VOD-E017' and res['tokens'] == TOK
    assert sorted(res['subjects']) == sorted(reads)
    src = res['source']
    assert set(src['code_identities']) == set(reads) | {'vitl', 'vitb'}
    assert set(src['code_identities'].values()) == {HA.code_identity()} and src['code_mixed'] is False
    assert sorted(x['label'] for x in src['ignored_ref_rows']) == ['vitb', 'vitb', 'vitl', 'vitl']
    assert sorted(Path(r['path']).parent for r in src['rows'] if r['label'] in ('vitl', 'vitb')) == \
        [d_t / H.HARNESS_DIR / 'B20_dev', d_t / H.HARNESS_DIR / 'L20_dev']
    assert res['common_mask']['excluded_frames'] == 0 and all(r['scored'] == 12 for r in res['runs'])
    h = res['h17']
    assert h['missing'] == [] and h['arms']['A']['final'] == wa and h['arms']['B']['final'] == ta
    assert h['arms']['A']['early'] == f'{d_w.name}@u0000' and h['arms']['B']['zero'] == f'{d_t.name}@u0000'
    assert h['H17a']['verdict'] in {'supported', 'inconclusive'} and {h['H17a']['subject'], h['H17a']['ref']} == {wa, ta}
    assert h['better_arm'] in ('A', 'B') and h['H17a']['point'] is not None
    assert h['H17b']['verdict'] in VERDICTS and h['H17b']['verdict_at_log_1_20'] in VERDICTS
    assert h['H17b']['subject'] == h['H17a']['subject'] and h['H17b']['ref'] == 'vitl'
    assert h['H17c']['verdict'] in VERDICTS
    for arm in ('A', 'B'):
        c = h['H17c']['arms'][arm]
        assert c['verdict'] in VERDICTS and c['point'] is not None and c['slope_log_per_100_updates'] is not None
        assert set(c['levels_vs_L']) == {'zero', 'early', 'final'}
    # tokens 20 != 1200: the analysis is (correctly) not registered, so no route decision is taken
    assert h['registered'] is False and res['settings']['registered'] is False
    assert h['uses'] == ['descriptive only (the analysis is not registered)']
    comp = {(r['subject'], r['ref'], r['mode'], r['metric']): r for r in _csv(out / 'comparisons.csv')}
    for key in [(wa, ta), (wa, f'{d_w.name}@u0000'), (ta, f'{d_t.name}@u0000')] + [(x, 'vitl') for x in reads]:
        assert comp[(*key, 'U', 'raw_absrel')]['status'] == 'ok', key
    report = (out / 'report.txt').read_text()
    assert 'VOD-E017 hypotheses' in report and 'H17a' in report and 'H17c' in report

    # --- the single-run template (H2 build note): --rows <exp>/harness_reads --controls <exp>/harness_reads -------
    for d, mine, other in ((d_t, 'B', d_w), (d_w, 'A', d_t)):
        r1, _ = _analyze(w, f'analysis_{d.name}', [d / H.HARNESS_DIR], d / H.HARNESS_DIR, f'{wa},{ta}')
        h1 = r1['h17']
        assert sorted(r1['subjects']) == sorted(x for x in reads if x.startswith(d.name + '@'))
        assert sorted(x['label'] for x in r1['source']['ignored_ref_rows']) == ['vitb', 'vitl']
        assert sorted(h1['missing']) == sorted([f'{other.name}@u0000', f'{other.name}@u0002'])
        assert h1['H17a']['verdict'] == h1['H17b']['verdict'] == h1['H17c']['verdict'] == 'not_estimable'
        assert h1['better_arm'] is None
        assert h1['H17c']['arms'][mine]['verdict'] in VERDICTS
        assert h1['H17c']['arms'][mine]['point'] == pytest.approx(h['H17c']['arms'][mine]['point'], abs=1e-12)
    # the E017 template without the harness_reads level is refused (heal's exp-dir holds no *_dev row folders)
    with pytest.raises(ValueError, match='not a row folder'):
        HA.resolve_row_dirs(HA.build_parser().parse_args(['analyze', '--rows', str(d_t), '--controls',
                                                          str(d_t / H.HARNESS_DIR)]))
