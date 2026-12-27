"""heal.py layout X (VOD-E030 design: an admitted HYB221 / TB0 student; heal.py docstring "Layout X") on the tiny
synthetic MoGe-2 teacher.

The world is test_scalefit's `sw` (test_headfit's `hw`: tiny cohort, faked weight loading, teacher_eval dumps and memory
readings inside tmp_path, assets off; scalefit's assets off) with the materialize child process replaced by an in-process
call of heal.main (same arguments) and the available-memory precondition at 0 GB. The harness contract (load_teacher,
plan, eval, read_backbone) is the real one: the HYB reference row is a real `harness eval --tied-mlp-plan
--tied-width-plan ... --tied-width-blocks 0` row (test_scalefit._hyb_eval), the TB0 row a real `eval --tied
--tied-width-plan` row. CPU only, no real weights, no download.
Run: source /Users/Shared/Code/Globals/globalEnv/bin/activate && python -m pytest
     research_reset/vodepth/tests/test_heal_x.py -q
"""
import csv
import gc
import hashlib
import json
import shutil
import sys
import weakref
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_heal as TH  # noqa: E402  (tiny models, the heal CLI helpers; no tests imported)
import test_headfit as THF  # noqa: E402  (plans on the tiny teacher)
import test_scalefit as TSF  # noqa: E402  (the HYB composed file and eval row helpers)
from test_headfit import hw  # noqa: E402,F401  (fixture)
from test_scalefit import sw  # noqa: E402,F401  (fixture)
from research_reset.vodepth import harness as HA  # noqa: E402
from research_reset.vodepth import headfit as HF  # noqa: E402
from research_reset.vodepth import heal as H  # noqa: E402
from research_reset.vodepth import scalefit as SF  # noqa: E402
from research_reset.vodepth import tying as T  # noqa: E402

TOK = TSF.TOK
SEEDS = TSF.SEEDS
WNAME = 'Wobs-uniform+ridge'            # keep 64 in every block of the ridge plan (test_scalefit's HYB world)
EXPERIMENTS = Path('/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/campaigns/v5_macos_20261216/'
                   'experiments')


@pytest.fixture()
def xw(sw, monkeypatch):  # noqa: F811
    """sw + the materialize child as an in-process heal.main call (argument list recorded) + no memory floor."""
    monkeypatch.setattr(H, 'X_MIN_AVAIL_GB', 0.0)
    calls = []

    def child(argv, log):
        calls.append(list(argv))
        return H.main(0, 'heal', *argv)
    monkeypatch.setattr(H, 'materialize_child', child)
    return dict(sw, child_calls=calls)


def _summary(d):
    return json.loads((Path(d) / 'summary.json').read_text())


def _csv(path):
    with Path(path).open() as fh:
        return list(csv.DictReader(fh))


def _hyb(w, monkeypatch):
    """The tiny HYB world: the ridge width plan, the composed file with the width credit, the real eval rows (HYB+wb0,
    the W row of another backbone), the registration constants pointed at the tiny inputs (as test_scalefit's HYB
    test: the subject records no deviation). Returns dict(spec, ref, ref_w, rplan, cap, tspec, n, label, model)."""
    rplan = THF._plan(w, 'ridge', keep=TSF.HYB_KEEP)
    model = THF.tiny_teacher_n(SEEDS['moge2_vitl'])
    cut = TSF._hyb_cut(model)
    cap = w['tmp'] / 'cap.json'
    tspec, n = TSF._hyb_composed(cap, model, credit=cut)
    res = TSF._hyb_eval(w, rplan, WNAME, cap)
    hrow = next(r for r in res['rows'] if HA.MLP_PLAN_PREFIX in r['label'])
    wrow = next(r for r in res['rows'] if not r['label'].startswith('vitl-F9'))
    ref = Path(hrow['per_image']).parent
    href = json.loads((ref / 'harness_row.json').read_text())['identity']
    monkeypatch.setattr(SF, 'HYB221_COMPOSED_SHA256', T.sha256_file(cap))
    monkeypatch.setattr(SF, 'HYB221_STATS_IDS_SHA256', href['stats_ids_sha256'])
    monkeypatch.setattr(SF, 'HYB221_SPLIT_SHA256', href['hyb_ridge']['split_sha256'])
    monkeypatch.setattr(HA, 'E018_WRIDGE_PLAN_SHA256', href['width_plan_sha256'])
    monkeypatch.setattr(HA, 'E018_WRIDGE_PLAN_NAME', WNAME)
    monkeypatch.setattr(HA, 'WF_PS_MAP_DEFAULT_RANK', 2)
    return dict(spec=f'tied:{rplan}:ps:rank=2:mlp={cap}:wplan={rplan}:wname={WNAME}:wblocks=0', ref=ref,
                ref_w=Path(wrow['per_image']).parent, rplan=rplan, cap=cap, tspec=tspec, n=n - cut,
                label=hrow['label'], model=model, href=href)


def _xrun(w, name, spec, ref, *extra, updates=3, reads='0,3'):
    return TH._mheal(w, name, '--layout', 'X', '--student-spec', str(spec), '--student-ref', str(ref),
                     '--objective', 'heads', '--harness-reads', '--no-probe-reads', '--updates', str(updates),
                     '--reads', reads, *extra)


def _ckpt(w, name, fname):
    return torch.load(str(w['tmp'] / 'ckpt' / name / fname), map_location='cpu', weights_only=True)


def _u_row(d, u):
    return Path(d) / H.HARNESS_DIR / f'{Path(d).name}@u{u:04d}_dev'


def test_hyb_student_u0_read_is_the_eval_hyb_row_and_resume_is_bit_exact(xw, monkeypatch):
    """The strongest check. heal run --layout X on the HYB subject: materialize (child) admits the base (G-A: the
    eval row's backbone sha256), x_assemble rebuilds it bit for bit (G-A', G-S), the u0 harness read equals the real
    `harness eval --tied-mlp-plan --tied-width-plan --tied-width-blocks 0` row in every scored column (G-B, and
    scalefit.compare_rows here), training runs 3 updates. A second run interrupted after 2 updates and resumed for the
    3rd (build_hyb and the child patched to raise: resume never rebuilds) ends bit for bit where the straight run ends
    (trainable tensors, AdamW state, u3 read)."""
    w = xw
    hy = _hyb(w, monkeypatch)
    rc, d = _xrun(w, 'VOD-E9X1_hyb', hy['spec'], hy['ref'], '--adapter-rank', '2')
    s = _summary(d)
    assert rc == 0 and s['status'] == 'complete', s.get('error')
    x = s['model']['x']
    assert x['admission']['passed'] is True and x['admission']['compare']['identical'] is True
    cmp = SF.compare_rows(_u_row(d, 0), hy['ref'])
    assert cmp['identical'] and cmp['keys_equal'] and cmp['columns_equal'] and cmp['n_a'] > 0
    href = json.loads((hy['ref'] / 'harness_row.json').read_text())['identity']
    rid = json.loads((_u_row(d, 0) / 'identity.json').read_text())
    assert rid['student_sha256'] == href['backbone_sha256'] == x['base']['backbone_sha256']
    assert x['checks']['assembled']['gs']['bit_equal'] is True and x['checks']['assembled']['passed'] is True
    assert x['base']['backbone_params'] == hy['n'] and rid['identity']['backbone_params'] == hy['n']
    assert len(w['child_calls']) == 1 and w['child_calls'][0][0] == 'materialize'
    gcr = s['grad_check']           # heal's own device-vs-CPU check on the heads objective: no head / final-norm grad
    assert gcr['passed'] and gcr['heads']['passed'] and gcr['heads']['head_or_final_norm_grads'] == dict(device=0, cpu=0)
    # after training the export changes (adapters folded, ties kept) but keeps the count
    rid3 = json.loads((_u_row(d, 3) / 'identity.json').read_text())
    assert rid3['student_sha256'] != rid['student_sha256'] and rid3['identity']['backbone_params'] == hy['n']
    # 2 updates, interrupted, then --resume for the 3rd: bit for bit the straight run; nothing is rebuilt
    rc2, d2 = _xrun(w, 'VOD-E9X2_hyb', hy['spec'], hy['ref'], '--adapter-rank', '2', '--stop-after-updates', '2')
    assert rc2 == 130 and _summary(d2)['status'] == 'interrupted' and _summary(d2)['updates_done'] == 2

    def boom(*a, **k):
        raise AssertionError('resume rebuilt the base')
    monkeypatch.setattr(SF, 'build_hyb', boom)
    monkeypatch.setattr(H, 'materialize_child', boom)
    rc3, _ = _xrun(w, 'VOD-E9X2_hyb', hy['spec'], hy['ref'], '--adapter-rank', '2', '--resume')
    s3 = _summary(d2)
    assert rc3 == 0 and s3['status'] == 'complete', s3.get('error')
    a, b = _ckpt(w, 'VOD-E9X1_hyb', 'u0003.pt'), _ckpt(w, 'VOD-E9X2_hyb', 'u0003.pt')
    assert set(a['trainable']) == set(b['trainable'])
    assert all(torch.equal(a['trainable'][k], b['trainable'][k]) for k in a['trainable'])
    la, lb = _ckpt(w, 'VOD-E9X1_hyb', 'latest.pt'), _ckpt(w, 'VOD-E9X2_hyb', 'latest.pt')
    sa, sb = la['optimizer']['state'], lb['optimizer']['state']
    assert set(sa) == set(sb) and all(torch.equal(sa[k][f], sb[k][f]) for k in sa for f in ('exp_avg', 'exp_avg_sq'))
    assert json.loads((_u_row(d2, 3) / 'identity.json').read_text())['student_sha256'] == rid3['student_sha256']
    assert SF.compare_rows(_u_row(d, 3), _u_row(d2, 3))['identical']


def _capture(monkeypatch):
    """The Healer of the next runs, kept after build_x (the student as assembled, with its adapters)."""
    got = []
    orig = H.Healer.build_x

    def wrap(self, ln_fix):
        orig(self, ln_fix)
        got.append(self)
    monkeypatch.setattr(H.Healer, 'build_x', wrap)
    return got


def _taps(student, x):
    return [t.detach() for t in student(x)]


def _export_taps(bb, taps, x):
    h, out = bb.prepare_tokens_with_masks(x), []
    for i, blk in enumerate(bb.blocks):
        h = blk(h)
        if i + 1 in taps:
            out.append(h.detach())
    return out


def _bad_row(ref, dst):
    """A copy of a row whose one scored cell (oracle_absrel of the first ok frame) differs (test_scalefit's)."""
    shutil.copytree(ref, dst)
    rows = _csv(dst / 'per_image.csv')
    k = next(i for i, x in enumerate(rows) if x['status'] == 'ok')
    rows[k]['oracle_absrel'] = repr(float(rows[k]['oracle_absrel']) * (1 + 1e-9))
    with (dst / 'per_image.csv').open('w', newline='') as fh:
        wr = csv.DictWriter(fh, list(rows[0]), lineterminator='\n')
        wr.writeheader()
        wr.writerows(rows)
    return dst


def test_layout_x_refusals_come_before_anything_is_written_or_loaded(xw, monkeypatch):
    """Every refusal of layout X (check_x_args, in main) raises before the experiment directory exists, the child runs
    or a model is loaded; the X options are refused with every other layout."""
    w = xw
    hy = _hyb(w, monkeypatch)
    loads = []
    monkeypatch.setattr(HA, 'load_teacher', lambda *a, **k: loads.append(1))
    norow = w['tmp'] / 'norow'
    norow.mkdir()
    (norow / 'per_image.csv').write_text('id\n')
    F_ = H.x_spec_info(hy['spec'], TOK, w['man'], 'cpu')['counts']['F']
    spec, ref = ('--student-spec', hy['spec']), ('--student-ref', str(hy['ref']))
    heads = ('--objective', 'heads', '--harness-reads', '--no-probe-reads', '--reads', '0,2')
    X = ('--layout', 'X')
    cases = [(('--layout', 'F9', *spec), 'applies to --layout X only'),
             (('--layout', 'W', '--adapter-rank', '1'), 'applies to --layout X only'),
             (('--rebuild-base',), 'applies to --layout X only'),
             ((*X, *ref, *heads, '--adapter-rank', '1'), 'needs --student-spec'),
             ((*X, *spec, *heads, '--adapter-rank', '1'), 'needs --student-ref'),
             ((*X, *spec, *ref, *heads, '--adapter-rank', '1', '--trunk-source', 'dinov2'), 'moge-vitl'),
             ((*X, *spec, *ref, '--harness-reads', '--reads', '0,2', '--adapter-rank', '1'), 'objective heads only'),
             ((*X, *spec, *ref, '--objective', 'heads', '--reads', '0,2', '--adapter-rank', '1'), 'harness-reads'),
             ((*X, *spec, *ref, *heads, '--reads', '2,4', '--adapter-rank', '1'), 'read at update 0'),
             ((*X, *spec, *ref, *heads, '--adapter-rank', '1', '--rank', '2'), '--rank does not apply'),
             ((*X, *spec, *ref, *heads, '--adapter-rank', '1', '--whiten', 'on'), '--whiten does not apply'),
             ((*X, *spec, *ref, *heads, '--adapter-rank', '1', '--tie-metric', 'ps'), '--tie-metric does not'),
             ((*X, *spec, *ref, *heads, '--adapter-rank', '1', '--drops', '2'), '--drops does not apply'),
             ((*X, *spec, *ref, *heads), 'exactly one of'),
             ((*X, *spec, *ref, *heads, '--adapter-rank', '1', '--match-trainable', str(10 ** 9)), 'exactly one of'),
             ((*X, *spec, *ref, *heads, '--adapter-rank', '-1'), 'must be >= 0'),
             ((*X, '--student-spec', f'tied:{hy["rplan"]}:ps:rank=2', *ref, *heads, '--adapter-rank', '1'),
              'needs admission'),
             ((*X, *spec, '--student-ref', str(norow), *heads, '--adapter-rank', '1'), 'no backbone sha256'),
             ((*X, *spec, '--student-ref', str(w['tmp']), *heads, '--adapter-rank', '1'), 'not a row directory'),
             ((*X, *spec, *ref, *heads, '--match-trainable', str(F_ - 1)), f'< F = {F_:,}')]
    for i, (extra, why) in enumerate(cases):
        with pytest.raises(SystemExit, match=why):
            TH._mheal(w, f'VOD-E9XR{i}', *extra)
        assert not (w['exp'] / f'VOD-E9XR{i}').exists(), extra
    assert loads == [] and w['child_calls'] == [] and not (w['tmp'] / 'ckpt').exists()


def test_x_counts_by_hand_and_the_adapter_rank_rule(sw):  # noqa: F811
    """x_counts on the tiny HYB spec (d 64, MLP 256; pairs (1, 2) kappa 192, fc2 untied and (3, 4) kappa 224, fc1
    untied; block 0 spliced to 64), counted by hand, and the --match-trainable rule at r, r + 1 and N < F."""
    model = THF.tiny_teacher_n(SEEDS['moge2_vitl'])
    spec, _ = TSF._hyb_composed(sw['tmp'] / 'cap.json', model)
    c = H.x_counts(spec, 64, 256, {0: 64})
    # tie LoRA, r (in + out) per application: (1, 2) qkv r1 256 + proj r2 256 + fc1 r1 (192 + 64) + fc2 untied 0;
    # (3, 4) qkv r2 512 + proj r2 256 + fc1 untied 0 + fc2 r3 (224 + 64) 3 = 864
    assert c['tie_lora'] == 2 * (256 + 256 + 256) + 2 * (512 + 256 + 864) == 4800
    assert c['tie_lora'] == sum(T.spec_lora_params(spec, 64, 256).values())
    # vectors 11 d + h per application (qkv bias 3d, proj d, fc1 h, fc2 d, norms 4d, LayerScale 2d)
    assert c['vectors'] == 2 * (704 + 192) + 2 * (704 + 224) + (704 + 64) == 4416 and c['F'] == 9216
    assert [(s['block'], s['matrix'], s['out'], s['inp']) for s in c['sites']] == [
        (0, 'fc1', 64, 64), (0, 'fc2', 64, 64), (1, 'fc2', 64, 192), (2, 'fc2', 64, 192), (3, 'fc1', 224, 64),
        (4, 'fc1', 224, 64)]
    assert c['P'] == 128 + 128 + 256 + 256 + 288 + 288 == 1344
    assert c['positions'] == [0, 1, 2, 3, 4] and c['spliced'] == [0] and c['tied_applications'] == 4
    for n, r in ((9216 + 2 * 1344, 2), (9216 + 3 * 1344 - 1, 2), (9216 + 3 * 1344, 3), (9216, 0)):
        z = H.x_adapter_rank(c, None, n)
        assert z['rank'] == r and z['trainable'] == 9216 + r * 1344 <= n < z['next_trainable']
    with pytest.raises(ValueError, match='< F = 9,216'):
        H.x_adapter_rank(c, None, 9215)
    assert H.x_adapter_rank(c, 5, None)['trainable'] == 9216 + 5 * 1344
    assert H.x_adapter_rank(dict(c, P=0), None, 10 ** 6)['rank'] == 0


@pytest.mark.skipif(not (EXPERIMENTS / 'VOD-E024_composed_cap' / 'composed.json').is_file(),
                    reason='the campaign records (VOD-E014 / E018 / E020 / E024) are not on this machine')
def test_x_counts_on_the_recorded_hyb221_and_tb0_specs():
    """Read-only, no model: the recorded HYB221 / TB0 subjects (E030 design) give F, P and the rank of b1's
    trainable count 27,965,440 (VOD-E024 / design_final): HYB221 F 18,542,080, P 80,896, r 116 (27,926,016; r 117
    28,006,912); TB0 F 27,977,216 > N: --match-trainable refused, --adapter-rank 0."""
    hyb = (f'tied:{EXPERIMENTS}/VOD-E018_wridge_plan:ps:mlp={EXPERIMENTS}/VOD-E024_composed_cap/composed.json:'
           f'wplan={EXPERIMENTS}/VOD-E018_wridge_plan:wname=Wobs-global+ridge:wblocks=0')
    tb0 = (f'tied:{EXPERIMENTS}/VOD-E014_harness_plan:ps:map={EXPERIMENTS}/VOD-E020_wf_ps/rank_map.json:'
           f'wplan={EXPERIMENTS}/VOD-E018_wridge_plan:wname=Wobs-global+ridge:wblocks=0')
    h = H.x_spec_info(hyb, 1200, 'unused', 'cpu')
    c = h['counts']
    assert h['role'] == 'HYB' and h['keep'] == {0: 512} and c['tied_applications'] == 18
    assert (c['F'], c['P'], c['tie_lora']) == (18_542_080, 80_896, 18_272_256)
    z = H.x_adapter_rank(c, None, 27_965_440)
    assert (z['rank'], z['trainable'], z['next_trainable']) == (116, 27_926_016, 28_006_912)
    sites = [f'{s["block"]}.{s["matrix"]}' for s in c['sites']]
    assert sites == ['0.fc1', '0.fc2'] + [f'{k}.fc2' for k in range(5, 13)] + [
        f'{k}.{m}' for k in range(13, 19) for m in ('fc1', 'fc2')]
    t = H.x_spec_info(tb0, 1200, 'unused', 'cpu')
    assert t['role'] == 'TB0' and t['counts']['F'] == 27_977_216 and t['counts']['P'] == 3072
    with pytest.raises(ValueError, match='< F = 27,977,216'):
        H.x_adapter_rank(t['counts'], None, 27_965_440)


def test_u0_student_is_the_admitted_base_and_its_adapters_start_inert(xw, monkeypatch):
    """--updates 0: the assembled HYB student (G-A', G-S bit-equal) with rank-2 adapters on the six x_counts sites,
    A drawn in site order from one float64 generator seeded by --seed, B = 0: its forward equals the export's, the
    export is the admitted base byte for byte (fold skipped), dL/dA = 0 while dL/dB != 0, every gradient lands in the
    trainable set; the spliced block's matrices are 'untied' and frozen; the checkpoint meta and base cache refusals."""
    w = xw
    hy = _hyb(w, monkeypatch)
    got = _capture(monkeypatch)
    rc, d = _xrun(w, 'VOD-E9X3_u0', hy['spec'], hy['ref'], '--adapter-rank', '2', '--seed', '7', updates=0,
                  reads='0')
    s = _summary(d)
    assert rc == 0 and s['status'] == 'complete', s.get('error')
    h = got[-1]
    st = h.student
    assert isinstance(st, H.HybTrunk) and H.tied_positions(st) == [0, 1, 2, 3, 4] and st.spliced == (0,)
    kinds = H.param_kinds(st)
    for m in T.MATRICES:
        p = T._linear(st.apps[0], m).shared_weight
        name = next(n for n, q in st.named_parameters() if q is p)
        assert kinds[name] == 'untied' and not p.requires_grad
    ads = [(i, m, T._linear(st.apps[i], m)) for i in range(6) for m in ('fc1', 'fc2')
           if isinstance(T._linear(st.apps[i], m), H.AdapterLinear)]
    assert [(i, m) for i, m, _ in ads] == [(0, 'fc1'), (0, 'fc2'), (1, 'fc2'), (2, 'fc2'), (3, 'fc1'), (4, 'fc1')]
    g = torch.Generator().manual_seed(7)
    for i, m, mod in ads:
        n_in = mod.shared_weight.shape[1]
        a = ((torch.rand(2, n_in, generator=g, dtype=torch.float64) * 2 - 1) / n_in ** 0.5).to(mod.lora_A.dtype)
        assert torch.equal(mod.lora_A, a) and not mod.lora_B.any() and mod.scale == 1.0
        assert mod.lora_A.requires_grad and mod.lora_B.requires_grad and not mod.shared_weight.requires_grad
        assert torch.equal(H._x_weight(mod), mod.shared_weight)            # B = 0: fold skipped, W's bytes
    bb = H.export_x(st)
    assert HA.backbone_digest(bb) == hy['href']['backbone_sha256'] == s['model']['x']['base']['backbone_sha256']
    assert sum(p.numel() for p in bb.parameters()) == hy['n']
    assert type(bb.blocks[0].mlp.fc1) is torch.nn.Linear and type(bb.blocks[1].mlp.fc2) is T.TiedLinear
    x = TH.image(3, dtype=next(st.parameters()).dtype)
    a_, b_ = _taps(st, x), _export_taps(bb, st.taps, x)
    assert all(torch.equal(u, v) for u, v in zip(a_, b_))
    st.zero_grad(set_to_none=True)
    sum((t.float() ** 2).mean() for t in st(x)).backward()
    trainable = {n for n, p in st.named_parameters() if p.requires_grad}
    assert {n for n, p in st.named_parameters() if p.grad is not None} <= trainable
    assert all(not mod.lora_A.grad.any() and mod.lora_B.grad.abs().sum() > 0 for _, _, mod in ads)
    st.zero_grad(set_to_none=True)
    # checkpoint meta: another trainable-name order, or trained without a recorded G-B, is refused
    meta = dict(h.x_meta(), update=0)
    h.x_check_meta(meta, 'm')
    with pytest.raises(ValueError, match='x_trainable_names_sha256'):
        h.x_check_meta(dict(meta, x_trainable_names_sha256='0' * 64), 'm')
    with pytest.raises(ValueError, match='x_adapter_rank'):
        h.x_check_meta(dict(meta, x_adapter_rank=3), 'm')
    with pytest.raises(ValueError, match='without a recorded G-B'):
        h.x_check_meta(dict(meta, update=1, x_admission=None), 'm')
    # the base cache: strict assembly, the recorded tie groups and scale, the file sha256
    jpath, pt = d / H.X_BASE_DIR / H.X_BASE_JSON, w['tmp'] / 'ckpt' / d.name / H.X_BASE_FILE
    rec = json.loads(jpath.read_text())
    state = torch.load(str(pt), map_location='cpu', weights_only=True)['state']
    ok = H.x_assemble(h.base, state, rec, h.spec)
    assert HA.backbone_digest(H.export_x(ok)) == rec['backbone_sha256']
    with pytest.raises(ValueError, match='no tensor'):      # a recorded tie group dropped: its second name has none
        H.x_assemble(h.base, state, dict(rec, tie_groups=rec['tie_groups'][1:]), h.spec)
    a1, a2 = 'blocks.1.norm1.weight', 'blocks.2.norm1.weight'   # a tie group the assembly does not build
    with pytest.raises(ValueError, match='tie groups'):
        H.x_assemble(h.base, {k: v for k, v in state.items() if k != a2},
                     dict(rec, tie_groups=rec['tie_groups'] + [[a1, a2]]), h.spec)
    with pytest.raises(ValueError, match='unused'):
        H.x_assemble(h.base, dict(state, extra=state[a1]), rec, h.spec)
    st1 = json.loads(json.dumps(rec['structure']))
    st1['1']['matrices']['qkv']['scale'] = 2.0
    with pytest.raises(ValueError, match='LoRA scale'):
        H.x_assemble(h.base, state, dict(rec, structure=st1), h.spec)
    k0 = next(iter(state))
    with pytest.raises(ValueError, match='strict load|no tensor'):
        H.x_assemble(h.base, {k: v for k, v in state.items() if k != k0}, rec, h.spec)
    expect = dict(student_spec=hy['spec'], backbone_sha256=rec['backbone_sha256'])
    H.x_load_base(jpath, pt, expect)
    with pytest.raises(ValueError, match='differs from this run'):
        H.x_load_base(jpath, pt, dict(expect, student_spec='other'))
    good = pt.read_bytes()
    pt.write_bytes(good + b'\0')
    with pytest.raises(ValueError, match='sha256'):
        H.x_load_base(jpath, pt, expect)
    pt.write_bytes(good)
    # the MPS LayerNorm fix (CPULayerNorm on every adapted position, block 0 included) leaves the export unchanged
    assert H.apply_ln_fix(st) > 0 and isinstance(st.apps[0].norm1, H.CPULayerNorm)
    bb2 = H.export_x(st)
    assert type(bb2.blocks[0].norm1) is torch.nn.LayerNorm and HA.backbone_digest(bb2) == rec['backbone_sha256']
    assert all(torch.equal(u, v) for u, v in zip(_taps(st, x), _export_taps(bb2, st.taps, x)))


def test_g_a_and_g_b_refuse_before_update_1_and_the_child_releases_the_teacher(xw, monkeypatch):
    """G-A: a reference row of another backbone (the eval's W row): the child exits 3, nothing is cached, the run is
    not_admitted (exit 3) before any model of its own. G-B: a reference row with the same backbone but one scored cell
    changed: the base is admitted and cached, the u0 read differs, the run stops not_admitted before update 1. The
    memory guard and the preconditions stop the child (exit 4 -> stopped); the teacher is released."""
    w = xw
    hy = _hyb(w, monkeypatch)
    refs = []
    real_load = HA.load_teacher

    def load(*a, **k):
        t = real_load(*a, **k)
        refs.append(weakref.ref(t))
        return t
    monkeypatch.setattr(HA, 'load_teacher', load)
    rc, d = _xrun(w, 'VOD-E9X4_ga', hy['spec'], hy['ref_w'], '--adapter-rank', '1')
    s, m = _summary(d), json.loads((d / 'base' / 'materialize.json').read_text())
    assert rc == 3 and s['status'] == 'not_admitted' and 'G-A' in s['stops'][-1]['message']
    assert m['status'] == 'not_admitted' and m['exit_code'] == 3 and m['ga']['passed'] is False
    assert not (d / 'base' / H.X_BASE_JSON).exists() and not (w['tmp'] / 'ckpt' / d.name / H.X_BASE_FILE).exists()
    assert not (d / 'train_log.csv').exists() or not _csv(d / 'train_log.csv')
    gc.collect()
    assert refs and all(r() is None for r in refs)
    bad = _bad_row(hy['ref'], w['tmp'] / 'badref')
    rc, d = _xrun(w, 'VOD-E9X5_gb', hy['spec'], bad, '--adapter-rank', '1')
    s = _summary(d)
    adm = json.loads((d / H.X_ADMISSION_FILE).read_text())
    assert rc == 3 and s['status'] == 'not_admitted' and s['updates_done'] == 0
    assert adm['passed'] is False and adm['compare']['mismatched_columns'] == {'oracle_absrel': 1}
    assert not (w['tmp'] / 'ckpt' / d.name / 'u0001.pt').exists() and (d / 'base' / H.X_BASE_JSON).is_file()
    assert all(int(r['update']) == 0 for r in _csv(d / 'checkpoints.csv'))
    # the memory guard inside the child (after the teacher is loaded) and the memory precondition (before)
    n = len(refs)
    rc, d = _xrun(w, 'VOD-E9X6_guard', hy['spec'], hy['ref'], '--adapter-rank', '1', '--max-mem-gb', '0.001')
    m = json.loads((d / 'base' / 'materialize.json').read_text())
    assert rc == 3 and _summary(d)['status'] == 'stopped' and m['exit_code'] == 4
    assert m['stop']['where'] == 'teacher loaded' and len(refs) == n + 1
    gc.collect()
    assert all(r() is None for r in refs)
    monkeypatch.setattr(H, 'X_MIN_AVAIL_GB', 1e9)
    rc, d = _xrun(w, 'VOD-E9X7_avail', hy['spec'], hy['ref'], '--adapter-rank', '1')
    m = json.loads((d / 'base' / 'materialize.json').read_text())
    assert rc == 3 and m['exit_code'] == 4 and 'available memory' in m['stop']['message'] and len(refs) == n + 1


def test_tb0_student_rank_0_reproduces_the_eval_tb0_row(xw, monkeypatch):
    """TB0 (tied, no composed MLP, block 0 spliced): --adapter-rank 0 (F only: no adapter module); the u0 read equals
    the real `harness eval --tied --tied-width-plan ... --tied-width-blocks 0` row (G-B); 2 updates train."""
    w = xw
    plan = THF._plan(w, keep=64)
    rplan = THF._plan(w, 'ridge', keep=64)
    root = w['tmp'] / 'heval'
    argv = ['eval', '--manifest', str(w['man']), '--plan', str(plan), '--tokens', str(TOK), '--device', 'cpu',
            '--exp-id', 'VOD-E923', '--name', 'tb0', '--experiments-root', str(root), '--bench-repeats', '0',
            '--memlog', 'off', '--warmup', '0', '--dump-root', str(root / 'dumps'), '--no-controls', '--tied',
            '--tied-rank', '2', '--tied-metrics', 'ps', '--tied-width-plan', f'{rplan}:{WNAME}',
            '--tied-width-blocks', '0']
    assert HA.execute(HA.build_parser().parse_args(argv), argv, {'vitl': THF.tiny_teacher_n(SEEDS['moge2_vitl'])}) == 0
    rows = json.loads((root / 'VOD-E923_tb0' / 'summary.json').read_text())['result']['rows']
    ref = Path(next(r for r in rows if r['label'].endswith('+wb0'))['per_image']).parent
    spec = f'tied:{plan}:ps:rank=2:wplan={rplan}:wname={WNAME}:wblocks=0'
    got = _capture(monkeypatch)
    rc, d = _xrun(w, 'VOD-E9X8_tb0', spec, ref, '--adapter-rank', '0', updates=2, reads='0,2')
    s = _summary(d)
    assert rc == 0 and s['status'] == 'complete', s.get('error')
    x = s['model']['x']
    assert x['role'] == 'TB0' and x['admission']['passed'] is True and x['adapter']['rank'] == 0
    assert s['model']['trainable'] == x['counts']['F'] and x['counts']['P'] == 256
    assert not any(isinstance(mod, H.AdapterLinear) for mod in got[-1].student.modules())
    assert SF.compare_rows(_u_row(d, 0), ref)['identical']


def test_trained_export_folds_adapters_keeps_ties_and_heal_export_matches_the_reads(xw, monkeypatch):
    """After 2 updates: export_x keeps every tie (a pair's shared matrix is one tensor), folds the adapters into their
    private matrices (W + B A), keeps the parameter count and matches the student's forward; `heal export` writes the
    exported state of u0 / u2 with the backbone sha256 of heal's own reads; between u0 and u2 only trainable tensors
    and the adapter-site matrices change."""
    w = xw
    hy = _hyb(w, monkeypatch)
    got = _capture(monkeypatch)
    rc, d = _xrun(w, 'VOD-E9X9_exp', hy['spec'], hy['ref'], '--adapter-rank', '2', updates=2, reads='0,2')
    assert rc == 0, _summary(d).get('error')
    st = got[-1].student
    bb = H.export_x(st)
    assert sum(p.numel() for p in bb.parameters()) == hy['n']
    for m in T.MATRICES:            # pair (1, 2): qkv, proj, fc1 shared (one tensor), fc2 private
        same = bb.blocks[1].get_submodule(f'{"attn" if m in ("qkv", "proj") else "mlp"}.{m}').shared_weight is \
            bb.blocks[2].get_submodule(f'{"attn" if m in ("qkv", "proj") else "mlp"}.{m}').shared_weight
        assert same == (m != 'fc2'), m
    x = TH.image(5, dtype=next(st.parameters()).dtype)
    for u, v in zip(_taps(st, x), _export_taps(bb, st.taps, x)):
        assert torch.allclose(u, v, rtol=1e-5, atol=1e-5 * float(u.abs().max()))
    states = {}
    for u in (0, 2):
        assert H.main(0, 'heal', 'export', '--exp-dir', str(d), '--update', str(u), '--device', 'cpu') == 0
        rec = json.loads((d / 'exports' / f'u{u:04d}.json').read_text())
        assert rec['matches_harness_read'] is True and rec['backbone_params'] == hy['n']
        states[u] = torch.load(rec['export'], map_location='cpu', weights_only=True)['state']
    assert set(states[0]) == set(states[2])
    changed = {k for k in states[0] if not torch.equal(states[0][k], states[2][k])}
    sites = {'blocks.0.mlp.fc1.weight', 'blocks.0.mlp.fc2.weight', 'blocks.1.mlp.fc2.shared_weight',
             'blocks.2.mlp.fc2.shared_weight', 'blocks.3.mlp.fc1.shared_weight', 'blocks.4.mlp.fc1.shared_weight'}
    matrices = {k for k in states[0] if k.endswith(('.shared_weight', '.weight')) and states[0][k].ndim == 2}
    assert changed & matrices == sites
    assert all(k.endswith(('bias', 'lora_A', 'lora_B', 'gamma', 'weight')) for k in changed)
    assert not any(k.startswith(('blocks.5.', 'patch_embed', 'norm.', 'cls_token', 'pos_embed')) for k in changed)
    # headfit's heal:<exp> subject does not know layout X: refused (T.variant('X')), never built as another layout
    with pytest.raises(ValueError, match="unknown variant 'X'"):
        HF.build_heal(HF.resolve_subject(HF.parse_subject(f'heal:{d}@u0002'), None, TOK, w['man'], 'cpu'), 'cpu',
                      w['tmp'] / 'healrec')


def test_resume_needs_its_recorded_base_and_rebuild_base_reproduces_it(xw, monkeypatch):
    """A run interrupted after update 1: --resume with a changed base file is refused (sha256), with the file gone is
    refused unless --rebuild-base, which re-materialises the same content digest and finishes the run."""
    w = xw
    hy = _hyb(w, monkeypatch)
    args = (hy['spec'], hy['ref'], '--adapter-rank', '1')
    rc, d = _xrun(w, 'VOD-E9XA_res', *args, '--stop-after-updates', '1', updates=2, reads='0,2')
    assert rc == 130 and _summary(d)['updates_done'] == 1
    pt = w['tmp'] / 'ckpt' / d.name / H.X_BASE_FILE
    good = pt.read_bytes()
    pt.write_bytes(good + b'\0')
    rc, _ = _xrun(w, 'VOD-E9XA_res', *args, '--resume', updates=2, reads='0,2')
    assert rc == 1 and 'sha256' in _summary(d)['error']
    pt.unlink()
    rc, _ = _xrun(w, 'VOD-E9XA_res', *args, '--resume', updates=2, reads='0,2')
    assert rc == 1 and '--rebuild-base' in _summary(d)['error'] and len(w['child_calls']) == 1
    old = json.loads((d / 'base' / H.X_BASE_JSON).read_text())
    rc, _ = _xrun(w, 'VOD-E9XA_res', *args, '--resume', '--rebuild-base', updates=2, reads='0,2')
    s = _summary(d)
    assert rc == 0 and s['status'] == 'complete' and s['updates_done'] == 2, s.get('error')
    new = json.loads((d / 'base' / H.X_BASE_JSON).read_text())
    assert new['content_digest'] == old['content_digest'] and new['backbone_sha256'] == old['backbone_sha256']
    assert len(list((d / 'base').glob('base_u0.before_rebuild_*.json'))) == 1 and len(w['child_calls']) == 2
    assert [r['kind'] for r in _csv(d / 'checkpoints.csv')].count('base_u0') == 2


# the other layouts' trainable sets and config identities, pinned from heal.py before layout X existed (the original
# file's values on the same tiny models: a30/pins.py of the E030 build)
PINS = {
    'F9': dict(kinds={'bias': 2304, 'boundary': 100224, 'embed': 39040, 'layerscale': 512, 'lora': 16384, 'norm': 1024,
                      'shared': 98304}, tied=[1, 2, 3, 4], exp=20224, trainable=20224),
    'F8': dict(kinds={'bias': 1152, 'boundary': 200448, 'embed': 39040, 'layerscale': 256, 'lora': 8192, 'norm': 512,
                      'shared': 49152}, tied=[1, 2], exp=10112, trainable=10112),
    'T24': dict(kinds={'bias': 2304, 'boundary': 100224, 'embed': 39040, 'layerscale': 512, 'lora': 16384, 'norm': 1024,
                       'shared': 98304}, tied=[1, 2, 3, 4], exp=20224, trainable=20224),
    'T22': dict(kinds={'bias': 1152, 'boundary': 100224, 'embed': 39040, 'layerscale': 256, 'lora': 8192, 'norm': 512,
                       'shared': 49152}, tied=[1, 2], exp=10112, trainable=10112),
    'D': dict(kinds={'base_matrix': 98304, 'bias': 1152, 'boundary': 100224, 'embed': 39040, 'layerscale': 256,
                     'lora': 4096, 'norm': 512}, tied=[1, 2], exp=0, trainable=6016)}
CFG_PINS = {
    (): 'da8d8e9996aa09ea1fc9a9a3bbad6d89939a01d495f1646abc22f58126d8e9e0',
    ('--layout', 'W', '--width-plan', 'p', '--match-trainable', '5'):
        'fd0112c02e1d739eeed1f1b3f0a7678e8fc659ef61667a969b10dcd65bd63f3c',
    ('--layout', 'D', '--drops', '3,4'): 'bf38e02fcaf898d244088588c5e4c2801e990065c779a9d0b4141f845723de71',
    ('--trunk-source', 'moge-vitl', '--objective', 'heads', '--mask-weight-max', '1'):
        '8339d5c250da0b90e89d9670172ac33e54797192f178bd2b9ab653f85cd55742'}


@pytest.mark.parametrize('layout', sorted(PINS))
def test_other_layouts_keep_their_trainable_sets(layout):
    """param_kinds, tied_positions, expected_trainable_spec and the trainable count of F9 / F8 / T24 / T22 / D on
    test_heal's tiny ViT equal the values of heal.py before layout X."""
    from collections import Counter
    base = TH.tiny_vit()
    if layout == 'D':
        spec = H.make_pruned_spec(TH.DEPTH, [3, 2], 2)
        st, _, info = H.build_pruned_models(base, spec, TH.CPU, seed=0)
    else:
        drops = (2, 3) if layout == 'T22' else None
        spec = H.make_spec(layout, TH.DEPTH, 4, 'aligned+split', drops=drops)
        st, _, info = H.build_models(base, spec, TH.CPU)
    kinds, cnt = H.param_kinds(st), Counter()
    for n, p in st.named_parameters():
        cnt[kinds[n]] += p.numel()
    got = dict(kinds=dict(sorted(cnt.items())), tied=H.tied_positions(st),
               exp=H.expected_trainable_spec(spec, TH.DIM, 4 * TH.DIM), trainable=info['trainable'])
    assert got == PINS[layout] and not isinstance(st, H.HybTrunk)


def test_config_identities_of_the_other_layouts_are_unchanged():
    """core_config of the default, W, D and heads configurations hashes as before layout X (no X key is written)."""
    for extra, sha in CFG_PINS.items():
        cfg = H.core_config(H.build_parser().parse_args(['run', '--exp-dir', 'x', '--manifest', 'm', *extra]))
        assert not {'student_spec', 'student_ref', 'adapter_rank', 'rebuild_base'} & set(cfg)
        assert hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest() == sha, extra


# ---------------------------------------------------------------------------------------------------------------------
# Reviewer B (a30 mutation review, a30/review_b.md): tests that kill the layout-X mutants the tests above let survive
# ---------------------------------------------------------------------------------------------------------------------
def test_a30_rb_every_x_fixed_option_is_refused_before_anything_is_written(tmp_path, monkeypatch):
    """Each option the student spec fixes (X_FIXED), given a non-default value with --layout X, is refused by main's
    check_x_args before the experiment or checkpoint directory exists (mutants: an X_FIXED key dropped, so the option
    is silently ignored or refused only after the run was written)."""
    monkeypatch.setattr(H, 'USE_ASSETS', False)
    cli = dict(rank=('--rank', '2'), init=('--init', 'vanilla'), whiten=('--whiten', 'on'),
               stats_images=('--stats-images', '7'), tie_metric=('--tie-metric', 'ps'), ps_eps=('--ps-eps', '0.5'),
               rank_map=('--rank-map', str(tmp_path / 'map.json')), drops=('--drops', '2'),
               f8_untie=('--f8-untie', '1-2'), width_plan=('--width-plan', str(tmp_path / 'plan')),
               width_plan_name=('--width-plan-name', 'n'))
    assert set(H.X_FIXED) <= set(cli)
    for i, (k, opt) in enumerate(cli.items()):
        d = tmp_path / f'VOD-E9XRBF{i}'
        argv = ['heal', 'run', '--exp-dir', str(d), '--manifest', str(tmp_path / 'm.jsonl'), '--layout', 'X',
                '--trunk-source', 'moge-vitl', '--objective', 'heads', '--harness-reads', '--reads', '0,2',
                '--student-spec', 'tied:p:ps', '--student-ref', str(tmp_path / 'row'), '--adapter-rank', '1',
                '--device', 'cpu', '--ckpt-dir', str(tmp_path / 'ck' / k), *opt]
        with pytest.raises(SystemExit, match=f'heal run refused: --{k.replace("_", "-")} does not apply to --layout X'):
            H.main(len(argv), *argv)
        assert not d.exists() and not (tmp_path / 'ck').exists(), k


def test_a30_rb_fold_keeps_negative_zero_and_the_materialize_preconditions(tmp_path, monkeypatch):
    """_x_weight keeps W's bytes while B = 0 (a -0.0 entry stays -0.0, so the u0 export is the admitted base byte for
    byte) and folds W + (alpha / r) B A in float64 once B != 0; x_preconditions' disk check reserves the cache bytes
    on top of --min-disk-free-gb; the MPS-job scan skips this process and its ancestors and every --device cpu job and
    blocks on any other research_reset module job (mutants: fold at B = 0, cache bytes ignored, ancestors or the
    --device cpu filter dropped)."""
    from types import SimpleNamespace
    import os
    import subprocess
    g = torch.Generator().manual_seed(0)
    W = torch.nn.Parameter(torch.randn(4, 3, generator=g), requires_grad=False)
    with torch.no_grad():
        W[0, 0] = -0.0
    mod = H.AdapterLinear(W, None, torch.randn(2, 3, generator=g), torch.zeros(4, 2), alpha=2.0)
    out = H._x_weight(mod)
    assert bool(torch.signbit(out[0, 0])) and out.numpy().tobytes() == W.detach().numpy().tobytes()
    with torch.no_grad():
        mod.lora_B.fill_(0.25)
    want = (W.detach().double() + mod.lora_B.detach().double() @ mod.lora_A.detach().double()).float()
    assert mod.scale == 1.0 and torch.equal(H._x_weight(mod), want)
    # disk: fails iff free - X_CACHE_DISK_BYTES < --min-disk-free-gb
    monkeypatch.setattr(H, 'x_available_gb', lambda: 100.0)
    C = H.X_CACHE_DISK_BYTES
    for free, ok in ((10 ** 9 + C - 1, False), (10 ** 9 + C, True)):
        monkeypatch.setattr(H, 'shutil', SimpleNamespace(disk_usage=lambda p, f=free: SimpleNamespace(free=f)))
        rec = H.x_preconditions(SimpleNamespace(min_disk_free_gb=1.0), SimpleNamespace(type='cpu'), tmp_path / 'ck')
        assert rec['passed'] is ok and (ok or rec['failed'][0].startswith('disk')), rec
    # the MPS-job scan on a fixed process table (no real ps): this process <- materialize child <- heal run <- shell
    me = os.getpid()
    table = '\n'.join([
        f'{me} 900001 python -m research_reset.vodepth.heal materialize --exp-dir e --device mps',
        '900001 900002 python -m research_reset.vodepth.heal run --layout X --device mps',
        '900002 1 /bin/zsh -c python -m research_reset.vodepth.heal run --layout X --device mps',
        '900003 1 /usr/bin/python -m research_reset.vodepth.scalefit run --exp-dir s --device mps',
        '900004 1 python -m research_reset.vodepth.harness eval --device cpu',
        '900005 1 python -m research_reset.vodepth.heal run --device=cpu',
        '900006 1 python -m pytest -q',
        'not a process line'])
    monkeypatch.setattr(H, 'subprocess', SimpleNamespace(run=lambda *a, **k: SimpleNamespace(stdout=table),
                                                         SubprocessError=subprocess.SubprocessError))
    other = ['/usr/bin/python -m research_reset.vodepth.scalefit run --exp-dir s --device mps']
    assert H.x_other_mps_jobs() == other
    monkeypatch.setattr(H, 'shutil', SimpleNamespace(disk_usage=lambda p: SimpleNamespace(free=10 ** 15)))
    rec = H.x_preconditions(SimpleNamespace(min_disk_free_gb=1.0), SimpleNamespace(type='mps'), tmp_path / 'ck')
    assert rec['passed'] is False and rec['other_mps_jobs'] == other and 'other MPS job' in rec['failed'][0]


def test_a30_rb_match_trainable_run_after_a_stopped_and_an_interrupted_materialize(xw, monkeypatch):
    """The E030 sizing path end to end on the tiny HYB subject: --match-trainable N (rank 2) passes check_new_options
    and trains. Before it: the child's memory guard tripping only after the subject build stops the run at 'subject
    built' (exit 4 -> stopped, nothing cached); a --resume whose child is interrupted (exit 130) is interrupted; the
    next --resume materialises in the child BEFORE the parent loads any model, the child receives the parent's guard,
    disk and checkpoint options, and every harness read carries the X identity without the admission flag (mutants:
    X --match-trainable refused in check_new_options, the post-build guard removed, exit 130 not mapped, the child
    run after the parent's model load, an option dropped from the child's argv, x_admission left in the identity)."""
    w = xw
    hy = _hyb(w, monkeypatch)
    c = H.x_spec_info(hy['spec'], TOK, w['man'], 'cpu')['counts']
    n = c['F'] + 2 * c['P'] + 5
    name = 'VOD-E9XRB1_mt'
    args = (hy['spec'], hy['ref'], '--match-trainable', str(n), '--abort-gb', '11.5', '--max-mem-gb', '23.5')
    trip = dict(on=True, built=False)
    real_build, real_gd = SF.build_subject, H.guard_decision

    def build(*a, **k):
        out = real_build(*a, **k)
        trip['built'] = True
        return out

    def gd(rep, limits, u):
        return ('stopped', 'test: tripped after the build') if trip['on'] and trip['built'] else real_gd(rep, limits, u)
    monkeypatch.setattr(SF, 'build_subject', build)
    monkeypatch.setattr(H, 'guard_decision', gd)
    rc, d = _xrun(w, name, *args, updates=1, reads='0,1')
    m = json.loads((d / 'base' / 'materialize.json').read_text())
    assert rc == 3 and _summary(d)['status'] == 'stopped' and m['exit_code'] == 4, m.get('error')
    assert m['stop']['where'] == 'subject built' and not (d / 'base' / H.X_BASE_JSON).exists()
    trip['on'] = False
    real_child = H.materialize_child
    monkeypatch.setattr(H, 'materialize_child', lambda argv, log: 130)
    rc, _ = _xrun(w, name, *args, '--resume', updates=1, reads='0,1')
    assert rc == 130 and _summary(d)['status'] == 'interrupted' and not (d / 'base' / H.X_BASE_JSON).exists()
    events = []
    real_load = HA.load_teacher

    def child(argv, log):
        events.append('child')
        rc_ = real_child(argv, log)
        events.append('child-end')
        return rc_

    def load(*a, **k):
        events.append('load')
        return real_load(*a, **k)
    monkeypatch.setattr(H, 'materialize_child', child)
    monkeypatch.setattr(HA, 'load_teacher', load)
    rc, _ = _xrun(w, name, *args, '--resume', updates=1, reads='0,1')
    s = _summary(d)
    assert rc == 0 and s['status'] == 'complete', s.get('error')
    assert events[0] == 'child' and 'load' in events[events.index('child-end') + 1:], events
    x = s['model']['x']
    assert x['sizing']['rule'].startswith('--match-trainable') and x['sizing']['target'] == n
    assert x['sizing']['rank'] == x['adapter']['rank'] == 2 and s['model']['trainable'] == c['F'] + 2 * c['P'] <= n
    cfg = json.loads((d / 'config.json').read_text())
    assert cfg['match_trainable'] == n and not {'adapter_rank', 'rebuild_base'} & set(cfg)
    ns = H.build_parser().parse_args(w['child_calls'][-1])
    assert ns.cmd == 'materialize' and len(w['child_calls']) == 2
    for k in ('abort_gb', 'max_mem_gb', 'min_free_pct', 'max_swap_growth_mib', 'min_disk_free_gb', 'tokens', 'device',
              'student_spec', 'manifest'):
        assert getattr(ns, k) == type(getattr(ns, k))(cfg[k]), k
    assert ns.student_ref == str(hy['ref']) and Path(ns.exp_dir) == d and Path(ns.ckpt_dir) == Path(cfg['ckpt_dir'])
    for u in (0, 1):
        ident = json.loads((_u_row(d, u) / 'identity.json').read_text())['identity']
        assert ident['x_base_digest'] == x['base']['content_digest'] and ident['x_adapter_rank'] == 2
        assert 'x_admission' not in ident


def test_a30_rb_resume_refusals_rebuild_and_heal_export_mismatch(xw, monkeypatch):
    """After an interruption at update 1: a resume whose build has another X meta (here the trainable-name order) is
    refused before AdamW's state is restored; --rebuild-base against a record with another content digest is refused
    after the child; with the record and the file both gone a resume is refused without --rebuild-base (the run has
    checkpoints) and finishes with it, every later checkpoint keeping the recorded G-B admission; `heal export` exits
    1 when its digest differs from the read's and refuses a checkpoint whose sha256 differs from checkpoints.csv
    (mutants: x_check_meta skipped on resume, the rebuild digest comparison removed, the started-run detection lost,
    the admission not reloaded by build_x, heal export's exit code or sha256 check removed)."""
    w = xw
    hy = _hyb(w, monkeypatch)
    name = 'VOD-E9XRB2_res'
    args = (hy['spec'], hy['ref'], '--adapter-rank', '1')
    rc, d = _xrun(w, name, *args, '--stop-after-updates', '1', updates=2, reads='0,2')
    assert rc == 130 and _summary(d)['updates_done'] == 1
    jpath, pt = d / H.X_BASE_DIR / H.X_BASE_JSON, w['tmp'] / 'ckpt' / name / H.X_BASE_FILE
    real_meta = H.Healer.x_meta

    def other_order(self):
        meta = real_meta(self)
        return dict(meta, x_trainable_names_sha256='0' * 64) if meta else meta
    monkeypatch.setattr(H.Healer, 'x_meta', other_order)
    rc, _ = _xrun(w, name, *args, '--resume', updates=2, reads='0,2')
    assert rc == 1 and 'x_trainable_names_sha256' in _summary(d)['error']
    monkeypatch.setattr(H.Healer, 'x_meta', real_meta)
    rec = json.loads(jpath.read_text())
    jpath.write_text(json.dumps(dict(rec, content_digest='0' * 64)))
    pt.unlink()
    rc, _ = _xrun(w, name, *args, '--resume', '--rebuild-base', updates=2, reads='0,2')
    assert rc == 1 and 'differs from the recorded one' in _summary(d)['error']
    assert json.loads(jpath.read_text())['content_digest'] == rec['content_digest'] and pt.is_file()
    jpath.unlink()
    pt.unlink()
    k = len(w['child_calls'])
    rc, _ = _xrun(w, name, *args, '--resume', updates=2, reads='0,2')
    assert rc == 1 and 'the run has checkpoints' in _summary(d)['error'] and len(w['child_calls']) == k
    rc, _ = _xrun(w, name, *args, '--resume', '--rebuild-base', updates=2, reads='0,2')
    s = _summary(d)
    assert rc == 0 and s['status'] == 'complete' and s['updates_done'] == 2, s.get('error')
    assert len(w['child_calls']) == k + 1
    for f in ('u0002.pt', 'latest.pt'):
        meta = _ckpt(w, name, f)['meta']
        assert meta['x_admission'] is True and meta['x_base_digest'] == rec['content_digest'], f
    exp_argv = ('heal', 'export', '--exp-dir', str(d), '--update', '2', '--device', 'cpu')
    assert H.main(0, *exp_argv) == 0
    ident = _u_row(d, 2) / 'identity.json'
    good = ident.read_text()
    ident.write_text(json.dumps(dict(json.loads(good), student_sha256='0' * 64)))
    assert H.main(0, *exp_argv) == 1
    assert json.loads((d / 'exports' / 'u0002.json').read_text())['matches_harness_read'] is False
    ident.write_text(good)
    rows = _csv(d / 'checkpoints.csv')
    for r in rows:
        if Path(r['path']).name == 'u0002.pt':
            r['sha256'] = '0' * 64
    with (d / 'checkpoints.csv').open('w', newline='') as fh:
        wr = csv.DictWriter(fh, list(rows[0]), lineterminator='\n')
        wr.writeheader()
        wr.writerows(rows)
    with pytest.raises(SystemExit, match='sha256'):
        H.main(0, *exp_argv)


def test_a30_rb_u0_gates_strict_load_and_admission_reuse_on_the_captured_student(xw, monkeypatch):
    """On the captured u0 HYB student: the composed applications keep ComposedMLP(kappa); x_assemble takes every
    parameter from the cache (a cached norm that differs from the base block's is the one assembled); G-A' fails for a
    student that is not the admitted base; G-S fails outside its tolerance; adapters are refused on a shared (tied)
    matrix; x_load_base refuses a base file away from its recorded path and a consistent copy whose content digest
    differs; a recorded G-B pass of another u0 checkpoint is not reused (mutants: ComposedMLP not restored, the strict
    load's copy removed, the G-A' digest comparison or the G-S tolerance removed, the adapter-site guard removed, the
    base path or content-digest check removed, the G-B reuse key without the u0 sha256)."""
    w = xw
    hy = _hyb(w, monkeypatch)
    got = _capture(monkeypatch)
    rc, d = _xrun(w, 'VOD-E9XRB3_u0', hy['spec'], hy['ref'], '--adapter-rank', '2', updates=0, reads='0')
    assert rc == 0, _summary(d).get('error')
    h = got[-1]
    st = h.student
    assert [(type(st.apps[i].mlp), st.apps[i].mlp.kappa) for i in (1, 2, 3, 4)] == \
        [(T.ComposedMLP, 192), (T.ComposedMLP, 192), (T.ComposedMLP, 224), (T.ComposedMLP, 224)]
    jpath, pt = d / H.X_BASE_DIR / H.X_BASE_JSON, w['tmp'] / 'ckpt' / d.name / H.X_BASE_FILE
    rec = json.loads(jpath.read_text())
    obj = torch.load(str(pt), map_location='cpu', weights_only=True)
    state, gs = obj['state'], obj['gs']
    k = 'blocks.1.norm1.weight'
    bad = dict(state)
    bad[k] = state[k] + 0.5
    st2 = H.x_assemble(h.base, bad, rec, h.spec)
    assert torch.equal(st2.apps[1].norm1.weight, bad[k])
    assert not torch.equal(st2.apps[1].norm1.weight, h.base.blocks[1].norm1.weight)
    with pytest.raises(RuntimeError, match="G-A'"):
        h.x_checks(st2, rec, None, 'rb')
    ok = H.x_assemble(h.base, state, rec, h.spec)
    assert h.x_checks(ok, rec, gs, 'rb')['gs']['bit_equal'] is True
    big = max(gs, key=lambda n_: float(gs[n_].abs().max()))
    off = dict(gs)
    off[big] = gs[big] * (1 + 1e-3)
    r = H.x_gs_check(H.export_x(ok), off, h.device)
    assert r['passed'] is False and r['max_abs_diff'] > r['tol'] * r['max_abs_recorded']
    w1 = T._linear(ok.apps[1], 'fc1').shared_weight
    with pytest.raises(ValueError, match='not a private LoRA-free TiedLinear'):
        H.x_add_adapters(ok, [dict(block=1, matrix='fc1', out=int(w1.shape[0]), inp=int(w1.shape[1]))], 1, 0)
    expect = dict(student_spec=hy['spec'], backbone_sha256=rec['backbone_sha256'])
    moved = w['tmp'] / 'rb_moved' / H.X_BASE_FILE
    moved.parent.mkdir()
    shutil.copy2(pt, moved)
    with pytest.raises(ValueError, match='records the base at'):
        H.x_load_base(jpath, moved, expect)
    torch.save(dict(obj, state=bad), str(moved))
    j2 = moved.parent / H.X_BASE_JSON
    j2.write_text(json.dumps(dict(rec, file=dict(rec['file'], path=str(moved), sha256=H.sha256_file(moved)))))
    with pytest.raises(ValueError, match='content digests differ'):
        H.x_load_base(j2, moved, expect)
    apath = d / H.X_ADMISSION_FILE
    real = json.loads(apath.read_text())
    assert real['passed'] is True
    apath.write_text(json.dumps(dict(real, u0_ckpt_sha256='0' * 64, compare='planted')))
    row = next(r for r in _csv(d / 'checkpoints.csv') if Path(r['path']).name == 'u0000.pt')
    adm = h.x_admit(row)
    assert adm['u0_ckpt_sha256'] == row['sha256'] and adm['compare'] != 'planted' and adm['passed'] is True

