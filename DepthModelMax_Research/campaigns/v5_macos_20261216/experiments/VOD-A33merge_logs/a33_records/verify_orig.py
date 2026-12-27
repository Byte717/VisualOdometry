"""Default behaviour of the changed harness.py / cohort.py vs the originals (CPU, synthetic, tiny teacher)."""
import copy, json, sys, tempfile, importlib.util
from importlib.machinery import SourceFileLoader
from pathlib import Path
import pytest

A33 = Path('/private/tmp/claude-502/s/825626827942/scratchpad/a33')
from research_reset.vodepth import harness as NEW, cohort as CN, teacher_eval as TE, p1 as P
from research_reset.vodepth.tests import test_harness as TH, test_cohort as TC, test_confirm_split as TS


def load(name, file):
    ld = SourceFileLoader(name, str(A33 / file))
    spec = importlib.util.spec_from_loader(name, ld)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    ld.exec_module(m)
    return m


OLD, CO = load('research_reset.vodepth.harness_orig', 'harness.py.orig'), load('research_reset.vodepth.cohort_orig', 'cohort.py.orig')
mp = pytest.MonkeyPatch()
for mod in (OLD, NEW):
    mp.setattr(mod, 'USE_ASSETS', False)
mp.setattr(P, 'USE_ASSETS', False)
TH._fixed_memory(mp)
tmp = Path(tempfile.mkdtemp(dir=A33))

# cohort: default picks, sections and override results
exposure = TS._exposed_train()
for fam in ('ARKitScenes', 'Argoverse2'):
    c = TC.synth(fam, 600)
    for pol in (CO.POLICY[fam], TS.SMALL if fam == 'ARKitScenes' else CO.POLICY[fam]):
        a = CO.plan_family(fam, c, exposure=exposure, policy=pol, all_ids=[x['group'] for x in c])
        b = CN.plan_family(fam, c, exposure=exposure, policy=pol, all_ids=[x['group'] for x in c])
        assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True), fam
assert CO.POLICY == CN.POLICY
sets = ['ARKitScenes.dev_frames=6', 'Argoverse2.fixed=false']
assert CO.apply_overrides(CO.POLICY, sets) == CN.apply_overrides(CN.POLICY, sets)
print('cohort default plan_family / POLICY / apply_overrides identical')

# harness: row identity, teacher_eval argv and records of read_backbone and controls (teacher_eval.run faked)
calls = []
mp.setattr(TE, 'run', TS._fake_run(calls))
manifest = TH.write_cohort(tmp / 'cohort')
teacher = TE.MoGeTeacher(TH.tiny_moge(0))
vitb = TH.tiny_moge(7)
recs = {}
for name, mod in (('old', OLD), ('new', NEW)):
    calls.clear()
    out = tmp / name / 'reads'
    mod.controls(teacher, out, manifest, 'cpu', TH.TOKENS, models={'vitb': vitb}, **TH._api_opts(tmp))
    mod.read_backbone(copy.deepcopy(mod.teacher_backbone(teacher)), teacher=teacher, label='copy', out_dir=out,
                      manifest=manifest, device='cpu', tokens=TH.TOKENS, **TH._api_opts(tmp))
    got = {}
    for d in sorted(out.iterdir()):
        j = json.loads((d / 'identity.json').read_text())
        for k in ('started', 'finished', 'seconds'):
            j.pop(k, None)
        got[d.name] = json.dumps(j, sort_keys=True).replace(str(tmp / name), 'ROOT').replace('harness_orig', 'harness')
    got['argv'] = [json.dumps([ns.teacher_eval_argv, ns.model, ns.resume]).replace(str(tmp / name), 'ROOT')
                   for ns, _ in calls]
    recs[name] = got
assert recs['old'] == recs['new'], recs
print('row folders', [k for k in recs['new'] if k != 'argv'], ': identity.json and teacher_eval argv identical')
mp.undo()
mp = pytest.MonkeyPatch()
for mod in (OLD, NEW):
    mp.setattr(mod, 'USE_ASSETS', False)
mp.setattr(P, 'USE_ASSETS', False)
TH._fixed_memory(mp)

# harness: analyze outputs, three input forms
rows = tmp / 'rows'
TH._write_rows_g(rows / 'S_dev', 'vitl-W2401', TH._const(0.2))
TH._write_rows_g(rows / 'T_dev', 'vitl-W2401+ridge', lambda f, g, m: 0.1 + 0.03 * g)
TH._write_rows_g(rows / 'L1200_dev', 'vitl', TH._const(0.0))
TH._write_rows_g(rows / 'B1200_dev', 'vitb', TH._const(0.3))
plan_root = tmp / 'exp'
model = TH.tiny_moge(0)
assert TH.run_cli(TH.plan_argv(manifest, plan_root), {'vitl': model}) == 0
assert TH.run_cli(TH.eval_argv(manifest, plan_root, plan_root / 'VOD-E900_hplan'),
                  {'vitl': model, 'vitb': TH.tiny_moge(7)}) == 0
forms = dict(
    rows=['--rows', str(rows), '--controls', str(rows), '--h18', 'wbc=vitl-W2401,wridge=vitl-W2401+ridge'],
    runs=['--runs', *[str(rows / d / 'per_image.csv') for d in ('S_dev', 'L1200_dev', 'B1200_dev')], '--subjects',
          'vitl-W2401', '--e003', str(rows)],
    eval=['--eval', str(plan_root / 'VOD-E901_heval')])
for form, extra in forms.items():
    out = {}
    for name, mod in (('old', OLD), ('new', NEW)):
        d = tmp / 'an' / form
        argv = ['analyze', '--out', str(d), '--draws', '300', *extra]
        assert mod.execute(mod.build_parser().parse_args(argv), argv) == 0, (name, form)
        s = json.loads((d / 'summary.json').read_text())
        out[name] = {p.name: p.read_bytes() for p in d.iterdir() if p.suffix in ('.csv',) or p.name == 'report.txt'}
        out[name]['result'] = json.dumps(s['result'], sort_keys=True)
        out[name]['config'] = json.dumps(json.loads((d / 'config.json').read_text()), sort_keys=True)
        d.rename(tmp / 'an' / f'{form}_{name}')
    diff = [k for k in set(out['old']) | set(out['new']) if out['old'].get(k) != out['new'].get(k)]
    print('analyze', form, 'compared', sorted(out['new']), 'differences:', diff)
    assert not diff
import shutil
shutil.rmtree(tmp)
