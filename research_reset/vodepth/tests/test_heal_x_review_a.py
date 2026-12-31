"""Review A (VOD-E030 layout X, correctness and bit-identity): regression tests of the review's fixes in heal.py.

Same world as test_heal_x.py (test_scalefit's `sw`, the materialize child in-process, no memory floor), except
test_a30_ra_materialize_child_* which runs the real child process with --help / missing options only (argparse exits
before assets.setup, any model or any write). CPU only, no real weights, no download.
Run: source /Users/Shared/Code/Globals/globalEnv/bin/activate && python -m pytest
     research_reset/vodepth/tests/test_heal_x_review_a.py -q
"""
import json
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_heal_x as TX  # noqa: E402  (the layout-X helpers; no tests imported)
from test_headfit import hw  # noqa: E402,F401  (fixture)
from test_scalefit import sw  # noqa: E402,F401  (fixture)
from test_heal_x import xw  # noqa: E402,F401  (fixture)
from research_reset.vodepth import harness as HA  # noqa: E402
from research_reset.vodepth import heal as H  # noqa: E402
from research_reset.vodepth import tying as T  # noqa: E402


def test_a30_ra_x_counts_puts_adapters_only_on_refitted_or_pruned_mlp_matrices():
    """A30-RA-1. design_final section 4: zero-B adapters go on the refitted or pruned matrices (a composed pair's
    'untie' fc1 = the kappa kept rows, 'untie' fc2 = the ridge targets; the spliced blocks' fc1 / fc2). A rank-map
    'untie' of a NON-composed pair's fc1 is the teacher's own matrix (no closed-form error): frozen, no adapter site,
    like untied attention. Before the fix x_counts gave it two sites (blocks 1, 2: P + 2 x (256 + 64))."""
    mp = T.parse_mlp_plan({'pairs': {'3-4': dict(kappa=192, r1='untie', fc2=2)}})
    spec = T.TieSpec(name='t', blocks=tuple(range(6)), pairs=((1, 2), (3, 4)), rank=2, mode='split', whiten=True,
                     tie_metric='ps', rank_map={'1-2': {'fc1': 'untie', 'proj': 'untie'}}, mlp_plan=mp)
    c = H.x_counts(spec, 64, 256, {0: 64})
    assert [(s['block'], s['matrix'], s['out'], s['inp'], s['kind']) for s in c['sites']] == [
        (0, 'fc1', 64, 64, 'spliced fc1'), (0, 'fc2', 64, 64, 'spliced fc2'), (3, 'fc1', 192, 64, 'untied fc1'),
        (4, 'fc1', 192, 64, 'untied fc1')]
    assert c['P'] == 128 + 128 + 256 + 256 == 768
    # F is unchanged by the fix: tie LoRA (spec_lora_params) + 11 d + h per application (h = 256, or kappa 192)
    assert c['tie_lora'] == sum(T.spec_lora_params(spec, 64, 256).values())
    assert c['vectors'] == 2 * (704 + 256) + 2 * (704 + 192) + (704 + 64)
    assert c['F'] == c['tie_lora'] + c['vectors'] and c['tied_applications'] == 4


def test_a30_ra_materialize_child_runs_the_heal_module_in_a_child_process(tmp_path):
    """The real materialize_child (test_heal_x replaces it by an in-process call): `python -m
    research_reset.vodepth.heal` in a child process from the repository root, this interpreter and environment,
    output appended to the log with a header line per call, the child's exit code returned (0 for --help; argparse's 2
    for missing required options). The child resolves the heal.py under the parent's REPO (its working directory)."""
    log = tmp_path / 'base' / 'materialize.log'
    assert H.materialize_child(['materialize', '--help'], log) == 0
    t = log.read_text()
    assert t.startswith('# ') and f'{sys.executable} -m research_reset.vodepth.heal materialize --help' in t
    assert '--student-spec' in t and '--student-ref' in t
    assert H.materialize_child(['materialize', '--exp-dir', str(tmp_path / 'e')], log) == 2
    t2 = log.read_text()
    assert t2.startswith(t) and 'required' in t2[len(t):]
    assert [ln for ln in t2.splitlines() if ln.startswith('# ')][-1].endswith(f'materialize --exp-dir {tmp_path}/e')
    assert not (tmp_path / 'e').exists()
    # which heal.py the child imports: the parent's REPO (the working directory comes first on the child's path)
    assert (H.REPO / 'research_reset' / 'vodepth' / 'heal.py').resolve() == Path(H.__file__).resolve()


def test_a30_ra_summary_and_export_records_of_a_layout_x_run(xw, monkeypatch):  # noqa: F811
    """A30-RA-2: a layout-X summary.json does not report --rank (fixed '64', unused: the student spec fixes the tie
    ranks) as the rank trained: rank None, rank_argument '64', adapter_rank r; the harness-read note names export_x
    (tie factors unmerged), not 'LoRA merged'. A30-RA-3: `heal export`'s record carries the code identity
    (harness.code_identity, the value of every harness row), the G-A' / G-S checks of the assembly and the device."""
    w = xw
    hy = TX._hyb(w, monkeypatch)
    rc, d = TX._xrun(w, 'VOD-E9XRA_rec', hy['spec'], hy['ref'], '--adapter-rank', '2', updates=0, reads='0')
    s = TX._summary(d)
    assert rc == 0 and s['status'] == 'complete', s.get('error')
    assert s['rank'] is None and s['rank_argument'] == '64' and s['adapter_rank'] == 2
    assert s['model']['x']['adapter']['rank'] == 2 and s['layout'] == 'X'
    note = s['harness_reads']['note']
    assert 'export_x' in note and 'unmerged' in note and 'LoRA merged' not in note
    assert H.main(0, 'heal', 'export', '--exp-dir', str(d), '--update', '0', '--device', 'cpu') == 0
    rec = json.loads((d / 'exports' / 'u0000.json').read_text())
    assert rec['code'] == HA.code_identity() and rec['device'] == 'cpu'
    assert {'assembled', 'with_adapters'} <= set(rec['checks'])
    assert rec['checks']['assembled']['gs']['bit_equal'] is True
    assert rec['matches_harness_read'] is True and rec['backbone_sha256'] == rec['base']['backbone_sha256']


def test_a30_ra_other_layouts_summary_keeps_its_rank_and_note(hw):  # noqa: F811
    """The A30-RA-2 keys are layout X's only: a tied (F9) heal run's summary keeps rank = --rank, the 'LoRA merged'
    harness note and has no adapter_rank / rank_argument (summary_extra is unchanged when x_info is None)."""
    rc, d = TX.TH._mheal(hw, 'VOD-E9XRA_F9', '--layout', 'F9', '--rank', '2', '--init', 'aligned+split', '--whiten',
                         'on', '--stats-images', '4', '--updates', '1', '--reads', '0,1', '--harness-reads',
                         '--no-probe-reads')
    s = TX._summary(d)
    assert rc == 0 and s['status'] == 'complete', s.get('error')
    assert s['rank'] == '2' and 'adapter_rank' not in s and 'rank_argument' not in s
    assert s['harness_reads']['note'].endswith('(LoRA merged)')
