"""Consistency and regression tests for the VO-Depth pre-registration
DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/VOD-PREREG.md.

CPU only, no network, no weights, a few seconds.  Run from the repository root:
  source /Users/Shared/Code/Globals/globalEnv/bin/activate && python -m pytest research_reset/vodepth/tests/test_vod_prereg.py -q

Plan-dependent checks read the REASONED_IDEAS.md version whose sha256 the pre-registration names: the campaign snapshot
(historical_analysis/REASONED_IDEAS_snapshot_<sha>.md) if it exists, else the working copy if its hash still matches;
otherwise they are skipped (the l.N references are only valid for that version).

The regression tests (test_regression_*) each pin one defect found in the 2026-12-24 review of the draft:
  firewall keys, check_disjoint role names, sign/alignment conventions vs S7, the scoring protocol, E003 row order and
  the row-0a read, the per-family cap rule, the licence command, cleanup of the byte ledger, E008 F1 scope, P1e metrics,
  the power SE formula, the ViT-B checksum, the minimum scored-pixel count and two citations.
"""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

CAMPAIGN = REPO / 'DepthModelMax_Research' / 'campaigns' / 'v5_macos_20261216'
PREREG = CAMPAIGN / 'experiments' / 'VOD-PREREG.md'
SCRATCH_VOD = 'DepthModelMax_Research/.scratch/v5_macos_20261216/vod/'


def _text() -> str:
    return PREREG.read_text()


def _norm(s: str) -> str:
    return re.sub(r'\s+', ' ', s.replace('**', '').replace('\\*', '*').replace('\\|', '|').replace('\\', '')).strip()


def _plan_lines():
    m = re.search(r'sha256 `([0-9a-f]{64})`', _text())
    assert m, 'the pre-registration must name the plan sha256'
    sha = m.group(1)
    for p in (CAMPAIGN / 'historical_analysis' / f'REASONED_IDEAS_snapshot_{sha}.md', REPO / 'reasonedIdeas' / 'REASONED_IDEAS.md'):
        if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest() == sha:
            return p.read_text().splitlines()
    pytest.skip(f'no copy of REASONED_IDEAS.md with sha256 {sha[:12]}... (plan edited and not snapshotted)')


def _line(rel: str, n: int) -> str:
    return (REPO / rel).read_text().splitlines()[n - 1]


# ------------------------------------------------------------------------------------------------------------------
# consistency (the builder's checks, kept as a permanent test)
# ------------------------------------------------------------------------------------------------------------------
VERBATIM = {
    (5540, 5540): 'KILL strips if the driver peak drops < 150 MB, or if tiled and dense differ by > 1e-6 × RMS in float64 (a bug). KILL D2 if the decoder is not the peak phase',
    (5537, 5537): 'T_off ≤ 1,800 → drop the drift credit, and F9K becomes its "no drift" row',
    (5538, 5538): 'Use the registered rule (l.4270): if simulated joint power is < 80% at Δ = 0, HOLD for owner ruling 7. The binding estimate uses σ from P0.5, P1 and P4',
    (5556, 5556): 'UB < 0.9%: no Step 7 row closes K centrally at either SE. Stop pricing the tied route as K parity.',
    (5557, 5557): "UB < 1.3%: no row closes K at the judge's SE of 0.0125.",
    (5558, 5558): 'LB ≥ 1.62%: the central F9K-v3 K gap closes at SE 0.0125.',
    (5559, 5559): 'LB ≥ 1.93%: every row closes, including the α_shape 0.110 row. If the result falls between these bands, re-price the recipes.',
    (5562, 5562): 'KILL the U drift credit if the LB of mean_d P_U,d ≤ 0.',
    (5563, 5563): 'KILL the fwl-1 credit if the UB of mean log(K_c/K_a) ≥ 0 and the AV2 oracle-scalar drops by < 0.001.',
    (5564, 5564): 'KILL GT-first if the AV2 aligned/raw share is < 0.5.',
    (4278, 4278): 'T* = 1200 unless L@1200 is more than 2% worse than L@1800 under U or K. In that case T* = 1800, and 1200 stays as an arm.',
    (4295, 4295): 'Exactness. P1a fails → stop.',
    (4296, 4296): 'Drops. Drop the 2 blocks with the lowest mean tap relative MSE. If either drop raises tap-4 relative MSE by more than 2× the median single-skip value, T24 becomes the default.',
    (4297, 4297): 'Zero-shot results. P1c and P1d zero-shot results are diagnostic only and never kill the route. They set the order in which variants are tried and the rank.',
    (4298, 4298): 'Rank. r = 64 if svd64 closes more than 30% more of the B→L probe gap than svd32; otherwise r = 32. If the CI of the B→L gap includes 0, the probe is "uninformative". Use tap-fidelity order instead and keep r = 32.',
    (4299, 4299): 'Keep anchors if the upper bound of the paired group-bootstrap log-scale-error difference (anchors − single) is below 0. Otherwise the default becomes −anchors, and anchors become an arm. A non-significant result is not evidence either way. Report the training-set size and the anchor attention entropy.',
    (4300, 4303): 'That trunk must close at least 70% of the probe gap: (G(B) − G(healed)) / (G(B) − G(L)) ≥ 0.7.',
    (5544, 5544): 'KILL I3 if the median whitened residual cut is < 15% or tap-4 improves on < 7/9 pairs. Split is the default unless it is worse on ≥ 5/9. Float64 exactness must hold',
    (5545, 5545): 'Rule 4 picks r (l.4298). Zero-shot rows are diagnostic only (rule 3, l.4297)',
    (5546, 5546): "KILL the token if its UB ≥ 0 vs the closed form, or if its train/dev ratio is > 1.2x the closed form's",
    (5541, 5541): 'KILL GPA-K if AV2 SD(log h*) > 0.05 or availability < 50%',
    (5543, 5543): 'Keep JBU only with ≥ 0.3% mean raw gain, no family worse than 0.3%, and F1 drop ≤ 0.01. KILL D2 if raw worsens by > 0.3%',
    (5548, 5548): 'Correctness only. Any failure → fix, add a regression test, rerun once (l.4408)',
    (4287, 4287): 'Full-rank tied T24 vs untied DINOv2-L, float64 on CPU, max|Δ| ≤ 1e-6 × RMS(tap) per tap',
    (3880, 3880): 'MoGe-2 trained on all five families, with unknown splits. This favours the teacher and any student distilled from it. Dev numbers are not evidence of generalization.',
    (4109, 4109): '"Approve Mac phases"', (4110, 4110): '"Waive it"', (4120, 4120): '"delete the downloaded stuff after ok?"',
}


def test_citations_in_range():
    ri = _plan_lines()
    cites = [int(x) for x in re.findall(r'l\.(\d{2,4})', _text())]
    assert cites and all(1 <= c <= len(ri) for c in cites)


@pytest.mark.parametrize('span', sorted(VERBATIM))
def test_verbatim_copies(span):
    ri = _plan_lines()
    a, b = span
    want = _norm(VERBATIM[span])
    assert want in _norm(' '.join(ri[a - 1:b])), f'not at the cited plan line {a}'
    assert want.strip('"') in _norm(_text()), f'missing from the pre-registration (l.{a})'


def test_owner_quote_in_decisions():
    assert ('also info, if yoy need you may use this machine to run tests, just delete any data you downloaded afterward'
            in _line('research_autonomy/DECISIONS.md', 147))


CODE_ANCHORS = [
    ('research_reset/data/interface.py', 195, 'def group_bucket'),
    ('research_reset/data/interface.py', 120, 'def resize'),
    ('depthModelMax/v5/selection.py', 98, 'def check_disjoint'),
    ('depthModelMax/v5/selection.py', 23, "ROLES = ('train', 'development', 'confirmation', 'final')"),
    ('depthModelMax/v5/selection.py', 101, 'roles = [r for r in ROLES if r in split_scenes]'),
    ('research_reset/evaluation/metrics.py', 52, 'def optimal_log_scale'),
    ('research_reset/evaluation/dev_eval.py', 56, 'def _prep'),
    ('research_reset/evaluation/dev_eval.py', 74, 'm.sum() < 50'),
    ('research_reset/models/moge_adapter.py', 165, 'def recover_depth'),
    ('research_reset/models/moge_adapter.py', 192, 'def fov_x_from_K'),
    ('research_reset/architecture_v1/s7/assets.py', 33, 'class Budget'),
    ('research_reset/architecture_v1/s7/score.py', 23, "DENSE = ('ARKitScenes', 'SUNRGBD')"),
    ('research_reset/architecture_v1/s7/fit.py', 72, 'def calibrate'),
    ('research_reset/architecture_v1/s7/SESSION7_REPORT.md', 45, '896-px RGB'),
    ('research_reset/prep/net.py', 71, 'def size_of'),
    ('research_reset/prep/common.py', 32, 'def v6_locked'),
    ('research_reset/third_party/moge_pinned/moge/scripts/eval_baseline.py', 355, 'all_benchmarks.json'),
    ('research_reset/third_party/moge_pinned/moge/model/v2.py', 43, '[1200, 3600]'),
    ('research_reset/third_party/moge_pinned/moge/model/v2.py', 236, 'resolution_level: int = 9'),
    ('depthModelMax/v6/data.py', 7, 'v6split1'),
    ('depthModelMax/v5/config.py', 70, 'def code_identity'),
    ('depthModelMax/v4/registry.py', 93, '16b8110e86d5dc5a849db120ca96ef3a223fd30b0c9146d1d81db504073da5f6'),
    ('DepthModelMax_Research/campaigns/v6_development_20261216/session2/src/b04_fetch_arkit.py', 53, "D.bucket('arkitscenes', v)"),
    ('DepthModelMax_Research/campaigns/v6_development_20261216/src/b01_fetch_av2.py', 197, "D.bucket('av2', log)"),
]


@pytest.mark.parametrize('rel,n,needle', CODE_ANCHORS)
def test_code_anchors(rel, n, needle):
    assert needle in _line(rel, n)


def test_arithmetic():
    d = 1024
    block = 12 * d * d + 15 * d
    lora = lambda r: 16 * d * r
    tied_pair_r64 = 12 * d * d + 2 * 15 * d + 2 * lora(64)
    assert block == 12_598_272 and lora(32) == 524_288
    f8 = 237_151_119 + 2 * block - tied_pair_r64
    assert f8 == 247_636_879 <= 248_176_158
    assert 235_940_279 - 18 * lora(32) == 226_503_095
    assert min(30_000_000_000 - 22_833_268_137, 7_166_731_863) == 7_166_731_863
    assert round(((1.645 + 0.84) * 0.16 / 0.0198) ** 2) == 403
    assert round(1.15 * 1220) == 1403
    planned = 1.22e9 + 1_323_815_904 + 419_110_160 + 2 * 0.6e9
    ceiling = 1.403e9 + 1_323_815_904 + 419_110_160 + 2 * 0.69e9 + 1e6
    assert round(planned / 1e6) == 4163 and round(ceiling / 1e6) == 4527 and ceiling < 5.4e9
    from research_reset.vodepth.cohort import DISK_PER_FRAME
    nat = DISK_PER_FRAME['native']
    frames = 180 * nat['ARKitScenes'] + 180 * nat['Argoverse2'] + 96 * nat['Taskonomy']
    assert round(frames / 1e8) == 41 and round(3.0 + frames / 1e9 + 1.0 + 2.9 + 2.4 + 1.0, 1) == 14.4 <= 25
    t = _text()
    for s in ('247,636,879', '226,503,095', '7,166,731,863', '≈ 4.163 GB', '≈ 4.527 GB', '1.403 GB'):
        assert s in t


# ------------------------------------------------------------------------------------------------------------------
# regression tests for defects found in the review
# ------------------------------------------------------------------------------------------------------------------
def test_regression_v6_firewall_keys():
    """The draft hashed SHA-256('v6split1:'+dataset+':'+group) with dataset = 'ARKitScenes'/'Argoverse2'.  The V6 scripts
    use 'arkitscenes'/'av2', so a V6-locked group could pass the firewall."""
    from research_reset.prep.common import v6_bucket, v6_locked
    leak = next(g for g in (f'{i}' for i in range(100000, 101000))
                if v6_bucket('arkitscenes', g) >= 80 and v6_bucket('ARKitScenes', g) < 80)
    assert v6_locked('ARKitScenes', leak)                         # locked under the true key ...
    assert v6_bucket('ARKitScenes', leak) < 80                    # ... but open under the display name
    t = _text()
    assert "key `'arkitscenes'` with the visit id" in t and "key `'av2'` with the log id" in t
    assert 'are **not** V6 keys' in t and 'visit id **or** the video id' in t
    assert "under **either** spelling, `'taskonomy'` or `'Taskonomy'`" in t
    assert "SHA-256('v6split1:'+dataset+':'+group)" not in t
    assert 'under both candidate key spellings, or stop and ask' not in t


def test_regression_check_disjoint_role_names():
    """check_disjoint ignores role names outside selection.ROLES, so 'dev_select'/'dev_estimate' would check nothing."""
    from depthModelMax.v5.selection import ROLES, SelectionError, check_disjoint
    overlap = {'ARKitScenes:1'}
    assert check_disjoint({'dev_select': overlap, 'dev_estimate': overlap}) is True     # silent no-op
    with pytest.raises(SelectionError):
        check_disjoint({'development': overlap, 'final': overlap})
    t = _text()
    for role in ('development', 'final'):
        assert role in ROLES and f"→ '{role}'" in t
    assert 'asserts that every role it passes is in ROLES' in t


def test_regression_sign_and_alignment_conventions():
    """The draft called optimal_log_scale the 'signed log-scale error'; it is the multiplicative correction, with the
    opposite sign to S7's signed log, and S7's 'aligned' is median-scaled, not oracle-scalar."""
    from research_reset.evaluation.metrics import optimal_log_scale
    g = np.array([1.0, 2.0, 4.0, 8.0])
    d = 2.0 * g                                                    # prediction too far by 2x
    y_star = optimal_log_scale(d, g)
    s7_signed = float(np.median(np.log(d / g)))
    assert y_star == pytest.approx(-math.log(2)) and s7_signed == pytest.approx(math.log(2))
    g2 = np.array([1.0, 2.0, 3.0, 4.0, 5.0]); d2 = np.array([0.5, 1.0, 1.0, 3.0, 4.0]) * g2
    oracle = float(np.mean(np.abs(math.exp(optimal_log_scale(d2, g2)) * d2 - g2) / g2))
    med = float(np.mean(np.abs(d2 * math.exp(-np.median(np.log(d2 / g2))) - g2) / g2))
    assert oracle == pytest.approx(0.5) and med == pytest.approx(1.1)   # the two "aligned" numbers differ
    t = _text()
    assert 'Signed log-scale error: s_i = `optimal_log_scale' not in t
    assert 'factor that **multiplies** the prediction' in t and 'opposite sign to y\\*' in t
    assert 'aligned_median' in t and 'the median of y\\*_i (§6)' in t


def test_regression_scoring_protocol_is_l4521():
    """The draft labelled numbers 'common ≤ 0.4 MP' but scored on the native GT grid; l.4521's protocol (dev_eval) resizes
    image and label jointly.  Also pins the fov_x rule: K and width must come from the same grid."""
    from research_reset.data import interface as DI
    from research_reset.evaluation import dev_eval
    h, w, fx = 600, 800, 700.0
    rng = np.random.default_rng(0)
    K = np.array([[fx, 0, (w - 1) / 2], [0, fx, (h - 1) / 2], [0, 0, 1]], np.float64)
    s = DI.DepthSample(rgb=rng.integers(0, 255, (h, w, 3), dtype=np.uint8), depth=rng.uniform(1, 5, (h, w)).astype(np.float32),
                       valid=np.ones((h, w), bool), K=K)
    r = dev_eval._prep(s, 400_000)
    H, W = r.hw
    f = math.sqrt(400_000 / (h * w))
    assert (H, W) == (round(h * f), round(w * f)) == (548, 730) and r.rgb.shape[:2] == (H, W)
    assert H * W == 400_040                                            # rounded sides: may exceed 400,000 slightly
    fov = lambda width, f: math.degrees(2 * math.atan(width / (2 * f)))
    assert fov(W, r.K[0, 0]) == pytest.approx(fov(w, fx), abs=0.05)   # same grid: invariant
    assert abs(fov(W, fx) - fov(w, fx)) > 4                            # mixed grids: wrong by > 4 degrees
    t = _text()
    assert 'resampled to the native GT grid' not in t
    assert '`dev_eval._prep`' in t and 'No prediction is resampled' in t
    assert '600 × 800 → 548 × 730 = 400,040' in t
    assert 'from the resized K and the resized width W' in t


def test_regression_apply_mask_and_min_pixels():
    t = _text()
    assert "`apply_mask=False` (l.3852): the teacher mask never removes a scored pixel" in t
    assert 'fewer than 50 scored pixels is excluded from every row' in t and 'fewer than 10 scored pixels' not in t


def test_regression_e003_row_order_and_row0a():
    """Rows 1-3 must be the decisive read (L@T_off dev, L@1200 dev, L@1200 train); the draft ran L@T_off train first, so
    a cap stop could leave only the secondary read.  Row 0a needs its own decisive read."""
    t = _text()
    rows = re.search(r'\*\*Rows\*\* \(fixed order\).*?\n((?:\d\. .*\n)+)', t).group(1).splitlines()
    assert rows[:4] == ['1. L@T_off, dev-select.', '2. L@1200, dev-select.', '3. L@1200, train-bucket.',
                        '4. L@T_off, train-bucket.']
    assert '**If row 0a fires** (T_off ≤ 1,800)' in t and 'H_c,d = H_off,c,d(T_off)' in t
    assert 'H_off,c,d(T_off) + P_c,d is never used' in t
    assert '**Band order** for "lower"' in t


def test_regression_cap_rule_not_equal_thirds():
    """Equal thirds of 0.6 GB leave Taskonomy about 5 buildings at >= 40 MB each, against l.4262's default of about 12."""
    assert int(0.6e9 / 3 // 40e6) == 5 < 12
    t = _text()
    assert 'Per-family caps default to equal thirds' not in t
    assert 'appended to this file as a dated amendment, before any frame is fetched (l.4262)' in t


def test_regression_licence_command(tmp_path):
    """`prepare_data.sh accept` without RR_* variables creates ~/rr_work outside the scratch root and stops at need_venv
    (which points at building a new venv).  The registered command sets RR_VENV, RR_HOME and RR_DATA.  Both runs below
    refuse the prompt, so nothing is accepted."""
    t = _text()
    m = re.search(r'`(cd /Users/Shared/Code/Projects/VisualOdometry && RR_VENV=\S+ RR_HOME=\S+ RR_DATA=\S+ '
                  r'bash research_reset/deploy/prepare_data.sh accept)`', t)
    assert m, 'registered licence command missing'
    cmd = m.group(1)
    assert 'RR_VENV=/Users/Shared/Code/Globals/globalEnv ' in cmd
    assert f'RR_HOME=/Users/Shared/Code/Projects/VisualOdometry/{SCRATCH_VOD}rr_home ' in cmd
    assert f'RR_DATA=/Users/Shared/Code/Projects/VisualOdometry/{SCRATCH_VOD}data ' in cmd
    script = REPO / 'research_reset' / 'deploy' / 'prepare_data.sh'
    venv = Path(sys.prefix)
    if not (venv / 'bin' / 'python').exists():
        pytest.skip('no venv-style interpreter prefix')
    base = {k: v for k, v in os.environ.items() if not k.startswith('RR_')}
    bare = subprocess.run(['bash', str(script), 'accept'], input='no\n', text=True, capture_output=True, timeout=60,
                          env=dict(base, HOME=str(tmp_path / 'home_a')))
    assert bare.returncode == 2 and 'setup_environment.sh' in bare.stderr
    assert (tmp_path / 'home_a' / 'rr_work' / 'data').is_dir()               # written outside any scratch root
    env = dict(base, HOME=str(tmp_path / 'home_b'), RR_VENV=str(venv), RR_HOME=str(tmp_path / 'vod' / 'rr_home'),
               RR_DATA=str(tmp_path / 'vod' / 'data'))
    ok = subprocess.run(['bash', str(script), 'accept'], input='no\n', text=True, capture_output=True, timeout=60, env=env)
    assert ok.returncode == 1 and 'nothing recorded' in ok.stdout
    assert not (tmp_path / 'home_b' / 'rr_work').exists()
    assert not (tmp_path / 'vod' / 'data' / 'LICENCES_ACCEPTED.json').exists()


def test_regression_cleanup_keeps_byte_ledger():
    t = _text()
    assert 'Copy `vod/downloads.jsonl`' in t and 'These two text records are never deleted' in t
    assert 'That byte ledger is never deleted (§9)' in t
    assert 'unlink only regular files, or symlinks themselves (never their targets)' in t and 'No rmtree' in t
    assert 'are reused read-only and are never deleted' in t


def test_regression_e008_f1_dense_only():
    assert 'on dense-GT families only (ARKitScenes, Taskonomy), as S7 did' in _text()


def test_regression_p1e_metrics_defined():
    t = _text()
    assert 'the log-scale error is \\|s\\*_i − s_gt,i\\| per image' in t
    assert 'dev-select mean error ÷ train-bucket mean error' in t
    assert 'oracle-shape diagnostics, never deployment numbers' in t


def test_regression_power_se_formula():
    """The registered SE reproduces the plan's reference size: n = 403 groups split evenly gives 80% single-mode power."""
    from scipy.stats import norm
    sigma, n, D = 0.16, 403, 3
    se = (1 / D) * math.sqrt(sum(sigma ** 2 / (n / D) for _ in range(D)))
    assert norm.cdf(math.log(1.02) / se - 1.645) == pytest.approx(0.80, abs=0.01)
    assert 'SE = (1/D)·√(Σ_d σ_g²/n_d)' in _text()


def test_regression_vitb_checksum_registered():
    t = _text()
    assert '419,110,160 B, SHA-256 16b8110e…' in t and '419110160' in _line('depthModelMax/v4/registry.py', 93)


def test_regression_citations_fixed():
    ri = _plan_lines()
    assert 'max_area 400,000' in ri[3800 - 1] and 'Every number states its protocol' in ri[4204 - 1]
    assert 'Verify the real exit status' in ri[4205 - 1]
    t = _text()
    assert '(l.3801)' not in t and 'precision and device (l.4204)' in t
    assert 'ln(L3600/L1200)' in ri[5412 - 1] and 'l.5412' in t


def test_regression_pass_marks_registered():
    """P0.1 (l.4238) needs PASS_MARKS.md, a verbatim extract of Round 15 (l.3738), hashed before any data are seen.  The
    draft called itself 'the source for PASS_MARKS.md' and registered no extract.  The ranges must sit on the headings."""
    ri = _plan_lines()
    t = _text()
    assert 'the source for PASS_MARKS.md' not in t and '`experiments/VOD-PASS_MARKS.md`' in t
    for s in ('§0 l.3832-3892', 'l.3760 and l.4250', 'l.4238-4241', 'P1 l.4280-4304', 'P5 l.4410-4515',
              '"source of truth: REASONED_IDEAS.md, Round 15"'):
        assert s in t
    assert ri[3832 - 1].startswith('### 0. Mission') and ri[3896 - 1].startswith('### 1. Architecture')
    assert 'Peak-memory pass mark' in ri[3873 - 1] and ri[3760 - 1].startswith('- **T_off**')
    assert ri[4238 - 1].startswith('**P0.1 Pre-registration.**') and 'T_off' in ri[4250 - 1]
    assert ri[4280 - 1].startswith('#### P1.') and ri[4306 - 1].startswith('#### P2b.')
    assert ri[4410 - 1].startswith('#### P5.') and ri[4517 - 1].startswith('#### P6.')
    assert ri[3725 - 1].startswith('## Round 15') and ri[4673 - 1].startswith('## Round 16')


def test_regression_records_digest_and_ledger_retention():
    t = _text()
    assert 'the sha256 of every file under `research_reset/vodepth/`, recursively' in t
    assert 'Not deleted: `vod/downloads.jsonl`' in t
