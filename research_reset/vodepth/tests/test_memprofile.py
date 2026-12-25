"""CPU-only tests for research_reset/vodepth/memprofile.py (P2a memory profiler).

Full-size models are only ever built on the meta device (shapes, no storage). Numerical tests use the reduced
`tiny_config` in float64 on CPU. Nothing touches MPS, downloads, or reads weights."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from research_reset.vodepth import memprofile as M  # noqa: E402

TOL = 1e-6          # strips vs dense: max |diff| <= TOL x RMS(dense), float64 (R16 16.R3.2 kill/bug rule)
LEVEL1 = ['embed', 'trunk', 'tap_fusion', 'focal_head', 'camera_fusion', 'scale_module', 'stem', 'decoder',
          'scale_solve', 'output_head']        # stem right before the decoder (review fix, see VODepth docstring)


def _rel(a, b):
    return ((a - b).abs().max() / b.pow(2).mean().sqrt()).item()


def _numel(module, keep=lambda name: True):
    return sum(p.numel() for n, p in module.named_parameters() if keep(n))


def _tiny(trunk='T22', expansion=4, up_kernel=1, dtype=torch.float64, seed=3):
    cfg = M.tiny_config(trunk=trunk, expansion=expansion, up_kernel=up_kernel)
    return M.build_model(cfg, 'cpu', dtype, seed=seed, std=0.2, gamma=1.0)


# --------------------------------------------------------------------------------------------------------------------
# Parameter counts (meta device: no storage is allocated)


def test_one_vitl_block_is_12_598_272_params():
    with torch.device('meta'):
        block = M.ViTBlock(1024, 16, 4)
    assert _numel(block) == 12 * 1024 ** 2 + 15 * 1024 == M.VITL_BLOCK == 12_598_272


def test_tied_pair_parts_match_r15_row3():
    with torch.device('meta'):
        shared = M.SharedWeights(1024, 4096)
        app = M.TiedApplication(1024, 16, 4096, 32)
    assert _numel(shared) == 12_582_912                                  # 12 d^2, stored once per pair
    assert _numel(app, lambda n: not n.startswith('lora.')) == 15_360     # own biases, norms, LayerScale (15 d)
    assert _numel(app, lambda n: n.startswith('lora.')) == 524_288       # LoRA r=32 on qkv, proj, fc1, fc2
    assert 10 * 12_582_912 + 20 * (15_360 + 524_288) == 136_622_080       # R15 row 3


@pytest.mark.parametrize('trunk,rank,ref', [('T22', 32, 190_983_055), ('T22', 64, 201_468_815),
                                            ('T24', 32, 204_645_263), ('T24', 64, 216_179_599),
                                            ('F9', 32, 227_713_935), ('F9', 64, 237_151_119)])
def test_totals_match_r15_and_r17(trunk, rank, ref):
    exact = M.build_model(M.full_config(trunk, rank, block_gamma=False), 'meta', randomize=False)
    assert M.count_parameters(exact)['unique_params'] == ref
    standard = M.build_model(M.full_config(trunk, rank), 'meta', randomize=False)
    counts = M.count_parameters(standard)
    assert counts['unique_params'] == ref + 3_008                        # ConvNeXt gamma: sum of block widths
    assert counts['size_gate_pass'] and counts['unique_params'] <= M.SIZE_CAP
    total = [r for r in M.r15_check(standard.cfg, counts) if r['item'] == 'total'][0]
    assert total['diff'] == 3_008 and total['unexplained_diff'] == 0


def test_components_match_r15_rows_and_report_the_decoder_discrepancy():
    cfg = M.full_config('T22')
    counts = M.count_parameters(M.build_model(cfg, 'meta', randomize=False))
    comp = counts['components']
    for key, ref in M.R15_COMPONENTS.items():
        assert comp[key] == ref, key
    assert comp['decoder_convnext'] == M.R16_CONVNEXT_STANDARD == 9_955_712
    rows = {r['item']: r for r in M.r15_check(cfg, counts)}
    assert rows['decoder_convnext_vs_R15_stated']['diff'] == 9_955_712 - 10_500_704 == -544_992
    assert rows['decoder_row6_total']['diff'] == 3_008
    for key in ('untied_blocks', 'tied_shared', 'tied_per_app', 'tied_lora'):
        assert rows[key]['diff'] == 0, key
    assert comp['untied_blocks'] == 2 * M.VITL_BLOCK
    assert comp['tied_total'] == 136_622_080


def test_expansion_1_saves_12_480_and_untied24_fails_the_size_gate():
    e4 = M.count_parameters(M.build_model(M.full_config('T22', expansion=4), 'meta', randomize=False))
    e1 = M.count_parameters(M.build_model(M.full_config('T22', expansion=1), 'meta', randomize=False))
    assert e4['unique_params'] - e1['unique_params'] == M.R16_EXPANSION1_SAVING == 12_480
    untied = M.count_parameters(M.build_model(M.full_config('untied24'), 'meta', randomize=False))
    assert untied['components']['untied_blocks'] == 24 * M.VITL_BLOCK
    assert not untied['size_gate_pass']                                  # G-L control, above the cap


# --------------------------------------------------------------------------------------------------------------------
# Layouts, grid, shapes


def test_trunk_layouts():
    sched, taps = M.trunk_schedule('T22')
    assert len(sched) == 22 and taps == (6, 11, 16, 22)
    assert [s[1] for s in sched if s[0] == 'u'] == [0, 23]
    assert len({s[1] for s in sched if s[0] == 't'}) == 10
    sched, taps = M.trunk_schedule('T24')
    assert len(sched) == 24 and taps == (6, 12, 18, 24) and len({s[1] for s in sched if s[0] == 't'}) == 11
    sched, _ = M.trunk_schedule('F9')
    assert [s[1] for s in sched if s[0] == 'u'] == [0, 19, 20, 21, 22, 23]
    assert {(s[2], s[3]) for s in sched if s[0] == 't'} == {(1 + 2 * i, 2 + 2 * i) for i in range(9)}
    assert all(s[0] == 'u' for s in M.trunk_schedule('untied24')[0])
    with pytest.raises(ValueError):
        M.trunk_schedule('T22', drop=(5,))                               # odd number of tied blocks


def test_token_grid_matches_moge_rounding():
    assert M.token_grid(1200, 4 / 3) == (30, 40)
    assert M.token_grid(1800, 4 / 3) == (37, 49)
    assert M.token_grid(3600, 4 / 3) == (52, 69)                         # 69 x 14 = 966 px (R17 weakest link)


@pytest.mark.parametrize('decoder', ['dense', 'strips'])
def test_full_size_forward_shapes_on_meta(decoder):
    model = M.build_model(M.full_config('T22'), 'meta', randomize=False).set_modes(decoder, 8)
    out = model(torch.empty(1, 3, 480, 640, device='meta'), 1200)
    assert tuple(out['shape'].shape) == (1, 2, 480, 640)
    assert tuple(out['depth'].shape) == (1, 1, 480, 640) and tuple(out['points'].shape) == (1, 3, 480, 640)
    assert model.decoder.halos() == {'level0_32ch_px': 7, 'level1_64ch_px': 10, 'level2_128ch_rows': 5,
                                     'level1_in_full_res_px': 20}


def test_strip_plan_rows():
    radii = (1, 6, 0, 6, 0)                    # head, 32-ch stage, 64->32 up, 64-ch stage, 128->64 up
    p = M.strip_plan(60, 120, 480, *radii)
    assert p == {'l0_out': (59, 121), 'l0_in': (53, 127), 'l1_out': (26, 64), 'l1_in': (20, 70), 'l2_out': (10, 35)}
    top = M.strip_plan(0, 60, 480, *radii)
    assert top['l0_in'][0] == 0 and top['l1_in'][0] == 0 and top['l2_out'][0] == 0
    bottom = M.strip_plan(420, 480, 480, *radii)
    assert bottom['l0_in'][1] == 480 and bottom['l1_in'][1] == 240 and bottom['l2_out'][1] == 120
    p3 = M.strip_plan(60, 120, 480, 1, 6, 1, 6, 1)                       # 3x3 upsamplers add their radius
    assert p3['l1_out'] == (25, 65) and p3['l1_in'] == (19, 71) and p3['l2_out'] == (8, 37)
    assert M.strip_bounds(480, 8) == [(60 * i, 60 * i + 60) for i in range(8)]
    assert M.strip_bounds(50, 8)[-1][1] == 50 and len(M.strip_bounds(50, 8)) == 8


# --------------------------------------------------------------------------------------------------------------------
# Strip exactness (float64, CPU, reduced size)


@pytest.mark.parametrize('trunk,expansion,up_kernel,n_strips,tokens', [
    ('T22', 4, 1, 8, 12),        # 48 x 64 output: 6-row strips, smaller than the 7-px halo
    ('F9', 1, 1, 8, 48),         # expansion 1 on the 32-ch stage
    ('T24', 4, 3, 5, 48),        # 3x3 upsamplers, uneven strips
    ('untied24', 1, 3, 3, 12),
])
def test_strips_match_dense_float64(trunk, expansion, up_kernel, n_strips, tokens):
    torch.manual_seed(7)
    model = _tiny(trunk, expansion, up_kernel)
    h, w = M.token_grid(tokens, 4 / 3)
    image = torch.rand(1, 3, 16 * h, 16 * w, dtype=torch.float64)
    with torch.no_grad():
        dense = model.set_modes('dense')(image, tokens)
        strips = model.set_modes('strips', n_strips, 'chunked')(image, tokens)
    for key in ('shape', 'depth', 'points', 'mask_logit', 's_star'):
        assert torch.isfinite(dense[key]).all(), key
        assert _rel(strips[key], dense[key]) <= TOL, key


def _decoder_case(expansion, up_kernel, h=4, w=5, seed=11):
    cfg = M.tiny_config(expansion=expansion, up_kernel=up_kernel)
    torch.manual_seed(seed)
    decoder = M.Decoder(cfg).double()
    with torch.no_grad():
        for name, p in decoder.named_parameters():
            p.normal_(0, 0.2) if not name.endswith('gamma') else p.fill_(1.0)
    C = cfg.channels
    x = torch.randn(1, C[0], h, w, dtype=torch.float64)
    half = torch.randn(1, C[3], 8 * h, 8 * w, dtype=torch.float64)
    full = torch.randn(1, C[4], 16 * h, 16 * w, dtype=torch.float64)
    H, W = 16 * h, 16 * w
    cam = {'f': torch.tensor([0.9 * W]), 'cx': torch.tensor([W / 2]), 'cy': torch.tensor([H / 2]),
           'sigma': torch.tensor([0.3]), 'H': H, 'W': W}
    return decoder, (x, half, full, cam)


@pytest.mark.parametrize('expansion,up_kernel', [(4, 1), (1, 1), (4, 3)])
def test_decoder_strips_exact_and_a_short_halo_is_detected(expansion, up_kernel):
    decoder, inputs = _decoder_case(expansion, up_kernel)
    with torch.no_grad():
        decoder.mode = 'dense'
        dense = decoder(*inputs)
        decoder.mode, decoder.n_strips = 'strips', 8
        strips = decoder(*inputs)
        decoder.halo_slack = 1                                          # one row too few: must be caught
        short = decoder(*inputs)
    assert _rel(strips, dense) <= TOL
    assert _rel(short, dense) > TOL


def test_chunked_scale_solve_matches_dense_float64():
    torch.manual_seed(5)
    B, K, h, w, H0, W0 = 2, 6, 5, 7, 80, 112
    sm = {'A': torch.rand(B, K, h, w, dtype=torch.float64), 'a': torch.randn(B, K, dtype=torch.float64),
          'log_pi': torch.randn(B, K, dtype=torch.float64), 'mu_s': torch.randn(B, dtype=torch.float64),
          'log_var_s': torch.randn(B, dtype=torch.float64)}
    ell = torch.randn(B, 1, H0, W0, dtype=torch.float64)
    mask = torch.randn(B, 1, H0, W0, dtype=torch.float64)
    solve = M.ScaleSolve()
    dense = solve(sm, ell, mask)
    solve.mode, solve.n_chunks = 'chunked', 8
    chunked = solve(sm, ell, mask)
    assert torch.allclose(chunked, dense, rtol=0, atol=1e-12)
    rh = M.interp_matrix(h, H0, torch.float64, 'cpu')
    rw = M.interp_matrix(w, W0, torch.float64, 'cpu')
    up = torch.nn.functional.interpolate(sm['A'], (H0, W0), mode='bilinear', align_corners=False)
    assert torch.allclose(rh @ sm['A'] @ rw.t(), up, rtol=0, atol=1e-12)


# --------------------------------------------------------------------------------------------------------------------
# Memory logger (CPU: device counters are None, process counters are recorded)


def test_logger_on_cpu_records_phases_without_mps(tmp_path):
    model = _tiny('T22', dtype=torch.float32).set_modes('strips', 8)
    image = torch.rand(1, 3, 48, 64)
    logger = M.attach_logger(model, depth=2, samples_path=tmp_path / 'samples.jsonl')
    with torch.inference_mode(), logger.region('forward'):
        model(image, 12)
    summary = logger.summary()
    logger.remove()
    phases = {p['name']: p for p in summary['phases']}
    assert [p['name'] for p in summary['phases'] if p['level'] == 1] == LEVEL1
    assert phases['forward']['level'] == 0 and phases['forward']['n_calls'] == 1
    assert phases['decoder.stages.3']['n_calls'] == 8 and phases['decoder.stages.4']['n_calls'] == 8
    assert phases['decoder.stages.0']['n_calls'] == 1 and phases['trunk.norm']['n_calls'] == 4
    assert all(p['alloc_before'] is None and p['driver_max_in'] is None for p in summary['phases'])
    if sys.platform in ('darwin', 'linux'):
        assert phases['forward']['rss_max_in'] > 0
        assert summary['peak']['peak_phase'] in LEVEL1
    assert summary['peak']['alloc_phase'] is None                         # no MPS on this path
    lines = (tmp_path / 'samples.jsonl').read_text().splitlines()
    assert len(lines) == summary['n_samples'] and json.loads(lines[-1])['where'] == 'exit:forward'
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules())


def test_attach_logger_on_a_generic_module():
    net = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))
    logger = M.attach_logger(net, depth=1, sync=False)
    with torch.no_grad(), logger.region('forward'):
        net(torch.randn(3, 8))
    names = [p['name'] for p in logger.summary()['phases']]
    logger.remove()
    assert names == ['forward', '0', '1', '2']


def test_profile_forward_two_runs_and_flops(tmp_path):
    model = _tiny('F9', expansion=1, dtype=torch.float32)
    image = torch.rand(1, 3, 48, 64)
    seen = []
    runs = M.profile_forward(model, lambda: model(image, 12), 'cpu', repeats=2, depth=2, out_dir=tmp_path,
                             on_run=lambda r: seen.append(len(r)))
    assert seen == [1, 2] and [r['empty_cache_before'] for r in runs] == [False, True]
    assert runs[0]['outputs']['depth']['shape'] == [1, 1, 48, 64] and runs[0]['outputs']['depth']['finite']
    assert (tmp_path / 'samples_run0.jsonl').exists() and (tmp_path / 'samples_run1.jsonl').exists()
    summary = M.summarize_runs(runs)
    assert summary['forward_alloc_max'] is None and summary['peak_phase'] in LEVEL1 + [None]
    flops = M.count_flops(lambda: model(image, 12), model)
    assert flops['total_flops'] > 0 and any(k.endswith('.trunk') for k in flops['per_module_gflops'])
    assert all(p.requires_grad for p in model.parameters())             # flags restored


def _teacher_args(tmp_path):
    args = M.build_parser().parse_args(['teacher', '--out', str(tmp_path), '--device', 'cpu', '--repeats', '2',
                                        '--scratch', 'none', '--flops'])
    args.argv = ['teacher', '(stub)']
    return args


def test_run_session_with_a_stub_module_writes_the_teacher_records(tmp_path):
    net = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.GELU(), nn.Conv2d(4, 1, 1))
    image = torch.rand(1, 3, 32, 32)

    def build(device, dtype):
        return net, {'unique_params': _numel(net), 'weight_bytes': 4 * _numel(net)}, lambda: net(image)

    result = M.run_session(_teacher_args(tmp_path), 'stub', {'model': 'stub'}, build)
    prof = json.loads((tmp_path / 'stub' / 'profile.json').read_text())
    assert result['status'] == prof['status'] == 'ok' and len(prof['runs']) == 2
    assert prof['summary']['peak_phase'] in ('0', '1', '2') and prof['flops']['total_flops'] > 0
    assert prof['config']['model'] == 'stub' and prof['config']['device'] == 'cpu'
    assert all(not m._forward_hooks for m in net.modules())


def test_run_session_records_a_failure_and_reraises(tmp_path):
    def build(device, dtype):
        raise RuntimeError('weights missing')

    with pytest.raises(RuntimeError):
        M.run_session(_teacher_args(tmp_path), 'broken', {'model': 'stub'}, build)
    prof = json.loads((tmp_path / 'broken' / 'profile.json').read_text())
    assert prof['status'] == 'failed' and 'weights missing' in prof['error']


def test_scratch_env_is_set_inside_the_given_root(tmp_path, monkeypatch):
    import tempfile
    monkeypatch.setattr(tempfile, 'tempdir', tempfile.tempdir)          # restored after the test
    for key in ('HF_HOME', 'TORCH_HOME', 'TMPDIR'):
        monkeypatch.setenv(key, 'unset')                                # originals restored after the test
    paths = M.set_scratch_env(tmp_path / 'vod')
    assert all(Path(os.environ[k]) == Path(v) and str(v).startswith(str(tmp_path)) for k, v in paths.items())
    assert all(Path(v).is_dir() for v in paths.values())


# --------------------------------------------------------------------------------------------------------------------
# CLI in fresh processes (tiny preset, CPU)


def _run(args, timeout=110):
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    return subprocess.run([sys.executable, '-m', 'research_reset.vodepth.memprofile', *args], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=timeout)


def test_cli_profile_tiny_cpu(tmp_path):
    res = _run(['profile', '--preset', 'tiny', '--config', 'F9', '--decoder', 'strips', '--expansion', '1',
                '--tokens', '12', '--device', 'cpu', '--repeats', '1', '--flops', '--scratch', 'none',
                '--out', str(tmp_path)])
    assert res.returncode == 0, res.stderr[-2000:]
    (run_dir,) = [p for p in tmp_path.iterdir() if p.is_dir()]
    prof = json.loads((run_dir / 'profile.json').read_text())
    assert prof['status'] == 'ok' and prof['config']['decoder_mode'] == 'strips'
    assert prof['summary']['peak_phase'] in LEVEL1 and prof['flops']['total_flops'] > 0
    assert prof['model']['unique_params'] > 0 and prof['model']['r15_check'][0]['comparable'] is False
    env = json.loads((run_dir / 'environment.json').read_text())
    assert len(env['code_identity_v5']) == 64 and env['git_head']
    assert 'memprofile.py' in env['vodepth_sha256'] and len(env['vodepth_digest']) == 64
    for name in ('config.json', 'command.txt', 'per_phase.csv', 'samples_run0.jsonl'):
        assert (run_dir / name).exists(), name


def test_cli_sweep_tiny_cpu_runs_each_configuration_in_a_fresh_process(tmp_path):
    res = _run(['sweep', '--preset', 'tiny', '--configs', 'T22', '--decoders', 'dense,strips', '--expansions', '4',
                '--tokens', '12', '--device', 'cpu', '--repeats', '1', '--scratch', 'none', '--out', str(tmp_path)])
    assert res.returncode == 0, res.stderr[-2000:]
    summary = json.loads((tmp_path / 'summary.json').read_text())
    assert summary['status'] == 'ok' and len(summary['runs']) == 2
    assert all(r['returncode'] == 0 and r['status'] == 'ok' for r in summary['runs'])
    (cmp_row,) = summary['comparisons']
    assert cmp_row['strip_kill_rule'].startswith('not evaluable')       # CPU has no driver counter
    assert (tmp_path / 'runs.csv').exists()
    for run in summary['runs']:
        assert (tmp_path / run['tag'] / 'stdout.log').exists()


# --------------------------------------------------------------------------------------------------------------------
# Regression tests for the review fixes (2026-12-24)


def test_stem_maps_are_not_resident_while_the_trunk_runs():
    """The stem's two maps (59 MB at 1200 tokens) used to be computed first and kept alive through the trunk."""
    model = _tiny('T22', dtype=torch.float32)
    order, stem_out = [], []
    for name in ('trunk', 'scale_module', 'stem', 'decoder'):
        getattr(model, name).register_forward_pre_hook(lambda m, a, n=name: order.append(n))
    model.stem.register_forward_hook(lambda m, a, out: stem_out.append(out))
    with torch.no_grad():
        model(torch.rand(1, 3, 48, 64), 12)
    assert order == ['trunk', 'scale_module', 'stem', 'decoder'] and len(stem_out) == 1
    assert list(dict(model.named_children())) == LEVEL1


def test_logger_refuses_an_existing_samples_file_and_leaves_no_hooks(tmp_path):
    """Append mode mixed the samples of two processes that reused a run folder."""
    path = tmp_path / 'samples.jsonl'
    path.write_text('{"earlier": true}\n')
    net = nn.Sequential(nn.Linear(4, 4), nn.ReLU())
    with pytest.raises(FileExistsError):
        M.attach_logger(net, samples_path=path)
    assert path.read_text() == '{"earlier": true}\n'
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in net.modules())


def _stub_build(net, image):
    def build(device, dtype):
        return net, {'unique_params': _numel(net), 'weight_bytes': 4 * _numel(net)}, lambda: net(image)
    return build


def test_run_session_never_overwrites_a_finished_run(tmp_path):
    net = nn.Sequential(nn.Conv2d(3, 2, 1))
    build = _stub_build(net, torch.rand(1, 3, 8, 8))
    M.run_session(_teacher_args(tmp_path), 'stub', {'model': 'stub'}, build)
    before = {p.name: p.read_bytes() for p in (tmp_path / 'stub').iterdir()}
    with pytest.raises(SystemExit):
        M.run_session(_teacher_args(tmp_path), 'stub', {'model': 'stub'}, build)
    assert {p.name: p.read_bytes() for p in (tmp_path / 'stub').iterdir()} == before


def _sweep_args(out, *extra):
    args = M.build_parser().parse_args(['sweep', '--preset', 'tiny', '--configs', 'T22', '--expansions', '4',
                                        '--tokens', '12', '--device', 'cpu', '--repeats', '1', '--scratch', 'none',
                                        '--out', str(out), *extra])
    args.argv = ['sweep', '(test)']
    return args


def test_sweep_refuses_to_replace_earlier_results_before_writing_anything(tmp_path):
    args = _sweep_args(tmp_path / 'a')
    (*_, tag) = M.sweep_plan(args)[1]                                   # the strips run
    (tmp_path / 'a' / tag).mkdir(parents=True)
    (tmp_path / 'a' / tag / 'profile.json').write_text('{"status": "ok"}')
    with pytest.raises(SystemExit):
        M.cmd_sweep(args)
    assert sorted(p.name for p in (tmp_path / 'a').iterdir()) == [tag]   # no summary.json, logs or other runs
    (tmp_path / 'b').mkdir()
    (tmp_path / 'b' / 'summary.json').write_text('{}')
    with pytest.raises(SystemExit):
        M.cmd_sweep(_sweep_args(tmp_path / 'b'))
    assert (tmp_path / 'b' / 'summary.json').read_text() == '{}'


def test_run_tags_differ_for_every_option_that_changes_the_run():
    base = ['profile', '--out', 'x', '--preset', 'tiny']
    variants = [[], ['--no-block-gamma'], ['--up-kernel', '3'], ['--no-antialias'], ['--drop', '5,6'],
                ['--input-hw', '480', '480'], ['--aspect', '1.0'], ['--seed', '1'], ['--depth', '1'], ['--no-sync'],
                ['--no-sample-all'], ['--rank', '8'], ['--mode', 'K']]
    tags = []
    for v in variants:
        ns = M.build_parser().parse_args(base + v)
        tags.append(M.run_tag(ns, M.make_config(ns)))
    assert len(set(tags)) == len(tags)


def test_input_geometry_takes_the_aspect_from_the_image():
    ns = M.build_parser().parse_args(['profile', '--out', 'x', '--input-hw', '480', '480'])
    assert M.input_geometry(ns) == (1.0, 35, 35, 480, 480)              # forward() uses W / H, not --aspect
    ns = M.build_parser().parse_args(['profile', '--out', 'x'])
    assert M.input_geometry(ns) == (4 / 3, 30, 40, 480, 640)


def test_mps_fallback_is_refused_unless_allowed(monkeypatch):
    monkeypatch.setenv('PYTORCH_ENABLE_MPS_FALLBACK', '1')
    with pytest.raises(SystemExit):
        M.check_mps_fallback(torch.device('mps'))                       # a device object; nothing runs on MPS
    M.check_mps_fallback(torch.device('mps'), allow=True)
    M.check_mps_fallback(torch.device('cpu'))
    monkeypatch.delenv('PYTORCH_ENABLE_MPS_FALLBACK')
    M.check_mps_fallback(torch.device('mps'))


class _Boom(nn.Module):
    def forward(self, x):
        raise RuntimeError('unsupported op')


def test_a_failed_forward_records_the_phase_where_it_failed(tmp_path):
    net = nn.Sequential(nn.Linear(4, 4), nn.Sequential(nn.ReLU(), _Boom()))
    seen = []
    with pytest.raises(RuntimeError):
        M.profile_forward(net, lambda: net(torch.randn(2, 4)), 'cpu', repeats=1, depth=2, out_dir=tmp_path,
                          on_run=lambda runs: seen.append(runs[-1]))
    (run,) = seen
    assert run['open_phases'] == ['1', '1.1'] and 'unsupported op' in run['error']
    assert [p['name'] for p in run['phases']] == ['forward', '0', '1.0']
    assert all(not m._forward_hooks for m in net.modules())


def _entry(config, decoder, expansion, driver, status='ok'):
    summary = {'cold_forward_driver_max': driver, 'forward_driver_max': driver, 'peak_phase': 'decoder'}
    return {'config': config, 'decoder': decoder, 'expansion': expansion, 'status': status,
            'summary': summary if status == 'ok' else {}}


def test_comparisons_keep_failed_pairs_and_apply_the_150_mb_rule_to_both_r3_6_levers():
    entries = [_entry('T22', 'dense', 4, 1_000_000_000), _entry('T22', 'strips', 4, 849_000_000),
               _entry('T22', 'dense', 1, 800_000_000), _entry('T22', 'strips', 1, None, status='failed'),
               _entry('F9', 'dense', 4, 1_000_000_000), _entry('F9', 'strips', 4, 900_000_001)]
    rows = {(r['config'], r['expansion']): r for r in M.compare_runs(entries)}
    assert rows[('T22', 4)]['strip_kill_rule'].startswith('strips pass')             # 151 MB
    assert rows[('T22', 4)]['cold_forward_driver_saving_bytes'] == 151_000_000
    assert rows[('F9', 4)]['strip_kill_rule'].startswith('KILL strips')             # 99.999999 MB
    assert rows[('T22', 1)]['strip_kill_rule'].startswith('not evaluable')          # failed arm is reported
    assert rows[('T22', 1)]['strips_status'] == 'failed'
    exp = {(r['config'], r['decoder']): r for r in M.compare_expansions(entries)}
    assert exp[('T22', 'dense')]['expansion1_kill_rule'].startswith('expansion 1 pass')   # 200 MB
    assert exp[('T22', 'strips')]['expansion1_kill_rule'].startswith('not evaluable')


def test_teacher_checkpoint_is_found_read_only_and_sha256_verified(tmp_path, monkeypatch):
    import dataclasses
    import hashlib
    for key in ('HF_HOME', 'TORCH_HOME', 'HF_HUB_OFFLINE', 'RR_CKPT_VITL', 'RR_CKPT_VITB'):
        if key in os.environ:                                           # assets.py sets these at import:
            monkeypatch.setenv(key, os.environ[key])                    # restore them after the test
        else:
            monkeypatch.delenv(key, raising=False)
    from research_reset.vodepth import assets
    blob = tmp_path / 'model.pt'
    blob.write_bytes(b'not a real checkpoint')
    fake = dataclasses.replace(assets.ASSETS['moge2_vitl'], path=blob, size=blob.stat().st_size, env=None, reuse=(),
                               sha256=hashlib.sha256(blob.read_bytes()).hexdigest())
    monkeypatch.setitem(assets.ASSETS, 'moge2_vitl', fake)
    found = M.teacher_checkpoint('moge2_vitl')
    assert found['path'] == str(blob) and found['sha256'] == found['expected_sha256'] == fake.sha256
    monkeypatch.setitem(assets.ASSETS, 'moge2_vitl', dataclasses.replace(fake, sha256='0' * 64))
    with pytest.raises(FileNotFoundError):
        M.teacher_checkpoint('moge2_vitl')
    assert blob.read_bytes() == b'not a real checkpoint'


def test_params_records_the_code_digest_and_never_overwrites(tmp_path, capsys):
    out = tmp_path / 'params.json'
    assert M.main(0, 'memprofile', 'params', '--configs', 'T22', '--out', str(out)) == 0
    rec = json.loads(out.read_text())
    assert len(rec['environment']['code_identity_v5']) == 64 and len(rec['environment']['vodepth_digest']) == 64
    assert rec['rows'][0]['counts']['unique_params'] == 190_983_055 + 3_008
    with pytest.raises(SystemExit):
        M.main(0, 'memprofile', 'params', '--configs', 'T22', '--out', str(out))
    capsys.readouterr()


def test_scratch_env_refuses_a_symlinked_scratch_root(tmp_path):
    outside = tmp_path / 'outside'
    outside.mkdir()
    (tmp_path / 'campaign').mkdir()
    (tmp_path / 'campaign' / 'vod').symlink_to(outside)
    with pytest.raises(RuntimeError):
        M.set_scratch_env(tmp_path / 'campaign' / 'vod')
    assert list(outside.iterdir()) == []
