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


# --------------------------------------------------------------------------------------------------------------------
# ALG-1: exact-fit-heap memory accounting (allocator policy, h*N^2 prediction, residuals, ratios). No MPS anywhere:
# policies are validated and recorded on the CPU; device counters are synthetic where a test needs them.

LOW, HIGH, MARK = M.MPS_LOW_ENV, M.MPS_HIGH_ENV, M.POLICY_EXEC_ENV
RMM = 26_800_603_136                       # torch.mps.recommended_max_memory() recorded by E001 (environment.json)
E001_F9_STRIPS_1200 = (1_151_747_840, 2_417_426_432)     # forward alloc / driver max, VOD-E001 F9 r64 strips8 e4
E001_TEACHER_L_1200 = (1_635_512_576, 2_320_482_304)     # same, MoGe-2 ViT-L forward at 1200 tokens


def _profile_args(*extra):
    args = M.build_parser().parse_args(['profile', '--out', 'x', *extra])
    args.argv = ['profile', '--out', 'x', *extra]
    return args


def test_policy_options_default_to_no_change_and_are_validated():
    assert M.mps_policy_request(_profile_args(), environ={LOW: '0.5'}) == {}         # no flag -> nothing changes
    assert M.mps_policy_request(_profile_args('--mps-low-watermark', '0.02'), environ={}) == {LOW: '0.02'}
    assert M.mps_policy_request(_profile_args('--mps-low-watermark', '0.02', '--mps-high-watermark', '1.0'),
                                environ={}) == {LOW: '0.02', HIGH: '1.0'}
    refused = [('--mps-low-watermark', '0'),                                         # 0 disables the check ...
               ('--mps-low-watermark', '-0.1'), ('--mps-low-watermark', 'nan'), ('--mps-low-watermark', 'inf'),
               ('--mps-high-watermark', '0'),                                        # removes the upper limit
               ('--mps-high-watermark', '1.8'),                                      # raises it above the default
               ('--mps-low-watermark', '1.2', '--mps-high-watermark', '1.0')]        # low > high
    for flags in refused:
        with pytest.raises(SystemExit):
            M.mps_policy_request(_profile_args(*flags), environ={}, unified=True)
    # ... unless explicitly requested
    assert M.mps_policy_request(_profile_args('--mps-low-watermark', '0', '--allow-zero-low-watermark'),
                                environ={}) == {LOW: '0.0'}
    # the effective pair is checked as torch checks it: inherited / default values count
    with pytest.raises(SystemExit):
        M.mps_policy_request(_profile_args('--mps-low-watermark', '1.6'), environ={HIGH: '1.5'})
    with pytest.raises(SystemExit):                                                  # default low 1.4 > high 1.0
        M.mps_policy_request(_profile_args('--mps-high-watermark', '1.0'), environ={}, unified=True)
    assert M.mps_policy_request(_profile_args('--mps-high-watermark', '1.0'), environ={},
                                unified=False) == {HIGH: '1.0'}                      # discrete default low is 1.0
    assert M.mps_policy_request(_profile_args('--mps-low-watermark', '1.9'), environ={HIGH: '0'}) == {LOW: '1.9'}
    with pytest.raises(SystemExit):                                                  # high 0 -> bound 2.0 (torch)
        M.mps_policy_request(_profile_args('--mps-low-watermark', '2.1'), environ={HIGH: '0'})
    with pytest.raises(SystemExit):                                                  # strtod would read junk as 0
        M.mps_policy_request(_profile_args('--mps-low-watermark', '0.02'), environ={HIGH: 'junk'})
    with pytest.raises(SystemExit):
        M.build_parser().parse_args(['profile', '--out', 'x', '--latency-repeats', '-1'])


class _Exec(Exception):
    pass


def _fake_execve(calls):
    def execve(path, argv, env):
        calls.append((path, list(argv), dict(env)))
        raise _Exec()
    return execve


def test_apply_policy_reexecs_unless_the_value_was_in_the_start_environment():
    calls = []
    args = _profile_args('--mps-low-watermark', '0.02')
    with pytest.raises(_Exec):
        M.apply_mps_policy(args, _fake_execve(calls), environ={'PYTHONPATH': '/elsewhere', HIGH: '1.5'},
                           start_env={})
    ((path, argv, env),) = calls
    assert path == sys.executable and argv == [sys.executable, '-m', 'research_reset.vodepth.memprofile', *args.argv]
    assert env[LOW] == '0.02' and env[MARK] == '1' and env[HIGH] == '1.5'          # inherited value kept
    assert env['PYTHONPATH'].split(os.pathsep) == [str(M.ROOT), '/elsewhere']
    # value present when the interpreter started: no re-exec, and how it got there is recorded
    assert M.apply_mps_policy(args, _fake_execve(calls), environ={LOW: '0.02'},
                              start_env={LOW: '0.02', MARK: '1'}) == 'exec'
    assert M.apply_mps_policy(args, _fake_execve(calls), environ={LOW: '0.02'},
                              start_env={LOW: '0.02'}) == 'environment at interpreter start'
    assert len(calls) == 1
    # set from Python after start (os.environ only): not trusted -> re-exec
    with pytest.raises(_Exec):
        M.apply_mps_policy(args, _fake_execve(calls), environ={LOW: '0.02'}, start_env={})
    with pytest.raises(_Exec):                                                       # changed after start
        M.apply_mps_policy(args, _fake_execve(calls), environ={LOW: '0.5'}, start_env={LOW: '0.02'})
    # a re-executed process that still lacks it stops instead of looping
    with pytest.raises(SystemExit):
        M.apply_mps_policy(args, _fake_execve(calls), environ={}, start_env={MARK: '1'})
    assert len(calls) == 3
    assert M.apply_mps_policy(_profile_args(), _fake_execve(calls), environ={LOW: 'junk'}, start_env={}) == \
        'not requested'
    assert len(calls) == 3


def test_main_reexecs_before_anything_is_written_or_built(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(M, 'START_ENV', {})
    monkeypatch.setattr(os, 'execve', _fake_execve(calls))
    monkeypatch.setattr(M, 'cmd_profile', lambda args: pytest.fail('cmd_profile ran before the re-exec'))
    monkeypatch.setattr(M, 'cmd_teacher', lambda args: pytest.fail('cmd_teacher ran before the re-exec'))
    for command in ('profile', 'teacher'):
        with pytest.raises(_Exec):
            M.main(0, 'memprofile', command, '--out', str(tmp_path), '--device', 'cpu', '--scratch', 'none',
                   '--mps-low-watermark', '0.02')
    assert [c[1][3] for c in calls] == ['profile', 'teacher'] and list(tmp_path.iterdir()) == []


def test_env_snapshot_is_taken_before_torch_is_imported():
    src = Path(M.__file__).read_text().splitlines()
    snap = next(i for i, line in enumerate(src) if line.startswith('START_ENV = '))
    first_torch = next(i for i, line in enumerate(src) if line.startswith('import torch'))
    assert snap < first_torch
    code = ('import sys, research_reset.vodepth.memprofile as M; '
            'print(M.TORCH_IMPORTED_BEFORE_SNAPSHOT, M.START_ENV[M.MPS_LOW_ENV], "torch" in sys.modules)')
    env = {k: v for k, v in os.environ.items() if k not in (LOW, HIGH, MARK)}
    env.update({LOW: '0.02', 'PYTHONPATH': os.pathsep.join([str(ROOT), os.environ.get('PYTHONPATH', '')])})
    res = subprocess.run([sys.executable, '-c', code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=110)
    assert res.returncode == 0, res.stderr[-2000:]
    assert res.stdout.split() == ['False', '0.02', 'True']    # snapshot before torch loaded; torch loaded after


def test_score_bytes_match_the_e001_driver_steps():
    """h N^2 4 for N = token grid + CLS; rounded to the 2 MiB heap quantum it equals E001's trunk.apps.0 driver
    growth at 1200 tokens (94,371,840 B, MEASURED per_phase.csv). 3600 tokens is a 52 x 69 grid: N = 3589."""
    g1200 = M.attention_geometry(16, M.token_grid(1200, 4 / 3))
    assert g1200['tokens_N'] == 1201 and g1200['score_bytes'] == 16 * 1201 ** 2 * 4 == 92_313_664
    assert M.heap_round(g1200['score_bytes']) == 45 * 2 * 1024 ** 2 == 94_371_840
    g3600 = M.attention_geometry(16, M.token_grid(3600, 4 / 3))
    assert g3600['tokens_N'] == 3589 and g3600['score_bytes'] == 824_378_944
    assert M.heap_round(g3600['score_bytes']) == 826_277_888 and M.heap_round(2 * 1024 ** 2) == 2 * 1024 ** 2
    assert M.attention_score_bytes(12, 1201, 2) == 12 * 1201 ** 2 * 2                # ViT-B heads, fp16 itemsize
    student = M.attention_from_config({'model': {'heads': 16, 'trunk': 'F9'}, 'token_grid': [30, 40],
                                       'dtype': 'float32'})
    teacher = M.attention_from_config({'model': 'moge2_vitl', 'token_grid': [30, 40], 'dtype': 'float32'})
    vitb = M.attention_from_config({'model': 'moge2_vitb', 'token_grid': [30, 40], 'dtype': 'float32'})
    assert student['score_bytes'] == teacher['score_bytes'] == 92_313_664 and vitb['heads'] == 12
    assert M.attention_from_config({'model': 'stub'}) is None


def test_memory_accounting_columns_and_the_20_and_50_percent_rules():
    att = {'heads': 1, 'tokens_N': 10, 'itemsize': 1, 'score_bytes': 100}
    cases = [(120, 1.2, True, False), (121, 1.21, False, False), (80, 0.8, True, False), (150, 1.5, False, False),
             (151, 1.51, False, True), (40, 0.4, False, True), (200, 2.0, False, True)]
    for resid, ratio, within, beyond in cases:
        row = M.memory_accounting({'forward_alloc_max': 1000, 'forward_driver_max': 1000 + resid,
                                   'cold_forward_alloc_max': 900, 'cold_forward_driver_max': 950,
                                   'forward_driver_minus_alloc_max': 130}, att)
        assert row['residual_peak_bytes'] == resid and row['residual_peak_over_pred'] == pytest.approx(ratio)
        assert row['residual_within_20pct'] is within and row['residual_beyond_50pct'] is beyond, resid
        assert row['cold_residual_peak_bytes'] == 50 and row['cold_residual_peak_over_pred'] == 0.5
        assert row['residual_simultaneous_max_bytes'] == 130 and row['residual_simultaneous_over_pred'] == 1.3
        assert row['driver_exact_fit_pred_bytes'] == 1100 and row['attn_score_heap_bytes_pred'] == 2 * 1024 ** 2
    cpu = M.memory_accounting({'forward_alloc_max': None, 'forward_driver_max': None}, att)   # no device counters
    assert cpu['residual_peak_bytes'] is None and cpu['residual_within_20pct'] is None
    assert cpu['driver_exact_fit_pred_bytes'] is None and cpu['attn_score_bytes_pred'] == 100
    assert M.memory_accounting({}, None)['attn_score_bytes_pred'] is None


def test_student_teacher_ratios_reproduce_the_e001_and_synthesis_numbers():
    """E001 at 1200 tokens: driver ratio 1.04 and allocated ratio 0.704 (MEASURED); ALG-1's exact-fit prediction
    (1.152 + 0.092) / (1.636 + 0.092) = 0.72 (synthesis table row 1, DERIVED)."""
    att = M.attention_geometry(16, (30, 40))
    student = {'forward_alloc_max': E001_F9_STRIPS_1200[0], 'forward_driver_max': E001_F9_STRIPS_1200[1]}
    teacher = {'forward_alloc_max': E001_TEACHER_L_1200[0], 'forward_driver_max': E001_TEACHER_L_1200[1]}
    student.update(M.memory_accounting(student, att))
    teacher.update(M.memory_accounting(teacher, att))
    r = M.teacher_ratios(student, [teacher])
    assert r['teacher_n'] == 1 and r['teacher_forward_alloc_max'] == E001_TEACHER_L_1200[0]
    assert r['alloc_ratio_vs_teacher'] == pytest.approx(0.7042, abs=1e-4)
    assert r['driver_ratio_vs_teacher'] == pytest.approx(1.0418, abs=1e-4)
    assert r['driver_exact_fit_pred_ratio_vs_teacher'] == pytest.approx(0.7200, abs=1e-4)
    assert r['footprint_ratio_vs_teacher'] is None and r['latency_ratio_vs_teacher'] is None   # not given
    assert student['residual_peak_bytes'] == 1_265_678_592                           # default policy: 13.7 x pred
    assert student['residual_within_20pct'] is False and student['residual_beyond_50pct'] is True
    two = M.teacher_ratios({'forward_alloc_max': 10}, [{'forward_alloc_max': 4}, {'forward_alloc_max': 6}])
    assert two['teacher_forward_alloc_max'] == 5 and two['alloc_ratio_vs_teacher'] == 2 and two['teacher_n'] == 2


def test_allocator_policy_record():
    p = M.allocator_policy('mps', RMM, 'exec', environ={LOW: '0.02'}, start_env={LOW: '0.02'}, unified=True)
    assert p['low_watermark_ratio'] == 0.02 and p['low_source'] == 'env' and p['applies'] is True
    assert p['high_watermark_ratio'] == M.MPS_HIGH_DEFAULT and p['high_source'] == 'default'
    assert p['low_watermark_limit_bytes'] == int(0.02 * RMM) == 536_012_062
    assert p['high_watermark_limit_bytes'] == int(1.7 * RMM)
    assert p['pressure_from_first_allocation'] is False and p['policy_key'] == 'low=0.02,high=default'
    assert p['low_ratio_below_which_pressure_from_start'] == pytest.approx(3.9125e-5, rel=1e-4)
    assert p['env_changed_after_start'] is False and p['applied_via'] == 'exec'
    tiny = M.allocator_policy('mps', RMM, 'exec', environ={LOW: '1e-05'}, start_env={LOW: '1e-05'}, unified=True)
    assert tiny['low_watermark_limit_bytes'] == 268_006 and tiny['pressure_from_first_allocation'] is True
    d = M.allocator_policy('mps', RMM, environ={}, start_env={}, unified=True)
    assert (d['low_watermark_ratio'], d['policy_key'], d['applied_via']) == (1.4, 'low=default,high=default',
                                                                             'not requested')
    assert M.allocator_policy('mps', RMM, environ={}, start_env={}, unified=False)['low_watermark_ratio'] == 1.0
    inherited = M.allocator_policy('cpu', None, environ={HIGH: '1.2'}, start_env={HIGH: '1.2'})
    assert inherited['applied_via'].startswith('not requested (inherited') and inherited['applies'] is False
    assert inherited['low_watermark_limit_bytes'] is None and inherited['recommended_max_memory'] is None
    off = M.allocator_policy('mps', RMM, environ={LOW: '0'}, start_env={LOW: '0'}, unified=True)
    assert off['low_watermark_check_disabled'] is True and off['low_watermark_limit_bytes'] is None
    cols = M.policy_columns(p)
    assert set(cols) == set(M.POLICY_COLS) and cols['mps_low_watermark_env'] == '0.02'


def test_measurement_protocol_matches_e001_style_and_new_configs():
    e001 = {'device': 'mps', 'dtype': 'float32', 'tokens': 1200, 'input_hw': [480, 640], 'batch': 1, 'repeats': 2,
            'logger_depth': 2, 'sync': True, 'sample_all': True, 'mps_fallback_enabled': False, 'model': 'moge2_vitl'}
    new = dict(e001, model={'trunk': 'F9'}, mps_low_watermark=None, latency_repeats=0, attention={'heads': 16})
    h = M.protocol_digest(M.measurement_protocol(e001, {LOW: None, HIGH: None}))
    assert M.protocol_digest(M.measurement_protocol(new, {})) == h                    # new default run ~ E001 rows
    assert M.protocol_digest(M.measurement_protocol(new, {LOW: '0.02'})) != h          # policy is part of it
    assert M.protocol_digest(M.measurement_protocol(new, {LOW: '0.020'})) == \
        M.protocol_digest(M.measurement_protocol(new, {LOW: '0.02'}))                 # canonical ratio
    assert M.protocol_digest(M.measurement_protocol(dict(new, tokens=3600), {})) != h
    assert M.protocol_digest(M.measurement_protocol(dict(new, device='mps:0'), {})) == h


def test_introspected_teacher_geometry():
    class Attn(nn.Module):
        def __init__(self, heads):
            super().__init__()
            self.num_heads = heads

    class ViT(nn.Module):
        def __init__(self, heads=(16, 16), regs=0):
            super().__init__()
            self.num_register_tokens = regs
            self.blocks = nn.ModuleList([Attn(h) for h in heads])

    expected = M.TEACHER_ATTENTION['moge2_vitl']
    geom, check = M.introspect_attention(ViT(), (30, 40), 4, expected)
    assert geom['score_bytes'] == 92_313_664 and check['matches_expected'] is True
    geom, check = M.introspect_attention(ViT(regs=4), (30, 40), 4, expected)
    assert geom['tokens_N'] == 1205 and check['matches_expected'] is False
    geom, check = M.introspect_attention(ViT(heads=(16, 8)), (30, 40), 4, expected)
    assert geom is None and check['matches_expected'] is None and check['heads_found'] == [8, 16]


def _counting_device_memory(state):
    def device_memory(device):
        state['n'] += 1
        n = state['n']
        return {'alloc': 1000 + (n % 3), 'driver': 2000 + 5 * n}          # driver - alloc grows with every sample
    return device_memory


def test_logger_residual_equals_the_samples_file_and_excludes_the_release_sample(tmp_path, monkeypatch):
    monkeypatch.setattr(M, 'device_memory', _counting_device_memory({'n': 0}))
    net = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
    runs = M.profile_forward(net, lambda: net(torch.randn(3, 4)), 'cpu', repeats=2, depth=1, out_dir=tmp_path)
    s = M.summarize_runs(runs)
    from_file = M.residual_from_samples(tmp_path)
    assert s['forward_driver_minus_alloc_max'] == from_file['forward_driver_minus_alloc_max'] is not None
    assert s['cold_forward_driver_minus_alloc_max'] == from_file['cold_forward_driver_minus_alloc_max']
    lines = [json.loads(x) for x in (tmp_path / 'samples_run0.jsonl').read_text().splitlines()]
    exit_i = next(i for i, x in enumerate(lines) if x['where'] == 'exit:forward')
    in_forward = [x['driver'] - x['alloc'] for x in lines[:exit_i + 1]]
    after = [x['driver'] - x['alloc'] for x in lines[exit_i + 1:]]
    assert after and max(after) > max(in_forward)                       # the release sample would have won
    assert s['cold_forward_driver_minus_alloc_max'] == max(in_forward)
    assert s['driver_minus_alloc_phase'] in ('0', '1', '2')
    assert s['forward_alloc_max'] is not None and s['forward_driver_max'] is not None


def test_run_session_records_policy_protocol_accounting_and_latency(tmp_path):
    net = nn.Sequential(nn.Conv2d(3, 2, 1))
    args = M.build_parser().parse_args(['teacher', '--out', str(tmp_path), '--device', 'cpu', '--repeats', '1',
                                        '--scratch', 'none', '--latency-repeats', '2'])
    args.argv = ['teacher', '(stub)']
    att = M.attention_geometry(2, (4, 4))
    M.run_session(args, 'stub', {'model': 'stub', 'attention': att, 'tokens': 16, 'input_hw': [8, 8]},
                  _stub_build(net, torch.rand(1, 3, 8, 8)))
    prof = json.loads((tmp_path / 'stub' / 'profile.json').read_text())
    cfg = json.loads((tmp_path / 'stub' / 'config.json').read_text())
    assert prof['allocator_policy']['applied_via'] in ('not requested', 'not requested (inherited from the '
                                                                          'environment)')
    assert prof['allocator_policy']['recommended_max_memory'] is None                # CPU: no MPS call
    s = prof['summary']
    assert s['attn_score_bytes_pred'] == 2 * 17 ** 2 * 4 and s['residual_peak_bytes'] is None   # CPU
    assert set(M.POLICY_COLS) <= set(s) and set(M.ACCOUNTING_COLS) <= set(s)
    assert s['measurement_protocol_hash'] == cfg['measurement_protocol_hash'] == \
        M.protocol_digest(cfg['measurement_protocol'])
    assert cfg['latency_repeats'] == 2 and cfg['mps_low_watermark'] is None
    assert prof['latency']['repeats'] == 2 and len(prof['latency']['seconds']) == 2
    assert s['latency_median_s'] == prof['latency']['median_s'] >= 0


def test_default_tags_are_unchanged_and_policy_options_change_them():
    ns = M.build_parser().parse_args(['profile', '--out', 'x'])
    assert M.run_tag(ns, M.make_config(ns)) == 'full_T22_r32_dense_e4_t1200_solve-dense_U_float32'   # E001 form
    te = M.build_parser().parse_args(['teacher', '--out', 'x'])
    assert M.teacher_tag(te) == 'teacher_moge2_vitl_forward_t1200_480x640_float32'                   # E001 form
    tags = set()
    for extra in ([], ['--mps-low-watermark', '0.02'], ['--mps-low-watermark', '0.0001'],
                  ['--mps-high-watermark', '1.5'], ['--latency-repeats', '5']):
        ns = M.build_parser().parse_args(['profile', '--out', 'x', *extra])
        tags.add(M.run_tag(ns, M.make_config(ns)))
        tags.add(M.teacher_tag(M.build_parser().parse_args(['teacher', '--out', 'x', *extra])))
    assert len(tags) == 10
    ns = M.build_parser().parse_args(['profile', '--out', 'x', '--mps-low-watermark', '0.02', '--latency-repeats', '3'])
    assert M.run_tag(ns, M.make_config(ns)).endswith('_lw0.02_lat3')


def test_sweep_plan_with_teacher_and_policy_and_unchanged_without(tmp_path):
    plain = M.sweep_plan(_sweep_args(tmp_path))
    assert all(not any(a.startswith('--mps') or a == '--latency-repeats' for a in argv) for *_, argv, _ in plain)
    assert [p[1] for p in plain] == ['dense', 'strips'] and all('lw' not in tag for *_, tag in plain)
    args = M.build_parser().parse_args(['sweep', '--configs', 'F9', '--decoders', 'strips', '--expansions', '4',
                                        '--rank', '64', '--tokens', '1200', '--out', str(tmp_path), '--device', 'cpu',
                                        '--teacher', 'moge2_vitl', '--mps-low-watermark', '0.02'])
    plan = M.sweep_plan(args)
    assert [(c, d, e) for c, d, e, _, _ in plan] == [('moge2_vitl', 'teacher', None), ('F9', 'strips', 4)]
    (_, _, _, t_argv, t_tag), (_, _, _, s_argv, s_tag) = plan
    assert t_argv[:3] == ['teacher', '--model', 'moge2_vitl'] and t_argv[-2:] == ['--mps-low-watermark', '0.02']
    assert t_tag == 'teacher_moge2_vitl_forward_t1200_480x640_float32_lw0.02'
    assert s_tag == 'full_F9_r64_strips8_e4_t1200_solve-dense_U_float32_lw0.02' and '--mps-low-watermark' in s_argv
    tiny = _sweep_args(tmp_path / 'tiny', '--teacher', 'moge2_vitl')
    with pytest.raises(SystemExit):                                         # tiny student vs full teacher: refused
        M.cmd_sweep(tiny)
    assert not (tmp_path / 'tiny').exists()
    with pytest.raises(SystemExit):                                         # invalid policy: refused before writing
        M.cmd_sweep(_sweep_args(tmp_path / 'bad', '--mps-low-watermark', '0'))
    assert not (tmp_path / 'bad').exists()


def _sweep_entry(tag, decoder, status='ok', proto='p', alloc=600, driver=900, config='F9', expansion=4):
    summary = {'forward_alloc_max': alloc, 'forward_driver_max': driver, 'cold_forward_driver_max': driver,
               'measurement_protocol_hash': proto, 'peak_phase': 'decoder', 'policy_key': 'low=0.02,high=default'}
    return {'tag': tag, 'config': config, 'decoder': decoder, 'expansion': expansion, 'status': status,
            'summary': summary if status == 'ok' else {}}


def test_sweep_teacher_ratios_and_csv_columns(tmp_path):
    entries = [_sweep_entry('t', 'teacher', alloc=1000, driver=1200, config='moge2_vitl', expansion=None),
               _sweep_entry('a', 'dense'), _sweep_entry('b', 'strips', alloc=500, driver=600),
               _sweep_entry('c', 'strips', proto='other', config='T22'), _sweep_entry('d', 'dense', status='failed',
                                                                                     config='T22')]
    M.attach_teacher_ratios(entries)
    by = {e['tag']: e.get('vs_teacher') for e in entries}
    assert by['t'] is None and by['a']['vs_teacher_status'] == 'ok' and by['a']['teacher_tag'] == 't'
    assert by['a']['alloc_ratio_vs_teacher'] == 0.6 and by['a']['driver_ratio_vs_teacher'] == 0.75
    assert by['b']['alloc_ratio_vs_teacher'] == 0.5 and by['b']['driver_ratio_vs_teacher'] == 0.5
    assert by['c']['vs_teacher_status'].startswith('not evaluable (measurement protocol')
    assert by['d']['vs_teacher_status'].startswith('not evaluable (student: failed')
    assert 'moge2_vitl' not in [r['config'] for r in M.compare_runs(entries)]   # the teacher joins no pair
    assert M.compare_expansions(entries) == []
    M.write_sweep_csv(tmp_path / 'runs.csv', entries)
    import csv as _csv
    with open(tmp_path / 'runs.csv') as fh:
        rows = list(_csv.DictReader(fh))
        header = rows[0].keys() if rows else []
    original = ['tag', 'config', 'decoder', 'expansion', 'returncode', 'status', 'unique_params', 'seconds',
                'cold_forward_alloc_max', 'cold_forward_driver_max', 'cold_forward_footprint_max', 'forward_alloc_max',
                'forward_driver_max', 'forward_footprint_max', 'forward_rss_max', 'peak_phase', 'peak_metric',
                'driver_growth_phase', 'peak_subphase']
    assert list(header)[:len(original)] == original                        # new columns are appended only
    assert {'alloc_ratio_vs_teacher', 'driver_ratio_vs_teacher', 'residual_peak_over_pred', 'policy_key'} <= set(header)
    assert rows[1]['alloc_ratio_vs_teacher'] == '0.6' and rows[1]['policy_key'] == 'low=0.02,high=default'
    teacher_only = [_sweep_entry('t', 'teacher', status='failed', config='moge2_vitl', expansion=None),
                    _sweep_entry('a', 'dense')]
    M.attach_teacher_ratios(teacher_only)
    assert teacher_only[1]['vs_teacher']['vs_teacher_status'] == 'not evaluable (teacher: failed)'
    no_teacher = [_sweep_entry('a', 'dense')]
    assert 'vs_teacher' not in M.attach_teacher_ratios(no_teacher)[0]      # no --teacher: entries unchanged


def _write_profile(folder, tag, model, low=None, status='ok', alloc=None, driver=None, samples=None, policy=None):
    folder.mkdir(parents=True)
    student = isinstance(model, dict)
    cfg = {'model': model, 'tokens': 1200, 'token_grid': [30, 40], 'input_hw': [480, 640], 'device': 'mps',
           'dtype': 'float32', 'repeats': 2, 'logger_depth': 2, 'sync': True, 'sample_all': True, 'batch': 1,
           'mps_fallback_enabled': False}
    if student:
        cfg['decoder_mode'] = 'strips'
    env = {'env': {LOW: low, HIGH: None}, 'mps_recommended_max_memory': RMM, 'platform': 'macOS-26.0-arm64-arm-64bit',
           'machine': 'arm64', 'torch': '2.8.0'}
    prof = {'schema': M.SCHEMA, 'status': status, 'tag': tag, 'config': cfg, 'environment': env,
            'model': {'weight_bytes': 7}}
    if policy:
        prof['allocator_policy'] = policy
    if status == 'ok':
        prof['summary'] = {'forward_alloc_max': alloc, 'forward_driver_max': driver, 'cold_forward_alloc_max': alloc,
                           'cold_forward_driver_max': driver}
    (folder / 'profile.json').write_text(json.dumps(prof))
    if samples:
        (folder / 'samples_run0.jsonl').write_text('\n'.join(json.dumps(s) for s in samples) + '\n')


def test_table_over_pre_alg1_and_new_profiles(tmp_path, capsys):
    p = tmp_path / 'profiles'
    f9 = {'trunk': 'F9', 'heads': 16, 'rank': 64, 'expansion': 4}
    samples = [{'where': 'enter:forward', 'alloc': 10, 'driver': 50}, {'where': 'pre:x', 'alloc': 20, 'driver': 95},
               {'where': 'exit:forward', 'alloc': 15, 'driver': 90}, {'where': 'after:release', 'alloc': 1,
                                                                      'driver': 999}]
    _write_profile(p / 'e001' / 'f9', 'f9', f9, alloc=E001_F9_STRIPS_1200[0], driver=E001_F9_STRIPS_1200[1],
                   samples=samples)
    _write_profile(p / 'e001' / 'teacher_r1', 'tL', 'moge2_vitl', alloc=E001_TEACHER_L_1200[0],
                   driver=E001_TEACHER_L_1200[1])
    _write_profile(p / 'e001' / 'teacher_r2', 'tL2', 'moge2_vitl', alloc=E001_TEACHER_L_1200[0] + 2,
                   driver=E001_TEACHER_L_1200[1] + 2)
    _write_profile(p / 'alg1' / 'f9', 'f9_lw', f9, low='0.02', alloc=1_000_000_000, driver=1_100_000_000)
    _write_profile(p / 'alg1' / 'fail', 'f9_fail', f9, low='0.02', status='failed')
    out = tmp_path / 'table' / 'alg1.csv'
    assert M.main(0, 'memprofile', 'table', '--profiles', str(p), '--out', str(out)) == 0
    rec = json.loads(out.with_suffix('.json').read_text())
    rows = {r['tag']: r for r in rec['rows']}
    assert rec['n_rows'] == 5 and rec['n_not_ok'] == 1
    f = rows['f9']
    assert f['policy_key'] == 'low=default,high=default' and f['low_watermark_ratio'] == 1.4
    assert f['low_watermark_limit_bytes'] == int(1.4 * RMM) and f['policy_applied_via'].startswith('not recorded')
    assert f['attn_score_bytes_pred'] == 92_313_664 and f['residual_peak_bytes'] == 1_265_678_592
    assert f['driver_minus_alloc_source'] == 'samples_run*.jsonl' and f['forward_driver_minus_alloc_max'] == 75
    assert f['vs_teacher_status'] == 'ok' and f['teacher_n'] == 2 and f['teacher_tag'] == 'tL;tL2'
    assert f['teacher_forward_alloc_max'] == E001_TEACHER_L_1200[0] + 1             # median of the two processes
    assert f['alloc_ratio_vs_teacher'] == pytest.approx(0.7042, abs=1e-4)
    assert f['driver_ratio_vs_teacher'] == pytest.approx(1.0418, abs=1e-4)
    new = rows['f9_lw']
    assert new['policy_key'] == 'low=0.02,high=default' and new['low_watermark_limit_bytes'] == 536_012_062
    assert new['vs_teacher_status'].startswith('not evaluable (no ok moge2_vitl row')   # no teacher at low=0.02
    assert new['residual_peak_over_pred'] == pytest.approx(100_000_000 / 92_313_664)
    assert new['residual_within_20pct'] is True
    assert rows['f9_fail']['vs_teacher_status'].startswith('not evaluable (student: failed')
    assert rows['f9_fail']['residual_peak_bytes'] is None
    tally = rec['hypothesis_by_policy']
    assert tally['low=0.02,high=default'] == {'n': 1, 'within_20pct': 1, 'beyond_50pct': 0, 'tags': ['f9_lw']}
    assert tally['low=default,high=default']['n'] == 3 and tally['low=default,high=default']['within_20pct'] == 0
    import csv as _csv
    with open(out) as fh:
        csv_rows = list(_csv.DictReader(fh))
    assert len(csv_rows) == 5 and list(csv_rows[0].keys()) == list(M.TABLE_COLS)
    with pytest.raises(SystemExit):                                         # never overwritten
        M.main(0, 'memprofile', 'table', '--profiles', str(p), '--out', str(out))
    capsys.readouterr()


def test_time_forward_on_cpu():
    net = nn.Linear(4, 4)
    lat = M.time_forward(lambda: net(torch.randn(2, 4)), torch.device('cpu'), 3)
    assert lat['repeats'] == 3 and len(lat['seconds']) == 3 and 0 <= lat['min_s'] <= lat['median_s']
    assert M.time_forward(lambda: None, torch.device('cpu'), 0)['median_s'] is None


def _run_keep_path(args, extra_env=None, timeout=170):
    """Like _run, but keeps the caller's PYTHONPATH after this tree (depthModelMax may live elsewhere) and strips any
    inherited allocator variables, so the test controls the policy."""
    env = {k: v for k, v in os.environ.items() if k not in (LOW, HIGH, MARK)}
    env['PYTHONPATH'] = os.pathsep.join([str(ROOT)] + ([os.environ['PYTHONPATH']] if os.environ.get('PYTHONPATH')
                                                       else []))
    env.update(extra_env or {})
    return subprocess.run([sys.executable, '-m', 'research_reset.vodepth.memprofile', *args], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=timeout)


def test_cli_profile_reexecs_and_records_the_policy_end_to_end(tmp_path):
    res = _run_keep_path(['profile', '--preset', 'tiny', '--config', 'T22', '--decoder', 'strips', '--tokens', '12',
                          '--device', 'cpu', '--repeats', '1', '--scratch', 'none', '--mps-low-watermark', '0.02',
                          '--latency-repeats', '2', '--out', str(tmp_path)])
    assert res.returncode == 0, res.stderr[-2000:]
    assert '[memprofile] re-exec' in res.stdout
    (run_dir,) = [d for d in tmp_path.iterdir() if d.is_dir()]
    assert run_dir.name.endswith('_lw0.02_lat2')
    prof = json.loads((run_dir / 'profile.json').read_text())
    pol = prof['allocator_policy']
    assert prof['status'] == 'ok' and pol['applied_via'] == 'exec'
    assert pol['env'][LOW] == pol['env_at_interpreter_start'][LOW] == '0.02'
    assert pol['torch_imported_before_env_snapshot'] is False and pol['env_changed_after_start'] is False
    assert prof['environment']['env'][LOW] == '0.02' and prof['config']['mps_low_watermark'] == 0.02
    assert prof['config']['measurement_protocol']['mps_policy'] == 'low=0.02,high=default'
    assert prof['summary']['policy_key'] == 'low=0.02,high=default' and prof['latency']['repeats'] == 2
    assert prof['summary']['attn_tokens_N'] == 13 and prof['summary']['attn_heads'] == 4   # tiny: 3 x 4 grid + CLS
    assert (run_dir / 'command.txt').read_text().count('--mps-low-watermark 0.02') == 1


@pytest.mark.skipif(not (ROOT / 'depthModelMax').is_dir(),
                    reason='sweep children run with PYTHONPATH=ROOT only, so depthModelMax must live under ROOT')
def test_cli_sweep_children_get_the_policy_at_interpreter_start(tmp_path):
    res = _run_keep_path(['sweep', '--preset', 'tiny', '--configs', 'T22', '--decoders', 'strips', '--expansions', '4',
                          '--tokens', '12', '--device', 'cpu', '--repeats', '1', '--scratch', 'none',
                          '--mps-low-watermark', '0.02', '--out', str(tmp_path)])
    assert res.returncode == 0, res.stderr[-2000:]
    summary = json.loads((tmp_path / 'summary.json').read_text())
    (run,) = summary['runs']
    assert summary['status'] == 'ok' and summary['allocator_policy_request'] == {LOW: '0.02'}
    assert run['summary']['policy_applied_via'] == 'environment at interpreter start'
    assert 're-exec' not in (tmp_path / run['tag'] / 'stdout.log').read_text()        # no extra process start
    assert run['tag'].endswith('_lw0.02')


def test_main_without_policy_options_never_reexecs(monkeypatch):
    calls, seen = [], []
    monkeypatch.setattr(M, 'START_ENV', {})
    monkeypatch.setattr(os, 'execve', _fake_execve(calls))
    monkeypatch.setattr(M, 'cmd_profile', lambda args: seen.append(args.policy_applied_via) or 0)
    assert M.main(0, 'memprofile', 'profile', '--out', 'x', '--device', 'cpu') == 0
    assert calls == [] and seen == ['not requested']


def test_allocator_constants_match_the_installed_torch_header():
    """The policy record, the validation and the pressure maths use torch 2.8.0's constants; a torch upgrade that
    changes them must fail here rather than silently mislabel the policy."""
    header = Path(torch.__file__).parent / 'include' / 'ATen' / 'mps' / 'MPSAllocator.h'
    if not header.exists():
        pytest.skip('installed torch ships no MPSAllocator.h')
    text = header.read_text()
    for needle in ('default_high_watermark_ratio = 1.7;', 'default_high_watermark_upper_bound = 2.0;',
                   'default_low_watermark_ratio_unified = 1.4;', 'default_low_watermark_ratio_discrete = 1.0;',
                   'kRoundLarge = MB(2);', 'kMinLargeAlloc = MB(10);',
                   'size < kXLargeHeap / 2 && !params.has_memory_pressure'):
        assert needle in text, needle
    assert (M.MPS_HIGH_DEFAULT, M.MPS_HIGH_UPPER, M.MPS_LOW_DEFAULT_UNIFIED, M.MPS_LOW_DEFAULT_DISCRETE) == \
        (1.7, 2.0, 1.4, 1.0)
    assert M.MPS_ROUND_LARGE == 2 * 1024 ** 2 and M.MPS_MIN_LARGE_ALLOC == 10 * 1024 ** 2


# --------------------------------------------------------------------------------------------------------------------
# Track D review regressions (each failed before its fix in memprofile.py)


def test_review_policy_snapshot_is_not_trusted_when_torch_was_imported_before_it(monkeypatch):
    """Review fix: START_ENV is 'the environment at interpreter start' only if torch was not imported before the
    snapshot. An in-process main() after `import torch` (the allocator may already exist with the default policy)
    used to return 'environment at interpreter start' and measure under an unknown policy; it must re-execute."""
    calls = []
    args = _profile_args('--mps-low-watermark', '0.02')
    monkeypatch.setattr(M, 'START_ENV', {LOW: '0.02'})
    monkeypatch.setattr(M, 'TORCH_IMPORTED_BEFORE_SNAPSHOT', True)
    with pytest.raises(_Exec):
        M.apply_mps_policy(args, _fake_execve(calls), environ={LOW: '0.02'})
    ((_, argv, env),) = calls
    assert env[LOW] == '0.02' and env[MARK] == '1' and argv[3:] == args.argv
    monkeypatch.setattr(M, 'TORCH_IMPORTED_BEFORE_SNAPSHOT', False)                  # the CLI case: trusted
    assert M.apply_mps_policy(args, _fake_execve(calls), environ={LOW: '0.02'}) == 'environment at interpreter start'
    monkeypatch.setattr(M, 'START_ENV', {LOW: '0.02', MARK: '1'})
    monkeypatch.setattr(M, 'TORCH_IMPORTED_BEFORE_SNAPSHOT', True)                   # cannot be fixed by re-exec: stop
    with pytest.raises(SystemExit):
        M.apply_mps_policy(args, _fake_execve(calls), environ={LOW: '0.02'})
    assert len(calls) == 1
    # explicit start_env (tests, callers that pass the snapshot themselves) keeps the original contract
    assert M.apply_mps_policy(args, _fake_execve(calls), environ={LOW: '0.02'}, start_env={LOW: '0.02'}) == \
        'environment at interpreter start'


def test_review_table_pairs_students_with_forward_teacher_rows_only(tmp_path):
    """Review fix: `teacher --call infer` rows share the measurement protocol of `--call forward` rows, so the table
    used to take the median over both. The student forward is compared with MoGeModel.forward only."""
    p = tmp_path / 'profiles'
    f9 = {'trunk': 'F9', 'heads': 16, 'rank': 64, 'expansion': 4}
    _write_profile(p / 'f9', 'f9', f9, alloc=1000, driver=1500)
    _write_profile(p / 't_fwd', 't_fwd', 'moge2_vitl', alloc=2000, driver=3000)
    _write_profile(p / 't_inf', 't_inf', 'moge2_vitl', alloc=6000, driver=9000)
    for name, call in (('t_fwd', 'forward'), ('t_inf', 'infer')):
        f = p / name / 'profile.json'
        prof = json.loads(f.read_text())
        prof['config']['call'] = call
        f.write_text(json.dumps(prof))
    rows = {r['tag']: r for r in M.build_table([p], 'moge2_vitl')}
    s = rows['f9']
    assert s['vs_teacher_status'] == 'ok' and s['teacher_n'] == 1 and s['teacher_tag'] == 't_fwd'
    assert s['teacher_forward_alloc_max'] == 2000 and s['alloc_ratio_vs_teacher'] == 0.5
    assert rows['t_inf']['call'] == 'infer' and rows['t_fwd']['call'] == 'forward' and s['call'] is None
    # a folder holding only infer rows gives no ratio rather than a silent infer comparison
    only_infer = [r for r in M.build_table([p / 'f9', p / 't_inf'], 'moge2_vitl') if r['tag'] == 'f9']
    assert only_infer[0]['vs_teacher_status'] == \
        'not evaluable (no ok moge2_vitl row with the same measurement protocol and call forward)'
    assert 'call' in M.TABLE_COLS


def test_review_hypothesis_tally_counts_mps_rows_only():
    """Review fix: ALG-1 is a hypothesis about the MPS allocator. A CUDA row (driver = memory_reserved) with no MPS
    variables set has policy key 'low=default,high=default' and used to be counted in the MPS default-policy tally."""
    def row(tag, device, ratio):
        return {'tag': tag, 'status': 'ok', 'device': device, 'policy_key': 'low=default,high=default',
                'residual_peak_over_pred': ratio, 'residual_within_20pct': abs(ratio - 1) <= 0.2,
                'residual_beyond_50pct': abs(ratio - 1) > 0.5}
    tally = M.hypothesis_tally([row('m', 'mps', 3.0), row('c', 'cuda:0', 1.05), row('m0', 'mps:0', 1.1)])
    assert tally == {'low=default,high=default': {'n': 2, 'within_20pct': 1, 'beyond_50pct': 1, 'tags': ['m', 'm0']}}
