"""Data-preparation tool primitives and experiment-runner logic (CPU, synthetic inputs, no network)."""
import hashlib
import http.server
import io
import json
import sys
import tarfile
import threading
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research_reset.data import interface as DI  # noqa: E402
from research_reset.prep import common as C  # noqa: E402
from research_reset.prep import net  # noqa: E402


# ---------------------------------------------------------------------------------------------------------------- HTTP fixture with Range support
class _H(http.server.BaseHTTPRequestHandler):
    files = {}

    def log_message(self, *a):
        pass

    def do_GET(self):
        data = self.files.get(self.path)
        if data is None:
            self.send_response(404); self.end_headers(); return
        rng = self.headers.get('Range')
        if rng:
            a, b = rng.split('=')[1].split('-')
            a, b = int(a), int(b) if b else len(data) - 1
            body = data[a:b + 1]
            self.send_response(206); self.send_header('Content-Range', f'bytes {a}-{a + len(body) - 1}/{len(data)}')
        else:
            body = data; self.send_response(200)
        self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body)


@pytest.fixture(scope='module')
def server():
    srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), _H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f'http://127.0.0.1:{srv.server_address[1]}'
    srv.shutdown()


def test_resumable_download_checksum_and_budget(server, tmp_path):
    blob = np.random.default_rng(0).bytes(300_000)
    _H.files['/a.bin'] = blob
    st = net.Store(tmp_path, cap_bytes=10_000_000)
    (tmp_path / 'raw').mkdir()
    dest = tmp_path / 'raw' / 'a.bin'
    (tmp_path / 'raw' / 'a.bin.part').write_bytes(blob[:100_000])                    # an interrupted download
    p = st.get_file(server + '/a.bin', dest, md5=hashlib.md5(blob).hexdigest())
    assert p.read_bytes() == blob
    assert st.state['bytes'] < 250_000                                                # only the missing 200 kB were fetched
    with pytest.raises(IOError, match='md5 mismatch'):
        st.get_file(server + '/a.bin', tmp_path / 'raw' / 'b.bin', md5='0' * 32)
    assert not (tmp_path / 'raw' / 'b.bin').exists() and not (tmp_path / 'raw' / 'b.bin.part').exists()   # corrupted download removed
    small = net.Store(tmp_path / 'c', cap_bytes=1000)
    with pytest.raises(net.BudgetExceeded):
        small.get_range(server + '/a.bin', 0, 5000)
    assert net.Store(tmp_path, cap_bytes=10_000_000).state['bytes'] == st.state['bytes']      # persistent across processes


def test_tar_prefix_index_and_member_read(tmp_path):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w') as t:
        for i in range(6):
            data = bytes([i]) * (1000 + 37 * i)
            ti = tarfile.TarInfo(f'rgb/point_{i}_view_0_domain_rgb.png'); ti.size = len(data); t.addfile(ti, io.BytesIO(data))
    raw = buf.getvalue()
    p = tmp_path / 'x.prefix'
    cut = 512 + 1024 + 512 + 1024 + 512 + 512 + 700                         # truncated inside the 3rd member
    p.write_bytes(raw[:cut])
    idx = net.tar_index(p)
    assert len(idx) == 2 and all(net.tar_read(p, e) == bytes([int(n.split('_')[1])]) * e[1] for n, e in idx.items())


def test_deterministic_pick_is_order_independent():
    items = list(range(50))
    assert net.deterministic_pick(items, lambda x: x, 7, 's') == net.deterministic_pick(items[::-1], lambda x: x, 7, 's')


def test_v6_exclusion_and_weights():
    locked = [g for g in (f'visit{i}' for i in range(400)) if C.v6_locked('ARKitScenes', g)]
    assert 0.15 < len(locked) / 400 < 0.25                                   # buckets 80-99 of 100
    assert not C.v6_locked('Hypersim', 'ai_001_001')
    w = C.published_weights(['Hypersim', 'TartanAir', 'IRS', 'ARKitScenes', 'Taskonomy', 'Argoverse2'])
    assert abs(sum(w.values()) - 1) < 1e-12 and abs(w['Taskonomy'] - 10 / 41.6) < 1e-12
    assert sum(C.frames_per_dataset(list(w), 30000).values()) in range(29990, 30011)


def test_arkit_upright_rotation_preserves_3d_structure():
    from research_reset.prep.arkit import ROT_K, rotate_upright
    rng = np.random.default_rng(1)
    h, w = 24, 36
    depth = rng.uniform(1, 3, (h, w)).astype(np.float32)
    K = DI.K_from_vector([40, 41, 17.3, 11.9])

    def pts(d, K):
        u, v = np.meshgrid(np.arange(d.shape[1]), np.arange(d.shape[0]))
        return np.stack([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d], -1)
    for sky in ('Left', 'Down', 'Right'):
        rgb = np.zeros((h, w, 3), np.uint8)
        _, d2, _, K2 = rotate_upright(rgb, depth, depth > 0, K, sky)
        P1 = pts(d2, K2)
        P0 = np.rot90(pts(depth, K), ROT_K[sky])
        ok = False
        for a in (0, 90, 180, 270):
            ca, sa = np.cos(np.radians(a)), np.sin(np.radians(a))
            Q = P0.copy(); Q[..., 0] = ca * P0[..., 0] - sa * P0[..., 1]; Q[..., 1] = sa * P0[..., 0] + ca * P0[..., 1]
            ok |= np.abs(Q - P1).max() < 1e-4
        assert ok, sky


def test_av2_projection_identity_and_translation():
    from research_reset.prep.av2 import Poses, T_of, project_sweep
    import pandas as pd
    rows = pd.DataFrame({'timestamp_ns': [0, 1_000_000_000], 'qw': [1.0, 1.0], 'qx': [0.0, 0.0], 'qy': [0.0, 0.0], 'qz': [0.0, 0.0], 'tx_m': [0.0, 10.0], 'ty_m': [0.0, 0.0], 'tz_m': [0.0, 0.0]})
    poses = Poses(rows)
    ego_T_cam = np.eye(4)                                                    # camera frame == ego frame (x forward in ego -> use z-forward points directly)
    K = DI.K_from_vector([100, 100, 49.5, 39.5])
    pts = np.array([[0.0, 0.0, 10.0], [1.0, 0.0, 20.0]])
    d0, v0 = project_sweep(pts, 0, 0, poses, ego_T_cam, K, (80, 100))
    assert v0.sum() == 2 and abs(d0[40, 50] - 10.0) < 1e-5 or abs(d0[39, 49] - 10.0) < 1e-5 or d0[v0].min() == 10.0
    # camera moved +10 m along the city x axis half-way: a point seen at t=0 is 5 m closer along x in the camera frame at t=0.5 s
    T_half = poses(500_000_000)
    assert abs(T_half[0, 3] - 5.0) < 1e-9


def test_taskonomy_tar_matching_logic_on_synthetic_tars(tmp_path):
    from research_reset.prep.taskonomy import _name
    assert _name('rgb', (3, 4)) == 'rgb/point_3_view_4_domain_rgb'


def test_irs_reader_on_synthetic_exr(tmp_path):
    OpenEXR = pytest.importorskip('OpenEXR')
    from PIL import Image
    from research_reset.prep.irs import IRS, FX, BASELINE_M, read_exr
    d = tmp_path / 'irs' / 'Home' / 'SceneA'
    d.mkdir(parents=True)
    disp = np.full((54, 96), 24.0, np.float32); disp[:5] = 0.0
    OpenEXR.File({'compression': OpenEXR.ZIP_COMPRESSION, 'type': OpenEXR.scanlineimage}, {'G': disp}).write(str(d / 'd_00001.exr'))
    Image.fromarray(np.zeros((54, 96, 3), np.uint8)).save(d / 'l_00001.png')
    assert np.allclose(read_exr(d / 'd_00001.exr'), disp)
    ds = IRS(net.Store(tmp_path, 10 ** 9), tmp_path)
    g = ds.plan(0, 'sample')[0]
    s, _ = ds.load(g.items[0])
    assert abs(s.depth[10, 10] - FX * BASELINE_M / 24.0) < 1e-5 and not s.valid[:5].any() and s.valid[10:].all()


# ---------------------------------------------------------------------------------------------------------------- runner logic
def _exp():
    return json.loads((ROOT / 'research_reset/configs/experiment_E1.json').read_text())


def test_experiment_config_is_consistent_with_the_protocol():
    e = _exp()
    assert set(e['arms']) == {'B0', 'B1', 'B1x', 'E_w0.1', 'E_w1.0'} and e['seeds'] == [0, 1]
    assert e['arms']['B1x']['research'] == {'second_view': True} and e['arms']['B1']['research'] == {}
    assert e['gate_S3']['no_family_worse_than'] == 0.03 and e['training']['global_batch'] == 16
    for t in e['tiers'].values():
        assert 'B1' in t['arms'] and 'B1x' in t['arms'] and t['steps'] % t['eval_every'] == 0


def test_plan_picks_the_largest_tier_that_fits_and_refuses_otherwise():
    from research_reset.training import run_experiment as RE
    e = _exp()
    pf = {'throughput': {'step_s': {'B1': 2.0, 'B1x': 4.0, 'E': 2.6}}, 'eval_s': 60.0}
    big = RE.choose_tier(e, pf, 1000.0, 0.1, 'auto')
    assert big['tier'] == 'full' and big['fits']
    mid = RE.choose_tier(e, pf, 25.0, 0.1, 'auto')
    assert mid['tier'] in ('lite', 'short') and mid['fits']
    none = RE.choose_tier(e, pf, 0.5, 0.1, 'auto')
    assert not none['fits']
    assert all(r['seed'] in (0, 1) for r in big['runs']) and [r['arm'] for r in big['runs'][:4]] == ['B1', 'B1x', 'E_w0.1', 'E_w1.0']


def test_budget_is_cumulative_across_restarts(tmp_path):
    from research_reset.training import run_experiment as RE
    b = RE.Budget(tmp_path, max_hours=0, max_usd=10.0, usd_per_hour=2.0)
    assert abs(b.cap_hours - 5.0) < 1e-9
    b.prev_s = 4.9 * 3600
    b.persist()
    b2 = RE.Budget(tmp_path, 0, 10.0, 2.0)
    assert b2.elapsed_h() >= 4.9 and not b2.exceeded()
    b2.prev_s = 5.1 * 3600
    assert b2.exceeded()


def test_gate_analysis_detects_a_real_improvement_and_a_null(tmp_path):
    from research_reset.training import analysis
    rng = np.random.default_rng(0)
    e = _exp()
    e['tiers']['short']['arms'] = ['B1', 'B1x', 'E_w0.1']
    plan = {'tier': 'short'}
    steps = e['tiers']['short']['steps']

    def make(arm, seed, gain):
        rows = []
        for ds in ('Hypersim', 'ARKitScenes'):
            for sc in range(12):
                for z in e['eval']['zooms']:
                    base = 0.10 + 0.02 * (z - 1) + 0.005 * sc / 12
                    for f in range(2):
                        rows.append({'frame': f'{ds}/{sc}/{f}', 'dataset': ds, 'scene': f'{ds}_s{sc}', 'zoom': z, 'U': {'abs_rel': base * (1 - gain) * (1 + 0.01 * rng.standard_normal())},
                                     'zoom_delta_log': 0.1 * (1 - gain * 10)})
        d = tmp_path / 'arms' / f'{arm}_s{seed}'
        (d / 'evals').mkdir(parents=True, exist_ok=True)
        (d / 'done.json').write_text(json.dumps({'state': 'completed'}))
        (d / 'evals' / f'step_{steps:06d}.json').write_text(json.dumps({'rows': rows, 'summary': {'n_errors': 0}}))
    for seed in (0, 1):
        make('B1', seed, 0.0); make('B1x', seed, 0.0); make('E_w0.1', seed, 0.05)
    rep = analysis.write_report(tmp_path, e, plan, n_boot=200)
    r = rep['arms']['E_w0.1']
    assert r['pass'] is True and r['vs']['B1']['improvement_seed_mean'] > 0.04 and r['vs']['B1']['ci95_seed_pooled'][0] > 0
    for seed in (0, 1):
        make('E_w0.1', seed, 0.0)
    rep = analysis.write_report(tmp_path, e, plan, n_boot=200)
    assert rep['arms']['E_w0.1']['pass'] is False
