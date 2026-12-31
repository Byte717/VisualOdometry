"""remote/geometry.py: the band split is exact, edges and strata behave on constructed scenes."""
import numpy as np

from research_reset.match import bench
from research_reset.match.remote import geometry as g


def scene(h=120, w=160, seed=0):
    rng = np.random.default_rng(seed)
    depth = 1.5 + 2.0 * np.linspace(0, 1, w)[None, :] * np.ones((h, 1)) + 0.1 * rng.random((h, w))
    return depth


def test_bands_add_up_exactly_with_holes():
    rng = np.random.default_rng(1)
    h, w = 120, 160
    e = rng.normal(0, 0.1, (h, w)) + 0.3 + 0.2 * np.sin(np.arange(w) / 17)[None, :]
    valid = rng.random((h, w)) > 0.3
    valid[:30, :40] = False                              # a block without a single valid pixel
    bands = g.band_energies(e, valid)
    assert abs(sum(bands.values()) - float(np.mean(e[valid] ** 2))) < 1e-12
    assert abs(bands['global'] - float(e[valid].mean()) ** 2) < 1e-12


def test_a_pure_size_error_is_all_global_and_a_pure_detail_error_is_all_fine():
    h, w = 80, 160
    valid = np.ones((h, w), bool)
    size = g.band_energies(np.full((h, w), 0.2), valid)
    assert abs(size['global'] - 0.04) < 1e-12 and max(size['coarse'], size['mid'], size['fine']) < 1e-20
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 1, (h, w))
    noise = noise - g.block_mean(noise, valid, g.MID)       # zero mean in every 20 px cell: nothing but fine detail
    fine = g.band_energies(noise, valid)
    assert fine['fine'] > 0.9 * sum(fine.values()) and fine['mid'] < 1e-20 and fine['coarse'] < 1e-20


def test_a_perfect_prediction_has_no_error_and_a_scaled_one_only_size():
    depth = scene()
    perfect = g.photo(depth.copy(), depth)
    assert perfect['absrel'] < 1e-12 and perfect['absrel_si'] < 1e-12 and perfect['e2_fine'] < 1e-20
    scaled = g.photo(depth * 1.25, depth)
    assert abs(scaled['absrel'] - 0.25) < 1e-9 and scaled['absrel_si'] < 1e-12
    assert scaled['e2_coarse'] < 1e-20 and scaled['e2_fine'] < 1e-20 and scaled['e2_global'] > 0.04
    assert abs(scaled['size'] - np.log(1.25)) < 1e-9


def test_boundary_and_smooth_split_on_a_step():
    h, w = 100, 160
    depth = np.full((h, w), 2.0)
    depth[:, 80:] = 4.0                                     # a jump of log 2 between columns 79 and 80
    valid = np.ones((h, w), bool)
    edges = g.jumps(np.log(depth), valid)
    assert edges[:, 79:81].all() and edges.sum() == 2 * h
    got = g.photo(depth, depth)
    assert abs(got['boundary_share'] - 6 / 160) < 1e-12      # the two columns of the jump, grown by 2 on each side: 6 of 160
    smeared = depth.copy()
    smeared[:, 78:82] = 3.0                                   # a wrong blend at the step
    bad = g.photo(smeared, depth)
    assert bad['absrel_si_boundary'] > 0.1 and bad['absrel_si_smooth'] < 1e-9
    assert g.edge_f1(np.log(depth), edges, valid) == 1.0
    assert g.edge_f1(np.log(np.full((h, w), 3.0)), edges, valid) == 0.0


def test_strata_pixels_add_up_to_the_valid_pixels():
    depth = scene()
    got = g.photo(depth * 1.1, depth)
    valid = (depth >= bench.MIN_DEPTH) & (depth <= bench.MAX_DEPTH)
    assert sum(got['n_%d' % i] for i in range(5)) == int(valid.sum())
    row = {'id': 'a', 'group': 'x', **got}
    s = g.summarise([row])
    assert abs(sum(s['stratum_%d' % i]['pixels'] * s['stratum_%d' % i]['absrel'] for i in range(5) if s['stratum_%d' % i]['pixels'])
               - 0.1 * int(valid.sum())) < 1e-6 * valid.sum()


def test_too_few_valid_pixels_or_a_bad_prediction_give_none():
    depth = np.zeros((50, 50))
    assert g.photo(np.ones((50, 50)), depth) is None
    depth = scene()
    bad = depth.copy()
    bad[10, 10] = -1.0
    assert g.photo(bad, depth) is None


def test_compare_pairs_photos_averages_runs_and_adds_the_shape_energy(tmp_path):

    def fake(run, offset, split='arkit_dev'):
        rows = []
        for i in range(40):
            row = {'id': 'p%d' % i, 'group': 'g%d' % (i // 4), 'absrel': 0.1, 'absrel_si': 0.05, 'size': 0.0, 'e2_global': 0.0,
                   'e2_coarse': 0.02 + offset, 'e2_mid': 0.01, 'e2_fine': 0.005 + 2 * offset, 'absrel_si_boundary': None,
                   'absrel_si_smooth': 0.05, 'edge_f1': None, 'cells20_absrel_si': 0.04}
            rows.append(row)
        for protocol in ('U', 'K'):
            g.write_csv(tmp_path / run / ('geometry_%s_%s.csv' % (split, protocol)), rows)
    fake('a1', 0.003)
    fake('a2', 0.005)                                         # ours: mean offset 0.004
    fake('b1', 0.0)
    got = g.compare(tmp_path, ['a1', 'a2'], ['b1'], 'arkit_dev', 'U', ('e2_coarse', 'e2_fine', 'e2_shape', 'edge_f1'))
    assert got['photos'] == 40 and got['scenes'] == 10
    assert abs(got['e2_coarse']['difference'] - 0.004) < 1e-12 and abs(got['e2_fine']['difference'] - 0.008) < 1e-12
    assert abs(got['e2_shape']['difference'] - 0.012) < 1e-12                 # coarse + mid + fine
    assert got['e2_shape']['low'] <= got['e2_shape']['difference'] <= got['e2_shape']['high']
    assert got['edge_f1'] is None                                              # no photo had a jump: no number, not NaN
