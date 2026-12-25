"""Assemble recomputed.json for group N5_S8 from the out files of tokens.py, misc.py,
hammer.py, m622.py and s6_seeds.py."""
import json
import os

H = os.path.dirname(os.path.abspath(__file__))
T = json.load(open(os.path.join(H, 'tokens_out.json')))
M = json.load(open(os.path.join(H, 'misc_out.json')))
HA = json.load(open(os.path.join(H, 'hammer_out.json')))
P = json.load(open(os.path.join(H, 'm622_out.json')))
S6 = json.load(open(os.path.join(H, 's6_seeds_out.json')))
g = T['cmp']['scans']['gains']
gs = T['cmp']['scenes']['gains']
ch = T['cmp']['scans']['change']
chs = T['cmp']['scenes']['change']
items = []


def add(id_, point, method, ambiguity='', status='computed', cannot_reason='', **kw):
    d = {'id': id_, 'status': status, 'point': point, 'method': method, 'ambiguity': ambiguity,
         'cannot_reason': cannot_reason}
    d.update(kw)
    items.append(d)


def r(x, n=4):
    return None if x is None else round(float(x), n)


def iv(key, neg=False, src=g):
    a = src[key]
    if not neg:
        return dict(point=r(a['point'], 3), lo=r(a['lo_mean'], 3), hi=r(a['hi_mean'], 3), lo_sd=r(a['lo_sd'], 3),
                    hi_sd=r(a['hi_sd'], 3), n_seeds=10, B=1000, exact_interval=False)
    return dict(point=r(-a['point'], 3), lo=r(-a['hi_mean'], 3), hi=r(-a['lo_mean'], 3), lo_sd=r(a['hi_sd'], 3),
                hi_sd=r(a['lo_sd'], 3), n_seeds=10, B=1000, exact_interval=False)


WORDS_RULE = ('Verdict words: interval over places (10 seeds x B=1000, mean ends) leaves out 0; checked against the '
              'majority word of 20 seeds x B=10,000 (identical for every verdict used here).')

# ---------------- M622.1
add('M622.1', r(P['summary']['max_pooled_med_abs_diff'], 5),
    'X22 frame L (every 20th photo, 179) against DIMED published errors, same photo; per model (5) and camera (U,K) the median over the 179 photos of |e_ours - e_published| (X22 SPEC C1 reading of "middle"); largest of the 10 values (foundationgeo U, .000515).',
    'Paper says "to within .0006" (a bound). Reading of "middle photo" as pooled median of paired |differences|. Per set (6 sets) the largest median |difference| is .0021 (iBims-1, FoundationGeo-1.1 U, 5 photos); |median ours - median published| pooled: up to .0025.',
    alternatives=[{'label': 'per-set median |diff|, max over sets x models x cameras', 'point': r(P['summary']['max_perset_med_abs_diff'], 5)},
                  {'label': 'pooled |median(ours)-median(published)|, max', 'point': r(P['summary']['max_pooled_diff_of_medians'], 5)}])
add('M622.w1', 3,
    'Read on iLab (read-only) the image arrays of the stored older cut photos data/mb/<set>/*.npz (every 25th file): widths NYUv2 640, KITTI 750, ETH3D 1024, iBims-1 640, DDAD 1022, HAMMER 1022, DIODE 1024; benchmark sizes from X24 RULES.md (FoundationGeo eval config): NYUv2 640, KITTI 750, ETH3D 2048, iBims-1 640, DDAD 1400, HAMMER 1664. Sets with smaller older photos: ETH3D, DDAD, HAMMER = 3.',
    'Assumes data/mb holds the photos of the older MoGe-2 runs (X17 SPEC: "our stored cut photos (data/mb)"); DIODE stored size 1024 = benchmark (loader changes nothing).')
add('M624.w2', 3,
    'Count from the paper statements, not from a raw record: models run on uncut TUM-Ref = the four averaged models + MoGe-2; outside the Uni line = MoGe-2, MetricAnything, FoundationGeo-1.1 = 3; section 3.2 says these three run "without their own masks" in the cut runs, S8 says older uncut runs used each model\'s own mask.',
    'No per-photo record of the older uncut TUM-Ref runs with a mask field was found (searched research_autonomy, research_reset, DepthModelMax_Research, iLab results/tumref*, results/x16); value rests on the paper\'s own model list and settings (arithmetic).')
add('M624.w4', 1,
    'iLab results/tumref/moge2.jsonl (TUM-Ref per-photo records, 215 photos x 2 cameras): every record has scene "fr3_long_office"; distinct scenes = 1.',
    'Scene field taken as room/office.')
add('M626.w1', M['E020']['n_sets'],
    'research_reset/experiments/E020_camera_consistency/records_*.jsonl (older uncut runs, 191 photos) mapped to cohort_v1.json sources: NYUv2 40, KITTI 40, ETH3D 31, DIODE 80 (indoor 40 + outdoor 40) -> 4 benchmarks.',
    'diode_indoor and diode_outdoor counted as one benchmark (DIODE).')
s6n = S6['NYUv2']['byB']
add('M639.8', r(s6n['10000']['expected_of20'], 1),
    'E020 MoGe-2 (vitl normal) uncut, true camera, score log_scale; NYUv2 40 photos, places = blocks of 8 photo numbers (40 places). Gain of MoGe-2 + .0407 over MoGe-2, percentile interval of places redrawn B times. Primary B = 10,000 (paper: "mostly 10,000"): over 200 seeds P(interval wholly below 0) = %.3f, so expected count of 20 seeds = %.1f; counts in 10 disjoint groups of 20 seeds: %s.' % (s6n['10000']['p_excl0'], s6n['10000']['expected_of20'], s6n['10000']['counts_in_10_groups_of_20']),
    'B for this count is not stated; the count depends strongly on B (upper end sits at about +.2 to +.3). The count of 20 random seeds is itself random (spread about +-1.6).',
    alternatives=[{'label': 'B=4000, expected of 20', 'point': r(s6n['4000']['expected_of20'], 1)},
                  {'label': 'B=2000, expected of 20', 'point': r(s6n['2000']['expected_of20'], 1)},
                  {'label': 'B=1000, expected of 20', 'point': r(s6n['1000']['expected_of20'], 1)}],
    note='NYUv2 point -30.48%%; interval at B=1000 over 200 seeds [%.2f (sd %.2f), %.2f (sd %.2f)].' % (s6n['1000']['lo_mean'], s6n['1000']['lo_sd'], s6n['1000']['hi_mean'], s6n['1000']['hi_sd']))
add('M639.w1', 0,
    'Same data, true camera, uncut: constant over MoGe-2 per set NYUv2 (40 places), ETH3D (10 scenes), DIODE (19 scans present among the 80 photos). Intervals at B=10,000 (200 seeds): NYUv2 upper end mean +%.2f (excludes 0 in %.0f%% of seeds), ETH3D [%.1f, %.1f], DIODE [%.1f, %.1f]; none excludes 0 by the majority of seeds.' % (s6n['10000']['hi_mean'], 100 * s6n['10000']['p_excl0'], S6['ETH3D']['byB']['10000']['lo_mean'], S6['ETH3D']['byB']['10000']['hi_mean'], S6['DIODE']['byB']['10000']['lo_mean'], S6['DIODE']['byB']['10000']['hi_mean']),
    'NYUv2 sits on the border: with B=1000 and 10 seeds (seeds 1-10) the mean upper end was -.13, which would count it shown (alternative 1). DIODE has 19 scans among the 80 photos, not 20.',
    alternatives=[{'label': '10 seeds x B=1000 mean ends (seeds 1-10)', 'point': 1}])
add('M641.w2', 2,
    'experiments/X17_feeding_steps/SPEC.md, "Before the run": "Two fresh agents reviewed rules and programs".',
    'Procedure record (SPEC), not per-unit data.')
add('M647.w1', 1,
    'results/x17/records.jsonl: no model field, all settings belong to one network (X17 SPEC: moge-2-vitl-normal only) -> 1 model.', '')
add('M647.w2', 1,
    'results/x17/records.jsonl: all 40 photos are KITTI image_02 (one camera); KITTI was recorded by one car (structural).',
    'The car is not a field of the records; count = distinct cameras/recording platform.')
add('M647.w3', 1,
    'results/x17/records.jsonl: 40 photos by date prefix: 2011_09_26 31, 2011_09_30 3, 2011_09_28 2, 2011_09_29 2, 2011_10_03 2 -> 31 photos from 1 day.', '')
xs = M['X24']
add('M651.10', xs['n_whole_photos'],
    'experiments/X24_x22_audit/records/x24_*.jsonl: distinct (set, id) on frame W = 156 (HAMMER 70, KITTI 56, NYUv2 8, iBims-1 8, DDAD 8, ETH3D 6).', '')
add('M651.11', xs['n_same'],
    'X24 records joined to X22 records (results/x22) on set, id, model, camera, frame W; cell = set x model x camera; X24 RULES.md frozen cell rule: same if median |d| <= .002, max |d| <= .02, n_truth, fed size (and tokens for MoGe-like) equal on every photo; differs if median |d| > .01 or >=2 photos |d| > .02 or n_truth/size differ; else close. Same cells = 58.', '')
add('M651.12', xs['n_cells'], 'Number of cells formed: 6 sets x 5 models x 2 cameras = 60 (all present).', '')
add('M651.13', xs['not_same']['HAMMER|unik3d|K']['n'],
    'Photos in the HAMMER / UniK3D-L / K cell of X24 (10 per scene x 7 scenes) = 70.',
    'The row note doubts 70; X24 RULES sample HAMMER with 10 photos per place, 70 of the 156.')
add('M651.w1', xs['n_cells'] - xs['n_same'],
    'Cells not "same": KITTI/unik3d/K (median |d| .00200 > .002, close) and HAMMER/unik3d/K (one photo |d| = .0213 > .02, close) = 2.', '')
add('M651.w2', xs['pp_dcx'][0],
    'experiments/X24_x22_audit/records_pp/pp.jsonl: on all 56 KITTI photos arm A (X22 convention) minus arm B (X24 convention) gives cx and cy differences of exactly .5 pixel.', '')
add('M651.w3', xs['not_same']['HAMMER|unik3d|K']['n_above_.02'],
    'HAMMER/unik3d/K cell: photos with |e_X24 - e_X22| > .02: 1 of 70 (largest .0213; median |d| .0002).', '')
add('M655.1', M['M655.1']['of18_not_run_whole'],
    'The 18 runs = DIMED runs without "_withK" that also have a "_withK" twin, minus moge2 (depth_pro, depthpro2 x4, foundationgeo, metricanything_pointmap, moge2_vitb, moge2_vitl_normal, moge2_vits, moge3, moge3_vitg, unidepth_v2 x3, unik3d x3); X22 ran foundationgeo, metricanything_pointmap, unidepth_v2, unik3d of them -> 18 - 4 = 14.', '')
add('M675.w1', 2,
    'Turn of the middle photo per set from the stored normalised intrinsics (iLab data/moge_eval/<set>/**/meta.json): angle between the ray through the photo centre and the optical axis, median over photos: NYUv2 1.64, KITTI 1.42, ETH3D .25, iBims-1 4.34, DDAD 6.84, HAMMER 1.31, DIODE .00 degrees. Sets clearly far (> 3 degrees): iBims-1, DDAD = 2.',
    '"Far from the middle" has no stated threshold; the gap between 1.64 and 4.34 decides it.')
cnt = sum(1 for m in ('metricanything_pointmap', 'unik3d', 'foundationgeo', 'unidepth_v2') if g['S7|%s_K|noDDAD_iBims' % m]['word'] == 'ahead')
add('M675.w2', cnt,
    'Whole photos (X22 W, 4 sets) + DIODE published, true camera, sets NYUv2, KITTI, ETH3D, HAMMER, DIODE; each of four models over MoGe-2 (K): MetricAnything %.1f [%.1f, %.1f], UniK3D-L %.1f [%.1f, %.1f], FoundationGeo-1.1 %.1f [%.1f, %.1f], UniDepthV2-L %.1f [%.1f, %.1f]; none ahead. ' % tuple(
        x for m in ('metricanything_pointmap', 'unik3d', 'foundationgeo', 'unidepth_v2') for x in (g['S7|%s_K|noDDAD_iBims' % m]['point'], g['S7|%s_K|noDDAD_iBims' % m]['lo_mean'], g['S7|%s_K|noDDAD_iBims' % m]['hi_mean'])) + WORDS_RULE,
    'DIODE kept (published errors) as in Table S7; without DIODE too, none ahead.')
add('M677.w2', sum(1 for v in M['M677.w2'].values() if v['places_equal_mean_whole_minus_cut'] < 0),
    'NYUv2, camera unknown: mean signed e (places equal) of the stored whole photo (X22 W) minus the published cut-photo error, per model: MoGe-2 %.3f, MetricAnything %.3f, UniK3D-L %.3f, FoundationGeo-1.1 %.3f, UniDepthV2-L %.3f; all five negative (whole nearer), range .018 to .033.' % tuple(M['M677.w2'][m]['places_equal_mean_whole_minus_cut'] for m in ('moge2', 'metricanything_pointmap', 'unik3d', 'foundationgeo', 'unidepth_v2')),
    'Median paired difference over the 654 photos gives the same count (all five negative).')
add('M679.5', **iv('S7|MA_over_moge2_U|noDDAD_KITTI'),
    method='Whole photos, camera unknown: X22 W for NYUv2, ETH3D, iBims-1, HAMMER + DIODE published (the seven sets of Table S7 minus DDAD and KITTI); gain of MetricAnything over MoGe-2, places equal within set, sets equal; places redrawn within each set, same draws.',
    ambiguity='DIODE included (published errors), as in the seven-set count of Table S7.',
    alternatives=[{'label': 'DIODE by 6 scenes', 'point': r(gs['S7|MA_over_moge2_U|noDDAD_KITTI']['point'], 3), 'lo': r(gs['S7|MA_over_moge2_U|noDDAD_KITTI']['lo_mean'], 3), 'hi': r(gs['S7|MA_over_moge2_U|noDDAD_KITTI']['hi_mean'], 3)}])
add('M681.w1', M['place_counts']['HAMMER'], 'Distinct place labels of HAMMER in X22/X25 records and DIMED pl: 7 scenes (scene2,3,4,5,8,9,10).', '')
ht = M['HAMMER_true_runs']
add('M683.3', ht['n_positive'],
    'DIMED published errors, HAMMER, 25 true-camera runs (23 "_withK" + metric3d_v2 + metricanything_depthmap, the two DIMED has only with the camera; = MoGe-2 + the 18 + 6 runs of DA3, DepthVLM, Metric3D x3, MetricAnything depth-map); mean e with scenes equal; positive in 24 (middle run +%.3f).' % ht['median_run_mean'],
    'Which DIMED runs are the "six runs of four models" is inferred (runs with no unknown-camera twin).')
add('M683.5', r(ht['runs']['metricanything_depthmap']['mean'], 5),
    'DIMED metricanything_depthmap on HAMMER: mean over the 7 scene means of e.', '')
add('M683.w1', sum(1 for v in ht['runs']['metricanything_depthmap']['scene_means'].values() if v < 0),
    'Scene means of metricanything_depthmap e on HAMMER: all 7 negative (-.027 to -.235).', '')
add('M683.w3', 1,
    'experiments/X16_benchmark_cutouts/SPEC_hammer.md, "Change after the first start": one OpenCV error after 582 of 1,463 pairs, handled as "no epipolar fit", HAMMER rerun from the first pair -> 1 repair.',
    'Procedure record, not per-unit data.')
x2a = HA['X28_2a']
add('M685.1', min(x2a['too_few_table'].values()),
    'experiments/X28_hammer_ruler/step2/step2_2a.jsonl, run "main": table pairs usable = ln_s.table present (robot move >= 2 cm, >= 12 plane points) and plane normal (world frame) within 30 degrees of the scene\'s median normal (component median over the scene\'s main pairs). Scenes under 20: scene10 17, scene5 18, scene3 19 -> smallest 17.',
    'Median normal taken over all main pairs of the scene; over only pairs with a table value scene5 drops to 6 (alternative).',
    alternatives=[{'label': 'median normal over pairs with a table value', 'point': min(x2a['too_few_table_alt'].values())}])
add('M685.2', max(x2a['too_few_table'].values()), 'As M685.1: largest of the three = 19 (scene3).', 'Same as M685.1.',
    alternatives=[{'label': 'median normal over pairs with a table value', 'point': max(x2a['too_few_table_alt'].values())}])
add('M685.4', r(100 * x2a['max_abs_global_ln_s'], 2),
    'step2_2a.jsonl main pairs, global reading (all matches): per scene the median of ln s = ln(|t_PnP|/|t_robot|) over usable pairs (t_robot >= 2 cm); largest |median| over the 7 scenes = .0299 (scene3) -> 100 x |ln s| = 2.99%.',
    '% taken as 100 |ln s|; as ratio 100 |exp(ln s) - 1| = 2.95 (or 3.03 the other way).',
    alternatives=[{'label': '100*|exp(ln s)-1|', 'point': 2.95}])
b2 = HA['X28_2b']
far = HA['D5']['K']['farthest_two']
mx = max(abs(b2[s]['all']['median_ln']) for s in far)
add('M685.5', r(100 * mx, 2),
    'step2/step2_2b.jsonl: per frame median ln(makers depth / D-ToF); per scene median over frames (with objects and empty table together). Farthest-off scenes (largest median-over-five-models scene mean, K, whole) = scene5, scene10: scene5 +.0001, scene10 -.0136 -> largest 1.36%.',
    'Empty-table frames alone: scene10 -.0155 (1.55%); as ratio 1.37%.',
    alternatives=[{'label': 'empty-table frames only', 'point': r(100 * max(abs(b2[s]['naked']['median_ln']) for s in far), 2)}])
D5K = HA['D5']['K']['scenes']
D5U = HA['D5']['U']['scenes']


def d5(scn, q, src=D5K, stat='mean5'):
    return r(src[scn][q][stat], 4)


s1, s2 = far[0], far[1]
amb_d5 = ('Paper names neither models, average nor camera. Primary: five models of X22 (whole photos, frame W), true camera (as X28 marks), mean over the five models of each model\'s mean e over the scene\'s photos with a partner of the other kind (same path and frame number). "First" scene = the one with the larger offset (%s, then %s). The median over the five models gives other values (alternatives); X28 RULES 2.2 uses the median of five for scene offsets.' % (s1, s2))
for id_, scn, q in (('M685.6', s1, 'naked_paired'), ('M685.7', s1, 'obj_paired'), ('M685.8', s2, 'naked_paired'), ('M685.9', s2, 'obj_paired')):
    add(id_, d5(scn, q),
        'HAMMER %s, %s photos, X22 frame W, camera K: mean over MoGe-2, MetricAnything, UniK3D-L, FoundationGeo-1.1, UniDepthV2-L of their mean e (n pairs = %d).' % (scn, 'empty-table' if q == 'naked_paired' else 'with-objects', D5K[scn]['n_pairs']),
        amb_d5,
        alternatives=[{'label': 'median over five models, K', 'point': d5(scn, q, stat='median5')},
                      {'label': 'mean over five models, U', 'point': d5(scn, q, D5U)},
                      {'label': 'median over five models, U', 'point': d5(scn, q, D5U, 'median5')}])
t = M['M685.10']
add('M685.10', r(t['point'], 5),
    'Published errors, camera unknown, HAMMER 7 scenes: line error per place = mean of members\' place means (MoGe line: moge2, metricanything_pointmap; Uni line: unidepth_v2, unik3d); centred on the set average; truth scatter = sqrt(mean over places of a_c b_c) (from c = 1 - mean(D^2)/(2V): a truth error t unrelated to the models gives c_place alone iff var(t) = mean(a_c b_c)). c_place = %.3f. Exact interval: all 7^7 = 823,543 ordered draws, centring redone per draw, negative products set to 0 (%.1f%% of draws).' % (t['c_place'], 100 * t['share_cov_negative']),
    'Square root of a negative mean product set to 0 (does not touch the 2.5% end here).',
    lo=r(t['lo_alts']['linear'], 5), hi=r(t['hi_alts']['linear'], 5), exact_interval=True,
    lo_alts={k: r(v, 5) for k, v in t['lo_alts'].items()}, hi_alts={k: r(v, 5) for k, v in t['hi_alts'].items()})
add('M685.w1', len(x2a['too_few_table']), 'As M685.1: scenes with fewer than 20 usable table pairs: scene10, scene5, scene3 = 3.', 'Same reading as M685.1 (alternative basis also gives 3).')
add('M685.w2', sum(1 for s in far if s in b2),
    'Farthest-off scenes (two largest median-over-five-models scene means, K, X22 whole) = scene5, scene10; both have D-ToF frames in step2_2b.jsonl (which covers scene2, scene5, scene10) -> 2.',
    'The sensor was read in 3 scenes; the row counts those among the two farthest off.')

# ---------------- X25 counts
V = ['const_K'] + ['%s_%s' % (m, c) for m in ('metricanything_pointmap', 'unik3d', 'foundationgeo', 'unidepth_v2') for c in ('U', 'U+', 'K', 'K+')]


def changes(src, feed, sub):
    out = []
    for vn in V:
        a = src['%s|most|%s|%s' % (feed, vn, sub)]['word']
        b = src['%s|few|%s|%s' % (feed, vn, sub)]['word']
        if a != b:
            out.append((vn, a, b))
    return out


cw = changes(g, 'whole', 'seven')
cc = changes(g, 'cut', 'seven')
cw6 = changes(g, 'whole', 'six')
cc6 = changes(g, 'cut', 'six')
add('M687.3', len(V), 'X25 SPEC verdict list: the constant with the true camera + each of four models over MoGe-2 and over MoGe-2 plus the constant, without and with the camera = 1 + 4 x 4 = 17.', 'Count by definition (SPEC written before the run).')


def fmt(lst):
    return '; '.join('%s %s->%s' % x for x in lst)


unsteady_note = ('UniK3D-L over MoGe-2, camera unknown, whole photos, most tokens: 9.5 [%.1f, %.1f], "ahead" in %d of 20 seeds at B=10,000 (not steady; X25 SPEC knew this before the run).' % (
    g['whole|most|unik3d_U|seven']['lo_mean'], g['whole|most|unik3d_U|seven']['hi_mean'], g['whole|most|unik3d_U|seven']['word_S_counts'].get('ahead', 0)))
add('M687.4', len(cw),
    'Most tokens: whole = X22 W (+DIODE published); few = X25 level low frame W (DIODE frame W, K = 1,321 px). 17 verdicts over 7 sets, DIODE by 20 scans. Changed: ' + fmt(cw) + '. ' + WORDS_RULE,
    'Primary count includes UniK3D-L U, whose word at most tokens is not steady. ' + unsteady_note + ' Without it: 3.',
    alternatives=[{'label': 'excluding words not steady at most tokens', 'point': len([x for x in cw if x[0] != 'unik3d_U'])}])
add('M687.5', len(cc), 'Cut: most = published errors, few = X25 low frame L (DIODE frame W). Changed: ' + fmt(cc) + '. ' + WORDS_RULE, '')
add('M687.6', T['place_counts']['scenes']['DIODE'], 'DIODE place labels (scan paths) reduced to scene: indoors/scene_00019, 00020, 00021, outdoor/scene_00022, 00023, 00024 = 6.', '')
add('M687.7', **iv('whole|most|metricanything_pointmap_U+|seven'),
    method='Whole, camera unknown, most tokens: X22 W + DIODE published; MetricAnything over MoGe-2 + .0407; 7 sets, DIODE by 20 scans.', ambiguity='')
add('M687.8', **iv('whole|few|metricanything_pointmap_U+|seven'),
    method='Same at few tokens: X25 level low frame W (DIODE frame W); MoGe-2 also at few tokens.', ambiguity='')
add('M687.9', **iv('cut|most|unik3d_U|seven'),
    method='Cut, camera unknown, most tokens: published errors; UniK3D-L over MoGe-2; 7 sets, DIODE by 20 scans.', ambiguity='')
add('M687.10', **iv('cut|few|unik3d_U|seven'),
    method='Cut, camera unknown, few tokens: X25 low frame L (DIODE frame W); UniK3D-L over MoGe-2.', ambiguity='')
add('M687.11', **iv('cut|most|foundationgeo_K|seven'),
    method='Cut, true camera, most tokens: published "_withK" errors; FoundationGeo-1.1 over MoGe-2.', ambiguity='')
add('M687.12', **iv('cut|few|foundationgeo_K|seven'),
    method='Cut, true camera, few tokens: X25 low frame L cam K (DIODE frame W cam K = 1,321 px); FoundationGeo-1.1 over MoGe-2.', ambiguity='DIODE camera K (1,321 px) as the X25 SPEC says; camera J not used.')
add('M687.13', len(cw6), 'Six sets without DIODE, whole: changed ' + fmt(cw6) + '. ' + WORDS_RULE, '')
add('M687.14', len(cc6), 'Six sets without DIODE, cut: changed ' + fmt(cc6) + '. ' + WORDS_RULE,
    'UniK3D-L U, cut, six sets, most tokens is on the border: %.1f [%.1f, %.1f], "ahead" in %d of 20 seeds at B=10,000; counted with it the list has 4.' % (
        g['cut|most|unik3d_U|six']['point'], g['cut|most|unik3d_U|six']['lo_mean'], g['cut|most|unik3d_U|six']['hi_mean'], g['cut|most|unik3d_U|six']['word_S_counts'].get('ahead', 0)),
    alternatives=[{'label': 'UniK3D-L U at most tokens taken as ahead', 'point': len(cc6) + 1}])
rev = [x for x in cw + cc if {x[1], x[2]} == {'ahead', 'behind'}]
add('M687.w3', len(rev), 'Among the changed verdicts (whole and cut, 7 sets, DIODE by scans) none goes ahead<->behind; all go to "not shown".', '')
shown = [(f, vn) for f, lst in (('whole', cw), ('cut', cc)) for (vn, a, b) in lst if ch['%s|%s|seven' % (f, vn)]['shown']]
add('M687.w4', len(shown),
    'Paired change of the gain (few minus most, same redraws) for each changed verdict; shown if its interval leaves out 0: ' + ', '.join('%s %s' % x for x in shown) + '. Not shown: UniK3D-L U whole (%.1f [%.1f, %.1f]) and UniK3D-L K+ whole (%.1f [%.1f, %.1f]).' % (
        ch['whole|unik3d_U|seven']['point'], ch['whole|unik3d_U|seven']['lo_mean'], ch['whole|unik3d_U|seven']['hi_mean'],
        ch['whole|unik3d_K+|seven']['point'], ch['whole|unik3d_K+|seven']['lo_mean'], ch['whole|unik3d_K+|seven']['hi_mean']),
    'My changed list has 7 (4 whole + 3 cut, see M687.4); shown in 5 of them. Without the unsteady UniK3D-L U whole: 5 of 6.')
add('M687.w5', 6, 'Arithmetic from the paper: 3 changed on whole + 3 on cut = 6.', '')
firm = []
for f, lst in (('whole', cw), ('cut', cc)):
    for (vn, a, b) in lst:
        ok = True
        for src, chg in ((g, ch), (gs, chs)):
            wa = src['%s|most|%s|seven' % (f, vn)]
            wb = src['%s|few|%s|seven' % (f, vn)]
            if wa['word'] == wb['word'] or wb['word'] != b:
                ok = False
            if not chg['%s|%s|seven' % (f, vn)]['shown']:
                ok = False
            if wa['word_S_counts'].get(wa['word'], 0) < 19 or wb['word_S_counts'].get(wb['word'], 0) < 19:
                ok = False
        if ok:
            firm.append('%s %s' % (f, vn))
add('M687.w6', len(firm),
    'Firm (X25 SPEC): in both countings of DIODE (20 scans; 6 scenes) the word changes and ends at the same word, the paired change of the gain is shown, and both words are steady (>= 19 of 20 seeds at B=10,000). Firm: ' + ', '.join(firm) + '.',
    'Steadiness from 20 seeds x B=10,000 of my own generator.')
add('M689.1', **iv('whole|few|metricanything_pointmap_U|seven'),
    method='Few tokens (X25 low), whole photos (frame W; DIODE frame W), camera unknown, 7 sets: MetricAnything over plain MoGe-2.', ambiguity='',
    note='Leaving out one set: without DIODE %.1f [%.1f, %.1f], without KITTI %.1f [%.1f, %.1f], without DDAD %.1f [%.1f, %.1f] (all not shown).' % tuple(
        x for k in ('without_DIODE', 'without_KITTI', 'without_DDAD') for x in (g['few|MA_over_moge2_U_whole|' + k]['point'], g['few|MA_over_moge2_U_whole|' + k]['lo_mean'], g['few|MA_over_moge2_U_whole|' + k]['hi_mean'])))
add('M689.2', **iv('cut|few|metricanything_pointmap_U|seven'),
    method='Few tokens, cut photos (X25 low frame L; DIODE frame W), camera unknown: MetricAnything over plain MoGe-2.', ambiguity='')
add('M689.3', **iv('whole|few|const_K|seven', neg=True),
    method='Few tokens, whole photos, true camera: harm of MoGe-2 + .0407 against MoGe-2 = minus the gain, %; 7 sets.', ambiguity='Sign turned to the printed "harm" convention.')
add('M689.4', **iv('cut|few|const_K|seven', neg=True),
    method='Few tokens, cut photos, true camera: harm of the constant, % (minus the gain).', ambiguity='Sign turned to the printed "harm" convention.')
add('M689.5', r(T['cmp']['scans']['moge2_size']['whole|few|U'], 5),
    'Mean |e| of MoGe-2, few tokens (X25 low frame W, DIODE frame W), camera unknown, photos equal within place, places within set, 7 sets equal.', '')
add('M689.6', r(T['cmp']['scans']['moge2_size']['whole|most|U'], 5),
    'Mean |e| of MoGe-2, most tokens: X22 W (6 sets) + DIODE published, camera unknown, 7 sets.', '')
ahead = sorted(set(m for f in ('whole', 'cut') for m in ('metricanything_pointmap', 'unik3d', 'foundationgeo', 'unidepth_v2') if g['%s|few|%s_K|seven' % (f, m)]['word'] == 'ahead'))
add('M689.w1', len(ahead),
    'Few tokens, true camera, 7 sets: each of four over MoGe-2 (K) on whole and on cut photos; models ahead in either: none. Whole: ' + ', '.join('%s %.1f [%.1f, %.1f]' % (m, g['whole|few|%s_K|seven' % m]['point'], g['whole|few|%s_K|seven' % m]['lo_mean'], g['whole|few|%s_K|seven' % m]['hi_mean']) for m in ('metricanything_pointmap', 'unik3d', 'foundationgeo', 'unidepth_v2')) + '. Cut: ' + ', '.join('%s %.1f [%.1f, %.1f]' % (m, g['cut|few|%s_K|seven' % m]['point'], g['cut|few|%s_K|seven' % m]['lo_mean'], g['cut|few|%s_K|seven' % m]['hi_mean']) for m in ('metricanything_pointmap', 'unik3d', 'foundationgeo', 'unidepth_v2')) + '.',
    'Both feedings taken (row note); 0 either way.')

ids_expected = json.load(open(os.path.join(os.path.dirname(H), 'TASKS.json')))['N5_S8']
got = [x['id'] for x in items]
assert sorted(got) == sorted(ids_expected), (set(ids_expected) - set(got), set(got) - set(ids_expected))
order = {k: i for i, k in enumerate(ids_expected)}
items.sort(key=lambda x: order[x['id']])
json.dump({'group': 'N5_S8', 'items': items}, open(os.path.join(H, 'recomputed_items.json'), 'w'), indent=1, ensure_ascii=False)
print(len(items))
for x in items:
    print(x['id'], x['point'], x.get('lo'), x.get('hi'))
