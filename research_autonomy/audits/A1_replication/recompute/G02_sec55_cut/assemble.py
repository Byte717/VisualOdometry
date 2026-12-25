"""Assemble recomputed.json for G02_sec55_cut from raw_results*.json (blind replicator)."""
import json

D = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/recompute/G02_sec55_cut'
r1 = json.load(open(D + '/raw_results.json'))
r2 = json.load(open(D + '/raw_results2.json'))
r3 = json.load(open(D + '/raw_results3.json'))
X15 = json.load(open(D + '/x15_width.json'))
r4 = json.load(open(D + '/raw_results4.json'))['summary']

RUNS18 = ['depthpro2_h', 'metricanything_pointmap', 'unik3d', 'foundationgeo', 'depthpro2', 'unidepth_v2',
          'moge2_vitl_normal', 'moge3', 'moge3_vitg', 'depth_pro', 'depthpro2_b', 'depthpro2_s', 'moge2_vitb',
          'moge2_vits', 'unidepth_v2_vitb', 'unidepth_v2_vits', 'unik3d_vitb', 'unik3d_vits']
FIVE = ['depthpro2_h', 'metricanything_pointmap', 'unik3d', 'foundationgeo', 'depthpro2']
NAMES = {'depthpro2_h': 'Depth Pro 2 largest', 'metricanything_pointmap': 'MetricAnything', 'unik3d': 'UniK3D-L',
         'foundationgeo': 'FoundationGeo-1.1', 'depthpro2': 'Depth Pro 2 L', 'unidepth_v2': 'UniDepthV2-L',
         'moge2_vitl_normal': 'MoGe-2 with normals', 'moge3': 'MoGe-3', 'moge3_vitg': 'MoGe-3 ViT-G',
         'depth_pro': 'Depth Pro', 'moge2_vitb': 'MoGe-2 ViT-B'}
SETS7 = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']

BASE = ('Per-photo e from results/dimed_errors/errors_44runs.npz (published runs of [1], cut photos). '
        'Gain = 100*(1 - M_a/M_ref), M = mean over sets of (mean over places of (mean over photos in place of |e|)). '
        'Places: NYUv2 blocks of 8 photo numbers (157), KITTI drives (28), ETH3D scenes (10), iBims-1 photos (100), '
        'DDAD blocks of 80 frame numbers (50), DIODE scans (20), HAMMER scenes (7) - equal to Table 4. '
        'Interval: places redrawn with replacement within each set, same draws for all models, percentile 2.5/97.5; '
        '10 seeds x B=1000, lo/hi = mean over seeds, lo_sd/hi_sd = sd over seeds. A count uses lo>0 (mean over seeds). '
        '18 runs = runs with both an unknown- and a true-camera file other than moge2 (Table 5 six + four large + eight smaller, '
        'per the Table 5 note); metric3d_v2 and metricanything_depthmap have no _withK twin and are not among them.')


def gfmt(g):
    return dict(point=g['point'], lo=g['lo'], hi=g['hi'], lo_sd=g['lo_sd'], hi_sd=g['hi_sd'], n_seeds=g['n_seeds'], B=g['B'])


def seedcounts(block_runs, key, among):
    out = []
    for i in range(10):
        out.append(sum(1 for m in among if block_runs[m][key]['lo_seeds'][i] > 0))
    return out


def blk(name):
    return r1['blocks'][name]


def above(b, key='over_ref', among=RUNS18):
    return [m for m in among if b[m][key]['lo'] > 0]


def nm(ms):
    return ', '.join(NAMES.get(m, m) for m in ms)


items = {}
amb_global = []


def put(id_, **kw):
    d = dict(id=id_, status='computed', point=None, method='', ambiguity='', cannot_reason='')
    d.update(kw)
    items[id_] = d


# ---------------- counts over the 18 runs
U7 = blk('U7'); K7 = blk('K7'); U6 = blk('U6noDIODE'); K6 = blk('K6noDIODE'); U7s = blk('U7scenes'); K7s = blk('K7scenes')
c_U7 = above(U7); c_U7c = above(U7, 'over_refc'); c_K7 = above(K7); c_K6 = above(K6)
c_U6 = above(U6); c_U6c = above(U6, 'over_refc'); c_U7s = above(U7s); c_U7sc = above(U7s, 'over_refc'); c_K7s = above(K7s)

note_U7 = 'Runs with lo>0: %s. Per-seed counts: %s.' % (nm(c_U7), seedcounts(U7, 'over_ref', RUNS18))
for id_ in ['L291.w1', 'L16.1', 'L38.w1', 'L38.w5', 'L296.w3', 'L374.w2', 'L520.w1']:
    put(id_, point=len(c_U7), method=BASE + ' Unknown camera (moge2 vs each of 18 runs, no _withK), seven sets. ' + note_U7,
        note='dup of L291.w1, recomputed here' if id_ != 'L291.w1' else '')
note = 'Runs with lo>0 over MoGe-2+.0407 (e+.0407 on every photo): %s. Per-seed counts: %s. Among the five leads: %d.' % (
    nm(c_U7c), seedcounts(U7, 'over_refc', RUNS18), len([m for m in c_U7c if m in FIVE]))
for id_ in ['L291.w2', 'L16.w1', 'L38.w2', 'L296.w4', 'L374.w3']:
    put(id_, point=len(c_U7c), method=BASE + ' Reference = published moge2 with e+.0407. ' + note)
note = ('True camera (_withK runs vs moge2_withK): runs with lo>0, seven sets: %s (count %d, per-seed %s); six sets without DIODE: %s (count %d, per-seed %s).'
        % (nm(c_K7) or 'none', len(c_K7), seedcounts(K7, 'over_ref', RUNS18), nm(c_K6) or 'none', len(c_K6), seedcounts(K6, 'over_ref', RUNS18)))
for id_ in ['L292.w1', 'L16.w2', 'L38.w3', 'L296.w5', 'L374.w4']:
    put(id_, point=len(set(c_K7) | set(c_K6)), method=BASE + ' ' + note,
        ambiguity='L292.w1 covers both seven and six sets; the value is the number of runs above 0 in either (0 in both).' if id_ == 'L292.w1' else '')
put('L351.w2', point=len(c_K6), method=BASE + ' True camera, six sets without DIODE. ' + note)

# without DIODE, unknown camera
uk = U6['unik3d']['over_ref']
note = ('Six sets without DIODE, unknown camera: runs with lo>0: %s; per-seed counts %s. UniK3D-L %.2f [%.2f, %.2f] (lo sd %.2f, lo>0 in %d of 10 seeds); Depth Pro 2 L %.2f [%.2f, %.2f].'
        % (nm(c_U6), seedcounts(U6, 'over_ref', RUNS18), uk['point'], uk['lo'], uk['hi'], uk['lo_sd'], sum(x > 0 for x in uk['lo_seeds']),
           U6['depthpro2']['over_ref']['point'], U6['depthpro2']['over_ref']['lo'], U6['depthpro2']['over_ref']['hi']))
amb = ('Count decided by the mean-over-seeds lower end. UniK3D-L sits on the border: its lower end (%.2f, sd %.2f over seeds) is within seed noise of 0, so the count is 4 by the mechanical rule and 3 if a border case is not counted as above 0.' % (uk['lo'], uk['lo_sd']))
for id_ in ['L291.w3', 'L374.w8']:
    put(id_, point=len(c_U6), method=BASE + ' ' + note, ambiguity=amb,
        alternatives=[{'label': 'border case (lower end within 1 seed-sd of 0) not counted', 'point': len(c_U6) - 1}])
amb_global.append('L291.w3/L374.w8: ' + amb)

# DIODE scenes
fg = U7s['foundationgeo']['over_ref']
note = ('DIODE places = its 6 scenes (indoors/scene_00019..21, outdoor/scene_00022..24, from the stored place label "<indoors|outdoor>/scene_x/scan_y" with the scan part dropped); photos equal within a scene. Runs with lo>0: %s; per-seed counts %s. FoundationGeo-1.1 %.2f [%.2f, %.2f].'
        % (nm(c_U7s), seedcounts(U7s, 'over_ref', RUNS18), fg['point'], fg['lo'], fg['hi']))
r3c = r3['counts']
for id_ in ['L291.w4', 'L520.w2']:
    put(id_, point=len(c_U7s), method=BASE + ' ' + note,
        ambiguity='Whether photos or scans count equally inside a DIODE scene is not stated; primary photos equal within the place.',
        alternatives=[{'label': 'scans equal within a DIODE scene', 'point': len(r3c['U_over_moge2'])}])
put('L520.w3', point=len(c_U7sc), method=BASE + ' DIODE scenes as places; over MoGe-2+.0407. Runs: %s; per-seed %s.' % (nm(c_U7sc), seedcounts(U7s, 'over_refc', RUNS18)),
    alternatives=[{'label': 'scans equal within a DIODE scene', 'point': len(r3c['U_over_moge2c'])}])
put('L520.w4', point=len(c_K7s), method=BASE + ' DIODE scenes as places; true camera. Runs above: %s; per-seed %s.' % (nm(c_K7s) or 'none', seedcounts(K7s, 'over_ref', RUNS18)),
    alternatives=[{'label': 'scans equal within a DIODE scene', 'point': len(r3c['K_over_moge2K'])}])
two = ['depthpro2_h', 'metricanything_pointmap']
both = [m for m in two if U6[m]['over_refc']['lo'] > 0 and U7s[m]['over_refc']['lo'] > 0]
put('L291.w5', point=len(both), method=BASE + ' MetricAnything and largest Depth Pro 2 over MoGe-2+.0407: without DIODE %s; DIODE scenes as places %s.' % (
    '; '.join('%s %.1f [%.2f, %.2f]' % (NAMES[m], U6[m]['over_refc']['point'], U6[m]['over_refc']['lo'], U6[m]['over_refc']['hi']) for m in two),
    '; '.join('%s %.1f [%.2f, %.2f]' % (NAMES[m], U7s[m]['over_refc']['point'], U7s[m]['over_refc']['lo'], U7s[m]['over_refc']['hi']) for m in two)))

for id_, m in [('L520.3', 'foundationgeo'), ('L520.4', 'unidepth_v2'), ('L520.5', 'moge2_vitb')]:
    g = U7s[m]['over_ref']; a = r3['rows'][m]['U_over_moge2']
    put(id_, **gfmt(g), method=BASE + ' %s vs moge2, unknown camera, DIODE places = 6 scenes, photos equal within a scene.' % NAMES[m],
        ambiguity='Photos vs scans equal within a DIODE scene not stated; primary photos equal (general rule).',
        alternatives=[{'label': 'scans equal within a DIODE scene', 'point': a['point'], 'lo': a['lo'], 'hi': a['hi']}])

# own constants
own = r1['own_const']['median']; c_own = above(own, key=None, among=[]) if False else [m for m in RUNS18 if own[m]['lo'] > 0]
uo = own['unik3d']
note = ('Each model and MoGe-2 get their own constant k fitted on the other six benchmarks (k minimises the weighted mean |e+k| with places equal within set and sets equal = weighted median of -e), refitted in every draw; gain of (model+k_model) over (moge2+k_moge2). Runs with lo>0: %s. Largest Depth Pro 2 %.1f [%.2f, %.2f], MetricAnything %.1f [%.2f, %.2f], UniK3D-L %.2f [%.2f, %.2f] (lo sd %.2f, lo>0 in %d of 10 seeds).'
        % (nm(c_own), own['depthpro2_h']['point'], own['depthpro2_h']['lo'], own['depthpro2_h']['hi'], own['metricanything_pointmap']['point'],
           own['metricanything_pointmap']['lo'], own['metricanything_pointmap']['hi'], uo['point'], uo['lo'], uo['hi'], uo['lo_sd'], sum(x > 0 for x in uo['lo_seeds'])))
ownm = r1['own_const']['mean']; ownf = r1['own_const']['median_fixed']
amb = ('The paper does not say how a constant is fitted, nor whether it is refitted in each draw. Primary: weighted median (min mean |e+k|; R4 PROTOCOL fits offsets "by mean |e|") refitted in every draw (rule of experiments/X4/K42/AMENDMENT_1.md). '
       'UniK3D-L lower end %.2f (sd %.2f) is at 0 within seed noise; mechanical count includes it; "clearly" in the text may exclude it.' % (uo['lo'], uo['lo_sd']))
alts = [{'label': 'border case not counted (UniK3D-L lower end within seed noise of 0)', 'point': len(c_own) - 1},
        {'label': 'constant = weighted mean of -e (least squares), refit per draw', 'point': len([m for m in RUNS18 if ownm[m]['lo'] > 0])},
        {'label': 'weighted median, fitted once (no refit in draws)', 'point': len([m for m in RUNS18 if ownf[m]['lo'] > 0])}]
for id_ in ['L291.w6', 'L374.w9']:
    put(id_, point=len(c_own), method=BASE + ' ' + note, ambiguity=amb, alternatives=alts)
amb_global.append('L291.w6/L374.w9: ' + amb)

# KITTI left out, unknown camera
UK = blk('U_no_KITTI')
for id_, m in [('L292.3', 'unik3d'), ('L292.4', 'foundationgeo'), ('L292.5', 'depthpro2')]:
    put(id_, **gfmt(UK[m]['over_ref']), method=BASE + ' %s vs moge2, unknown camera, six sets without KITTI (DIODE in).' % NAMES[m],
        alternatives=[{'label': 'also without DIODE', 'point': blk('U_no_KITTI_DIODE')[m]['over_ref']['point'],
                       'lo': blk('U_no_KITTI_DIODE')[m]['over_ref']['lo'], 'hi': blk('U_no_KITTI_DIODE')[m]['over_ref']['hi']}])
# true camera, largest Depth Pro 2 with sets left out
for id_, b in [('L292.7', 'K_no_KITTI'), ('L292.8', 'K_no_HAMMER'), ('L292.9', 'K_no_KITTI_DIODE'), ('L292.10', 'K_no_HAMMER_DIODE')]:
    put(id_, **gfmt(blk(b)['depthpro2_h']['over_ref']), method=BASE + ' depthpro2_h_withK vs moge2_withK, sets: %s.' % b)
# L292.w2, w3
negK = [m for m in FIVE if K7[m]['over_ref']['point'] < 0]
put('L292.w2', point=len(negK), method=BASE + ' Five leads; true-camera point gains: ' + '; '.join('%s %.1f' % (NAMES[m], K7[m]['over_ref']['point']) for m in FIVE))
lost = [m for m in negK if UK[m]['over_ref']['lo'] <= 0]
put('L292.w3', point=len(lost), method=BASE + ' Of the four with true-camera loss, unknown-camera gain without KITTI: ' + '; '.join(
    '%s %.1f [%.2f, %.2f]' % (NAMES[m], UK[m]['over_ref']['point'], UK[m]['over_ref']['lo'], UK[m]['over_ref']['hi']) for m in negK))

# per-set constant rows
P2 = r2['perset_published']; W2 = r2['perset_whole_x22']; L2 = r2['perset_later']
g = P2['NYUv2']['U']
put('L294.2', **gfmt(g), method=BASE + ' NYUv2 alone, moge2+.0407 vs moge2, unknown camera, 157 places of 8 photo numbers.')
gl = dict(point=-g['point'], lo=-g['hi'], hi=-g['lo'], lo_sd=g['hi_sd'], hi_sd=g['lo_sd'])
put('L645.7', point=-g['point'], method='As L294.2, printed as a loss (sign flipped): loss = -gain. Interval of the loss: [%.2f, %.2f].' % (gl['lo'], gl['hi']), note='dup of L294.2')
g = W2['NYUv2']['U']
for id_ in ['L294.3', 'L645.8']:
    put(id_, **gfmt(g), method='Whole photos: results/x22/records.jsonl.gz, model moge2, frame W (photo as stored), cam U, field e (median ln over all measured points); NYUv2 alone, 654 photos, places = blocks of 8 photo numbers (157; agree with the records\' place field); moge2 e+.0407 vs moge2; same redraw as above, 10 seeds x B=1000.')
g = W2['DDAD']['U']
put('L294.4', **gfmt(g), method='Whole photos (x22, moge2, W, U), DDAD alone, 1000 photos, places = blocks of 80 frame numbers (50); e+.0407 vs e.')
put('L645.10', point=-g['point'], lo=-g['hi'], hi=-g['lo'], lo_sd=g['hi_sd'], hi_sd=g['lo_sd'], n_seeds=10, B=1000,
    method='As L294.4, as a loss (sign flipped, interval ends swapped).')
g = P2['DDAD']['U']
for id_ in ['L294.5', 'L645.9']:
    put(id_, point=g['point'], method=BASE + ' DDAD alone, published moge2, cut, unknown camera, 50 places; point only (interval %.2f [%.2f, %.2f]).' % (g['point'], g['lo'], g['hi']))
g = P2['ETH3D']['U']; gw = W2['ETH3D']['U']
ex = g['exact']
put('L294.6', **gfmt(g), method=BASE + ' ETH3D alone (10 scenes), published moge2 (cut), unknown camera, e+.0407 vs e. Bootstrap (primary; the paper does not call this interval exact).',
    ambiguity='Cut (published) vs whole (x22) feeding: primary cut/published, because the next sentence pairs ETH3D with the cut-photo own run (-8.6). Also: exact enumeration (10 places) vs redraws.',
    alternatives=[{'label': 'exact enumeration of all 10^10 redraws (cut, published), linear', 'point': g['point'], 'lo': ex['lo']['linear'], 'hi': ex['hi']['linear']},
                  {'label': 'whole photos (x22 moge2 W/U), bootstrap', 'point': gw['point'], 'lo': gw['lo'], 'hi': gw['hi']},
                  {'label': 'whole photos (x22), exact', 'point': gw['point'], 'lo': gw['exact']['lo']['linear'], 'hi': gw['exact']['hi']['linear']}])
amb_global.append('L294.6: cut/published (primary) vs whole/x22; bootstrap (primary) vs exact enumeration.')

# ten sets, true camera, constant
ten = {s: P2[s]['K'] for s in SETS7}
ten['ZEDD'] = L2['ZEDD']['K']; ten['RELLIS-3D'] = L2['RELLIS-3D']['K']; ten['FIORD'] = L2['FIORD']['K']
txt = '; '.join('%s %.1f [%.2f, %.2f]' % (s, g['point'], g['lo'], g['hi']) for s, g in ten.items())
neg = [s for s, g in ten.items() if g['point'] < 0]; clr = [s for s, g in ten.items() if g['hi'] < 0]
src = (' True camera, per set, gain of MoGe-2+.0407 over MoGe-2, places equal. Seven benchmarks: published moge2_withK (cut). ZEDD (46 scenes), RELLIS-3D (20 blocks, field "scene"), FIORD (4 scenes): our runs, experiments/R2/gate1_records/{zedd,rellis,fiord}.jsonl.gz, arm moge2/K, field e_med (photos cut by the loader per section 4.2). ')
exact_note = ' Exact enumeration (ETH3D, HAMMER, FIORD) gives the same verdicts: ETH3D hi %.2f, HAMMER hi %.2f, FIORD hi %.2f. rellis_nocomp gives %.1f [%.2f, %.2f].' % (
    P2['ETH3D']['K']['exact']['hi']['linear'], P2['HAMMER']['K']['exact']['hi']['linear'], L2['FIORD']['K']['exact']['hi']['linear'],
    L2['RELLIS-3D_nocomp']['K']['point'], L2['RELLIS-3D_nocomp']['K']['lo'], L2['RELLIS-3D_nocomp']['K']['hi'])
amb10 = 'Which MoGe-2 run on the three later sets is not stated; used our runs of R2/gate1_records (the only per-photo true-camera MoGe-2 errors there); rellis.jsonl.gz is used (its unknown-camera constant gain 17.2 equals Table S3), rellis_nocomp is an alternative with the same verdict.'
put('L294.w1', point=len(neg), method='Per-set redraws, 10 seeds x B=1000.' + src + txt + exact_note, ambiguity=amb10)
put('L294.w2', point=len(clr), method='Interval below 0 (hi<0) on: ' + ', '.join(clr) + '.' + src + txt + exact_note, ambiguity=amb10)
put('L294.w3', point=len([s for s in neg if s != 'DIODE']), method='As L294.w1 without DIODE.' + src)
put('L294.w4', point=len([s for s in clr if s != 'DIODE']), method='As L294.w2 without DIODE: ' + ', '.join(s for s in clr if s != 'DIODE') + '.' + src)

# leave one benchmark out (S5)
loo = {s: blk('U_no_' + s) for s in SETS7}
cmin = min(SETS7, key=lambda s: loo[s]['_const']['point'])
put('L522.2', **gfmt(loo[cmin]['_const']), method=BASE + ' Constant .0407 over published moge2, unknown camera, each set left out in turn; minimum point is without %s; interval of that case. All seven: %s.' % (
    cmin, '; '.join('%s %.1f [%.2f, %.2f]' % (s, loo[s]['_const']['point'], loo[s]['_const']['lo'], loo[s]['_const']['hi']) for s in SETS7)))
A5 = r1['avg5']
AV = ('Average of five = mean over MoGe-2, FoundationGeo-1.1, Depth Pro 2 L, UniDepthV2-L, UniK3D-L of the per-photo signed e (published runs; [1] publishes per-photo errors only, so the ln-depth maps cannot be averaged). '
      'Photos equal within a set, sets equal; redraw units: every photo of NYUv2, DDAD, iBims-1 its own place (S5), KITTI drives, ETH3D scenes, DIODE scans, HAMMER scenes; set mean in a draw = sum of drawn |e| / number of drawn photos. 10 seeds x B=1000. ')
cases = ['no_' + s for s in SETS7]
for id_, key, lab in [('L522.3', 'vs_moge2_U', 'MoGe-2'), ('L522.4', 'vs_MA_U', 'MetricAnything')]:
    cm = min(cases, key=lambda c: A5[c][key]['point'])
    put(id_, **gfmt(A5[cm][key]), method=AV + 'Gain over %s, unknown camera; minimum over leave-one-out cases at %s. All: %s.' % (
        lab, cm, '; '.join('%s %.1f [%.2f, %.2f]' % (c, A5[c][key]['point'], A5[c][key]['lo'], A5[c][key]['hi']) for c in cases)),
        ambiguity='Average of five built from per-photo e (mean of signed errors); photo weighting from 5.1/S2.')
g = blk('K_no_HAMMER')['moge2_vitl_normal']['over_ref']
put('L522.5', **gfmt(g), method=BASE + ' moge2_vitl_normal_withK vs moge2_withK, true camera, six sets without HAMMER.')
# L522.w1: three gains that stay
LC = r1['loo_const_moge2']['median']
stay = {'const .0407': min(loo[s]['_const']['lo'] for s in SETS7), 'avg5 over MoGe-2': min(A5[c]['vs_moge2_U']['lo'] for c in cases),
        'avg5 over MetricAnything': min(A5[c]['vs_MA_U']['lo'] for c in cases)}
put('L522.w1', point=sum(v > 0 for v in stay.values()), method='Smallest lower end over the seven leave-one-out cases: ' + '; '.join('%s %.2f' % kv for kv in stay.items()) + '. ' + AV)
hang = {'own constant from the other benchmarks (MoGe-2)': [c for c in cases if LC[c]['lo'] <= 0],
        'avg5 over largest Depth Pro 2': [c for c in cases if A5[c]['vs_DP2H_U']['lo'] <= 0],
        'avg5 over MoGe-2, true camera': [c for c in cases if A5[c]['vs_moge2_K']['lo'] <= 0]}
full = {'own constant': LC['all'], 'avg5/DP2H': A5['all']['vs_DP2H_U'], 'avg5/MoGe-2 K': A5['all']['vs_moge2_K']}
put('L522.w2', point=sum(1 for v in hang.values() if v), method=('Gains that have lo>0 on all seven sets but lose it in some leave-one-out case. Full: ' +
    '; '.join('%s %.1f [%.2f, %.2f]' % (k, v['point'], v['lo'], v['hi']) for k, v in full.items()) + '. Cases without lo>0: ' +
    '; '.join('%s: %s' % (k, ', '.join(v)) for k, v in hang.items()) +
    '. LOO constant: on each remaining set a constant fitted on the other remaining sets (weighted median, refit per draw). ' + AV),
    ambiguity='Which gains were checked is defined only by the text (three stay, three hang); the constant-fit method is not stated (see L291.w6).')
cnts = {s: [m for m in FIVE if loo[s][m]['over_ref']['lo'] > 0] for s in SETS7}
put('L522.w3', point=min(len(v) for v in cnts.values()), method=BASE + ' Five leads over MoGe-2, unknown camera, each set left out: ' + '; '.join('no %s: %d' % (s, len(v)) for s, v in cnts.items()))
put('L522.w4', point=max(len(v) for v in cnts.values()), method='As L522.w3: ' + '; '.join('no %s: %d' % (s, len(v)) for s, v in cnts.items()))
kk = above(blk('K_no_KITTI')); kh = above(blk('K_no_HAMMER'))
put('L522.w5', point=len(kk), method=BASE + ' True camera, without KITTI: runs with lo>0: %s; per-seed %s.' % (nm(kk), seedcounts(blk('K_no_KITTI'), 'over_ref', RUNS18)))
put('L522.w6', point=len(kh), method=BASE + ' True camera, without HAMMER: runs with lo>0: %s; per-seed %s.' % (nm(kh), seedcounts(blk('K_no_HAMMER'), 'over_ref', RUNS18)))

# DIODE scenes count
pc = r1['place_counts']
for id_ in ['L291.3', 'L77.4', 'L520.2']:
    put(id_, point=pc['scenes']['DIODE'], method='Distinct scene ids among the 20 DIODE scan labels of errors_44runs.npz (pl = "<indoors|outdoor>/scene_000xx/scan_00yyy"; scene = label without the scan part): indoors/scene_00019 (1 scan), _00020 (4), _00021 (5), outdoor/scene_00022 (5), _00023 (3), _00024 (2); file names agree with the labels.')

# ---------------- S6: width correction
LCm = r1['lambda_common']
def verdict(g):
    return 'above' if g['lo'] > 0 else ('below' if g['hi'] < 0 else 'open')
base = {k: verdict(g) for k, g in LCm['0.0'].items()}
ch = set()
for key, d in LCm.items():
    for k, g in d.items():
        if verdict(g) != base[k]:
            ch.add(k)
chi = set()
for key, d in r1['lambda_independent'].items():
    for k, g in d.items():
        if verdict(g) != base[k]:
            chi.add(k)
lam_method = ('Width correction on DIODE only: e -> e + lambda*delta, delta = ln(1336/1321) = %.5f (the model follows the longer width focal, depth farther), lambda in {0,.1,...,1}, primary: one common lambda for every model. ' % r1['delta'])
for id_ in ['L536.w2', 'L351.w1']:
    put(id_, point=len(ch), method=lam_method + BASE + ' 19 verdicts (18 runs vs MoGe-2 and MoGe-2+.0407 vs MoGe-2, true camera, seven sets); verdict = above/below/contains 0 by mean-over-seeds ends; changes vs lambda=0 over the grid: %d. Same with delta=ln(1.012): %d; with independent shares for model and MoGe-2 (0,.5,1 each): %d.' % (len(ch), len(ch), len(chi)),
        ambiguity='How a share maps to e and whether lambda is per model are not stated; primary: common lambda, full shortfall at lambda=1.',
        alternatives=[{'label': 'independent shares per model (grid 0,.5,1)', 'point': len(chi)}])
AL = r1['avg5_lambda_common']
keys = ['%.1f' % (0.1 * i) for i in range(11)]
pts = [AL[k]['point'] for k in keys]; plo = [AL[k]['lo_pooled'] for k in keys]
slo = [x for k in keys for x in AL[k]['lo_seeds']]
AI = r1['avg5_lambda_independent']
ipts = [g['point'] for g in AI.values()]; iplo = [g['lo_pooled'] for g in AI.values()]; islo = [x for g in AI.values() for x in g['lo_seeds']]
ld = '; '.join('lambda %s: %.2f [pooled lo %.2f]' % (k, AL[k]['point'], AL[k]['lo_pooled']) for k in keys)
lam_amb = ('Mapping of a share to e not stated (primary: full ln(1336/1321) at share 1, added on DIODE photos); common share for all models (primary) vs one share per model (alternative); number of draws per run not stated (B=1000 used, 10 runs).')
common = lam_method + 'Average of five (mean of members\' corrected e; MoGe-2 inside moves like MoGe-2 alone) vs moge2_withK, true camera, seven sets, photos equal within set, S5 redraw units (as S2). ' + ld
put('L536.7', point=min(pts), method=common, ambiguity=lam_amb, alternatives=[{'label': 'one share per model (MoGe-2 and the other four, grid .25)', 'point': min(ipts)}])
put('L536.8', point=max(pts), method=common, ambiguity=lam_amb, alternatives=[{'label': 'one share per model', 'point': max(ipts)}])
put('L536.9', point=min(plo), method=common + ' Lower end from the 10 runs x 1000 draws pooled; minimum over lambda.', ambiguity=lam_amb, alternatives=[{'label': 'one share per model', 'point': min(iplo)}])
put('L536.10', point=max(plo), method=common + ' Pooled lower end; maximum over lambda.', ambiguity=lam_amb, alternatives=[{'label': 'one share per model', 'point': max(iplo)}])
put('L536.11', point=min(slo), method=common + ' Lower end of single runs (each B=1000), minimum over 10 runs and lambda.', ambiguity=lam_amb + ' The range over single runs grows with the number of runs and shrinks with B.', alternatives=[{'label': 'one share per model', 'point': min(islo)}])
put('L536.12', point=max(slo), method=common + ' Lower end of single runs, maximum over 10 runs and lambda.', ambiguity=lam_amb, alternatives=[{'label': 'one share per model', 'point': max(islo)}])
AF = r1['avg5_lambda_first_count']
flo = [x for k in keys for x in AF[k]['lo_seeds']]
f1 = AF['1.0']['lo_seeds']
fc = lam_method + 'Superseded first count: moge2_withK held at lambda=0 while the whole average (all five members) is shifted by lambda*delta; single runs (B=1000), range over 10 runs and lambda in [0,1]. '
put('L536.13', point=min(flo), method=fc, ambiguity='Whether the first count scanned the share of the average or used only the full share is not stated; primary: scan 0..1.',
    alternatives=[{'label': 'average at full share only', 'point': min(f1)}])
put('L536.14', point=max(flo), method=fc, ambiguity='As L536.13.', alternatives=[{'label': 'average at full share only', 'point': max(f1)}])

NEG = 'correction with the opposite sign (e - lambda*delta), common share'
for id_, val in [('L536.7', r4['gain_range'][0]), ('L536.8', r4['gain_range'][1]), ('L536.9', r4['pooled_lo_range'][0]),
                 ('L536.10', r4['pooled_lo_range'][1]), ('L536.11', r4['single_lo_range'][0]), ('L536.12', r4['single_lo_range'][1]),
                 ('L536.13', r4['first_single_lo_range'][0]), ('L536.14', r4['first_single_lo_range'][1])]:
    items[id_].setdefault('alternatives', []).append({'label': NEG, 'point': val})
for id_ in ['L536.w2', 'L351.w1']:
    items[id_]['alternatives'].append({'label': NEG, 'point': r4['verdict_changes']})

# width shortfall (X15 per-pair rows)
w = X15
put('L536.2', point=w['primary_lo'], method=w['method'], ambiguity=w['ambiguity'], alternatives=w['alts_lo'])
put('L536.3', point=w['primary_hi'], method=w['method'], ambiguity=w['ambiguity'], alternatives=w['alts_hi'])
put('L536.w1', point=2, method='Per-pair records of the DIODE check hold two estimates of the lens for every usable pair: the free fit f (fx=fy, no use of the names) and the best scale s of the stored lens (rules A4 of experiments/X15_benchmark_check/RULES.md); both give the width shortfall (L536.2/L536.3). Two programs (lens_result.json, recount_lens.json) give the same medians.',
    ambiguity='The paper does not name the two ways; read as the two estimators of RULES A4 (an alternative reading, two programs, also gives 2).')

# ray vs axis (arithmetic)
ra = r2['arith']
vals = []
for kf in ['ray_axis_1321_1321', 'ray_axis_1336_1321']:
    for km in ['mean_ratio_minus_1_pct', 'mean_ln_ratio_pct', 'mean_1_minus_inv_pct']:
        vals.append((kf + ':' + km, ra[kf][km]))
mth = ('Mean over all 1024x768 pixel centres of the ray/axis depth ratio sqrt(1+((u-512)/fx)^2+((v-384)/fy)^2): measures mean(ratio)-1, mean ln(ratio), 1-mean(1/ratio), for fx,fy = 1321,1321 and 1336,1321. Values: ' +
       '; '.join('%s %.2f%%' % kv for kv in vals) + '. All lie in [3, 4]%%. With the camera file (886.81, 927.06): %.2f%%.' % ra['ray_axis_886.81_927.06']['mean_ratio_minus_1_pct'])
amb = 'The paper does not say which measure or focal length spans "3 to 4%"; lower end reported = smallest of the variants, upper end = largest; every variant lies inside 3 to 4%.'
put('L351.7', point=min(v for _, v in vals), method=mth, ambiguity=amb)
put('L351.8', point=max(v for _, v in vals), method=mth, ambiguity=amb)

# ---------------- order and write
ids = json.load(open('/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/recompute/TASKS.json'))['G02_sec55_cut']
missing = [i for i in ids if i not in items]
assert not missing, missing
rows = []
for i in ids:
    d = items[i]
    for k in ['point', 'lo', 'hi', 'lo_sd', 'hi_sd']:
        if d.get(k) is not None and not isinstance(d[k], int):
            d[k] = round(float(d[k]), 4)
    if 'alternatives' in d:
        for a in d['alternatives']:
            for k in ['point', 'lo', 'hi']:
                if a.get(k) is not None and not isinstance(a[k], int):
                    a[k] = round(float(a[k]), 4)
    rows.append(d)
out = {'group': 'G02_sec55_cut', 'items': rows, 'ambiguities': amb_global}
json.dump(out, open(D + '/items_assembled.json', 'w'), indent=1)
print(len(rows))
for d in rows:
    print(d['id'], d['point'], d.get('lo'), d.get('hi'), d.get('lo_sd'), d.get('hi_sd'))
