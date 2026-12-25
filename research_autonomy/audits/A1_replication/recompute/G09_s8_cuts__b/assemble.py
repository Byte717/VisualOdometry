"""Assemble recomputed.json for G09_s8_cuts__b from raw_results.json and nyu_cut_share.json."""
import json
import os

OUT = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(f'{OUT}/raw_results.json'))
NY = json.load(open(f'{OUT}/nyu_cut_share.json'))
CNT = R['counts']

BASE = ('Per-photo e: published runs of [1] from results/dimed_errors/errors_44runs.npz (loader-cut photos, '
        'benchmark masks, median of ln(pred/true)); our older uncut runs from research_reset/experiments/'
        'E020_camera_consistency/records_<model>.jsonl, field full_U.log_scale (unknown camera) or '
        'full_K.log_scale (true camera) = ln(median pred / median true), own mask; sign checked against '
        'the published e (correlation +0.65 to +0.97 on DIODE/NYUv2/ETH3D, i.e. same sign convention). '
        'MoGe-2 = moge2_vitl_normal (published) / E020 moge2_vitl, whose weight file hashes to the '
        'moge-2-vitl-normal checkpoint. 191 photos matched by source file name via cohort_v1.json. '
        'Places: NYUv2 blocks of 8 photo numbers (40 blocks, one photo each), KITTI drives (28), '
        'ETH3D scenes (10), DIODE scans (19) from the npz place labels. ')
AVG = ('|e| averaged with photos equal within a place, places equal within a set, sets equal; '
       'gain = 100*(1 - M_new/M_ref). ')
BOOT = ('Interval: redraw whole places with replacement within each set (sets fixed), the same draws for '
        'all quantities of a comparison, percentile 2.5/97.5 (numpy linear), 10 seeds x B=1000; lo/hi = '
        'mean over seeds, lo_sd/hi_sd = s.d. over seeds. ')
CONST = 'MoGe-2 plus the constant: e + .0407 on every photo. '

items = []
ambig = []


def item(rid, d=None, method='', ambiguity='', note='', point=None, alts=None, **kw):
    it = {'id': rid, 'status': 'computed', 'method': method, 'ambiguity': ambiguity, 'cannot_reason': ''}
    if d is not None and isinstance(d, dict) and 'lo' in d:
        it.update({'point': round(d['point'], 4), 'lo': round(d['lo'], 4), 'hi': round(d['hi'], 4),
                   'lo_sd': round(d['lo_sd'], 4), 'hi_sd': round(d['hi_sd'], 4),
                   'n_seeds': d['n_seeds'], 'B': d['B'], 'exact_interval': False})
    else:
        it.update({'point': point if point is not None else (round(d['point'], 4) if d else None),
                   'lo': None, 'hi': None})
    if alts:
        it['alternatives'] = alts
    if note:
        it['note'] = note
    it.update(kw)
    items.append(it)


# ---- counts on line 594 / 596 ----
cm = ('Count of photos in the E020 older-run records (191 lines per model, same sample ids for all four '
      'models), each matched by source file name to a photo of the published runs in errors_44runs.npz; '
      'all 191 matched. Per set: ')
item('L594.1', point=CNT['photos'], method=cm + 'total.')
item('L594.2', point=CNT['NYUv2'], method=cm + 'NYUv2.')
item('L594.4', point=CNT['ETH3D'], method=cm + 'ETH3D (40 drawn, 9 in locked scenes absent from both sources).')
item('L594.5', point=CNT['DIODE'], method=cm + 'DIODE (40 indoor + 40 outdoor).')
item('L594.7', point=CNT['DIODE'], method=cm + 'DIODE. Repeat of L594.5; that the loader changes nothing on '
     'these photos is not checkable from raw records here (no per-photo loader geometry is stored).')
item('L594.8', point=CNT['photos'], method=cm + 'total (repeat of L594.1).')
item('L594.w1', point=CNT['benchmarks'], method=cm + 'number of benchmarks with photos (NYUv2, KITTI, ETH3D, DIODE).')
item('L596.1', point=CNT['photos'], method=cm + 'total (repeat of L594.1).')
item('L594.w2', point=0.5,
     method=('Ratio of MoGe-2 image tokens: our older runs 1800 (research_reset/experiments/'
             'E020_camera_consistency/model_moge2_vitl.json, "tokens": 1800) over 3600, the token count of '
             'our runs that reproduce the published MoGe-2 errors on loader-cut photos (results/x22/'
             'records.jsonl.gz, model moge2 and moge2_normal, frame L, "tokens": 3600). 1800/3600 = 0.5.'),
     ambiguity=('The token count of the published runs of [1] is not stored; 3600 is taken from our runs that '
                'reproduce them (X22 frame L).'))
ambig.append('L594.w2: published token count inferred from our reproducing runs (X22, 3600 tokens).')

m9 = ('DIODE, 80 photos, unknown camera: median over photos of |e_ours - e_published| (our older uncut run '
      'full_U.log_scale minus published e of the same model version). ')
for rid, nm in [('L594.9', 'MoGe-2 normals version (moge2_vitl_normal)'), ('L594.10', 'UniDepthV2-L (unidepth_v2)')]:
    d = R[rid]
    item(rid, point=round(d['point'], 4), method=m9 + nm + '. ln units.',
         ambiguity='"move the error by .04 (middle photo)": primary = median of |delta e|; alternatives: |median delta e| and mean |delta e|.',
         alts=[{'label': '|median of signed delta e|', 'point': round(d['alt_abs_median_signed'], 4)},
               {'label': 'median of signed delta e (ours - published)', 'point': round(d['alt_median_signed'], 4)},
               {'label': 'mean of |delta e|', 'point': round(d['alt_mean_abs'], 4)}])
ambig.append('L594.9/L594.10: "middle photo" read as the median over the 80 DIODE photos of |e_ours - e_published|; |median of signed difference| given as alternative.')

# ---- Table S6 ----
lab = {'pub': 'cut (published runs of [1])', 'own': 'uncut (our older E020 runs)'}
cam = {'U': 'unknown camera', 'K': 'true camera'}
spec = [('L600.2', 'C', 'pub', 'U'), ('L600.3', 'C', 'own', 'U'), ('L600.4', 'C', 'pub', 'K'), ('L600.5', 'C', 'own', 'K')]
for rid, mname in [('L601', 'MetricAnything (metricanything_pointmap)'), ('L602', 'FoundationGeo-1.1'), ('L603', 'UniDepthV2-L')]:
    spec += [(f'{rid}.1', mname, 'pub', 'U'), (f'{rid}.2', mname, 'own', 'U'), (f'{rid}.3', mname, 'pub', 'K'), (f'{rid}.4', mname, 'own', 'K')]
for rid, mname, way, c in spec:
    what = (CONST + 'gain of MoGe-2 plus .0407 over MoGe-2') if mname == 'C' else f'gain of {mname} over MoGe-2 (normals version)'
    item(rid, R[rid], method=f'Table S6, {cam[c]}, {lab[way]}, 191 photos, four sets: {what}. ' + BASE + AVG + BOOT,
         ambiguity='')

# ---- L604: mean signed error on KITTI ----
for rid, way, c in [('L604.1', 'pub', 'U'), ('L604.2', 'own', 'U'), ('L604.3', 'pub', 'K'), ('L604.4', 'own', 'K')]:
    d = R[rid]
    item(rid, point=round(d['point'], 4),
         method=(f'Mean signed e of MoGe-2 (normals version), {cam[c]}, {lab[way]}, 40 KITTI photos; primary: '
                 'photos equal within a drive, 28 drives equal (the paper\'s default weighting of section 3.1). '
                 'ln units.'),
         ambiguity='Weighting of the mean signed error not stated; primary drives equal (paper default), alternative photos equal.',
         alts=[{'label': 'photos equal (plain mean over 40 photos)', 'point': round(d['alt_photos_equal'], 4)},
               {'label': 'median over 40 photos', 'point': round(d['alt_median_photo'], 4)}])
ambig.append('L604.1-4: weighting of the "mean signed error on KITTI" not stated; primary = drives equal (section 3.1 default), alternative = photos equal.')

# ---- L607 ----
item('L607.1', R['L607.1'], method=('True camera, 191 photos: uncut gain minus cut gain of MoGe-2 plus .0407 over MoGe-2 '
                                   '(normals), percentage points, sign uncut - cut, both gains computed on the same '
                                   'place draws. ' + BASE + AVG + BOOT))
g2 = R['L607.2']
item('L607.2', g2, method=('KITTI only (40 photos, 28 drives), true camera, cut (published): how much worse MoGe-2 plus '
                           '.0407 is than MoGe-2, reported in the printed "worse" convention = -gain = '
                           '100*(M_new/M_ref - 1); interval ends are minus the gain interval ends (swapped). '
                           + BASE + AVG + BOOT),
     note=f"In gain convention: {round(g2['gain_convention']['point'], 4)} [{round(g2['gain_convention']['lo'], 4)}, {round(g2['gain_convention']['hi'], 4)}].")
item('L607.3', R['L607.3'], method='KITTI only (40 photos, 28 drives), true camera, uncut (ours): gain of MoGe-2 plus .0407 over MoGe-2. ' + BASE + AVG + BOOT)
item('L607.4', R['L607.4'], method='Without KITTI (NYUv2, ETH3D, DIODE; 151 photos; three sets equal), true camera, cut (published): gain of MoGe-2 plus .0407 over MoGe-2. ' + BASE + AVG + BOOT)
item('L607.5', R['L607.5'], method='Without KITTI (three sets equal), true camera, uncut (ours): gain of MoGe-2 plus .0407 over MoGe-2. ' + BASE + AVG + BOOT)
item('L607.6', R['L607.6'], method=('NYUv2 only (40 photos in 40 blocks of 8 photo numbers, so blocks and photo-as-place '
                                   'coincide), true camera, uncut (ours): gain of MoGe-2 plus .0407 over MoGe-2. ' + BASE + AVG + BOOT))
e7 = R['L607.7']['exact_alt']
item('L607.7', R['L607.7'], method=('ETH3D only (31 photos, 10 scenes), true camera, uncut (ours): gain of MoGe-2 plus .0407 '
                                   'over MoGe-2. Primary interval by redrawing scenes (the paper does not call this '
                                   'interval exact). ' + BASE + AVG + BOOT),
     ambiguity=('ETH3D has 10 places; Table 4 uses exact intervals for sets with ten places or fewer, but this '
                'interval is not marked exact. Primary = bootstrap; exact enumeration (all 10^10 draws, 92,378 '
                'multisets) given as alternative.'),
     alts=[{'label': 'exact enumeration of all draws (all five numpy percentile methods give the same ends)',
            'point': round(R['L607.7']['point'], 4), 'lo': round(e7['lo_alts']['linear'], 4), 'hi': round(e7['hi_alts']['linear'], 4)}])
ambig.append('L607.7 (ETH3D only, 10 scenes): bootstrap primary because the paper does not mark it exact; exact enumeration given as alternative.')
item('L607.8', R['L607.8'], method='DIODE only (80 photos, 19 scans), true camera, uncut (ours): gain of MoGe-2 plus .0407 over MoGe-2. ' + BASE + AVG + BOOT)
for rid, mname, way in [('L607.9', 'MetricAnything', 'pub'), ('L607.10', 'MetricAnything', 'own'), ('L607.11', 'FoundationGeo-1.1', 'pub'),
                        ('L607.12', 'FoundationGeo-1.1', 'own'), ('L607.13', 'UniDepthV2-L', 'pub'), ('L607.14', 'UniDepthV2-L', 'own')]:
    item(rid, R[rid], method=f'Unknown camera, {lab[way]}, 191 photos: gain of {mname} over MoGe-2 (normals) plus .0407. ' + BASE + AVG + BOOT)
item('L607.w1', point=R['L607.w1']['point'], method='Count of the two ways (L607.4 cut, L607.5 uncut, recomputed) whose point gain of the constant without KITTI, true camera, is below 0.')
item('L607.w2', point=R['L607.w2']['point'], method='Count of the six (model, way) true-camera gains over MoGe-2 (recomputed L601.3, L601.4, L602.3, L602.4, L603.3, L603.4) whose recomputed 95% interval lies entirely above 0 (mean-over-seeds lower end > 0).')
item('L607.w3', point=R['L607.w3']['point'], method='Count of the six unknown-camera gains over MoGe-2 plus .0407 (recomputed L607.9 to L607.14) whose recomputed interval lies entirely above 0.')
item('L607.w4', point=R['L607.w4']['point'], method='Count of the two ways (recomputed L600.2 cut, L600.3 uncut) with a positive point gain of MoGe-2 plus .0407 over MoGe-2, unknown camera.',
     note=f"Both of these intervals also lie above 0: {R['L607.w4']['both_intervals_above_0']} of 2.")

# ---- L617 ----
cm17 = ('Correlation across NYUv2 places (40 blocks of 8 photo numbers, one photo each) between the MoGe line '
        'error (mean of the signed e of MoGe-2 normals version and MetricAnything at the place) and the '
        'signed e of UniDepthV2-L (alone for the Uni line), unknown camera. Primary: Pearson r of the place '
        'errors. Interval: redraw NYUv2 places, 10 seeds x B=1000, percentile 2.5/97.5. ')
for rid, way in [('L617.1', 'pub'), ('L617.2', 'own')]:
    d = R[rid]
    alts = [{'label': 'c_place (coefficient of additivity, section 3.3)', 'point': round(d['c_place']['point'], 4),
             'lo': round(d['c_place']['lo'], 4), 'hi': round(d['c_place']['hi'], 4)},
            {'label': 'Spearman rank correlation (point only)', 'point': round(d['spearman_point'], 4)}]
    if rid == 'L617.1':
        p = R['L617.1_alt_plain_moge2_cut']['pearson']
        alts.append({'label': 'Pearson r with the published MoGe-2 without normals (moge2) in the MoGe line',
                     'point': round(p['point'], 4), 'lo': round(p['lo'], 4), 'hi': round(p['hi'], 4)})
    item(rid, d['pearson'], method=cm17 + f'{lab[way]}.',
         ambiguity=('"correlation" not defined: primary Pearson r of place errors; alternative c_place (the paper\'s '
                    '"rise and fall together from place to place" phrase is used for the place part). Camera not '
                    'stated (default unknown). MoGe line taken as MoGe-2 normals version + MetricAnything in both ways.'))
ambig.append('L617.1/L617.2: "correlation" read as Pearson r of NYUv2 place errors (MoGe line = mean of MoGe-2 normals and MetricAnything; Uni = UniDepthV2-L); c_place and Spearman given as alternatives; camera unknown by default.')
w1d = R['L617.w1_detail']
det = '; '.join(f"{k}: r={v['pearson']['point']:.3f} [{v['pearson']['lo']:.3f}, {v['pearson']['hi']:.3f}]" for k, v in w1d.items())
item('L617.w1', point=R['L617.w1']['point'],
     method=('Sum over KITTI (28 drives), ETH3D (10 scenes), DIODE (19 scans) and both ways (cut published, uncut '
             'ours) of cases where the place correlation of L617.1 (Pearson r, unknown camera) has a 95% interval '
             '(redrawn places, 10 seeds x B=1000) entirely above 0. Per case: ' + det + '.'),
     ambiguity='Same definition ambiguity as L617.1; with c_place instead of r the count is also ' + str(R['L617.w1']['alt_c_place']) + '; ETH3D exact enumeration (10 places) also gives lower ends below 0.',
     alts=[{'label': 'count with c_place', 'point': R['L617.w1']['alt_c_place']}])
for rid, way, c in [('L617.3', 'pub', 'U'), ('L617.4', 'own', 'U'), ('L617.5', 'pub', 'K'), ('L617.6', 'own', 'K')]:
    item(rid, R[rid], method=(f'{cam[c]}, {lab[way]}, 191 photos: gain of the average of MetricAnything, FoundationGeo-1.1 '
                              'and UniDepthV2-L over MetricAnything; the average of a photo is the mean of the three '
                              'signed per-photo e (equal weights in ln). ' + BASE + AVG + BOOT),
         ambiguity=('Per-pixel averaging of log depth cannot be done from stored per-photo errors (and with own masks '
                    'the pixel set is undefined); the mean of the signed per-photo e is used.'))
ambig.append('L617.3-6: average of three models formed as the mean of signed per-photo e (no per-pixel maps stored).')

# ---- L645.11 ----
nyc = NY['centre_W/2']
nyc2 = NY['centre_(W-1)/2']
item('L645.11', point=round(nyc['share_pixels_pct'], 2),
     method=('Reconstruction, NYUv2: every stored photo has the same size (464x624) and camera (cohort_v1.json '
             'K_pixels), and every loader-cut frame in results/x22/records.jsonl.gz (33 NYUv2 photos, frame L) has '
             'the same size (480x640) and true horizontal field of view (60.594 deg), so all photos, and the middle '
             'one, have the same value. Turn = angle between the axis and the ray through the middle of the stored '
             f'photo ({nyc["turn_deg"]:.2f} deg); the centred cut rectangle (square pixels) is mapped back into the stored '
             'photo through the minimal rotation, clipped to the frame; share = its pixel area / stored pixel area, %.'),
     ambiguity=('No raw per-photo loader-geometry records exist (only X16 *.out.txt, forbidden; iLab results/x16 '
                'holds only the HAMMER/ETH3D lens files). "Share of the field" read as share of the stored photo\'s '
                'pixel area; alternative: share of its solid angle. Pixel-centre convention changes it by <.01.'),
     alts=[{'label': 'share of solid angle of the stored photo', 'point': round(nyc['share_solid_angle_pct'], 2)},
           {'label': 'pixel share with middle at ((W-1)/2, (H-1)/2)', 'point': round(nyc2['share_pixels_pct'], 2)}])
ambig.append('L645.11: no raw loader-geometry records; reconstructed from camera (cohort_v1.json) and loader-cut frame size/field of view (X22 frame L); share read as pixel area of the stored photo (solid-angle share as alternative).')

FILES = [
    'research_autonomy/audits/A1_replication/recompute/TASKS.json',
    'research_autonomy/audits/A1_replication/LIST.json (my 57 rows)',
    'research_autonomy/audits/A1_replication/LIST.md (lines 1-60: How made, Kinds, Tolerances, Blindness, Counts)',
    'research_autonomy/reports/PAPER_DRAFT.md (lines 60-130, 150-175, 208-268, 510-530, 570-650; single lines 99, 169, 594-645)',
    'research_autonomy/results/dimed_errors/README.md',
    'research_autonomy/results/dimed_errors/errors_44runs.npz',
    'research_reset/experiments/E020_camera_consistency/records_moge2_vitl.jsonl',
    'research_reset/experiments/E020_camera_consistency/records_metricanything.jsonl',
    'research_reset/experiments/E020_camera_consistency/records_foundationgeo.jsonl',
    'research_reset/experiments/E020_camera_consistency/records_unidepthv2.jsonl',
    'research_reset/experiments/E020_camera_consistency/model_{moge2_vitl,metricanything,foundationgeo,unidepthv2}.json',
    'research_reset/experiments/E020_camera_consistency/*.jsonl (line counts only, incl. records_da3metric, records_moge2_vitb)',
    'DepthModelMax_Research/campaigns/v5_macos_20261216/manifests/cohort_v1.json',
    'DepthModelMax_Research/campaigns/v5_macos_20261216/manifests/cohort_v1_rowmap.json (head only)',
    'DepthModelMax_Research/.scratch/research_reset_s7/weights/moge-2-vitl-normal/model.pt (sha256 only)',
    'research_reset/RESEARCH_JOURNAL.md (lines 70-83, E020 protocol paragraph; grep hits on "E020" in lines 60, 70, 84 and EXPERIMENTAL_PROTOCOL.md lines 3, 57)',
    'research_reset/architecture_v1/s9/results/cohort.json (head only)',
    'research_reset/experiments/E012_screen_vitb/meta_scene5.json (head only)',
    'research_reset/manifests/real_samples_s3.json (head only)',
    'research_reset/DATASET_MANIFEST.json (head only)',
    'research_autonomy/experiments/X16_benchmark_cutouts/lens_eth3d.jsonl.gz (head only)',
    'research_autonomy/experiments/X16_benchmark_cutouts/lens_hammer.jsonl.gz (head only)',
    'research_autonomy/results/x22/records.jsonl.gz',
    'research_autonomy/results/x22/moge2_1.jsonl (head only)',
    'research_autonomy/results/x22/moge2_normal_1.jsonl',
    'iLab: directory listings of ~, /common/users/$USER/vo, vo/code/x16, vo/results, vo/results/x16 (no content read); first 5 lines of ~/ilab1 (a reviewer script, printed by a cat)',
    'Directory listings/find/grep -l outputs (file names only) of research_autonomy, research_reset, DepthModelMax_Research; grep -l output listed names of files in other replicators\' folders (G05, G06) - not opened',
]

NOTES = ('All rows recomputed from raw per-photo records: published runs (errors_44runs.npz) and the older uncut '
         'runs (research_reset E020_camera_consistency records, 191 photos x 4 models), matched by source file via '
         'cohort_v1.json. Place labels from the npz reproduce the Table 4 place counts on the full sets (NYUv2 157 '
         'blocks, KITTI 28, ETH3D 10, DIODE 20). Within the 191 photos: NYUv2 40 blocks (one photo each, so the '
         'photo-as-place rule of S5 makes no difference), KITTI 28 drives, ETH3D 10 scenes, DIODE 19 scans. '
         'E020 log_scale has the same sign convention as e (checked against the published e). L645.11 is a '
         'geometric reconstruction (no raw loader-geometry records exist).')

res = {'task': 'G09_s8_cuts__b', 'group': 'G09_s8_cuts', 'items': items, 'files_read': FILES,
       'ambiguities': ambig, 'notes': NOTES}
json.dump(res, open(f'{OUT}/recomputed.json', 'w'), indent=1, ensure_ascii=False)
print(len(items), 'items')
