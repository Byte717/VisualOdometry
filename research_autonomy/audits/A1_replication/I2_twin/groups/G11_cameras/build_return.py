import json, os
D=json.load(open('diode_aggregate_out.json')); H=json.load(open('hammer_eth3d_out.json')); RN=json.load(open('hammer_runs_fixed.json'))
def it(id, point, method, ambiguity='', status='computed', cannot_reason='', alternatives=None, note=''):
    d=dict(id=id, status=status, point=point, lo=None, hi=None, method=method, ambiguity=ambiguity, cannot_reason=cannot_reason,
           exact_interval=False, n_seeds=None, B=None, lo_sd=None, hi_sd=None)
    if alternatives: d['alternatives']=alternatives
    if note: d['note']=note
    return d
DIO=('DIODE photo check recomputed from the 771 MoGe-benchmark DIODE photos on iLab (/common/users/$USER/vo/data/moge_eval/DIODE/val, read-only, script via stdin) '
     'by X15 RULES.md Part A: pairs from names; grey SIFT (nfeatures 8000, OpenCV 5.1.0), forward ratio test .75 + mutual nearest neighbour, homography RANSAC 3 px / 10000 iters / conf .99999 / seed 20261224; '
     'usable = >=50 inliers, >=40% of matches, >=6 of 48 128-px cells of photo 1. Geometry fitted locally (scipy 1.17.1): best factor s in [0.4,2.5] per lens with names (signs/level chosen by RULES A4: turn sign -1, tilt sign +1, level code 10 for both lenses), '
     'free fit f (fx=fy, principal point 512,384) + rotation, soft_l1 scale 1 px, starts 700/900/1100/1300/1600 from the homography, lowest cost.')
fx=D['fx_free_median_side']; fy=D['fy_free_median_tilt']
mis=D['misfit_width_pct_free']
items=[]
items.append(it('L75.4', round(mis,3), DIO+' Value = 100*(median free-fit f over the 390 usable sideways pairs / 1321.38 - 1).',
   ambiguity='Which width estimate and which reference: primary free-fit median fx vs 1321.38 (focal of the MoGe copy). Paper S6 says 1.1 to 1.2% by two ways.',
   alternatives=[dict(label='median best s of L1321 over sideways pairs (fx = s*1321.38)', point=round(D['misfit_width_pct_s'],3)),
                 dict(label='free-fit fx vs 1321 (rounded reference)', point=round(D['misfit_width_pct_free_vs_1321'],3))]))
items.append(it('L351.2', round(fx,2), 'Repeat of L534.10 (own computation reused). '+DIO, ambiguity='See L534.10.',
   alternatives=[dict(label='median s_side(L1321)*1321.38', point=round(D['fx_s_side_x1321.38'],2))]))
items.append(it('L351.3', round(fy,2), 'Repeat of L534.11 (own computation reused).', ambiguity='See L534.11.',
   alternatives=[dict(label='median s_tilt(L1321)*1321.74', point=round(D['fy_s_tilt_x1321.74'],2))]))
items.append(it('L351.5', round(100*(1336-1321)/1321,3), 'Kind A: 100*(1336-1321)/1321 from the printed numbers.',
   alternatives=[dict(label='100*(1-1321/1336), shortfall relative to 1336', point=round(100*(1-1321/1336),3))]))
items.append(it('L512.2', round(mis,3), 'Same quantity as L75.4 (own computation reused).', ambiguity='As L75.4.',
   alternatives=[dict(label='s-based', point=round(D['misfit_width_pct_s'],3))]))
items.append(it('L532.w1', None, 'none', status='cannot', cannot_reason='A count of public checks known to the authors from their own literature search (issue 20 of the DIODE devkit, [40]); no stored raw record can produce it, and the audit has no internet.'))
items.append(it('L534.1', D['pairs'], 'Pairs formed from the 771 photo names (same scan; sideways: same tilt code, turn +20 mod 360: 425; tilt: same turn, tilt code +20: 250).'))
items.append(it('L534.3', D['usable'], DIO, ambiguity="'nearest neighbour both ways; ratio test 0.75' read as forward ratio test + mutual nearest neighbour; with the ratio test applied in both directions 606 pairs are usable. OpenCV version of the original run unknown; RANSAC is seeded but implementation-dependent.",
   alternatives=[dict(label='ratio test in both directions', point=D['usable_alt_ratio_both'])]))
items.append(it('L534.4', D['usable_scans'], 'Distinct scans among the usable pairs (of 20).'))
items.append(it('L534.5', D['usable_scenes'], 'Distinct scenes among the usable pairs (of 6).'))
items.append(it('L534.6', D['failed'], '675 pairs minus usable pairs.', alternatives=[dict(label='ratio test both ways', point=675-D['usable_alt_ratio_both'])]))
items.append(it('L534.10', round(fx,2), 'Median free-fit f over the 390 usable sideways pairs (RULES A5: fx from sideways pairs). '+DIO,
   ambiguity='Paper does not name the aggregate; RULES A5 names the median free-fit f of sideways pairs for fx. Alternative: median best s of L1321 on sideways pairs times 1321.38.',
   alternatives=[dict(label='median s_side(L1321)*1321.38', point=round(D['fx_s_side_x1321.38'],2))]))
items.append(it('L534.11', round(fy,2), 'Median free-fit f over the 217 usable tilt pairs (RULES A5: fy from tilt pairs).',
   ambiguity='As L534.10.', alternatives=[dict(label='median s_tilt(L1321)*1321.74', point=round(D['fy_s_tilt_x1321.74'],2))]))
items.append(it('L534.12', round(D['turn_median_all'],3), 'Median free-fit turn angle (degrees) over all 607 usable pairs.',
   ambiguity='Aggregate not stated: median over all usable pairs (primary); per kind and mean given as alternatives (mean is pulled by a few outlying fits).',
   alternatives=[dict(label='median, sideways pairs', point=round(D['turn_median_side'],3)), dict(label='median, tilt pairs', point=round(D['turn_median_tilt'],3)), dict(label='mean over all usable', point=round(D['turn_mean_all'],3))]))
items.append(it('L534.w1', D['failed_by_type'].get('indoors',0), 'Failed (not usable) pairs that come from indoor scans; failed pairs from outdoor scans: %d.'%D['failed_by_type'].get('outdoor',0)))
items.append(it('L534.w2', D['failed_under50'], "Failed pairs with fewer than 50 surviving (inlier) points ('too few matching points'), of 68. Reason sets: %s."%json.dumps(D['failed_reason_sets']),
   ambiguity="'too few matching points' read as the under-50-points criterion; a pair can fail several criteria. First-failing-reason count gives the same 64."))
items.append(it('L534.w3', D['L1321_s_within5'], 'Usable pairs whose best factor s for L1321 (1321.38 x 1321.74, names used) lies in [0.95, 1.05].',
   ambiguity="'best focal length' read as the per-pair best s (RULES mark 2); free-fit f within 5% of 1321.38 gives the same count.",
   alternatives=[dict(label='free-fit f within 5% of 1321.38', point=D['free_f_within5_of_1321.38'])]))
items.append(it('L534.w4', D['L887_s_within5'], 'Usable pairs whose best factor s for L887 (886.81 x 927.06) lies in [0.95, 1.05].',
   alternatives=[dict(label='free-fit f within 5% of 886.81', point=D['free_f_within5_of_886.81']), dict(label='free-fit f within 5% of 927.06', point=D['free_f_within5_of_927.06'])]))
for i in ['L538.1','L538.2','L538.3']:
    items.append(it(i, None, 'none', status='cannot', cannot_reason='Result of a synthetic simulation ("made-up rooms"); the paper gives no room geometry, field of view, wall-pair definition or depth model of the fit of [40], and no raw per-wall-pair record is stored outside code/ and *.out.txt (both forbidden). Any simulation by us would rest on invented inputs.'))
FA=RN['A_paper_reading_19_plus_four_models']; FB=RN['B_all_true_camera_runs']
M651=('True-camera runs as defined in sections 3.2 and S1: MoGe-2, the 18 with a _withK twin, and the four models had only with the true camera '
      '(metric3d_v2, da3_metric_withK, depthvlm_withK, metricanything_depthmap; two carry no suffix). HAMMER, 7 scenes equal (hammer_runs_fixed.py, reading A). ')
A651='Reading A (primary): one run per model for the four (%d runs). Reading B, all true-camera runs: n=%d, positive %d, min %.4f, median %.4f.'%(FA['n'],FB['n'],FB['n_positive'],FB['min'],FB['median'])
items.append(it('L651.1', FA['n'], M651+'Count of runs.', ambiguity=A651))
items.append(it('L651.3', FA['min'], M651+'Smallest mean signed e: %s; %d of %d positive.'%(FA['argmin'],FA['n_positive'],FA['n']), ambiguity=A651))
items.append(it('L651.4', FA['median'], M651+'Median over the runs.', ambiguity=A651))
items.append(it('L651.5', H['H_noepi_indices'][0], "0-based file position of the single pair recorded as 'no epipolar fit' in lens_hammer.jsonl.gz (the class added after the crash), i.e. pairs completed before it, assuming file order = processing order; SPEC_hammer.md's change note records the stop after 582 of 1,463 pairs.",
   ambiguity='Derived from file order of the rerun; the crash itself is documented only in the SPEC change note.'))
items.append(it('L651.6', H['E_usable'], "ETH3D pair records with usable=true in lens_eth3d.jsonl.gz (358 pairs; locked scenes absent). All %d have |ln s|<=.05."%H['E_within5_n']))
items.append(it('L651.7', len(H['E_scenes_usable']), 'Distinct ETH3D scenes among usable pairs (meadow has none; 10 scenes in the file).'))
items.append(it('L651.9', H['H_usable'], 'HAMMER pair records with usable=true in lens_hammer.jsonl.gz.'))
items.append(it('L651.10', H['H_pairs'], 'Number of HAMMER pair records in lens_hammer.jsonl.gz.'))
items.append(it('L651.11', len(H['H_scenes_usable']), "Distinct HAMMER scenes (prefix before '_traj') among usable pairs."))
items.append(it('L651.12', round(H['H_within5_pct'],2), 'Share (%%) of the %d usable HAMMER pairs with |ln s| <= .05 (SPEC definition): %d pairs.'%(H['H_usable'],H['H_within5_n']),
   alternatives=[dict(label='|s-1|<=.05', point=round(100*H['H_within5_s_n']/H['H_usable'],2))]))
amb14="'lies within 2%' read with the SPEC's |ln s| convention (primary); |exp(median)-1| gives 2.02. Medians are np.median; lower/upper middle give the same."
items.append(it('L651.14', round(H['H_max_abs_median_ln_pct'],3), 'Max over the 7 HAMMER scenes of |median ln s over usable pairs| x 100 (scene medians: '+json.dumps({k:v['median'] for k,v in H['H_per_scene'].items()})+').', ambiguity=amb14,
   alternatives=[dict(label='|exp(median ln s)-1| x 100', point=round(H['H_max_abs_median_s_pct'],3))]))
items.append(it('L651.16', round(H['H_max_abs_median_ln_pct'],3), 'Repeat of L651.14 (own computation reused).', ambiguity=amb14,
   alternatives=[dict(label='|exp(median ln s)-1| x 100', point=round(H['H_max_abs_median_s_pct'],3))]))
items.append(it('L651.w1', len(RN['four_models']), M651+'Count of models had only with the true camera.', ambiguity=A651))
items.append(it('L651.w2', H['H_noepi_count'], "Count of 'no epipolar fit' records in lens_hammer.jsonl.gz (the one case that had crashed the first run), consistent with the SPEC_hammer.md change note ('one' fault, class added, rerun from the first pair).",
   ambiguity='A count of program errors is a procedural record; the data show only one pair of the crashing class. Other repaired faults, if any, would not be visible in the data.'))
ids=json.load(open(os.environ['TWIN_ROOT']+'/research_autonomy/audits/A1_replication/recompute/TASKS.json'))['G11_cameras']
assert sorted(ids)==sorted(i['id'] for i in items), set(ids)^set(i['id'] for i in items)
order={k:n for n,k in enumerate(ids)}; items.sort(key=lambda x: order[x['id']])
amb=[
 'DIODE: the only per-pair file in the checkout (X15 lens_result.json) also holds aggregates, so it was not used; the check was recomputed from the photos on iLab with OpenCV 5.1.0 (original program version unknown). All DIODE values are an independent re-implementation of X15 RULES.md Part A.',
 "DIODE matching: 'nearest neighbour both ways; ratio test 0.75' read as forward ratio + mutual NN (607 usable); ratio both ways gives 606.",
 'DIODE fx/fy (L534.10/.11, L351.2/.3): paper names no aggregate; primary = median free-fit f of sideways (fx) / tilt (fy) pairs per RULES A5; alternative = median best s of L1321 times the stated focal (1336.74 / 1321.09).',
 'DIODE width misfit (L75.4, L512.2): reference 1321.38 (primary) vs 1321; free-fit vs s-based gives 1.13 / 1.16%.',
 'DIODE turn (L534.12): aggregate not stated; median over all usable pairs (primary).',
 "L534.w2: 'too few matching points' read as fewer than 50 inlier points.",
 'L534.w3/.w4: best focal length read as per-pair best s (names used); free-fit reading gives the same counts.',
 'HAMMER mean signed error (L651.3/.4): places equal (primary) vs photos equal (.1034 / .2559).',
 "L651.14/.16: 'within 2%' read as |ln s| <= .02 (SPEC convention); |s-1| gives 2.02%.",
 'L651.5/.w2: procedural counts; derived from the per-pair file (position/count of the single no-epipolar-fit record) and the SPEC_hammer.md change note.',
]
files=[
 'research_autonomy/audits/A1_replication/recompute/TASKS.json',
 'research_autonomy/audits/A1_replication/LIST.json (all G11 rows printed; header keys)',
 'research_autonomy/audits/A1_replication/LIST.md (lines 1-35: Tolerances, Blindness; heading list)',
 'research_autonomy/reports/PAPER_DRAFT.md (lines 60-130, 345-355, 508-545, 640-660; grep hits on lines 16, 38, 93, 229-240, 285, 291-296, 351, 514, 520, 536, 552-580 headings)',
 'research_autonomy/experiments/X15_benchmark_check/ (directory listing only)',
 'research_autonomy/experiments/X15_benchmark_check/pairs.csv (opened per hint; it is the Part B model-pair table, not image pairs; not used)',
 'research_autonomy/experiments/X15_benchmark_check/PLAN.md',
 'research_autonomy/experiments/X15_benchmark_check/RULES.md',
 'research_autonomy/experiments/X15_benchmark_check/lens_result.json (STRUCTURE ONLY: key names and types printed, no values; found to hold aggregates, so not used)',
 'research_autonomy/experiments/X16_benchmark_cutouts/ (directory listing only)',
 'research_autonomy/experiments/X16_benchmark_cutouts/SPEC_hammer.md',
 'research_autonomy/experiments/X16_benchmark_cutouts/lens_hammer.jsonl.gz',
 'research_autonomy/experiments/X16_benchmark_cutouts/lens_eth3d.jsonl.gz',
 'research_autonomy/results/dimed_errors/README.md',
 'research_autonomy/results/dimed_errors/errors_44runs.npz',
 'iLab (read-only): /common/users/$USER/vo/data/moge_eval/DIODE/val/**/image.jpg (771 photos, read by a stdin script; nothing written on iLab), the DIODE directory listing, one meta.json (indoors/scene_00020/scan_00187/00020_00187_indoors_290_020)',
 'iLab directory listings (names only, no contents): ~, /common/users/$USER, lens_check, lens_check2, vo, vo/data, vo/data/moge_eval and its first level (this listing showed ETH3D folder names including the three locked scenes; none was opened), /common/users/$USER/vo/env/bin',
 'Local memory notes: ~/.claude/projects/.../memory/ilab-access.md, python-env-this-mac.md (how to use iLab and which Python env)',
]
notes=('35 rows: 31 computed, 4 cannot (L532.w1 literature claim; L538.1-3 synthetic simulation). No row of this group has an interval, so no bootstrap was run. '
 'Place labels: npz gives HAMMER 7, ETH3D 10, DIODE 20 places, as in Table 4. DIODE was recomputed from photos (iLab, OpenCV 5.1.0) because the checkout\'s per-pair DIODE file also holds aggregates; '
 'the iLab login lapsed once mid-run (4 scans fetched after it came back; no partial result used). Sign/level choice by RULES A4 came out turn sign -1, tilt sign +1, level code 10 for both lenses. '
 'Free-fit turn has a few outlying fits (mean 23.5 deg vs median 20.006). Outputs: recompute/G11_cameras/ (scripts, match/ per-scan inlier points 9.7 MB, diode_pairs_fitted.json per pair, *_out.json).')
ret=dict(group='G11_cameras', task='A1 blind replication, G11_cameras (S6 camera of DIODE; S8 camera of HAMMER)', items=items, files_read=files, ambiguities=amb, notes=notes)
json.dump(ret, open('recomputed.json','w'), indent=1, ensure_ascii=False)
for i in items: print(i['id'], i['status'], i['point'])
