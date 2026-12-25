"""Assemble recomputed.json for group N4_S6_S7 from s6_out.json, s7_out.json and gains_out.json."""
import json
import os


def main(argc: int, *argv: str) -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    s6 = json.load(open(os.path.join(here, 's6_out.json')))
    s7 = json.load(open(os.path.join(here, 's7_out.json')))
    g = json.load(open(os.path.join(here, 'gains_out.json')))
    items = []

    def add(id, point, method, ambiguity='', status='computed', cannot_reason='', **kw):
        d = dict(id=id, status=status, point=point, method=method, ambiguity=ambiguity, cannot_reason=cannot_reason)
        d.update(kw)
        items.append(d)

    def iv(r, **kw):
        return dict(lo=r['lo'], hi=r['hi'], lo_sd=r['lo_sd'], hi_sd=r['hi_sd'], n_seeds=r['n_seeds'], B=r['B'],
                    exact_interval=False, **kw)

    X15 = 'experiments/X15_benchmark_check/lens_result.json, key "rows" only (per-pair); usable = n>=50, n/matches>=.4, cells>=6 (X15 RULES A3)'
    add('M560.w1', s6['x15_L887_s_within5'],
        f'{X15}: {s6["x15_usable"]} usable of {s6["x15_pairs"]} decisive pairs (side+tilt), {s6["x15_scenes"]} scenes. Count of usable pairs whose best scale s for the camera-file lens (L887: 886.81/927.06) lies in [.95, 1.05]. (Same count for L1321: {s6["x15_L1321_s_within5"]}.)',
        'Best focal length read as the per-pair best scale of the file lens; the free fit (one f, no names) gives the same count.',
        alternatives=[dict(label='free-fit f within 5% of 886.81 (side) / 927.06 (tilt)', point=s6['x15_free_within5_of_file']),
                      dict(label='free-fit f within 5% of either file value', point=s6['x15_free_within5_of_file_either_axis'])])
    add('M562.2', 1321.38,
        'Read on iLab (read-only) from all 771 meta.json camera files of the MoGe benchmark copy of DIODE: normalised intrinsics x 1024 / x 768 give fx 1321.3827 px, fy 1321.7367 px in every file (ilab_meta_focal.txt); same values in cohort_v1.json K_pixels.',
        'Printed 1,321 may stand for fx (1321.38) or fy (1321.74); point = fx.',
        alternatives=[dict(label='fy', point=1321.74)])
    fx_copy = s6['x15_free_side_median']; fx_mak = s6['makers_free_f']['pooled']['side'][0]; fx_s = s6['x15_L1321_s_side_median_x_fx']
    pc = lambda f: 100 * (1 - 1321.38 / f)
    add('M562.w2', 2,
        f'Ways in S6 that measure the width focal length on the photos: (1) X15 free fit on the MoGe copy, sideways median {fx_copy:.2f} px -> 1321.38 is {pc(fx_copy):.2f}% short; (2) X31b free fit on the makers\' own photos, sideways median {fx_mak:.2f} -> {pc(fx_mak):.2f}% short. Both lie in 1.1-1.2%. Count = 2.',
        'What counts as a "way of measuring" is not stated. A third candidate, X15 best scale of the stored lens (median s x 1321.38 = %.2f px, %.2f%% short), also lies in 1.1-1.2%%; counting it gives 3.' % (fx_s, pc(fx_s)),
        alternatives=[dict(label='also count X15 best-scale measurement', point=3)])
    add('M562.w4', 4, 'Arithmetic: average of five models minus MoGe-2 = 5 - 1.')
    mi = s6['gamma']['makers_indoor']
    add('M564.3', mi['median'],
        f'X31b out_b/indoor_pairs.csv: median of per-pair gamma over the {mi["n"]} pairs kept (why empty) in 3 indoor scenes; interval: whole scenes redrawn with all their pairs (stratification trivial, one set), percentile 2.5/97.5, 10 seeds x B=1000, mean over seeds.',
        'The paper does not say what is redrawn; X31 RULES (pre-run) says scenes (6, here 3). With 3 scenes the bootstrap distribution is discrete (sd over seeds ~0). Exact enumeration of all 27 scene draws given as alternatives.',
        lo=mi['boot'][0], hi=mi['boot'][2], lo_sd=mi['boot'][1], hi_sd=mi['boot'][3], n_seeds=10, B=1000, exact_interval=False,
        alternatives=[dict(label=f'exact all scene draws, numpy {k}', lo=v[0], hi=v[1], point=mi['median']) for k, v in mi['exact'].items()])
    ca = s6['gamma']['copy_loader_all']; cr = s6['gamma']['copy_raw_all']; ci = s6['gamma']['copy_loader_indoor']
    add('M564.4', ca['median'],
        f'X31 out/pairs.csv: median of per-pair gamma of the loader reader (the scored truth, X31 verdict reader) over the {ca["n"]} pairs kept, all 6 scenes; interval by redrawing whole scenes with their pairs, 10 seeds x B=1000.',
        'Copy value read as all scenes (the paper gives "(indoor)" only for the makers\' files) and the loader reader; stored gamma has 5 decimals, so the median .00075 sits on a rounding edge of the 4th decimal. Raw reader and indoor-only given as alternatives.',
        lo=ca['boot'][0], hi=ca['boot'][2], lo_sd=ca['boot'][1], hi_sd=ca['boot'][3], n_seeds=10, B=1000, exact_interval=False,
        alternatives=[dict(label='raw reader, all scenes', point=cr['median'], lo=cr['boot'][0], hi=cr['boot'][2]),
                      dict(label='loader reader, indoor scenes only', point=ci['median'], lo=ci['boot'][0], hi=ci['boot'][2]),
                      dict(label='exact all 6^6 scene draws (all percentile methods equal)', point=ca['median'], lo=ca['exact']['linear'][0], hi=ca['exact']['linear'][1])])
    mf = s6['makers_free_f']
    add('M564.5', mf['pooled']['side'][0],
        f'X31b per-pair free fit (f, no names) on the makers\' PNG photos, X15-usable pairs: median f of sideways pairs, indoor+outdoor pooled (n={mf["pooled"]["side"][1]}).',
        'Indoor/outdoor/pooled not specified for the focal lengths; all round to the same value.',
        alternatives=[dict(label='indoor only', point=mf['indoor']['side'][0]), dict(label='outdoor only', point=mf['outdoor']['side'][0])])
    lo_t = min(mf['indoor']['tilt'][0], mf['outdoor']['tilt'][0]); hi_t = max(mf['indoor']['tilt'][0], mf['outdoor']['tilt'][0])
    amb_t = 'Range "1,320 to 1,321" read as the tilt-pair medians of the makers\' indoor and outdoor files (indoor %.2f, outdoor %.2f); pooled %.2f.' % (mf['indoor']['tilt'][0], mf['outdoor']['tilt'][0], mf['pooled']['tilt'][0])
    add('M564.6', lo_t, 'X31b free fit on makers\' photos: median f of tilt pairs, smaller of the indoor and outdoor medians.', amb_t,
        alternatives=[dict(label='pooled indoor+outdoor', point=mf['pooled']['tilt'][0])])
    add('M564.7', hi_t, 'X31b free fit on makers\' photos: median f of tilt pairs, larger of the indoor and outdoor medians.', amb_t,
        alternatives=[dict(label='pooled indoor+outdoor', point=mf['pooled']['tilt'][0])])
    li, lo_ = s6['left_out_indoor'], s6['left_out_outdoor']
    lm = 'X31b out_b/*_vs_moge.csv per photo: 100 x only_npy / (common + only_npy) = share of the makers\' valid pixels not valid in the MoGe copy (only_png is 0 in every photo).'
    add('M564.8', li['median'], lm + f' Median over {li["n"]} indoor photos.', 'Denominator = valid pixels of the makers\' file (inferred).')
    add('M564.9', lo_['median'], lm + f' Median over {lo_["n"]} outdoor photos.', 'Denominator = valid pixels of the makers\' file (inferred).')
    add('M564.10', lo_['min'], lm + ' Minimum over outdoor photos.', '"2 to 94%" read as the range over outdoor photos.')
    add('M564.11', lo_['max'], lm + ' Maximum over outdoor photos.', '"2 to 94%" read as the range over outdoor photos.')
    add('M566.1', None, 'not computed', status='cannot',
        cannot_reason='UniK3D camera score rho_A needs (a) its exact definition, which is in UniK3D\'s released scoring code (only reachable as third-party .py files inside the repository/archives, which the blindness rules forbid; no internet), and (b) the makers\' per-pixel depth masks of the 325 indoor photos (X31b extracted val.tar.gz to ilab3 scratch and deleted it; not in the checkout). No per-photo camera-score record exists among the allowed raw files (X31/X31b outputs hold gamma, focal fits and pixel counts only).')
    add('M566.2', li['n'], 'Rows (photos) of X31b out_b/indoor_vs_moge.csv = indoor validation photos compared; cohort_v1.json also lists archive_rows_total 325 for diode_indoor.')
    n191 = g['n191']
    add('M568.1', n191['total'], f'Photos with older uncut runs: research_reset/experiments/E020_camera_consistency/records_*.jsonl hold {n191["e020_records"]} photos per model (MoGe-2 ViT-L, MetricAnything, FoundationGeo, UniDepthV2; no UniK3D), matched to cohort_v1.json: {n191["by_set"]}; all {n191["total"]} found among the published per-photo errors.')
    w7 = g['S7_whole_seven']['FG_over_mogec']; w6 = g['S7_whole_six']['FG_over_mogec']
    wm = ('Whole photos: results/x22/records.jsonl.gz, frame W, cam U, models moge2 and foundationgeo (six sets); DIODE from errors_44runs.npz published runs moge2, foundationgeo. |e| averaged photos->places->sets; MoGe-2 plus .0407 = |e+.0407|; gain = 100(1-M_FG/M_ref). Places: NYUv2 number//8 (157), KITTI drive (28), ETH3D scene (10), iBims-1 photo (100), DDAD frame//80 (50), HAMMER scene (7), DIODE scan (20).')
    add('M568.2', w7['point'], wm + ' Seven sets.', 'Point value only (the row is a point).',
        note=f'interval for reference: [{w7["lo"]:.2f}, {w7["hi"]:.2f}] (10 seeds x B=1000)')
    add('M568.3', w6['point'], wm + ' Six sets (without DIODE).', '', note=f'interval for reference: [{w6["lo"]:.2f}, {w6["hi"]:.2f}]')
    add('M568.w2', 6, 'Arithmetic: 7 benchmarks - DIODE = 6.')
    add('M570.1', n191['total'], 'Same count as M568.1 (E020 records x cohort_v1.json): 40 NYUv2 + 40 KITTI + 31 ETH3D + 80 DIODE.')
    t = g['t191']
    cm = ('191 photos (cohort_v1.json x E020 records); cut = published per-photo errors in errors_44runs.npz (MoGe-2 = moge2_vitl_normal, the MoGe-2 with normals that Table S6 uses; metricanything_pointmap; foundationgeo; unidepth_v2); unknown camera; without DIODE = 111 photos of NYUv2 (places number//8, 40), KITTI (drives, 28), ETH3D (scenes, 10). |e| photos->places->sets equal; MoGe-2 plus .0407 = |e+.0407|. Interval: places redrawn within each set, same draws for both sides, percentile, 10 seeds x B=1000.')
    cw = t['cut_without_DIODE']; uw = t['uncut_without_DIODE']
    nn = 'MoGe-2 version: the normals MoGe-2 (Table S6 note); with the plain moge2 run the value is %s.'
    add('M570.2', cw['const_over_moge']['point'], cm + ' MoGe-2+.0407 over MoGe-2.', nn % ('%.2f [%.2f, %.2f]' % (cw['const_over_moge_nonormal']['point'], cw['const_over_moge_nonormal']['lo'], cw['const_over_moge_nonormal']['hi'])),
        **iv(cw['const_over_moge']), alternatives=[dict(label='plain moge2 run', point=cw['const_over_moge_nonormal']['point'], lo=cw['const_over_moge_nonormal']['lo'], hi=cw['const_over_moge_nonormal']['hi'])])
    add('M570.3', cw['FG_over_mogec']['point'], cm + ' FoundationGeo-1.1 over MoGe-2+.0407.', nn % ('%.2f' % cw['FG_over_mogec_nonormal']['point']),
        **iv(cw['FG_over_mogec']), alternatives=[dict(label='plain moge2 run', point=cw['FG_over_mogec_nonormal']['point'], lo=cw['FG_over_mogec_nonormal']['lo'], hi=cw['FG_over_mogec_nonormal']['hi'])])
    add('M570.4', cw['MA_over_mogec']['point'], cm + ' MetricAnything over MoGe-2+.0407.', nn % ('%.2f' % cw['MA_over_mogec_nonormal']['point']),
        **iv(cw['MA_over_mogec']), alternatives=[dict(label='plain moge2 run', point=cw['MA_over_mogec_nonormal']['point'], lo=cw['MA_over_mogec_nonormal']['lo'], hi=cw['MA_over_mogec_nonormal']['hi'])])
    m6 = g['M570_6']
    add('M570.6', m6['lo_above0'],
        f'Same comparison as M570.4; 101 independent runs (seeds 5000-5100) of B=10,000 place redraws each (the paper\'s usual count); number of runs whose 2.5% end is above 0. Mean lower end over the 101 runs {m6["lo_mean"]:.3f} (sd {m6["lo_sd"]:.3f}).',
        'The count depends strongly on B, which the sentence does not state for these runs; with B=1,000 per run the count is %d of 101.' % g['M570_6_B1000'],
        alternatives=[dict(label='B=1000 per run', point=g['M570_6_B1000'])])
    um = ('191 photos, uncut = older runs research_reset/experiments/E020_camera_consistency, full_U.log_scale (ln of ratio of medians, own masks, shorter side 384), models moge2_vitl, metricanything, foundationgeo, unidepthv2; without DIODE = 111 photos, places as in M570.2. Average = mean of signed errors. 10 seeds x B=1000.')
    add('M570.8', uw['avg3_over_MA']['point'], um + ' Average of MetricAnything, FoundationGeo-1.1, UniDepthV2-L over MetricAnything.',
        'The three models are those named in S8 ("The average of MetricAnything, FoundationGeo-1.1 and UniDepthV2-L").', **iv(uw['avg3_over_MA']))
    add('M570.9', uw['FG_over_mogec']['point'], um + ' FoundationGeo-1.1 over MoGe-2+.0407.', 'MoGe-2 of the older runs is moge2_vitl (only MoGe-2 ViT-L run stored).', **iv(uw['FG_over_mogec']))
    ch = g['verdict_changes_U']; sn = g['sign_change_shown_in_neither_U']
    vlist = 'Verdicts counted (camera unknown, cut and uncut): the four Table S6 rows over MoGe-2 (constant, MetricAnything, FoundationGeo-1.1, UniDepthV2-L) and the four gains below the table (the three models over MoGe-2+constant, the average of three over MetricAnything) = 16; verdict = ahead/behind/not shown from the mean interval ends of 10 seeds x B=1000, with DIODE (191 photos) vs without (111).'
    add('M570.w1', len(ch), vlist + ' Changes: ' + '; '.join(f'{a} {b}: {c} -> {d} ({e} -> {f})' for a, b, c, d, e, f in ch) + '. True-camera verdicts in and below Table S6 change 0 times.',
        'Which statements count as "verdicts in and below Table S6" is read from the text; the paragraph restricts to camera unknown.')
    add('M570.w3', len(sn), vlist + ' Gains not shown with or without DIODE whose point value changes sign: ' + '; '.join(f'{a} {b} ({c} -> {d})' for a, b, c, d in sn) + '. True camera: %d.' % len(g['sign_change_shown_in_neither_K']), 'Same list of 16 unknown-camera gains.')
    pr = s7['pilot_rellis']
    add('M576.w1', pr['found'], f'experiments/X14_old_truth/pilot.json: RELLIS-3D answers of the maker with a planted fault: {pr["planted"]}, result "found": {pr["found"]} (unplanted {pr["unplanted"]}, called wrong {pr["unplanted_wrong"]}).')
    W = s7['widths']
    add('M580.2', W['NYUv2'], f'X14 units.json "width" (photo width as used in the drawings): NYUv2 {W["NYUv2"]}, iBims-1 {W["iBims-1"]}.')
    add('M580.3', W['KITTI'], 'X14 units.json width, KITTI.')
    others = {s: w for s, w in W.items() if s not in ('NYUv2', 'iBims-1', 'KITTI')}
    add('M580.4', min(others.values()), f'X14 units.json widths of the other seven sets: {others}; minimum.')
    add('M580.5', max(others.values()), f'X14 units.json widths of the other seven sets; maximum.')
    us = s7['unit_shift']
    um7 = 'X14 units.json "unit"."shift" (planted size 1 for faults where near things move more; record of the sizing procedure, size.json -> units.json).'
    am7 = 'Read from the procedure\'s record; I could not re-derive it from size.json with the stated log-log rule without the program (size.py not read).'
    add('M580.7', us['KITTI'], um7 + ' KITTI.', am7)
    add('M580.8', us['DDAD'], um7 + ' DDAD.', am7)
    add('M580.9', us['RELLIS-3D'], um7 + ' RELLIS-3D.', am7)
    dg = g['dagger']
    dsets = {s: e for s, e in dg.items() if e['dagger']}
    shares = {s: (e.get('share_exact', e['share_boot_mean'])) for s, e in dsets.items()}
    dm = ('Table 4 lines (MoGe line = MoGe-2 + MetricAnything, Uni line = UniDepthV2-L + UniK3D-L, published cut runs; FIORD from R2 gate1_records/fiord.jsonl.gz, U arms); place errors = mean of members\' place means; centred by set averages. Truth scatter that alone gives c_place: t^2 = mean(a\'b\') (section 3.4: V - mean(D^2)/2); largest possible = steadier line, min(mean a\'^2, mean b\'^2). Dagger where t^2 > bound: %s (others not). Share of place redraws with t^2 <= bound (centring redone in each draw): %s; iBims-1 and KITTI 10 seeds x B=1000 (sd over seeds %.2f, %.2f), FIORD exact over all 256 draws.' % (sorted(dsets), {k: round(v, 2) for k, v in shares.items()}, dg['iBims-1']['share_boot_sd'], dg['KITTI']['share_boot_sd']))
    damb = 'Redraws with non-positive covariance counted as "a wrong truth could give all of it" (nothing left to explain). Counting only redraws with positive covariance: iBims-1 %.2f, KITTI %.2f, FIORD %.2f.' % (dg['iBims-1']['share_boot_pos_only_mean'], dg['KITTI']['share_boot_pos_only_mean'], dg['FIORD']['share_exact_pos_only'])
    add('M580.19', min(shares.values()), dm + ' Lowest of the three.', damb,
        alternatives=[dict(label='positive covariance only, lowest', point=min(dg['iBims-1']['share_boot_pos_only_mean'], dg['KITTI']['share_boot_pos_only_mean'], dg['FIORD']['share_exact_pos_only']))])
    add('M580.20', max(shares.values()), dm + ' Highest of the three.', damb,
        alternatives=[dict(label='positive covariance only, highest', point=max(dg['iBims-1']['share_boot_pos_only_mean'], dg['KITTI']['share_boot_pos_only_mean'], dg['FIORD']['share_exact_pos_only']))])
    add('M580.w1', s7['n_sets'], 'Distinct sets in X14 result/key.json other than the made-up pictures.')
    sets = s7['sets']
    rule = ('Rule written from S7 "What the words mean" and SPEC.md section 5-6 (count.py not read): per reader proof = at most 2 of 8 exact made-up pictures wrong and >= 2 of the set\'s 4 planted faults found (wrong, side within 45 deg; key direction 90 = down, 270 = up in image coordinates); fits = proof by both, >= 3 of 4 size-1 readings and >= 5 of 8 found, no unplanted photo wrong by both, >= 60% right/right or right/cannot say, and the program\'s common up-down move (result/shift.json) below half of size 1; does not fit = proof by both and >= 2 unplanted photos wrong by both to the same side; else cannot be judged. Answers a1-a5 (reader 1), b1-b5 (reader 2) joined to key.json by r1/r2.')
    oc = s7['outcomes']
    add('M596.w1', s7['cannot_be_judged'], rule + ' Outcomes: ' + ', '.join(f'{k} {v}' for k, v in oc.items()) + '. Table S4 counts are reproduced by the same join.',
        'Direction convention of key.json inferred as image coordinates (y down); the other convention would make nearly all planted faults missed.')
    rb = sets['RELLIS-3D']['both_wrong']
    conv = 'Photo pixels = mean of the two readers\' sizes (% of the enlarged box) x units.json limit.px/3 (READER.txt: 3% of a box = the limit), RELLIS-3D 1.133 px per %.'
    desc = '; '.join(f"{b['id']}: {b['s1']}/{b['s2']}, {b['px_mean']:.1f} px" for b in rb)
    nleft = sum(1 for b in rb if b['s1'] in ('left', 'up-left') and b['s2'] in ('left', 'up-left'))
    ndown = sum(1 for b in rb if b['s1'] == 'down' and b['s2'] == 'down')
    add('M596.w2', nleft, f'RELLIS-3D unplanted photos called wrong by both readers ({len(rb)} of {sets["RELLIS-3D"]["photos"]}): {desc}. Count with both sides left or up-left. ' + conv)
    add('M596.w3', ndown, f'Same 3 RELLIS-3D photos; count with both sides down ({desc}).')
    fb = sets['FIORD']['both_wrong']
    add('M596.w5', len(fb), 'FIORD unplanted photos called wrong by both readers: ' + '; '.join(f"{b['id']}: {b['s1']}/{b['s2']}, {b['px_mean']:.1f} px" for b in fb) + '. ' + conv.replace('RELLIS-3D 1.133', 'FIORD 1.133'))
    add('M596.w6', sets['FIORD']['photos'], 'FIORD entries of key.json with role "real" (no planted fault).')
    add('M598.w1', 0, f'Planted fault kinds in key.json: {s7["fault_kinds"]} (turn = all points alike, shift = near more; directions up/down only); none imitates a wrong distance or a camera off along the view.')
    add('M602.12', 0.5 * s7['unit_turn']['NYUv2'],
        'Half of size 1 for NYUv2: size 1 = 1.5% of the 640-px width = 9.6 px (units.json unit.turn), threshold = 9.6/2 = 4.8 px.',
        'The paper does not define the 4.8; method detail from SPEC.md section 6 ("at half of size 1 or more, fits becomes cannot be judged"). Program\'s common move for NYUv2 in result/shift.json: %s px.' % sets['NYUv2']['prog_common'])
    add('M604.w1', None, 'not computed', status='cannot',
        cannot_reason='Which agents slipped is not in the allowed raw records: the answer files (answers/*.csv) carry no notes on lost memory; the slips are recorded only in result/words*.json / RESULT.md / DECISIONS.md (forbidden) and no agent work files are on iLab (old_truth_run holds drawings, key, shift only).')
    st = s7['slip_test']
    add('M604.w2', st['min_unchanged_over_second_slip'],
        f'Recode the RELLIS-3D photo with the 19-px-down answers ({st["rellis19"]["id"]}; either reader\'s answer) as "cannot say", plus every possible single second answer of either reader (2 x 260 cases); recount with the rule of M596.w1. Minimum number of sets whose outcome is unchanged = {st["min_unchanged_over_second_slip"]} (cases that change any outcome: {st["n_changing_second_slips"]}); RELLIS-3D then has {st["only_rellis"][0]["rellis_ww"]} photos wrong by both.',
        'The second slip ("guessed where a photo came from") is not identifiable from allowed files, so all possible second slips were tried; the identity of the first slip is taken from S7 ("the photo with 19 pixels, the one with the slip").')
    add('M604.w3', None, 'not computed', status='cannot',
        cannot_reason='No allowed raw record says which drawings agents brightened: answers/*.csv have no such notes and no agent work files are stored locally or on iLab; the count is only in forbidden summaries/decision files.')

    amb = [f"{it['id']}: {it['ambiguity']}" for it in items if it.get('ambiguity')]
    files = [
        'research_autonomy/audits/A1_replication/D11_new/recompute/TASKS.json',
        'research_autonomy/audits/A1_replication/D11_new/LIST_D11NEW.json',
        'research_autonomy/audits/A1_replication/D11_new/PAPER_d11b.md (lines 67-134, 214-270, 510-620, 606-690 incl. S8)',
        'research_autonomy/audits/A1_replication/LIST.md (lines 1-35: kinds, tolerances, blindness)',
        'research_autonomy/experiments/X15_benchmark_check/pairs.csv (head only; not used)',
        'research_autonomy/experiments/X15_benchmark_check/FROZEN.txt',
        'research_autonomy/experiments/X15_benchmark_check/PLAN.md',
        'research_autonomy/experiments/X15_benchmark_check/RULES.md',
        'research_autonomy/experiments/X15_benchmark_check/lens_result.json (key names of "judge" seen, values not read; "rows" per-pair used)',
        'research_autonomy/experiments/X31_diode_axis_ray/RULES.md',
        'research_autonomy/experiments/X31_diode_axis_ray/AMENDMENT_X31b.md',
        'research_autonomy/experiments/X31_diode_axis_ray/SCRUB_NOTE.md',
        'research_autonomy/experiments/X31_diode_axis_ray/out_b/run.log, out_b/made.log',
        'research_autonomy/experiments/X31_diode_axis_ray/out/pairs.csv',
        'research_autonomy/experiments/X31_diode_axis_ray/out_b/indoor_pairs.csv',
        'research_autonomy/experiments/X31_diode_axis_ray/out_b/outdoor_pairs.csv',
        'research_autonomy/experiments/X31_diode_axis_ray/out_b/indoor_vs_moge.csv',
        'research_autonomy/experiments/X31_diode_axis_ray/out_b/outdoor_vs_moge.csv',
        'research_autonomy/experiments/X14_old_truth/SPEC.md',
        'research_autonomy/experiments/X14_old_truth/READER.txt',
        'research_autonomy/experiments/X14_old_truth/pilot.json',
        'research_autonomy/experiments/X14_old_truth/result/key.json',
        'research_autonomy/experiments/X14_old_truth/result/shift.json',
        'research_autonomy/experiments/X14_old_truth/answers/a1-a5.csv, b1-b5.csv',
        'research_autonomy/experiments/X14_old_truth/units.json',
        'research_autonomy/experiments/X14_old_truth/size.json',
        'research_autonomy/experiments/X14_old_truth/inside.json',
        'research_autonomy/experiments/X14_old_truth/along.json',
        'research_autonomy/results/dimed_errors/README.md',
        'research_autonomy/results/dimed_errors/errors_44runs.npz',
        'research_autonomy/results/x22/records.jsonl.gz, SHA256.txt, log.txt (head)',
        'research_autonomy/experiments/R2/gate1_records/fiord.jsonl.gz, zedd.jsonl.gz, rellis.jsonl.gz (structure checked: per-photo, per-arm records, no aggregates)',
        'research_reset/experiments/E020_camera_consistency/records_{moge2_vitl,metricanything,foundationgeo,unidepthv2}.jsonl, model_{moge2_vitl,unidepthv2,foundationgeo,metricanything}.json',
        'research_reset/experiments/H001_historical_crossmodel/crossmodel_results.json (structure only; aggregates, not used)',
        'DepthModelMax_Research/campaigns/v5_macos_20261216/manifests/cohort_v1.json',
        'DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/D001_main/per_image.csv, records.jsonl, models.json (heads; not used)',
        'DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/VOD-E003_teacher_baselines/L3600_dev/per_image.csv, command.txt (heads; not used)',
        'DepthModelMax_Research/v6_v7_research_text/.../V601_gateA/per_image.csv, V6S2-09_fullmap_*/fullmap_per_view.csv (heads/counts; not used)',
        'research_autonomy/results/r4_C1/dimed_ensemble.tgz, local_archive/cited_scratch_2026-12-24.tar.gz (file listings only)',
        'iLab (read-only listings): /common/users/$USER/{vo/results, vo/data/moge_eval/DIODE, A1_twin_bundle (names only), vo/old_truth, vo/old_truth_run}; vo/results/r3/sweep/metricanything_pointmap.jsonl and r4/lens/moge2.jsonl (heads; not used); all 771 DIODE meta.json files (focal lengths)',
    ]
    ret = dict(group='N4_S6_S7', task='N4_S6_S7: S6 the camera of DIODE and S7 the measured depth on the photos (draft 11)',
               items=items, files_read=files, ambiguities=amb,
               notes=('Scripts: s6_diode.py, s7_count.py, gains.py, build_return.py; outputs s6_out.json, s7_out.json, gains_out.json. '
                      'Place-label check (Table 4): stored npz labels give NYUv2 654 and DDAD 1000 places (one per photo), not 157 and 50; '
                      'the paper\'s rules (photo number//8, frame number//80) give 157 and 50, used here; KITTI 28, ETH3D 10, iBims-1 100, HAMMER 7, DIODE 20, '
                      'FIORD 4, ZEDD 46, RELLIS-3D 20 match. x22 whole-photo records store 157/50 already. '
                      'Point values of Table 4 truth scatter (not my rows) come out .129/.034/.149/.076/.286/.053/.047/.041/.039/.046, a check of the reading. '
                      '3 rows cannot (M566.1, M604.w1, M604.w3).'))
    json.dump(ret, open(os.path.join(here, 'recomputed.json'), 'w'), indent=1)
    print(len(items), 'items;', sum(i['status'] == 'cannot' for i in items), 'cannot')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
