"""Assemble recomputed.json for group G06_sec51_table1__b from rows.json and tumref_map.json."""
import json
import os

HERE = os.environ['A1_WORK']


def r4(x, nd=5):
    return None if x is None else round(float(x), nd)


def main(argc, *argv):
    D = json.load(open(os.path.join(HERE, 'rows.json')))
    R, X = D['rows'], D['extra']
    T = json.load(open(os.path.join(HERE, 'tumref_map.json')))
    items = []

    def item(id_, point, method, ambiguity='', status='computed', cannot_reason='', iv=None, alts=None, note='',
             exact=None, nd=5):
        it = dict(id=id_, status=status, point=(None if point is None else (int(point) if isinstance(point, int) else r4(point, nd))),
                  method=method, ambiguity=ambiguity, cannot_reason=cannot_reason)
        if iv is not None:
            it.update(lo=r4(iv['lo'], nd), hi=r4(iv['hi'], nd), lo_sd=r4(iv['lo_sd'], nd), hi_sd=r4(iv['hi_sd'], nd),
                      n_seeds=iv['n_seeds'], B=iv['B'], exact_interval=False)
        if exact is not None:
            it.update(exact)
        if alts:
            it['alternatives'] = alts
        if note:
            it['note'] = note
        items.append(it)

    def alt_iv(label, a):
        return dict(label=label, point=r4(a.get('point')), lo=r4(a.get('lo')), hi=r4(a.get('hi')))

    G1 = ('Gate 1 per-photo records experiments/R2/gate1_records/{zedd,rellis,fiord}.jsonl.gz, field e_med '
          '(median over pixels of ln(pred/true)), photos cut by the MoGe loader. ')
    W3 = ('|e| averaged with photos equal within a place (place = record field scene: ZEDD 46 scenes, RELLIS-3D 20 blocks of '
          'time, FIORD 4 scenes), places equal within a set, sets equal. ')
    BOOT = ('95% interval: places redrawn with replacement within each set (stratified), the same draw applied to both '
            'models, percentile method (numpy linear), 10 seeds x B=1000; lo/hi = mean over seeds, lo_sd/hi_sd = sd over seeds. ')
    RELL = ('RELLIS-3D truth from rellis.jsonl.gz (laser corrected for vehicle motion, as in S7); rellis_nocomp.jsonl.gz '
            'and whole drives as bootstrap units are given as alternatives. ')

    # ---- Table 1 / conclusion
    for rid, ref, lab in (('L372.1', 'metricanything_pointmap/U', 'MetricAnything'), ('L372.2', 'unik3d/U', 'UniK3D-L')):
        r = R[rid]
        item(rid, r['point'], G1 + 'Arms ensemble/U (stored averaged-map arm: geometric mean of the four members\' depths, '
             'equal weights on log depth) and %s, unknown camera. ' % ref + W3 + 'Gain = 100(1 - M_avg/M_%s); M_avg=%.4f, M_ref=%.4f. ' % (lab, r['M_model'], r['M_ref']) + BOOT + RELL,
             iv=r, alts=[alt_iv('RELLIS-3D truth without motion correction (rellis_nocomp)', r['alt']['rellis_nocomp']),
                         alt_iv('RELLIS-3D whole drives (5) as places for the point and the redraw', r['alt']['rellis_drives_as_places'])])

    # ---- 5.5 camera on three later sets
    for rid, m in (('L293.1', 'UniK3D-L (unik3d/K)'), ('L293.2', 'UniDepthV2-L (unidepth_v2/K)')):
        r = R[rid]
        item(rid, r['point'], G1 + 'Arms %s vs moge2/K, both true camera. ' % m + W3 +
             'Gain = 100(1 - M_model/M_MoGe2); M_model=%.4f, M_MoGe2=%.4f. ' % (r['M_model'], r['M_ref']) + BOOT + RELL,
             iv=r, alts=[alt_iv('rellis_nocomp', r['alt']['rellis_nocomp']),
                         alt_iv('RELLIS-3D whole drives as places', r['alt']['rellis_drives_as_places'])],
             note='Printed name UniK3D / UniDepthV2 read as the L members (the only sizes stored in the Gate 1 records).')
    for rid, key in (('L293.3', 'L293.3'), ('L461.9', 'L293.3')):
        r = R[key]
        item(rid, r['point'], G1 + 'Arm moge2/U on RELLIS-3D, mean |e| with photos equal within each of the 20 blocks, blocks equal '
             '(all blocks hold 10 photos, so photos-equal gives the same). ' + RELL,
             alts=[dict(label='rellis_nocomp', point=r4(r['alt']['rellis_nocomp']))],
             note=('Same quantity as L293.3.' if rid != key else ''))
    for rid, key in (('L293.4', 'L293.4'), ('L461.10', 'L293.4')):
        r = R[key]
        item(rid, r['point'], G1 + 'Arm moge2/K (true focal length) on RELLIS-3D, 20 blocks equal. ' + RELL,
             alts=[dict(label='rellis_nocomp', point=r4(r['alt']['rellis_nocomp']))],
             note=('Same quantity as L293.4.' if rid != key else ''))
    for rid, m in (('L293.5', 'unik3d/K'), ('L293.6', 'unidepth_v2/K')):
        r = R[rid]
        item(rid, r['point'], G1 + 'Arms %s vs moge2/K on ZEDD and FIORD only, two sets equal, places equal within set. ' % m +
             'M_model=%.4f, M_MoGe2=%.4f. ' % (r['M_model'], r['M_ref']) + BOOT, iv=r)
    item('L293.w1', R['L293.w1']['point'], 'Count of L293.5 and L293.6 whose recomputed interval lies entirely above 0 '
         '(UniK3D-L [%.1f, %.1f], UniDepthV2-L [%.1f, %.1f]).' % (R['L293.5']['lo'], R['L293.5']['hi'], R['L293.6']['lo'], R['L293.6']['hi']))
    w2 = R['L293.w2']
    det = w2['detail']
    item('L293.w2', w2['point'], G1 + 'FIORD alone (4 scenes as places, photos equal within scene), true camera: gain over moge2/K '
         'of unik3d/K = %.1f%% and of unidepth_v2/K = %.1f%%; count of point gains below 0. ' % (det['unik3d/K']['point'], det['unidepth_v2/K']['point']) +
         'Exact intervals over all 4^4 = 256 draws: UniK3D-L [%.1f, %.1f], UniDepthV2-L [%.1f, %.1f] (all five percentile methods equal).' % (
             det['unik3d/K']['exact_lo']['linear'], det['unik3d/K']['exact_hi']['linear'], det['unidepth_v2/K']['exact_lo']['linear'], det['unidepth_v2/K']['exact_hi']['linear']),
         ambiguity="'behind' not defined: primary = point gain below 0; alternative = exact interval entirely below 0 (same count).",
         alts=[dict(label='count with exact interval entirely below 0', point=w2['interval_below_0_count_exact_linear']),
               dict(label='count with bootstrap interval (10 seeds x 1000) entirely below 0', point=w2['interval_below_0_count_boot'])])

    # ---- section 6 FIORD
    cannot_four = ('The four FIORD views with an 8-10 px photo-to-laser offset are not identified in any raw record I may open. '
                   'Looked at: gate1 records (no offset field), iLab data/fiord/report.json (per-scene median offsets only, '
                   'and the four dropped views: Building_In_00, Hall_In_14, Hall_In_22 at 16.8 px, Hall_In_23), '
                   'data/fiord/align/*.json (per-scene fits), data/fiord/panel/index.jsonl and the npz keys (rgb, depth, K), '
                   'the FIORD prediction logs. The paper cites R2/PANEL.md for them, which the blindness rules forbid; '
                   'X14 SPEC.md line 9 only repeats "four borderline FIORD views have 8 to 10 px offsets" with the same pointer.')
    item('L356.1', None, '', status='cannot', cannot_reason=cannot_four)
    item('L356.2', None, '', status='cannot', cannot_reason=cannot_four)
    item('L356.w2', None, '', status='cannot', cannot_reason=cannot_four)
    item('L356.4', None, '', status='cannot', cannot_reason=cannot_four + ' Without their identity the gain of Table 1 without them cannot be recomputed.')
    item('L356.3', R['L356.3']['point'], 'Count of distinct FIORD photo ids in experiments/R2/gate1_records/fiord.jsonl.gz (every arm has all 92); '
         'also 24+23+21+24 views in iLab data/fiord/report.json.')
    item('L356.w1', 1, 'Not in any per-unit record (no location field). RELLIS-3D: all 200 photos come from 5 drives (sequences 00000 to 00004) '
         'of the one RELLIS-3D release, recorded on one campus (the dataset\'s own description, general knowledge). FIORD: the project\'s '
         'DATASET_CANDIDATES.md (line 391) places FIORD on the Tampere University Hervanta campus; its 4 scenes are in the records.',
         ambiguity='Count rests on dataset documentation, not on a raw record; for RELLIS-3D on general knowledge of the dataset.')
    fi = X['fiord_s7']
    # twin: the count is computed here (see GAPS.md)
    ang = {'right': 0, 'up-right': 45, 'up': 90, 'up-left': 135, 'left': 180, 'down-left': 225, 'down': 270, 'down-right': 315}

    def hit(ans, f):
        if f is None or ans[1] not in ang:
            return False
        d = abs(ang[ans[1]] - (360 - f['direction']) % 360) % 360
        return min(d, 360 - d) <= 45

    n_w3 = sum(1 for k in fi if k['A'][0].strip().lower() == 'wrong' and k['B'][0].strip().lower() == 'wrong'
               and not (hit(k['A'], k['fault']) and hit(k['B'], k['fault'])))
    item('L356.w3', n_w3, 'S7 reader answers experiments/X14_old_truth/answers/{a1..a5,b1..b5}.csv joined to result/key.json (r1 -> reader a, '
         'r2 -> reader b). FIORD has 8 drawings (4 without fault, 4 planted). Counted drawings that both readers called wrong, excluding '
         'planted drawings where the side named is within 45 degrees of the planted direction (direction 90 = down, 270 = up in image '
         'coordinates; this mapping reproduces the found counts of the planted faults). Result: Building_In_08 (no fault; both: left, 4.5 and 4 px) '
         'and Building_In_01 (planted move up, both: left, 9 px) = 2.',
         ambiguity='Whether these two are outside the four misaligned views cannot be checked: those views are not identified in any file I may open.',
         note='Other FIORD drawings: Bridge_Out_21, Kitchen_In_03, Hall_In_10 right by both; planted Bridge_Out_05 (down), Kitchen_In_14 (up), Hall_In_04 (down) found by both.')

    # ---- S2 MoGe-2, published and whole photos
    NPZ = 'results/dimed_errors/errors_44runs.npz (published per-photo e). '
    PL = ('Places as in section 3.1 and Table 4: NYUv2 blocks of 8 photo numbers (157), DDAD blocks of 80 frame numbers (50), '
          'KITTI drives (28), ETH3D scenes (10), iBims-1 photos (100), DIODE scans (20), HAMMER scenes (7); stored labels and my blocks '
          'agree with the place labels of results/x22/records.jsonl.gz on every photo. Photos equal within place, places equal, sets equal. ')
    for rid, key in (('L461.2', 'L461.2'), ('L647.9', 'L461.2')):
        r = R[key]
        item(rid, r['point'], NPZ + 'Run moge2_withK, seven benchmarks. ' + PL,
             ambiguity='S5 lets NYUv2/DDAD photos count as places in some sections; not stated for this sentence. Primary: section 3.1 places.',
             alts=[dict(label='NYUv2 and DDAD photos as places', point=r4(r['alt']['nyu_ddad_photos_as_places'])),
                   dict(label='photos equal within set', point=r4(r['alt']['photos_equal_within_set']))],
             note=('Same quantity as L461.2.' if rid != key else ''))
    for rid, run in (('L461.5', 'moge2'), ('L461.6', 'moge2_withK')):
        r = R[rid]
        item(rid, r['point'], NPZ + 'Run %s, six benchmarks without DIODE. ' % run + PL,
             alts=[dict(label='NYUv2 and DDAD photos as places', point=r4(r['alt']['nyu_ddad_photos_as_places']))])
    for rid, run in (('L461.7', 'moge2'), ('L461.8', 'moge2_withK')):
        r = R[rid]
        item(rid, r['point'], NPZ + 'Run %s on DIODE alone: photos equal within each of the 20 scans, scans equal.' % run,
             alts=[dict(label='photos equal', point=r4(r['alt']['photos_equal']))])
    for rid, key in (('L461.3', 'L461.3'), ('L647.6', 'L461.3'), ('L461.4', 'L461.4'), ('L647.8', 'L461.4')):
        r = R[key]
        cam = 'U (unknown camera)' if key == 'L461.3' else 'K (true camera)'
        pub = 'moge2' if key == 'L461.3' else 'moge2_withK'
        item(rid, r['point'], 'Own MoGe-2 run on whole photos: results/x22/records.jsonl.gz, model moge2, frame W, cam %s, field e, six '
             'benchmarks (3,554 photos, place field: 157/28/10/100/50/7 places); DIODE from the published run %s in errors_44runs.npz '
             '(20 scans). Photos equal within place, places within set, seven sets equal.' % (cam, pub),
             alts=[dict(label='six run sets only (without DIODE)', point=r4(r['alt']['six_sets_without_DIODE'])),
                   dict(label='photos equal within set', point=r4(r['alt']['photos_equal_within_set']))],
             note=('Same quantity as %s.' % key if rid != key else ''))

    # ---- S2 average of five (published)
    AV5 = (NPZ + 'Average of five = per-photo mean of the signed e of moge2, foundationgeo, depthpro2 (read as Depth Pro 2 L; '
           'depthpro2_b/_s/_h are the other sizes), unidepth_v2, unik3d (the _withK runs for the true camera); per-photo maps are not '
           'published, so the averaged map cannot be formed. Mean |e| with photos equal within a set (as 5.1), sets equal. '
           'Interval: places redrawn within each set with every photo of NYUv2, DDAD and iBims-1 its own place (S5), KITTI drives, ETH3D '
           'scenes, DIODE scans, HAMMER scenes; same draw for both; 10 seeds x B=1000, percentile (linear). ')
    for rid, cam, sets in (('L463.1', 'U', 'seven'), ('L463.2', 'K', 'seven'), ('L463.3', 'K', 'six (without DIODE)'),
                           ('L463.4', 'U', 'six (without DIODE)')):
        r = R[rid]
        item(rid, r['point'], AV5 + 'Camera %s, %s benchmarks. M_avg5=%.4f, M_MoGe2=%.4f.' % (cam, sets, r['M_model'], r['M_ref']), iv=r,
             ambiguity='Averaging mode for published runs: only the mean of signed per-photo e is computable.',
             alts=[alt_iv('interval with NYUv2/DDAD blocks as places (iBims-1 photos)', r['alt']['interval_with_nyu_ddad_blocks']),
                   dict(label='point with places equal within set (section 3.1 places)', point=r4(r['alt']['places_equal_point']))])
    r = R['L463.2']
    item('L512.1', r['point'], 'Same quantity as L463.2 (point only). ' + AV5)

    # ---- S2 camera and averaging, uncut photos (Gate 2)
    G2 = ('Gate 2 per-photo label records copied read-only from iLab results/g2/%s/labels.jsonl: arm "K ensemble" (every member '
          'run with the true focal, averaged map) vs arm "L1" (frozen averaged map, no camera), uncut photos. ')
    for rid, name, lab in (('L463.5', 'eth3d', 'ETH3D, 10 scenes, 373 photos'), ('L463.6', 'arkv', 'ARKitScenes video, 20 visits, 800 photos'),
                           ('L463.7', 'av2', 'Argoverse 2, 20 logs, 799 photos')):
        r = R[rid]
        alts = [dict(label='photos equal', point=r4(r['alt']['photos_equal']))]
        amb = 'Place = record field scene (visit / log / scene); not defined in the paper for these sets.'
        if name == 'eth3d':
            ex = r['alt']['exact_all_draws']
            alts = [dict(label='exact interval over all 10^10 draws (all five percentile methods equal)', point=r4(r['point']),
                         lo=r4(ex['lo']['linear']), hi=r4(ex['hi']['linear'])),
                    alt_iv('indoor and outdoor as two sets, equal', r['alt']['indoor_outdoor_as_two_sets_equal'])] + alts
            amb = 'Whether the 10-place interval is exact is not stated; primary: random redraws (Gate 2 protocol: scene bootstrap); exact given as alternative.'
        item(rid, r['point'], G2 % name + '%s; places = scene field, photos equal within place, places equal. ' % lab +
             'Gain = 100(1 - M_K/M_U); M_K=%.4f, M_U=%.4f. ' % (r['M_K'], r['M_U']) + BOOT.replace('within each set (stratified)', 'within the set'),
             iv=r, ambiguity=amb, alts=alts)
    item('L463.w1', R['L463.w1']['point'], 'Distinct scene field in iLab results/g2/eth3d/labels.jsonl: ' + ', '.join(R['L463.w1']['scenes']) + '.')
    r = R['L463.8']
    item('L463.8', r['point'], G1 + 'Arms ensemble/K vs ensemble/U, three sets. ' + W3 +
         'Printed as %% worse: 100(M_K/M_U - 1); M_K=%.4f, M_U=%.4f. Per set: ZEDD %.1f, RELLIS-3D %+.1f, FIORD %.1f %% worse. ' % (
             r['M_model'], r['M_ref'], X['L463.8_per_set_worse_pct']['ZEDD'], X['L463.8_per_set_worse_pct']['RELLIS-3D'], X['L463.8_per_set_worse_pct']['FIORD']) +
         BOOT + RELL, iv=r,
         alts=[alt_iv('rellis_nocomp', r['alt']['rellis_nocomp']), alt_iv('RELLIS-3D whole drives as places', r['alt']['rellis_drives_as_places'])],
         note='Values in the printed convention (% worse, positive = more error with the true camera).')

    # ---- TUM-Ref
    item('L590.7', R['L590.7']['point'], 'Distinct photo ids (camera U) in our TUM-Ref records copied from iLab results/tumref/*.jsonl '
         '(same 215 in results/tumref_eval and results/dry/tumref/arms.jsonl; data/TUM-Ref/manifest.json: kept 215).')
    r4u = R['L592.4']
    item('L592.4', None, '', status='cannot',
         cannot_reason=('Primary reading: "average of four" as defined in 5.1 (equal weights on log depth, i.e. the averaged map). Its per-photo '
                        'error on the uncut TUM-Ref photos is not stored: results/tumref/*.jsonl (uncut, field fov_gt 61.73 = original camera) '
                        'hold only the five members, and the only stored averaged-map arm (results/dry/tumref/arms.jsonl, ensemble/U) is on '
                        'the cut photos. No maps are stored for the uncut run.'),
         ambiguity='Paper does not say whether the average here is the averaged map (5.1) or the mean of signed member errors (as in the X22 part of S8).',
         alts=[dict(label='mean of the four members\' signed e per photo (results/tumref, uncut), photos equal', point=r4(r4u['point']))])
    r5 = R['L592.5']
    item('L592.5', T['map_level']['gain'], 'Averaged-map reading (5.1): arm ensemble/U vs metricanything_pointmap/U of the Gate 1 pipeline dry run on '
         'the loader-cut TUM-Ref photos (iLab results/dry/tumref/arms.jsonl; its member errors equal results/tumref_eval to 1e-4), 215 photos '
         'equal (one room). M_avg=%.4f, M_MA=%.4f, gain = 100(1 - M_avg/M_MA).' % (T['map_level']['M_avg'], T['map_level']['M_MA']),
         ambiguity='Paper does not say whether the average here is the averaged map (5.1) or the mean of signed member errors (S8, X22 part). Primary: averaged map, as defined in 5.1.',
         alts=[dict(label='mean of the four members\' signed e (our cut run, results/tumref_eval)', point=r4(r5['point'])),
               dict(label='mean of signed e of the members in the dry-run arms', point=r4(T['mean_signed_e_dry']['gain']))])

    ambiguities = [
        'RELLIS-3D truth: two record files exist (rellis = laser corrected for motion, rellis_nocomp = without); primary rellis (S7 says we corrected for motion; X18 RULES calls nocomp a sensitivity line).',
        'RELLIS drives derived from scene labels "0000k_bj" (drive = 0000k; ids rellis_0000k_frame): 5 drives x 4 blocks x 10 photos. Used only for alternatives.',
        "L293.w2 'behind' undefined: point below 0 (primary) vs interval below 0; both give 2.",
        'S2 average of five for published runs: only mean of signed per-photo e is possible (maps not published).',
        'TUM-Ref average of four (L592.4/.5): averaged map (5.1) vs mean of signed member e (S8 X22 part); primary averaged map; for uncut photos the averaged map is not stored (L592.4 cannot under primary).',
        'L463.5 ETH3D 10 places: bootstrap (primary) vs exact enumeration (alternative).',
        'L463.5-.7: place = scene field of Gate 2 records (ETH3D scene, ARKitScenes visit, Argoverse 2 log); the paper does not define places for these sets.',
        'L461.2/.5/.6: places of section 3.1 (NYUv2/DDAD blocks) vs NYUv2/DDAD photos as places; both given.',
        'L356.w1 rests on dataset documentation, not on records.',
        'Depth Pro 2 L read as DIMED run name depthpro2.',
    ]
    out = dict(group='G06_sec51_table1__b', items=items, ambiguities=ambiguities)
    json.dump(out, open(os.path.join(os.environ['A1_OUT'], 'recomputed.json'), 'w'), indent=1, ensure_ascii=False)
    print(len(items))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
