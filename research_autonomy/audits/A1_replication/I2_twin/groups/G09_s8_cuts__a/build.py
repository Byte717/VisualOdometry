"""Assemble recomputed.json for G09_s8_cuts__a from table_s5.json and parity.json."""
import json
import os


def main(argc: int, *argv: str) -> int:
    here = os.environ['TWIN_OUT']
    T = json.load(open(here + '/table_s5.json'))
    P = json.load(open(here + '/parity.json'))
    items = []

    def add(id_, point, method, ambiguity='', alternatives=None, note='', status='computed', cannot_reason=''):
        d = dict(id=id_, status=status, point=point, lo=None, hi=None, method=method, ambiguity=ambiguity,
                 cannot_reason=cannot_reason, B=None, n_seeds=None, exact_interval=False, note=note)
        if alternatives:
            d['alternatives'] = alternatives
        items.append(d)

    r = lambda x, k=4: round(float(x), k)
    sets = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER', 'ZEDD', 'RELLIS-3D', 'FIORD']

    GEOM = ('Loader turn and cut reimplemented from S8 (geom.py; method in notes), validated against the stored '
            'loader outputs on every photo; median over the photos of the set.')
    AMB_MID = "Middle photo = median over photos, each quantity separately (alt: photo with the median turn)."
    AMB_SHARE = ("Share = share of the stored photo's pixel area inside the cut (alts: own_plane, turned, solid angle, width).")
    AMB_PIX = 'Later-set K in pixels divided by width/height (alt: +0.5 px pixel-centre convention).'

    def turn_alts(s):
        a = []
        tc = T[s].get('turn_median_pixel_centre_convention')
        if tc is not None:
            a.append(dict(label='pixel-centre convention', point=r(tc)))
        if abs(T[s]['alt_turn_of_that_photo'] - T[s]['turn_median']) > 1e-9:
            a.append(dict(label='photo with the median turn', point=r(T[s]['alt_turn_of_that_photo'])))
        return a

    def share_alts(s):
        a = [dict(label='own_plane, %',
                  point=r(T[s]['share_ownplane_median'], 3)),
             dict(label='turned, %', point=r(T[s]['share_turned_median'], 3)),
             dict(label='solid angle, %', point=r(T[s]['share_solid_median'], 3)),
             dict(label='width only, %', point=r(T[s]['share_width_median'], 3))]
        if abs(T[s]['alt_share_pixels_of_that_photo'] - T[s]['share_pixels_median']) > 1e-6:
            a.append(dict(label='photo with the median turn, %', point=r(T[s]['alt_share_pixels_of_that_photo'], 3)))
        return a

    # Table S5 cells
    for k, s in enumerate(sets, 1):
        amb = AMB_MID + (' ' + AMB_PIX if s in ('ZEDD', 'RELLIS-3D', 'FIORD') else '')
        add(f'L584.{k}', r(T[s]['turn_median']), f'Turn (degrees), median over {T[s]["n"]} photos of {s}. ' + GEOM,
            amb, turn_alts(s), note=f'range over photos {T[s]["turn_min"]:.3f} to {T[s]["turn_max"]:.3f}')
    for k, s in enumerate(sets, 1):
        add(f'L585.{k}', r(T[s]['share_pixels_median'], 3),
            f'What is left, %, median over {T[s]["n"]} photos of {s}. ' + GEOM, AMB_SHARE + ' ' + AMB_MID,
            share_alts(s), note=f'minimum over photos {T[s]["share_pixels_min"]:.2f}%')

    # text restatements
    eight_t = ['NYUv2', 'KITTI', 'ETH3D', 'DIODE', 'HAMMER', 'ZEDD', 'RELLIS-3D', 'FIORD']
    mx = max(T[s]['turn_median'] for s in eight_t)
    mxc = max((T[s]['turn_median_pixel_centre_convention'] if T[s].get('turn_median_pixel_centre_convention') is not None
               else T[s]['turn_median']) for s in eight_t)
    add('L99.1', r(mx), 'Largest middle-photo turn over the eight sets other than iBims-1 and DDAD (Table S5 computation, see L584.*).',
        AMB_MID, [dict(label='pixel-centre convention for the later sets', point=r(mxc))], note='reached on RELLIS-3D')
    add('L99.2', r(T['iBims-1']['turn_median']), 'Same as L584.4.', AMB_MID)
    add('L99.3', r(T['DDAD']['turn_median']), 'Same as L584.5.', AMB_MID)
    add('L99.4', r(T['KITTI']['share_pixels_median'], 3), 'Same as L585.2.', AMB_SHARE, share_alts('KITTI'))
    add('L99.5', r(T['DDAD']['share_pixels_median'], 3), 'Same as L585.5.', AMB_SHARE + ' ' + AMB_MID, share_alts('DDAD'))
    eight_s = ['NYUv2', 'ETH3D', 'iBims-1', 'DIODE', 'HAMMER', 'ZEDD', 'RELLIS-3D', 'FIORD']
    alt = []
    for key, lab in [('share_ownplane_median', 'own_plane'), ('share_turned_median', 'turned'), ('share_solid_median', 'solid angle')]:
        alt.append(dict(label=f'{lab} reading, minimum over the eight sets, %', point=r(min(T[s][key] for s in eight_s), 3)))
    add('L99.6', r(min(T[s]['share_pixels_median'] for s in eight_s), 3),
        'Smallest middle-photo share over the eight sets other than KITTI and DDAD (see L585.*); reached on HAMMER.',
        AMB_SHARE, alt)
    cnt_round = sum(round(T[s]['turn_median'], 1) <= 1.7 for s in sets)
    cnt_strict = sum(T[s]['turn_median'] <= 1.7 for s in sets)
    add('L99.w1', cnt_round, 'Number of the ten sets whose middle-photo turn, at the printed precision (one decimal), is 1.7 degrees or less.',
        'Comparison at the printed precision (the bound 1.7 is itself a rounded cell, RELLIS-3D 1.735). Strict comparison of unrounded values given as alternative.',
        [dict(label='strict comparison of unrounded medians (RELLIS-3D 1.735 > 1.7)', point=cnt_strict)])

    x22 = P['x22_cut_vs_pub']
    five = ['moge2', 'metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d']
    ok_r = [m for m in five if all(round(x22[f'{m}|{c}']['med_abs'], 4) <= 0.0005 for c in 'UK')]
    ok_s = [m for m in five if all(x22[f'{m}|{c}']['med_abs'] <= 0.0005 for c in 'UK')]
    meds = {f'{m}|{c}': round(x22[f'{m}|{c}']['med_abs'], 6) for m in five for c in 'UK'}
    AMB_BOUND = ("'Within .0005' compared at the printed precision (4 decimals): MetricAnything and FoundationGeo-1.1 "
                 'without camera have .000515, which prints as .0005. Strict comparison given as alternative.')
    add('L99.w2', len(ok_r), 'X22 records, frame L (loader cut photos, 179 photos), each of the five models, U and K: median over photos of |e_ours - e_published|; count of models within .0005 in both camera settings. Per model and camera: ' + json.dumps(meds),
        AMB_BOUND + ' MoGe-2 is also supported by the older runs (L590.1, L590.5).',
        [dict(label='strict comparison (<= .0005 unrounded)', point=len(ok_s))])
    add('L590.w1', len([m for m in ok_r if m != 'moge2']), 'As L99.w2, counting the four models other than MoGe-2.',
        AMB_BOUND, [dict(label='strict comparison', point=len([m for m in ok_s if m != 'moge2']))])

    tum = P['tumref_uncut_vs_cut_U']
    nsc = len(tum['scenes'])
    for id_ in ['L144.w1', 'L590.w2', 'L592.w1']:
        add(id_, nsc, 'Distinct scene labels in our TUM-Ref per-photo records (215 photos, cut and uncut runs of six models): ' + ', '.join(tum['scenes']) + '; data/TUM-Ref/manifest.json lists one sequence, 215 photos kept.', '')

    add('L169.1', r(T['ZEDD']['turn_median']), 'Same as L584.8.', AMB_MID + ' ' + AMB_PIX, turn_alts('ZEDD'))
    add('L169.2', r(T['RELLIS-3D']['turn_median']), 'Same as L584.9.', AMB_MID + ' ' + AMB_PIX, turn_alts('RELLIS-3D'))
    add('L169.3', r(T['FIORD']['turn_median']), 'Same as L584.10.', AMB_MID + ' ' + AMB_PIX, turn_alts('FIORD'))
    three = ['ZEDD', 'RELLIS-3D', 'FIORD']
    add('L169.4', r(min(T[s]['share_pixels_median'] for s in three), 3),
        'Smallest middle-photo share over ZEDD, RELLIS-3D, FIORD (see L585.8-10). The smallest share of any single photo of the three sets is the same value (all photos of each set share one camera).',
        AMB_SHARE, [dict(label='minimum over every photo of the three sets, %', point=r(min(T[s]['share_pixels_min'] for s in three), 3)),
                    dict(label='own_plane reading, %', point=r(min(T[s]['share_ownplane_median'] for s in three), 3)),
                    dict(label='solid angle reading, %', point=r(min(T[s]['share_solid_median'] for s in three), 3))])
    add('L300.1', r(T['KITTI']['share_pixels_median'], 3), 'Same as L585.2.', AMB_SHARE, share_alts('KITTI'))

    add('L578.w1', 2, 'Run dates in the stored records and logs: depth-model runs behind S8 are E020 (research_reset, files of 20 Dec), TUM-Ref cut and uncut (iLab results, 22 Dec), data/mb MoGe-2 runs (iLab results, 23 Dec), X17 (log: 24 Dec 20:18) and X22 (log: 24 Dec 21:08 to 22:10). The HAMMER camera check of 24 Dec used no depth model (its SPEC: CPU only, no depth model). Parts with runs made on 24 Dec: X17 and X22.',
        'The time of the look at the loader on 24 Dec is not in a raw record; counted by date.')
    add('L578.w2', 0, 'Same dates: every other S8 comparison uses runs dated 20 to 23 Dec or the published errors; no depth-model run of those parts is dated 24 Dec.',
        'As L578.w1.')

    w = P['mb_widths']
    add('L587.2', min(int(k) for s in ['ETH3D', 'DDAD', 'HAMMER'] for k in w[s]),
        'Width of the stored loader outputs of our older MoGe-2 runs (iLab data/mb, rgb array shape): ETH3D ' + str(w['ETH3D']) + ', DDAD ' + str(w['DDAD']) + ', HAMMER ' + str(w['HAMMER']) + '; lower end.', '')
    add('L587.3', max(int(k) for s in ['ETH3D', 'DDAD', 'HAMMER'] for k in w[s]), 'As L587.2, upper end.', '')

    mb = P['mb_moge2_vs_pub']
    s4 = ['NYUv2', 'KITTI', 'iBims-1', 'DIODE']
    s3 = ['ETH3D', 'DDAD', 'HAMMER']
    per4 = {s: round(mb[f'{s}|moge2']['med_abs'], 6) for s in s4}
    per3 = {s: round(mb[f'{s}|moge2']['med_abs'], 6) for s in s3}
    AMB_MB = ('Our run = the older MoGe-2 (version without normals, results/mb on iLab, camera unknown, loader-cut photos, e = median of ln ratio); compared with the published run moge2. '
              'Bound read as the largest of the per-set medians of |difference|.')
    add('L590.1', r(max(per4.values()), 6), 'Per set, median over photos of |e_ours - e_published| for MoGe-2; largest over NYUv2, KITTI, iBims-1, DIODE. Per set: ' + json.dumps(per4),
        AMB_MB, [dict(label='pooled median over the photos of the four sets', point=r(P['mb_pooled_med_abs']['four'], 6)),
                 dict(label='against published moge2_vitl_normal, largest per-set median', point=r(max(mb[f'{s}|moge2_vitl_normal']['med_abs'] for s in s4), 6))])
    add('L590.2', r(max(per3.values()), 6), 'As L590.1 over ETH3D, DDAD, HAMMER. Per set: ' + json.dumps(per3),
        AMB_MB, [dict(label='pooled median over the photos of the three sets', point=r(P['mb_pooled_med_abs']['three'], 6)),
                 dict(label='against published moge2_vitl_normal, largest per-set median', point=r(max(mb[f'{s}|moge2_vitl_normal']['med_abs'] for s in s3), 6))])
    k40 = P['kitti40_old_uncut_vs_pub']
    add('L590.3', r(k40['moge2_vitl_normal']['med_abs'], 6),
        "KITTI 40 photos of Table S6 (cohort_v1.json, mapped to E020 sample ids by index; scenes checked): median over photos of |log_scale of the older uncut run of MoGe-2 normals version (E020 records_moge2_vitl, full_U) - published moge2_vitl_normal|. 38 of the 40 differences are positive; |median of signed differences| gives the same value.",
        'Published run of the normals version taken (as Table S6 pairs it); alternative against the version without normals.',
        [dict(label='against published moge2 (no normals)', point=r(k40['moge2']['med_abs'], 6))])
    x17 = P['x17_L36_vs_pub']
    add('L590.5', r(x17['K']['med_abs'], 6),
        'X17 records, setting L36 (loader cut, 3,600 tokens, new score), camera K, 40 KITTI photos: median over photos of |new - published moge2_vitl_normal_withK|.',
        '', [dict(label='same, camera unknown (U)', point=r(x17['U']['med_abs'], 6))])

    CANNOT_TUM = ('The published per-photo errors of [1] on TUM-Ref are not in any raw file I could find: not in '
                  'results/dimed_errors/errors_44runs.npz (seven sets only), not in results/r4_C1/dimed_ensemble.tgz '
                  '(seven sets), not under /common/users/$USER on iLab (searched all json/jsonl for the key '
                  'metric_scale and all names containing TUM-Ref/tumref; only our own runs results/tumref, '
                  'results/tumref_eval, results/dry/tumref and the photos data/TUM-Ref exist), not in the HF caches '
                  'on the Mac or on iLab. experiments/R2/parity.json is an aggregate result file (4 KB) and was not opened.')
    add('L590.8', None, 'Needs published per-photo TUM-Ref errors.', '', status='cannot', cannot_reason=CANNOT_TUM)
    add('L590.w3', None, 'Needs published per-photo TUM-Ref errors.', '', status='cannot', cannot_reason=CANNOT_TUM)

    four = ['metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d']
    per = {m: round(tum[m]['med_abs'], 6) for m in four}
    per_s = {m: round(tum[m]['abs_med'], 6) for m in four}
    AMB_TUM = ("'Move by' read as the median over the 215 photos of |e_uncut - e_cut|, both our runs (results/tumref uncut, results/tumref_eval loader-cut; camera unknown; e_med). "
               'Alternative: |median of signed differences|. The published cut errors could not be used (not found, see L590.8).')
    add('L592.1', r(min(per.values()), 6), 'Smallest of the four averaged models. Per model: ' + json.dumps(per), AMB_TUM,
        [dict(label='|median signed difference|, smallest of four', point=r(min(per_s.values()), 6))])
    add('L592.2', r(max(per.values()), 6), 'Largest of the four averaged models. Per model: ' + json.dumps(per), AMB_TUM,
        [dict(label='|median signed difference|, largest of four', point=r(max(per_s.values()), 6))])
    add('L592.3', r(tum['moge2']['med_abs'], 6), 'MoGe-2 (version without normals, as section 3.2), same measure.',
        AMB_TUM + ' MoGe-2 version not stated; alternative: the normals version.',
        [dict(label='MoGe-2 with normals (moge2_normal)', point=r(tum['moge2_normal']['med_abs'], 6)),
         dict(label='|median signed difference|', point=r(tum['moge2']['abs_med'], 6))])

    ids = json.load(open(os.environ['TWIN_ROOT'] + '/research_autonomy/audits/A1_replication/recompute/TASKS.json'))['G09_s8_cuts__a']
    by = {d['id']: d for d in items}
    assert set(by) == set(ids), (set(ids) - set(by), set(by) - set(ids))
    items = [by[i] for i in ids]
    json.dump(items, open(here + '/items.json', 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
