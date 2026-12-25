"""Build recomputed.json for G03_lines from raw_values.json (see NOTES.md for readings)."""
import json
import os

HERE = os.environ['A1_WORK']


def r4(x):
    return None if x is None else round(float(x), 4)


def iv(d):
    return dict(lo=r4(d['lo']), hi=r4(d['hi']), lo_sd=r4(d['lo_sd']), hi_sd=r4(d['hi_sd']),
                n_seeds=d['n_seeds'], B=d['B'], exact_interval=False)


def main(argc: int, *argv: str) -> int:
    d = json.load(open(os.path.join(HERE, 'raw_values.json')))
    T3, T3b, T3g = d['T3'], d['T3_alt_blockplaces'], d['T3_alt_moge3vitg']
    P = d['pairs']
    F, Fb = d['S1_first'], d['S1_first_alt_blockplaces']
    K7 = d['S1_K7']
    K7g = d['S1_K7_alt_m3dvitg']
    O = d['origin']
    sing = d['singles']

    PLACE = 'P. '
    WEIGHT = 'W. '
    BOOT = 'Bt. '
    T3MEM = ('Unknown camera; Table 3 lines MoGe {moge2, moge3, metricanything_pointmap}, Uni {unidepth_v2, unik3d}, '
             'FG {foundationgeo}, DP {depth_pro, depthpro2}; LE; row k = mean over C(4,k) choices of M(average). ')
    AMB_PLACE = 'AP.'
    AMB_MEM = 'AM.'
    AMB_GAIN = 'AG.'

    items = []

    def add(**kw):
        kw.setdefault('status', 'computed')
        kw.setdefault('cannot_reason', '')
        kw.setdefault('ambiguity', '')
        items.append(kw)

    # ---------------- L93 encoder-family rows
    enc_reason = 'ENC. '
    corr_reason = 'CORR.'
    for rid, desc in (('L93.1', '8 models, unknown camera, 12 same-family different-line pairs'),
                      ('L93.3', '8 models, unknown camera, 11 different-family pairs'),
                      ('L93.5', '8 models, true camera, same-family pairs'),
                      ('L93.6', '8 models, true camera, different-family pairs'),
                      ('L93.7', '12 models, true camera, 27 same-family pairs'),
                      ('L93.9', '12 models, true camera, 31 different-family pairs')):
        add(id=rid, status='cannot', point=None, method='Mean pair correlation of signed e: ' + desc + '.',
            ambiguity='Correlation measure and encoder-family assignment undefined in the paper.',
            cannot_reason=enc_reason + corr_reason)
    for rid, desc in (('L93.2', 'different-line pairs among the 8 published models with same encoder family'),
                      ('L93.4', 'different-line pairs among the 8 published models with different encoder families'),
                      ('L93.8', 'different-line same-family pairs among the 12 true-camera models'),
                      ('L93.10', 'different-line different-family pairs among the 12 true-camera models')):
        add(id=rid, status='cannot', point=None, method='Count of ' + desc + '.',
            ambiguity='Encoder families not given.',
            cannot_reason=enc_reason + 'Only the totals are computable from the paper\'s line tables: 28 - 5 = 23 '
                          'different-line pairs among 8 models (Table 3 lines); 66 - 8 = 58 among 12 (S1 seven lines).',
            note='Totals 23 and 58 recomputed; the split cannot be.')
    add(id='L93.w1', point=8, method='Count of the published models with unknown-camera runs named under Table 3 '
        '(MoGe-2, MoGe-3, MetricAnything, UniDepthV2, UniK3D, FoundationGeo, Depth Pro, Depth Pro 2); all 8 present '
        'in errors_44runs.npz with and without camera.',
        ambiguity='Identification of the "eight published models" with the Table 3 list is inferred (5.1: "fixed list of eight").')
    add(id='L93.w2', point=4, method='Count of models present only with the true camera, per S1: Metric3D v2 '
        '(metric3d_v2), Depth Anything 3 (da3_metric_withK), DepthVLM (depthvlm_withK), MetricAnything depth-map '
        '(metricanything_depthmap); all present in the npz; da3 and depthvlm have only _withK runs.',
        ambiguity='Line 93 does not name them; taken from S1. That metric3d_v2 and metricanything_depthmap are '
                  'true-camera runs rests on the paper (S1, Table 5 caption: 18 unknown-camera runs), not on the run names.')

    # ---------------- Table 3
    tp, ti = T3['point'], T3['interval']
    for rid, k in (('L216.2', 1), ('L217.2', 2), ('L218.2', 3), ('L219.2', 4)):
        add(id=rid, point=r4(tp[f'row{k}']), **iv(ti[f'row{k}']),
            method=T3MEM + WEIGHT + PLACE + BOOT + 'ln units.',
            ambiguity=AMB_PLACE + ' ' + AMB_MEM,
            alternatives=[dict(label='3.1 block places for point (NYUv2 157, DDAD 50)', point=r4(T3b['point'][f'row{k}'])),
                          dict(label='MoGe-3 = moge3_vitg', point=r4(T3g['point'][f'row{k}']))])
    for rid, k in (('L217.3', 2), ('L218.3', 3), ('L219.3', 4)):
        a = ti[f'altgain{k}']
        add(id=rid, point=round(tp[f'gain{k}'], 2), **{kk: (round(v, 3) if isinstance(v, float) else v)
                                                      for kk, v in iv(ti[f'gain{k}']).items()},
            method=T3MEM + WEIGHT + PLACE + BOOT + f'Gain = 100(1 - row{k}/row{k-1}) in each draw; % positive = less error.',
            ambiguity=AMB_GAIN + ' ' + AMB_PLACE + ' ' + AMB_MEM,
            alternatives=[dict(label='mean of per-choice gains', point=round(tp[f'altgain{k}'], 2),
                               lo=round(a['lo'], 2), hi=round(a['hi'], 2)),
                          dict(label='3.1 block places for point', point=round(T3b['point'][f'gain{k}'], 2)),
                          dict(label='MoGe-3 = moge3_vitg', point=round(T3g['point'][f'gain{k}'], 2))])
    add(id='L221.1', point=r4(sing['metricanything_pointmap']['stored']),
        method='M of metricanything_pointmap alone (unknown camera), counted as Table 3. ' + WEIGHT + PLACE + 'ln units.',
        ambiguity=AMB_PLACE,
        alternatives=[dict(label='3.1 block places', point=r4(sing['metricanything_pointmap']['block']))])
    add(id='L221.2', point=r4(sing['depthpro2_h']['stored']),
        method='M of depthpro2_h (largest Depth Pro 2, "H+") alone, unknown camera, counted as Table 3. ' + WEIGHT + PLACE + 'ln units.',
        ambiguity=AMB_PLACE,
        alternatives=[dict(label='3.1 block places', point=r4(sing['depthpro2_h']['block']))])
    add(id='L221.w1', point=3,
        method='Kind A, from printed numbers: number of averaged lines whose Table 3 row is nearest to .108: '
               '|.108-.141|=.033, |.108-.118|=.010, |.108-.107|=.001, |.108-.101|=.007 -> 3 lines. '
               'Recomputed values agree: .1082 vs row3 .1070.',
        ambiguity='"about as much as three averaged lines" read as the k whose row is nearest.')

    # ---------------- pairs under Table 3
    pp, pi = P['point'], P['interval']
    PAIRM = ('8 models (moge2, moge3, metricanything_pointmap, unidepth_v2, unik3d, foundationgeo, depth_pro, depthpro2), '
             'unknown camera; pair average = mean of the two members\' per-photo e. ')
    POOL = ('Primary: 100(1 - mean over pairs of M(pair avg) / mean over pairs of (M1+M2)/2). ')
    AMB_POOL = 'How pairs are combined is not stated; alternative = mean of per-pair gains. Camera assumed unknown (Table 3 context). ' + AMB_MEM
    for rid, tag, n in (('L225.1', 'same', 5), ('L225.2', 'diff', 23)):
        a = pi[f'{tag}_perpair']
        add(id=rid, point=round(pp[f'{tag}_pooled'], 2),
            **{kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in iv(pi[f'{tag}_pooled']).items()},
            method=PAIRM + f'{n} {"same-line" if tag == "same" else "different-line"} pairs by Table 3 lines. ' + POOL
                   + WEIGHT + PLACE + BOOT,
            ambiguity=AMB_POOL,
            alternatives=[dict(label='mean of per-pair gains', point=round(pp[f'{tag}_perpair'], 2),
                               lo=round(a['lo'], 2), hi=round(a['hi'], 2))])
    g4 = ti['gain4']
    add(id='L225.w1', point=4,
        method='Largest k whose added-line gain in Table 3 is positive with interval above 0: gains for k=2,3,4 all have '
               f'lower end > 0 (k=4: {tp["gain4"]:.2f} [{g4["lo"]:.2f}, {g4["hi"]:.2f}]), so the fourth line still helps -> 4. '
               'Reuses the L219.3 computation.',
        ambiguity='Printed "4" is the ordinal "fourth"; read as the line whose gain is still positive with interval above 0.')

    # ---------------- S1 first paragraph
    fp, fi = F['point'], F['interval']
    FCM = ('First count, unknown camera: MoGe {moge2, moge3, metricanything_pointmap, foundationgeo}, Uni {unidepth_v2, '
           'unik3d}, DP {depth_pro, depthpro2}; rows = mean over choices of k lines of M(average). ')
    for rid, k in (('L453.1', 2), ('L453.2', 3)):
        a = fi[f'altgain{k}']
        add(id=rid, point=round(fp[f'gain{k}'], 2),
            **{kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in iv(fi[f'gain{k}']).items()},
            method=FCM + f'Gain = 100(1 - row{k}/row{k-1}). ' + WEIGHT + PLACE + BOOT,
            ambiguity=AMB_GAIN + ' ' + AMB_PLACE + ' ' + AMB_MEM,
            alternatives=[dict(label='mean of per-choice gains', point=round(fp[f'altgain{k}'], 2),
                               lo=round(a['lo'], 2), hi=round(a['hi'], 2)),
                          dict(label='3.1 block places for point', point=round(Fb['point'][f'gain{k}'], 2))])
    K7M = ('True camera, seven lines: MoGe {moge2_withK, moge3_withK, metricanything_pointmap_withK, '
           'metricanything_depthmap}, Uni {unidepth_v2_withK, unik3d_withK}, FG {foundationgeo_withK}, DP {depth_pro_withK, '
           'depthpro2_withK}, Metric3D {metric3d_v2_vitg_withK} (size named in draft 11, D189), DA3 {da3_metric_withK}, DepthVLM {depthvlm_withK}. '
           'Gain = 100(1 - M(all 7) / mean over the 7 choices of 6 lines). ')
    for rid, vn, txt in (('L453.3', 'all7', 'Seven benchmarks.'),
                         ('L453.4', 'noHAMMER', 'Six benchmarks without HAMMER, sets equal.'),
                         ('L453.5', 'noDIODE', 'Six benchmarks without DIODE, sets equal.'),
                         ('L453.6', 'noDIODE_noHAMMER', 'Five benchmarks without DIODE and HAMMER, sets equal.')):
        r = K7[vn]
        a = r['interval']['altgain7']
        add(id=rid, point=round(r['point']['gain7'], 2),
            **{kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in iv(r['interval']['gain7']).items()},
            method=K7M + txt + ' ' + WEIGHT + PLACE + BOOT,
            ambiguity=AMB_GAIN + ' ' + AMB_PLACE + ' Metric3D v2 size: draft 10 did not state it; draft 11 names the vitg run, now primary (alt: base metric3d_v2).',
            alternatives=[dict(label='mean of per-choice gains', point=round(r['point']['altgain7'], 2),
                               lo=round(a['lo'], 2), hi=round(a['hi'], 2)),
                          dict(label='3.1 block places for point', point=round(K7[vn + '_alt_blockplaces']['point']['gain7'], 2)),
                          dict(label='Metric3D v2 = metric3d_v2 (base size)', point=round(K7g[vn]['point']['gain7'], 2))])
    add(id='L453.w1', point=3, method='Number of distinct lines among the 8 unknown-camera models when FoundationGeo is '
        'in the MoGe line: MoGe, Uni, Depth Pro.', ambiguity='')
    add(id='L453.w2', point=7, method='Number of lines with the true camera, FoundationGeo its own line: MoGe (with MA '
        'depth-map), Uni, FoundationGeo, Depth Pro, Metric3D v2, Depth Anything 3, DepthVLM; all have stored _withK/true-camera runs.',
        ambiguity='')

    # ---------------- L455 common origin
    ORM = 'OR. '
    AMB_OR = 'AOR.'
    for rid, scen, fam in (('L455.1', 1, 'Families: MoGe {MoGe-2 x4, MoGe-3 x2, MetricAnything}, UniDepthV2 x3, UniK3D x3, '
                                         'FoundationGeo, Depth Pro {Depth Pro, Depth Pro 2 x4}. '),
                           ('L455.2', 2, 'Families as L455.1 but FoundationGeo in MoGe. '),
                           ('L455.3', 3, 'Families = first line table (LINES_SPEC.md at 5037f68): MoGe incl. '
                                         'FoundationGeo, Uni = UniDepthV2 + UniK3D, Depth Pro. ')):
        o = O[f'blockplaces_scen{scen}_full']
        add(id=rid, point=round(o['point'], 2), lo=round(o['lo'], 2), hi=round(o['hi'], 2),
            lo_sd=round(o['lo_sd'], 3), hi_sd=round(o['hi_sd'], 3), n_seeds=o['n_seeds'], B=o['B'],
            exact_interval=False,
            method=ORM + fam + f'{o["n_same_label"]} of 171 pairs labelled same family. Sign: negative = same-family pairs gain less.',
            ambiguity=AMB_OR + (' "Line table we had fixed first" read as LINES_SPEC.md (first count).' if scen == 3 else ''),
            alternatives=[dict(label='gain ~ corr + label only', point=round(O[f'blockplaces_scen{scen}_corr_only']['point'], 2),
                               lo=round(O[f'blockplaces_scen{scen}_corr_only']['lo'], 2),
                               hi=round(O[f'blockplaces_scen{scen}_corr_only']['hi'], 2)),
                          dict(label='stored photo places, full form', point=round(O[f'storedplaces_scen{scen}_full']['point'], 2),
                               lo=round(O[f'storedplaces_scen{scen}_full']['lo'], 2),
                               hi=round(O[f'storedplaces_scen{scen}_full']['hi'], 2)),
                          dict(label='photos equal within set (R2 header), full form',
                               point=round(O[f'photoequal_scen{scen}_full']['point'], 2),
                               lo=round(O[f'photoequal_scen{scen}_full']['lo'], 2),
                               hi=round(O[f'photoequal_scen{scen}_full']['hi'], 2))])

    order = json.load(open(os.path.join(os.environ['A1_RA'], 'audits/A1_replication/recompute/TASKS.json')))['G03_lines']
    byid = {it['id']: it for it in items}
    assert set(byid) == set(order), (set(order) - set(byid), set(byid) - set(order))
    items = [byid[i] for i in order]

    files_read = [
        'research_autonomy/reports/PAPER_DRAFT.md (lines 1-130, 150-153, 195-245, 268-290, 440-530; grep for model names)',
        'research_autonomy/audits/A1_replication/LIST.md (lines 1-36: header, Kinds, Tolerances, Blindness)',
        'research_autonomy/audits/A1_replication/LIST.json (the 36 G03_lines rows)',
        'research_autonomy/audits/A1_replication/recompute/TASKS.json (key G03_lines)',
        'research_autonomy/results/dimed_errors/README.md',
        'research_autonomy/results/dimed_errors/errors_44runs.npz',
        'research_autonomy/experiments/X6_claim1/LINES_SPEC.md (version at commit 5037f68 "before any number", and the '
        'spec-only diff of 8f11d1b: clock time only)',
        'research_autonomy/experiments/R2/PROTOCOL.md (lines 1-14: Block A, frozen before running)',
        'research_autonomy/experiments/X6_claim1/PROTOCOL.md (grep hits only: lines 22, 25, 28, 110, 164)',
        'research_autonomy/experiments/R1/PROTOCOL.md (grep hits only: lines 12, 27, 29)',
        'research_autonomy/MASTER_RESEARCH_PLAN.md and research_autonomy/RULES.md (grep hits for regress/famil/origin only)',
        'research_autonomy/experiments/X13_small_model/allowed_and_known.md (first 5 lines and grep hits for DINO/encoder; '
        'looked for encoder families, none per model)',
        'directory/file-name listings only (not opened): experiments/X6_claim1/, experiments/X6_claim1/lines/*, '
        'file-name grep lists for PROTOCOL/SPEC/RULES/PLAN and for "DINOv3"/"common origin"',
    ]
    ambiguities = [
        'Stored place labels: NYUv2 654 and DDAD 1000 places (photo = place), not Table 4\'s 157 and 50; section 3.1 '
        'blocks (NYUv2 photo number // 8, DDAD frame number // 80) give 157 and 50 exactly. KITTI 28, ETH3D 10, iBims-1 '
        '100, DIODE 20, HAMMER 7 match Table 4.',
        'S5 "every photo of NYUv2/DDAD its own place": primary applies it to point and redraw; alternative block places '
        'for the point (differences <= .0004 ln, <= .06 points of gain).',
        'Gain of the added line: primary 1 - row_k/row_{k-1}; alternative mean of per-choice gains (lower by .3 to 3 points).',
        'Pairs under Table 3: primary pooled ratio over pairs; alternative mean of per-pair gains (same-line 6.43 vs 5.84).',
        'Model sizes per line not stated: primary unsuffixed default runs; alternatives moge3_vitg, metric3d_v2_vitg_withK.',
        'L455: models, covariates, correlation, weighting and the remaining families are not in the paper; filled from '
        'experiments/R2/PROTOCOL.md A3; Depth Pro + Depth Pro 2 assumed one family; "line table fixed first" read as '
        'LINES_SPEC.md (5037f68). Result depends strongly on covariates (corr-only form gives -4.9 / -6.8 / -9.0).',
        'L93: encoder families and the correlation measure are not given anywhere available; rows not recomputable.',
    ]
    out = dict(group='G03_lines', task='A1 blind replication, Table 3, pairs, S1 lines and common origin, 3.2 encoder families',
               items=items, files_read=files_read, ambiguities=ambiguities,
               notes=('Codes used in item fields. W: M = mean |e|, photos equal within place, places equal within set, sets '
               'equal. P: places = stored labels (NYUv2 654, KITTI 28, ETH3D 10, iBims-1 100, DDAD 1000, DIODE 20, '
               'HAMMER 7; every NYUv2/DDAD/iBims-1 photo its own place, per S5) for point and redraw. Bt: 95% percentile '
               'interval, places redrawn with replacement within each set, the same draw for every model/combination, '
               '10 seeds x B=1000, lo/hi = mean of ends over seeds, lo_sd/hi_sd = SD over seeds. LE: a line\'s per-photo e '
               '= mean of its members\' signed e; an average of k lines = mean of the line e (lines equal). AP: S5 does '
               'not say whether "every photo its own place" changes the point weighting or only the redraw; alternative '
               'uses section 3.1 blocks (NYUv2 photo number //8 -> 157, DDAD frame //80 -> 50) for the point. AM: '
               'model sizes not stated; primary = unsuffixed default runs (MoGe-3 = moge3, Depth Pro 2 = depthpro2 '
               '"L", Metric3D v2 = metric3d_v2). AG: gain formula not stated; primary 100(1 - row_k/row_{k-1}); '
               'alternative = mean over (k-1 choice, added line) of per-step gains. '
               'ENC: needs each model\'s image-encoder family; the paper gives it only for FoundationGeo-1.1 (DINOv3) and '
               'says the four models of 3.2 start from DINO encoders; not given for MoGe-3, Depth Pro, Depth Pro 2, '
               'Metric3D v2, Depth Anything 3, DepthVLM, MetricAnything depth-map; errors_44runs.npz has no model '
               'attributes; no pre-run SPEC/PROTOCOL/PLAN found listing encoder families (checked X6_claim1/LINES_SPEC.md, '
               'X6_claim1/PROTOCOL.md, R1 and R2 PROTOCOL.md). CORR: the correlation is not defined (Pearson or rank; '
               'photos or places; per set then averaged, or pooled). '
               'OR: 19 unknown-camera checkpoints (18 published runs + MoGe-2, all sizes; metric3d_v2 and '
               'metricanything_depthmap excluded as true-camera-only), 171 pairs. Per pair: per-set gain '
               '100(1 - M_s(pair avg)/min(M_s(a), M_s(b))) averaged over 7 sets (better member picked per set), M_s with '
               'section 3.1 places (NYUv2 //8, DDAD //80; S5 does not list this paragraph). OLS over pairs: gain ~ 1 + '
               'ratio(worse/better overall M) + M_better + M_worse + corr + label; corr = within-set Pearson of photo e, '
               'mean over sets (form from experiments/R2/PROTOCOL.md A3, frozen before running). Value = label '
               'coefficient x SD of the label over pairs (points per SD). Interval: the 19 models redrawn with '
               'replacement, pairs of distinct models weighted by count products (WLS), 10 seeds x B=1000. '
               'AOR: paper does not state models, covariates, correlation measure, weighting or families beyond the '
               'three named; filled from R2 PROTOCOL A3; Depth Pro + Depth Pro 2 one family; sizes go with their model. '
               'Scripts: recompute_g03.py -> '
               'raw_values.json; build_output.py -> recomputed.json; CPU, ~7 s. See NOTES.md.'))
    with open(os.path.join(HERE, 'recomputed.json'), 'w') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print('items', len(items))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
