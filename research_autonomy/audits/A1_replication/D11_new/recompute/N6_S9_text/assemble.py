"""Assemble recomputed.json for group N6_S9_text from partA/B/C/D.json and oversets.json."""
import json
import collections

OUT = ('/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/'
       'audits/A1_replication/D11_new/recompute/N6_S9_text/')
A = json.load(open(OUT + 'partA.json'))
Bd = json.load(open(OUT + 'partB.json'))
Cd = json.load(open(OUT + 'partC.json'))
Dd = json.load(open(OUT + 'partD.json'))
OV = json.load(open(OUT + 'oversets.json'))
rows = A['rows']
seedsB = sorted(Bd)
seedsC = sorted(Cd)
seedsD = sorted(Dd)

DRAWS_M = ('Base word: rules-file draw scheme (X29 RULES R3/R5: default_rng([seed, j]).multinomial(P_j, 1/P_j, 10000), '
           'sets in the order NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER), seed 20261223, 10,000 draws; '
           '20 further sets of draws = seeds 1000..1019 of the same scheme. My draws are not byte-identical to X22\'s '
           '(checked: several ends differ by .05-.1), so the 20 further sets are an independent realisation.')
ITV_M = ('Point at the data; 95% (or 90%) percentile interval (numpy linear) over redraws of whole places within each '
         'set (stratified), same draws for both sides; lo/hi = mean over 10 independent seeds of B = 1000 draws '
         '(scheme default_rng([seed, j, 31337]), seeds 9001..9010), lo_sd/hi_sd = sd over seeds. Places: NYUv2 photo '
         'number // 8 (157), DDAD clip number // 80 (50), KITTI drives (28), ETH3D scenes (10), iBims-1 photos (100), '
         'DIODE scans (20), HAMMER scenes (7): matches Table 4. Score: mean |e| with photos equal in a place, places equal '
         'in a set, sets equal; gain = 100(1 - M_A/M_B); "+ constant" = e + .0407.')
OWN_M = (' Constant from the other sets: per set, the k minimising the weighted mean |e + k| over the other sets of the '
         'count (same weights), i.e. a weighted lower median of -e, fitted again in every draw.')
WHOLE_M = (' Whole photos: results/x22/records.jsonl.gz, frame W, camera U or K; DIODE keeps its published (cut) errors.')
CUT_M = ' Cut photos: results/dimed_errors/errors_44runs.npz (published runs; true camera = *_withK).'

items = []
amb_all = []


def iv(key):
    return A['intervals'][key]


def add(id_, point, method, ambiguity='', lo=None, hi=None, src=None, alternatives=None, note='', status='computed',
        cannot_reason='', exact=False):
    it = {'id': id_, 'status': status, 'point': point, 'method': method, 'ambiguity': ambiguity,
          'cannot_reason': cannot_reason}
    if src is not None:
        it.update({'lo': round(src['lo'], 3), 'hi': round(src['hi'], 3), 'lo_sd': round(src['lo_sd'], 3),
                   'hi_sd': round(src['hi_sd'], 3), 'n_seeds': src['n_seeds'], 'B': src['B'],
                   'exact_interval': False})
    elif lo is not None:
        it.update({'lo': lo, 'hi': hi, 'exact_interval': exact})
    if alternatives:
        it['alternatives'] = alternatives
    if note:
        it['note'] = note
    items.append(it)


def r3(x):
    return None if x is None else round(float(x), 3)


# ---------------- structural counts
add('M693.2', 23, 'Count of the numbered statements of Table S8 (rows 1 to 23 of the table at lines 704-731); each was '
    'rebuilt and computed in this recomputation (partA.json rows 1-23).')
add('M697.5', 23, 'Same count as M693.2 (rows of Table S8).')
add('M699.1', 23, 'Same count as M693.2 (rows of Table S8).')
add('M709.1', len(A['runs18']), 'Runs in errors_44runs.npz that exist both without and with the true camera '
    '(name and name_withK), other than MoGe-2: ' + ', '.join(A['runs18']) + '.',
    ambiguity='The paper does not say how the 18 are chosen; the rule "both U and K runs, MoGe-2 excluded" is mine; it '
    'leaves out metric3d_v2 and metricanything_depthmap (U only) and four runs that exist only with K.')

# ---------------- firm / changes counts over all 23 rows
loo_rows = sorted(int(r) for r, v in rows.items() if v['loo_changing_sets'])
nB = {int(r): sum(Bd[s]['rows'][r]['eq_stmt'] for s in seedsB) for r in rows}
firm = []
for r, v in rows.items():
    r = int(r)
    if v['loo_changing_sets']:
        continue
    if 'other' in v and not v['other']['same_as_stmt']:
        continue
    if nB[r] < 19:
        continue
    ov = OV.get(str(r), {})
    if not ov:
        continue  # change rows: not counted over sets (as the paper)
    stmt = v['stmt']
    if v['kind'] if 'kind' in v else False:
        pass
    # over sets must show the row's shown results
    if isinstance(stmt, str):
        ok = ov['c']['P'][3] == stmt and stmt != 'not shown'
    elif isinstance(stmt, list) and r == 18:
        ok = ov['unidepth_v2']['P'][3] == 'behind'
    else:
        ok = len(stmt) > 0 and all(ov[m]['P'][3] == 'ahead' for m in stmt)
    if ok:
        firm.append(r)
firmL = []
for r, v in rows.items():
    r = int(r)
    if v['loo_changing_sets'] or ('other' in v and not v['other']['same_as_stmt']) or nB[r] < 19 or not OV.get(str(r)):
        continue
    stmt = v['stmt']
    ov = OV[str(r)]
    if isinstance(stmt, str):
        ok = ov['c']['L'][3] == stmt and stmt != 'not shown'
    elif r == 18:
        ok = ov['unidepth_v2']['L'][3] == 'behind'
    else:
        ok = len(stmt) > 0 and all(ov[m]['L'][3] == 'ahead' for m in stmt)
    if ok:
        firmL.append(r)
add('M695.w1', len(firm), 'For each of the 23 rows: firm = word unchanged when any single set is left out (base draws) '
    'AND same word on the other feeding where both exist AND >= 19 of 20 further sets of draws give the word AND every '
    'shown result of the row is also shown over sets (t interval, 6 df, seven per-set gains; change rows not counted '
    'over sets, as the paper). Firm rows: %s. Rows without any leave-one-out change: %s.' % (
        firm, sorted(int(r) for r, v in rows.items() if not v['loo_changing_sets'])) + ' ' + DRAWS_M,
    ambiguity='Over-sets estimand read as the arithmetic mean of per-set %% gains; the log-ratio reading gives the same '
    'firm rows (%s).' % firmL,
    alternatives=[{'label': 'over sets as mean ln ratio (X29b R4)', 'point': len(firmL)}])
add('M695.w2', len(rows['3']['loo_changing_sets']),
    'Row 3 (.0407 over MoGe-2, true camera, cut, 7 sets): number of single sets whose omission changes the word '
    '(behind) at the base draws: %s. Over the 20 further seeds: %s.' % (
        rows['3']['loo_changing_sets'],
        {s: sum(Cd[sd]['3'][s]['changes'] for sd in seedsC) for s in Cd[seedsC[0]]['3']}) + CUT_M)
add('M706.w1', len(rows['3']['loo_changing_sets']), 'Same as M695.w2 (row 3 leave-one-out).')
add('M704.w1', len(rows['1']['loo_changing_sets']),
    'Row 1 (.0407 over MoGe-2, unknown camera, cut): sets whose omission changes the word "ahead": %s (base draws; also 0 '
    'changes in all 20 further seeds).' % rows['1']['loo_changing_sets'] + CUT_M)
add('M718.w1', len(rows['13']['loo_changing_sets']),
    'Row 13 (MetricAnything over MoGe-2, unknown camera, whole): sets whose omission changes "ahead": %s.' %
    rows['13']['loo_changing_sets'] + WHOLE_M)

maj_rows = set()
for r in Cd[seedsC[0]]:
    for s in Cd[seedsC[0]][r]:
        if sum(Cd[sd][r][s]['changes'] for sd in seedsC) > 10:
            maj_rows.add(int(r))
maj_rows |= {int(r) for r in ('2', '8', '9') if rows[r]['loo_changing_sets']}
add('M697.1', len(loo_rows), 'Rows of the 23 whose word changes when some single set (of 7) is left out, base draws: '
    '%s; unchanged: %s.' % (loo_rows, sorted(int(r) for r in rows if int(r) not in loo_rows)) + ' ' + DRAWS_M,
    ambiguity='Word = the statement of Table S8 (class, or set of runs ahead, or row 18 class triple). All seven sets are '
    'left out also for whole and change rows (DIODE then leaves its published errors out).',
    alternatives=[{'label': 'majority of 20 further seeds per (row, set)', 'point': len(maj_rows)}])

k_base = sorted(int(r) for r, v in rows.items() if 'KITTI' in v['loo_changing_sets'])
h_base = sorted(int(r) for r, v in rows.items() if 'HAMMER' in v['loo_changing_sets'])


def maj(S):
    out = []
    for r in Cd[seedsC[0]]:
        if S in Cd[seedsC[0]][r] and sum(Cd[sd][r][S]['changes'] for sd in seedsC) > 10:
            out.append(int(r))
    return sorted(out)


edge_info = {'row7_wo_KITTI_changes_in_seeds': sum(Cd[sd]['7']['KITTI']['changes'] for sd in seedsC),
             'row14_wo_KITTI_changes_in_seeds': sum(Cd[sd]['14']['KITTI']['changes'] for sd in seedsC),
             'row20_wo_HAMMER_changes_in_seeds': sum(Cd[sd]['20']['HAMMER']['changes'] for sd in seedsC)}
amb = ('The row states one number for two counts (KITTI and HAMMER). Point = the KITTI count; HAMMER in alternatives. '
       'Both counts hang on edge cells: at my base draws row 7 changes without KITTI (Depth Pro 2 largest over '
       'MoGe-2+.0407: lower end -.03) and row 20 does not change without HAMMER (upper end +.01); over the 20 further '
       'seeds these change in %d and %d of 20 (row 14 without KITTI in %d of 20).' % (
           edge_info['row7_wo_KITTI_changes_in_seeds'], edge_info['row20_wo_HAMMER_changes_in_seeds'],
           edge_info['row14_wo_KITTI_changes_in_seeds']))
amb_all.append('M697.w1: ' + amb)
add('M697.w1', len(k_base), 'Rows whose word changes when KITTI is left out (base draws): %s; when HAMMER is left out: '
    '%s.' % (k_base, h_base) + ' ' + DRAWS_M, ambiguity=amb,
    alternatives=[{'label': 'HAMMER count, base draws', 'point': len(h_base)},
                  {'label': 'KITTI count, majority of 20 further seeds per row', 'point': len(maj('KITTI'))},
                  {'label': 'HAMMER count, majority of 20 further seeds per row', 'point': len(maj('HAMMER'))}])

oth = sorted(int(r) for r, v in rows.items() if 'other' in v)
oth_ch = sorted(int(r) for r, v in rows.items() if 'other' in v and not v['other']['same_as_stmt'])
add('M697.2', len(oth_ch), 'Of the rows countable on both feedings, those whose word differs on the other feeding '
    '(base draws): %s.' % oth_ch + WHOLE_M + CUT_M)
add('M697.3', len(oth), 'Rows whose every comparison involves only MoGe-2, the constant and the four re-run models '
    '(MetricAnything, UniK3D-L, FoundationGeo-1.1, UniDepthV2-L), which exist in both feedings, and that are not '
    'themselves whole-minus-cut changes: %s.' % oth)
nlt = sorted(r for r, n in nB.items() if n < 19)
add('M697.4', len(nlt), 'Rows whose statement word is given by fewer than 19 of the 20 further sets of draws: %s '
    '(counts per row: %s).' % (nlt, dict(sorted(nB.items()))) + ' ' + DRAWS_M,
    ambiguity='The count is random; rows 9, 12, 15 are given by about 5-6 of 20 seeds, all others by 20 of 20.')

x = A['x29d']
nsB = [sum(1 for c, v in Bd[s]['cells'].items() if v[0] == 'not shown') for s in seedsB]
opB = [sum(1 for c, v in Bd[s]['cells'].items() if v[0] == 'not shown' and not v[1]) for s in seedsB]
amb36 = ('The paper does not say which results were checked. The list is taken from the pre-run rules of X29d (R2): every '
         'comparison of the 23 rows (members of claim rows, each comparison once: 18 runs x 4 columns, the 4 constant '
         'comparisons, the 4 re-run models over MoGe-2 (whole, U), over MoGe-2+.0407 (whole, U), over MoGe-2 (whole, K), '
         'and 5 changes: 93) plus ten named leave-one-out cells; "not shown" from the 95%% interval of the base draws; '
         'equivalence = 90%% interval (5th-95th percentile) inside (-5, +5). Four cells sit at the edge (UniK3D ViT-B '
         'over MoGe-2; UniK3D-L whole U; UniK3D-L own constants; MetricAnything over +c whole without KITTI), so the '
         'count moves with the draws: over 20 further seeds %s not shown, %s open.' % (
             dict(sorted(collections.Counter(nsB).items())), dict(sorted(collections.Counter(opB).items()))))
amb_all.append('M697.6/M697.7: ' + amb36)
add('M697.6', x['n_not_shown'], 'Cells not shown among %d cells (%d comparisons + 10 named cells), base draws.' % (
    x['n_cells'], x['n_base_comparisons']) + ' ' + DRAWS_M, ambiguity=amb36,
    alternatives=[{'label': 'mean over 20 further seeds', 'point': round(sum(nsB) / len(nsB), 2)},
                  {'label': 'mode over 20 further seeds', 'point': collections.Counter(nsB).most_common(1)[0][0]}])
add('M697.7', x['n_not_shown_open'], 'Of the not-shown cells, those whose 90%% interval is not wholly inside (-5, +5): '
    '%d; within 5: %s. All not-shown cells of rows 10, 11 and 23 are open: %s.' % (
        x['n_not_shown_open'], x['within5_list'],
        all(not c['within5'] for c in x['cells'] if c['class'] == 'not shown' and
            (c['cell'].startswith('L03') or c['cell'].startswith('L11')))),
    ambiguity=amb36,
    alternatives=[{'label': 'mean over 20 further seeds', 'point': round(sum(opB) / len(opB), 2)},
                  {'label': 'mode over 20 further seeds', 'point': collections.Counter(opB).most_common(1)[0][0]}])

# ---------------- values with intervals
add('M704.2', r3(iv('M704.2')['point']), ITV_M + CUT_M + ' Row 1: .0407 over MoGe-2, camera unknown, 7 sets.',
    src=iv('M704.2'))
add('M705.2', r3(iv('M705.2')['point']), ITV_M + OWN_M + CUT_M + ' Row 2: MoGe-2 + constant from the other six sets over '
    'plain MoGe-2, camera unknown.', src=iv('M705.2'))
add('M706.2', r3(iv('M706.2')['point']), ITV_M + CUT_M + ' Row 3: .0407 over MoGe-2, true camera.', src=iv('M706.2'))
add('M707.2', r3(iv('M707.2')['point']), ITV_M + WHOLE_M + ' Row 4: .0407 over MoGe-2, true camera, whole.',
    src=iv('M707.2'))
add('M707.4', r3(iv('M707.4')['point']), ITV_M + WHOLE_M + ' Row 4 with HAMMER left out (six sets).', src=iv('M707.4'),
    note='Word: 90%% interval %s inside +-5 (M699.9) -> within 5%%.' % [round(iv('M699.9')['lo'], 2),
                                                                     round(iv('M699.9')['hi'], 2)])
add('M699.9', r3(iv('M699.9')['point']), ITV_M.replace('95% (or 90%)', '90% (5th-95th percentile)') + WHOLE_M +
    ' Row 4 with HAMMER left out: 90% interval.', src=iv('M699.9'),
    ambiguity='The text says "row 4" without naming HAMMER; read as the HAMMER-left-out cell, the only "within 5%" '
    'entry of row 4.')
add('M708.4', r3(iv('M708.4')['point']), ITV_M + WHOLE_M + CUT_M + ' Row 5: gain of .0407 (true camera) on whole minus on '
    'cut, points, same draws for both.', src=iv('M708.4'))
add('M708.5', r3(iv('M708.5')['point']), ITV_M + ' Row 5 with KITTI left out (six sets).', src=iv('M708.5'))
add('M711.2', r3(iv('M711.2')['point']), ITV_M + CUT_M + ' FoundationGeo-1.1 over MoGe-2+.0407, camera unknown, ETH3D '
    'left out.', src=iv('M711.2'))
add('M711.3', r3(iv('M711.3')['point']), ITV_M + CUT_M + ' Depth Pro 2 largest (depthpro2_h) over MoGe-2+.0407, camera '
    'unknown, KITTI left out.', src=iv('M711.3'),
    ambiguity='"Depth Pro 2 (largest)" read as run depthpro2_h, "Depth Pro 2 L" as depthpro2 (suffix-free name = L, as '
    'for moge2, unik3d, unidepth_v2).', note='At my rules-scheme base seed (10,000 draws) the lower end is -.03; over '
    'the 20 further seeds it is above 0 in 19 of 20.')
add('M713.2', r3(iv('M713.2')['point']), ITV_M + OWN_M + CUT_M + ' UniK3D-L with own constant over MoGe-2 with own '
    'constant, camera unknown.', src=iv('M713.2'),
    note='Rules-scheme seed 20261223 at 10,000 draws: [%.2f, %.2f].' % tuple(iv('M713.2')['rules_seed_10000']))
add('M714.2', r3(iv('M714.2')['point']), ITV_M + CUT_M + ' Depth Pro 2 largest over MoGe-2, true camera, KITTI left '
    'out.', src=iv('M714.2'))
add('M715.2', r3(iv('M715.2')['point']), ITV_M + CUT_M + ' Depth Pro 2 largest over MoGe-2, true camera, 7 sets.',
    src=iv('M715.2'))
add('M718.2', r3(iv('M718.2')['point']), ITV_M + WHOLE_M + ' MetricAnything over MoGe-2, camera unknown, whole.',
    src=iv('M718.2'))
add('M699.11', r3(iv('M699.11')['point']), ITV_M.replace('95% (or 90%)', '90% (5th-95th percentile)') + WHOLE_M +
    CUT_M + ' Row 20: change (whole minus cut) of UniK3D-L\'s gain over MoGe-2, camera unknown, points.',
    src=iv('M699.11'))

# ---------------- other-photo points
add('M704.3', r3(rows['1']['other']['points']['c']), 'Point at the data: .0407 over MoGe-2, camera unknown, whole '
    'photos, 7 sets; word on whole: %s.' % rows['1']['other']['word'] + WHOLE_M)
add('M705.3', r3(rows['2']['other']['points']['c']), 'Point: MoGe-2 + constant fitted on the whole photos of the other '
    'six sets (DIODE published) over plain MoGe-2, camera unknown, whole; word: %s.' % rows['2']['other']['word'] +
    OWN_M + WHOLE_M, ambiguity='Constants fitted on whole-photo errors of the other sets (not stated; the natural '
    'reading of "the same on whole photos").')
add('M713.3', r3(rows['9']['other']['points']['c']), 'Point: UniK3D-L with own constant over MoGe-2 with own constant, '
    'both fitted on whole photos of the other six sets, camera unknown; word: %s.' % rows['9']['other']['word'] +
    OWN_M + WHOLE_M, ambiguity='Constants fitted on whole-photo errors (not stated).')
add('M718.3', r3(rows['13']['other']['points']['c']), 'Point: MetricAnything over MoGe-2, camera unknown, cut photos '
    '(published), 7 sets; word: %s.' % rows['13']['other']['word'] + CUT_M)

# ---------------- over sets
ovamb = ('Primary (decided before comparing): arithmetic mean of the seven per-set % gains 100(1 - A_s/B_s), t interval '
         'mean +- t(.975, 6) sd/sqrt 7. Alternative: d_s = ln(A_s/B_s), t interval of the mean, reported as '
         '100(1 - exp(.)) - the paper\'s "their ratios count equally" / "typical gain"; this reading is the one written in '
         'the pre-run rules of X29b (R4), which I read only after my first comparison with the printed values.')
amb_all.append('Over-sets values (M704.5, M705.5, M706.4, M707.6, M718.5): ' + ovamb)
for id_, r, extra in (('M704.5', '1', CUT_M), ('M705.5', '2', OWN_M + CUT_M), ('M706.4', '3', CUT_M),
                      ('M707.6', '4', WHOLE_M), ('M718.5', '13', WHOLE_M)):
    P = OV[r]['c']['P']
    L = OV[r]['c']['L']
    add(id_, r3(P[0]), 'Over sets, row %s: per-set scores at the data (places equal in a set), per-set gains %s; '
        't interval with 6 df (no redraw).' % (r, OV[r]['c']['per_set_gain']) + extra,
        ambiguity=ovamb, lo=r3(P[1]), hi=r3(P[2]), exact=False,
        alternatives=[{'label': 'mean ln ratio, as 100(1-exp)', 'point': r3(L[0]), 'lo': r3(L[1]), 'hi': r3(L[2])}])


def lead_count(r, leads):
    P = sum(1 for m in leads if OV[r][m]['P'][3] == 'ahead')
    L = sum(1 for m in leads if OV[r][m]['L'][3] == 'ahead')
    return P, L


for id_, r in (('M710.w3', '6'), ('M711.w3', '7'), ('M712.w2', '8'), ('M717.w3', '12')):
    leads = rows[r]['base_word']
    P, L = lead_count(r, leads)
    add(id_, P, 'Row %s: of its leads at base %s, the number whose over-sets t interval (6 df) lies above 0.' % (r, leads),
        ambiguity='Over-sets estimand: arithmetic mean of per-set gains (primary); log-ratio reading in alternatives.',
        alternatives=[{'label': 'mean ln ratio reading', 'point': L}])

# ---------------- claim counts
def nahead(word):
    return len(word)


add('M710.w1', nahead(rows['6']['base_word']), 'Row 6: runs of the 18 with 95%% interval above 0 over MoGe-2, camera '
    'unknown, cut, 7 sets (base draws): %s.' % rows['6']['base_word'] + CUT_M,
    note='Same five in all 20 further seeds (row 6 given by %d of 20).' % nB[6])
add('M710.w2', nahead(rows['6']['loo']['KITTI']['word']), 'Row 6 with KITTI left out: runs still ahead: %s. '
    'Other cells: iBims-1 %s, HAMMER %s, DIODE %s.' % (rows['6']['loo']['KITTI']['word'],
                                                      rows['6']['loo']['iBims-1']['word'],
                                                      rows['6']['loo']['HAMMER']['word'],
                                                      rows['6']['loo']['DIODE']['word']),
    note='KITTI-left-out word the same in all 20 further seeds: %s.' % (
        len(set(tuple(Bd[s]['noKITTI']['6']['word']) for s in seedsB)) == 1))
add('M711.w1', nahead(rows['7']['base_word']), 'Row 7: runs ahead of MoGe-2+.0407, camera unknown, cut: %s.' %
    rows['7']['base_word'] + CUT_M)
k7 = rows['7']['loo']['KITTI']['word']
n7 = sum(1 for s in seedsB if len(Bd[s]['noKITTI']['7']['word']) == 2)
n7d = sum(1 for s in seedsD if len(Dd[s]['7noKITTI']['word']) == 2)
amb7 = ('Edge cell: at my base draws Depth Pro 2 largest without KITTI has lower end -.03 (not ahead), so the count is '
        '1; it is ahead in %d of the 20 further seeds and in %d of 100 independent seeds (10,000 draws each), and the '
        '10-seed x 1,000 mean lower end is %.2f (M711.3).' % (n7, n7d, iv('M711.3')['lo']))
amb_all.append('M711.w2: ' + amb7)
add('M711.w2', nahead(k7), 'Row 7 with KITTI left out: runs ahead of MoGe-2+.0407: %s (base draws).' % k7 + ' ' + DRAWS_M,
    ambiguity=amb7, alternatives=[{'label': 'majority of 20 further seeds', 'point': 2 if n7 > 10 else 1},
                                  {'label': 'class from 10-seed mean ends', 'point': 2 if iv('M711.3')['lo'] > 0 else 1}])
add('M712.w1', nahead(rows['8']['base_word']), 'Row 8: runs (UniK3D-L excluded, row 9) ahead of MoGe-2 when each has '
    'its own constant fitted on the other six sets, again in every draw: %s. Without KITTI %s, ETH3D %s, iBims-1 %s.' % (
        rows['8']['base_word'], rows['8']['loo']['KITTI']['word'], rows['8']['loo']['ETH3D']['word'],
        rows['8']['loo']['iBims-1']['word']) + OWN_M + CUT_M)
add('M714.w1', nahead(rows['10']['base_word']), 'Row 10: runs of the 18 ahead of MoGe-2 with the true camera, cut, '
    '7 sets: %s.' % rows['10']['base_word'] + CUT_M)
rerun_leads = [m for m in rows['6']['base_word'] if m in ('metricanything_pointmap', 'unik3d', 'foundationgeo',
                                                          'unidepth_v2')]
add('M717.w1', len(rerun_leads), 'Leads of row 6 (cut, camera unknown) among the four models run again on whole photos: '
    '%s. On whole photos ahead: %s (row 12).' % (rerun_leads, rows['12']['base_word']))
add('M717.w2', nahead(rows['12']['other']['word']), 'Row 12 on cut photos: of the three, ahead of MoGe-2: %s.' %
    rows['12']['other']['word'] + CUT_M)

# ---------------- draws counts
dcount = {'M704.4': 1, 'M705.4': 2, 'M706.3': 3, 'M707.5': 4, 'M708.6': 5, 'M710.2': 6, 'M711.4': 7, 'M712.3': 8,
          'M714.4': 10, 'M715.4': 11, 'M717.2': 12, 'M718.4': 13}
pD = {r: sum(Dd[s][str(r)]['eq_stmt'] for s in seedsD) for r in (9, 12, 15)}
for id_, r in dcount.items():
    alts = None
    amb_d = ''
    if r == 12:
        amb_d = ('Random count at the edge (UniK3D-L whole, camera unknown); with 100 independent seeds of 10,000 draws '
                 'the share giving {MetricAnything} alone is %d/100.' % pD[12])
        alts = [{'label': 'expected count 20 x share over 100 independent seeds', 'point': round(20 * pD[12] / 100, 1)}]
    add(id_, nB[r], 'Row %d: of the 20 further sets of draws (seeds 1000..1019), the number whose word equals the '
        'statement\'s word (%s).' % (r, rows[str(r)]['stmt']) + ' ' + DRAWS_M, ambiguity=amb_d, alternatives=alts)
n9 = sum(1 for s in seedsB if Bd[s]['rows']['9']['classes']['c'] == 'not shown')
add('M713.4', n9, 'Row 9 (UniK3D-L, own constants, cut, camera unknown): of the 20 further sets of draws, the number '
    'giving "not shown" (constants refitted in every draw).' + ' ' + DRAWS_M,
    ambiguity='Random count at the edge; with 100 independent seeds of 10,000 draws the share giving "not shown" is '
    '%d/100.' % pD[9],
    alternatives=[{'label': 'expected count 20 x share over 100 independent seeds', 'point': round(20 * pD[9] / 100, 1)}])

order = json.load(open(OUT + '../TASKS.json'))['N6_S9_text']
byid = {it['id']: it for it in items}
missing = [i for i in order if i not in byid]
extra = [i for i in byid if i not in order]
assert not missing and not extra, (missing, extra)
final_items = [byid[i] for i in order]
ret = {
    'group': 'N6_S9_text',
    'task': 'N6_S9_text',
    'items': final_items,
    'files_read': [],
    'ambiguities': amb_all,
    'notes': '',
}
json.dump(ret, open(OUT + 'items_draft.json', 'w'), indent=1, ensure_ascii=False)
for it in final_items:
    print(it['id'], it['point'], it.get('lo'), it.get('hi'), it.get('lo_sd'), it.get('hi_sd'),
          [(a['label'][:30], a.get('point')) for a in it.get('alternatives', [])])
