"""Assemble recomputed.json for G07_network from the out_*.json files of this folder."""
import json
import math

H = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/recompute/G07_network/'
B = json.load(open(H + 'out_bench.json'))
G = json.load(open(H + 'out_gate.json'))
L = json.load(open(H + 'out_lobo.json'))
LR = json.load(open(H + 'out_lobo_drop_refit.json'))
S = json.load(open(H + 'out_small.json'))
C = json.load(open(H + 'out_counts.json'))
K = json.load(open(H + 'out_constant.json'))

r4 = lambda x: None if x is None else round(float(x), 4)

AMB_SEEDS = ('Paper does not say how the three random starts are combined; primary = per photo the mean over '
             'starts of |e| (R4_final PROTOCOL Amendment 2: "mean of |e| over seeds, not |mean e|").')
AMB_PREP = ('Paper (S4) says benchmark photos were prepared like the training photos; primary = panel/ '
            '(PROTOCOL Amendment 5: deciding input), alternative panel_orig/.')
AMB_K = ('Fit criterion of .0407 not stated; primary = argmin of the weighted mean |e+k| (weighted median of -e) over the '
         '165 stop places, families equal (7 incl. CARLA), places equal, full views (v=0).')
AMB_REFIT = 'Paper does not say whether the constant is refitted inside each redraw; primary = fitted once (fixed), alternative = refitted per draw.'
AMB_FIORD = ('Paper does not call the S3 FIORD interval exact (only Table 4 intervals are called exact); primary = random '
             'redraw (10 seeds x B=1000); exact enumeration of all 4^4 draws given in lo_alts/hi_alts.')

items = []


def add(id_, point, method, ambiguity='', lo=None, hi=None, lo_sd=None, hi_sd=None, n_seeds=None, Bn=None,
        alternatives=None, note='', exact=False, lo_alts=None, hi_alts=None, status='computed', cannot=''):
    it = dict(id=id_, status=status, point=r4(point) if point is not None else None, lo=r4(lo), hi=r4(hi),
              lo_sd=r4(lo_sd), hi_sd=r4(hi_sd), n_seeds=n_seeds, B=Bn, method=method, ambiguity=ambiguity,
              cannot_reason=cannot, exact_interval=exact, note=note)
    if alternatives:
        it['alternatives'] = alternatives
    if lo_alts:
        it['lo_alts'] = lo_alts
        it['hi_alts'] = hi_alts
    items.append(it)


def gainrow(id_, r, method, amb='', alts=None, note='', sign=1):
    if 'lo' in r:
        if sign == 1:
            add(id_, r['point'], method, amb, r['lo'], r['hi'], r['lo_sd'], r['hi_sd'], r['n_seeds'], r['B'], alts, note)
        else:
            add(id_, -r['point'], method, amb, -r['hi'], -r['lo'], r['hi_sd'], r['lo_sd'], r['n_seeds'], r['B'], alts, note)
    else:
        add(id_, sign * r['point'], method, amb, alternatives=alts, note=note)


A = B['alternatives']
BASE = ('Per photo e stored in results/r4_C1/runs/b*/panel/<set>.jsonl (e_old = own MoGe-2 run, identical in all files; '
        'e_new = trained network). A = mean over sets of mean over places of mean over photos |e|; gain = 100(1 - A_model/A_ref). '
        'Places of 3.1: NYUv2 id//8, DDAD frame//80, DIODE scan, iBims-1 photo, HAMMER scene number, KITTI drive, ETH3D scene; '
        'ZEDD photo, RELLIS-3D and FIORD stored scene (counts equal Table 4). Interval: places redrawn within each set, same draw '
        'for both models, percentile 2.5/97.5, 10 seeds x B=1000, mean (sd) over seeds.')
k_pt = K['primary_l1_v0_7fam'][0]
kalts = [dict(label='6 families (CARLA left out)', point=r4(K['alt_l1_v0_6fam_noCARLA'][0])),
         dict(label='full and cropped views (v=0,1)', point=r4(K['alt_l1_v01_7fam'][0])),
         dict(label='MetricScenes photo/video as two groups (8 groups)', point=r4(K['alt_l1_v0_8groups_MSsplit'][0])),
         dict(label='k = -(weighted mean of e)', point=r4(K['alt_negwmean_v0_7fam'][0])),
         dict(label='k = -(plain median of e over views)', point=r4(K['alt_negmedian_plain_v0'][0])),
         dict(label='k = -(plain mean of e over views)', point=r4(K['alt_negmean_plain_v0'][0]))]
KM = ('MoGe-2 errors at reduced setting, e_old in results/r4_C1/runs/b0/gate.jsonl, role "stop" (165 places: '
      '(part, scene) pairs over 7 families). k = argmin sum_i w_i |e_i + k| with w = 1/(7 * n_places(family) * n_views(place)), '
      'full views v=0 (v=0 reproduces the step-0 stop errors in log.jsonl, so v=0 are the full views); computed as weighted median of -e.')

# ---------------- section 5.4 and constant ----------------
pub7 = L['pub_lobo_7']
lobo_alts = [dict(label='constants refitted inside each draw (interval only)', point=r4(pub7['point']),
                  lo=r4(L['alt_pub_lobo_7_refit']['lo']), hi=r4(L['alt_pub_lobo_7_refit']['hi'])),
             dict(label='own MoGe-2 run instead of published', point=r4(L['alt_own_lobo_7']['point']),
                  lo=r4(L['alt_own_lobo_7']['lo']), hi=r4(L['alt_own_lobo_7']['hi']))]
LOBO_M = ('Published MoGe-2 run (errors_44runs.npz, run "moge2", unknown camera, 4,325 photos). For each held-out set h, '
          'k_h = argmin of the weighted mean |e+k| over the other sets (sets equal, places equal, photos equal); MoGe-2 on h gets '
          'e+k_h; gain of the corrected run over plain MoGe-2, standard weighting, places of 3.1 (recomputed from file names; '
          'counts equal Table 4). Interval: places redrawn within sets, constants fixed, 10 seeds x B=1000.')
gainrow('L16.5', pub7, LOBO_M, 'Fit criterion of the per-fold constant not stated (primary weighted L1, same as .0407). ' + AMB_REFIT, lobo_alts,
        note='Duplicate of L261.7. Fold constants: ' + json.dumps({k: round(v, 4) for k, v in pub7['constants'].items()}))
add('L261.1', k_pt, KM, AMB_K, alternatives=kalts, note='Weighted mean |e+k| at optimum %.4f.' % K['primary_l1_v0_7fam'][3])
add('L261.2', 100 * (math.exp(0.0407) - 1), 'Arithmetic: 100*(exp(.0407)-1) % (printed "about 4%").', '')
add('L261.3', C['stop_places'], 'Count of distinct (part, scene) places with role "stop" in results/r4_C1/runs/b0/gate.jsonl (same in b1, b2); 7 families incl. CARLA (1).', '')
gainrow('L261.4', B['k1_over_moge_7'], 'MoGe-2+.0407 (|e_old+.0407|) over own MoGe-2, seven benchmarks. ' + BASE)
gainrow('L261.5', B['k1_over_moge_ETH3D'], 'MoGe-2+.0407 over own MoGe-2, ETH3D only (10 places). ' + BASE, note='Duplicate of L485.3. Smallest of the seven per-set gains.')
gainrow('L261.6', B['k1_over_moge_KITTI'], 'MoGe-2+.0407 over own MoGe-2, KITTI only (28 places). ' + BASE, note='Duplicate of L485.2. Largest of the seven per-set gains.')
gainrow('L261.7', pub7, LOBO_M, 'Fit criterion of the per-fold constant not stated (primary weighted L1, same as .0407). ' + AMB_REFIT, lobo_alts,
        note='Fold constants: ' + json.dumps({k: round(v, 4) for k, v in pub7['constants'].items()}))
add('L261.8', k_pt, KM, AMB_K, note='Duplicate of L261.1.')
pnd = L['pub_lobo_noDIODE']
gainrow('L261.10', pnd, LOBO_M.replace('the other sets', 'the other five sets') + ' Six sets without DIODE.',
        'Run not named in the sentence; primary = published run (continues the published-run sentence). ' + AMB_REFIT,
        [dict(label='constants refitted inside each draw (interval only)', point=r4(pnd['point']), lo=r4(L['alt_pub_lobo_noDIODE_refit']['lo']), hi=r4(L['alt_pub_lobo_noDIODE_refit']['hi'])),
         dict(label='own MoGe-2 run', point=r4(L['alt_own_lobo_noDIODE']['point']), lo=r4(L['alt_own_lobo_noDIODE']['lo']), hi=r4(L['alt_own_lobo_noDIODE']['hi']))])
add('L261.11', k_pt, KM, AMB_K, note='Duplicate of L261.1.')
pk = L['pub_k0407_noDIODE']
gainrow('L261.12', pk, 'Published MoGe-2 run plus .0407 over published MoGe-2, six benchmarks without DIODE, standard weighting, places redrawn within sets (10 seeds x B=1000).',
        'Run not named in the sentence; primary = published run (contrast with ".0407 brings 7.9%" on the published run).',
        [dict(label='own MoGe-2 run', point=r4(L['alt_own_k0407_noDIODE']['point']), lo=r4(L['alt_own_k0407_noDIODE']['lo']), hi=r4(L['alt_own_k0407_noDIODE']['hi']))])
add('L261.13', k_pt, KM, AMB_K, note='Duplicate of L261.1.')
add('L261.w1', L['count_not_shown_other_than_DIODE'],
    'For each of the seven benchmarks X: drop X, run the leave-one-benchmark-out constant on the remaining six (each fitted on the other five), published run, '
    'interval as L261.7; count X other than DIODE whose interval includes 0 (mean lo over seeds <= 0). Sets not shown: ' + ', '.join(L['sets_not_shown']) + '.',
    AMB_REFIT, alternatives=[dict(label='constants refitted inside each draw', point=LR['count_not_shown_other_than_DIODE'])],
    note='Lower ends (fixed constants): ' + json.dumps({x: round(L['pub_lobo_drop_one'][x]['lo'], 3) for x in L['pub_lobo_drop_one']}))
add('L263.1', C['train_places_with_kept_view'],
    'Training places of the larger network: distinct (family part, scene) in the per-view training index copied from iLab '
    '(/freespace/local/$USER/train/c1/{ark,av2,ca,hs,ms1,ms2,pi,ta}/index.jsonl), minus places with role stop/gate in gate.jsonl, '
    'keeping places with at least one view that survives the drop rule of PROTOCOL Amendment 2 (al >= .25 or |e| >= 1 dropped; this rule reproduces exactly which held-out views are missing from gate.jsonl).',
    'Paper does not define how the training places were counted (e.g. before or after dropping views).',
    alternatives=[dict(label='all training-role places in the index, no drop', point=C['train_places_raw']),
                  dict(label='places with a kept full view (v=0)', point=C['train_places_with_kept_full_view'])],
    note='Per family (kept): ' + json.dumps(C['train_places_by_family_kept']) + '. Duplicate of L316.1.')
GATE_M = ('Check (role "gate") places of the training families in results/r4_C1/runs/b*/gate.jsonl; full views v=0 (PROTOCOL Amendment 2: gate uses full views); '
          'network error per view = mean over the three starts of |e_new|; MoGe-2 = |e_old| (reduced setting); views equal within place, places equal within family; '
          'places = (part, scene).')
add('L263.4', G['count_better_counted'], GATE_M + ' Count of the six counted families (all but CARLA, one check place) with gain > 0. Per-family gains: ' +
    json.dumps({f: round(v['point'], 2) for f, v in G['per_family'].items()}), AMB_SEEDS,
    alternatives=[dict(label='seed combination ' + c, point=sum(1 for f, v in G['alt_seed_comb'][c].items() if f != 'CARLA' and v > 0)) for c in G['alt_seed_comb']] +
    [dict(label='full and cropped views', point=sum(1 for f, v in G['alt_both_views'].items() if f != 'CARLA' and v > 0))],
    note='Duplicate of L473.3.')
gainrow('L263.6', B['net_over_moge_7'], 'Trained network over own MoGe-2, seven benchmarks. ' + BASE, AMB_SEEDS + ' ' + AMB_PREP,
        [dict(label='|mean e over starts|', point=r4(A['net_absmean_over_moge_7']['point'])),
         dict(label='start b0 alone', point=r4(A['net_s0_over_moge_7']['point'])),
         dict(label='start b1 alone', point=r4(A['net_s1_over_moge_7']['point'])),
         dict(label='start b2 alone', point=r4(A['net_s2_over_moge_7']['point'])),
         dict(label='panel_orig (original photos)', point=r4(A['orig_net_over_moge_7']['point']))], note='Duplicate of L474.3.')
net_k1_alts = [dict(label='|mean e over starts|', point=r4(A['net_absmean_over_k1_7']['point'])),
               dict(label='start b0 alone', point=r4(A['net_s0_over_k1_7']['point'])),
               dict(label='start b1 alone', point=r4(A['net_s1_over_k1_7']['point'])),
               dict(label='start b2 alone', point=r4(A['net_s2_over_k1_7']['point'])),
               dict(label='panel_orig (original photos)', point=r4(A['orig_net_over_k1_7']['point']))]
gainrow('L263.7', B['net_over_k1_7'], 'Trained network over own MoGe-2 plus .0407, seven benchmarks. ' + BASE, AMB_SEEDS + ' ' + AMB_PREP, net_k1_alts, note='Duplicate of L475.2.')
add('L263.w1', C['n_families'], 'Distinct families in the training index and in gate.jsonl: ' + ', '.join(C['families']) + ' (MetricScenes photo and video parts are one family).', '')
cond1 = G['count_better_counted'] >= 5
cond2 = B['net_over_moge_7']['point'] >= 8 and B['net_over_moge_7']['lo'] > 0
cond3 = B['net_over_k1_7']['lo'] > 0 and B['net_over_k2_7']['lo'] > 0
add('L263.w3', int(cond1) + int(cond2) + int(cond3),
    'Conditions of Table S1 evaluated on recomputed values: (1) %d of 6 families better (>=5: %s); (2) %.2f%% [%.2f, %.2f] (>=8 and lo>0: %s); (3) over .0407 lo %.2f, over .0469 lo %.2f (both >0: %s).' % (
        G['count_better_counted'], cond1, B['net_over_moge_7']['point'], B['net_over_moge_7']['lo'], B['net_over_moge_7']['hi'], cond2,
        B['net_over_k1_7']['lo'], B['net_over_k2_7']['lo'], cond3), AMB_SEEDS)
gainrow('L265.1', B['net_over_moge_noKITTI'], 'Trained network over own MoGe-2, six benchmarks without KITTI. ' + BASE, AMB_SEEDS + ' ' + AMB_PREP,
        [dict(label='panel_orig', point=r4(A['orig_net_over_moge_noKITTI']['point']))])
gainrow('L265.2', B['k1_over_moge_noKITTI'], 'MoGe-2+.0407 over own MoGe-2, six benchmarks without KITTI (point). ' + BASE, note='Duplicate of L485.9.')
gainrow('L265.3', B['net_over_k1_noKITTI'], 'Trained network over own MoGe-2 plus .0407, six benchmarks without KITTI. ' + BASE, AMB_SEEDS + ' ' + AMB_PREP)
gainrow('L265.4', B['net_over_moge_ZEDD'], 'Trained network over own MoGe-2 on ZEDD (46 places = photos). ' + BASE, AMB_SEEDS + ' ' + AMB_PREP,
        [dict(label='panel_orig', point=r4(A['orig_net_over_moge_ZEDD']['point']))], note='Duplicate of L493.1.')
fr = B['net_over_moge_FIORD']
gainrow('L265.5', fr, 'Trained network over own MoGe-2 on FIORD (4 places). ' + BASE, AMB_SEEDS + ' ' + AMB_PREP + ' ' + AMB_FIORD,
        [dict(label='exact enumeration (all methods equal)', point=r4(fr['point']), lo=r4(fr['exact']['linear'][0]), hi=r4(fr['exact']['linear'][1])),
         dict(label='panel_orig', point=r4(A['orig_net_over_moge_FIORD']['point']))], note='Duplicate of L493.3.')
nk = B['net_over_k1_7']
add('L265.6', nk['hi'], 'Upper end of the interval of L263.7/L475.2 (mean over 10 seeds x B=1000).', AMB_SEEDS,
    hi=nk['hi'], hi_sd=nk['hi_sd'], n_seeds=10, Bn=1000,
    note='This row is an interval end: sd over seeds %.3f, so the interval-end tolerance applies.' % nk['hi_sd'])
add('L265.w1', 7.6 / 11.1, 'Arithmetic from the printed numbers: 7.6/11.1 (constant gain / network gain) = .685 (printed "about two thirds").', '',
    alternatives=[dict(label='from recomputed values', point=r4(B['k1_over_moge_7']['point'] / B['net_over_moge_7']['point']))])
add('L265.w2', C['n_leaks'], 'Number of leak lists in results/r4_C1/leaks.json (ARKitScenes_poster_views, Argoverse2_within_30m).', '')
add('L267.w1', 3, 'Stage-1 records exist for exactly three sources in results/r4_B/: b1 (inserted person or door), b2 (comparisons; Molmo3 and Qwen runs = one source), '
    'b3 (real objects with language-model sizes); no later-stage record exists for any of them, so all three stopped at the first check.',
    'Only the count of tested sources and the absence of later-stage records were checked; the Stage-1 stop statistics (sd ratio, correlation) were not recomputed because the per-photo ensemble errors of that panel are not stored with the records. Coverage from the records: B1 55/100, B2 98/100 (Qwen 100/100), B3 32/100.',
    note='Partial check (count of sources, not the stop rule).')
gainrow('L285.6', B['k1_over_moge_7'], 'As L261.4 (point). ' + BASE, note='Duplicate of L485.8.')
gainrow('L294.7', B['k1_over_moge_NYUv2'], 'MoGe-2+.0407 over own MoGe-2 on NYUv2 (157 places). ' + BASE, note='Duplicate of L485.1.')
gainrow('L294.8', B['k1_over_moge_ETH3D'], 'MoGe-2+.0407 over own MoGe-2 on ETH3D. ' + BASE, note='Duplicate of L485.3.')
# ---------------- Table 6 ----------------
add('L315.1', C['blockD_train_places'], 'R2 PROTOCOL Amendment 4: 453 ARKitScenes visits + 396 Argoverse 2 logs = 849 (the C1 training index on iLab holds 453 ARKitScenes and 396 Argoverse 2 places in all, consistent).', '')
SM = ('Small size network (Block D) per-photo records copied from iLab /common/users/$USER/vo/blockD.tar (results/blockD/s0,s1,s2/<set>.jsonl; e_old = own MoGe-2, same as panel). '
      'Worse % = -gain = 100(A_net/A_MoGe2 - 1); network per photo = mean over 3 starts of |e_new|; places = the scene field stored in the records '
      '(NYUv2 654, KITTI 28, ETH3D 10, iBims-1 100, DDAD 905, DIODE 6, HAMMER 29); photos equal within place, places within set, sets equal; '
      'interval: those places redrawn within sets, 10 seeds x B=1000.')
sp = S['primary_7']
add('L315.2', sp['worse'], SM, 'The "older, finer" places are not defined in the paper; primary = scene field stored in the Block D records. ' + AMB_SEEDS,
    sp['lo'], sp['hi'], sp['lo_sd'], sp['hi_sd'], 10, 1000,
    alternatives=[dict(label='section 3.1 places', point=r4(S['alt_sec31_places_7']['worse']), lo=r4(S['alt_sec31_places_7']['lo']), hi=r4(S['alt_sec31_places_7']['hi'])),
                  dict(label='photos equal within set, stored scenes redrawn', point=r4(S['alt_photos_equal_scene_redraw_7']['worse']), lo=r4(S['alt_photos_equal_scene_redraw_7']['lo']), hi=r4(S['alt_photos_equal_scene_redraw_7']['hi'])),
                  dict(label='|mean e over starts|', point=r4(S['alt_seedcomb_absmean_7']['worse']))],
    note='Sign: positive = worse than MoGe-2, as printed.')
add('L315.3', S['primary_noDIODE']['worse'], SM.replace('interval: those places redrawn within sets, 10 seeds x B=1000.', '') + ' Six sets without DIODE.',
    'As L315.2.', alternatives=[dict(label='section 3.1 places', point=r4(S['alt_sec31_places_noDIODE']['worse'])),
                                dict(label='photos equal within set', point=r4(S['alt_photos_equal_noDIODE']['worse'])),
                                dict(label='|mean e over starts|', point=r4(S['alt_seedcomb_absmean_noDIODE']['worse']))],
    note='Sign: positive = worse, as printed.')
add('L316.1', C['train_places_with_kept_view'], 'As L263.1.', 'As L263.1.',
    alternatives=[dict(label='no drop', point=C['train_places_raw']), dict(label='kept full view', point=C['train_places_with_kept_full_view'])])
add('L316.w1', 3 - (int(cond1) + int(cond2) + int(cond3)), 'Number of the three Table S1 conditions not met, from recomputed values (see L263.w3).', AMB_SEEDS)
# ---------------- Table S1 and S3 text ----------------
add('L473.3', G['count_better_counted'], GATE_M + ' Count of six counted families with gain > 0 (point values).', AMB_SEEDS, note='Hypersim is the family that fails.')
add('L473.4', len(G['counted_families']), 'Training families with more than one check place (CARLA has one): ' + ', '.join(G['counted_families']) + '.', '')
gainrow('L474.3', B['net_over_moge_7'], 'As L263.6. ' + BASE, AMB_SEEDS + ' ' + AMB_PREP)
gainrow('L475.2', B['net_over_k1_7'], 'As L263.7. ' + BASE, AMB_SEEDS + ' ' + AMB_PREP, net_k1_alts)
gainrow('L475.3', B['net_over_k2_7'], 'Trained network over own MoGe-2 plus .0469 (the printed second constant, used as given), seven benchmarks. ' + BASE,
        AMB_SEEDS + ' ' + AMB_PREP, [dict(label='panel_orig', point=r4(A['orig_net_over_k2_7']['point']))],
        note='Uses the printed .0469; its own fit could not be recomputed (L478.2).')
add('L478.1', k_pt, KM, AMB_K, note='Duplicate of L261.1.')
add('L478.2', None, '', '', status='cannot',
    cannot='Needs MoGe-2 errors at its normal setting at the 165 stop places (and the unexplained estimate for ARKitScenes and Argoverse 2). '
           'Only reduced-setting errors are stored: e_old in results/r4_C1/runs/*/gate.jsonl and the field e of the iLab training index '
           '(/freespace/local/$USER/train/c1/*/index.jsonl) are identical to each other. Looked in results/r4_C1/, results/r4_C2/ (names only), iLab train/c1 and runs/.')
add('L478.3', None, '', '', status='cannot',
    cannot='Needs the 12 fixed input shapes and the rule that assigns a view or benchmark photo to one (defined in code, not readable under the blindness rules) '
           'and the per-sample draws of training (sampling weights); the index stores only each view size after shrinking (hw).')
sh = C['share_views_left_out_pct']
prim_f = C['families_with_left_out_gate_v0']
add('L478.4', min(sh[f]['gate_v0'] for f in prim_f),
    'Share (%) of full views (v=0) at check places dropped by the PROTOCOL Amendment 2 rule (al>=.25 or |e|>=1), per family, from the iLab index joined with gate.jsonl roles; '
    'lowest share among families with any view left out: ' + json.dumps({f: round(sh[f]['gate_v0'], 2) for f in prim_f}),
    'Paper does not say which views (full only or with crops), which held-out places (check only, or with stop places) or whether CARLA is included; primary = check places, full views, all seven families.',
    alternatives=[dict(label='six counted families only', point=r4(min(sh[f]['gate_v0'] for f in C['families_with_left_out_counted_gate_v0']))),
                  dict(label='all views (full+crop) at check places, six counted families, families >1%', point=r4(min(sh[f]['gate_all'] for f in C['families_with_left_out_counted_gate_all'] if sh[f]['gate_all'] > 1))),
                  dict(label='share of all views of the family (all roles), families >5%', point=r4(min(v['all_views_all_roles'] for v in sh.values() if v['all_views_all_roles'] > 5)))])
add('L478.5', max(sh[f]['gate_v0'] for f in prim_f), 'As L478.4, highest share.', 'As L478.4.',
    alternatives=[dict(label='six counted families only', point=r4(max(sh[f]['gate_v0'] for f in C['families_with_left_out_counted_gate_v0']))),
                  dict(label='all views at check places', point=r4(max(sh[f]['gate_all'] for f in C['families_with_left_out_gate_all']))),
                  dict(label='share of all views of the family (all roles)', point=r4(max(v['all_views_all_roles'] for v in sh.values())))])
hy = G['per_family']['Hypersim']
add('L478.9', -hy['point'], GATE_M + ' Hypersim (21 check places). Printed as % worse: worse = -gain; interval ends converted to the worse sign; interval: places redrawn (10 seeds x B=1000).',
    AMB_SEEDS, -hy['hi'], -hy['lo'], hy['hi_sd'], hy['lo_sd'], 10, 1000,
    alternatives=[dict(label='seed combination ' + c, point=r4(-G['alt_seed_comb'][c]['Hypersim'])) for c in G['alt_seed_comb']] +
    [dict(label='full and cropped views', point=r4(-G['alt_both_views']['Hypersim']))], note='Sign: positive = worse, as printed.')
ak = G['per_family']['ARKitScenes']
add('L478.11', ak['point'], GATE_M + ' ARKitScenes (45 check places); interval: places redrawn (10 seeds x B=1000).', AMB_SEEDS,
    ak['lo'], ak['hi'], ak['lo_sd'], ak['hi_sd'], 10, 1000,
    alternatives=[dict(label='seed combination ' + c, point=r4(G['alt_seed_comb'][c]['ARKitScenes'])) for c in G['alt_seed_comb']] +
    [dict(label='full and cropped views', point=r4(G['alt_both_views']['ARKitScenes']))])
add('L478.12', C['av2_near_gate_drives'], 'Number of Argoverse 2 check drives listed in results/r4_C1/leaks.json Argoverse2_within_30m.gate (all 23 are check drives of gate.jsonl). Not recomputed from positions (no poses stored).', '')
add('L478.13', C['av2_gate_drives'], 'Distinct Argoverse 2 places with role "gate" in gate.jsonl.', '')
add('L478.15', G['count_better_counted_clean'], GATE_M + ' After removing the 24 ARKitScenes check views (frame ids) listed as poster views in leaks.json and the 23 Argoverse 2 check drives within 30 m: count of six families with gain > 0.',
    'Paper does not say whether the poster leak removes views or whole homes; primary = listed views (PROTOCOL Amendment 6: "without those views and drives").',
    alternatives=[dict(label='remove the 17 homes that show a poster', point=G['count_better_counted_clean'] if G['alt_clean_ARK_homes']['point'] > 0 else G['count_better_counted_clean'] - 1)])
add('L478.16', len(G['counted_families']), 'As L473.4.', '')
akc = G['clean']['ARKitScenes']
add('L478.17', akc['point'], GATE_M + ' ARKitScenes without the 24 poster views of leaks.json (153 views, 45 places); interval: places redrawn (10 seeds x B=1000).',
    'Poster leak removed as views (primary) or homes (alternative). ' + AMB_SEEDS, akc['lo'], akc['hi'], akc['lo_sd'], akc['hi_sd'], 10, 1000,
    alternatives=[dict(label='remove the 17 homes with a poster view', point=r4(G['alt_clean_ARK_homes']['point']), lo=r4(G['alt_clean_ARK_homes']['lo']), hi=r4(G['alt_clean_ARK_homes']['hi']))])
add('L478.w1', C['gate_places_by_family']['CARLA'], 'Distinct CARLA places with role "gate" in gate.jsonl.', '')
add('L478.w2', len(prim_f), 'Number of families whose check places lose full views to the drop rule (see L478.4): ' + ', '.join(prim_f) + '.',
    'As L478.4 (CARLA loses 1 of 250 full views).',
    alternatives=[dict(label='six counted families only', point=len(C['families_with_left_out_counted_gate_v0'])),
                  dict(label='all views at check places', point=len(C['families_with_left_out_gate_all'])),
                  dict(label='families with >5% of all their views dropped', point=sum(1 for v in sh.values() if v['all_views_all_roles'] > 5))])
add('L478.w3', C['benchmark_photos_missing_total'], 'Photos of the published per-photo file (errors_44runs.npz, 4,325 photos of the seven benchmarks) missing from the panel files: ' + json.dumps(C['benchmark_photos_missing_from_panel']), '')
add('L478.w4', C['n_leaks'], 'As L265.w2.', '')
# ---------------- Table S2 ----------------
SETN = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
for i, s in enumerate(SETN):
    gainrow('L484.%d' % (i + 1), B['net_over_moge_' + s], 'Trained network over own MoGe-2 on %s (point). ' % s + BASE, AMB_SEEDS + ' ' + AMB_PREP,
            [dict(label='panel_orig', point=r4(A['orig_net_over_moge_' + s]['point'])),
             dict(label='|mean e over starts|', point=r4(A['absmean_net_over_moge_' + s]['point']))])
gainrow('L484.8', B['net_over_moge_7'], 'As L263.6 (point). ' + BASE, AMB_SEEDS + ' ' + AMB_PREP)
gainrow('L484.9', B['net_over_moge_noKITTI'], 'As L265.1 (point). ' + BASE, AMB_SEEDS + ' ' + AMB_PREP)
for i, s in enumerate(SETN):
    gainrow('L485.%d' % (i + 1), B['k1_over_moge_' + s], 'MoGe-2+.0407 over own MoGe-2 on %s (point). ' % s + BASE)
gainrow('L485.8', B['k1_over_moge_7'], 'As L261.4 (point). ' + BASE)
gainrow('L485.9', B['k1_over_moge_noKITTI'], 'MoGe-2+.0407 over own MoGe-2, six benchmarks without KITTI (point). ' + BASE)
# ---------------- Table S3 ----------------
for j, (m, r_) in enumerate([('net', 'moge'), ('net', 'k1'), ('k1', 'moge')]):
    for i, s in enumerate(['ZEDD', 'RELLIS-3D', 'FIORD']):
        rid = 'L49%d.%d' % (3 + j, i + 1)
        rr = B['%s_over_%s_%s' % (m, r_, s)]
        desc = {('net', 'moge'): 'Trained network over own MoGe-2', ('net', 'k1'): 'Trained network over own MoGe-2 plus .0407',
                ('k1', 'moge'): 'MoGe-2+.0407 over own MoGe-2'}[(m, r_)]
        amb = (AMB_SEEDS + ' ' + AMB_PREP) if m == 'net' else ''
        alts = []
        if m == 'net':
            alts.append(dict(label='panel_orig', point=r4(A['orig_net_over_%s_%s' % ('moge' if r_ == 'moge' else 'k1', s)]['point'])))
        lo_alts = hi_alts = None
        if 'exact' in rr:
            amb = (amb + ' ' + AMB_FIORD).strip()
            lo_alts = {k: r4(v[0]) for k, v in rr['exact'].items()}
            hi_alts = {k: r4(v[1]) for k, v in rr['exact'].items()}
            alts.append(dict(label='exact enumeration of all 256 draws (linear)', point=r4(rr['point']), lo=lo_alts['linear'], hi=hi_alts['linear']))
        add(rid, rr['point'], '%s on %s (%d places). ' % (desc, s, B['place_counts'][s]) + BASE, amb, rr['lo'], rr['hi'], rr['lo_sd'], rr['hi_sd'], 10, 1000,
            alternatives=alts or None, lo_alts=lo_alts, hi_alts=hi_alts,
            note='Exact alternatives in lo_alts/hi_alts are from all 4^4 ordered draws; primary interval is the random redraw.' if lo_alts else '')
# ---------------- S3 bullets ----------------
sg = G['slope_gate']
add('L499.3', sg['weighted_7fam'],
    'Applied correction a = mean over starts of e_new minus e_old (= the network ln size change), needed correction n = -e_old, at check places (gate, full views) of all seven training families. '
    'Within each family both are centred on their weighted family mean; slope = sum w a~ n~ / sum w n~^2 with w = paper weights (views within place, places within family, families equal).',
    'Unit, weighting, family set and regression form not stated; primary = weighted least squares of a on n with the paper weights, within-family centring, 7 families.',
    alternatives=[dict(label='six counted families', point=r4(sg['weighted_6fam'])), dict(label='unweighted per view', point=r4(sg['photo_unweighted_7fam'])),
                  dict(label='place means, unweighted', point=r4(sg['place_level_7fam'])), dict(label='full+crop views', point=r4(sg['weighted_7fam_both_views'])),
                  dict(label='stop places instead of check places', point=r4(G['slope_stop_weighted_7fam']))])
sb = B['slope_bench']
add('L499.4', sb['weighted'], 'As L499.3 on the seven benchmarks (own MoGe-2 at normal setting, panel/), within-set centring, paper weights (photos within place, places within set, sets equal).',
    'As L499.3.', alternatives=[dict(label='unweighted per photo', point=r4(sb['photo_unweighted'])), dict(label='place means, unweighted', point=r4(sb['place_level']))])
bk = B['bestk_over_moge_7']
add('L500.1', bk['point'], 'Best constant in hindsight: k = argmin of A(|e_old+k|) on the seven benchmarks (weighted median of -e with the paper weights) = %.4f; gain of MoGe-2+k over own MoGe-2. ' % B['best_k'] + BASE,
    'Fit criterion and refit-per-draw not stated; primary = weighted L1 fit (minimises the gain\'s own error measure), constant fixed in the redraws.',
    bk['lo'], bk['hi'], bk['lo_sd'], bk['hi_sd'], 10, 1000,
    alternatives=[dict(label='constant refitted inside each draw', point=r4(bk['point']), lo=r4(B['bestk_refit_per_draw']['lo']), hi=r4(B['bestk_refit_per_draw']['hi']))])
add('L522.1', k_pt, KM, AMB_K, note='Duplicate of L261.1.')

ids_task = json.load(open('/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/recompute/TASKS.json'))['G07_network']
got = [it['id'] for it in items]
assert sorted(got) == sorted(ids_task), (set(ids_task) - set(got), set(got) - set(ids_task))
order = {i: n for n, i in enumerate(ids_task)}
items.sort(key=lambda it: order[it['id']])
# rows printed without an interval keep only the point (except L265.6, an interval end); constants to 6 decimals
LST = {r['id']: r for r in json.load(open('/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/LIST.json'))['items']}
for it in items:
    pr = LST[it['id']]
    if pr['lo'] is None and pr['hi'] is None and it['id'] != 'L265.6' and it['lo'] is not None:
        it['note'] = (it['note'] + ' ' if it['note'] else '') + 'Interval of the same computation (not printed in this row): [%.4f, %.4f].' % (it['lo'], it['hi'])
        for f in ['lo', 'hi', 'lo_sd', 'hi_sd']:
            it[f] = None
        it['n_seeds'] = it['B'] = None
    if it['method'] == KM:
        it['point'] = round(k_pt, 6)

files_read = [
    'research_autonomy/reports/PAPER_DRAFT.md (lines 1-30, 67-125, 227-246, 255-320, 465-525)',
    'research_autonomy/audits/A1_replication/LIST.json (rows of G07_network)',
    'research_autonomy/audits/A1_replication/LIST.md (lines 1-36: Tolerances, Blindness)',
    'research_autonomy/audits/A1_replication/recompute/TASKS.json',
    'research_autonomy/results/r4_C1/runs/{b0,b1,b2}/panel/*.jsonl and panel_orig/*.jsonl (per-photo records, ten sets)',
    'research_autonomy/results/r4_C1/runs/{b0,b1,b2}/gate.jsonl (per-view records, check and stop places)',
    'research_autonomy/results/r4_C1/runs/{b0,b1,b2}/config.json',
    'research_autonomy/results/r4_C1/runs/b0/best.json (72 bytes; holds early-stopping aggregates, seen once)',
    'research_autonomy/results/r4_C1/runs/b0/log.jsonl (head and tail: per-family stop-place errors, used only to identify v=0 as the full views)',
    'research_autonomy/results/r4_C1/leaks.json (id lists)',
    'research_autonomy/results/r4_C1/dimed_ensemble.tgz (file listing only)',
    'research_autonomy/results/dimed_errors/errors_44runs.npz and README.md',
    'research_autonomy/experiments/R4_final/PROTOCOL.md (method details: views, seeds, drop rule, panel vs panel_orig, leaks)',
    'research_autonomy/experiments/R4_final/C2_VIEWS.md (first 30 lines)',
    'research_autonomy/experiments/R2/PROTOCOL.md (Block D method)',
    'research_autonomy/experiments/R2/block_d.json, block_d_diag.json (top-level keys only, to check they are summaries; values not read)',
    'research_autonomy/experiments/R3_explore/README.md (first 60 lines)',
    'research_autonomy/experiments/R2/gate1_records/{zedd,rellis,fiord}.jsonl.gz (first record only)',
    'research_autonomy/results/r4_B/{b1,b2,b2_qwen,b3}_stage1.jsonl (first record; covered counts)',
    'iLab ilab1:/freespace/local/$USER/train/c1/{ark,av2,ca,hs,ms1,ms2,pi,ta}/index.jsonl (copied to G07_network/ilab_index/)',
    'iLab ilab1:/common/users/$USER/vo/blockD.tar (copied and extracted to G07_network/ilab_blockD/; results/blockD/s{0,1,2}/*.jsonl)',
    'iLab directory listings: ~, /common/users/$USER, /common/users/$USER/vo, /freespace/local/$USER/train, train/c1, train/c1/runs',
    '~/.claude/.../memory/ilab-access.md and ~/.local/bin/ilab (usage of the ilab tool)',
]
ambiguities = [
    '.0407 fit criterion and weighting are not stated: primary = weighted L1 (weighted median of -e) over the 165 stop places, families equal (7 incl. CARLA), places equal, full views. Gives .04074.',
    'Combination of the three random starts is not stated: primary = per photo/view the mean over starts of |e| (R4_final PROTOCOL Amendment 2).',
    'Benchmark photo preparation for the network: primary panel/ (prepared like training photos, S4; PROTOCOL Amendment 5), alternative panel_orig/.',
    'Leave-one-benchmark-out and hindsight constants: fit criterion (primary weighted L1) and whether they are refitted in each redraw (primary: fixed; refit given as alternative) are not stated.',
    'L261.10 and L261.12 do not name the MoGe-2 run: primary published run; own run as alternative.',
    'Table S3 FIORD intervals are not called exact: primary random redraw; exact enumeration in lo_alts/hi_alts.',
    'Held-out places use full views only (PROTOCOL Amendment 2), not stated in the paper.',
    'ARKitScenes poster leak: primary removes the 24 listed check views; alternative removes the 17 homes.',
    'Small network "older, finer" places: primary = scene field stored in the Block D records.',
    'Correction slopes (.48, .11): unit, weighting, family set and regression form not stated; primary = WLS with paper weights, within-set centring.',
    'Training places of the larger network (2,295): counting rule not stated; primary = training-role places with at least one view kept by the drop rule (2,306); 2,348 without the drop.',
    'Views left out at held-out places (7 to 11%, three families): which views/places/families not stated; primary = check places, full views, all seven families (4 families, .4 to 7.9%).',
]
notes = ('Place labels give the Table 4 place counts on all ten sets (NYUv2 157, KITTI 28, ETH3D 10, iBims-1 100, DDAD 50, DIODE 20, HAMMER 7, ZEDD 46, '
         'RELLIS-3D 20, FIORD 4), for our panel files and for the published per-photo file. e_old is identical in panel/ and panel_orig/ and in all three starts; '
         'gate.jsonl e_old is identical in the three starts and equals the reduced-setting e of the iLab index. Intervals: 10 seeds x B=1000, percentile (linear), '
         'mean and sd over seeds. Two rows cannot be recomputed (L478.2 .0469 fit, L478.3 input-shape share). Scripts: common.py, fit_constant.py, bench.py, gate.py, '
         'lobo.py, lobo_drop_refit.py, small_net.py, counts.py, assemble.py; raw outputs out_*.json.')
res = dict(group='G07_network', task='G07_network', items=items, files_read=files_read, ambiguities=ambiguities, notes=notes)
json.dump(res, open(H + 'recomputed.json', 'w'), indent=1, ensure_ascii=False)
print(len(items))
for it in items:
    print(it['id'], it['status'], it['point'], it['lo'], it['hi'], it.get('lo_sd'), it.get('hi_sd'))
