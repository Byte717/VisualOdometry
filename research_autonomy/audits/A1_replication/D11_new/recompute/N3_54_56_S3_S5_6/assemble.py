"""Assemble recomputed.json for list group N3_54_56_S3_S5_6 from the out_*.json files of this folder."""
import json
D = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/D11_new/'
T5 = json.load(open('out_t5.json'))
T5B = json.load(open('out_t5b.json'))
NET = json.load(open('out_net.json'))
WT = json.load(open('out_wt.json'))
TEN = json.load(open('out_ten.json'))
SIM = json.load(open('out_sim.json'))
TALT = json.load(open('out_talt.json'))
TLOG = json.load(open('out_tcounts_log.json'))
NEW = json.load(open('out_newer.json'))
ids = json.load(open(D + 'recompute/TASKS.json'))['N3_54_56_S3_S5_6']
items = {}

PLACES = ('places as in section 3.1 (NYUv2 157 blocks of 8 photo numbers, DDAD 50 blocks of 80 frame numbers, '
          'DIODE 20 scans, HAMMER 7 scenes, KITTI 28 drives, ETH3D 10 scenes, iBims-1 100 photos); photos equal in a place, '
          'places in a set, sets equal')
BOOT = 'percentile 95% interval, whole places redrawn with replacement within each set, same draws for both sides; 10 seeds x B=1000, mean and SD over seeds'
COUNT = 'verdicts from one 10,000-draw place interval (seed 0); the counts were the same for 20 further seeds where checked'


def comp(i, point, method, amb='', **kw):
    d = dict(id=i, status='computed', point=point, method=method, ambiguity=amb, cannot_reason='')
    d.update(kw)
    items[i] = d


def cannot(i, reason, amb=''):
    items[i] = dict(id=i, status='cannot', point=None, method='', ambiguity=amb, cannot_reason=reason)


def ivl(i, r, method, amb='', alts=None, scale=1.0):
    kw = dict(lo=r['lo'] * scale, hi=r['hi'] * scale, lo_sd=r['lo_sd'], hi_sd=r['hi_sd'], n_seeds=10, B=1000, exact_interval=False)
    if alts:
        kw['alternatives'] = alts
    comp(i, r['point'] * scale, method, amb, **kw)


# ---------------- section 5.4 ----------------
cannot('M273.3', 'The .0469 constant needs MoGe-2 errors at its normal setting on the 165 stop places; the stored stop-place errors '
       '(results/r4_C1/runs/b*/gate.jsonl, field e_old) are at the reduced setting, and the paper itself says (S3) that how .0469 was '
       'worked out is not on record (ARKitScenes and Argoverse 2 "by an estimate"). No other raw file with normal-setting stop errors found.')
stop_alts = [dict(label='only stored views v=0 of each stop photo, families equal', point=round(0.04074357422844507, 6)),
             dict(label='parts equal (MetricScenes photo and video as two sets)', point=NET['c_stop_parts_equal']),
             dict(label='families equal, CARLA left out', point=NET['c_stop_families_noCARLA']),
             dict(label='all stop views pooled equally', point=NET['c_stop_pooled_views'])]
amb_stop = ('The paper says only "fitted ... at 165 places outside the seven benchmarks"; R4_final/PROTOCOL.md (Amendment 4) adds "families equal". '
            'Which stored views enter is not said: gate.jsonl holds two views (v=0, v=1) of each stop photo. Primary reading: all stored views, '
            'views equal in a place (scene), places equal in a family, the 7 families equal, c = argmin of that mean |e+c| (a weighted median). '
            'Using only v=0 views gives .040744 (found while exploring alternatives, after the primary was fixed).')
comp('M273.5', NET['c_stop_families_equal'], 'constant minimising the family-equal mean |e_old + c| over the 165 stop places (role "stop" in '
     'results/r4_C1/runs/b0/gate.jsonl; e_old = MoGe-2 at the reduced setting, identical in b0/b1/b2); 165 places = 7 families, places by (family, scene)',
     amb_stop, alternatives=stop_alts)
comp('M273.6', round(NET['c_stop_families_equal'], 4), 'M273.5 rounded to four decimals', amb_stop,
     alternatives=[dict(label='v=0 views only, rounded', point=0.0407)])
comp('M273.w2', T5B['M273.w2'], 'MoGe-2 published run (npz "moge2"), own constant refitted in every draw on the other benchmarks of the '
     'remaining six (leave-one-set-out within the six) versus plain MoGe-2, U, cut; one set left out at a time; count of sets whose removal makes the '
     '10,000-draw place interval include 0. Not shown without: ' + ', '.join(k for k, v in T5B['own_moge2_loo'].items() if v[2] == 'not shown') +
     '. ' + PLACES)
comp('M275.5', 6, 'families with held-out ("gate") places in results/r4_C1/runs/b0/gate.jsonl: 7 (ARKitScenes, Argoverse2, CARLA, Hypersim, '
     'MetricScenes, PanoInfinigen, TartanAirV2); CARLA (one gate place) not counted, as S3 says -> 6',
     'Depends on S3 statement that CARLA is not counted; the raw file has 7 families with gate places.')
comp('M275.w1', NET['n_families'], 'distinct families in gate.jsonl (stop and gate places) and in config.json training dirs '
     '(ark, av2, ca, hs, pi, ta, ms1, ms2: MetricScenes in two parts) -> 7')
comp('M275.w3', NET['conditions_met'], 'Conditions of Table S1 recomputed: (1) network (mean |e| over seeds b0-b2) below MoGe-2 at gate places in '
     f"{NET['cond1_better_of_6_sites_equal']} of 6 families (not Hypersim) -> met; (2) gain on seven benchmarks {NET['rows']['cond2']['point']:.2f} "
     f"[{NET['rows']['cond2']['lo']:.2f}, {NET['rows']['cond2']['hi']:.2f}] >= 8 and above 0 -> met; (3) over MoGe-2 + .04074: "
     f"{NET['rows']['cond3_c04074']['point']:.2f} [{NET['rows']['cond3_c04074']['lo']:.2f}, {NET['rows']['cond3_c04074']['hi']:.2f}], + .0469: "
     f"{NET['rows']['cond3_c0469']['point']:.2f} [{NET['rows']['cond3_c0469']['lo']:.2f}, {NET['rows']['cond3_c0469']['hi']:.2f}] -> not met. "
     'Panel = results/r4_C1/runs/b*/panel (the deciding input per R4_final/PROTOCOL.md Amendment 5).',
     'Constant values .04074 and .0469 taken as printed (the .0407 fit is not reproduced by the primary reading of M273.5; .0469 has no stored derivation).')
ivl('M277.3', NET['rows']['M277.3_c04074'], 'trained network (mean |e| over the three seeds b0-b2, panel files) over our MoGe-2 (e_old) + .04074, six '
    'benchmarks without HAMMER, U. ' + PLACES + '. ' + BOOT,
    'Section 5.4 says the network test used .04074; the row text says .0407. Primary .04074; .0407 as alternative (same to two decimals).',
    alts=[dict(label='constant .0407', point=NET['rows']['M277.3_alt_c0407']['point'], lo=NET['rows']['M277.3_alt_c0407']['lo'], hi=NET['rows']['M277.3_alt_c0407']['hi'])])
comp('M277.w1', NET['FIORD_places'], 'distinct place labels (scene) in results/r4_C1/runs/b0/panel/FIORD.jsonl (92 photos)')
comp('M277.w2', 2, 'kinds of leak listed in results/r4_C1/leaks.json: ARKitScenes_poster_views, Argoverse2_within_30m')

# ---------------- section 5.5 ----------------
comp('M297.4', T5['M297.4_photos'], 'npz published MoGe-2 run ("moge2"), U, cut, mean |e| with photos equal within a set and the seven sets equal '
     f"(places-equal value for comparison: {T5['moge2_places']:.4f})", 'Which MoGe-2 run 5.1 uses is not said; the published run was used (5.1 compares published runs).')
comp('M297.w1', len(T5B['M297.w1']), 'Of the 26 entries of Table 5 columns 1-4, count of those whose 10,000-draw place interval excludes 0 and whose '
     't interval over the seven per-set gains (6 df) excludes 0 in the same direction. Holding: ' + str(T5B['M297.w1']) + '. Column 3: both sides with own '
     'constants fitted on the other six sets (point fits for per-set gains).',
     'Per-set "typical gain": primary = mean of per-set gains 100(1-M_x/M_ref); with the log-ratio reading the count is also 1 (cols 1, 2, 4 checked).')
comp('M299.w1', T5B['M299.w1'], 'Table 5 columns 1-2 (7 + 6 entries), count excluding 0 on seven sets (10,000 draws) but including 0 on six (without DIODE). '
     'Changed: ' + str([r[0] for r in T5B['M299'] if r[-1]]))
ivl('M301.3', WT['rows']['M301.3'], 'results/x25 records, few tokens (MoGe-like 1,200 tokens; Uni models level "low"), cut photos (frame L; DIODE frame W), '
    'U: UniK3D-L over MoGe-2 at few tokens, seven sets, DIODE 20 scans, photos missing for any model left out for all (none missing). ' + PLACES + '. ' + BOOT)
ivl('M301.4', WT['rows']['M301.4'], 'x25 few tokens, cut photos, true camera (K) for both: FoundationGeo-1.1 over MoGe-2, seven sets. ' + BOOT)
ivl('M301.5', WT['rows']['M301.5'], 'x25 few tokens, whole photos (frame W), U: MetricAnything over MoGe-2 + .0407, seven sets. ' + BOOT)
ivl('M301.6', WT['rows']['M301.6'], 'x25 few tokens, cut photos, U: FoundationGeo-1.1 over MoGe-2, seven sets, DIODE 20 scans. ' + BOOT,
    'Cut photos read from context (Table 5 is on cut photos); whole photos and DIODE scenes given as alternatives.',
    alts=[dict(label='DIODE 6 scenes as places', point=WT['rows']['M301.6_alt_DIODEscenes']['point'], lo=WT['rows']['M301.6_alt_DIODEscenes']['lo'], hi=WT['rows']['M301.6_alt_DIODEscenes']['hi']),
          dict(label='whole photos', point=WT['rows']['M301.6_alt_whole']['point'], lo=WT['rows']['M301.6_alt_whole']['lo'], hi=WT['rows']['M301.6_alt_whole']['hi'])])
comp('M301.w1', WT['M301.w1'], 'X25 rule (SPEC): 17 verdicts per frame (constant with K; four models U, U+, K, K+), most tokens = published errors (cut) '
     'or x22 records (whole; DIODE published), few = x25; firm if in both DIODE countings (scans, scenes) the word changes to the same word, the paired '
     'change of gain excludes 0, and both words are steady (>=19 of 20 further 10,000-draw seeds). Firm: ' + str(WT['tokens_firm']),
     'Required the change to be shown in both countings (SPEC wording "in both countings ... the change of the gain is shown").')
comp('M301.w2', WT['M301.w2'], 'verdicts that go ahead<->behind between most and few tokens, either frame, either DIODE counting. All word changes: ' + str(WT['tokens_changed']))
comp('M305.8', 18, 'runs named by the Table 5 note: 6 rows + 4 large left out (moge2_vitl_normal, moge3, moge3_vitg, depth_pro) + 8 smaller sizes, each '
     'matched to a stored run in errors_44runs.npz', 'The npz holds 20 unknown-camera runs besides moge2; metric3d_v2 and metricanything_depthmap are not '
     'named by the paper and were left out.', alternatives=[dict(label='all non-K runs besides moge2 in the npz', point=T5['n_U_runs_besides_moge2'])])
comp('M305.w1', len(T5['M305.w1']), 'of the 18 runs ahead of plain MoGe-2 (U, cut, seven sets: ' + str(T5['ahead_U']) + '), those also ahead of MoGe-2 + .0407: '
     + str(T5['M305.w1']) + '. ' + COUNT)
comp('M306.1', 6, 'distinct scenes in the DIODE place labels of errors_44runs.npz (indoors/scene_*/scan_* -> scene level)')
comp('M306.w1', len(T5['M306.w1_ahead_U_DIODEscenes']), 'count of the 18 runs ahead of plain MoGe-2 (U, cut) with DIODE places = 6 scenes: ' + str(T5['M306.w1_ahead_U_DIODEscenes']) + '. ' + COUNT)
comp('M306.w2', len(T5['loo']['ETH3D']['ahead_U_plusc']), 'count of the 18 runs ahead of MoGe-2 + .0407, U, cut, ETH3D left out: ' + str(T5['loo']['ETH3D']['ahead_U_plusc']))
comp('M306.w3', len(T5['loo']['KITTI']['ahead_K']), 'count of the 18 runs (their _withK runs) ahead of moge2_withK, cut, KITTI left out: ' + str(T5['loo']['KITTI']['ahead_K'])
     + '; HAMMER left out: ' + str(T5['loo']['HAMMER']['ahead_K']), alternatives=[dict(label='HAMMER left out', point=len(T5['loo']['HAMMER']['ahead_K']))])
cannot('M306.w4', 'The widening "until chance gave 5.0%" (S9) is not specified (factor, how it is applied to ETH3D and HAMMER, the calibration runs); '
       'it cannot be recomputed from the paper\'s stated method.')
ivl('M307.1', T5B['rows']['M307.1'], 'npz published runs, MetricAnything (pointmap) over MoGe-2 + .0407, U, cut, five sets (no DDAD, KITTI). ' + PLACES + '. ' + BOOT)
comp('M308.w1', 3, 'ETH3D scene folders of the MoGe benchmark on iLab (data/moge_eval/ETH3D, 13 scenes) minus the 10 scenes in errors_44runs.npz; the '
     'three are delivery_area, pipes, terrace (refused by name in X22 SPEC)')
comp('M309.1', 18, 'same as M305.8', '', alternatives=[dict(label='all non-K runs besides moge2 in the npz', point=T5['n_U_runs_besides_moge2'])])
amb_t = ('Primary reading of "typical gain of a set": arithmetic mean of the seven per-set gains 100(1-M_x,s/M_ref,s) (places equal in a set), t interval '
         'mean +- t(.975, 6) sd/sqrt(7). Alternative (Table S8 note "their ratios count equally"): mean of ln(M_x/M_ref) with its t interval, '
         'turned into a gain 100(1-exp(.)).')


def tl(key, w='places'):
    v = TALT[f'{key}|{w}|logratio_t_as_gain']
    return dict(label='log-ratio reading', point=v[0], lo=v[1], hi=v[2])


for i, k, key in (('M309.2', 't_DP2H_U', 'M309.2'), ('M309.4', 't_constU', 'M309.4'), ('M309.5', 't_constK', 'M309.5')):
    t = T5[k]
    comp(i, t[0], 'benchmarks as the sample: per-set gains on the seven sets (npz published runs, cut), mean and t interval (6 df)', amb_t,
         lo=t[1], hi=t[2], exact_interval=False, alternatives=[tl(key), dict(label='mean of per-set gains, photos equal in a set', point=TALT[f'{key}|photos|gain_mean_t'][0], lo=TALT[f'{key}|photos|gain_mean_t'][1], hi=TALT[f'{key}|photos|gain_mean_t'][2])])
amb_pairs = ('"Pairs of a larger and a smaller size of one model": primary = every size pair of one model among the published unknown-camera runs '
             '(Depth Pro 2 S/B/L/H: 6, UniDepthV2 S/B/L: 3, UniK3D S/B/L: 3, MoGe-3 two sizes: 1, MoGe-2 S/B/L (moge2): 3) = 16. Without the MoGe-2 '
             'pairs (the reference model) it is 13.')
comp('M309.6', T5['pairs_all'][0], 'size pairs decided by the benchmarks-as-sample t interval of the larger over the smaller (U, cut)', amb_pairs,
     alternatives=[dict(label='without MoGe-2 pairs (13 pairs)', point=T5['pairs_noMoGe2'][0])])
comp('M309.7', T5['pairs_all'][1], 'count of size pairs (see ambiguity)', amb_pairs, alternatives=[dict(label='without MoGe-2 pairs', point=T5['pairs_noMoGe2'][1])])
comp('M309.8', 21, '7*6/2')
comp('M309.w1', T5['M309.w1'], 'count of the 18 runs whose t interval (mean of per-set gains over MoGe-2, U, cut) lies above 0', amb_t,
     alternatives=[dict(label='log-ratio reading', point=TLOG['M309.w1_log'])])
comp('M309.w2', T5['M309.w2'], 'per-set gain of moge2_withK + .0407 over moge2_withK (cut, places equal) below 0 on how many of seven sets')
comp('M309.w3', T5['newer_large_pairs_decided']['T5six+moge3_vitg'][0],
     'pairs among seven models decided by the t interval (mean of per-set gains), U, cut',
     'The seven models are not named. Primary (fixed first): the six models of Table 5 plus the largest MoGe-3 -> the one decided pair is Depth Pro 2 '
     'largest vs Depth Pro 2 L (two sizes of one model). Seven distinct models (MoGe-2, MoGe-3, Depth Pro 2, MetricAnything, FoundationGeo-1.1, '
     'UniK3D-L, UniDepthV2-L; largest or L sizes) give 0. The eight own-constant models minus MoGe-2 (with Depth Pro) give 5.',
     alternatives=[dict(label='seven distinct models, largest sizes, incl. MoGe-2', point=NEW['distinct_largest_incl_moge2'][0]),
                   dict(label='seven distinct models, L sizes, incl. MoGe-2', point=NEW['distinct_L_incl_moge2'][0]),
                   dict(label='Table 5 six + MoGe-3 (moge3)', point=T5['newer_large_pairs_decided']['T5six+moge3'][0]),
                   dict(label='eight of S9 minus MoGe-2', point=T5['newer_large_pairs_decided']['eight_minus_moge2'][0])])
cannot('M309.w4', 'The paper does not name the seven "newer large models"; no record defines the set, so the count cannot be derived from data (see M309.w3 for readings).')
comp('M311.w1', TEN['M311.w1'], 'ten exposed sets: seven benchmarks (npz moge2_withK, cut) and ZEDD, RELLIS-3D, FIORD (experiments/R2/gate1_records/*.jsonl.gz, '
     'arm moge2/K, e_med); places equal; count of sets where mean |e+.0407| > mean |e|. Per set: ' + json.dumps({k: round(v['point'], 1) for k, v in TEN['constK_ten'].items()}))
comp('M311.w2', TEN['M311.w2'], 'of those, sets whose 95% place interval of the gain lies below 0 (exact over all redraws for ETH3D, HAMMER, FIORD, '
     'linear percentile; 10,000 draws otherwise). Not shown: ' + str([k for k, v in TEN['constK_ten'].items() if not v['shown']]),
     'Exact intervals with the linear percentile; their ends (ETH3D upper 2.9, FIORD upper 22.4, HAMMER upper -12.1) are far from 0, so the other percentile definitions cannot change the count.')
comp('M312.1', T5B['M312.1'], 'eight models of S9 (moge2, moge3, depth_pro, foundationgeo, metricanything_pointmap, unik3d, unidepth_v2, depthpro2), all '
     'ordered pairs, plain (no constants), U, cut, seven sets; count of leads (10,000-draw interval above 0) over models other than MoGe-2',
     'Eight models taken from S9 (MoGe-3 and Depth Pro 2 at the non-largest sizes, as S9 implies).')
ivl('M312.2', T5B['rows']['M312.2'], 'MoGe-2 published run with its own constant (fitted on the other six sets for each set, refitted in every draw) over plain '
    'MoGe-2, U, cut, seven sets. ' + BOOT)
ivl('M312.3', T5B['rows']['M312.3'], 'same for MoGe-3 (npz "moge3"). ' + BOOT, 'Which MoGe-3 size: S9 lists the largest sizes separately, so "moge3" is primary.',
    alts=[dict(label='largest MoGe-3 (moge3_vitg)', point=T5B['rows']['M312.3_alt_vitg']['point'], lo=T5B['rows']['M312.3_alt_vitg']['lo'], hi=T5B['rows']['M312.3_alt_vitg']['hi'])])
ivl('M312.5', T5B['rows']['M312.5'], 'same for Depth Pro (npz "depth_pro"). ' + BOOT)
comp('M312.w2', T5B['M312.w2'], 'leads of the other seven of the eight over plain MoGe-2: ' + str([l[0] for l in T5B['eight_leads_over_moge2']]))
comp('M312.w3', T5B['M312.w3'], 'of those, leads no longer shown when MoGe-2 alone gets its own constant (refitted per draw)')
comp('M312.w4', T5B['M312.w4'], 'distinct older models (not MoGe-2) over which the 18 leads of M312.1 are counted')
comp('M312.w5', T5B['M312.w5'], 'of the 18 leads, no longer shown when the older model alone gets its own constant: ' + str(T5B['M312.w5_which']))
comp('M315.4', T5['M315.4'], 'stored true-camera runs (_withK) in errors_44runs.npz: count with mean signed e on HAMMER > 0 (places equal, cut)',
     'The npz holds 23 true-camera runs, not 25; the count is over the 23 stored (all 23 are too far).')
comp('M315.5', T5['n_withK_runs'], 'count of _withK runs stored in errors_44runs.npz', 'The paper counts 25 true-camera runs of [1]; only 23 are in the stored file.')
ivl('M316.4', WT['rows']['M316.4'], 'whole photos: results/x22 frame W (most tokens) for NYUv2, ETH3D, iBims-1, HAMMER, DIODE published (npz); MetricAnything over '
    'MoGe-2 + .0407, U, without DDAD and KITTI. ' + BOOT)
comp('M316.w1', WT['M316.w1'], 'of the four rerun models (MetricAnything, FoundationGeo-1.1, UniK3D-L, UniDepthV2-L), count ahead of MoGe-2 + .0407 on whole '
     'photos, U, seven sets (10,000 draws): ' + json.dumps({k: [round(x, 1) for x in v] for k, v in WT['whole_U_plusc'].items()}))
comp('M317.w1', WT['M317.w1'], 'count of the four ahead of MoGe-2 with the true camera on whole photos, seven sets: ' + json.dumps({k: [round(x, 1) for x in v] for k, v in WT['whole_K'].items()}))
cannot('M320.w1', 'A count of other published evaluations read by the authors (literature survey); no raw stored per-unit record; no internet in this audit.')

# ---------------- section 5.6 ----------------
for i in ('M330.8', 'M330.9', 'M330.w1'):
    cannot(i, 'Needs the 33 tested ideas with their written rules and outcomes, judged again by the rules alone; no raw per-idea outcome file '
              'in the allowed set (EXPERIMENT_LEDGER.jsonl holds 41 summary lines, not the per-idea rule checks); the judging records are verdict files.')
cannot('M332.w1', 'Sharing test (one size over all views): only aggregate tables (experiments/R2/gate2_{eth3d,av2,arkv}.json, top-level "table") were found; no per-photo raw records to count its ETH3D scenes.')
cannot('M332.w2', 'Sharing test on Argoverse 2: no per-photo raw records in the checkout (only aggregate tables).')
cannot('M333.w1', 'Small size network (849 places): no training-place manifest found in the allowed raw files.')
comp('M334.w1', 3 - NET['conditions_met'], 'three conditions of Table S1 recomputed (see M275.w3); failed: condition 3')
for i in ('M335.1', 'M335.2', 'M335.w2', 'M335.w3', 'M335.w4'):
    cannot(i, 'Narrow-lens test (half view angle): only an aggregate result (experiments/R4_final/A_lens/result.json) exists; no per-photo raw records '
              'of the cut and uncut runs in the checkout. Not recomputed.')
cannot('M339.w1', 'Five corrections of the focal guess were calculated on stored predictions; no raw record of them identified.')
cannot('M341.5', 'The Argoverse 2 comparison is not identified in the paper; no raw records of the half-cell-offset tests found.')
cannot('M341.6', 'As M341.5.')
for i in ('M341.10', 'M341.11', 'M341.13'):
    cannot(i, 'Audit of 43 tests by another agent: needs per-test intervals and bars from audit records, which blindness forbids opening; no raw per-test file in the allowed set.')
cannot('M341.w1', 'Which of the 33 tests used the shared program with the offset is recorded only in audit findings (audits/A3_claims), which are out of bounds.')
cannot('M345.w2', 'Count of further looks named by records but not in the log; needs the look log and records, not raw per-unit data.')
comp('M347.w1', 3, 'distinct sources in results/r4_B: b1 (painted person/door), b2 and b2_qwen (same two-photo question to two language models = one source), b3 (real objects)')
cannot('M361.1', 'Needs the painted figures\' heights computed with the true depth and focal length; results/r4_B/b1_stage1.jsonl holds heights under the '
       'ensemble geometry (H, c = ln(true height/H)), not under the truth. No raw file with true-depth heights found.')
comp('M361.2', TEN['M361.2']['mean_abs_avg_of_errors'], 'four-model average (MetricAnything, FoundationGeo-1.1, UniDepthV2-L, UniK3D-L; mean of signed errors, U) '
     'on the 100 photos of results/r4_B/b1_stage1.jsonl (all photos equal; seven benchmarks from the npz, ZEDD/RELLIS-3D/FIORD from experiments/R2 gate1 records); '
     'mean |e|', 'Whether "off by .16" is a mean |e|, an RMS or an SD is not said. Primary mean |e|.',
     alternatives=[dict(label='RMS of e', point=TEN['M361.2']['rms']), dict(label='SD of e', point=TEN['M361.2']['sd']),
                   dict(label='median |e|', point=TEN['M361.2']['median_abs']),
                   dict(label='mean |e| with the averaged-map arm on the later sets', point=TEN['M361.2']['mean_abs_with_ensemble_maps_on_later_sets'])])
cannot('M361.w1', 'Spread and correlation of a source\'s errors against the four-model average are not defined precisely enough in the paper to recompute '
       'from the raw b*_stage1.jsonl fields; the replicator also saw the first lines of results/r4_B/score/*.json (aggregates) before identifying them, so it does not report this row.')

# ---------------- section 6 ----------------
comp('M369.w1', 2, 'two main results tested with the benchmarks as the sample: harm of .0407 with true camera on cut photos, t interval '
     f"{T5['t_constK'][0]:.1f} [{T5['t_constK'][1]:.1f}, {T5['t_constK'][2]:.1f}] (holds); place part c_place averaged over the seven sets (U, cut, lines "
     f"MoGe-2+MetricAnything and UniDepthV2-L+UniK3D-L from the npz) {WT['cplace_t_cut'][0]:.2f} [{WT['cplace_t_cut'][1]:.2f}, {WT['cplace_t_cut'][2]:.2f}] (holds)",
     'Which results count as "main" is from section 6; both hold also under the log-ratio reading of the first.')
cannot('M370.1', 'The "model of chance shared by neighbours" and how the effective number of places is derived from it are not specified in the paper.')
cannot('M370.2', 'As M370.1.')
comp('M370.5', 100 * (sum(SIM['rate_400cases_B10000']) / 2), 'simulation: 400 cases; in each, for every run and place an independent coin swaps the place\'s '
     'errors of the run and of MoGe-2 (no run truly ahead); 18 runs over MoGe-2 (U, cut, seven sets), single 95% place intervals from B=10,000 redraws; '
     'share of the 7,200 comparisons whose interval excludes 0; mean of 2 independent repetitions',
     'Swap unit (place vs photo), coin per run or shared, and B are not stated. Monte Carlo spread between repetitions about 0.2-0.3 points.',
     alternatives=[dict(label='B=1000, mean of 5 x 400 cases', point=100 * SIM['mean']), dict(label='B=4000, 400 cases', point=100 * SIM['rate_400cases_B4000_seed0'])])
comp('M370.6', 18, 'same as M305.8')
cannot('M370.7', 'The construction of the "common band" over the 18 runs is not specified (simultaneous percentile, max-statistic, etc.).')
cannot('M371.4', 'HAMMER depth test (X28): the paper does not state how "agrees to within 3%" is computed from its step records; not recomputed.')
cannot('M371.w1', 'Count of checks of the DDAD laser against car motion; no raw per-check record identified.')
cannot('M372.4', 'DIODE focal length from rotation pairs (X15): no per-pair raw fits in the checkout (only aggregate result files).')
comp('M373.w1', WT['M373.w1'], 'c_place per set with unknown camera, lines = mean of member errors per place (MoGe line: MoGe-2, MetricAnything; Uni line: '
     'UniDepthV2-L, UniK3D-L), each line\'s set mean removed (recomputed in each draw); cut = npz published runs, whole = x22 frame W (DIODE published); '
     '10,000 place redraws, exact for ETH3D and HAMMER; shown on cut: ' + str(WT['cplace_shown_cut']) + '; on whole: ' + str(WT['cplace_shown_whole']))
comp('M374.w1', NET['RELLIS_drives'], 'distinct drive prefixes of the 20 RELLIS-3D place labels (e.g. 00000_b0) in results/r4_C1 panel and R2 records')
cannot('M374.w2', 'Number of readers in a later check; not a quantity in raw per-unit data.')
cannot('M375.w1', 'Which runs of the trained network were run a second time on 120 photos is not in the raw files found.')
comp('M375.w2', 3, 'run folders results/r4_C1/runs/b0, b1, b2 (seeds 0-2 in config.json)')
cannot('M377.w1', 'Sightings of averages that hold locked photos are project-record events, not raw per-unit data.')
cannot('M377.w2', 'As M377.w1.')
cannot('M379.w1', 'Not a quantity in stored data (mission set by one person).')
cannot('M379.w2', 'Not a quantity in stored data (outside review).')

# ---------------- S3 ----------------
comp('M500.w1', 6, 'families with gate places in gate.jsonl minus CARLA (see M275.5)')
comp('M500.w2', NET['gate_places_by_family']['CARLA'], 'distinct gate (check) places of CARLA in results/r4_C1/runs/b0/gate.jsonl')
comp('M500.w3', 3, 'run folders b0, b1, b2 (see M375.w2)')
comp('M500.w4', 2, 'kinds of leak in results/r4_C1/leaks.json (see M277.w2)')
comp('M511.1', NET['FIORD_places'], 'see M277.w1')
comp('M511.2', NET['RELLIS_drives'], 'see M374.w1')
r = NET['rows']['M522.2_refit']
comp('M522.2', None, 'best constant in hindsight: constant minimising the mean |e+c| of our MoGe-2 (panel e_old) on the seven benchmarks, refitted in every '
     f"draw; gain over plain MoGe-2 (U); point {r['point']:.2f} (c = {NET['c_hindsight']:.4f}); fixed-constant interval {NET['rows']['hindsight_fixed']['lo']:.2f}"
     f" to {NET['rows']['hindsight_fixed']['hi']:.2f}. " + PLACES + '. ' + BOOT, 'Fitted on the seven benchmarks with our own MoGe-2 run (Table S2 context); point not printed in this row.',
     lo=r['lo'], hi=r['hi'], lo_sd=r['lo_sd'], hi_sd=r['hi_sd'], n_seeds=10, B=1000, exact_interval=False, note=f"point {r['point']:.3f}")

# ---------------- S4 ----------------
comp('M527.2', 81, 'photo folders in the three locked ETH3D scenes of the MoGe benchmark on iLab (delivery_area 44, pipes 14, terrace 23)')
comp('M527.6', 454, 'photo folders in all 13 ETH3D scenes of the MoGe benchmark on iLab (373 unlocked, as in the npz, plus 81 locked)')
comp('M527.w1', 3, 'see M308.w1')
cannot('M527.w2', 'Count of baseline checks (project records of sightings), not raw per-unit data.')
cannot('M527.w3', 'Number of models in that baseline check: project record, not found as raw data.')
cannot('M527.w4', 'Small trials using locked photos: project record, not raw per-unit data.')
cannot('M527.w5', 'Sightings of averages with locked photos: project record, not raw per-unit data.')
cannot('M528.w2', 'When the winning setting was chosen relative to the run starts is not recorded in the raw run files (log.jsonl/config.json hold no decision time).')
cannot('M531.1', 'Simulation of the ruler-error limit on made-up on-foot data (X6 ruler check): no per-trial raw records identified; method not stated in the paper.')
cannot('M531.w1', 'Trial laser drawings (nine photos): project record of the stopped test; no raw per-photo file identified.')
cannot('M531.w2', 'As M531.w1.')
cannot('M531.w6', 'Withdrawn choice of scenes: project record, not raw data.')
comp('M532.w3', 7, '10 exposed sets minus KITTI, DDAD, RELLIS-3D')
cannot('M533.2', 'The audit of 43 tests is an audit record (out of bounds by the blindness rules).')
comp('M533.w1', 9, 'alternatives listed in the WHY slot of reports/PAPER_ENDINGS.md (pre-written endings), separated by "/": ruler bound over .025; bound not readable; too few '
     'places for the ruler check; good enough at no distance; only beyond 40 m; distances cover too few depths; too many scenes missing; too few groups after depth checks; files missing',
     'Counted from the pre-written endings file; assumes the WHY slot is the list meant.')
cannot('M534.w1', 'Number of fresh checking agents: project record, not raw data.')
comp('M534.w2', WT['M534.w2'], 'distinct models in results/x22/records.jsonl.gz other than the control moge2_normal: ' + str(WT['models_x22']))
comp('M534.w3', WT['M534.w3'], 'distinct models in results/x25/records.jsonl.gz: ' + str(WT['models_x25']))
comp('M535.2', T5['M535.2'], 'average of five models (mean of signed errors of MoGe-2, FoundationGeo, Depth Pro 2 L, UniDepthV2-L, UniK3D-L; _withK runs) over '
     'moge2_withK, cut, photos equal within a set (S5 exception), sets equal', alternatives=[dict(label='places equal in a set', point=T5['M535.2_alt_places'])])
cannot('M538.w1', 'Number of corrected wrong statements: project record, not raw data.')

# ---------------- S5 ----------------
ivl('M546.3', T5B['rows']['M546.3'], 'npz published runs, MetricAnything over MoGe-2 + .0407, U, cut, six sets without KITTI. ' + BOOT)
ivl('M546.4', T5B['rows']['M546.4'], 'npz published runs, largest Depth Pro 2 (depthpro2_h) over MoGe-2 + .0407, U, cut, without KITTI. ' + BOOT)
ivl('M546.7', NET['rows']['M277.3_c04074'], 'same computation as M277.3', items['M277.3']['ambiguity'],
    alts=[dict(label='constant .0407', point=NET['rows']['M277.3_alt_c0407']['point'], lo=NET['rows']['M277.3_alt_c0407']['lo'], hi=NET['rows']['M277.3_alt_c0407']['hi'])])
ivl('M546.8', NET['rows']['M546.8_c0469'], 'trained network over our MoGe-2 + .0469, without HAMMER, U. ' + BOOT)
ivl('M546.9', NET['rows']['M546.9_c04074'], 'trained network over our MoGe-2 + .04074, without KITTI, U. ' + BOOT,
    'Constant .04074 (network test) primary; .0407 alternative.',
    alts=[dict(label='constant .0407', point=NET['rows']['M546.9_alt_c0407']['point'], lo=NET['rows']['M546.9_alt_c0407']['lo'], hi=NET['rows']['M546.9_alt_c0407']['hi'])])
ivl('M548.1', T5B['rows']['M307.1'], 'same computation as M307.1')
ivl('M548.2', WT['rows']['M316.4'], 'same computation as M316.4')

missing = [i for i in ids if i not in items]
extra = [i for i in items if i not in ids]
assert not missing and not extra, (missing, extra)
out = dict(task='N3_54_56_S3_S5_6', group='N3_54_56_S3_S5_6', items=[items[i] for i in ids])
json.dump(out, open('recomputed_items.json', 'w'), indent=1)
print(len(out['items']), sum(1 for x in out['items'] if x['status'] == 'computed'), 'computed')
