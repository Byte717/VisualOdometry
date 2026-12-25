"""Assemble recomputed.json for group G14a_records from the outputs of records.py, table7.py,
gate2.py, lens.py, pa1_classes.py, x11_runs.py. Full method text: NOTES.md (sections cited as N1..N8)."""
import glob
import json
import os
import re

import numpy as np


def main(argc: int, *argv: str) -> int:
    root, bundle, out_dir = argv[1:4]
    here = os.path.join(out_dir, 'work')
    L = lambda f: json.load(open(os.path.join(here, f)))
    rec, t7, g2, ln, pa, x11 = (L('records_out.json'), L('table7_out.json'), L('gate2_out.json'),
                                L('lens_out.json'), L('pa1_out.json'), L('x11_out.json'))
    items = []
    raw = os.path.join(bundle, 'G14a_records', 'raw')
    J = lambda f: [json.loads(l) for l in open(os.path.join(raw, f)) if l.strip()]
    k1, k1t = J('x1K1_counts.jsonl'), J('x1K1_counts_tight.jsonl')
    # substitute for iLab .index.txt: ETH3D meta.json paths of the MoGe benchmark package
    eth = [l.split('\t')[0].split('/')[2] for l in open(os.path.join(raw, 'moge_eval_meta.tsv')) if l.startswith('./ETH3D/')]
    n_locked = sum(s in ('delivery_area', 'pipes', 'terrace') for s in eth)
    z = np.load(os.path.join(root, 'research_autonomy/results/dimed_errors/errors_44runs.npz'))
    assert len(eth) - n_locked == int((z['ds'] == 'ETH3D').sum())
    b1 = [json.loads(l) for l in open(os.path.join(root, 'research_autonomy/results/r4_B/b1_stage1.jsonl')) if l.strip()]
    n_sources = len(glob.glob(os.path.join(root, 'research_autonomy/results/r4_B/b[0-9]_stage1.jsonl')))
    n_eth_scenes = sum(len(v) for v in g2['eth3d_scenes'].values())
    n_lens_models = len(glob.glob(os.path.join(raw, 'lens_[!r]*.jsonl')))
    x5 = open(os.path.join(root, 'research_autonomy/context/driver/X5_ideas.md')).read()
    p_e = int(re.search(r'^\| Outcome \|.*?\bE (\d+)%', x5, re.M).group(1))
    p_pass = int(re.search(r'^\| So C1 passes \| (\d+)%', x5, re.M).group(1))
    r4 = lambda x: round(x, 4)

    def C(id_, point, method, ambiguity='', note='', alternatives=None, **kw):
        it = {'id': id_, 'status': 'computed', 'point': point, 'method': method, 'ambiguity': ambiguity, 'cannot_reason': ''}
        if note:
            it['note'] = note
        if alternatives:
            it['alternatives'] = alternatives
        it.update(kw)
        items.append(it)

    def X(id_, reason):
        items.append({'id': id_, 'status': 'cannot', 'point': None, 'method': '', 'ambiguity': '', 'cannot_reason': reason})

    fr, frt, lt = rec['first_round_final_classes'], rec['first_round_tester_classes'], rec['later_test_classes']
    w = rec['first_round_written']['total']
    MW = 'R3_explore/ideas_agents.json (33 ids) + context/driver/R3_ideas_driver.md (18 numbered ideas) (N2)'
    MT = 'ideas named in R3_explore/*/result.json: 26 CPU-batch + 6 gpu-sweep + 1 normal-head; all among the 51 (N2)'
    MC = "final verdict per idea: R3_explore/*/result.json, replaced by the second agent's CHECK*.md verdict where it differs (N2)"
    AC = ("Reading: final verdicts after the second agent's check. Testers' own verdicts: rejected %d, unclear %d, not valid 0, passed %d."
          % (frt.get('rejected', 0), frt.get('unclear', 0), frt.get('passed first test', 0)))
    altc = lambda v: [{'label': "testers' own verdicts (before the check)", 'point': v}]
    C('L49.1', w, MW, note='dup of L312.1')
    C('L49.2', rec['first_round_tested'], MT, note='dup of L312.2')
    C('L49.3', rec['later_ideas_total'], 'distinct idea ids in context/driver/X1..X9_ideas.md (17+17+20+4+5+2+1+2+2 = 70) + 6 proposals in X10_fresh_ideas.md (N2)', note='dup of L320.1')
    C('L49.4', rec['later_tests'], 'ledger rows with id X* (23); other X test folders hold only pre-run amendments (never started) (N2)', note='dup of L320.2')
    C('L49.w1', 0, 'first-round final classes contain no adopted method; the survivor is "survived, as a ceiling only" (privileged-focal/CHECK.md)', "'led to a method' is a judgement")
    C('L49.w2', len(rec['later_not_registered']), 'later-search ledger rows with registered != true: ' + ', '.join(rec['later_not_registered']))
    C('L49.w3', 0, 'later-search ledger statuses: none ends in an adopted method (N2)', "'led to a method' is a judgement")
    C('L312.1', w, MW)
    C('L312.2', rec['first_round_tested'], MT)
    C('L312.3', fr['rejected'], MC, AC, alternatives=altc(frt.get('rejected', 0)))
    C('L312.4', fr['unclear'], MC, AC, alternatives=altc(frt.get('unclear', 0)))
    C('L312.5', fr['not valid'], MC, AC, alternatives=altc(0))
    C('L312.6', fr['passed first test'], MC, AC, alternatives=altc(frt.get('passed first test', 0)))

    gi, go = g2['labels_eth3d_indoor'], g2['labels_eth3d_outdoor']
    n15 = int(gi['gain'] >= 15) + int(go['gain'] >= 15)
    n15b = int(g2['labels_vs_L2_eth3d_indoor']['gain'] >= 15) + int(g2['labels_vs_L2_eth3d_outdoor']['gain'] >= 15)
    C('L313.w1', n15, 'iLab results/g2/eth3d/labels.jsonl: gain of L3 (many-view labels) over L1 (ensemble): indoor %.2f%%, outdoor %.2f%%; halves >= 15 (N4)' % (gi['gain'], go['gain']),
      'Reading: baseline = frozen ensemble L1, point estimate; the paper does not name the baseline.',
      alternatives=[{'label': 'baseline L2 (shared size without SfM focal)', 'point': n15b}])
    C('L313.w2', n_eth_scenes, 'scene labels in results/g2/eth3d/labels.jsonl: 5 indoor + 5 outdoor (= Table 4 ETH3D (10))')
    S = 'iLab results/g2/%s/labels.jsonl: L2 (one shared size per scene) vs L1, frames equal in a scene, scenes equal; place bootstrap 10 seeds x 1000 (N4)'
    sa, se, se2, sv, sc = g2['share_arkv'], g2['share_eth3d_one_set'], g2['share_eth3d_two_sets'], g2['share_av2'], g2['share_arkv_covered_only']
    C('L314.1', r4(100 * (sa['ratio_new_over_ref'] - 1)), (S % 'arkv') + '; 100(M_L2/M_L1 - 1)', 'Reading: place = visit (20).', note='same as L314.2 with sign turned')
    C('L314.2', r4(sa['gain']), (S % 'arkv') + '; 20 visits', 'Reading: place = visit; all frames scored (uncovered frames keep L1, per the Gate 2 rules).',
      lo=r4(sa['lo_mean']), hi=r4(sa['hi_mean']), lo_sd=r4(sa['lo_sd']), hi_sd=r4(sa['hi_sd']), n_seeds=10, B=1000, exact_interval=False,
      alternatives=[{'label': 'covered frames only', 'point': r4(sc['gain']), 'lo': r4(sc['lo_mean']), 'hi': r4(sc['hi_mean'])}])
    C('L314.3', r4(se['gain']), (S % 'eth3d') + '; ETH3D one set of 10 scenes',
      'Reading: one data set of 10 places; the paper calls only Table 4 intervals exact, so primary = bootstrap.',
      lo=r4(se['lo_mean']), hi=r4(se['hi_mean']), lo_sd=r4(se['lo_sd']), hi_sd=r4(se['hi_sd']), n_seeds=10, B=1000, exact_interval=False,
      alternatives=[{'label': 'exact, all 10^10 draws of 10 places (all 5 percentile methods equal)', 'point': r4(se['gain']), 'lo': r4(se['exact_lo']['linear']), 'hi': r4(se['exact_hi']['linear'])},
                    {'label': 'bootstrap stratified indoor 5 + outdoor 5', 'point': r4(se2['gain']), 'lo': r4(se2['lo_mean']), 'hi': r4(se2['hi_mean'])},
                    {'label': 'exact, stratified 5 + 5', 'point': r4(se2['gain']), 'lo': r4(se2['exact_lo']['linear']), 'hi': r4(se2['exact_hi']['linear'])}])
    C('L314.w1', n_eth_scenes, 'scenes of the ETH3D Gate 2 records used for L314.3', note='dup of L313.w2')
    C('L314.w2', r4(sv['ratio_new_over_ref']), (S % 'av2') + '; ratio M_L2/M_L1 = %.4f/%.4f on 20 logs' % (sv['M_new'], sv['M_ref']),
      "Reading: 'about five times as large' = M_with_sharing / M_without.")

    la, lw = ln['all_sets'], ln['without_DIODE']
    mods = ['moge2', 'metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d']
    C('L317.1', la['n_models_pass'], 'iLab results/r4/lens/*.jsonl + lens_repair; rule of R4_final/A_lens/PLAN.md: all three conditions in a model; crop effects '
      + ', '.join('%.3f' % la[m]['crop_effect']['point'] for m in mods) + ' (bar .10); without DIODE also %d (N7)' % lw['n_models_pass'],
      'Reading: repaired UniDepthV2 DIODE rows; lens-slope weighting not stated (does not decide the count).')
    C('L317.2', n_lens_models, 'models with records in iLab results/r4/lens/ (5 files)')
    b = t7

    def stops(x, cl):
        return x['spread_ratio'] > 1.5 or x['corr'] > .3 or x['coverage_pct'] < cl
    ns = int(stops(b['B1_painted_final'], 50)) + int(stops(b['B2_molmo'], 50)) + int(stops(b['B3_objects_final'], 30))
    C('L318.w1', ns, 'recomputed Table 7 values vs the limits: painted ruler r .63; Molmo spread 3.34 (Qwen 3.85); objects spread 1.82, r .79 (N3)')
    C('L319.1', len(k1), 'rows of iLab results/x1/K1/counts.jsonl: 40 hosts x 2 tile sizes')
    C('L319.w1', sum(r['donors5'] >= 1 for r in k1 + k1t), 'cases with donors5 >= 1 in counts.jsonl (limit .08) and counts_tight.jsonl (.05): 0 of 80 each')
    LM = 'ledger X rows by status (N2): '
    C('L320.1', rec['later_ideas_total'], 'see L49.3')
    C('L320.2', rec['later_tests'], 'see L49.4')
    C('L320.3', lt['rejected'], LM + 'X1.K7, X1.K6, X3.K25, X1.K4, X2.K13')
    C('L320.4', lt['stopped at its gate'], LM + 'X5.K44')
    C('L320.5', lt['not shown'], LM + 'X4.K40, X1.K5 (between), X3.K24.part0 (OPEN)', "Reading: 'between' and 'OPEN' counted as not shown.")
    C('L320.6', lt['missed both marks, number only'], LM + 'X8.K50')
    C('L320.7', lt['not valid or not readable'], LM + 'X1.K1 (pasted tile), X1.K3, X2.K22')
    C('L320.8', lt['met at least one mark'], LM + 'X4.K41, X3.K23, X4.K1b, X10.K53, X1.K2')
    C('L320.9', lt['describes without a mark'], LM + 'X4.K42, X6.LINES, X7.CAMERA')
    C('L320.10', lt['broken off unfinished'], LM + 'X2.K11, X2.K18')
    C('L320.w1', 2, 'X3.K23 (B, C, D missed) and X4.K1b (Q2, Q3, Travel, X1.7 not met); the other three had one mark', "'most of their others' = more than half")
    C('L320.w2', 5, 'ledger findings: K41 supply/gate, K23 opens K24, K1b and K53 explanation only, K2 measurement whose pass allowed X1.4', 'judgement from findings')
    x12 = rec['x12']
    XM = 'X12_reasoned_ideas/IDEAS.md per-idea listing: 2 kept + 14 rejected rows'
    C('L321.1', x12['total'], XM, 'IDEAS.md is the stage-C write-up; its per-idea table is the only record of these ideas')
    C('L321.2', x12['rejected'], XM)
    C('L321.3', x12['kept'], XM)
    C('L321.w1', 0, XM + '; kept ideas recorded as findings, not improvements', 'judgement in the record')
    C('L321.w2', rec['x12_E12_fixes']['total'], 'X12 SPEC.md 2.4 (pre-run): Fix A(s), s = .25, .5, .75, 1, and Fix B',
      note="count only; 'all made it less steady' not recomputed")
    C('L323.1', rec['first_round_tested'], 'see L312.2')
    cr = ('needs per-image errors from the faulty pack reading and a correct reading per model; the faulty reading exists only in '
          'experiments/R3_explore/lib.py (code, forbidden); no per-image pack-read errors are stored (R3 dev*.json are aggregates; '
          'no pack file found locally or on iLab). Only a narrative note states the shift: R3_explore/relief/CHECK.md, problem 2.')
    X('L323.2', cr)
    X('L323.3', cr)
    X('L323.4', cr)
    pp = pa['primary']
    PM = 'power_audit/units.csv (128 conditions, 43 units): classes recomputed from bar, side, interval (N5)'
    PA = "Uses the auditing agent's extracted bars and intervals; an interval end equal to the bar counts as containing it."
    C('L323.5', pa['n_kill_units_json'], 'power_audit/units.json kill_units (43 ids = ids of units.csv)')
    C('L323.6', pp['informative'], PM, PA, alternatives=[{'label': 'end equal to bar = failing side', 'point': pa['nonstrict']['informative']},
                                                       {'label': 'only 95% intervals count', 'point': pa['only95']['informative']}])
    C('L323.7', r4(100 * pp['informative'] / pa['n_kill_units_json']), 'arithmetic: 100 x 31/43')
    C('L323.9', pp['informative_proxy_any'], PM + '; proxy flag = column proxy_limited (cited by the auditing agent)', PA,
      alternatives=[{'label': 'end equal to bar = failing side', 'point': pa['nonstrict']['informative_proxy_any']}])
    C('L323.10', pp['informative'], 'see L323.6')
    C('L323.11', pp['informative'] - pp['informative_proxy_any'], 'arithmetic: 31 - 17')
    C('L323.12', pa['n_kill_units_json'], 'see L323.5')
    C('L323.13', pa['n_kill_units_json'] - pp['informative'], 'arithmetic: 43 - 31 (recomputed: %d borderline + %d unreadable)' % (pp['class_counts'].get('borderline', 0), pp['class_counts'].get('unreadable', 0)))
    X('L323.w1', 'published training lists are makers\' papers (no internet); the project record of them is research_autonomy/code/train_overlap.md '
      '(under code/, forbidden); other files only restate the conclusion (e.g. X18_information_ladder/RULES.md l.223).')
    X('L323.w2', 'the offset is a property of the reading code R3_explore/lib.py (forbidden); the only record is the narrative note '
      'R3_explore/relief/CHECK.md, problem 2, not a raw stored file.')
    C('L323.w3', 2, "items (1) and (2) of S5 'Two tries ...'; (1) backed by the X11 per-run rows, (2) was not built", 'structural count of the paper\'s list')
    C('L327.1', w, 'see L312.1')
    jr = ("needs the per-look log experiments/R3_explore/judge_log.jsonl (README rule 2); its name contains 'judge', forbidden by the "
          'blindness rules; no other per-look record found (per-test judge.log files are also named judge).')
    X('L327.2', jr)
    X('L327.3', jr)
    FM = ('forecast context/driver/X5_ideas.md 1.5 (written before any C1 score): D 35, B 18, A 17, C 15, E 15%; pass 35%. '
          'Outcome E (marks 1, 2 hold, 3 fails) per ledger R4.C1')
    C('L327.4', p_e, FM + '; chance given to E')
    C('L327.5', p_pass, FM + '; chance given to a pass')
    C('L329.w1', n_sources, 'sources B1, B2, B3 in R4_final/PROTOCOL.md Amendment 1; stage-1 records b1, b2 (+qwen), b3')
    C('L331.1', len(b1), '100 records per source in results/r4_B/*_stage1.jsonl = 100 stage1 ids in iLab data/r4/B/full/index.jsonl')
    C('L331.w1', len({r['family'] for r in b1}), 'family labels of the 100 photos, 10 each: DDAD, DIODE, ETH3D, FIORD, HAMMER, KITTI, NYUv2, RELLIS-3D, ZEDD, iBims-1')
    T7 = '%s + e_ens of iLab data/r4/B/truth/truth.jsonl; source error = e_ens + c on covered photos, photos equal (N3)'
    TA = 'Reading: ratio of sds on covered photos, Pearson r, photos equal (protocol Stage 1); the paper defines none.'

    def t7r(id_, key, stat, f):
        x = b[key]
        if stat == 'cov':
            C(id_, r4(x['coverage_pct']), (T7 % f) + '; covered %d of 100' % x['n_covered'])
            return
        if stat == 'spread':
            val = x['spread_ratio']
            alts = [{'label': 'sd of e_ens over all 100 photos', 'point': r4(x['alt_spread_ratio_sd_ens_all100'])},
                    {'label': 'families equal', 'point': r4(x['alt_families_equal_spread_ratio'])}]
            if 'alt_centre_spread_ratio' in x:
                alts.append({'label': 'against e_centre (error at photo centre)', 'point': r4(x['alt_centre_spread_ratio'])})
        else:
            val = x['corr']
            alts = [{'label': 'families equal', 'point': r4(x['alt_families_equal_corr'])}]
            if 'alt_centre_corr' in x:
                alts.append({'label': 'against e_centre (error at photo centre)', 'point': r4(x['alt_centre_corr'])})
        C(id_, r4(val), (T7 % f) + '; n = %d' % x['n_covered'], TA, alternatives=alts)
    F1, F2, FQ, F3 = 'results/r4_B/b1_stage1.jsonl', 'results/r4_B/b2_stage1.jsonl', 'results/r4_B/b2_qwen_stage1.jsonl', 'results/r4_B/b3_stage1.jsonl'
    F1v, F3v = 'iLab results/r4/B/b1_variants/first.jsonl', 'results/r4_B/b3_stage1.jsonl fields c_v1, covered_v1'
    for id_, k, s, f in [('L335.1', 'B1_painted_final', 'cov', F1), ('L335.2', 'B1_painted_final', 'spread', F1), ('L335.3', 'B1_painted_final', 'corr', F1),
                         ('L336.1', 'B2_molmo', 'cov', F2), ('L336.2', 'B2_molmo', 'spread', F2), ('L336.3', 'B2_molmo', 'corr', F2),
                         ('L337.1', 'B2_qwen', 'cov', FQ), ('L337.2', 'B2_qwen', 'spread', FQ), ('L337.3', 'B2_qwen', 'corr', FQ),
                         ('L338.1', 'B3_objects_final', 'cov', F3), ('L338.2', 'B3_objects_final', 'spread', F3), ('L338.3', 'B3_objects_final', 'corr', F3),
                         ('L341.1', 'B1_painted_first', 'spread', F1v), ('L341.2', 'B1_painted_first', 'corr', F1v),
                         ('L341.3', 'B3_objects_first', 'spread', F3v), ('L341.4', 'B3_objects_first', 'corr', F3v)]:
        t7r(id_, k, s, f)
    C('L343.w1', ns, 'see L318.w1')
    EM = ('iLab data/moge_eval/ETH3D/.index.txt: 454 photos; locked delivery_area 44 + pipes 14 + terrace 23 = 81; '
          'cross-check: results/dimed_errors/errors_44runs.npz holds the other 373 (N8)')
    C('L359.1', n_locked, EM, 'assumes the published runs cover the same 454 benchmark photos')
    X('L359.w1', 'event count (averages holding locked photos that were seen); recorded only in DECISIONS.md D104/D111 and NUMBERS.md N288 (forbidden); no per-event log exists.')
    X('L359.w2', 'negative claim about photo opens; no access log exists; the record is DECISIONS.md D104/D111 (forbidden).')
    X('L359.w3', 'needs commit time vs score time for every program (code/ forbidden); the one case is recorded in DECISIONS.md D47 (forbidden).')
    C('L505.2', n_locked, EM, note='dup of L359.1')
    C('L510.1', x12['total'], 'see L321.1')
    xm = 'X11 stage-2 per-run rows, iLab results/x11/stage2/*.1.jsonl (sha256 = stage2_results/ROWS.sha256), arm '
    C('L528.2', x11['grouped_runs'], xm + 'CP %d + R1 %d + LY %d' % (x11['grouped_by_arm']['CP'], x11['grouped_by_arm']['R1'], x11['grouped_by_arm']['LY']))
    C('L528.3', x11['grouped_by_arm']['CP'], xm + 'CP (coupling groups)')
    C('L528.4', x11['grouped_by_arm']['R1'], xm + 'R1 (random groups)')
    C('L528.5', x11['grouped_by_arm']['LY'], xm + 'LY (layer groups)')
    tw, sg = x11['two_in_a_row'], x11['single_crossing']
    TM = 'T_A = %.5f (SPEC 9.2); held = dev-A >= T_A at two scorings in a row, any averaging time (N6)' % x11['T_A']
    TR = "Reading: 'within .3 points of ordinary training' = reaching the SPEC target T_A; 'held' = two scorings in a row."
    C('L528.7', tw['OR']['held_any_tau'], xm + 'OR; ' + TM, TR,
      alternatives=[{'label': 'single crossing', 'point': sg['OR']['held_any_tau']}, {'label': 'tau 300 only', 'point': tw['OR']['held_per_tau'][2]}])
    C('L528.8', x11['n_runs_by_arm']['OR'], xm + 'OR (46 in part ordinary + 4 in part target)')
    C('L528.w1', tw['grouped_total_held_any_tau'], xm + 'CP, R1, LY; ' + TM, TR, alternatives=[{'label': 'single crossing', 'point': sg['grouped_total_held_any_tau']}])

    lst = json.load(open(os.path.join(root, 'research_autonomy/audits/A1_replication/LIST.json')))
    ids = [i['id'] for i in lst['items'] if i.get('group') == 'G14a_records']
    got = [it['id'] for it in items]
    assert sorted(got) == sorted(ids) and len(got) == len(set(got)), (set(ids) - set(got), set(got) - set(ids))
    order = {k: n for n, k in enumerate(ids)}
    items.sort(key=lambda it: order[it['id']])
    ambiguities = [
        "Table 6 row 1: classes = final verdicts after the second agent's check; testers' own verdicts give 27 / 3 / 0 / 3.",
        "Later search: 'between' (X1.K5) and 'OPEN' (X3.K24 part 0) counted as 'not shown'.",
        'L313.w1: baseline = ensemble L1; with L2 as baseline 1 half reaches 15%.',
        'Sharing one size = Gate 2 arm L2 vs L1; ETH3D one set of 10 places, bootstrap primary; exact and two-strata variants as alternatives.',
        'Table 7: spread = sd ratio on covered photos, photos equal, Pearson r, source error = e_ens + c; not defined in the paper.',
        "X11: 'within .3 points' = SPEC target T_A held at two scorings in a row, any averaging time; single crossing gives 21/50 and 1/146.",
        'PA1 recount uses the auditing agent\'s extracted bars and intervals; ends equal to the bar count as containing it (else 32 and 18).',
        'Narrow lens: lens-slope weighting not stated; it does not decide the count.',
    ]
    files_read = [
        'research_autonomy/reports/PAPER_DRAFT.md (sections 1, 3, 5.6, 6, S4, S5; Table 4)',
        'research_autonomy/audits/A1_replication/LIST.json, LIST.md (Tolerances, Blindness), recompute/TASKS.json',
        'research_autonomy/EXPERIMENT_LEDGER.jsonl',
        'research_autonomy/experiments/R3_explore/README.md, ideas_agents.json, */result.json (17 tests), */CHECK*.md (verdict lines; relief/CHECK.md l.1-17), {deshrink,focal-gain,observability,intervals}/PLAN.md (grep), dev*.json (structure only)',
        'research_autonomy/context/driver/R3_ideas_driver.md, X1_ideas.md..X9_ideas.md, X10_fresh_ideas.md (headings, ids, count lines), X5_ideas.md l.1-100',
        'research_autonomy/experiments/X12_reasoned_ideas/IDEAS.md, SPEC.md (1, 2.1-2.6), ideas_raw_optics.md; E28_trace.md, ideas_raw_test_time.md, MADE_UP_TESTS.md (grep)',
        'research_autonomy/experiments/R4_final/PROTOCOL.md l.1-78, A_lens/PLAN.md, A_lens/result.json + result_repaired.json (structure only)',
        'research_autonomy/results/r4_B/{b1,b2,b2_qwen,b3}_stage1.jsonl; results/r4_B/score/*.json (structure only, values not used)',
        'iLab iLab:vo/data/r4/B/truth/truth.jsonl, data/r4/B/full/index.jsonl, results/r4/B/b1_variants/first.jsonl',
        'research_autonomy/experiments/R2/PROTOCOL.md (grep, l.21-40); R2/gate2_*.json, g2_reliability.json (structure only, values not used)',
        'iLab results/g2/{eth3d,arkv,av2}/labels.jsonl; first lines of results/g2/eth3d/moge2.jsonl, av2/moge2.jsonl',
        'iLab results/r4/lens/*.jsonl (5), results/r4/lens_repair/unidepth_v2_DIODE.jsonl',
        'iLab results/x1/K1/counts.jsonl, counts_tight.jsonl; experiments/X1/K1/result.json (structure only), NOTES.md (grep)',
        'research_autonomy/experiments/X11_multilevel/AMENDMENT_2.md, SPEC.md (1-3, 6, 7, 9), stage2_results/ROWS.sha256, stage2_results/*.json (structure only); iLab results/x11/stage2/{ordinary,target,tune,edges}.1.jsonl',
        'research_autonomy/experiments/STOPPED_2026-12-23.md',
        'reasonedIdeas/other_directions_checks/power_audit/RULES.md, units.csv, units.json, extraction.json (structure only)',
        'research_autonomy/results/dimed_errors/README.md, errors_44runs.npz; iLab data/moge_eval/ETH3D/.index.txt',
        'research_reset/manifests/LOCKED_PARTITION_DISCLOSURE.md',
        'grep lines only: experiments/X26_k44_retest/RULES.md, X27_x11_design_a/RULES.md, X28_hammer_ruler/RULES.md, X29_verdict_ledger/BRIEF.md, reports/draft_check/EDITS.md, R10_new_sentences.md, PROJECT_CONTEXT/README.md, PROJECT_CONTEXT/RULES.md, DATASET_PROVENANCE.md, LITERATURE_REVIEW.md, DATASET_CANDIDATES.md, X13_small_model/allowed_and_known.md, X18_information_ladder/RULES.md',
    ]
    notes = ('85 rows computed, 10 cannot (L323.2-4, L323.w1, L323.w2, L327.2-3, L359.w1-w3). Counts come from idea files, '
             'per-test records and the ledger; Table 7 and its first versions, Gate 2 sharing and labels, the narrow-lens count, the '
             'K1 pilot, the PA1 recount, the X11 runs and the 81 locked photos from raw per-unit files (several copied read-only from '
             'iLab into raw/ with checksums). Seen before computing: ledger aggregates (Table 7, C1), relief/CHECK.md shift, own counts '
             'in IDEAS.md and the X idea files. Details: NOTES.md.')
    out = {'group': 'G14a_records', 'task': 'A1 blind replication, G14a_records', 'items': items,
           'files_read': files_read, 'ambiguities': ambiguities, 'notes': notes}
    with open(os.path.join(out_dir, 'recomputed.json'), 'w') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(len(items), sum(it['status'] == 'cannot' for it in items))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
