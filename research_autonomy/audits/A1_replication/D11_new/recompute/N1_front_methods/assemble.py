"""Assemble recomputed.json for group N1_front_methods from the stored outputs of this folder."""
import json

import numpy as np

D = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/D11_new/recompute/N1_front_methods/'


def J(name):
    return json.load(open(D + name))


def main(argc, *argv):
    c1 = J('compare18_B1000.json')
    c10 = J('compare18_B10000.json')
    o1 = J('ownconst_B1000.json')
    o5 = J('ownconst_B5000.json')
    ln = J('lines.json')
    dd = J('ddad_counts.json')
    s7 = J('s7_count.json')
    par = J('parity_x22.json')
    sc = J('ilab_moge_eval_scan.json')
    il = J('ilab_facts.json')
    items = []

    def add(i, **kw):
        d = {'id': i, 'status': 'computed', 'point': None, 'method': '', 'ambiguity': '', 'cannot_reason': ''}
        d.update(kw)
        items.append(d)

    def cannot(i, reason, amb=''):
        add(i, status='cannot', point=None, method='', ambiguity=amb, cannot_reason=reason)

    def count(R, comp, rule='mean'):
        n = 0
        for k, d in R['comps'].items():
            c, r = k.split('|')
            if c != comp:
                continue
            lo = np.array(d['lo'])
            if rule == 'mean' and lo.mean() > 0:
                n += 1
            if rule == 'clear' and (lo > 0).sum() >= 19:
                n += 1
            if rule == 'tset' and d['over_sets'][1] > 0:
                n += 1
        return n

    def loo_changes(R, comp):
        full = count(R, comp)
        ch = {}
        for s in ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']:
            n = sum(1 for k, d in R['loo'].items() if k.startswith(comp + '|') and np.mean(d[s]['lo']) > 0)
            if n != full:
                ch[s] = n
        return full, ch

    K = c10['comps']['K|moge2+c']['per_set']
    KK = c10['comps']['KK|moge2_withK+c']['per_set']
    n_k_better = sum(1 for v in K.values() if v > 0)
    n_kk_worse = sum(1 for v in KK.values() if v < 0)
    loso = o1['moge2_own_vs_plain_per_set']
    add('M16.5', point=n_k_better,
        method='errors_44runs.npz, published MoGe-2 run (unknown camera, cut photos); per set mean |e| of e+.0407 vs e '
               '(photos equal within place, places equal); count of sets where the gain is > 0. Per set %: '
               + json.dumps({k: round(v, 2) for k, v in K.items()}),
        ambiguity='The abstract attaches "on 4 of 7 sets" to the .0407 constant (7.9%); the row text says "fitted on the '
                  'other benchmarks". Primary: .0407 (fitted elsewhere, as for 7.9%). Point values per set, not intervals.',
        alternatives=[{'label': 'constant fitted on the other six benchmarks (LOSO weighted median), count of sets lowered',
                       'point': sum(1 for v in loso.values() if v > 0)}])
    add('M16.8', point=n_kk_worse,
        method='npz moge2_withK: per set gain of moge2_withK + .0407 over moge2_withK; count of sets with gain < 0 '
               '(constant raises error). Per set %: ' + json.dumps({k: round(v, 2) for k, v in KK.items()}),
        ambiguity='Row says "constant fitted on the other benchmarks"; paper text (5.5, S9 row 3) uses .0407. Primary .0407.')
    cp = ln['cplace_cut']
    for i in ['M16.12', 'M40.2', 'M386.1']:
        add(i, point=cp['mean'], lo=cp['t_lo'], hi=cp['t_hi'], lo_sd=0.0, hi_sd=0.0, n_seeds=None, B=None,
            exact_interval=False,
            method='c_place per benchmark from npz (unknown camera, cut): line error at a place = mean of members\' place '
                   'means of signed e (MoGe-2 + metricanything_pointmap; unidepth_v2 + unik3d); each line\'s set mean '
                   'over places subtracted; c = 2 mean(ab)/(mean a^2 + mean b^2). Mean over 7 sets; 95% t interval, 6 df. '
                   'Places: NYUv2 blocks int(id)//8 (157), DDAD int(step)//80 (50), KITTI drives 28, ETH3D 10, '
                   'iBims-1 100, DIODE scans 20, HAMMER 7. Per set: '
                   + json.dumps({k: round(v, 3) for k, v in cp['per_set'].items()}),
            ambiguity='' if i != 'M386.1' else 'Interval kind not stated at line 386; taken as the t interval of 5.3 '
                                               '(benchmarks as sample). Deterministic, so lo_sd = hi_sd = 0.')
    cw = ln['cplace_whole']
    add('M16.14', point=cw['mean'],
        method='As M16.12 on whole photos: x22 records.jsonl.gz frame W, cam U (own runs) for NYUv2, KITTI, ETH3D, '
               'iBims-1, DDAD, HAMMER (place field of the records); DIODE from npz (loader changes nothing there). '
               't interval [%.4f, %.4f]. Per set: %s' % (cw['t_lo'], cw['t_hi'],
                                                      json.dumps({k: round(v, 3) for k, v in cw['per_set'].items()})),
        ambiguity='DIODE taken from the published (cut) run because the paper says the loader changes nothing on DIODE.')
    add('M16.w1', point=count(c10, 'C'),
        method='18 published runs (Table 5 six + note: moge2_vitl_normal, moge3, moge3_vitg, depth_pro, and 8 smaller '
               'sizes) *_withK vs moge2_withK; gain in mean |e|, sets equal; stratified place redraw, same draws, '
               '20 seeds x B=10000 (and 20 x 1000: same count); count with mean lower end > 0.',
        note='B=1000 count %d; clear (>=19/20 seeds) %d' % (count(c1, 'C'), count(c10, 'C', 'clear')))
    for i in ['M16.w2', 'M394.w3']:
        add(i, point=count(c10, 'A', 'tset'),
            method='Per-set gains of the 18 runs over MoGe-2 (unknown camera, cut), 95% t interval over the 7 per-set '
                   'values (6 df); count with lower end > 0.')
    add('M38.w3', point=count(c10, 'A', 'tset') + count(c10, 'B', 'tset') + count(c10, 'C', 'tset'),
        method='t interval over 7 per-set gains for all 18 runs in each of the three comparisons (over MoGe-2; over '
               'MoGe-2 + .0407; true camera both); number with lower end > 0, summed: A %d, B %d, C %d.'
               % (count(c10, 'A', 'tset'), count(c10, 'B', 'tset'), count(c10, 'C', 'tset')))
    add('M38.w1', point=count(c10, 'A'),
        method='18 runs vs MoGe-2, unknown camera, cut, place redraw 20 seeds x B=10000; count with interval above 0 '
               '(mean lower end). Same with B=1000 (%d) and by the edge rule (%d).' % (count(c1, 'A'), count(c10, 'A', 'clear')))
    for i in ['M38.w2', 'M394.w1']:
        add(i, point=count(c10, 'B'),
            method='18 runs vs MoGe-2 + .0407 (unknown camera, cut), place redraw 20 seeds x B=10000; count with interval '
                   'above 0 (depthpro2_h, metricanything_pointmap). B=1000: %d; edge rule: %d.' % (count(c1, 'B'), count(c10, 'B', 'clear')),
            ambiguity='' if i == 'M394.w1' else 'Row also says "also when every model gets its own constant": that count '
                                                 'is M394.w2 (2 clear, UniK3D-L on the edge).')

    def own_counts(o):
        mean_n = sum(1 for j in o['lo'] if np.mean(o['lo'][j]) > 0)
        clear_n = sum(1 for j in o['lo'] if (np.array(o['lo'][j]) > 0).sum() >= 19)
        return mean_n, clear_n
    m1, cl1 = own_counts(o1)
    m5, cl5 = own_counts(o5)
    uk = np.array(o5['lo']['unik3d'])
    add('M394.w2', point=cl5,
        method='Each of the 18 runs and MoGe-2 with its own constant: for each benchmark, k = minus the weighted median of '
               'e on the other six (weights: photos equal within place, places within set, sets equal), refitted in '
               'every draw; gain over MoGe-2 with own constant. 20 seeds x B=5000 (and 20 x B=1000). Clear leads by '
               'the edge rule of 3.1 (>= 19 of 20 seeds with lower end > 0): depthpro2_h 20/20, MetricAnything 20/20, '
               'UniK3D-L %d/20 (point %.2f, mean lower end %.2f sd %.2f) -> on the edge.'
               % ((uk > 0).sum(), o5['point']['unik3d'], uk.mean(), uk.std(ddof=1)),
        ambiguity='"lead clearly": read as interval above 0 in >= 19 of 20 random starts (edge rule). Counting every mean '
                  'lower end > 0 instead gives %d (UniK3D-L included).' % m5,
        alternatives=[{'label': 'count of mean lower end > 0 (no edge rule), B=5000', 'point': m5},
                      {'label': 'edge rule, B=1000', 'point': cl1}])
    fa, cha = loo_changes(c10, 'A')
    fb, chb = loo_changes(c10, 'B')
    fc, chc = loo_changes(c10, 'C')
    add('M38.w4', point=int(bool(cha)) + int(bool(chb)) + int(bool(chc)),
        method='Leave one benchmark out (sets equal over the remaining six, same place draws, 20 seeds x B=10000); a '
               'count changes if its number of leads with interval above 0 differs. Ahead of MoGe-2 (%d): %s; ahead of '
               'MoGe-2+.0407 (%d): %s; true camera (%d): %s.' % (fa, json.dumps(cha), fb, json.dumps(chb), fc, json.dumps(chc)))
    add('M40.4', point=None, lo=cp['pred_lo'], hi=cp['pred_hi'], lo_sd=0.0, hi_sd=0.0, exact_interval=False,
        method='95% t prediction interval for one more benchmark from the seven c_place values (cut, unknown camera): '
               'mean +- t(.975, 6) * sd * sqrt(1 + 1/7), on the raw scale.',
        ambiguity='Level and formula not stated in the paper. Primary: raw-scale 95% t prediction interval (decided '
                  'before computing). Its upper end exceeds 1, the bound of c_place.',
        alternatives=[{'label': '95% t prediction interval on Fisher z = atanh(c_place), back-transformed',
                       'lo': None, 'hi': None}])
    # fill Fisher-z alternative
    from scipy.stats import t as tdist
    v = np.array(list(cp['per_set'].values()))
    z = np.arctanh(v)
    q = tdist.ppf(.975, 6)
    half = q * z.std(ddof=1) * np.sqrt(1 + 1 / 7)
    items[-1]['alternatives'][0]['lo'] = float(np.tanh(z.mean() - half))
    items[-1]['alternatives'][0]['hi'] = float(np.tanh(z.mean() + half))
    add('M40.w1', point=cp['n_positive'], method='Number of the seven per-benchmark c_place values (M16.12) above 0.')
    a4 = ln['avg4_without_rellis']
    add('M39.4', point=a4['point'], lo=a4['lo'], hi=a4['hi'], lo_sd=a4['lo_sd'], hi_sd=a4['hi_sd'],
        n_seeds=a4['n_seeds'], B=a4['B'], exact_interval=False,
        method='gate1 records zedd + fiord, arms ensemble/U and metricanything_pointmap/U, |e_med| averaged per place '
               '(ZEDD 46 places = photos, FIORD 4 scenes), places equal, the two sets equal; gain %; stratified place '
               'redraw within each set, same draw for both arms.')
    bl = ln['better_line_trueK']
    for i, s in [('M392.1', 'NYUv2'), ('M392.2', 'KITTI')]:
        d = bl[s]
        add(i, point=d['point'], lo=d['lo'], hi=d['hi'], lo_sd=d['lo_sd'], hi_sd=d['hi_sd'], n_seeds=d['n_seeds'],
            B=d['B'], exact_interval=False,
            method='True camera, npz *_withK: line error per place = mean of members\' place means of signed e; average '
                   'of the two lines = (a+b)/2; RMSE over places (redrawn with replacement); gain = 100(1 - RMSE(avg)/'
                   'min(RMSE(a), RMSE(b))), better line chosen again in each draw; %s places.' % d['n_places'],
            ambiguity='"Gain over the better line" read as the cut in root mean square error (Table 4 last column, '
                      'section 5.3).')
    add('M392.w1', point=ln['better_line_trueK_count_clear'],
        method='Same statistic as M392.1 on the ten sets (7 npz, ZEDD/RELLIS-3D/FIORD from gate1 /K arms); exact '
               'intervals (all n^n redraws, linear) for HAMMER, ETH3D, FIORD; count of sets with lower end > 0. Per set: '
               + json.dumps({s: [round(d['point'], 1), round(d['lo'], 1), round(d['hi'], 1)] for s, d in bl.items()}))
    add('M396.w2', point=n_kk_worse, method='Same as M16.8.')
    rm = ln['rellis_moge2']
    add('M396.w3', point=rm['ratio_K_over_U'],
        method='gate1 rellis.jsonl.gz (motion-compensated, the scored file), moge2/K and moge2/U, mean |e_med| with photos '
               'equal within the 20 places: %.4f / %.4f.' % (rm['K'], rm['U']),
        alternatives=[{'label': 'kind A from the printed .479 / .234', 'point': 0.479 / 0.234}])
    s7d = s7['90=down']
    for i in ['M16.w6', 'M386.w1']:
        add(i, point=s7d['n_cannot_be_judged'],
            method='X14 reader answers (answers/a*.csv, b*.csv) joined to result/key.json; S7 / SPEC 5 words applied per '
                   'set: proof, "does not fit", "fits", else "cannot be judged"; count of "cannot be judged". Per set: '
                   + json.dumps({s: v['word'][:16] for s, v in s7d['sets'].items()}),
            ambiguity='Key directions 90/270: read as image convention (90 = down); with 90 = up no reader finds any planted '
                      'fault, so that convention is implausible (it would give 10). The program check of SPEC 6, which can '
                      'only take "fits" away, was not applied (its output is not raw data): the count is a lower bound.',
            alternatives=[{'label': 'key direction 90 = up', 'point': s7['90=up']['n_cannot_be_judged']}])
    add('M16.w7', point=0,
        method='By the check\'s design (X14 READER.txt): readers judge only whether depth lies on the things in the photo; '
               '"Bad distance. You judge only the place in the photo" - no answer field judges distance, so on 0 of 10 sets.',
        ambiguity='A design property, not a measured count.')
    lat = ln['later_sets']
    add('M16.w3', point=len(lat), method='gate1_records: families ZEDD, RELLIS-3D, FIORD; photos %d (= %s).'
        % (sum(v['photos'] for v in lat.values()), '+'.join(str(v['photos']) for v in lat.values())))
    for i in ['M16.w5', 'M39.w3', 'M390.w1']:
        add(i, point=len(lat['ZEDD']['models_run']),
            method='Distinct single models with arms in gate1 records (all three sets): '
                   + ', '.join(lat['ZEDD']['models_run']) + ' (other arms are combinations).')
    add('M148.w1', point=len(lat), method='Later sets in gate1_records: ZEDD, RELLIS-3D, FIORD.')
    pc = c10['place_counts']
    add('M79.1', point=pc['NYUv2'], method='npz NYUv2 photos, blocks int(photo number)//8; equals x22 place labels.')
    add('M79.3', point=il['nyu_room_ids_json']['n_unique_room_id'],
        method='iLab pu1/nyu_room_ids.json (per-photo room id for our 654 photos, from NYU labelled file): unique ids.',
        ambiguity='Per-photo room-id file derived by the project from NYU\'s labelled .mat; the .mat itself is not stored, '
                  'so the mapping was not re-derived.')
    add('M79.4', point=pc['DDAD'], method='npz DDAD photos, blocks int(time step)//80; equals x22 place labels.')
    add('M79.6', point=dd['csv']['n_blocks_mixing'],
        method='X20 ddad_val_scene_map.csv (frame -> scene) and scene_list.json (same result): blocks with >= 2 scenes. '
               'Histogram scenes per block: ' + json.dumps(dd['csv']['hist_scenes_per_block']))
    add('M79.7', point=dd['csv']['n_scenes'], method='Distinct scene ids of the 1,000 DDAD photos (scene map csv).')
    add('M79.8', point=dd['drives_rule_end'],
        method='X20 scene_drives.json per-scene start/end times of our 50 scenes: sorted by start, new drive when a '
               'scene starts more than 60 s after the end of all earlier scenes.',
        ambiguity='"scenes at most 60 seconds apart": read as gap from the end of earlier scenes. The file\'s header also '
                  'states a group count (seen while opening). Gaps between consecutive starts instead give %d.'
                  % dd['drives_rule_starts_60s'],
        alternatives=[{'label': 'consecutive start times at most 60 s apart', 'point': dd['drives_rule_starts_60s']}])
    add('M79.9', point=rm['places'], method='gate1 rellis records: distinct place (scene) labels.')
    for i in ['M79.10', 'M148.5', 'M39.w2']:
        add(i, point=len(rm['drives']), method='gate1 rellis place labels <drive>_b<k>: distinct drive prefixes '
                                                + ', '.join(rm['drives']) + '.')
    add('M79.13', point=pc['HAMMER'], method='npz HAMMER place labels (scenes).')
    add('M79.w1', point=dd['csv']['max_scenes_in_block'], method='Maximum scenes in one DDAD block (see M79.6).')
    add('M99.w1', point=4,
        method='npz run list: runs with no partner of the other camera setting (beyond MoGe-2 and the 18): '
               'da3_metric_withK, depthvlm_withK, metric3d_v2, metric3d_v2_vitg_withK, metric3d_v2_vits_withK, '
               'metricanything_depthmap -> models da3_metric, depthvlm, metric3d_v2, metricanything_depthmap.',
        ambiguity='Assumes the unsuffixed metric3d_v2 and metricanything_depthmap runs are true-camera runs (paper S8: '
                  '"six runs of four models that we have only with the true camera"). By the _withK suffix alone: 3 models.',
        alternatives=[{'label': 'only runs named *_withK', 'point': 3}])
    add('M99.w2', point=6, method='Same list as M99.w1: six unpaired runs.',
        alternatives=[{'label': 'only runs named *_withK', 'point': 4}])
    add('M101.w3', point=8 - 3, method='Arithmetic from the paper: 8 real training sets minus 3 named.')
    Lw = {'NYUv2': 640, 'iBims-1': 640, 'KITTI': 750, 'DDAD': 1400, 'HAMMER': 1664, 'ETH3D': 2048, 'DIODE': 1024}
    stored = {s: sorted(set(int(k.split('x')[0]) for k in sc[s]['sizes'])) for s in
              ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']}
    smin = min(min(v) for v in stored.values())
    smax = max(max(v) for v in stored.values())
    for i, val, alt in [('M103.5', min(Lw.values()), smin), ('M103.6', max(Lw.values()), smax)]:
        add(i, point=val,
            method='Widths of the photos as fed after the MoGe-benchmark loader (x22 frame L "fed" sizes, one shape per '
                   'set; DIODE unchanged by the loader, stored 1024): ' + json.dumps(Lw),
            ambiguity='"photos 640 to 2,048 pixels wide" read as the photos on which the published errors were computed '
                      '(after the loader). Stored benchmark photos (iLab moge_eval, PIL headers) give widths %s.'
                      % json.dumps({s: v for s, v in stored.items()}),
            alternatives=[{'label': 'stored benchmark photos (before the loader)', 'point': alt}])
    medU = {k.split('|')[2]: v['median_abs'] for k, v in par.items() if k.startswith('e|U|')}
    medK = {k.split('|')[2]: v['median_abs'] for k, v in par.items() if k.startswith('e|K|')}
    add('M103.7', point=max(medU.values()),
        method='x22 frame L (own runs, photos through the loader, 179 photos of 6 benchmarks per model) vs npz published '
               'e of the same photos: median |difference| per model, maximum over the five models (unknown camera): '
               + json.dumps({k: round(v, 6) for k, v in medU.items()}) + '; true camera max %.6f.' % max(medK.values()),
        ambiguity='The paper\'s check (D97) may have used other photos; the stored per-photo data that pair own loader '
                  'runs with published errors are the x22 L records (179 photos, no DIODE). Read as max over models of '
                  'the per-model median absolute difference of e (ln units).',
        alternatives=[{'label': 'max over models and both camera settings', 'point': max(list(medU.values()) + list(medK.values()))}])
    add('M105.w2', point=len(il['ETH3D_scenes_in_npz_and_mb']),
        method='iLab data/mb/ETH3D (the project\'s own prepared photos without the loader, NOTE: prepared by prep_video '
               'eth()): distinct scenes of 373 photos.',
        ambiguity='Assumes mb/ETH3D is the ETH3D input of sections 5.6 and S2 (its NOTE names the video preparation).')
    add('M147.6', point=pc['ETH3D'], method='npz ETH3D place labels (= iLab mb/ETH3D scenes).')
    add('M147.7', point=il['moge_eval_ETH3D_scenes'], method='iLab data/moge_eval/ETH3D: scene folders.')
    add('M147.8', point=c10['photo_counts']['ETH3D'], method='npz ETH3D photos (= sum over the 10 scenes in moge_eval).')
    add('M147.9', point=il['moge_eval_ETH3D_photos'], method='iLab moge_eval/ETH3D: photos over all 13 scenes.')
    add('M147.w1', point=len(c10['photo_counts']), method='Distinct sets in npz: ' + ', '.join(c10['photo_counts']))
    add('M147.w2', point=len(il['ETH3D_left_out']), method='moge_eval scenes not in npz: ' + ', '.join(il['ETH3D_left_out']))
    dups = sc['DDAD_dup_images']
    add('M147.w3', point=len(dups),
        method='iLab moge_eval/DDAD: md5 of image.jpg of all 1,000 photos; byte-identical images under two photo ids, each '
               'with a different depth file (md5): ' + json.dumps([[x[0] for x in v] for v in dups.values()])
               + '; both pairs are in npz with slightly different published e.',
        ambiguity='Read as "photos whose image occurs twice in the evaluated set with different depth files". Two such '
                  'pairs found by exact image hash.')
    add('M147.w4', point=max(len(set(x[1] for x in v)) for v in dups.values()),
        method='Distinct depth-file md5 per duplicated image (each pair: 2).')
    add('M149.w1', point=2,
        method='reports/c1_training_data.csv families: of the real sets used for the size network / constant, the ones '
               'the paper also scores in 5.6/S2 are ARKitScenes and Argoverse 2 (other rows: CARLA, Hypersim, '
               'PanoInfinigen, TartanAir V2, MetricScenes).',
        ambiguity='Count of a list; the training file has 7 families in all.')
    add('M150.w1', point=1, method='Check-only set TUM-Ref: one set (iLab data/TUM-Ref holds one sequence, fr3_long_office).')
    add('M42.w1', point=2, method='experiments/X6_claim1/PROTOCOL.md (pre-run plan) names two data sets: Wanderland and '
                                  'MAN TruckScenes.')
    led = [json.loads(l) for l in open('/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/EXPERIMENT_LEDGER.jsonl') if l.strip()]
    later = [r for r in led if r['id'].startswith('X')]
    add('M48.w3', point=sum(1 for r in later if r.get('registered') is False),
        method='EXPERIMENT_LEDGER.jsonl (ids/registered fields only): later-search tests = ids starting with X (%d); '
               'registered = false: %s.' % (len(later), ', '.join(r['id'] for r in later if r.get('registered') is False)),
        ambiguity='Later search identified as the X-prefixed ledger entries; "rules fixed first" read as registered = true.')
    cannot('M26.6', 'Needs Table F.1 of [1] (per-data-set failure shares); no stored copy found and no internet; the npz '
                    'keeps only size factors, not delta1/AbsRel per photo.')
    cannot('M55.4', 'Needs Table 5 of [1] (or per-photo failure flags of its 12 known-camera models); not stored; npz has no '
                    'delta1; which 12 runs is not identifiable from the npz.')
    cannot('M42.w2', 'Absence of a person check is not recorded in any raw per-unit file.')
    cannot('M48.w1', 'Number of idea rounds with reject rules written first: narrative from the project log (N115); no raw '
                     'per-idea record identified.')
    cannot('M48.w2', '"Led to a method" is a judgement, not a field of any raw record; the 51/33 ideas are not in the ledger.')
    cannot('M48.w4', '"Led to a method" is a judgement, not a ledger field (statuses include "passed").')
    for i in ['M63.w1', 'M63.w2', 'M63.w3', 'M65.w1']:
        cannot(i, 'Count from a literature survey of other publications (no internet; survey files are summaries of '
                  'external work, not raw per-unit data).')
    cannot('M101.w1', 'Encoders of the four models come from their papers; no stored model papers found (local search, iLab '
                      'search); code/train_overlap.md is off limits.')
    cannot('M139.w1', 'Stored texts of the five model papers [10]-[14] not found locally (research_autonomy/literature, '
                      'context/) or on iLab (/common/users/$USER/vo, home, depth 4).')
    cannot('M149.w2', 'Training lists of the five models come from their papers / code/train_overlap.md (off limits); no '
                      'stored model papers found.')
    cannot('M148.w2', 'Location (campus) of RELLIS-3D drives is not in any stored record (gate1 records carry drive ids only).')
    cannot('M38.w5', 'The eight "older" models of S9 are listed only in code / result files of A3 CV1 (no pre-run SPEC or '
                     'RULES file); not recomputable from raw data without reading them.')
    return items


if __name__ == '__main__':
    import sys
    items = main(len(sys.argv), *sys.argv)
    order = json.load(open('/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/D11_new/recompute/TASKS.json'))['N1_front_methods']
    by = {d['id']: d for d in items}
    missing = [i for i in order if i not in by]
    extra = [i for i in by if i not in order]
    out = [by[i] for i in order if i in by]
    for d in out:
        for k, v in list(d.items()):
            if isinstance(v, (np.floating, np.integer)):
                d[k] = v.item()
    json.dump(out, open(D + 'items.json', 'w'), indent=1, default=float)
    print('items', len(out), 'missing', missing, 'extra', extra)
