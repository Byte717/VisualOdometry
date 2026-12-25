"""Collects the outputs of s9_table.py, sim.py, pu2_test.py, cv1.py, x15gap_draws.py into recomputed.json."""
import json, sys
import numpy as np
D = __file__.rsplit('/', 1)[0]
s9 = json.load(open(D + '/s9_table_out.json'))
sim = json.load(open(D + '/sim_out.json'))
pu2 = json.load(open(D + '/pu2_out.json'))
cv = json.load(open(D + '/cv1_out.json'))
xg = json.load(open(D + '/x15gap_draws_out.json'))

items = []
AMB = []


def r(x, n=4):
    return None if x is None else float(round(x, n))


def boot(id_, key, method, ambiguity='', alts=None, note='', point=True):
    v = s9[key]
    it = dict(id=id_, status='computed', point=r(v['point']) if point else r(v['point']), lo=r(v['lo']), hi=r(v['hi']),
              lo_sd=r(v['lo_sd']), hi_sd=r(v['hi_sd']), n_seeds=v['n_seeds'], B=v['B'], exact_interval=False,
              method=method + ' Places per set: %s.' % v['S'], ambiguity=ambiguity, cannot_reason='', note=note)
    if alts:
        it['alternatives'] = alts
    items.append(it)
    return it


def alt_boot(label, key):
    v = s9[key]
    return dict(label=label + ' (lo_sd %.3f, hi_sd %.3f)' % (v['lo_sd'], v['hi_sd']), point=r(v['point']), lo=r(v['lo']), hi=r(v['hi']))


def alt_exact(label, key):
    ex = s9[key]['exact']
    return dict(label=label + '; all methods: ' + json.dumps({k: [round(a, 4), round(b, 4)] for k, (a, b) in ex.items()}),
                point=r(s9[key]['point']), lo=r(ex['linear'][0]), hi=r(ex['linear'][1]))


GAIN = '[gain, sets/places/photos equal, places redrawn within sets, same draws, 95% pct, 10 seeds x B=1000; NOTES.md]' or 'gain % = 100*(1 - M_a/M_b), M = mean|e| with photos equal in a place, places equal in a set, sets equal; 95% percentile interval, places redrawn with replacement within each set (same draws for both models), 10 seeds x B=1000, mean/sd over seeds.'
WHOLE = '[whole: x22 W for six sets, DIODE from npz]' or 'Whole photos: results/x22/records.jsonl.gz frame W (camera U or K) for NYUv2, KITTI, ETH3D, iBims-1, DDAD, HAMMER; DIODE from the published per-photo errors (errors_44runs.npz), since the loader changes nothing there (S8 / X22 SPEC).'
CUT = '[cut: npz published runs]' or 'Cut photos: published per-photo errors in errors_44runs.npz (runs without suffix = unknown camera, _withK = true camera).'
UNITS_AMB = ('Duplicate DDAD photo (val/001879/CAMERA_05 = val/000148/CAMERA_05): in alternative unit maps both rows get the unit of 000148 '
             '(PU1 pre-run RULES.md; the paper does not say this); the literal frame-number reading is given as an alternative where it matters.')

boot('M743.2', 'M743.2', 'UniK3D-L (unik3d) over MoGe-2 (moge2), whole photos, unknown camera, seven sets, paper places (NYUv2 n//8, DDAD frame//80). ' + WHOLE + ' ' + GAIN)
boot('M743.3', 'M743.3', 'As M743.2 with NYUv2 = 215 real rooms (NYU labelled file room ids, PU1 private scratch) and DDAD = 50 real scenes (X20 scene_list.json, last scene with first <= step). ' + WHOLE + ' ' + GAIN,
     ambiguity='Which grouping the column uses is not said (rooms+scenes or rooms+drives). Primary: NYUv2 rooms + DDAD scenes (PU1 run "real"). ' + UNITS_AMB,
     alts=[alt_boot('NYUv2 rooms + DDAD 23 drives', 'M743.3_drives')], note='Point not printed; returned anyway.')
boot('M743.4', 'M743.4', 'As M743.2 with four-times-larger blocks: NYUv2 n//32 (46 blocks), DDAD frame//320 (13 blocks). ' + WHOLE + ' ' + GAIN,
     ambiguity=UNITS_AMB, alts=[alt_boot('DDAD duplicate kept at its own frame number', 'M743.4_lit')])
boot('M744.2', 'M744.2', 'MetricAnything (metricanything_pointmap) over MoGe-2 plus .0407 (e + .0407), whole photos, unknown camera, KITTI left out (six sets), paper places. ' + WHOLE + ' ' + GAIN)
boot('M744.3', 'M744.3', 'As M744.2 with NYUv2 rooms and DDAD scenes. ' + GAIN,
     ambiguity='Rooms+scenes (primary) or rooms+drives not said. ' + UNITS_AMB, alts=[alt_boot('NYUv2 rooms + DDAD drives', 'M744.3_drives')])
boot('M745.2', 'M745.2', 'Depth Pro 2 L (depthpro2) over MoGe-2, cut photos, unknown camera, DIODE left out (six sets), NYUv2 rooms + DDAD 23 drive groups (X20 scene_drives.json). ' + CUT + ' ' + GAIN,
     ambiguity='"drives" names only DDAD; primary takes NYUv2 rooms with it (PU1 run "drive"). ' + UNITS_AMB,
     alts=[alt_boot('NYUv2 paper blocks + DDAD drives', 'M745.2_blocksNYU')], note='Point not printed; returned anyway.')
boot('M745.3', 'M745.3', 'UniK3D-L over MoGe-2, cut photos, unknown camera, DIODE left out, four-times blocks (NYUv2 n//32, DDAD frame//320). ' + CUT + ' ' + GAIN,
     ambiguity=UNITS_AMB, alts=[alt_boot('DDAD duplicate at its own frame', 'M745.3_lit')])
boot('M746.1', 'M746.1', 'Gain of MoGe-2 plus .0407 over MoGe-2, NYUv2 alone, whole photos (x22 W), true camera (K), 157 blocks; negative = more error. ' + GAIN)
it = boot('M746.2', 'M746.2', 'As M746.1 with the 6 largest blocks (n//256) as places. Primary: bootstrap like the other rows. ' + GAIN,
          ambiguity='With 6 places the interval could be exact (paper: sets with ten places or fewer are exact in Table 4); Table S9 does not say. Exact enumeration given as alternative.',
          alts=[alt_exact('exact enumeration of all 462 multisets (numpy linear)', 'M746.2')])
boot('M747.1', 'M747.1', 'As M746.1, unknown camera (U). ' + GAIN)
boot('M747.2', 'M747.2', 'As M747.1 with the 6 largest blocks. Primary: bootstrap. ' + GAIN,
     ambiguity='Exact vs redrawn interval with 6 places not said.', alts=[alt_exact('exact enumeration (numpy linear)', 'M747.2')])
CP = '[c_place, lines MoGe=(moge2,MA), Uni as stated; weighted moments with draw counts; NOTES.md]' or ('Lines: MoGe = mean of moge2 and metricanything_pointmap per photo, Uni = mean of unidepth_v2 and unik3d; line error at a place = mean over its photos; '
      'c_place = 2*cov_w(a,b)/(var_w(a)+var_w(b)) with place weights = draw counts/S (set averages re-taken in each draw); 95% percentile interval, 10 seeds x B=1000.')
boot('M748.1', 'M748.1', 'c_place, DDAD, whole photos (x22 W), unknown camera, 50 blocks. ' + CP)
boot('M748.2', 'M748.2', 'c_place, DDAD, whole photos, unknown camera, frame//320 blocks (13). ' + CP, ambiguity=UNITS_AMB,
     alts=[alt_boot('duplicate at own frame', 'M748.2_lit')], note='Point not printed; returned anyway.')
boot('M749.1', 'M749.1', 'c_place, DDAD, cut photos, unknown camera, Uni line = unik3d alone, 50 blocks. ' + CP)
boot('M749.2', 'M749.2', 'As M749.1 with frame//320 blocks (13). ' + CP, ambiguity=UNITS_AMB, alts=[alt_boot('duplicate at own frame', 'M749.2_lit')])
AVG = '[100(1-RMSE_avg/RMSE_better), better chosen per draw; cut, U; NOTES.md]' or ('Against the better line: 100*(1 - RMSE(avg)/min(RMSE_MoGe, RMSE_Uni)), RMSE over places of the place line errors (sqrt of weighted mean square), avg = (a+b)/2, '
       'better line chosen again in each draw; cut photos, unknown camera; lines as Table 4; 10 seeds x B=1000.')
boot('M750.1', 'M750.1', 'NYUv2, 157 blocks. ' + AVG)
boot('M750.2', 'M750.2', 'DDAD, 50 blocks. ' + AVG)
boot('M750.3', 'M750.3', 'NYUv2, n//32 blocks (46). ' + AVG, note='Point not printed; returned anyway.')
boot('M750.4', 'M750.4', 'DDAD, frame//320 blocks (13). ' + AVG, ambiguity=UNITS_AMB, alts=[alt_boot('duplicate at own frame', 'M750.4_lit')], note='Point not printed; returned anyway.')
C_ = '[c over places; _withK runs; NOTES.md]' or ('c = 2*mean_w(ab)/(mean_w(a^2)+mean_w(b^2)) over places; NYUv2, cut photos, true camera (_withK runs of moge2, metricanything_pointmap, unidepth_v2, unik3d); '
      '95% percentile interval, 10 seeds x B=1000.')
boot('M751.1', 'M751.1', '157 blocks. ' + C_)
boot('M751.3', 'M751.3', '215 real rooms. ' + C_)
boot('M751.5', 'M751.5', '6 largest blocks (n//256). Primary: bootstrap. ' + C_, ambiguity='Exact vs redrawn interval with 6 places not said.',
     alts=[alt_exact('exact enumeration (numpy linear)', 'M751.5')])

SIMM = '[PU1-rules two-level plant, eta2-calibrated; 90% interval from 10,000 redraws; % of 200 plants holding 0; mean of 10 plant sets; NOTES.md]' or ('Made-up data (PU1 pre-run RULES.md, positive control; the paper gives no model): per photo x = sqrt(s_r)u[room or scene] + sqrt(s_c)v[coarse: NYUv2 n//256, DDAD frame//800] + sqrt(1-s_r-s_c)noise, '
        'true mean 0; (s_r, s_c) on a .01 grid so the mean eta^2 over 2,000 plants matches the measured eta^2 (mean of MoGe and Uni lines, cut photos, unknown camera, block means; '
        'NYUv2: 8-blocks grouped by n//16 and n//64; DDAD: 80-blocks grouped by frame//160 and //400) within .03 each, else the closest (least squares). '
        'Statistic: place-equal mean; 90% percentile interval from 10,000 multinomial redraws of the unit; coverage = % of 200 plants whose interval holds 0. '
        'Point = mean over 10 independent sets of 200 plants.')
cal = {s: sim[s]['calibration'] for s in sim}
calnote = 'Calibration NYUv2: s_r=%.2f s_c=%.2f, plant eta2 %.3f/%.3f vs measured %.3f/%.3f (miss > .03, as the paper says); DDAD: s_r=%.2f s_c=%.2f, %.3f/%.3f vs %.3f/%.3f (within .03).' % (
    cal['NYUv2']['sr'], cal['NYUv2']['sc'], cal['NYUv2']['eta1'], cal['NYUv2']['eta2'], cal['NYUv2']['meas1'], cal['NYUv2']['meas2'],
    cal['DDAD']['sr'], cal['DDAD']['sc'], cal['DDAD']['eta1'], cal['DDAD']['eta2'], cal['DDAD']['meas1'], cal['DDAD']['meas2'])
SIM_AMB = 'Statistic, plant model, calibration distance and grid not in the paper; taken from PU1 pre-run RULES.md (closest-pair criterion and grid are my choice). Monte Carlo sd over plant sets given in note.'


def simrow(id_, s, unit, what):
    u = sim[s]['units'][unit]
    items.append(dict(id=id_, status='computed', point=r(u['cov_mean'], 2), method=what + ' ' + SIMM, ambiguity=SIM_AMB, cannot_reason='',
                      n_seeds=10, B=10000, note='sd over 10 plant sets %.2f points; first set (default_rng(7)) %.1f. Units: %d places. %s' % (u['cov_sd'], u['cov_seed7'], u['S'], calnote)))


simrow('M756.2', 'NYUv2', 'paper', 'NYUv2, 157 blocks of 8 photo numbers.')
simrow('M756.4', 'DDAD', 'paper', 'DDAD, 50 blocks of 80 frame numbers.')
simrow('M756.5', 'NYUv2', 'rooms', 'NYUv2, 215 real rooms as the redrawn unit.')
simrow('M756.6', 'DDAD', 'scenes', 'DDAD, 50 real scenes.')
simrow('M756.7', 'DDAD', 'drives', 'DDAD, 23 drive groups.')
simrow('M756.9', 'NYUv2', 'largest', 'NYUv2, 6 largest blocks (n//256).')
items.append(dict(id='M756.8', status='computed', point=6, method='Distinct values of n//256 over the 654 NYUv2 photo numbers in errors_44runs.npz.', ambiguity='', cannot_reason=''))
items.append(dict(id='M756.w1', status='computed', point=6, method='Same count as M756.8 (n//256 on NYUv2).', ambiguity='', cannot_reason=''))
items.append(dict(id='M756.11', status='computed', point=157, method='Distinct n//8 over the 654 NYUv2 photo numbers (matches Table 4).', ambiguity='', cannot_reason=''))
items.append(dict(id='M756.13', status='computed', point=50, method='Distinct frame//80 over the 1,000 DDAD photos (matches Table 4).', ambiguity='', cannot_reason=''))
for id_, s in (('M756.10', 'NYUv2'), ('M756.12', 'DDAD')):
    ne = sim[s]['units']['neff']
    items.append(dict(id=id_, status='computed', point=r(ne['mean'], 2), n_seeds=10,
                      method='N_eff = n * V_indep / V_true on the paper places (PU1 pre-run RULES.md): V_indep = mean over plants of s^2/n (between-place variance, ddof 1), V_true = variance over plants of the place-equal mean; same calibrated plants as the coverage rows; mean over 10 sets of 200 plants.',
                      ambiguity='Formula not in the paper; from PU1 RULES.md. ' + SIM_AMB, cannot_reason='',
                      note='sd over plant sets %.2f; with ddof 0: %.2f. %s' % (ne['sd'], ne['ddof0_mean'], calnote)))
PU2M = '[PU2-rules variant (a): room means minus type means, pairs by rank//2, eta2, 2,000 permutations, p=(k+1)/2001, mean of 10 seeds; checks 654/215/16 types/37 stretches pass]' or ('Room means (photos equal) of the line error (cut photos, unknown camera; line = mean of members per photo) for the 215 rooms, each minus the mean of its room type (rooms equal; 16 types from NYU labelled file, PU2 private scratch); '
        'rooms ordered by first photo number, paired by rank//2; statistic eta^2 between pairs; 2,000 permutations of the room values; p = (k+1)/2001 with k = #perm eta^2 >= observed; mean over 10 permutation seeds (first = default_rng(1)). '
        'Checks pass: 654 photos, 215 rooms, one type per room, 16 types, 37 stretches, 8 single-stretch types.')
PU2A = 'Test statistic, permutations, sidedness and p convention not in the paper; from PU2 pre-run RULES.md (variant (a), all types centred). Camera/feeding: unknown camera, cut photos (as PU2 RULES).'
pm = pu2['MoGe']['a_all_types_centred']; pu = pu2['Uni']['a_all_types_centred']
items.append(dict(id='M756.14', status='computed', point=r(pm['p_plus1_mean'], 4), method='MoGe line. ' + PU2M, ambiguity=PU2A, cannot_reason='', n_seeds=10, B=2000,
                  note='eta2 %.3f; k per seed %s; sd of p over seeds %.4f; p = k/2000 mean %.4f.' % (pm['eta2'], [x['k'] for x in pm['perms']], pm['p_plus1_sd'], pm['p_plain_mean']),
                  alternatives=[dict(label='p = k/2000 (no +1)', point=r(pm['p_plain_mean'], 4))]))
items.append(dict(id='M756.15', status='computed', point=r(pu['p_plus1_mean'], 4), method='Uni line. ' + PU2M, ambiguity=PU2A + ' Printed as an upper bound (below .001).', cannot_reason='', n_seeds=10, B=2000,
                  note='eta2 %.3f; k = 0 in all 10 seeds, so p = 1/2001 (or 0 without +1): below .001.' % pu['eta2'],
                  alternatives=[dict(label='p = k/2000 (no +1)', point=r(pu['p_plain_mean'], 4))]))

E = cv['eight']; L = cv['largest']
CVM = '[CV1-rules: 8 models, cut, U, 7 sets, paper places; own constant = weighted median of -e on other six sets, refitted per draw; shown if 2.5 pct > 0; 10 seeds x B=1000]' or ('Eight models (depth_pro, depthpro2, foundationgeo, metricanything_pointmap, moge2, moge3, unidepth_v2, unik3d), cut photos, unknown camera, seven sets, paper places; '
       'own constant of baseline b for set h = weighted median of -e_b over the other six sets (weights: sets equal, places equal, photos equal), refitted in every draw; '
       'leads 100*(1 - M_r/M_b) and 100*(1 - M_r/M_{b+c}); own-constant gain 100*(1 - M_{b+c}/M_b); shown if the 2.5 percentile > 0 (or 97.5 < 0); 10 seeds x B=1000 (counts decided on seed-mean ends).')
CVA = 'Weighted-median tie rule (lower median) and the place weighting of the fit are from the CV1 pre-run RULES.md ("the median that minimises mean |e + k|"), not the paper.'


def cvrow(id_, tab, key, extra=''):
    v = tab[key]
    items.append(dict(id=id_, status='computed', point=r(v['point']), lo=r(v['lo']), hi=r(v['hi']), lo_sd=r(v['lo_sd']), hi_sd=r(v['hi_sd']),
                      n_seeds=10, B=1000, exact_interval=False, method=extra + ' ' + CVM, ambiguity=CVA, cannot_reason=''))


cvrow('M758.1', E['ovc'], 'depthpro2>moge2', 'Lead of Depth Pro 2 L over MoGe-2 plus its own constant.')
cvrow('M758.6', E['own'], 'moge3', 'Own-constant gain of MoGe-3.')
cvrow('M758.7', E['own'], 'moge2', 'Own-constant gain of MoGe-2.')
cvrow('M758.8', E['own'], 'depth_pro', 'Own-constant gain of Depth Pro.')
cvrow('M758.9', E['own'], 'foundationgeo', 'Own-constant gain of FoundationGeo-1.1.')
xm = xg['median_smallest_visible_photo_equal']; xp = xg['median_smallest_visible_place_equal']
items.append(dict(id='M758.2', status='computed', point=r(xm['mean'], 3), n_seeds=10, B=10000,
                  method='X15 pre-run RULES.md part B (cited by CV1 rules as the source of 13.7): for each of the 28 pairs of the eight models, A_h = mean |e| over the photos of set h, Q = mean over 7 sets; per set redraw its places 10,000 times (others fixed), v_h = var of D = Q(a)-Q(b), u_h = v_h S_h/(S_h-1), H = t_.975(df) sqrt(sum u_h), Welch df; smallest visible gap = 100 H / max(Q(a),Q(b)); median over 28 pairs; places as X15 (DIODE 6 scenes, others paper places); mean over 10 seeds.',
                  ambiguity='The paper does not define "the gap these sets can just show" or which pairs; read as X15 median over the 28 pairs of the eight models (as CV1 rules state). Photo-equal A_h is the literal X15 reading.',
                  cannot_reason='', note='sd over seeds %.3f.' % xm['sd'],
                  alternatives=[dict(label='places equal within a set for A_h', point=r(xp['mean'], 3))]))
nshow = xg['n_not_shown_of_20']
items.append(dict(id='M758.3', status='computed', point=nshow, n_seeds=20, B=10000,
                  method='20 independent sets of 10,000 place redraws (seeds 501-520); in each, is the lead of Depth Pro 2 L over MoGe-2 plus its own constant shown? Count of sets that give the printed word (not shown). ' + CVM,
                  ambiguity='Read as the Depth Pro 2 L statement alone. ' + CVA, cannot_reason='',
                  note='lo over the 20 sets: mean %.2f, max %.2f.' % (np.mean([w['lo'] for w in xg['dp2l_over_moge2c_20draws']]), max(w['lo'] for w in xg['dp2l_over_moge2c_20draws']))))
raw = E['raw']; ovc = E['ovc']
shown = [k for k, v in raw.items() if v['lo'] > 0]
others = [k for k in shown if not k.endswith('>moge2')]
over_moge2 = [k for k in shown if k.endswith('>moge2')]
thr = E['ovc']['depthpro2>moge2']['point']
low = [k for k in others if ovc[k]['point'] <= thr]
absorbed = [k for k in others if ovc[k]['point'] <= 6.85 and ovc[k]['lo'] <= 0]
lost = [k for k in others if ovc[k]['lo'] <= 0]
items.append(dict(id='M758.5', status='computed', point=len(others), method='Count of shown raw leads (r over b, b != MoGe-2) among ordered pairs of the eight. ' + CVM, ambiguity=CVA, cannot_reason='',
                  note='Over: ' + ', '.join(others) + '. Baselines: %d.' % len(set(k.split('>')[1] for k in others))))
items.append(dict(id='M758.w3', status='computed', point=len(over_moge2), method='Count of models with a shown raw lead over plain MoGe-2. ' + CVM, ambiguity=CVA, cannot_reason='', note=', '.join(over_moge2)))
items.append(dict(id='M758.w5', status='computed', point=len(low), method='Of the shown leads over models other than MoGe-2, those whose lead over the older model plus its own constant is at most the Depth Pro 2 L lead over MoGe-2 plus its constant (%.2f%%). ' % thr + CVM,
                  ambiguity='"falls that low": primary = point lead over b+c <= the Depth Pro 2 L value; alternative = absorbed in CV1 sense (point <= 6.85 and not shown). ' + CVA, cannot_reason='',
                  note='Lowest leads over b+c among the 18: ' + ', '.join('%s %.2f' % (k, ovc[k]['point']) for k in sorted(others, key=lambda k: ovc[k]['point'])[:3]),
                  alternatives=[dict(label='point <= 6.85 and not shown (CV1 absorbed)', point=len(absorbed))]))
items.append(dict(id='M758.w6', status='computed', point=len(lost), method='Of the shown leads over models other than MoGe-2, those not shown over the older model plus its own constant. ' + CVM, ambiguity=CVA, cannot_reason='',
                  note=', '.join('%s lo %.2f (sd %.2f)' % (k, ovc[k]['lo'], ovc[k]['lo_sd']) for k in lost)))
own = E['own']
notshown = [k for k, v in own.items() if v['lo'] <= 0 <= v['hi']]
items.append(dict(id='M758.w7', status='computed', point=len(notshown), method='Count of the eight whose own-constant gain interval includes 0 (seed-mean ends). ' + CVM,
                  ambiguity='UniDepthV2-L is on the border: upper end %.3f (sd %.3f), below 0 in %d of 10 seeds; counted as shown (harm) by the seed-mean rule. ' % (own['unidepth_v2']['hi'], own['unidepth_v2']['hi_sd'], own['unidepth_v2']['seeds_hi_neg']) + CVA,
                  cannot_reason='', note='Not shown: ' + ', '.join(notshown) + '; ' + '; '.join('%s %.2f [%.2f, %.2f]' % (k, v['point'], v['lo'], v['hi']) for k, v in own.items()),
                  alternatives=[dict(label='UniDepthV2-L counted as not shown (border)', point=len(notshown) + 1)]))
rawL = L['raw']; ovcL = L['ovc']
shownL = [k for k, v in rawL.items() if v['lo'] > 0 and not k.endswith('>moge2')]
lowL = [k for k in shownL if ovcL[k]['point'] <= thr]
absL = [k for k in shownL if ovcL[k]['point'] <= 6.85 and ovcL[k]['lo'] <= 0]
items.append(dict(id='M758.w8', status='computed', point=len(lowL),
                  method='Same as M758.w5 with depthpro2_h and moge3_vitg in place of depthpro2 and moge3 (threshold kept at the Depth Pro 2 L lead %.2f%%). ' % thr + CVM,
                  ambiguity='"so low" as in M758.w5 (primary: <= the Depth Pro 2 L value; alternative: CV1 absorbed, point <= 6.85 and not shown). Whether leads over MoGe-2 count: primary no (sentence follows "of the 18 leads over other models"). FoundationGeo-1.1 over MoGe-3 g raw lead is a border membership (lo > 0 in 7 of 10 seeds). ' + CVA,
                  cannot_reason='', note='Shown leads over others: %d. Lowest over b+c: ' % len(shownL) + ', '.join('%s %.2f [%.2f, %.2f]' % (k, ovcL[k]['point'], ovcL[k]['lo'], ovcL[k]['hi']) for k in sorted(shownL, key=lambda k: ovcL[k]['point'])[:3]),
                  alternatives=[dict(label='CV1 absorbed (point <= 6.85, not shown): ' + ', '.join(absL), point=len(absL))]))
items.append(dict(id='M758.w4', status='computed', point=round(5.1 / 13.7, 4), method='Arithmetic from the printed values: 5.1 / 13.7 = .372, i.e. 5.1 < 13.7/2 = 6.85; the claim "less than half" holds. Returned value: the ratio (the printed .5 is the bound it is compared with).',
                  ambiguity='The printed number is the bound "half"; the recomputable quantity is the ratio 5.1/13.7.', cannot_reason='',
                  alternatives=[dict(label='half of 13.7 (the bound in points)', point=6.85), dict(label='ratio from my recomputed values %.2f / %.2f' % (thr, xm['mean']), point=r(thr / xm['mean'], 4))]))

FILES = [
 'research_autonomy/audits/A1_replication/D11_new/recompute/TASKS.json', 'research_autonomy/audits/A1_replication/D11_new/LIST_D11NEW.json',
 'research_autonomy/audits/A1_replication/D11_new/PAPER_d11b.md (lines 67-125, 225-250, 273, 500, 510-525, 546, 680-780)',
 'research_autonomy/audits/A1_replication/LIST.md (Kinds, Tolerances, Blindness)', 'research_autonomy/results/dimed_errors/README.md',
 'research_autonomy/results/dimed_errors/errors_44runs.npz', 'research_autonomy/results/x22/records.jsonl.gz',
 'research_autonomy/results/x22/log.txt (head)', 'research_autonomy/results/x22/SHA256.txt (head)', 'research_autonomy/results/x22/moge2_1.jsonl (first record)',
 'research_autonomy/experiments/X22_table5_uncut/SPEC.md', 'research_autonomy/experiments/X15_benchmark_check/RULES.md (part B)',
 'research_autonomy/experiments/X12_reasoned_ideas/SPEC.md (rule 5, via grep)', 'research_autonomy/experiments/X20_ddad_second_truth/scene_list.json',
 'research_autonomy/experiments/X20_ddad_second_truth/scene_drives.json', 'research_autonomy/experiments/X20_ddad_second_truth/ddad_val_scene_map.csv',
 'reasonedIdeas/other_directions_checks/place_units/RULES.md', 'reasonedIdeas/other_directions_checks/place_units/HASHES.txt',
 'reasonedIdeas/other_directions_checks/place_units/pu2/RULES.md', 'reasonedIdeas/other_directions_checks/place_units/pu2/HASHES.txt',
 'research_autonomy/audits/A3_claims/followups/CV1/RULES.md (pre-run rules only)',
 '/private/tmp/claude-501/s/183973490038/scratchpad/pu1_private/nyu_room_ids.json (per-photo room ids, read in place)',
 '/private/tmp/claude-501/s/183973490038/scratchpad/pu1_private/nyu_type_ids.json (per-photo room types, read in place)',
 '/private/tmp/claude-501/s/183973490038/scratchpad/pu1_private/ddad_step_scene.json (structure only, not used)']
AMBS = [
 'Table S9 column "Rooms, scenes or drives": which grouping per row is not said; primary rooms+scenes, rooms+drives for the "drives" row; alternatives given.',
 'DDAD duplicate photo in alternative unit maps: PU1 rule (unit of val/000148) used, literal frame reading as alternative; differences < .01 points/.008 in c.',
 'NYUv2 6-block intervals: redraw (primary) vs exact enumeration (alternative); the paper does not say.',
 'Line 756 simulation, effective places and p values: model, statistic and test from PU1/PU2 pre-run rules, not the paper; calibration criterion and grid are mine; Monte Carlo sd 2-3 points on coverages.',
 'Line 758: own-constant fit (weighted median, lower tie) from CV1 rules; "13.7 middle pair" read as X15 median over 28 pairs with photo-equal set means.',
 '"falls that low"/"so low": primary <= the Depth Pro 2 L lead (5.09); CV1 "absorbed" (<= 6.85, not shown) as alternative; M758.w8 = 0 vs 1.',
 'M758.w7: UniDepthV2-L own-constant harm on the border (hi -.04, sd .11): 3 vs 4.',
 'M758.w4 printed value is a bound (half); returned ratio 5.1/13.7.']
NOTES = 'Place counts reproduce Table 4 (157, 28, 10, 100, 50, 20, 7); rooms 215, scenes 50, drives 23. Scripts and outputs in recompute/N8_tableS8_b/; see NOTES.md.'
order = json.load(open(D + '/../TASKS.json'))['N8_tableS8_b']
byid = {i['id']: i for i in items}
missing = [i for i in order if i not in byid]
assert not missing, missing
items = [byid[i] for i in order]
for i in items:
    if i.get('ambiguity'):
        pass
json.dump(dict(group='N8_tableS8_b', task='N8_tableS8_b', items=items, files_read=FILES, ambiguities=AMBS, notes=NOTES), open(D + '/recomputed.json', 'w'), indent=1, ensure_ascii=False)
for i in items:
    print(i['id'], i['point'], i.get('lo'), i.get('hi'), [(a['label'][:40], a.get('point'), a.get('lo'), a.get('hi')) for a in i.get('alternatives', [])])
