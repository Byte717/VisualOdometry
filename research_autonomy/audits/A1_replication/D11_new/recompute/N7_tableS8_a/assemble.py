# Assemble recomputed.json for group N7_tableS8_a from partA..partE outputs.
import json
import collections

HERE = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/D11_new/recompute/N7_tableS8_a'
A = json.load(open(HERE + '/partA.json'))
Bp = json.load(open(HERE + '/partB.json'))
CA = json.load(open(HERE + '/partC_A.json'))
CB = json.load(open(HERE + '/partC_B.json'))
Dd = json.load(open(HERE + '/partD.json'))
E = json.load(open(HERE + '/partE.json'))
P = A['points']
I = A['intervals_B1000_20seeds']
O = A['over_sets']
items = []

BOOT = ('places redrawn with replacement within each set (stratified), the same draws for both models (and for both feedings in changes); '
        'percentile 2.5/97.5 (numpy linear); 20 independent seeds x B = 1000, mean of the ends over seeds; '
        'per-photo e from results/dimed_errors/errors_44runs.npz (cut, published) and results/x22/records.jsonl.gz (frame W, whole; DIODE keeps its published errors); '
        '|e| averaged photos equal in a place, places equal in a set, sets equal; places NYUv2 photo number // 8 (157), DDAD frame // 80 (50), KITTI drives (28), ETH3D 10, iBims-1 photos (100), DIODE scans (20), HAMMER scenes (7); constant .0407 added to MoGe-2\'s e.')


def r1(x, nd=4):
    return None if x is None else round(float(x), nd)


def ival(id_, key, sub, method, ambiguity='', note='', alts=None):
    a = I[key][sub]
    it = dict(id=id_, status='computed', point=r1(P[key][sub]), lo=r1(a['lo']), hi=r1(a['hi']), lo_sd=r1(a['lo_sd']),
              hi_sd=r1(a['hi_sd']), n_seeds=20, B=1000, exact_interval=False, method=method + ' ' + BOOT,
              ambiguity=ambiguity, cannot_reason='', note=note)
    if alts:
        it['alternatives'] = alts
    items.append(it)


def pt(id_, value, method, ambiguity='', note='', alts=None, lo=None, hi=None, B=None, n_seeds=None):
    it = dict(id=id_, status='computed', point=value if isinstance(value, int) else r1(value), lo=lo, hi=hi, method=method,
              ambiguity=ambiguity, cannot_reason='', note=note)
    if B is not None:
        it['B'] = B
    if n_seeds is not None:
        it['n_seeds'] = n_seeds
    if alts:
        it['alternatives'] = alts
    items.append(it)


def cannot(id_, reason, method=''):
    items.append(dict(id=id_, status='cannot', point=None, lo=None, hi=None, method=method, ambiguity='', cannot_reason=reason))


def draws_count(key, word, under5=False):
    out = []
    for tag in ('draws_1000_1019', 'draws_indep100'):
        v = A[tag]['cls'][key]
        if under5:
            w = A[tag]['i90'][key]
            n = sum(1 for (lo, hi, c), (l9, h9) in zip(v, w) if c == word and l9 > -5 and h9 < 5)
        else:
            n = sum(1 for x in v if x[2] == word)
        out.append((n, len(v)))
    return out


DRAWM = ('20 further sets of draws, 10,000 place redraws each, generator default_rng([seed, j]).multinomial(P_j, 1/P_j, 10000) with seeds 1000..1019 and j the set index '
         '(NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER), row 0 = the data (X29 RULES R5(e)); count of seeds whose 95% percentile interval gives the printed word. '
         'Alternative: expected count 20 x share of 100 further independent seeds.')
DRAWAMB = 'The seeds 1000..1019 and the generator call are a method detail taken from the pre-run X29 RULES.md (the paper says only "20 further sets of draws"); any 20 seeds are a valid reading, so the independent-seed expectation is given as alternative.'


def draws_item(id_, key, word, under5=False, extra=''):
    (n, t), (m, tm) = draws_count(key, word, under5)
    pt(id_, n, DRAWM + extra, ambiguity=DRAWAMB, B=10000, n_seeds=20,
       alts=[dict(label='expected count over 100 independent seeds (%d of %d give the word)' % (m, tm), point=round(20.0 * m / tm, 2))])


OVM = ('Over sets: seven per-set place-equal mean |e| at the data (whole photos; DIODE published errors), d_s = ln(A_s/B_s), mean and sample sd over the 7 sets, '
       '95% t interval (6 df) d_bar +- t(.975,6) sd/sqrt(7), reported as gain 100(1-exp(.)) (X29b RULES R4).')
OVAMB = ('The paper says only "the seven sets as the sample; their ratios count equally" / "a t interval over their seven values"; the log-ratio (geometric) form is taken from the pre-run X29b RULES.md R4. '
         'Alternative: arithmetic mean of the seven per-set gains with a t interval.')


def over_item(id_, key):
    o = O[key]
    items.append(dict(id=id_, status='computed', point=r1(o['log_point']), lo=r1(o['log_lo']), hi=r1(o['log_hi']), exact_interval=False,
                      method=OVM, ambiguity=OVAMB, cannot_reason='',
                      alternatives=[dict(label='arithmetic mean of seven per-set gains, t interval 6 df', point=r1(o['arith_point']), lo=r1(o['arith_lo']), hi=r1(o['arith_hi']))]))


# ---- Row 14
ival('M719.2', 'R14_MA_over_c_whole_U', 'all7', 'Gain % of MetricAnything (point map) over MoGe-2 + .0407, whole photos (X22 frame W), unknown camera, seven sets.')
ival('M719.3', 'R14_MA_over_c_whole_U', 'without_DDAD', 'As M719.2 with DDAD left out (six sets, same draws of the other sets).')
pt('M719.5', P['R14_MA_over_c_cut_U']['all7'], 'Gain % of MetricAnything over MoGe-2 + .0407 on cut (published) photos, unknown camera, seven sets, places and sets equal (point at the data).',
   note='interval (20 seeds x B=1000): [%.2f, %.2f], class %s' % (I['R14_MA_over_c_cut_U']['all7']['lo'], I['R14_MA_over_c_cut_U']['all7']['hi'], I['R14_MA_over_c_cut_U']['all7']['cls']))
draws_item('M719.6', 'R14_MA_over_c_whole_U', 'ahead')
over_item('M719.7', 'R14_MA_over_c_whole_U')
# ---- Row 15
ival('M720.2', 'R15_UK_whole_U', 'all7', 'Gain % of UniK3D-L over MoGe-2, whole photos, unknown camera, seven sets.',
     note='mean-over-seeds lower end lies just above 0 (class ahead in 11 of 20 B=1000 seeds); the comparison is on the edge')
pt('M720.3', P['R15_UK_cut_U']['all7'], 'Gain % of UniK3D-L over MoGe-2 on cut (published) photos, unknown camera, seven sets (point at the data).',
   note='interval [%.2f, %.2f], class %s' % (I['R15_UK_cut_U']['all7']['lo'], I['R15_UK_cut_U']['all7']['hi'], I['R15_UK_cut_U']['all7']['cls']))
draws_item('M720.4', 'R15_UK_whole_U', 'not shown')
# ---- Row 16
ival('M721.2', 'R16_FG_whole_U', 'all7', 'Gain % of FoundationGeo-1.1 over MoGe-2, whole photos, unknown camera, seven sets.')
pt('M721.4', P['R16_FG_cut_U']['all7'], 'Gain % of FoundationGeo-1.1 over MoGe-2 on cut (published) photos, unknown camera, seven sets (point at the data).',
   note='interval [%.2f, %.2f], class %s' % (I['R16_FG_cut_U']['all7']['lo'], I['R16_FG_cut_U']['all7']['hi'], I['R16_FG_cut_U']['all7']['cls']))
draws_item('M721.5', 'R16_FG_whole_U', 'not shown')
# ---- Row 17
ival('M722.2', 'R17_UD_whole_U', 'all7', 'Gain % of UniDepthV2-L over MoGe-2, whole photos, unknown camera, seven sets.')
pt('M722.3', P['R17_UD_cut_U']['all7'], 'Gain % of UniDepthV2-L over MoGe-2 on cut (published) photos, unknown camera, seven sets (point at the data).',
   note='interval [%.2f, %.2f], class %s' % (I['R17_UD_cut_U']['all7']['lo'], I['R17_UD_cut_U']['all7']['hi'], I['R17_UD_cut_U']['all7']['cls']))
draws_item('M722.4', 'R17_UD_whole_U', 'behind')
over_item('M722.5', 'R17_UD_whole_U')
# ---- Row 18
for id_, key in (('M723.2', 'R18_UD_over_c_whole_U'), ('M723.3', 'R18_UK_over_c_whole_U'), ('M723.4', 'R18_FG_over_c_whole_U')):
    a = I[key]['all7']
    pt(id_, P[key]['all7'], 'Gain % over MoGe-2 + .0407, whole photos, unknown camera, seven sets, places and sets equal (point at the data).',
       note='interval (20 seeds x B=1000) [%.2f, %.2f], class %s' % (a['lo'], a['hi'], a['cls']))
d1 = A['draws_1000_1019']['cls']
n18 = sum(1 for a, b, c in zip(d1['R18_UD_over_c_whole_U'], d1['R18_UK_over_c_whole_U'], d1['R18_FG_over_c_whole_U'])
          if a[2] == 'behind' and b[2] == 'not shown' and c[2] == 'not shown')
di = A['draws_indep100']['cls']
m18 = sum(1 for a, b, c in zip(di['R18_UD_over_c_whole_U'], di['R18_UK_over_c_whole_U'], di['R18_FG_over_c_whole_U'])
          if a[2] == 'behind' and b[2] == 'not shown' and c[2] == 'not shown')
pt('M723.5', n18, DRAWM + ' A seed counts when all three words hold together (UniDepthV2-L behind, UniK3D-L and FoundationGeo-1.1 not shown).',
   ambiguity=DRAWAMB + ' "One count for three results" is read as: all three words hold in the same seed.', B=10000, n_seeds=20,
   alts=[dict(label='expected count over 100 independent seeds (%d of 100)' % m18, point=round(20.0 * m18 / 100, 2))])
SETS = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
base = {'R18_UD_over_c_whole_U': 'behind', 'R18_UK_over_c_whole_U': 'not shown', 'R18_FG_over_c_whole_U': 'not shown'}
chg = [s for s in SETS if any(I[k]['without_' + s]['cls'] != w for k, w in base.items())]
pt('M723.w1', len(chg), 'Each of the seven sets left out in turn (same draws of the others; whole photos, DIODE published); word of each of the three row-18 gains from the mean-over-seeds ends (20 x B=1000); count of sets that change any word.',
   ambiguity='Seven sets left out (as Table S8 lists DIODE for row 17); X29 RULES use the six re-run sets for whole rows; the count is the same with six.',
   note='closest: FoundationGeo-1.1 over +c without HAMMER %.2f [%.2f, %.2f] (behind in 4 of 20 B=1000 seeds)' % (P['R18_FG_over_c_whole_U']['without_HAMMER'], I['R18_FG_over_c_whole_U']['without_HAMMER']['lo'], I['R18_FG_over_c_whole_U']['without_HAMMER']['hi']))
nsh = sum(1 for k in base if O[k]['log_shown'])
pt('M723.w2', nsh, OVM + ' Count of the three row-18 gains whose t interval excludes 0.', ambiguity=OVAMB,
   alts=[dict(label='arithmetic per-set gains', point=sum(1 for k in base if O[k]['arith_shown']))],
   note='; '.join('%s %.1f [%.1f, %.1f]' % (k, O[k]['log_point'], O[k]['log_lo'], O[k]['log_hi']) for k in base))
# ---- Rows 19-22 (changes)
CH = 'Change of the gain over MoGe-2 (unknown camera), whole minus cut photos, percentage points, seven sets (DIODE identical both ways), the same redrawn places for both feedings, draw by draw.'
ival('M725.2', 'R19_MA_change_U', 'all7', CH + ' Model: MetricAnything.')
draws_item('M725.3', 'R19_MA_change_U', 'behind', extra=' Word "less" = interval below 0.')
ival('M726.3', 'R20_UK_change_U', 'all7', CH + ' Model: UniK3D-L.', note='90%% interval (5th/95th) mean over seeds [%.2f, %.2f]' % (I['R20_UK_change_U']['all7_90']['lo'], I['R20_UK_change_U']['all7_90']['hi']))
(n, t), (m, tm) = draws_count('R20_UK_change_U', 'not shown', under5=True)
(n2, _), (m2, _) = draws_count('R20_UK_change_U', 'not shown')
pt('M726.4', n, DRAWM + ' Word "no change shown, under 5" = 95% interval includes 0 and the 90% interval (5th/95th percentiles) lies inside (-5, 5).',
   ambiguity=DRAWAMB + ' Read as both parts of the word; "not shown" alone gives the alternative.', B=10000, n_seeds=20,
   alts=[dict(label='only "not shown" (95% interval includes 0)', point=n2), dict(label='expected count over 100 independent seeds (%d of 100)' % m, point=round(20.0 * m / tm, 2))])
ival('M727.2', 'R21_FG_change_U', 'all7', CH + ' Model: FoundationGeo-1.1.')
draws_item('M727.3', 'R21_FG_change_U', 'behind', extra=' Word "less" = interval below 0.')
ival('M728.2', 'R22_UD_change_U', 'all7', CH + ' Model: UniDepthV2-L.')
draws_item('M728.3', 'R22_UD_change_U', 'behind', extra=' Word "less" = interval below 0.')
chg = [s for s in SETS if I['R22_UD_change_U']['without_' + s]['cls'] != 'behind']
pt('M728.w1', len(chg), 'Each of the seven sets left out in turn, change of UniDepthV2-L\'s gain (whole minus cut), word from mean-over-seeds ends (20 x B=1000); count of sets that change "less".',
   ambiguity='Seven sets (DIODE included, its change is 0 by construction); with the six re-run sets the count is the same.',
   note='closest: without HAMMER %.2f [%.2f, %.2f], without KITTI %.2f [%.2f, %.2f]' % (P['R22_UD_change_U']['without_HAMMER'], I['R22_UD_change_U']['without_HAMMER']['lo'], I['R22_UD_change_U']['without_HAMMER']['hi'],
                                                                                    P['R22_UD_change_U']['without_KITTI'], I['R22_UD_change_U']['without_KITTI']['lo'], I['R22_UD_change_U']['without_KITTI']['hi']))
# ---- Row 23
ival('M730.4', 'R23_UK_whole_K', 'without_HAMMER', 'Gain % of UniK3D-L over MoGe-2, whole photos, true camera (both), HAMMER left out (six sets incl. DIODE with published true-camera errors).')
d1 = A['draws_1000_1019']['cls']
k4 = ['R23_MA_whole_K', 'R23_UK_whole_K', 'R23_FG_whole_K', 'R23_UD_whole_K']
n23 = sum(1 for t in zip(*[d1[k] for k in k4]) if all(x[2] != 'ahead' for x in t))
m23 = sum(1 for t in zip(*[di[k] for k in k4]) if all(x[2] != 'ahead' for x in t))
pt('M730.5', n23, DRAWM + ' Word "none shown" = none of the four models (MetricAnything, UniK3D-L, FoundationGeo-1.1, UniDepthV2-L) ahead of MoGe-2, whole photos, true camera, seven sets.',
   ambiguity=DRAWAMB, B=10000, n_seeds=20, alts=[dict(label='expected count over 100 independent seeds (%d of 100)' % m23, point=round(20.0 * m23 / 100, 2))])
pt('M730.w1', 4, 'Count of models of rows 13 to 17 present with frame W (whole) in results/x22/records.jsonl.gz besides MoGe-2: metricanything_pointmap, unik3d, foundationgeo, unidepth_v2 (moge2_normal only on 40 KITTI photos, not a row model).')
nk = sum(1 for k in k4 if I[k]['all7']['cls'] == 'ahead')
pt('M730.w2', nk, 'Count of the four models whose gain over MoGe-2 (whole photos, true camera, seven sets, DIODE published) has a 95% interval above 0 (mean-over-seeds ends, 20 x B=1000).',
   note='; '.join('%s %.1f [%.1f, %.1f]' % (k, P[k]['all7'], I[k]['all7']['lo'], I[k]['all7']['hi']) for k in k4))
# ---- Line 733
s13 = Bp['size_13_moge2plain']
pt('M733.1', s13['decided_log'], 'Over sets (cut photos, unknown camera, 7 sets, places equal per set at the data): d_s = ln(larger/smaller), 95% t interval (6 df); count of the 13 size pairs whose interval excludes 0.',
   ambiguity='Which pairs: the paper does not list them; the 13 are those of the pre-run X29b RULES R5 (MoGe-2 L/B/S, UniDepthV2-L/B/S, UniK3D-L/B/S, Depth Pro 2 L/B/S, MoGe-3 G/L); MoGe-2 L read as the plain MoGe-2 run. Log-ratio form from X29b R4.',
   alts=[dict(label='MoGe-2 L = moge2_vitl_normal', point=Bp['size_13_moge2normal']['decided_log']),
         dict(label='arithmetic per-set gains', point=s13['decided_arith']),
         dict(label='literal enumeration of all larger/smaller pairs in the 18 runs (16 pairs incl. Depth Pro 2 largest)', point=Bp['size_16_literal_18runs']['decided_log'])],
   note='all decided pairs are in the expected direction (%d)' % s13['expected_dir_log'])
pt('M733.2', s13['n_pairs'], 'Count of size pairs in the over-sets comparison: the list of the pre-run X29b RULES R5 (3+3+3+3+1).',
   ambiguity='The paper does not list the pairs; a literal enumeration of larger/smaller sizes of one model among the 18 runs gives 16 (Depth Pro 2 has four sizes incl. the largest; MoGe-2 three, as moge2_vitl_normal, ViT-B, ViT-S).',
   alts=[dict(label='literal enumeration among the 18 runs', point=Bp['size_16_literal_18runs']['n_pairs'])])
pt('M733.3', 21, 'Arithmetic: 7*6/2.')
pt('M733.w1', 7, 'Count: the eight large published models of line 758 (MoGe-2, MoGe-3, MetricAnything, UniK3D-L, FoundationGeo-1.1, Depth Pro 2 L, UniDepthV2-L, Depth Pro) minus the older Depth Pro.',
   ambiguity='The paper does not name the seven; read as line 758\'s eight without the older Depth Pro (X29b RULES R5: "the eight large models ... without the older Depth Pro").')
pt('M733.w2', Bp['large_newer7_L']['decided_log'], 'Over sets (cut, U, log ratios, t 6 df): count of the 21 pairs among MoGe-2, MoGe-3, MetricAnything, UniK3D-L, FoundationGeo-1.1, Depth Pro 2 L, UniDepthV2-L whose interval excludes 0.',
   ambiguity=OVAMB, alts=[dict(label='largest sizes of Depth Pro 2 and MoGe-3 instead', point=Bp['large_newer7_largest']['decided_log']),
                          dict(label='arithmetic per-set gains', point=Bp['large_newer7_L']['decided_arith'])])
# ---- Line 735
pt('M735.1', 18, 'Count of the published runs of section 5.5 (npz U runs minus MoGe-2, Metric3D v2 and MetricAnything depth map): 6 of Table 5 + 4 large + 8 smaller.')
NULL = ('Swap null (X29c RULES R4): 400 families from the cut, unknown-camera errors of the 18 runs and MoGe-2; in family i, one coin flip per place (mask rng default_rng([20261225, i]), rng.random(P_s) < .5 set by set in the order NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER), '
        'shared by all 18 runs, swaps the run\'s place errors with MoGe-2\'s; fixed draws default_rng([20261223, j]).multinomial(P_j, 1/P_j, 10000), row 0 = data; seven sets, places and sets equal.')
NULLAMB = 'Mask and draw generators are method details from the pre-run X29c/X29e RULES; the exact call sequence (rng.random(P) < .5 per set) is my guess. Independent replication (other mask, draw and synthetic seeds) given as alternative.'
pt('M735.3', 100.0 * CA['joint_family_error'], NULL + ' Joint band: studentized max-T, single step; c = 95th percentile over draws of max_m |(g_mb - g_m)/se_m|; a family errs if any of the 18 joint intervals g_m +- c se_m excludes 0. Percent of 400 families.',
   ambiguity='Unit of swapping not stated in the paper; place by place per X29c RULES R4. ' + NULLAMB,
   alts=[dict(label='independent replication (seeds 31000/32000)', point=round(100.0 * CB['joint_family_error'], 2))],
   note='%d of 400 families' % CA['joint_family_count'])
pt('M735.6', round(100.0 * CA['usual_pct_error'], 3), NULL + ' Single 95% percentile interval (the printed kind) of each of the 18 gains; percent of 7,200 comparisons whose interval excludes 0.',
   ambiguity=NULLAMB, alts=[dict(label='independent replication', point=round(100.0 * CB['usual_pct_error'], 3)),
                            dict(label='studentized single intervals (X29c "single")', point=round(100.0 * CA['stud_single_error'], 3))],
   note='%d of 7200' % CA['usual_pct_error_count'])
pt('M735.7', 7200, 'Arithmetic: 18 x 400.')
SYN = ('Synthetic plant (X29e RULES R3): 400 data sets (rng default_rng([20261227, i]); per set z ~ N(0,1) then eps ~ Laplace(0, 1/sqrt2)), real place counts; reference place means mu_s exp(sigma_s z - sigma_s^2/2), '
       'compared 0.9 b exp(tau_s eps)(1 - tau_s^2/2) (true gain 10%); mu_s, sigma_s (log sd, ddof 1) of MoGe-2 place means, tau_s sd of log(MetricAnything/MoGe-2) place means capped at .47 (U, cut); '
       'the fixed draws of the null; coverage of 10.0 by the 95% percentile interval.')
pt('M735.10', 100.0 * CA['synthetic']['coverage_calibrated'], SYN + ' Widened intervals: per-set draws M_s,0 + m_s (M_s,b - M_s,0), m_s = max(1, kappa f_s), f_s = sqrt(P/(P-1)) t(.975,P-1)/z(.975), kappa = %.2f = smallest grid value (0.70..3.00 by .05) with swap-null single percentile error <= 5.0%%.' % CA['kappa'],
   ambiguity=NULLAMB + ' sd convention (ddof) and draw order of z and eps not stated.',
   alts=[dict(label='independent replication', point=round(100.0 * CB['synthetic']['coverage_calibrated'], 2))])
pt('M735.13', 100.0 * CA['synthetic']['coverage_usual'], SYN + ' Ordinary (unwidened) percentile intervals.', ambiguity=NULLAMB,
   alts=[dict(label='independent replication', point=round(100.0 * CB['synthetic']['coverage_usual'], 2))])
fg = E['rows']['R6_foundationgeo']['widened']
items.append(dict(id='M735.15', status='computed', point=r1(fg['point']), lo=r1(fg['lo']), hi=r1(fg['hi']), lo_sd=r1(fg['lo_sd']), hi_sd=r1(fg['hi_sd']),
                  n_seeds=20, B=1000, exact_interval=False,
                  method='Gain %% of FoundationGeo-1.1 over MoGe-2, cut, unknown camera, seven sets, with widened intervals (kappa %.2f from the swap null; m_s: ETH3D %.3f, HAMMER %.3f, others 1). ' % (E['kappa'], E['m']['ETH3D'], E['m']['HAMMER']) + BOOT,
                  ambiguity='Widening method from the pre-run X29e RULES R2 (the paper says only "widened them until chance gave 5.0%").', cannot_reason='',
                  note='widened class %s (ahead in %d of 20 seeds)' % (fg['cls'], fg['cls_seeds']['ahead'])))
pt('M735.w1', len(CA['sets_widened']), 'Count of sets with m_s = max(1, kappa f_s) > 1 at kappa = %.2f: %s.' % (CA['kappa'], ', '.join(CA['sets_widened'])))
R6 = [k for k in E['rows'] if k.startswith('R6_')]
chg6 = [k[3:] for k in R6 if E['rows'][k]['usual']['cls'] != E['rows'][k]['widened']['cls']]
WM = 'Classes of the 18 runs over MoGe-2 (cut, U, seven sets) from mean-over-seeds ends (20 x B=1000), ordinary vs widened (kappa %.2f), same draws.' % E['kappa']
pt('M735.w2', len(chg6), WM + ' Count of runs whose class changes: ' + ', '.join(chg6) + '.')
# other rows
rowmap = collections.OrderedDict()
for k in E['rows']:
    if k.startswith('R6_'):
        continue
    if k.startswith('R7_'):
        r = 'row 7'
    elif k == 'R8_unik3d':
        r = 'row 9 (and row 8)'
    elif k.startswith('R8_'):
        r = 'row 8'
    elif k.startswith('R10_'):
        r = 'row 10/11'
    elif k.startswith('R12-17_'):
        r = {'MA': 'rows 12, 13', 'UK': 'rows 12, 15', 'FG': 'rows 12, 16', 'UD': 'row 17'}[k.split('_')[1]]
    elif k.startswith('R14-18_'):
        r = {'MA': 'row 14', 'UK': 'row 18', 'FG': 'row 18', 'UD': 'row 18'}[k.split('_')[1]]
    elif k.startswith('R19-22_'):
        r = {'MA': 'row 19', 'UK': 'row 20', 'FG': 'row 21', 'UD': 'row 22'}[k.split('_')[1]]
    elif k.startswith('R23_'):
        r = 'row 23'
    else:
        r = 'row ' + k[1:]
    rowmap.setdefault(r, []).append(k)
changed = {r: [k for k in ks if E['rows'][k]['usual']['cls'] != E['rows'][k]['widened']['cls']] for r, ks in rowmap.items()}
changed = {r: v for r, v in changed.items() if v}
rows_changed = set()
for r in changed:
    for x in r.replace('rows ', '').replace('row ', '').replace(' (and row 8)', '').split(', '):
        rows_changed.add(x)
pt('M735.w3', len(rows_changed), 'Every value entry of Table S8 rows 1-5, 7-23 (own constants of rows 2, 8, 9 refitted in every draw: weighted lower median of -e on the other six sets) under ordinary vs widened intervals, classes from mean-over-seeds ends (20 x B=1000); count of rows other than 6 with a changed entry. Changed comparisons: '
   + '; '.join('%s: %s' % (r, ', '.join(v)) for r, v in changed.items()) + '.',
   ambiguity='The changed entries are both edge comparisons whose ordinary class flips with the draws (UniK3D-L with own constants, ahead in 13 of 20 seeds; UniK3D-L whole photos U, ahead in 11 of 20); Table S8 prints them as not shown (Draws 6 and 4). Measured against the printed ordinary words, no other row changes (alternative).',
   alts=[dict(label='ordinary word taken as printed for the two edge comparisons (not shown)', point=0)],
   note='row 20 "under 5": widened 90%% interval [%.2f, %.2f] still inside +-5; row 2 widened [%.2f, %.2f] still ahead' % (E['rows']['R19-22_UK_change_U']['widened']['lo90'], E['rows']['R19-22_UK_change_U']['widened']['hi90'], E['rows']['R2']['widened']['lo'], E['rows']['R2']['widened']['hi']))
ah_u = [k[3:] for k in R6 if E['rows'][k]['usual']['cls'] == 'ahead']
ah_w = [k[3:] for k in R6 if E['rows'][k]['widened']['cls'] == 'ahead']
pt('M735.w4', len(ah_u), WM + ' Ahead with ordinary intervals: ' + ', '.join(ah_u) + '.')
pt('M735.w5', len(ah_w), WM + ' Ahead with widened intervals: ' + ', '.join(ah_w) + '.', note='UniK3D-L widened lower end %.2f (ahead in %d of 20 seeds)' % (E['rows']['R6_unik3d']['widened']['lo'], E['rows']['R6_unik3d']['widened']['cls_seeds']['ahead']))
dp = [r for r in ('depthpro2_b', 'depthpro2_s') if E['rows']['R6_' + r]['usual']['cls'] == 'behind' and E['rows']['R6_' + r]['widened']['cls'] != 'behind']
pt('M735.w6', len(dp), WM + ' Smaller Depth Pro 2 sizes (B, S) behind with ordinary and not behind with widened intervals: ' + (', '.join(dp) or 'none') + '.',
   note='depthpro2_b widened [%.2f, %.2f]; depthpro2_s widened [%.2f, %.2f]' % (E['rows']['R6_depthpro2_b']['widened']['lo'], E['rows']['R6_depthpro2_b']['widened']['hi'], E['rows']['R6_depthpro2_s']['widened']['lo'], E['rows']['R6_depthpro2_s']['widened']['hi']))
# ---- Line 737, 739
DD = 'DDAD scene of each of our 1,000 photos: last scene of experiments/X20_ddad_second_truth/scene_list.json whose first step <= the photo\'s step (reproduces our_photos of all 50 scenes); blocks = step // 80.'
pt('M737.3', Dd['ddad_blocks_mixing'], DD + ' Count of blocks holding photos of more than one scene.', note='blocks by number of scenes: %s; same with the duplicate photo val/001879/CAMERA_05 given the scene of val/000148/CAMERA_05' % Dd['ddad_scenes_per_block_hist'])
pt('M737.4', Dd['ddad_blocks_80'], 'Distinct DDAD frame-number blocks (step // 80) among our 1,000 photos.')
pt('M737.5', 215, 'Distinct values of the scenes field of NYU\'s official nyu_depth_v2_labeled.mat (sha256 2d724b0c..., read-only on iLab) at our 654 NYUv2 photo numbers (0-based index); 1,449 entries, 464 scenes overall, 0 shared with the other 795 photos.')
pt('M737.6', Dd['ddad_scenes_with_our_photos'], 'Distinct DDAD scenes holding our photos (scene_list.json, 50 validation scenes).')
pt('M737.7', Dd['ddad_drives_rule'], 'Scenes of experiments/X20_ddad_second_truth/scene_drives.json sorted by start time (CAMERA_01 file times); a new drive begins when a scene starts more than 60 s after the end of all earlier scenes.',
   ambiguity='Rule taken from the rule field of scene_drives.json and the PU1 RULES (the paper: "scenes at most 60 seconds apart count as one drive"). Alternative: consecutive start times more than 60 s apart start a new drive.',
   alts=[dict(label='consecutive starts > 60 s apart', point=Dd['ddad_drives_consecutive_starts_60s'])])
pt('M737.8', 82, 'Count of entries of the frozen statement list reasonedIdeas/other_directions_checks/place_units/claims_map.json (the "list" of PU1, written before its run).')
cannot('M737.9', 'Needs every one of the 82 listed statements recounted under the other place groupings. PU1 did this by running 15 repository programs (code/paper_numbers*.py, c1_score.py, x12/e28_*.py, x22/*.py, ...) with swapped place maps and aligning their printed lines; the blindness rules forbid opening repository code and the result files (RESULT.md, flips*), and reimplementing 82 statements of many kinds (Table 4 c and c_place, truth scatter, own constants, averages, network rows) is outside this group\'s raw-data scope. Looked at: claims_map.json (structure only), PU1 RULES.md.')
cannot('M737.10', 'The number of statements that could not be recounted, or only in part, is an outcome of PU1\'s harness run (which programs ran on the Mac, which lines aligned, hand attribution), recorded only in PU1 result files (RESULT.md, registered/not_recounted.csv) that the blindness rules forbid; claims_map.json\'s place codes and script notes do not determine "only in part".')
pt('M737.w1', Dd['ddad_mixing_min'], DD + ' Smallest number of scenes in a mixing block.')
pt('M737.w2', Dd['ddad_mixing_max'], DD + ' Largest number of scenes in a mixing block.')
pt('M739.4', Dd['nyu_blocks_256'], 'Distinct NYUv2 photo number // 256 among our 654 NYUv2 photos.')

order = json.load(open('/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/D11_new/recompute/TASKS.json'))['N7_tableS8_a']
byid = {it['id']: it for it in items}
assert set(byid) == set(order), (set(order) - set(byid), set(byid) - set(order))
items = [byid[i] for i in order]
for it in items:
    if it['status'] == 'computed' and isinstance(it['point'], float):
        it['point'] = round(it['point'], 4)
amb = [
    'Over-sets (benchmarks as the sample) form: paper says "their ratios count equally"; primary = mean of ln(A_s/B_s) with t(6) interval, back-transformed (pre-run X29b RULES R4); alternative = arithmetic mean of per-set gains.',
    '"Draws" counts: seeds 1000..1019 with default_rng([seed, set index]).multinomial, 10,000 draws (pre-run X29 RULES R5e); expected counts from 100 independent seeds given as alternatives.',
    'Leave-one-out for whole-photo rows: seven sets (DIODE included, as Table S8 row 17 lists DIODE); X29 RULES used six for whole rows; no count changes.',
    'Size pairs (line 733): the 13 pairs of the pre-run X29b RULES R5; a literal enumeration of the 18 runs gives 16 pairs (13 decided).',
    'Seven newer large models: line 758\'s eight large models without the older Depth Pro.',
    'Swap null, joint band, widening (kappa) and synthetic plant: method details from the pre-run X29c and X29e RULES; generator call order guessed.',
    'Widened-interval row count (M735.w3): two edge comparisons (UniK3D-L own constants; UniK3D-L whole U) are ahead under my mean-over-seeds ordinary intervals and not shown when widened; printed as not shown, so against the printed words no other row changes.',
    'DDAD drives: rule of scene_drives.json (new drive if a scene starts > 60 s after the end of all earlier ones); consecutive-start reading gives 25.',
]
out = dict(group='N7_tableS8_a', task='Table S8 (S9), first half of the rows, draft 11', items=items,
           files_read=[
               'research_autonomy/audits/A1_replication/D11_new/recompute/TASKS.json',
               'research_autonomy/audits/A1_replication/D11_new/LIST_D11NEW.json (my 63 rows only)',
               'research_autonomy/audits/A1_replication/D11_new/PAPER_d11b.md (lines 60-130, 214-252, 281-323, 505-560, 606-780)',
               'research_autonomy/audits/A1_replication/LIST.md (Tolerances, Blindness, Positive control)',
               'research_autonomy/results/dimed_errors/README.md',
               'research_autonomy/results/dimed_errors/errors_44runs.npz',
               'research_autonomy/results/x22/records.jsonl.gz',
               'research_autonomy/results/x22/log.txt (first 600 bytes, run header)',
               'research_autonomy/results/x22/.gitignore',
               'research_autonomy/experiments/X29_verdict_ledger/RULES.md (pre-run, method)',
               'research_autonomy/experiments/X29b_sets_as_unit/RULES.md (pre-run, method)',
               'research_autonomy/experiments/X29c_joint_band/RULES.md (pre-run, method)',
               'research_autonomy/experiments/X29d_equivalence/RULES.md (pre-run, method)',
               'research_autonomy/experiments/X29e_calibration/RULES.md (pre-run, method; its section 1 quotes two earlier null rates)',
               'research_autonomy/experiments/X20_ddad_second_truth/scene_list.json',
               'research_autonomy/experiments/X20_ddad_second_truth/scene_drives.json',
               'research_autonomy/experiments/X20_ddad_second_truth/ddad_val_scene_map.csv (first 3 lines)',
               'reasonedIdeas/other_directions_checks/place_units/RULES.md (PU1 pre-run rules)',
               'reasonedIdeas/other_directions_checks/place_units/claims_map.json (structure, count, place codes and script notes; no result file)',
               'iLab ilab3: /freespace/local/$USER/ml2_nyu/nyu_depth_v2_labeled.mat (scenes field only, read-only, plus sha256)',
               '~/.claude/.../memory/ilab-access.md (how to use the ilab helper)'],
           ambiguities=amb,
           notes=('Place labels: NYUv2 photo number // 8 and DDAD frame // 80 give 157 and 50 places, KITTI 28, ETH3D 10, iBims-1 100, DIODE 20, HAMMER 7, equal to Table 4 and to the place labels stored in x22 records; '
                  'the npz field pl alone makes every NYUv2/DDAD photo its own place (654/1000), so it is not used there. No S5 per-photo exception applies to these rows. '
                  'Intervals: 20 independent seeds x B=1000, mean ends and sd over seeds. Points at the data. Classes of comparisons from mean-over-seeds ends. '
                  'M737.9 and M737.10 cannot be recomputed within the blindness rules. Scripts: core.py, partA-E.py, assemble.py in this folder.'))
json.dump(out, open(HERE + '/recomputed.json', 'w'), indent=1, ensure_ascii=False)
print(len(items))
for it in items:
    print(it['id'], it['status'], it['point'], it.get('lo'), it.get('hi'), [a.get('point') for a in it.get('alternatives', [])])
