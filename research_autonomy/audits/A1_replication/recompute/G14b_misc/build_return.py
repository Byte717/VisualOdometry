"""Builds recomputed.json for group G14b_misc from values.json (written by recompute_g14b.py)."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
V = json.load(open(os.path.join(HERE, 'values.json')))
items = []


def r(x, nd=6):
    return None if x is None else float(round(x, nd))


def add(id_, point, method, ambiguity='', **kw):
    d = {'id': id_, 'status': 'computed', 'point': point, 'method': method,
         'ambiguity': ambiguity, 'cannot_reason': ''}
    d.update(kw)
    items.append(d)


def cannot(id_, reason, ambiguity=''):
    items.append({'id': id_, 'status': 'cannot', 'point': None, 'method': '', 'ambiguity': ambiguity,
                  'cannot_reason': reason})


# ---- 3.1
add('L75.2', r(V['L75.2']['near_pct_exact'], 4),
    'Arithmetic: e = -.10 gives predicted/true = exp(-.10) = .9048, i.e. the scene is 100*(1-exp(-.10)) = 9.52% too near (sign as printed: a positive share of "too near").',
    'The paper says "about". First-order reading |e|*100 = 10.0% given as alternative.',
    alternatives=[{'label': 'first order, 100*|e|', 'point': 10.0},
                  {'label': '100*(exp(-.10)-1), signed', 'point': r(V['L75.2']['ratio_minus_1_pct'], 4)}])
# ---- 3.2 UniDepthV2 fault
cannot('L97.1', 'The set of photo sizes and the condition under which the public UniDepthV2 code returns a one-pixel-wide map are not stated in the paper or in any pre-run spec I may open (X6_claim1/PROTOCOL.md only says "a padding fault ... is repaired (D79)"). The condition lives in code and in DECISIONS.md (D79), both closed to me; no per-size raw record of the fault was found locally or on iLab (searched file names under results/ and experiments/).')
cannot('L97.w1', 'Needs the fault condition (which input sizes trigger the one-pixel-wide map) to test the sizes of our UniDepthV2 inputs; that condition is not stated in the paper or an allowed spec, and our stored records (gate1 records, results/x22) hold outputs of the repaired code, which cannot show the fault.')
# ---- 3.3
add('L111.1', 0.0, 'Input of the worked example as stated in the text (c = 0); nothing to compute.')
add('L111.2', r(V['L111.2'], 4), 'cut = 1 - sqrt((1+c)/2) at c = 0, in %.')
add('L111.3', 0.15, 'Input of the worked example as stated in the text (c = .15); nothing to compute.')
add('L111.4', r(V['L111.4'], 4), 'cut = 1 - sqrt((1+c)/2) at c = .15, in %.')
add('L111.5', 0.50, 'Input of the worked example as stated in the text (c = .50); nothing to compute.')
add('L111.6', r(V['L111.6'], 4), 'cut = 1 - sqrt((1+c)/2) at c = .50, in %.')
add('L113.7', r(V['L113.7'], 7), 'mean(a*b), a = (.10, -.05, .20), b = (.08, .02, .15): (.008 - .001 + .030)/3.')
add('L113.8', r(V['L113.8'], 7), 'mean(a^2) = (.01 + .0025 + .04)/3.')
add('L113.9', r(V['L113.9'], 7), 'mean(b^2) = (.0064 + .0004 + .0225)/3.')
add('L113.10', r(V['L113.10'], 5), 'c = 2*mean(ab)/(mean(a^2)+mean(b^2)) with unrounded means.')
add('L113.11', r(V['L113.11'], 4),
    'cut = 1 - sqrt((1+c)/2) with unrounded c, in %; identical to 1 - RMS((a+b)/2)/R.',
    'With the rounded c = .90 the cut is 2.53%; given as alternative.',
    alternatives=[{'label': 'from rounded c = .90', 'point': r(V['L113.11_from_rounded_c'], 4)}])
add('L113.12', r(V['L113.12'], 5), 'R = sqrt((mean(a^2)+mean(b^2))/2).')
add('L113.13', r(V['L113.13'], 5), 'RMS over the three places of (a+b)/2 = (.09, -.015, .175).')
add('L113.14', r(V['L113.14'], 5), 'RMS of line b = sqrt(mean(b^2)).')
add('L113.15', r(V['L113.15'], 3), '100*(RMS((a+b)/2)/RMS(b) - 1), unrounded intermediates.')
# ---- 4.2
add('L141.1', V['L141.1'],
    'Row count of results/dimed_errors/errors_44runs.npz (per-photo errors of the 44 published runs of [1] on the seven benchmarks): NYUv2 654, KITTI 652, ETH3D 373, iBims-1 100, DDAD 1000, DIODE 771, HAMMER 775. Place check against Table 4: stored labels give KITTI 28, ETH3D 10, iBims-1 100, DIODE 20, HAMMER 7 as in Table 4; for NYUv2 and DDAD the stored labels are per photo (654, 1000), and blocks of 8 photo numbers / 80 frame numbers (section 3.1) give 157 and 50 as in Table 4.',
    'The stored file leaves out the three locked ETH3D scenes (its README; 81 photos by S4, which counts 454 ETH3D photos). If "photos with published per-photo results" includes them the count would be 4,406 (from the paper\'s S4 count, not from a raw file). Primary: the stored file.',
    alternatives=[{'label': 'including the 81 locked ETH3D photos (count from S4 text)', 'point': 4406}])
# ---- 6 settings
reason_settings = ('The per-photo results of the settings comparison (makers\' defaults vs our settings at widths 380/816/1516 on Argoverse 2 photos) were not kept; the paper\'s own comment at line 354 says so, and no raw file was found by name locally (results/, experiments/) or on iLab (/common/users/$USER/vo/results). The remaining sources are a ruling (LEAD_RULING_settings.md) and decision records, which are closed to me.')
cannot('L354.2', reason_settings + ' The 32 photos are therefore not listed in any raw file I could open.')
cannot('L354.3', reason_settings)
cannot('L354.4', reason_settings)
cannot('L354.6', reason_settings)
cannot('L354.w1', reason_settings)
add('L354.w2', V['L354.w2']['n_sets'],
    'results/x22/records.jsonl.gz: photos run on the loader\'s cut frame (frame "L"): 179 photos from 6 sets (DDAD 50, HAMMER 39, NYUv2 33, KITTI 33, ETH3D 19, iBims-1 5); DIODE absent.')
cannot('L357.1', 'No stored record of a second run of the trained network (C1) on 120 photos was found outside folders closed to me: results/r4_C1/runs/b0..b2 hold one panel and panel_orig per run (4,663 photos each, both first runs), iLab /common/users/$USER/vo/results/r4/c1/b0..b2 hold the same; the only remaining candidates are under results/r4_C1/recount and results/r4/c1/recount (name contains "recount", closed) and FINAL_REPORT.md / DECISIONS.md (closed).')
cannot('L357.w1', 'Same as L357.1: which runs were repeated is recorded only in closed files (recount folders, FINAL_REPORT.md section 10, D65); no raw per-photo record of the repeat was found.')
# ---- S1
s = V['L457.1']
p = s['paper']
add('L457.1', r(p['point'], 4),
    'Share = b/a from the weighted least-squares fit p = c_set + a*t + b*E inside sets (set means removed, i.e. set intercepts), per K50\'s pre-run rule (experiments/X8/K50/AMENDMENT_1.md, NOTES.md). p = ln depth of network siglip2_B (SigLIP 2, trained on MetricScenes and PanoInfinigen), mean of its 5 seeds (results/x8/K50/siglip2_B_pred.npz); t = ln_depth_true and E = e_ens (error of the fixed average of four) per photo from K3\'s per_image.jsonl on iLab (/common/users/$USER/vo/results/x1/K3/full/per_image.jsonl; ids identical in order to the pred file). 330 photos, 198 places (K3 "scene"), 10 sets. Weights as section 3.1: photos equal within a place, places equal within a set, sets equal. Interval: places redrawn with replacement within each set (multinomial counts), the share refitted, 2.5/97.5 percentiles; 10 seeds x B = 1000.',
    'The paper does not define the statistic; the K50 pre-run rule gives b/a from p = c + a*t + b*E within sets and "K3\'s weights" without stating them. Primary weights follow section 3.1; alternatives: every photo equal (OLS), and places equal over all sets. e_ens of K3 is not identical to the mean of the four published errors (median |diff| .002 on 257 benchmark photos): it is K3\'s own ensemble error, which K50 says it uses.',
    lo=r(p['lo'], 4), hi=r(p['hi'], 4), lo_sd=r(p['lo_sd'], 4), hi_sd=r(p['hi_sd'], 4), n_seeds=10, B=1000,
    exact_interval=False,
    alternatives=[{'label': 'every photo equal (OLS with set intercepts)', 'point': r(s['photos']['point'], 4),
                   'lo': r(s['photos']['lo'], 4), 'hi': r(s['photos']['hi'], 4)},
                  {'label': 'photos equal within place, every place equal over all sets', 'point': r(s['places_pooled']['point'], 4),
                   'lo': r(s['places_pooled']['lo'], 4), 'hi': r(s['places_pooled']['hi'], 4)}],
    note='Slopes of the primary fit: a = %.4f, b = %.4f.' % (p['a'], p['b']))
cov_reason = ('The coverage comes from a simulation ("made-up worlds") whose world generator is not described in the paper or in a pre-run spec; it exists only in code (code/x8_floor.py and a reviewer\'s generator), which is closed to me. The pre-run note experiments/X8/K50/NOTES.md states coverage figures from that simulation but not its design, so they cannot be recomputed, only read.')
cannot('L457.4', cov_reason)
cannot('L457.5', cov_reason)
add('L457.w1', V['L457.w1']['n'],
    'Count of networks with predictions in results/x8/K50: dinov2_A, dinov2_B, siglip2_A, siglip2_B (4); AMENDMENT_1 names the same four heads.')
add('L457.w2', V['L457.w2']['n_sources_siglip2_B'],
    'siglip2_B_fit.json lists its training sources: MetricScenes and PanoInfinigen (2). That both passed a MoGe-2 filter is from the pre-run documents (AMENDMENT_1: MetricScenes filtered with MoGe-2; NOTES.md, lead\'s addition before fitting: PanoInfinigen went through C1\'s MoGe-2 filter too), not from a raw record.',
    'Filter membership is documented, not recomputed from raw data; only the number of sources (2) comes from a raw file.')
# ---- S2
for id_, key, cam in [('L465.2', 'L465.2', 'unknown camera'), ('L465.3', 'L465.3', 'true camera (_withK runs)')]:
    b = V[key]
    add(id_, r(b['root'], 5),
        'errors_44runs.npz, NYUv2, 654 photos, %s: a_i = mean(e moge2, e metricanything_pointmap), b_i = mean(e unidepth_v2, e unik3d) (lines of section 3.2); each centred on its NYUv2 mean over photos; mean over photos of the product (divide by n); square root.' % cam,
        'Photos equal ("counted per photo"). Alternatives: NYUv2 places as blocks of 8 photo numbers with places equal; and the uncentred mean product.',
        alternatives=[{'label': 'places = blocks of 8, places equal, centred', 'point': r(b['root_places_blocks8'], 5)},
                      {'label': 'uncentred mean product, photos equal', 'point': r(b['root_uncentred'], 5)}])
add('L465.1', V['L465.1'], 'Number of NYUv2 rows in errors_44runs.npz.')
add('L465.4', r(V['L465.4'], 3), '100*(exp(.067) - 1), from the printed .067.')
add('L465.5', r(V['L465.5'], 3), '100*(exp(.056) - 1), from the printed .056.')
# ---- S5 power
A = V['L524_assumed']
amb_assumed = ('The paper does not state the assumed spread, the test, its level or sidedness. The assumed paired spreads 0.15 / 0.25 / 0.40 (as a share of the reference model\'s mean |e|) were read from the KEY NAMES of experiments/R4_final/power.json (structure inspected, values not read, because the file holds aggregates, not per-unit inputs). Reading: "moderately" = the range 0.15 to 0.40. Formula: n = (z_.975 + z_.80)^2 * (sd/.05)^2, two-sided 5% level, 80% power, normal approximation; unrounded value reported (ceil would give 71 and 503).')
add('L524.3', r(A['0.15']['two_sided'], 2), 'n = 7.849 * (0.15/0.05)^2 places (paired z-test, two-sided 5%, power 80%), assumed paired spread 0.15 of the mean.',
    amb_assumed, alternatives=[{'label': 'one-sided 5%', 'point': r(A['0.15']['one_sided'], 2)}])
add('L524.4', r(A['0.4']['two_sided'], 2), 'n = 7.849 * (0.40/0.05)^2 places, assumed paired spread 0.40 of the mean.',
    amb_assumed, alternatives=[{'label': 'one-sided 5%', 'point': r(A['0.4']['one_sided'], 2)}])
PW = V['L524_power_per_set']
per = '; '.join('%s: %d places, sd/mean %.4f, n %.1f' % (k, v['places'], v['sd_over_mean_ref'], v['n_two_sided']) for k, v in PW.items())
amb_meas = ('The paper does not state the spread statistic, the grouping, the test or the level. Primary: one spread per set and per comparison (6 values; the grouping is taken from the key structure of power.json, values not read), range = min to max. Spread = SD (ddof 1) over places of the per-place difference of mean |e| (reference minus average of four, photos equal within a place), divided by the reference model\'s mean |e| over places; same formula as L524.3. RELLIS-3D from rellis.jsonl.gz (motion-corrected, as in Table 1). Alternatives: pooled over the 70 places (one value per comparison), denominator = mean of both arms, one-sided test.')
pool = V['L524_power_pooled_places']
alts_meas_lo = [{'label': 'pooled 70 places, lower of the two comparisons', 'point': r(min(v['n_two_sided'] for v in pool.values()), 1)},
                {'label': 'denominator mean of both arms, per set, min', 'point': r(V['L524_range_two_sided_mean_both'][0], 1)},
                {'label': 'one-sided 5%, per set, min', 'point': r(V['L524_range_one_sided'][0], 1)}]
alts_meas_hi = [{'label': 'pooled 70 places, higher of the two comparisons', 'point': r(max(v['n_two_sided'] for v in pool.values()), 1)},
                {'label': 'denominator mean of both arms, per set, max', 'point': r(V['L524_range_two_sided_mean_both'][1], 1)},
                {'label': 'one-sided 5%, per set, max', 'point': r(V['L524_range_one_sided'][1], 1)}]
add('L524.5', r(V['L524_range_two_sided'][0], 1),
    'Smallest n over the six set x comparison spreads from experiments/R2/gate1_records (ensemble/U vs metricanything_pointmap/U and vs unik3d/U, e_med). Per spread: ' + per,
    amb_meas, alternatives=alts_meas_lo)
add('L524.6', r(V['L524_range_two_sided'][1], 1),
    'Largest n over the same six spreads (see L524.5).', amb_meas, alternatives=alts_meas_hi)

order = json.load(open(os.path.join(HERE, '..', 'TASKS.json')))['G14b_misc']
byid = {d['id']: d for d in items}
assert set(byid) == set(order), set(order) ^ set(byid)
items = [byid[i] for i in order]

files_read = [
    'research_autonomy/reports/PAPER_DRAFT.md (lines 1-369, 440-665)',
    'research_autonomy/audits/A1_replication/LIST.json (my 41 rows)',
    'research_autonomy/audits/A1_replication/LIST.md (Tolerances, Blindness, G14b_misc table; heading list)',
    'research_autonomy/audits/A1_replication/recompute/TASKS.json (key list, my key)',
    'research_autonomy/results/dimed_errors/README.md',
    'research_autonomy/results/dimed_errors/errors_44runs.npz',
    'research_autonomy/experiments/R2/gate1_records/zedd.jsonl.gz, rellis.jsonl.gz, fiord.jsonl.gz (values); rellis_nocomp.jsonl.gz (arms/counts only)',
    'research_autonomy/results/x22/records.jsonl.gz; head of results/x22/moge2_1.jsonl; line counts of results/x22/*_1.jsonl, *_2.jsonl',
    'research_autonomy/results/x8/K50/siglip2_B_pred.npz, siglip2_A_pred.npz (structure), siglip2_A_fit.json, siglip2_B_fit.json, dinov2_A_fit.json, dinov2_B_fit.json (curves not printed)',
    'research_autonomy/experiments/X8/K50/AMENDMENT_1.md, NOTES.md (pre-run rule and build notes, for the K50 statistic and the networks\' sources)',
    'research_autonomy/experiments/R4_final/power.json (key structure only; values not read: aggregates)',
    'research_autonomy/experiments/X6_claim1/PROTOCOL.md (grep for setting/default/padding only; the grep printed its line 222, which states the settings averages that the paper prints; not used as a result)',
    'research_autonomy/experiments/X6_claim1/REVIEW_code.md, RUNBOOK.md, BLOCKERS.md (grep for "pad"/"one pixel" only)',
    'research_autonomy/results/r4_C1/runs/b0/panel/NYUv2.jsonl and panel_orig/NYUv2.jsonl (first lines), line counts of runs/b*/panel*/; file names in results/r4_C1/recount (listing only, nothing opened)',
    'directory/name listings: research_autonomy/experiments, results, experiments/X1, experiments/X6_claim1 subfolders, results/r4_C1',
    'iLab (read-only): /freespace/local/$USER/x1/K3/full/dev.jsonl (copied to raw/K3_dev.jsonl), /common/users/$USER/vo/results/x1/K3/full/per_image.jsonl (copied to raw/K3_per_image.jsonl); listings of /freespace/local/$USER/x1/K3/full, /common/users/$USER/vo/results/{x1/K3,x1/K3/full,x8/K50,r4,r4/c1/b0..b2} and name searches under /common/users/$USER/vo/results',
]
ambig = [
    'L75.2: "about 10%" - exact 9.52% vs first-order 10%.',
    'L141.1: the stored per-photo file excludes 81 locked ETH3D photos; 4,325 is the stored count, 4,406 would include them.',
    'L457.1: statistic and weights not in the paper; taken from the K50 pre-run rule (b/a from p = c + a t + b E inside sets); weights read as section 3.1 (alternatives given).',
    'L457.w2: filter membership from pre-run documents, only the source count from a raw file.',
    'L465.2/.3: photos equal and centred per line on NYUv2 (as the text says); alternatives with places as blocks and uncentred.',
    'L524.3/.4: assumed spreads (0.15, 0.40) taken from key names of power.json; test (two-sided 5%, 80%, z) is my reading; unrounded n reported.',
    'L524.5/.6: grouping per set x comparison (from power.json key structure), spread = SD of per-place paired differences of |e| over the reference mean; alternatives pooled / other denominator / one-sided.',
    'Place labels: stored labels in errors_44runs.npz are per photo for NYUv2 and DDAD; blocks of 8 / 80 numbers give Table 4\'s 157 and 50; other sets match Table 4.',
]
notes = ('Arithmetic rows from the paper\'s numbers with unrounded intermediates. S2 bound and 4.2 counts from errors_44runs.npz; S1 share from the K50 predictions and K3 per-photo truth/ensemble errors (copied read-only from iLab); S5 power from the Table 1 records with a normal-approximation paired power formula. '
         '11 rows cannot be recomputed: the UniDepthV2 fault (L97.1, L97.w1), the settings comparison (L354.2-.6, L354.w1: per-photo data not kept), the repeat of the trained network (L357.1, L357.w1: records only in closed recount folders / reports), and the coverage simulation of S1 (L457.4, L457.5: generator only in code).')
outj = {'group': 'G14b_misc', 'task': 'A1 blind replication, group G14b_misc', 'items': items,
        'files_read': files_read, 'ambiguities': ambig, 'notes': notes}
with open(os.path.join(HERE, 'recomputed.json'), 'w') as fh:
    json.dump(outj, fh, indent=1)
print(json.dumps([(d['id'], d['status'], d['point'], d.get('lo'), d.get('hi')) for d in items]))
