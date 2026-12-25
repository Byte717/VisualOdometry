"""Assemble the return value for group N2_51_53_S1_S2 from the computed outputs."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from data import *
from lib import t_interval, t_prediction
from scipy import stats as sst
HERE = os.path.dirname(os.path.abspath(__file__))
L = json.load(open(HERE + '/lines_out.json'))
G = json.load(open(HERE + '/gains_out.json'))
S = json.load(open(HERE + '/guess_share_out.json'))
H = json.load(open(HERE + '/hammer_out.json'))
items = []

def r4(x):
    if x is None:
        return None
    if isinstance(x, (bool, np.bool_)):
        return int(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    return float(round(float(x), 4))

def add(id, point=None, method='', ambiguity='', lo=None, hi=None, boot=None, exact=None, alts=None, note='', status='computed', cannot=''):
    it = {'id': id, 'status': status, 'point': r4(point) if status == 'computed' else None, 'method': method,
          'ambiguity': ambiguity, 'cannot_reason': cannot}
    if boot is not None:
        it.update(lo=r4(boot['lo']), hi=r4(boot['hi']), lo_sd=r4(boot['lo_sd']), hi_sd=r4(boot['hi_sd']),
                  n_seeds=boot['n_seeds'], B=boot['B'], exact_interval=False)
    elif exact is not None:
        lo_a, hi_a = exact
        it.update(lo=r4(lo_a['linear']), hi=r4(hi_a['linear']), exact_interval=True,
                  lo_alts={k: r4(v) for k, v in lo_a.items()}, hi_alts={k: r4(v) for k, v in hi_a.items()})
    elif lo is not None or hi is not None:
        it.update(lo=r4(lo), hi=r4(hi), exact_interval=False)
    if alts:
        it['alternatives'] = alts
    if note:
        it['note'] = note
    items.append(it)

def neg(b):  # worse-by = -cut: swap and negate ends
    return {'lo': -b['hi'], 'hi': -b['lo'], 'lo_sd': b['hi_sd'], 'hi_sd': b['lo_sd'], 'n_seeds': b['n_seeds'], 'B': b['B']}

T4 = 'places as in Table 4 (NYUv2 index//8 = 157, DDAD frame//80 = 50, KITTI 28 drives, ETH3D 10 scenes, iBims-1 100 photos, DIODE 20 scans, HAMMER 7 scenes, ZEDD 46, RELLIS-3D 20 blocks, FIORD 4 scenes; counts checked against the stored labels)'
LINES = 'MoGe line = mean(moge2, metricanything_pointmap), Uni line = mean(unidepth_v2, unik3d) per photo, then place means (photos equal)'

# ---------- 5.1 ----------
g = G['M158.w3']
add('M158.w3', g['n_MetricAnything'], 'Leave-one-set-out: for each of the 7 benchmarks, the model of the fixed list of eight (moge2, moge3, metricanything_pointmap, unidepth_v2, unik3d, foundationgeo, depth_pro, depthpro2; published unknown-camera runs, errors_44runs.npz) with the smallest mean |e| over the other six sets, photos equal within a set (as 5.1 says), sets equal. Choices: ' + json.dumps(g['choice']),
    'Weighting: 5.1 says "with photos equal within a set"; with Table 4 places instead, DDAD also gets MetricAnything (7). Which checkpoint stands for MoGe-3 and Depth Pro 2 in the list: default names moge3, depthpro2 taken.',
    alts=[{'label': 'places equal within set (Table 4 places)', 'point': G['M158.w3_alt_places']['n_MetricAnything']}])
add('M160.w2', 3, 'Count of data sets in experiments/R2/gate1_records with the fixed average (arm ensemble/U) scored: ZEDD, RELLIS-3D, FIORD (rellis_nocomp is a second file of the same set).')
g = G['M175.5']
add('M175.5', g['point'], 'Seven benchmarks, published unknown-camera runs (cut). Average = mean of signed e of metricanything_pointmap, foundationgeo, unidepth_v2, unik3d per photo; gain = 100(1 - M_avg/M_MA), M = mean over sets of mean over places of mean over photos of |e|; ' + T4 + '; stratified place bootstrap, same draws for both, percentile.', '', boot=g)
g = G['M175.6']
add('M175.6', g['point'], 'As M175.5 on whole photos: results/x22/records.jsonl.gz frame W, cam U for NYUv2, KITTI, ETH3D, iBims-1, DDAD, HAMMER (3,554 photos); DIODE keeps its published errors (S8: not run again, loader changes nothing). Places as Table 4 (x22 place labels agree with index//8 and frame//80).',
    'KITTI also has frame R (resized whole photos) for the Uni models in x22; frame W used.', boot=g)
g = G['M175.8']
add('M175.8', g['point'], 'TUM-Ref whole (uncut) photos: our runs read from iLab results/tumref/*.jsonl (fov_gt 61.73 deg = native TUM fr3 camera, hence uncut; results/tumref_eval has the loader-cut photos), reg U, e_med; average = mean of signed e of the four models; gain = 100(1 - mean|avg|/mean|MA|) over 215 photos of one scene, photos equal.',
    'Which iLab folder holds the uncut photos was inferred from the stored field of view (61.73 deg = 2 atan(320/535.4)); the other folder has 61.05 deg.')
add('M175.w1', 1, 'Distinct scene field in the TUM-Ref records (iLab results/tumref): fr3_long_office only.')
g = G['M177']
add('M177.w2', g['n_single'], 'Single-model arms with unknown camera in the gate1 records of ZEDD, RELLIS-3D, FIORD: ' + ', '.join(g['single_model_arms_U']) + '. Mean |e| (places equal, sets equal): ' + json.dumps({k: round(v, 4) for k, v in g['M_sets_equal'].items()}) + ' (UniK3D-L smallest).')
g = G['M179.5']['ens_vs_uk']
add('M179.5', None, 'RELLIS-3D gate1 records (rellis.jsonl.gz), arms ensemble/U (log-depth average of four) and unik3d/U; excess = 100(M_avg/M_UniK3D - 1), M = mean over the 20 blocks of block mean |e|; whole drives (scene prefix 00000..00004, 4 blocks each) redrawn with replacement, 10 seeds x 1000, percentile. Point (not printed in this row) = %.2f.' % G['M179.5']['point']['ens_vs_uk'],
    'The text does not call this interval exact; with 5 drives an exact enumeration (5^5 draws) is possible and is given as alternative. RELLIS file: rellis.jsonl.gz taken as primary; rellis_nocomp.jsonl.gz differs on 193 of 200 photos (paper does not name either).',
    boot=g, alts=[{'label': 'exact, all 5^5 drive draws', 'lo': r4(g['exact_lo_alts']['linear']), 'hi': r4(g['exact_hi_alts']['linear'])},
                  {'label': 'rellis_nocomp.jsonl.gz, exact', 'point': r4(G['M179.5_nocomp']['point']['ens_vs_uk']), 'lo': r4(G['M179.5_nocomp']['ens_vs_uk']['exact_lo_alts']['linear']), 'hi': r4(G['M179.5_nocomp']['ens_vs_uk']['exact_hi_alts']['linear'])}])
items[-1]['point'] = None

# ---------- 5.3 ----------
g = G['M227.3']
add('M227.3', g['point'], 'Seven benchmarks, published unknown-camera runs; line error per photo = mean of members (MoGe: moge2, moge3, metricanything_pointmap; Uni: unidepth_v2, unik3d; FoundationGeo: foundationgeo; Depth Pro: depth_pro, depthpro2); four-line average = mean of the four line errors (signed); gain = 100(1 - M_avg/M_ref) with ref = depthpro2_h; places = stored labels (every photo of NYUv2, DDAD, iBims-1 a place; KITTI drives, ETH3D scenes, DIODE scans, HAMMER scenes); stratified place bootstrap. M_avg = %.4f, M_ref = %.4f.' % (g['M_num'], g['M_den']),
    '"Largest Depth Pro 2" read as run depthpro2_h (sizes s, b, default L, h; the default depthpro2 is the L of the five-model average and of Table 3''s lines). Four-line average read as mean of line means, not of all eight models.',
    boot=g, alts=[{'label': 'ref = depthpro2 (L)', 'point': r4(G['M227.3_alt_depthpro2L']['point']), 'lo': r4(G['M227.3_alt_depthpro2L']['lo']), 'hi': r4(G['M227.3_alt_depthpro2L']['hi'])},
                  {'label': 'average of all eight member models equally', 'point': r4(G['M227.3_alt_equal_models']['point']), 'lo': r4(G['M227.3_alt_equal_models']['lo']), 'hi': r4(G['M227.3_alt_equal_models']['hi'])}])
f2s, sl = ddad_scene_of_step(); grp, ng = ddad_drive_groups()
add('M235.1', ng, 'DDAD: per-scene start/end times in experiments/X20_ddad_second_truth/scene_drives.json (scenes list); scenes sorted by start, a new drive begins when a scene starts more than 60 s after the end of all earlier scenes; all 50 scenes of our 1,000 photos (scene_list.json step map reproduces our_photos for every scene) fall in %d drives.' % ng,
    'The file also states a group count in its header, which I saw when inspecting its structure; my count is from the per-scene times.')
add('M235.2', len(G['M179.5']['drives']), 'Distinct drive prefixes (00000..00004) of the 20 RELLIS-3D block labels in gate1 records.')
cu = L['cutU/t4']
dag = [s for s in SETS7 + SETS3 if cu[s]['truth_scatter_needed'] > cu[s]['scatter_steadier']]
fr = {}
for s in dag:
    if cu[s]['exact']:
        fr[s] = 100 * cu[s]['feasible_frac']
    else:
        fr[s] = 100 * cu[s]['boot']['feasible_frac']['mean']
desc = 'Daggered sets recomputed (needed truth scatter sqrt(cov(a,b)) of centred place means > sqrt of the smaller line variance): %s. Share of place redraws with cov(a,b) <= min(var a, var b) (a wrong truth could give all of c_place), unknown camera, cut, Table 4 places: %s (KITTI, iBims-1: 10 seeds x 1000; FIORD exact over all 4^4 draws, degenerate draws counted as feasible).' % (dag, json.dumps({k: round(v, 2) for k, v in fr.items()}))
amb = 'Degenerate redraws (one place drawn 4 times on FIORD; zero variance) counted as "could give all of it"; excluding them FIORD gives %.1f%%. FIORD by bootstrap instead of exact: %.1f%%.' % (100 * cu['FIORD']['feasible_frac_nondeg'], 100 * cu['FIORD']['boot']['feasible_frac']['mean'])
add('M235.3', min(fr.values()), desc + ' Low end = min over the three.', amb, note='sd over seeds: KITTI %.2f, iBims-1 %.2f percentage points' % (100 * cu['KITTI']['boot']['feasible_frac']['sd'], 100 * cu['iBims-1']['boot']['feasible_frac']['sd']))
add('M235.4', max(fr.values()), desc + ' High end = max over the three.', amb)
add('M235.w1', len(SETS7 + SETS3), 'Sets with per-photo errors of both lines and Table 4 place labels: 7 benchmarks (errors_44runs.npz) + ZEDD, RELLIS-3D, FIORD (gate1 records) = 10.')

def tblock(key):
    v = [L[key][s]['point']['c_place'] for s in SETS7]
    return v, t_interval(v)
for id, key, desc in [('M251.1', 'cutU/t4', 'cut photos (published runs), Table 4 places'),
                      ('M251.2', 'wholeU/t4', 'whole photos (x22 frame W, cam U; DIODE published), Table 4 places'),
                      ('M251.4', 'cutU/real', 'cut photos, places = 215 NYU rooms (scenes field of the official labelled file via PU1 private room-id table), 23 DDAD drives (scene_list + scene_drives start/end rule), 6 DIODE scenes; other sets as Table 4'),
                      ('M251.5', 'wholeU/real', 'whole photos, places as M251.4')]:
    v, (m, lo, hi) = tblock(key)
    add(id, m, 'c_place = 2 cov(a,b)/(var a + var b) over places (each line\'s set mean removed), ' + LINES + '; unknown camera; ' + desc + '. Mean over the 7 benchmarks, t interval (6 df). Set values ' + json.dumps({s: round(x, 4) for s, x in zip(SETS7, v)}), lo=lo, hi=hi)
v, (m, lo, hi) = tblock('cutU/t4')
plo, phi = t_prediction(v)
z = np.arctanh(v); zm = z.mean(); zs = z.std(ddof=1); tq = sst.t.ppf(.975, 6)
zlo, zhi = np.tanh(zm - tq * zs * np.sqrt(1 + 1 / 7)), np.tanh(zm + tq * zs * np.sqrt(1 + 1 / 7))
pamb = 'Cut photos, Table 4 places assumed (text does not say). Plain t prediction interval mean +- t(.975,6) s sqrt(1+1/7) on the raw values; its upper end exceeds 1, which c_place cannot reach. Alternative found AFTER comparing with the printed row (not a primary reading): the same prediction interval on Fisher z = atanh(c_place), back-transformed.'
add('M251.6', plo, 'Lower end of the 95% prediction interval for one further benchmark from the 7 set values of c_place (unknown camera, cut, Table 4 places): mean - t(.975,6) * s * sqrt(1 + 1/7).', pamb,
    alts=[{'label': 'Fisher z prediction interval (found after comparison)', 'point': r4(zlo)}, {'label': 'whole photos, plain t', 'point': r4(t_prediction(tblock('wholeU/t4')[0])[0])}])
add('M251.7', phi, 'Upper end of the same prediction interval: mean + t(.975,6) * s * sqrt(1 + 1/7).', pamb,
    alts=[{'label': 'Fisher z prediction interval (found after comparison)', 'point': r4(zhi)}, {'label': 'whole photos, plain t', 'point': r4(t_prediction(tblock('wholeU/t4')[0])[1])}])
add('M251.w1', sum(x > 0 for x in v), 'Count of the 7 benchmarks with point c_place > 0, unknown camera, cut, Table 4 places (also 7 on whole photos: %d).' % sum(x > 0 for x in tblock('wholeU/t4')[0]))
loo = []
for i in range(7):
    vv = [x for j, x in enumerate(v) if j != i]
    loo.append(t_interval(vv)[1] <= 0)
loo_w = []
vw = tblock('wholeU/t4')[0]
for i in range(7):
    loo_w.append(t_interval([x for j, x in enumerate(vw) if j != i])[1] <= 0)
add('M251.w2', sum(loo), 'Leave one benchmark out: t interval (5 df) of the mean c_place over the other six; count of removals whose lower end is <= 0 (cut, Table 4 places; whole photos: %d).' % sum(loo_w))
add('M253.1', max(cu[s]['n_places'] for s in ['DIODE', 'ETH3D', 'RELLIS-3D', 'FIORD']), 'Max of the place counts of DIODE, ETH3D, RELLIS-3D, FIORD in the stored labels: ' + json.dumps({s: cu[s]['n_places'] for s in ['DIODE', 'ETH3D', 'RELLIS-3D', 'FIORD']}))

def shown(key, sets, stat='c_place'):
    out = {}
    for s in sets:
        r = L[key][s]
        if r['exact']:
            lo_alts = r['int'][stat]['lo_alts']
            out[s] = all(x > 0 for x in lo_alts.values())
        else:
            out[s] = r['boot'][stat]['lo'] > 0
    return out
sh = shown('cutU/t4', SETS7); shw = shown('wholeU/t4', SETS7); sh10 = shown('cutU/t4', SETS7 + SETS3)
add('M253.w1', sum(sh.values()), 'Count of the 7 benchmarks whose c_place interval over places lies above 0 (unknown camera, cut, Table 4 places; bootstrap 10 seeds x 1000 mean lower end, exact for HAMMER/ETH3D): ' + json.dumps(sh))
add('M253.w2', sum(shw.values()), 'Same on whole photos (x22 W; DIODE published): ' + json.dumps(shw) + '; same five sets as cut: %s' % (sh == shw))
# HAMMER
h2a = H['2a/main/all']
mx = max(abs(v[1]) for v in h2a.values())
add('M259.14', 100 * mx, 'X28 step 2a records (experiments/X28_hammer_ruler/step2/step2_2a.jsonl), run main, all matches: ln s_pair = ln(|t_PnP|/|t_robot|) for pairs with |t_robot| >= 2 cm (ln_s not null); per scene the median; largest |median| over the 7 scenes, x100 (ln units ~ %%). Per scene: ' + json.dumps({k: [n, round(m, 4)] for k, (n, m) in h2a.items()}),
    'Read as the largest per-scene disagreement of the global (all-matches) reading; the "table" reading gives %.2f.' % (100 * max(abs(v[1]) for v in H['2a/main/table'].values())),
    alts=[{'label': 'table (dominant-plane) reading, no normal filter', 'point': r4(100 * max(abs(v[1]) for v in H['2a/main/table'].values()))}])
offs = H['model_offset_U']; top2 = sorted(offs, key=lambda s: -offs[s])[:2]
b2 = H['2b']
mx2 = max(abs(b2[s]['all'][1]) for s in top2)
mx2b = max(abs(b2[s][k][1]) for s in top2 for k in ['objects', 'naked'])
add('M259.15', 100 * mx2, 'X28 step 2b records (step2_2b.jsonl): per frame ln = median ln(copy truth / L515 D-ToF); per scene the median over its frames (objects and empty-table recordings together, as the benchmark holds both); scenes where the models are farthest off = %s (largest mean e of the four line members, published unknown-camera runs); largest |median| x100. Per scene: %s' % (top2, json.dumps({s: b2[s] for s in b2})),
    'Whether objects and empty-table frames are pooled per scene: pooled is primary (benchmark frames, X28 rules 3.2); taken separately the largest is %.2f (scene10 empty table).' % (100 * mx2b),
    alts=[{'label': 'objects and empty-table frames as separate readings, largest', 'point': r4(100 * mx2b)}])
add('M259.w1', sum(sh10.values()), 'Count of the 10 sets of Table 4 whose c_place interval lies above 0 (unknown camera, cut): ' + json.dumps(sh10))
add('M259.w2', sum(1 for s in top2 if s in b2), 'Scenes of the depth-sensor comparison (2b records hold %s) that are the two scenes where the models are farthest off (%s).' % (sorted(b2), top2),
    'The 2b records hold 3 scenes (scene2, scene5, scene10); the paper reports the two where the models are farthest off.', alts=[{'label': 'all scenes with sensor comparison records', 'point': len(b2)}])
add('M261.w6', 2, 'Folder structure of experiments/X20_ddad_second_truth: a first pilot (SPEC.md, run.py) and a last pilot (pilot2/SPEC2.md: "Approved ... as the final try. The first pilot ... gave no verdict"). Count = 2 attempts. Outcomes not read (RESULT files closed to me).')
for id, feed, kind in [('M263.1', 'min', 'F_pure'), ('M263.2', 'max', 'F_pure')]:
    vals = {f: S[f]['t4'][kind] for f in ['cut', 'whole']}
    add(id, (min if feed == 'min' else max)(vals.values()),
        'NYUv2, Table 4 places (157), set centring (one calibration group on NYUv2: %d). Lines as Table 4 with U (no camera) and K (_withK / x22 cam K); centred place means x = U, K, guess part c = U - K; N = mean(x_a x_b), Ncc = mean(c_a c_b); F_pure = Ncc/N. Range over the two feedings (cut published, whole x22): ' % S['nyu_calibration_groups'] + json.dumps({k: round(v, 4) for k, v in vals.items()}),
        'What the range .09 to .10 runs over is not stated; read as the two feedings (cut, whole), following experiments/LS2_truthfree_channel/RULES.md (read for the decomposition: F_pure = Ncc/N, F_id = (Ncc+Nx)/N).')
vals = {f: S[f]['t4']['F_id'] for f in ['cut', 'whole']}
add('M263.3', vals['cut'], 'NYUv2 as M263.1: F_id = (Ncc + Nx)/N with Nx = mean(c_a K_b) + mean(K_a c_b); cut photos (primary).', '"about .30" not tied to a feeding; whole photos give %.4f.' % vals['whole'],
    alts=[{'label': 'whole photos', 'point': r4(vals['whole'])}])
add('M263.4', 1 - .30, 'Arithmetic from the paper: 1 - .30.')
add('M263.5', 1 - .10, 'Arithmetic from the paper: 1 - .10 (1 - .09 = .91).', alts=[{'label': '1 - .09', 'point': .91}])
GR = ['real', 'nyublk16', 'nyublk32', 'nyublk%d' % S['Bstar_cutU']['B']]
grdesc = 'Other groupings = PU1 units for NYUv2 (reasonedIdeas/.../place_units/RULES.md): 215 real rooms, index//16, index//32, and B* (my implementation of its eta^2 permutation rule on cut U line errors gives B* = %d, 6 units), both feedings.' % S['Bstar_cutU']['B']
def rng_over(kind, groups):
    return {f'{f}/{g}': S[f][g][kind] for f in ['cut', 'whole'] for g in groups}
fp = rng_over('F_pure', GR); fi = rng_over('F_id', GR)
fp3 = rng_over('F_pure', GR[:3]); fi3 = rng_over('F_id', GR[:3])
gamb = 'Which other groupings the paper used is not stated; PU1 units assumed. B* = 256 has only 6 units ("too few units" by PU1); without B* the ranges are F_pure %.4f to %.4f and F_id %.4f to %.4f.' % (min(fp3.values()), max(fp3.values()), min(fi3.values()), max(fi3.values()))
add('M263.6', min(fp.values()), 'NYUv2 F_pure (as M263.1), low end over other place groupings. ' + grdesc + ' Values: ' + json.dumps({k: round(v, 4) for k, v in fp.items()}), gamb,
    alts=[{'label': 'without B*', 'point': r4(min(fp3.values()))}, {'label': 'photos as places, cut/whole', 'point': r4(min(S['cut']['photo']['F_pure'], S['whole']['photo']['F_pure']))}])
add('M263.7', max(fp.values()), 'High end of the same range.', gamb, alts=[{'label': 'without B*', 'point': r4(max(fp3.values()))}])
add('M263.9', min(fi.values()), 'NYUv2 F_id (as M263.3), low end over other place groupings. Values: ' + json.dumps({k: round(v, 4) for k, v in fi.items()}), gamb,
    alts=[{'label': 'without B*', 'point': r4(min(fi3.values()))}])
add('M263.10', max(fi.values()), 'High end of the same range.', gamb, alts=[{'label': 'without B*', 'point': r4(max(fi3.values()))}])
ck = L['cutK/t4']
add('M267.10', ck['DIODE']['point']['c_place'], 'DIODE, true camera (_withK published runs, cut = loader, which changes nothing on DIODE), c_place of the two lines over 20 scans; place bootstrap 10 x 1000.', '', boot=ck['DIODE']['boot']['c_place'])
vk = [ck[s]['point']['c_place'] for s in SETS7]
m, lo, hi = t_interval(vk)
add('M267.11', m, 'Mean over the 7 benchmarks of c_place with true camera (cut, Table 4 places), t interval (6 df). Values ' + json.dumps({s: round(x, 4) for s, x in zip(SETS7, vk)}), lo=lo, hi=hi)
kl = {}
for i, s in enumerate(SETS7):
    kl[s] = bool(t_interval([x for j, x in enumerate(vk) if j != i])[1] > 0)
add('M267.w1', sum(kl.values()), 'True camera, cut: leave one benchmark out, t interval (5 df) of the mean c_place; count of removals after which it stays above 0: ' + json.dumps(kl) + ' (non-DIODE removals that stay shown: %d of 6).' % sum(v for s, v in kl.items() if s != 'DIODE'),
    'Row point "1" read as the number of single-set removals that keep the interval above 0 (only DIODE); alternative reading = non-DIODE removals keeping it shown.',
    alts=[{'label': 'non-DIODE removals that keep it shown', 'point': sum(v for s, v in kl.items() if s != 'DIODE')}])
RM = 'cut in RMSE of the two-line average against the better line, 100(1 - RMSE((a+b)/2)/min(RMSE a, RMSE b)), RMSE over places (no centring), better line chosen again in every draw; true camera, cut photos, Table 4 places; bootstrap 10 x 1000'
add('M269.6', ck['NYUv2']['point']['rmse_cut'], 'NYUv2: ' + RM, boot=ck['NYUv2']['boot']['rmse_cut'])
add('M269.7', ck['KITTI']['point']['rmse_cut'], 'KITTI: ' + RM, boot=ck['KITTI']['boot']['rmse_cut'])
add('M269.8', -ck['iBims-1']['point']['rmse_cut'], 'iBims-1: minus the ' + RM + ' (amount worse, positive).', boot=neg(ck['iBims-1']['boot']['rmse_cut']))
add('M269.9', -ck['RELLIS-3D']['point']['rmse_cut'], 'RELLIS-3D (gate1 rellis.jsonl.gz, arms /K): minus the ' + RM + ' (amount worse).', 'RELLIS file choice as M179.5; rellis_nocomp gives %.2f.' % -L['cutK/t4/rellis_nocomp']['RELLIS-3D']['point']['rmse_cut'],
    boot=neg(ck['RELLIS-3D']['boot']['rmse_cut']))
w1 = {s: cu[s]['rmse_a'] < cu[s]['rmse_avg'] for s in SETS7 + SETS3}
add('M269.w1', sum(w1.values()), 'Unknown camera, cut, Table 4 places: count of the 10 sets with RMSE(MoGe line) < RMSE(average of the two lines): ' + json.dumps(w1))
w2 = shown('cutU/t4', SETS7 + SETS3, 'rmse_cut')
add('M269.w2', sum(w2.values()), 'Count of the 10 sets whose interval of the RMSE cut against the better line lies above 0 (unknown camera, cut): ' + json.dumps(w2))
# ---------- S1 ----------
runs = list(npz()['runs'])
add('M475.w1', 7, 'True-camera runs in errors_44runs.npz grouped into lines with FoundationGeo its own line: MoGe (moge2*, moge3*, metricanything pointmap and depthmap), Uni (unidepth_v2*, unik3d*), FoundationGeo, Depth Pro (depth_pro, depthpro2*), Metric3D (metric3d_v2*), Depth Anything 3 (da3_metric_withK), DepthVLM (depthvlm_withK) = 7.')
add('M475.w2', 4, 'Of those 7 lines, the four of Table 3 (MoGe, Uni, FoundationGeo, Depth Pro).')
add('M475.w3', cu['HAMMER']['n_places'], 'Distinct HAMMER place labels (scenes) in errors_44runs.npz.')
add('M477.1', 19 * 18 // 2, 'Arithmetic: 19*18/2.')
noK = [r for r in runs if not r.endswith('_withK')]
add('M477.2', len(noK) - 2, 'errors_44runs.npz holds %d runs without the _withK suffix; metric3d_v2 and metricanything_depthmap are true-camera runs (S8: six runs of four models we have only with the true camera = da3, depthvlm, metric3d_v2 (3 runs), metricanything_depthmap), leaving 19 unknown-camera runs.' % len(noK),
    'Identification of the two suffix-less true-camera runs rests on the paper (S8, 25 true-camera runs) not on a field in the store.', alts=[{'label': 'all suffix-less runs', 'point': len(noK)}])
add('M477.w2', None, status='cannot', cannot='The pair regression needs the exact run list, the three family labellings, the regressors (correlation of errors and ratio/sum/difference computed how, set by set or pooled, photo or place weights), the scaling "points per standard deviation of the label", and the models-redrawn resampling (S5; R2 PROTOCOL A3: resample checkpoints, 2,000 draws). The paper and the protocol leave the regressor definitions and the "ratio over all sets" variant unspecified; I did not attempt a guessed re-implementation.')
add('M479.w1', None, status='cannot', cannot='The training-source lists of the four averaged models and of the small SigLIP 2 network are not in any raw per-unit store; they are in code/train_overlap.md (closed to me). The paper itself states none of them is listed; that is not a recomputation.')
add('M479.w2', 0, 'Arithmetic on the interval as printed, .63 [.25, .97]: lower end >= .50? no; upper end <= .625? no. 0 of 2. The share and its interval were not recomputed (K50 network outputs not located among raw stores).')
add('M479.w3', None, status='cannot', cannot='No raw store listing the small networks with another image encoder was found without opening result/ruling files (experiments/X6_claim1 holds K46 and others only as reports).')
add('M485.w1', 5, 'Members of the average of section 5.1 as defined in the paper (MoGe-2, FoundationGeo, Depth Pro 2 L, UniDepthV2-L, UniK3D-L); all five present as published runs.')
add('M485.w2', 10, 'Distinct ETH3D scenes in the gate 2 ETH3D records on iLab (results/g2/eth3d/*.jsonl): courtyard, electro, facade, kicker, meadow, office, playground, relief, relief_2, terrains (also 10 in x22 frame W).')
add('M485.w3', None, status='cannot', cannot='Which of ETH3D, ARKitScenes, Argoverse 2 are training data of all four models is recorded only in code/train_overlap.md (closed to me); no raw store. Section 4.2 of the paper states that all five models list ARKitScenes and Argoverse 2 (that would give 2), but that is the paper\'s statement, not a recomputation.')
g = G['M485.w4']
add('M485.w4', g['share_RELLIS'], 'gate1 records, arm ensemble/K vs ensemble/U, places equal within set: per-set change in mean |e| ' + json.dumps({s: round(v['delta'], 4) for s, v in g['per_set'].items()}) + '; overall worsening with sets equal %.2f%%. Share = change on RELLIS-3D / sum of the three changes.' % g['worsening_pct'],
    'If the share counts only sets that worsen, it is 1.0 (ZEDD and FIORD improve, so RELLIS-3D carries 150% of the net change).',
    alts=[{'label': 'share of the worsening sets only', 'point': r4(g['share_RELLIS_of_positive'])}, {'label': 'rellis_nocomp file', 'point': r4(G['M485.w4_nocomp']['share_RELLIS'])}])

ids = json.load(open(HERE + '/../TASKS.json'))['N2_51_53_S1_S2']
byid = {it['id']: it for it in items}
missing = [i for i in ids if i not in byid]; extra = [i for i in byid if i not in ids]
assert not missing and not extra, (missing, extra)
items = [byid[i] for i in ids]
json.dump(items, open(HERE + '/items.json', 'w'), indent=1)
for it in items:
    print(it['id'], it['status'], it['point'], it.get('lo'), it.get('hi'), it.get('lo_sd'), it.get('hi_sd'))
