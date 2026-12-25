"""Stage 3: assemble recomputed.json from _info.json and _boot.json."""
import json

OUT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/recompute/G08b_s8_whole_text__a'
SETS7 = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']


def r4(x, k=4):
    if x is None:
        return None
    if isinstance(x, int) and not isinstance(x, bool):
        return x
    return round(float(x), k)


def main(argc: int, *argv: str) -> int:
    info = json.load(open(OUT + '/_info.json'))
    bt = json.load(open(OUT + '/_boot.json'))
    g = bt['gains']
    cp = bt['cplace']
    B = bt['B']
    NS = len(bt['seeds'])
    items = []
    amb_all = []

    def shown(name):
        return g[name]['lo'] > 0

    def fmt(name):
        x = g[name]
        return f"{x['point']:.2f} [{x['lo']:.2f} (sd {x['lo_sd']:.2f}), {x['hi']:.2f} (sd {x['hi_sd']:.2f})]"

    def add(id_, point, method, ambiguity='', lo=None, hi=None, lo_sd=None, hi_sd=None, boot=False,
            alternatives=None, note='', exact=False, lo_alts=None, hi_alts=None, k=4):
        it = {'id': id_, 'status': 'computed', 'point': r4(point, k), 'method': method,
              'ambiguity': ambiguity, 'cannot_reason': ''}
        if lo is not None:
            it['lo'] = r4(lo, k)
            it['hi'] = r4(hi, k)
        else:
            it['lo'] = None
            it['hi'] = None
        if boot:
            it['lo_sd'] = r4(lo_sd, k)
            it['hi_sd'] = r4(hi_sd, k)
            it['n_seeds'] = NS
            it['B'] = B
            it['exact_interval'] = False
        if exact:
            it['exact_interval'] = True
            it['lo_alts'] = lo_alts
            it['hi_alts'] = hi_alts
        if alternatives:
            it['alternatives'] = alternatives
        if note:
            it['note'] = note
        if ambiguity:
            amb_all.append(f'{id_}: {ambiguity}')
        items.append(it)

    def gain_row(id_, name, method, ambiguity='', sign=1, alternatives=None, note=''):
        x = g[name]
        if sign == 1:
            add(id_, x['point'], method, ambiguity, x['lo'], x['hi'], x['lo_sd'], x['hi_sd'], True,
                alternatives, note, k=3)
        else:  # harm = -gain: ends swap
            add(id_, -x['point'], method, ambiguity, -x['hi'], -x['lo'], x['hi_sd'], x['lo_sd'], True,
                alternatives, note, k=3)

    W = 'Whole = our X22 runs on stored photos (frame W) for NYUv2, KITTI, ETH3D, iBims-1, DDAD, HAMMER; DIODE = published DIMED errors (errors_44runs.npz). '
    WGT = 'Mean |e| with photos equal within a place, places equal within a set, sets equal; gain = 100*(1 - M_model/M_ref). Interval: places redrawn with replacement within each set (multinomial counts), same draw for all series, percentile (linear) 2.5/97.5; mean over 10 seeds (0-9) of B=1000 each; sd over seeds. Places: NYUv2 blocks of 8 photo numbers, DDAD blocks of 80 frame numbers, KITTI drives, ETH3D scenes, HAMMER scenes, DIODE scans, iBims-1 photos (X22 labels equal these derived labels for all photos). '

    leads3 = ['MA', 'UniK3D', 'FG']
    nm = {'MA': 'MetricAnything', 'UniK3D': 'UniK3D-L', 'FG': 'FoundationGeo-1.1', 'UniD2': 'UniDepthV2-L'}

    # ---- leads (published, cut) and rerun
    paired = bt['paired_runs_18']
    leads_pub = [r for r in paired if shown(f'PUB_U_{r}')]
    rerun_map = {'metricanything_pointmap': 'MA', 'foundationgeo': 'FG', 'unik3d': 'UniK3D', 'unidepth_v2': 'UniD2'}
    rerun = [m for m in info['x22_models_W_all_six'] if m != 'moge2']
    lead_rerun = [r for r in leads_pub if r in rerun]
    leads_txt = ', '.join(f"{r} {fmt('PUB_U_' + r)}" for r in leads_pub)

    # L16.8 count
    c7 = {m: g[f'W7_U_{m}'] for m in leads3}
    cnt7 = sum(shown(f'W7_U_{m}') for m in leads3)
    det = '; '.join(f"{nm[m]} {fmt('W7_U_' + m)}, share of seeds with lo>0 {g['W7_U_' + m]['frac_lo_gt0']:.1f}" for m in leads3)
    rep = bt['repeats_L298_9']
    l168_alt = [
        {'label': 'lower end treated as not above 0 when within 2 sd (over seeds) of 0 (UniK3D-L lo = +0.10, sd 0.60 at B=1000)', 'point': 1},
        {'label': f"B=10000, 200 seeds: UniK3D-L lower end mean {rep['B10000']['mean_lo']:.3f} (sd {rep['B10000']['sd_lo']:.3f}) > 0, share of seeds with lo>0 {rep['B10000']['frac_200']:.3f}: count", 'point': 2},
    ]
    add('L16.8', cnt7,
        'Count of MetricAnything, UniK3D-L, FoundationGeo-1.1 whose whole-photo unknown-camera gain over whole-photo MoGe-2 (seven sets) has mean-over-seeds lower end > 0. ' + W + WGT + 'Values: ' + det,
        'Fragile: UniK3D-L lower end is +0.10 at B=1000 (mean of 10 seeds, sd 0.60; 5 of 10 seeds above 0) and +0.09 at B=10000 (200 seeds, 73.5% above 0). Primary rule (fixed before comparing): an interval is above 0 if the mean-over-seeds lower end is > 0, which counts UniK3D-L. With a single run of draws the count is 1 or 2 by chance.',
        alternatives=l168_alt)
    # L16.9 count
    add('L16.9', len(lead_rerun),
        f'Leads = the 18 published runs that have both an unknown- and a true-camera run (MoGe-2 excluded) whose cut-photo unknown-camera gain over published MoGe-2 (seven sets) has lower end > 0: {leads_txt}. Rerun = models with W-frame records on all six sets in results/x22/records.jsonl.gz other than moge2: {rerun}. Count = |leads ∩ rerun| = {lead_rerun}.')
    # c_place min/max
    shown_c = {k: v for k, v in cp.items() if v['lo'] > 0}
    vals_both = {k: v['point'] for k, v in shown_c.items()}
    vals_whole = {k: v for k, v in vals_both.items() if k.startswith('whole')}
    vals_cut = {k: v for k, v in vals_both.items() if k.startswith('cut')}
    cptxt = '; '.join(f"{k} {v['point']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]{' exact' if v.get('exact') else ''}" for k, v in cp.items())
    CPM = ('c_place per set, unknown camera: a = MoGe line place error = place mean of (e_MoGe-2 + e_MetricAnything)/2, b = Uni line = place mean of (e_UniDepthV2-L + e_UniK3D-L)/2 (photos equal within place); each line centred on its mean over places; c_place = 2 mean(a0 b0)/(mean(a0^2)+mean(b0^2)). Cut = published DIMED errors (seven benchmarks), whole = X22 W frame (six benchmarks). Intervals: place redraws (10 seeds x B=1000, mean of ends) for >10 places; exact enumeration of all P^P draws (multiset weights; the P draws with all mass on one place are undefined and dropped) for ETH3D (10) and HAMMER (7). Values: ' + cptxt + '. ')
    kmin = min(vals_both, key=vals_both.get)
    kmax = max(vals_both, key=vals_both.get)
    wmin = min(vals_whole, key=vals_whole.get)
    wmax = max(vals_whole, key=vals_whole.get)
    cmin = min(vals_cut, key=vals_cut.get)
    cmax = max(vals_cut, key=vals_cut.get)
    add('L16.13', vals_both[kmin], CPM + f'Minimum over all (benchmark, feeding) pairs whose interval is above 0: {kmin}.',
        'Abstract range ".46 to .78" read as over both feedings (cut and whole), as the row says; could also be whole photos only (same value here).',
        alternatives=[{'label': f'whole photos only ({wmin})', 'point': r4(vals_whole[wmin])},
                      {'label': f'cut photos only ({cmin})', 'point': r4(vals_cut[cmin])}])
    add('L16.14', vals_both[kmax], CPM + f'Maximum over all (benchmark, feeding) pairs whose interval is above 0: {kmax}.',
        'As L16.13: over both feedings; whole only gives the same value.',
        alternatives=[{'label': f'whole photos only ({wmax})', 'point': r4(vals_whole[wmax])},
                      {'label': f'cut photos only ({cmax})', 'point': r4(vals_cut[cmax])}])
    # L16.w3: number of single sets whose omission makes the whole true-camera harm interval include 0
    hang = [s for s in SETS7 if not (g[f'W6no{s}_K_const']['hi'] < 0)]
    loo_txt = '; '.join(f"no {s}: {fmt('W6no' + s + '_K_const')}" for s in SETS7)
    l16w3_method = ('Gain of MoGe-2+.0407 over MoGe-2, both true camera, whole photos (seven sets, DIODE published) is below 0 with all sets (' + fmt('W7_K_const') + '). Left out one set at a time (six sets): count of sets whose omission gives an interval that includes 0 (or turns). ' + W + WGT + 'LOO gains: ' + loo_txt + f'. Sets: {hang}.')
    add('L16.w3', len(hang), l16w3_method,
        "'Hanging on one set' read as: exactly the number of single sets whose omission removes the clear harm.")
    # L38.w4
    add('L38.w4', len(lead_rerun), 'Same computation as L16.9 (duplicate).')
    # L38.w6
    cntK3 = sum(shown(f'W7_K_{m}') for m in leads3)
    add('L38.w6', cntK3,
        'Count of the three rerun leads whose whole-photo true-camera gain over whole-photo true-camera MoGe-2 (seven sets) has lower end > 0. ' + W + WGT + 'Values: ' + '; '.join(f"{nm[m]} {fmt('W7_K_' + m)}" for m in leads3))
    # L245.4/5
    add('L245.4', vals_whole[wmin], CPM + f'Minimum over the whole-photo sets whose interval is above 0: {wmin}.')
    add('L245.5', vals_whole[wmax], CPM + f'Maximum over the whole-photo sets whose interval is above 0: {wmax}.')
    # L296.1
    n18 = len(paired)
    rerun18 = [r for r in paired if r in rerun]
    add('L296.1', n18 - len(rerun18),
        f'18 published runs = runs in errors_44runs.npz with both unknown and _withK versions, MoGe-2 excluded ({n18}). Rerun on whole photos of six benchmarks (W frame on all six sets in records): {rerun18}. {n18} - {len(rerun18)}.',
        'moge2_normal (= published moge2_vitl_normal, one of the 18) was run on 40 whole KITTI photos only (X17 control); not counted as rerun on whole photos of six benchmarks.',
        alternatives=[{'label': 'counting moge2_vitl_normal as rerun (40 KITTI photos)', 'point': n18 - len(rerun18) - 1}])
    # L296.w1
    par = info['parity_L']
    models5 = ['MoGe2', 'MA', 'FG', 'UniK3D', 'UniD2']
    rnd = [m for m in models5 if all(par[f'{m}_{c}']['median_absdiff'] < 0.00055 for c in 'UK')]
    strict = [m for m in models5 if all(par[f'{m}_{c}']['median_absdiff'] <= 0.0005 for c in 'UK')]
    c1 = [m for m in models5 if all(par[f'{m}_{c}']['median_absdiff'] <= 0.002 and par[f'{m}_{c}']['max_set_median_absdiff'] <= 0.005 for c in 'UK')]
    partxt = '; '.join(f"{k}: median |diff| {v['median_absdiff']:.6f}" for k, v in par.items())
    add('L296.w1', len(rnd),
        'Own runs on the loader cut photos (frame L, 179 photos) vs published per-photo e of the same model and camera: median over photos of |e_ours - e_pub|; a model reproduces if this is .0005 at printed precision (< .00055) for both cameras. ' + partxt,
        "'Reproduce' read with the paper's bound '.0005 (middle photo)' at printed precision. Strictly <= .0005, MetricAnything (U .000515) and FoundationGeo-1.1 (U .000515) miss it.",
        alternatives=[{'label': 'strict <= .0005 both cameras', 'point': len(strict)},
                      {'label': 'pre-registered control C1 of X22 SPEC (median <= .002 over 179, <= .005 per set)', 'point': len(c1)}])
    # L296.w2
    add('L296.w2', len(info['x22_sets_W']), f"Sets with W-frame (whole photo) records of moge2 in results/x22/records.jsonl.gz: {info['x22_sets_W']}; photos {info['x22_W_photos']} (sum {sum(info['x22_W_photos'].values())}).")
    # L297.3
    gain_row('L297.3', 'W6noHAMMER_K_const',
             'Harm (%) = -(gain of MoGe-2+.0407 over MoGe-2), both true camera, whole photos, six sets without HAMMER (NYUv2, KITTI, ETH3D, iBims-1, DDAD whole + DIODE published). ' + W + WGT + 'Interval ends converted by sign: harm lo = -gain hi.',
             sign=-1)
    # L298.3, L298.4
    gain_row('L298.3', 'W6noDDAD_Uc_MA', 'Gain of MetricAnything over MoGe-2+.0407, unknown camera, whole photos, six sets without DDAD. ' + W + WGT)
    gain_row('L298.4', 'W6noKITTI_Uc_MA', 'Gain of MetricAnything over MoGe-2+.0407, unknown camera, whole photos, six sets without KITTI. ' + W + WGT)
    # L298.9
    add('L298.9', rep['B10000']['count_first20'],
        'UniK3D-L unknown-camera whole-photo gain over MoGe-2, seven sets: 20 repetitions (seeds 1000-1019) of the place-redraw percentile interval with B=10,000 draws each (B from X22 SPEC.md: the counting program used 10,000 redraws); count of repetitions whose lower end > 0. Lower ends: ' + str(rep['B10000']['first20_lo']),
        'The paper does not state B or the seeds of the 20 repetitions; the count is a random variable. Over 200 seeds the share above 0 is ' + f"{rep['B10000']['frac_200']:.3f} at B=10000 and {rep['B1000']['frac_200']:.3f} at B=1000.",
        alternatives=[{'label': 'B=1000, seeds 1000-1019', 'point': rep['B1000']['count_first20']},
                      {'label': 'expected count of 20 at B=10000 (200 seeds)', 'point': r4(rep['B10000']['expected_of_20'], 2)},
                      {'label': 'expected count of 20 at B=1000 (200 seeds)', 'point': r4(rep['B1000']['expected_of_20'], 2)}])
    # L298.12/13
    gain_row('L298.12', 'W6noETH3D_U_FG', 'Gain of FoundationGeo-1.1 over MoGe-2, unknown camera, whole photos, six sets without ETH3D. ' + W + WGT,
             'Assumed FoundationGeo-1.1 is the first value of the pair (named first in the text).')
    gain_row('L298.13', 'W6noETH3D_U_UniK3D', 'Gain of UniK3D-L over MoGe-2, unknown camera, whole photos, six sets without ETH3D. ' + W + WGT,
             'Assumed UniK3D-L is the second value of the pair.')
    # L298.w2
    add('L298.w2', sum(shown(f'W6noETH3D_U_{m}') for m in ['FG', 'UniK3D']),
        'Count of FoundationGeo-1.1, UniK3D-L with lower end > 0 for unknown-camera whole gain over MoGe-2 without ETH3D: ' + '; '.join(f"{nm[m]} {fmt('W6noETH3D_U_' + m)}" for m in ['FG', 'UniK3D']))
    # L299.1
    gain_row('L299.1', 'W6noHAMMER_K_UniK3D', 'Gain of UniK3D-L over MoGe-2, both true camera, whole photos, six sets without HAMMER. ' + W + WGT)
    # L299.w1
    four = ['MA', 'UniK3D', 'FG', 'UniD2']
    add('L299.w1', sum(shown(f'W7_K_{m}') for m in four),
        'Count of the four rerun models with lower end > 0 for true-camera whole gain over true-camera whole MoGe-2, seven sets: ' + '; '.join(f"{nm[m]} {fmt('W7_K_' + m)}" for m in four))
    # L300.2-5
    km = info['kitti_moge2_abs']
    KM = 'MoGe-2 mean |e| on KITTI, photos equal within drive, 28 drives equal. '
    add('L300.2', km['cut_U'], KM + 'Published run moge2 (cut photos), unknown camera.')
    add('L300.3', km['whole_U'], KM + 'X22 moge2 W frame (whole photos), unknown camera.')
    add('L300.4', km['cut_K'], KM + 'Published moge2_withK (cut photos), true camera.')
    add('L300.5', km['whole_K'], KM + 'X22 moge2 W frame, cam K (true camera).')
    # L300.6/7
    gain_row('L300.6', 'WmC_noKITTI_K_const',
             'Without KITTI (six sets: NYUv2, ETH3D, iBims-1, DDAD, HAMMER + DIODE published in both): gain of MoGe-2+.0407 over MoGe-2 (true camera) on whole photos minus the same gain on cut photos (published), in points; paired: the same place draw for whole and cut. ' + WGT + f"Parts: whole {fmt('W6noKITTI_K_const')}, cut {fmt('C6noKITTI_K_const')}.",
             'Sign: Table S7 convention (whole gain minus cut gain), as the row says; in harm terms (whole harm minus cut harm) it is the negative.',
             alternatives=[{'label': 'harm whole minus harm cut', 'point': r4(-g['WmC_noKITTI_K_const']['point'], 3), 'lo': r4(-g['WmC_noKITTI_K_const']['hi'], 3), 'hi': r4(-g['WmC_noKITTI_K_const']['lo'], 3)}])
    gain_row('L300.7', 'WmC_noKITTI_U_UniD2',
             'Without KITTI: gain of UniDepthV2-L over MoGe-2, unknown camera, whole minus cut, in points; paired place draws. ' + WGT + f"All seven sets for reference: {fmt('WmC_all_U_UniD2')}.")
    # L300.9
    add('L300.9', info['x22_moge2_normal_KITTI_W_photos'], f"Distinct KITTI photos with moge2_normal W-frame records in results/x22/records.jsonl.gz (sets with moge2_normal: {info['x22_moge2_normal_sets']}).",
        'The X22 records hold the 40-photo MoGe-2-with-normals control (C2); the X17 run itself was not opened (its raw records were not in the data named for this group). Same 40 photos as the X17 control by the X22 SPEC.')
    # L300.w1 arithmetic
    add('L300.w1', (-4.1) / (-7.7), "Arithmetic from the printed numbers: -4.1 / -7.7 (printed 'about half').",
        alternatives=[{'label': 'from recomputed values', 'point': r4(g['WmC_noKITTI_U_UniD2']['point'] / g['WmC_all_U_UniD2']['point'], 3)}])
    # L302.1/2
    gain_row('L302.1', 'KITTI_cut_K_const',
             'KITTI alone (28 drives as places): harm (%) = -(gain of moge2_withK+.0407 over moge2_withK), published cut photos; interval redraws drives (10 seeds x B=1000); ends converted by sign. Printed as "% worse".',
             sign=-1)
    gain_row('L302.2', 'KITTI_whole_K_const',
             'KITTI alone (28 drives): gain of MoGe-2+.0407 over MoGe-2, both true camera, X22 whole photos (W, cam K); interval redraws drives.')
    # L353.w1
    add('L353.w1', len(hang), 'Same computation as L16.w3. ' + l16w3_method, "Read as the number of single sets whose omission removes the clear harm; the paper names only HAMMER.")
    # L353.w2
    add('L353.w2', cnt7, 'Same computation as L16.8. Values: ' + det,
        'Same fragility as L16.8 (UniK3D-L lower end about +0.1, within seed noise of 0).', alternatives=l168_alt)
    # L353.w3
    add('L353.w3', len(lead_rerun), 'Same computation as L16.9.')
    # L353.w4
    base = [m for m in leads3 if shown(f'W7_U_{m}')]
    loo = {s: [m for m in leads3 if shown(f'W6no{s}_U_{m}')] for s in SETS7}
    both_two = [s for s in SETS7 if all(shown(f'W6no{s}_U_{m}') for m in ['FG', 'UniK3D'])]
    any_two = [s for s in SETS7 if any(shown(f'W6no{s}_U_{m}') for m in ['FG', 'UniK3D'])]
    changed = [s for s in SETS7 if loo[s] != base]
    add('L353.w4', len(both_two),
        'Unknown camera, whole photos, leave one set out: count of single sets whose omission makes both FoundationGeo-1.1 and UniK3D-L (not shown with all sets in the paper) shown ahead of MoGe-2 (lower end > 0). ' + W + WGT + f'Shown leads per omitted set: {loo}; with all seven: {base}.',
        "'Hangs on one set' read, as on line 298, as: without that set both not-shown leads are ahead. Other readings: number of sets whose omission makes at least one of the two shown; or number of sets whose omission changes the set of shown leads relative to the all-set result (which under our primary all-set result already includes UniK3D-L, lower end +0.10).",
        alternatives=[{'label': f'sets whose omission makes at least one of FG/UniK3D shown: {any_two}', 'point': len(any_two)},
                      {'label': f'sets whose omission changes the shown set relative to our all-set result {base}: {changed}', 'point': len(changed)}])
    # L353.w5
    sc = sorted(k.split('|')[1] for k in vals_cut)
    sw = sorted(k.split('|')[1] for k in vals_whole)
    inter = sorted(set(sc) & set(sw))
    add('L353.w5', len(inter), CPM + f'Benchmarks with c_place interval above 0 on cut photos: {sc}; on whole photos: {sw}; on both: {inter}.',
        f'Count of benchmarks shown on both feedings; the two sets of benchmarks are {"identical" if sc == sw else "different"}.')
    # L354.8
    mx = max(par, key=lambda k: par[k]['median_absdiff'])
    mx2 = max(par, key=lambda k: par[k]['absdiff_of_medians'])
    add('L354.8', par[mx]['median_absdiff'],
        'Max over the five models x two cameras of the median over the 179 cut photos (X22 frame L) of |e_ours - e_published| (ln units). Max at ' + mx + '. ' + partxt,
        "'Difference for the middle photo' read as the median of per-photo absolute differences (as in the X22 SPEC control C1 'middle |difference|'). Alternative: |median(e_ours) - median(e_pub)|.",
        alternatives=[{'label': f'max |median(ours) - median(published)| (at {mx2})', 'point': r4(par[mx2]['absdiff_of_medians'], 6)}], k=6)
    # L354.9
    add('L354.9', info['x22_L_photos_per_model_cam']['MoGe2_U'], f"Photos with an L-frame (loader cut) record per model and camera in results/x22/records.jsonl.gz: {info['x22_L_photos_per_model_cam']}.")
    # L374.w5
    add('L374.w5', len(lead_rerun), 'Same computation as L16.9.')
    # L374.w6
    add('L374.w6', cntK3, 'Same computation as L38.w6. Values: ' + '; '.join(f"{nm[m]} {fmt('W7_K_' + m)}" for m in leads3))
    # L374.w7
    add('L374.w7', sum(shown(f'W6noETH3D_U_{m}') for m in leads3),
        'Count of the three rerun leads with lower end > 0 for unknown-camera whole gain over MoGe-2, six sets without ETH3D: ' + '; '.join(f"{nm[m]} {fmt('W6noETH3D_U_' + m)}" for m in leads3))
    # L511.1
    add('L511.1', info['x22_moge2_normal_KITTI_W_photos'], 'Same computation as L300.9.', 'As L300.9: counted from the X22 control records, not from X17 records.')

    out = {
        'group': 'G08b_s8_whole_text',
        'task': 'G08b_s8_whole_text__a',
        'items': items,
        'files_read': [],
        'ambiguities': amb_all,
        'notes': '',
    }
    json.dump(out, open(OUT + '/_assembled.json', 'w'), indent=1, ensure_ascii=False)
    for it in items:
        print(it['id'], it['point'], it.get('lo'), it.get('hi'), it.get('lo_sd'), it.get('hi_sd'))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
