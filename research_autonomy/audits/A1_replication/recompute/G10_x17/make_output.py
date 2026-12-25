"""Assemble recomputed.json for list group G10_x17 from stage1.json and alt_thresholds.json."""
import json
import os


def main(argc: int, *argv: str) -> int:
    here = argv[1]
    s = json.load(open(os.path.join(here, 'stage1.json')))
    a = json.load(open(os.path.join(here, 'alt_thresholds.json')))
    items = []

    def iv(d):
        return {k: d[k] for k in ('lo', 'hi', 'lo_sd', 'hi_sd', 'n_seeds', 'B') if k in d}

    def add(id_, point, method, ambiguity='', alts=None, interval=None, note='', status='computed', cannot=''):
        it = {'id': id_, 'status': status, 'point': point, 'method': method, 'ambiguity': ambiguity,
              'cannot_reason': cannot, 'note': note}
        if interval:
            it.update(iv(interval))
            it['exact_interval'] = False
        else:
            it.update({'lo': None, 'hi': None})
        if alts:
            it['alternatives'] = alts
        items.append(it)

    def alt(label, point=None, lo=None, hi=None):
        return {'label': label, 'point': point, 'lo': lo, 'hi': hi}

    BASE = ('X17 per-photo errors from results/x17/records.jsonl (field new = median over all measured points '
            'of ln(pred/truth), no mask; verified to 0 difference against the per-point files fetched read-only '
            'from iLab results/x17/points/NN.npz). Photos equal within drive, the 28 drives equal. ')
    BOOT = ('95% interval: the 28 drives redrawn with replacement, percentile method (numpy linear), '
            'same draws for every quantity in a comparison; 10 seeds x B=1000; lo/hi = mean over seeds.')

    # ---- L609.2 / L609.3 reproduction tolerances
    ro_u, ro_k = s['repro_old_U'], s['repro_old_K']
    add('L609.2', max(ro_u['median'], ro_k['median']),
        'X17 setting A0 (whole photo enlarged to shorter side 384, 1,800 tokens), field old (own mask, truth .1-80 m, '
        'ln of ratio of medians; recomputed from the point files to <1e-15) against the stored older run: '
        'DepthModelMax_Research/.../experiments/D001_main/per_image.csv, model A.vitl (sha256 280741fd..., the model '
        'file named in the X17 SPEC), domain kitti, 1,800 tokens, fed 384 px, field log_ratio_median_of_medians; 40 of 40 '
        'photos matched by name. Per photo |e_A0 - e_stored|; median over the 40 photos ("middle photo"); the larger of '
        'the two cameras is reported (U %.6f, K %.6f).' % (ro_u['median'], ro_k['median']),
        ambiguity='Which stored file holds "the errors of our old runs" is not named in the paper; D001_main is the only '
                  'stored 1,800-token run of this model file on these 40 photos in the checkout (D004 runs are at '
                  '1,200/2,400/3,600 tokens; D001_pilot has 2 KITTI photos). The old run was on Apple MPS, X17 on the '
                  'cluster GPU. "Middle photo" read as the median of per-photo absolute differences; whether .0001 '
                  'must hold for both cameras is not stated (max of the two taken).',
        alts=[alt('U only, median |diff|', ro_u['median']), alt('K only, median |diff|', ro_k['median']),
              alt('U, |median(A0) - median(stored)|', s['repro_old_medians_U']),
              alt('K, |median(A0) - median(stored)|', s['repro_old_medians_K']),
              alt('U, max over photos |diff|', ro_u['max']), alt('K, max over photos |diff|', ro_k['max']),
              alt('U, mean |diff|', ro_u['mean']), alt('K, mean |diff|', ro_k['mean'])])
    rp_u, rp_k = s['repro_pub_U'], s['repro_pub_K']
    add('L609.3', max(rp_u['median'], rp_k['median']),
        'X17 setting L36 (loader turn and cut, 3,600 tokens), new score, against the published per-photo errors '
        'results/dimed_errors/errors_44runs.npz runs moge2_vitl_normal (U) and moge2_vitl_normal_withK (K), 40 photos '
        'matched by file name. Median over photos of |diff|; larger of the two cameras (U %.6f, K %.6f).'
        % (rp_u['median'], rp_k['median']),
        ambiguity='"Middle photo" read as the median of per-photo absolute differences; both cameras required.',
        alts=[alt('U only', rp_u['median']), alt('K only', rp_k['median']),
              alt('U, |median(L36) - median(published)|', s['repro_pub_medians_U']),
              alt('K, |median(L36) - median(published)|', s['repro_pub_medians_K']),
              alt('U, max over photos', rp_u['max']), alt('K, max over photos', rp_k['max'])])
    add('L609.w1', 2,
        'Count from the pre-run record experiments/X17_feeding_steps/SPEC.md, section "Before the run": "Two fresh '
        'agents reviewed rules and programs".',
        ambiguity='Count taken from the project record written before the run; not otherwise verifiable.')

    # ---- cut effect, gap, share
    add('L611.1', s['cut4_U']['point'],
        BASE + 'Per photo mean of the four comparisons C18-W18, C36-W36, L18-T18, L36-T36 (cut 2:1 minus whole, '
        'without and with the loader turn, 1,800 and 3,600 tokens), unknown camera. ' + BOOT,
        interval=s['cut4_U'],
        alts=[alt('photos counted equally', s['photos_equal_cut4_U'])])
    add('L611.2', s['cut4_K']['point'], BASE + 'As L611.1, true camera. ' + BOOT, interval=s['cut4_K'],
        alts=[alt('photos counted equally', s['photos_equal_cut4_K'])])
    add('L611.5', s['share_U']['point'],
        'Cut effect (L611.1) divided by the whole difference (L611.6), both drives equal; ratio recomputed in each '
        'draw with the same drives. ' + BOOT, interval=s['share_U'],
        ambiguity='Whole difference read as X17 L36 new score minus X17 A0 old score (the X17 configurations that give '
                  'the published and our old errors back; SPEC "Gap"). Alternative: stored published minus stored old.',
        alts=[alt('denominator = stored published (DIMED) minus stored old (D001_main)', s['share_vs_stored_gap_U']['point'],
                  s['share_vs_stored_gap_U']['lo'], s['share_vs_stored_gap_U']['hi'])])
    add('L611.6', s['gap_U']['point'],
        BASE + 'Per photo e(L36, new score) - e(A0, old score), unknown camera; drives equal.',
        ambiguity='The paper does not spell out the two endpoint configurations. Read as the X17 configuration that '
                  'reproduces the published run (L at 3,600, section 3.1 score) minus the one that reproduces our old '
                  'run (A0, old score); this is the SPEC "Gap". The measure therefore includes the score change.',
        alts=[alt('stored published (DIMED moge2_vitl_normal) minus stored old (D001_main), drives equal',
                  s['stored_gap_U']['point'], s['stored_gap_U']['lo'], s['stored_gap_U']['hi']),
              alt('X17 gap, photos counted equally', s['photos_equal_gap_U']),
              alt('X17 gap with interval (not printed)', s['gap_U']['point'], s['gap_U']['lo'], s['gap_U']['hi'])])
    add('L611.7', s['share_K']['point'], 'As L611.5, true camera. ' + BOOT, interval=s['share_K'],
        ambiguity='As L611.5.',
        alts=[alt('denominator = stored published minus stored old', s['share_vs_stored_gap_K']['point'],
                  s['share_vs_stored_gap_K']['lo'], s['share_vs_stored_gap_K']['hi'])])
    add('L611.8', s['gap_K']['point'], BASE + 'As L611.6, true camera.', ambiguity='As L611.6.',
        alts=[alt('stored published (moge2_vitl_normal_withK) minus stored old, drives equal',
                  s['stored_gap_K']['point'], s['stored_gap_K']['lo'], s['stored_gap_K']['hi']),
              alt('X17 gap, photos counted equally', s['photos_equal_gap_K']),
              alt('X17 gap with interval (not printed)', s['gap_K']['point'], s['gap_K']['lo'], s['gap_K']['hi'])])
    tok_amb = ('The paper defines the averaging only for the cut. Primary reading: the same factorial design, i.e. the '
               'mean of the four comparisons of this step (decided before computing). The pre-run SPEC "chain" instead '
               'defines tokens as W1,800 to W3,600 and the turn as C to L (at 3,600), with T-W and L-C as description.')
    add('L611.11', s['tok4_U']['point'],
        BASE + 'Per photo mean of W36-W18, T36-T18, C36-C18, L36-L18, unknown camera; drives equal.',
        ambiguity=tok_amb, alts=[alt('SPEC chain: W36 - W18 only', s['tokW_U']['point'])])
    add('L611.12', s['tok4_K']['point'], BASE + 'As L611.11, true camera.', ambiguity=tok_amb,
        alts=[alt('SPEC chain: W36 - W18 only', s['tokW_K']['point'])])
    add('L611.13', s['turn4_U']['point'],
        BASE + 'Per photo mean of T18-W18, T36-W36, L18-C18, L36-C36 (turned minus not turned), unknown camera.',
        ambiguity=tok_amb,
        alts=[alt('SPEC chain: L36 - C36 only', s['turnLC36_U']['point']),
              alt('cut photos only: mean of L18-C18, L36-C36', s['turnLC2_U']['point']),
              alt('whole photos only: mean of T18-W18, T36-W36', s['turnTW2_U']['point'])])
    add('L611.14', s['turn4_K']['point'], BASE + 'As L611.13, true camera.', ambiguity=tok_amb,
        alts=[alt('SPEC chain: L36 - C36 only', s['turnLC36_K']['point']),
              alt('cut photos only: mean of L18-C18, L36-C36', s['turnLC2_K']['point']),
              alt('whole photos only: mean of T18-W18, T36-W36', s['turnTW2_K']['point'])])
    cd = s['count_dir']
    add('L611.15', cd['mean4_both'],
        'Per photo cut effect (mean of the four comparisons of L611.1/L611.2); count of photos with cut effect < 0 '
        'without the camera AND > 0 with it.',
        ambiguity='"These directions" read as the directions of the cut effect, per photo on the mean of the four '
                  'comparisons, both cameras jointly.',
        alts=[alt('unknown camera only (< 0)', cd['mean4_U']), alt('true camera only (> 0)', cd['mean4_K']),
              alt('each of the four comparisons separately, both cameras', cd['each4_both']),
              alt('X17 gap (L36 new - A0 old) < 0 for U and > 0 for K', cd['gap_both']),
              alt('cut, tokens (4-mean) and turn (4-mean) all in the printed directions, both cameras',
                  cd['all_steps_mean4_both'])])
    add('L611.16', s['seen2_U']['point'],
        BASE + 'Per photo mean over 1,800 and 3,600 tokens of e(C) - e(W on the pixels C shows) (records field window; '
               'same pixels and truth as C, checked), unknown camera. ' + BOOT, interval=s['seen2_U'],
        ambiguity='"Same measured points" = the measured points of C, which lie inside W (SPEC "window").')
    add('L611.17', s['seen2_K']['point'], BASE + 'As L611.16, true camera. ' + BOOT, interval=s['seen2_K'],
        ambiguity='As L611.16.')
    add('L611.18', s['scored2_U']['point'],
        BASE + 'Per photo mean over 1,800 and 3,600 tokens of e(W on C pixels) - e(W all points), unknown camera. '
               'Check: L611.16 + L611.18 = mean no-turn cut effect %.6f.' % s['cutnoturn2_U']['point'])
    add('L611.19', s['scored2_K']['point'], BASE + 'As L611.18, true camera. No-turn total %.6f.' % s['cutnoturn2_K']['point'])
    add('L611.20', s['tpp_ratio']['arith_1242_750'],
        'Arithmetic: at equal token count, tokens per pixel scale with 1/area; whole 1242 x 375 vs cut 750 x 375 '
        '-> 1242/750. From the stored shapes of the 40 photos (records hw) the ratio of areas has median %.4f '
        '(range %.4f to %.4f).' % (s['tpp_ratio']['median'], s['tpp_ratio']['min'], s['tpp_ratio']['max']),
        ambiguity='1242 is not printed in the paper body (only in a comment and in the SPEC); 750 is the cut width.')
    eq_amb = ('Token counts and pairing at equal tokens per pixel are not stated in the paper. The only such run is '
              'Lp (loader turn and cut, 2,170-2,236 tokens, as many tokens per pixel as W/T at 3,600). Primary: Lp - T36 '
              '(SPEC: "the cut at equal tokens per pixel (T to L with 2,174)"); single comparison.')
    add('L611.21', s['eqtpp_LpT36_U']['point'], BASE + 'Per photo e(Lp) - e(T36), unknown camera. ' + BOOT,
        interval=s['eqtpp_LpT36_U'], ambiguity=eq_amb,
        alts=[alt('Lp - W36 (no turn on the whole photo)', s['eqtpp_LpW36_U']['point'], s['eqtpp_LpW36_U']['lo'],
                  s['eqtpp_LpW36_U']['hi'])])
    add('L611.22', s['eqtpp_LpT36_K']['point'], BASE + 'As L611.21, true camera. ' + BOOT,
        interval=s['eqtpp_LpT36_K'], ambiguity=eq_amb,
        alts=[alt('Lp - W36', s['eqtpp_LpW36_K']['point'], s['eqtpp_LpW36_K']['lo'], s['eqtpp_LpW36_K']['hi'])])

    # ---- constant gains
    gw, gc = s['gain_const_W36'], s['gain_const_C36']
    CM = ('True camera, 3,600 tokens, no turn, section 3.1 score: W36_K (whole) / C36_K (cut). The constant adds .0407 '
          'to ln predicted depth, so e_c = e + .0407 exactly (median shift). M = mean |e|, photos equal within drive, '
          'drives equal; gain = 100 (1 - M_c / M). ')
    add('L613.2', gw['point'], CM + 'Whole photos. ' + BOOT, interval=gw,
        alts=[alt('photos counted equally', s['photos_equal_gain_const_W36'])])
    add('L613.3', s['M_W36'], CM + 'M of MoGe-2 (with normals) on whole photos.')
    add('L613.4', s['Mc_W36'], CM + 'M of MoGe-2 plus .0407 on whole photos.')
    add('L613.5', gc['point'], CM + 'Cut photos (C, 2:1, no turn). ' + BOOT, interval=gc,
        alts=[alt('photos counted equally', s['photos_equal_gain_const_C36'])])
    add('L613.6', s['M_C36'], CM + 'M of MoGe-2 on cut photos.')
    add('L613.7', s['Mc_C36'], CM + 'M of MoGe-2 plus .0407 on cut photos.')

    # ---- field of view
    FV = ('records field fov (model\'s own horizontal field of view, degrees; fov_true reproduces 2 atan(W/2f) with '
          'the KITTI focal length, e.g. 81.43 for 1242 px) and fov_true; unknown camera; median over the 40 photos. ')
    f = s['fov_C36']
    add('L613.8', f['median_model'], FV + 'Cut photo C at 3,600 tokens.',
        ambiguity='Token/turn setting not stated; read as 3,600 tokens, no turn (paragraph opening).',
        alts=[alt('C at 1,800 tokens', s['fov_C18']['median_model']), alt('L (turned) at 3,600', s['fov_L36']['median_model']),
              alt('drives-equal mean, C36', f['deq_mean_model'])])
    add('L613.9', f['median_true'], FV + 'True value for the cut photo C (from records fov_true, computed from the '
        'KITTI camera).', alts=[alt('L (turned and cut) true FOV', s['fov_L36']['median_true'])])
    f = s['fov_W36']
    add('L613.10', f['median_model'], FV + 'Whole photo W at 3,600 tokens.', ambiguity='As L613.8.',
        alts=[alt('W at 1,800 tokens', s['fov_W18']['median_model']), alt('T (turned whole) at 3,600', s['fov_T36']['median_model']),
              alt('drives-equal mean, W36', f['deq_mean_model'])])
    add('L613.11', f['median_true'], FV + 'True value for the whole photo W.',
        alts=[alt('T (turned whole) true FOV', s['fov_T36']['median_true'])])

    # ---- depth shift in metres
    DM = ('Per-point predicted depth with the true camera minus without, d_K(p) - d_U(p), metres, from the point files, '
          'all measured points; per photo mean (within-photo SD at most %.1e m, range at most %.1e m: the shift is '
          'constant per photo, as stated); drives equal. Setting 3,600 tokens, no turn. ')
    d = s['dm_C36']
    add('L613.12', d['deq_mean_of_photo_means'],
        DM % (d['max_within_photo_sd'], d['max_within_photo_range']) + 'Cut photos C36.',
        ambiguity='Weighting ("on average") and token/turn setting not stated; drives equal and C/W at 3,600, no turn.',
        alts=[alt('photos counted equally', d['photos_equal_mean']), alt('C at 1,800 tokens, drives equal',
              s['dm_C18']['deq_mean_of_photo_means']), alt('L (turned) at 3,600', s['dm_L36']['deq_mean_of_photo_means'])])
    d = s['dm_W36']
    add('L613.13', d['deq_mean_of_photo_means'],
        DM % (d['max_within_photo_sd'], d['max_within_photo_range']) + 'Whole photos W36.',
        ambiguity='As L613.12.',
        alts=[alt('photos counted equally', d['photos_equal_mean']), alt('W at 1,800 tokens, drives equal',
              s['dm_W18']['deq_mean_of_photo_means']), alt('T (turned) at 3,600', s['dm_T36']['deq_mean_of_photo_means'])])

    # ---- depth bands
    BD = ('True camera, 3,600 tokens, no turn. Same points: measured points of the cut photo C (all lie inside W). '
          'Per photo band error e_band = median over band points of ln(d_hat/d), on C36_K and on W36_K at the same points; '
          'per photo difference e_band(C) - e_band(W); drives equal. ')
    bamb = ('Aggregation within a photo (median of the band vs median of per-point change vs mean) and the point set '
            'are not stated; primary uses the section 3.1 median and the same points.')
    for id_, nm, band in (('L613.14', 'lt8', 'true depth < 8 m'), ('L613.16', 'gt30', 'true depth > 30 m')):
        b = s['bdiff_med_' + nm]
        add(id_, b['point'], BD + 'Band: %s. ' % band + BOOT, interval=b, ambiguity=bamb,
            alts=[alt('per photo median of per-point change ln d_C - ln d_W', s['bdiff_medpp_' + nm]['point'],
                      s['bdiff_medpp_' + nm]['lo'], s['bdiff_medpp_' + nm]['hi']),
                  alt('per photo mean of per-point change', s['bdiff_mean_' + nm]['point']),
                  alt('W band over all W points in the band (not only C points)', s['bdiff_Wall_' + nm]['point'],
                      s['bdiff_Wall_' + nm]['lo'], s['bdiff_Wall_' + nm]['hi']),
                  alt('pooled points: difference of medians', s['pooled_' + nm]['diff_of_medians']),
                  alt('pooled points: median of per-point change', s['pooled_' + nm]['median_of_diff'])])
    for id_, nm, band in (('L613.19', 'lt8', 'true depth < 8 m'), ('L613.21', 'gt30', 'true depth > 30 m')):
        add(id_, s['bandC_' + nm]['point'],
            'Cut photos C36, true camera, 3,600 tokens, no turn. Per photo median of ln(d_hat/d) over points with %s; '
            'photos equal within drive, drives equal.' % band,
            ambiguity='Aggregation over photos and points not stated.',
            alts=[alt('per photo mean over band points, drives equal', s['bandC_mean_' + nm]['point']),
                  alt('pooled points, median', s['pooled_' + nm]['bandC_median']),
                  alt('pooled points, mean', s['pooled_' + nm]['bandC_mean'])])

    cb = s['const_bins']
    w1 = a['width_1']
    w2 = a['width_2']
    cbs = a['coarse_bands']
    add('L613.22', cb['first_bin_help_deq'],
        'Cut photos C36, true camera. 1-m bins of true depth; per photo band error e = median ln(d_hat/d) in the bin; '
        'harm = |e + .0407| - |e|, photos equal within drive, drives equal; threshold = lower edge of the first bin '
        '(from near) where the harm is <= 0. Harm by bin from 8 m: %s.' % cb['harm_deq_by_bin'][8:16],
        ambiguity='How the threshold was found is not stated (post hoc). Primary fixed before computing: first 1-m bin '
                  'whose drives-equal band harm is <= 0. Bins of 12-14 m are still harmed on average (13-14 m: +.003).',
        alts=[alt('pooled points, mean per-point harm by 1-m bin, first bin <= 0', cb['first_bin_help_pooled']),
              alt('pooled share of points harmed <= .5, 1-m bins', w1['first_bin_share_harmed_le_half']),
              alt('2-m bins, drives-equal per-photo mean harm, first bin <= 0', w2['first_bin_ppmean_deq_help']),
              alt('check with bands whose edges are taken from the text (circular): 8-12 m harm %.4f, 12-18 m harm %.4f'
                  % (cbs['8-12']['harm_bandmedian_deq'], cbs['12-18']['harm_bandmedian_deq']), 12)])
    add('L613.23', cb['first_D_far_helped_on_most_of_40'],
        'Cut photos C36, true camera. For D = 1, 2, ... m: per photo the band of all points with true depth > D, band '
        'error e = median ln(d_hat/d); the constant helps that photo if |e + .0407| < |e|. Threshold = smallest D with '
        'more than 20 of the 40 photos helped. Photos helped for D = 1..20: %s.' % cb['help_far_count_by_D'][:20],
        ambiguity='Binning and per-photo criterion not stated (post hoc). Primary fixed before computing (cumulative '
                  'band beyond D). Under it the statement "helps on most photos beyond 18 m" is true (36 of 40), but '
                  'the smallest such depth is lower.',
        alts=[alt('per 1-m bin [D, D+1): first bin from which a majority of photos with points is helped in every '
                  'later bin (>= 10 photos)', cb['first_bin_majority_helped_beyond']),
              alt('per 1-m bin, first bin with > 20 of 40 photos helped (band median)', w1['first_bin_most_of_40_helped_bandmedian']),
              alt('cumulative beyond D, per-photo mean per-point harm < 0, > 20 photos', a['cum_far_first_D_most_ppmean']),
              alt('check with text-derived bands (circular): photos helped 12-18 m %d/40, 18-30 m %d/40, > 30 m %d/40'
                  % (cbs['12-18']['photos_helped_bandmedian'], cbs['18-30']['photos_helped_bandmedian'],
                     cbs['30-1e+09']['photos_helped_bandmedian']), 18)])
    sh = s['share_lt12']
    add('L613.w1', sh['pooled'],
        'Share of all measured points of the 40 cut photos (C) with true depth < 12 m, pooled over photos.',
        ambiguity='Pooled vs per photo not stated.',
        alts=[alt('mean of per-photo shares, drives equal', sh['deq_mean_of_photo_shares']),
              alt('mean of per-photo shares, photos equal', sh['photos_equal_mean'])])

    # ---- strip
    ST = ('Strip S36 (as wide as C, middle rows, 3,600 tokens); per photo e(S36) - e(W36 on the strip\'s measured '
          'points; mapping S -> C -> W checked on the truth maps). ')
    samb = 'Token count and turn for the strip comparison not stated; S exists only at 3,600 tokens, compared with W36.'
    add('L615.2', s['strip_U']['point'], BASE + ST + 'Unknown camera. ' + BOOT, interval=s['strip_U'], ambiguity=samb,
        alts=[alt('S36 minus W36 on all W points', s['strip_vsWall_U']['point'], s['strip_vsWall_U']['lo'], s['strip_vsWall_U']['hi']),
              alt('S36 minus C36 on the strip points', s['strip_vsC_U']['point'], s['strip_vsC_U']['lo'], s['strip_vsC_U']['hi'])])
    add('L615.3', s['strip_K']['point'], BASE + ST + 'True camera. ' + BOOT, interval=s['strip_K'], ambiguity=samb,
        alts=[alt('S36 minus W36 on all W points', s['strip_vsWall_K']['point'], s['strip_vsWall_K']['lo'], s['strip_vsWall_K']['hi']),
              alt('S36 minus C36 on the strip points', s['strip_vsC_K']['point'], s['strip_vsC_K']['lo'], s['strip_vsC_K']['hi'])])
    add('L615.5', s['photos_most_common_date'][1],
        'Recording date = first 10 characters of the KITTI photo id (drive name). Dates of the 40 photos: %s.' % s['dates'])

    ambig = [
        'L609.2: stored old errors taken from D001_main (only stored 1,800-token, 384-px run of the X17 model file on these 40 photos); "middle photo" = median of per-photo |diff|, larger camera reported.',
        'L611.6/L611.8 (and shares L611.5/L611.7): whole difference = X17 L36 new score minus X17 A0 old score (SPEC "Gap"); alternative stored published minus stored old given.',
        'L611.11-L611.14: token and turn steps read as mean of their four factorial comparisons (parallel to the cut); the SPEC chain (W36-W18; L36-C36) given as alternative.',
        'L611.15: directions = cut effect per photo (mean of four comparisons), both cameras jointly.',
        'L611.21/L611.22: equal tokens per pixel = Lp minus T36 (SPEC); Lp minus W36 as alternative.',
        'L613.8-L613.13: settings for FOV and metre shift taken as 3,600 tokens, no turn; drives-equal mean for the metre shift.',
        'L613.14/L613.16/L613.19/L613.21: band error = median of ln(d_hat/d) over band points per photo, same (C) points for the cut-minus-whole change, drives equal.',
        'L613.22/L613.23: thresholds found post hoc by an unstated procedure; primary procedures fixed before computing give 14 m and 8 m; text-derived bands only as a circular check.',
        'L613.w1: pooled share of points.',
        'L615.2/L615.3: W at 3,600 tokens on the strip points.',
    ]
    files_read = [
        'research_autonomy/audits/A1_replication/recompute/TASKS.json',
        'research_autonomy/audits/A1_replication/LIST.json',
        'research_autonomy/audits/A1_replication/LIST.md (header, Tolerances, Blindness, G10_x17 rows)',
        'research_autonomy/reports/PAPER_DRAFT.md (lines 60-127, 229-243, 259-268, 505-530, 576-625)',
        'research_autonomy/experiments/X17_feeding_steps/SPEC.md',
        'research_autonomy/results/x17/records.jsonl',
        'iLab (read-only, ilab get): /common/users/$USER/vo/results/x17/points/00.npz ... 39.npz (sha256 checked against the cluster copies) and sha256 of /common/users/$USER/vo/results/x17/records.jsonl (identical to the checkout)',
        'research_autonomy/results/dimed_errors/README.md',
        'research_autonomy/results/dimed_errors/errors_44runs.npz',
        'DepthModelMax_Research/campaigns/v5_macos_20261216/manifests/cohort_v1.json (structure, KITTI entries)',
        'DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/D001_main/per_image.csv',
        'DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/D001_main/records.jsonl',
        'DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/D001_main/models.json',
        'DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/D001_pilot/records.jsonl (domain counts only)',
        'DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/VOD-E003_teacher_baselines/*/per_image.csv (header and family counts only; not used)',
        '~/.claude/.../memory/ilab-access.md (how to use the ilab command)',
    ]
    outj = {'group': 'G10_x17', 'task': 'G10_x17', 'items': items, 'files_read': files_read, 'ambiguities': ambig,
            'notes': ('All 43 rows computed. Records new/window/old scores reproduced exactly from the per-point files. '
                      'Place labels: the 40 photos fall in 28 KITTI drives, matching KITTI (28) in Table 4. '
                      'Bootstrap: 10 seeds (1..10) x B = 1000, drives redrawn, numpy linear percentiles. '
                      'Scripts: compute.py, compute_alt.py, make_output.py in this folder; per-photo table per_photo.csv.')}
    with open(os.path.join(here, 'recomputed.json'), 'w') as fh:
        json.dump(outj, fh, indent=1)
    print(len(items))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
