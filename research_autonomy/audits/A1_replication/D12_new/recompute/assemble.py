"""D12 blind recompute, step 5: write recomputed.json for the 91 rows of kinds R and C of LIST_D12.json."""
import os
import json
import re

HERE = os.path.dirname(os.path.abspath(__file__))
LIST = os.path.join(os.path.dirname(HERE), 'LIST_D12.json')
PAPER = os.path.join(os.path.dirname(HERE), 'PAPER_d12.md')

M = ("Per-photo e (median ln(pred/true)); |e| averaged photos -> places -> sets, sets equal; gain = 100(1 - A_X/A_ref); "
     "MoGe-2 plus the constant: e + .0407 per photo; harm = -gain. Cut = published errors (errors_44runs.npz); whole = "
     "x22/x36 frame W (DIODE: published, loader changes nothing); 1,200 tokens = x25 level 'low' (frame L cut, W whole; "
     "DIODE: x25 DIODE run, cam K, which matches the published withK run better than cam J). Places: record labels (NYUv2 "
     "8-number blocks 157, KITTI drives 28, ETH3D scenes 10, iBims-1 photos 100, DDAD 80-frame blocks 50, HAMMER scenes 7), "
     "DIODE scans 20 (npz). Interval: places redrawn with replacement within each set, sets fixed, one draw for every config "
     "(paired), numpy percentile 2.5/97.5 (linear), 20 seeds x B=1000; lo/hi = mean over seeds, lo_sd/hi_sd = sd over seeds. ")
OS = ("Over sets: r_s = ln(A_X,s/A_ref,s) on each of the 7 sets (point values), mean and t interval (t_.975,6 = 2.447), "
      "gain = 100(1 - exp(.)), harm = 100(exp(.) - 1); analytic, no redraw noise. ")
PAIR = 'Whole minus cut: primary reading paired (same place draw for both feedings); not stated in the paper.'
OSAMB = 'Transform of the t interval assumed 100(1-exp(.)) of the mean ln ratio (3.1: "counted on the ln of each set\'s error ratio").'


def r(x, nd=3):
    return None if x is None else round(float(x), nd)


def main(argc: int, *argv: str) -> int:
    L = json.load(open(LIST))
    b = json.load(open(HERE + '/boot_out.json'))
    ex = json.load(open(HERE + '/extra_out.json'))
    ck = json.load(open(HERE + '/checks.json'))
    p625 = json.load(open(HERE + '/p625_out.json'))
    paper = open(PAPER).read().split('\n')
    s8rows = [ln for ln in paper[699:745] if re.match(r'^\| (\d+)\. ', ln)]
    n_s8 = len(s8rows)
    items = []

    def boot(id_, src, point_only=False, amb='', extra=''):
        q = b[src]
        it = {'id': id_, 'status': 'computed', 'point': r(q['point'], 4), 'lo': None, 'hi': None, 'lo_sd': None, 'hi_sd': None,
              'exact_interval': False, 'method': M + f'Quantity {src}. ' + extra, 'ambiguity': amb, 'cannot_reason': ''}
        if not point_only:
            it.update({'lo': r(q['lo']), 'hi': r(q['hi']), 'lo_sd': r(q['lo_sd']), 'hi_sd': r(q['hi_sd'])})
        items.append(it)

    def overs(id_, src, extra=''):
        q = b[src]
        a = q['alt_mean_of_set_gains']
        items.append({'id': id_, 'status': 'computed', 'point': r(q['point']), 'lo': r(q['lo']), 'hi': r(q['hi']),
                      'lo_sd': 0.0, 'hi_sd': 0.0, 'exact_interval': True, 'method': OS + f'Quantity {src}. ' + extra
                      + f" Per-set gains: {q['per_set']}.", 'ambiguity': OSAMB + f' Alternative (mean of per-set gains, t): '
                      f'{r(a[0], 2)} [{r(a[1], 2)}, {r(a[2], 2)}] (sign as gain).', 'cannot_reason': ''})

    def const(id_, v, method, amb=''):
        items.append({'id': id_, 'status': 'computed', 'point': v, 'lo': None, 'hi': None, 'lo_sd': None, 'hi_sd': None,
                      'exact_interval': False, 'method': method, 'ambiguity': amb, 'cannot_reason': ''})

    N18 = ("Count of published runs other than MoGe-2 with both an unknown- and a true-camera run in errors_44runs.npz: "
           + ', '.join(ck['eighteen']))
    N13 = f"18 minus those run on whole photos (frame W in x22/x36: {', '.join(ck['rerun'])})"
    pd = ck['parity_dp2h']
    for it in L['items']:
        if it['kind'] not in ('R', 'C'):
            continue
        i = it['id']
        if i in ('P16.1',):
            boot(i, 'P16.1', point_only=True, extra='Cut, unknown camera, MoGe-2 plus the constant over MoGe-2, 7 sets.')
        elif i in ('P16.2', 'P38.2'):
            overs(i, 'P16.2', 'Cut, true camera, MoGe-2+.0407 vs MoGe-2 (harm, positive).')
        elif i in ('P16.3', 'P38.3'):
            boot(i, 'P16.3', extra='Whole photos, true camera, harm of the constant, 7 sets (DIODE published).')
        elif i == 'P16.4':
            c = ex['cplace_cut']
            items.append({'id': i, 'status': 'computed', 'point': r(c['mean_t'][0]), 'lo': r(c['mean_t'][1]), 'hi': r(c['mean_t'][2]),
                          'lo_sd': 0.0, 'hi_sd': 0.0, 'exact_interval': True,
                          'method': 'c_place (3.3) per set from signed place means; lines MoGe = moge2, metricanything_pointmap; Uni = '
                          'unidepth_v2, unik3d (abstract); published cut runs, unknown camera; mean of the 7 values and t interval '
                          f"(6 df). Per set: { {k: round(v, 3) for k, v in c['per_set'].items()} }",
                          'ambiguity': f"Line members taken from the abstract. Fisher-z alternative: {[round(x, 3) for x in c['fisher_z_alt']]}",
                          'cannot_reason': ''})
        elif i == 'P16.6':
            c = ex['cplace_whole']
            const(i, r(c['mean_t'][0]), 'As P16.4 on whole photos (x22 frame W, cam U; DIODE published). t interval '
                  f"{[round(x, 3) for x in c['mean_t']]}; per set { {k: round(v, 3) for k, v in c['per_set'].items()} }")
        elif i in ('P16.7', 'P38.5', 'P316.1', 'P396.1', 'P658.10', 'P722.4'):
            const(i, ck['n18'], N18)
        elif i in ('P316.2', 'P625.7', 'P658.9', 'P660.1'):
            const(i, ck['n13'], N13)
        elif i in ('P16.8', 'P38.6', 'P319.1', 'P396.3', 'P739.2'):
            boot(i, 'P16.8', extra='Whole photos, true camera, depthpro2_h over MoGe-2, 7 sets (DIODE published).')
        elif i == 'P16.9':
            const(i, ex['newphotos_rellis']['n_photos'], 'Photos per arm in experiments/R2/gate1_records (zedd 46, rellis 200, fiord 92).')
        elif i == 'P16.10':
            q = ex['newphotos_rellis']
            a = ex['newphotos_rellis_nocomp']
            items.append({'id': i, 'status': 'computed', 'point': r(q['point']), 'lo': r(q['lo']), 'hi': r(q['hi']),
                          'lo_sd': r(q['lo_sd']), 'hi_sd': r(q['hi_sd']), 'exact_interval': False,
                          'method': "gate1_records: arm ensemble/U vs metricanything_pointmap/U, |e_med| photos->places->sets equal "
                          "(ZEDD 46 photo places, RELLIS-3D 20 'scene' blocks, FIORD 4 scenes); places redrawn within sets, 20 seeds x B=1000. "
                          f"Set sizes (avg, MA): {q['sizes']}",
                          'ambiguity': f"Two RELLIS files; primary rellis.jsonl.gz. With rellis_nocomp: {r(a['point'])} [{r(a['lo'])}, {r(a['hi'])}].",
                          'cannot_reason': ''})
        elif i == 'P38.4':
            overs(i, 'P38.4', 'Whole photos, true camera, harm of the constant.')
        elif i in ('P310.3', 'P310.4', 'P310.5', 'P310.6', 'P318.1', 'P318.2', 'P318.3', 'P318.4', 'P318.5', 'P318.7',
                   'P319.3', 'P319.5', 'P319.7', 'P320.8', 'P320.10', 'P320.12', 'P658.1', 'P669.1', 'P669.2', 'P669.3',
                   'P675.1', 'P675.2', 'P675.3', 'P680.1', 'P680.2', 'P680.3', 'P683.1', 'P695.9', 'P695.10', 'P695.11',
                   'P695.12', 'P695.13', 'P697.1', 'P697.2', 'P697.3', 'P697.4', 'P722.3'):
            amb = ''
            if i == 'P683.1':
                amb = 'Feeding not named on the line; primary whole photos (paragraph on Table S7 and the off-centre axis of whole photos).'
            if i == 'P658.1':
                amb = 'Counterfactual read as: published cut true-camera errors of depthpro2_h against MoGe-2 on whole photos, true camera, paired draws.'
            if i == 'P320.10':
                amb = PAIR + ' Read as gain(whole) - gain(cut) of the constant, true camera, 6 sets without KITTI.'
            if i == 'P320.12':
                amb = PAIR + ' UniDepthV2-L over MoGe-2, unknown camera, without KITTI.'
            if i in ('P695.11', 'P695.13', 'P697.2', 'P697.4'):
                amb = 'Cut at 1,200 tokens: x25 frame L on six sets plus x25 DIODE run (whole = cut on DIODE).'
            boot(i, i, amb=amb)
        elif i in ('P318.6', 'P318.11', 'P319.2', 'P669.4', 'P675.4', 'P680.4'):
            boot(i, i, amb=PAIR)
        elif i == 'P695.8':
            boot(i, 'P318.2')
        elif i == 'P319.4':
            boot(i, 'P319.4', point_only=True)
        elif i in ('P319.6', 'P739.6'):
            overs(i, 'P319.6', 'Whole photos, true camera, depthpro2_h over MoGe-2.')
        elif i == 'P320.5':
            boot(i, 'P320.5', point_only=True, extra='MoGe-2, whole, true camera, KITTI, mean |e| over drives.')
        elif i == 'P320.6':
            boot(i, 'P320.6', point_only=True, extra='depthpro2_h, cut (published), true camera, KITTI.')
        elif i == 'P320.7':
            boot(i, 'P320.7', point_only=True, extra='depthpro2_h, whole, true camera, KITTI.')
        elif i == 'P320.9':
            boot(i, 'P320.9', amb="Read as 100(A_whole/A_cut - 1) for MoGe-2, true camera, 7 sets; alternative 100(1 - A_cut/A_whole) "
                                   f"= {r(100 * (1 - 1 / (1 + b['P320.9']['point'] / 100)), 2)}.")
        elif i == 'P625.6':
            q = p625['U|moge2_vitl_normal']
            const(i, r(q['median_old'], 5), 'results/x17/records.jsonl, setting A0 (whole photo), cam U, field old (older own run on the '
                  'uncut photo, 40 KITTI photos): median |old - published cut error|.',
                  f"Which MoGe-2: primary the one with normals (that of the 191-photo comparison); with plain moge2 {r(p625['U|moge2']['median_old'], 5)}.")
        elif i in ('P658.2', 'P658.7'):
            const(i, pd['K' if i == 'P658.2' else 'U']['n'], 'Number of depthpro2_h frame-L (loader cut) records, cam ' + ('K' if i == 'P658.2' else 'U') + ', x36.')
        elif i == 'P658.3':
            const(i, r(pd['K']['median_all'], 6), 'Median over 179 photos of |e_L,K - e_pub(depthpro2_h_withK)|.')
        elif i == 'P658.4':
            const(i, r(pd['K']['max_set_median'], 6), 'Largest per-set median of the same (ETH3D).',
                  'Read as largest per-set median; per-set maxima are larger (up to .022 on HAMMER).')
        elif i == 'P658.5':
            const(i, r(pd['U']['per_set']['iBims-1'][1], 6), 'iBims-1 (5 photos), cam U: median |e_L,U - e_pub(depthpro2_h)|.')
        elif i == 'P658.8':
            const(i, r(pd['U']['median_all'], 6), 'All 179 photos, cam U, median |e_L,U - e_pub|.')
        elif i == 'P707.1':
            const(i, n_s8 - 1, f'Rows numbered in Table S8 of the paper ({n_s8}) less row 24, added later.',
                  'Count of the paper\'s own table rows, not of a raw record.')
        elif i == 'P722.7':
            const(i, b['draws_row10']['B10000'], 'Seeds (of 20, B=10,000 each) in which none of the 18 runs has a lower end > 0, '
                  f"true camera, cut, 7 sets. With B=1,000: {b['draws_row10']['B1000']}.", 'B per set of draws not stated; primary 10,000 (3.1).')
        elif i == 'P723.3':
            items.append({'id': i, 'status': 'cannot', 'point': None, 'lo': None, 'hi': None, 'lo_sd': None, 'hi_sd': None,
                          'exact_interval': False, 'method': '', 'ambiguity': 'The value referred to (without KITTI) is recomputed under P310.4.',
                          'cannot_reason': "Not a quantity: '10' is the cross-reference 'see row 10' in Table S8 row 11."})
        elif i == 'P723.5':
            q = b['P669.1']
            const(i, 20 - q['B10k_seeds_lo_above0'] - q['B10k_seeds_hi_below0'],
                  f"Seeds (of 20, B=10,000) where depthpro2_h cut true-camera interval includes 0. With B=1,000: "
                  f"{20 - q['seeds_lo_above0'] - q['seeds_hi_below0']}.", 'B per set of draws not stated; primary 10,000.')
        elif i == 'P723.6':
            overs(i, 'P723.6', 'Cut, true camera, depthpro2_h over MoGe-2.')
        elif i == 'P739.3':
            boot(i, 'P319.3')
        elif i == 'P739.4':
            boot(i, 'P669.1', point_only=True, extra='Cut (published), true camera, depthpro2_h over MoGe-2.')
        elif i == 'P739.5':
            q = b['P669.2']
            const(i, q['B10k_seeds_lo_above0'], f"Seeds (of 20, B=10,000) with lower end > 0, whole, true camera, depthpro2_h. "
                  f"With B=1,000: {q['seeds_lo_above0']}.", 'B per set of draws not stated; primary 10,000.')
        else:
            items.append({'id': i, 'status': 'cannot', 'point': None, 'lo': None, 'hi': None, 'lo_sd': None, 'hi_sd': None,
                          'exact_interval': False, 'method': '', 'ambiguity': '', 'cannot_reason': 'not handled'})
    out = {'n_items': len(items), 'n_seeds': 20, 'B': 1000,
           'files_read': ['results/dimed_errors/errors_44runs.npz', 'results/x22/records.jsonl.gz', 'results/x36/records.jsonl.gz',
                          'results/x25/records.jsonl.gz', 'results/x17/records.jsonl', 'experiments/R2/gate1_records/*.jsonl.gz',
                          'D12_new/LIST_D12.json', 'D12_new/PAPER_d12.md', 'LIST.md', 'I2_twin/groups/G08a_tableS7, G08b (programs)',
                          'results/*/SHA256.txt'],
           'items': items}
    with open(HERE + '/recomputed.json', 'w') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(len(items), sum(x['status'] == 'computed' for x in items), [x['id'] for x in items if x['status'] != 'computed'])
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
