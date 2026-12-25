"""Assemble recomputed.json for group G08a_tableS7 from boot_out.json, alt_unpaired.json and arith_L623.json."""
import json

OUT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/recompute/G08a_tableS7'
R = lambda x: None if x is None else round(float(x), 3)

METHOD = ("Per-photo e (field 'e' of results/x22/records.jsonl.gz, frame W = whole photo, cam U/K; published e from "
          "errors_44runs.npz runs <model> / <model>_withK for cut photos and for DIODE in every column). |e| (or |e+.0407|) "
          "averaged photos->places->sets, sets equal; gain = 100(1-A_X/A_ref). Places: X22 labels (NYUv2 8-number blocks 157, "
          "KITTI drives 28, ETH3D scenes 10, iBims-1 photos 100, DDAD 80-frame blocks 50, HAMMER scenes 7) applied to the "
          "published photos by (set,id); DIODE scans 20 (npz). Interval: places redrawn with replacement within every set, "
          "sets fixed, one draw shared by all models, both feedings and all columns; numpy percentile (linear) 2.5/97.5; "
          "20 seeds x B=1000, lo/hi = mean over seeds, lo_sd/hi_sd = sd over seeds.")
COLS = {1: 'Cut (published), 7 sets', 2: 'Whole, 7 sets (DIODE published)', 3: 'Whole without DIODE, 6 sets',
        4: 'Whole minus cut, points, paired draw, 7 sets'}
PAIR_AMB = ("Pairing of the whole-minus-cut interval is not stated; primary reading: same place draw for both "
            "feedings (paper 3.1/S5: one draw applied to every model in a comparison). Alternative: independent draws.")


def main(argc: int, *argv: str) -> int:
    b = json.load(open(OUT + '/boot_out.json'))
    rows = b['rows']
    alt = json.load(open(OUT + '/alt_unpaired.json'))
    ar = json.load(open(OUT + '/arith_L623.json'))
    nS, B = b['n_seeds'], b['B']
    items = []

    def direct(id_, src, sign=1, point_only=False, extra=''):
        r = rows[src]
        j = int(src.split('.')[1])
        if sign == 1:
            p, lo, hi, lsd, hsd = r['point'], r['lo'], r['hi'], r['lo_sd'], r['hi_sd']
        else:  # printed as a harm (positive = more error): negate and swap ends
            p, lo, hi, lsd, hsd = -r['point'], -r['hi'], -r['lo'], r['hi_sd'], r['lo_sd']
        it = {'id': id_, 'status': 'computed', 'point': R(p),
              'method': f"{src} ({r['cam']} camera, X={r['X']}, ref={r['ref']}, column {COLS[j]}); common method M in notes."
                        + (' Sign: printed as harm, value = -gain, ends swapped.' if sign == -1 else ''),
              'ambiguity': PAIR_AMB if j == 4 else '', 'cannot_reason': '', 'exact_interval': False}
        if point_only:
            it.update({'lo': None, 'hi': None, 'note': f'interval of the same quantity under my reading: [{lo:.2f}, {hi:.2f}] (not printed on this line). ' + extra})
        else:
            it.update({'lo': R(lo), 'hi': R(hi), 'lo_sd': R(lsd), 'hi_sd': R(hsd), 'n_seeds': nS, 'B': B, 'note': extra})
        if j == 4:
            a = alt[src]
            if sign == 1:
                it['alternatives'] = [{'label': 'unpaired: cut and whole redrawn independently', 'point': R(p),
                                       'lo': R(a['lo']), 'hi': R(a['hi'])}]
        items.append(it)

    for ln in range(627, 641):
        for j in range(1, 5):
            extra = ''
            if f'L{ln}.{j}' == 'L634.2':
                extra = f"lower end > 0 in {rows['L634.2']['n_seeds_lo_above0']} of {nS} seeds"
            direct(f'L{ln}.{j}', f'L{ln}.{j}', extra=extra)
    direct('L16.7', 'L627.2', sign=-1)
    direct('L297.1', 'L627.2', sign=-1)
    direct('L353.2', 'L627.2', sign=-1, point_only=True)
    direct('L298.1', 'L633.2')
    direct('L298.2', 'L637.2')
    direct('L298.5', 'L635.2')
    direct('L298.6', 'L635.4')
    direct('L298.8', 'L634.2', extra=f"lower end > 0 in {rows['L634.2']['n_seeds_lo_above0']} of {nS} seeds")
    direct('L298.11', 'L634.4')
    direct('L298.14', 'L636.2')
    direct('L298.15', 'L636.3')
    direct('L300.8', 'L636.4', point_only=True)
    direct('L645.6', 'L632.2', point_only=True)
    items.append({'id': 'L623.1', 'status': 'computed', 'point': R(ar['max_end_diff_printed']), 'lo': None, 'hi': None,
                  'method': ("Kind A from printed numbers: max over the 14 rows and both ends of |S7 cut-column end (lines 627-640) - "
                             "matching Table 5 end (lines 277-283; columns unknown/over MoGe-2, unknown/over MoGe-2 plus one "
                             "constant, true camera/over MoGe-2)|; at line " + str(ar['at_line']) + " (FoundationGeo-1.1, true camera, "
                             "upper end). Printed points of the two tables are equal in all 14 rows (max point diff "
                             + str(ar['max_point_diff_printed']) + ")."),
                  'ambiguity': '', 'cannot_reason': '',
                  'alternatives': [{'label': 'own recomputed cut-column ends (20x1000 mean) vs printed Table 5 ends',
                                    'point': R(ar['max_end_diff_own_cut_vs_T5_printed'])}]})
    items.append({'id': 'L623.w1', 'status': 'computed', 'point': 7, 'lo': None, 'hi': None,
                  'method': ("Count of sets averaged in the 7-set columns: 6 sets present as whole photos in X22 records "
                             "(NYUv2, KITTI, ETH3D, iBims-1, DDAD, HAMMER; 3,554 photos) + DIODE from the published errors."),
                  'ambiguity': '', 'cannot_reason': ''})
    order = json.load(open('/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/recompute/TASKS.json'))['G08a_tableS7']
    byid = {i['id']: i for i in items}
    assert set(byid) == set(order), (set(order) - set(byid), set(byid) - set(order))
    items = [byid[i] for i in order]
    files = [
        'research_autonomy/audits/A1_replication/recompute/TASKS.json',
        'research_autonomy/audits/A1_replication/LIST.json',
        'research_autonomy/audits/A1_replication/LIST.md (headings; lines 1-36: Tolerances, Blindness)',
        'research_autonomy/reports/PAPER_DRAFT.md (lines 14-18, 60-130, 227-246, 255-305, 350-355, 505-530, 600-650)',
        'research_autonomy/results/x22/records.jsonl.gz',
        'research_autonomy/results/x22/moge2_1.jsonl (first 600 bytes, format only)',
        'research_autonomy/results/x22/SHA256.txt',
        'research_autonomy/results/x22/.gitignore',
        'research_autonomy/results/x22/log.txt (first 1500 bytes: Slurm run log, no aggregates)',
        'research_autonomy/results/dimed_errors/README.md',
        'research_autonomy/results/dimed_errors/errors_44runs.npz',
    ]
    ambs = [PAIR_AMB,
            "Number of draws B of the paper is not stated; used 20 seeds x 1000.",
            "Records hold 'e' (all measured pixels, n = n_truth) and 'e_in' (a subset, n_in < n; not defined in the paper); "
            "used 'e', the paper's definition (median over every pixel with measured depth).",
            "S7 intervals are multi-set place redraws; the paper calls only per-set intervals on sets with <= 10 places exact, "
            "so S7 ends are treated as random-draw (not exact) intervals."]
    notes = ("Common method M: " + METHOD + " Frame meaning checked from data: frame L (loader cut, every 20th photo, 179 photos) reproduces the published "
             "per-photo errors (median |diff| .0002-.0005 for all 5 models x 2 cameras); frame W (whole) misses them by "
             ".018-.040; frame R exists only for UniDepthV2-L/UniK3D-L on KITTI (resized whole photo) and cam X only on the "
             "179 loader photos; neither is used. Place counts of the stored labels match Table 4 (NYUv2 157, KITTI 28, "
             "ETH3D 10, iBims-1 100, DDAD 50, HAMMER 7; DIODE 20 scans in the npz) and the labels equal the stated rules "
             "(id//8, frame//80, drive, scene, photo) for all 3,554 photos. Published photos (npz) and X22 whole photos "
             "are the same 3,554 ids. Harm rows (L16.7, L297.1, L353.2) are -gain of L627.2 with ends swapped.")
    out = {'group': 'G08a_tableS7', 'items': items, 'files_read': files, 'ambiguities': ambs, 'notes': notes,
           'task': 'Table S7 blind replication'}
    json.dump(out, open(OUT + '/recomputed.json', 'w'), indent=1, ensure_ascii=False)
    print(len(items))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
