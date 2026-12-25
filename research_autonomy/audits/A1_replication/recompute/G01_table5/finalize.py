"""Writes recomputed.json (the return value of group G01_table5) from items.json."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'

FILES_READ = [
    RA + '/audits/A1_replication/recompute/TASKS.json (key G01_table5)',
    RA + '/audits/A1_replication/LIST.json (rows of G01_table5 only)',
    RA + '/audits/A1_replication/LIST.md (lines 1-36: intro, Kinds, Tolerances, Blindness, Positive control)',
    RA + '/reports/PAPER_DRAFT.md (lines 1-125, 200-300, 349-355, 372-376, 455-463, 510-545, 618-667)',
    RA + '/results/dimed_errors/README.md',
    RA + '/results/dimed_errors/errors_44runs.npz',
    '/private/tmp/claude-501/s/981686340873/scratchpad/rows.txt (own extract of the 81 LIST.json rows)',
    RA + '/audits/A1_replication/recompute/G01_table5/{compute.py, assemble.py, finalize.py, raw_results.json, items.json, NOTES.md} (written by this replicator)',
    'Harness copies of this replicator\'s own command output (tool-results/*.txt in the session folder)',
]

AMBIGUITIES = [
    'Own constants (Table 5 column 3; line 287 third-column values): the paper says only "fitted on the other six benchmarks" (five without DIODE). '
    'Criterion and whether they are refitted in each redraw are not stated. Primary: k = minus the weighted median of e over the other sets with the '
    'paper\'s weights (the minimiser of the paper\'s own weighted mean |e+k|), fitted once and held fixed in the redraws; reference MoGe-2 gets its '
    'own constants too. Alternatives reported per row: refit inside every draw (same point); k = minus the weighted mean of e (fixed).',
    'Run names in errors_44runs.npz are not mapped to the paper\'s names in any file read. Reading R: largest Depth Pro 2 (H+) = depthpro2_h; '
    'Depth Pro 2 L = depthpro2 (the s, b, h sizes carry suffixes); MetricAnything = metricanything_pointmap (paper: point-map model); '
    'UniK3D-L = unik3d; UniDepthV2-L = unidepth_v2; FoundationGeo-1.1 = foundationgeo; MoGe-2 = moge2; true camera = *_withK.',
    'Stored place labels (pl) give one place per photo on NYUv2 (654) and DDAD (1,000), not Table 4\'s 157 and 50. The paper\'s block rule '
    '(8 photo numbers; 80 frame numbers) reproduces 157 and 50 exactly; that rule is used. The other five sets\' stored labels give Table 4\'s counts '
    '(KITTI 28, ETH3D 10, iBims-1 100, DIODE 20, HAMMER 7).',
    'The 18 runs are not listed in the paper. Reading S: every published run other than MoGe-2 that exists both without and with the true camera '
    '(metric3d_v2 and metricanything_depthmap exist only without it and are not counted). This gives 6 Table 5 rows + 4 large + 8 smaller sizes.',
    'L285.w5 "all worse than MoGe-2 without the camera": primary = point gain below 0 (8 of 8); alternative = interval wholly below 0 (7 of 8; '
    'unik3d_vitb is not).',
    'L287.w1: two of the four flips have six-set lower ends near 0 (UniK3D-L -0.05, sd .66 over seeds; Depth Pro 2 L -0.43, sd .37), so the count '
    'can change with the draws.',
    'L285.5 / L461.1 / L647.7 (.141): computed on the published MoGe-2 run (Table 5 note: "this table the published one"); our own MoGe-2 run is not '
    'in the stored files read.',
]

NOTES = (
    'Protocol P: per-photo e of the published runs of [1] from results/dimed_errors/errors_44runs.npz (4,325 loader-cut photos, 44 runs; '
    'used as stored). E = mean over sets of (mean over places of (mean over photos in the place of |e|)). Places: NYUv2 int(photo number)//8 '
    '(157); DDAD int(frame number in val/<frame>/<camera>)//80 (50); DIODE stored scan (20); iBims-1 each photo (100); ETH3D stored scene (10); '
    'KITTI stored drive (28); HAMMER stored scene (7). Seven sets NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER; "without DIODE" = the other six, '
    'sets equal over six. Gain % = 100*(1 - E_model/E_ref); the constant = e + .0407 on every MoGe-2 photo. Intervals: seeds 101-110, B = 1000 per seed; '
    'each draw redraws P_s places with replacement within every set (multinomial counts), the same counts for every run and comparison of that seed; '
    'percentile 2.5/97.5 (numpy linear); lo/hi = mean over the 10 seeds, lo_sd/hi_sd = sd over seeds (ddof 1). Not exact intervals (pooled seven-set '
    'statistic). Harm rows (L16.6, L297.2, L353.1) return -gain and [-hi, -lo]. '
    'Own constants O: k(r,s) = argmin_k sum over the other sets t of (1/(n-1))(1/P_t) sum over places p (1/n_p) sum over photos |e_i + k|, i.e. '
    'minus the weighted median of e; one constant per model and held-out set, fitted once; MoGe-2 gets its own. '
    'Labels used in rows: P = this protocol; O = these own constants; R = run-name reading; S = 18-run reading (both in ambiguities). Derived counts use mean-over-seed interval ends. '
    'MoGe-2 E: .1412 (places), .1458 with photos equal within a set, .0920 true camera, .1343 without DIODE. '
    'The four left-out large runs: depth_pro, moge2_vitl_normal, moge3, moge3_vitg; the eight smaller: depthpro2_b, depthpro2_s, moge2_vitb, '
    'moge2_vits, unidepth_v2_vitb, unidepth_v2_vits, unik3d_vitb, unik3d_vits. Runtime about 45 s on CPU. '
    'Scripts: compute.py (numbers), assemble.py (rows), finalize.py (this file).'
)


def main(argc: int, *argv: str) -> int:
    it = json.load(open(os.path.join(HERE, 'items.json')))
    reps = [(' Protocol P (top-level notes).', ' P.'),
            (' Own constants O (notes): leave-one-set-out weighted median, held fixed in the draws.', ' O.'),
            ("Own-constant fitting is not stated (criterion; refit inside draws or not). Primary: minus the weighted median of e on the other sets (minimises the paper's weighted mean |e+k|), held fixed. Alternatives: refit in every draw; minus weighted mean of e.",
             'Own-constant fit unstated; primary O; alternatives: refit per draw, minus weighted mean of e.'),
            ('Run-name mapping R (notes).', 'R.'),
            ('The paper does not list the 18 runs; reading S (notes).', 'S.'),
            ('Counted from run names in errors_44runs.npz: runs other than moge2 that exist both without and with _withK (list S in notes); unknown-only runs metric3d_v2, metricanything_depthmap not counted.',
             'Count of runs, reading S.'),
            (' (places as in BASE)', '')]
    items = it['items']
    for x in items:
        for k in ('method', 'ambiguity'):
            for a, b in reps:
                x[k] = x[k].replace(a, b)
        if x.get('lo') is None:
            for k in ('n_seeds', 'B', 'exact_interval', 'lo_sd', 'hi_sd'):
                x.pop(k, None)
        if not x.get('note'):
            x.pop('note', None)
    out = {'group': 'G01_table5', 'task': 'G01_table5', 'items': items, 'files_read': FILES_READ,
           'ambiguities': AMBIGUITIES, 'notes': NOTES}
    with open(os.path.join(HERE, 'recomputed.json'), 'w') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(len(out['items']), 'items written')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
