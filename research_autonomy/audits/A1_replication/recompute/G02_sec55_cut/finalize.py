"""Write recomputed.json (compact) for G02_sec55_cut."""
import json, re, runpy
D = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/recompute/G02_sec55_cut'
ns = runpy.run_path(D + '/assemble.py')
items = json.load(open(D + '/items_assembled.json'))
BASE, AV = ns['BASE'], ns['AV']
lam = ns['lam_method']
out_items = []
for d in items['items']:
    m = d['method'].replace(BASE, '[BASE]').replace(AV, '[AVG5] ').replace(lam, '[LAMBDA] ')
    d['method'] = m
    if d.get('lo') is not None:
        d['exact_interval'] = False
    out_items.append(d)
notes = ('[BASE] = ' + BASE + ' || [AVG5] = ' + AV + ' || [LAMBDA] = ' + lam +
         ' || Checks: stored place labels give Table 4 place counts on all seven benchmarks (NYUv2 157, KITTI 28, ETH3D 10, iBims-1 100, DDAD 50, DIODE 20, HAMMER 7); DIODE 20 scans -> 6 scenes. '
         'ZEDD 46, RELLIS-3D 20, FIORD 4 places in R2/gate1_records also equal Table 4. '
         'Seeds: numpy default_rng([seed, set index, mode]) for seeds 1..10, B=1000 draws each; the same draws serve every model and every subset of sets. '
         'Interval ends are means over the 10 seeds; lo_sd/hi_sd are their sd over seeds. Counts use the mean-over-seeds lower/upper end; per-seed counts are in the method text where relevant. '
         'Scripts: engine.py, compute.py (raw_results.json), compute2.py (raw_results2.json), compute3.py (raw_results3.json), compute4.py (raw_results4.json), x15_width.py (x15_width.json), assemble.py, finalize.py in this folder.')
files_read = [
    'research_autonomy/audits/A1_replication/recompute/TASKS.json (key G02_sec55_cut)',
    'research_autonomy/audits/A1_replication/LIST.json (rows of G02_sec55_cut)',
    'research_autonomy/audits/A1_replication/LIST.md (lines 1-60: how made, kinds, Tolerances, Blindness, Positive control, Counts)',
    'research_autonomy/reports/PAPER_DRAFT.md (lines 1-130, 140-169, 208-304, 340-379, 440-499, 505-549, 576-649)',
    'research_autonomy/results/dimed_errors/README.md',
    'research_autonomy/results/dimed_errors/errors_44runs.npz',
    'research_autonomy/results/x22/records.jsonl.gz',
    'research_autonomy/results/x22/moge2_1.jsonl (first 600 bytes only, format check)',
    'research_autonomy/results/x22/.gitignore',
    'research_autonomy/experiments/X22_table5_uncut/SPEC.md (written before the run; feeding/score definitions)',
    'research_autonomy/experiments/R2/gate1_records/zedd.jsonl.gz, rellis.jsonl.gz, rellis_nocomp.jsonl.gz, fiord.jsonl.gz (per photo)',
    'research_autonomy/experiments/R2/PROTOCOL.md (grep for nocomp/compens only, no hit)',
    'research_autonomy/experiments/R4_final/PROTOCOL.md (grep lines on constant/fit only)',
    'research_autonomy/experiments/X4/K42/AMENDMENT_1.md (first 1500 bytes and lines with constant/fit: rule written before the score)',
    'research_autonomy/context/driver/X4_ideas.md (lines 236-250 and grep for K42)',
    'research_autonomy/experiments/X15_benchmark_check/RULES.md (head and grep on width/free/median/usable/side; rules fixed before the check)',
    'research_autonomy/experiments/X15_benchmark_check/lens_result.json (per-pair rows used; the file also holds an aggregate "judge" block of which only key names and types were printed, no values)',
    'research_autonomy/experiments/X15_benchmark_check/recount_lens.json (per-pair rows used; aggregate block "V": only key names and types printed, no values)',
]
out = {'group': 'G02_sec55_cut', 'task': 'G02_sec55_cut', 'items': out_items, 'files_read': files_read,
       'ambiguities': items['ambiguities'] + [
           'Constant fitted on other benchmarks (L291.w6, L374.w9, L522.w2): fit criterion and refit-per-draw not in the paper; primary weighted median (min weighted mean |e+k|), refit in every draw (K42 amendment).',
           'Width correction (L351.w1, L536.*): mapping of a share to e, common vs per-model share, sign, and draws per run not in the paper; primary e + lambda*ln(1336/1321) on DIODE, one common lambda in {0,...,1}, B=1000 per run, 10 runs.',
           'DIODE scenes (L520.*, L291.w4): photos equal within a scene (primary) vs scans equal (alternative).',
           'Average of five (L522.3/4, L522.w*, L536.*): mean of members\' per-photo signed e (only per-photo errors are published), photos equal within a set, S5 redraw units.',
           'Three later sets (L294.w*): MoGe-2 true-camera errors from our runs in R2/gate1_records (rellis.jsonl.gz, not rellis_nocomp).',
           'L351.7/8: measure and focal length behind "3 to 4%" not stated; min/max over mean(ratio)-1, mean ln ratio, 1-mean(1/ratio) at 1321x1321 and 1336x1321.',
           'L536.2/3/w1: the two ways of measuring the width are not named; read from X15 RULES.md A4 as free fit vs scale of the stored lens.'],
       'notes': notes}
json.dump(out, open(D + '/recomputed.json', 'w'), indent=1, ensure_ascii=False)
print(len(json.dumps(out)))
