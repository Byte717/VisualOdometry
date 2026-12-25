"""Shorten repeated method text, add files_read / ambiguities / notes, write recomputed.json."""
import json, re, sys
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/D11_new/recompute/N6_S9_text')
OUT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/D11_new/recompute/N6_S9_text/'
import assemble as A  # noqa: E402  (rebuilds items_draft.json)
d = json.load(open(OUT + 'items_draft.json'))
SHORT = {
    A.DRAWS_M: '[Draws: NOTES.md s3: base = rules-file scheme seed 20261223, 10,000 draws; further = seeds 1000..1019.]',
    A.ITV_M: '[Intervals: NOTES.md s2: point at data; ends = mean over 10 independent seeds x B=1000, sd over seeds; places as Table 4; gain 100(1-M_A/M_B).]',
    A.OWN_M: ' [Own constant: weighted lower median of -e over the other sets of the count, refitted in every draw.]',
    A.WHOLE_M: ' [Whole: x22 frame W; DIODE published.]',
    A.CUT_M: ' [Cut: errors_44runs.npz.]',
}
SHORT[A.ITV_M.replace('95% (or 90%)', '90% (5th-95th percentile)')] = SHORT[A.ITV_M].replace('Intervals:', 'Intervals (90%, 5th-95th pct):')
for it in d['items']:
    m = it['method']
    for k, v in SHORT.items():
        m = m.replace(k, v)
    it['method'] = m
R = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/'
d['files_read'] = [
    R + 'audits/A1_replication/D11_new/recompute/TASKS.json',
    R + 'audits/A1_replication/D11_new/LIST_D11NEW.json (my 65 rows only)',
    R + 'audits/A1_replication/D11_new/PAPER_d11b.md (lines 1-2 header, 60-125, 235-250, 271-323, 510-556, 606-735)',
    R + 'audits/A1_replication/LIST.md (headings; Kinds, Tolerances, Blindness, Positive control: lines 10-35)',
    R + 'results/dimed_errors/README.md',
    R + 'results/dimed_errors/errors_44runs.npz (raw per-photo errors)',
    R + 'results/x22/records.jsonl.gz (raw per-photo errors, whole photos)',
    R + 'results/x22/log.txt (first 1,500 bytes: run headers)',
    R + 'results/x22/SHA256.txt (first 3 lines)',
    R + 'experiments/X29_verdict_ledger/RULES.md (pre-run rules; sections 3-7 read for the draw scheme, rows, own constant; it also cites draft-10 printed values)',
    R + 'experiments/X29b_sets_as_unit/RULES.md (pre-run rules, lines 1-30: over-sets statistic; read after my first comparison of over-sets values)',
    R + 'experiments/X29d_equivalence/RULES.md (pre-run rules, lines 1-30: list of checked cells, 90% test)',
    R + 'experiments/ (directory names of X29, X29b-e only, ls)',
]
d['ambiguities'] = [
    'Line numbers: the task names S5 "Intervals" at line 518; in PAPER_d11b.md it is line 542 (S5 starts at 540). Table S8 rows 1-13 are lines 704-718 as the list says.',
    'Places: stored npz labels make every NYUv2 and DDAD photo its own place; I used the paper\'s blocks (NYUv2 photo number // 8, DDAD clip number // 80). Counts then equal Table 4 (157, 28, 10, 100, 50, 20, 7) and the partition equals the place field of results/x22/records.jsonl.gz on all six re-run sets.',
] + d['ambiguities'] + [
    'Words and counts (Changes without, Draws, claim counts, 36/32) come from ONE realisation of draws (rules-file scheme, my own label order); my draws are not byte-identical to X22\'s, so edge cells can fall the other way: row 7 without KITTI (Depth Pro 2 largest lower end -.03 at my base, ahead in 19/20 further seeds), row 14 without KITTI, row 20 without HAMMER and without iBims-1, row 9, row 12/15 (UniK3D-L whole), UniK3D ViT-B over MoGe-2. Alternatives give seed-majority values.',
    '"Depth Pro 2 (largest)" = run depthpro2_h, "Depth Pro 2 L" = depthpro2 (suffix-free name = L, as for moge2, unik3d, unidepth_v2); the paper does not give run names.',
    'Own constants on whole photos (M705.3, M713.3) fitted on whole-photo errors of the other sets (DIODE published); not stated in the paper.',
    'M709.1: "18 published runs" read as the runs present both without and with the true camera, MoGe-2 excluded.',
]
d['notes'] = ('All 65 rows computed from raw per-photo errors (errors_44runs.npz, x22 records.jsonl.gz). Place counts match '
              'Table 4 after building the NYUv2/DDAD blocks. No exact intervals in this group (all comparisons pool seven '
              'or six sets). Over-sets values: primary arithmetic mean of per-set % gains; the log-ratio alternative is '
              'given for each. Scripts and raw outputs: s9lib.py, run_all.py (parts A, B), part_c.py, part_d.py, '
              'oversets_alt.py, assemble.py, finalize.py, part*.json in this folder.')
json.dump(d, open(OUT + 'recomputed.json', 'w'), indent=1, ensure_ascii=False)
print(len(json.dumps(d)), 'bytes', len(d['items']), 'items')
