import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
items = json.load(open(HERE + '/items.json'))
RA = 'research_autonomy/'
files_read = [
 RA + 'audits/A1_replication/D11_new/recompute/TASKS.json',
 RA + 'audits/A1_replication/D11_new/LIST_D11NEW.json (61 rows of this group)',
 RA + 'audits/A1_replication/D11_new/PAPER_d11b.md (lines 60-275, 465-525, 540-556, 606-690 partly, grep for Depth Pro 2, RELLIS)',
 RA + 'audits/A1_replication/LIST.md (lines 1-36: Tolerances, Blindness)',
 RA + 'results/dimed_errors/README.md',
 RA + 'results/dimed_errors/errors_44runs.npz',
 RA + 'experiments/R2/gate1_records/zedd.jsonl.gz, rellis.jsonl.gz, rellis_nocomp.jsonl.gz, fiord.jsonl.gz',
 RA + 'experiments/R2/PROTOCOL.md (lines 1-28; written before the run)',
 RA + 'experiments/R2/parity.json (structure check only; it holds per-model aggregates of the cut TUM-Ref photos, not used)',
 RA + 'results/x22/records.jsonl.gz, results/x22/log.txt, results/x22/.gitignore, results/x22/SHA256.txt (head)',
 RA + 'experiments/X20_ddad_second_truth/scene_drives.json, scene_list.json, ddad_val_scene_map.csv (head), pilot2/SPEC2.md (lines 1-12)',
 RA + 'experiments/LS2_truthfree_channel/RULES.md (written before the run)',
 'reasonedIdeas/other_directions_checks/place_units/RULES.md (grep and lines 24-33), r0_official.json (head)',
 '/private/tmp/claude-501/s/183973490038/scratchpad/pu1_private/nyu_room_ids.json (per-photo NYU room ids, raw labels)',
 RA + 'experiments/X28_hammer_ruler/RULES.md (grep; lines 225-300), RULES_STEP2.md (grep; lines 5-26)',
 RA + 'experiments/X28_hammer_ruler/step2/step2_2a.jsonl, step2_2b.jsonl (full); step2_2a_control.jsonl, step2_c4.jsonl, step2_c4_neighbour.jsonl (head only)',
 'iLab (read-only): /common/users/$USER/vo/results/tumref/{foundationgeo,metricanything_pointmap,moge2,unidepth_v2,unik3d}.jsonl (copied to ilab_raw/tumref_whole/), results/tumref_eval/moge2.jsonl (head), results/g2/eth3d/*.jsonl (scene count), directory listings',
 '~/.claude/.../memory/ilab-access.md (ilab usage)',
 'Directory listings only: research_autonomy/experiments/, X6_claim1, X16_benchmark_cutouts, X21, ML2, LS2, X22_table5_uncut, results/',
]
amb = [
 'RELLIS-3D: two record files (rellis.jsonl.gz, rellis_nocomp.jsonl.gz) differ on 193 of 200 photos; the paper names neither; rellis.jsonl.gz is primary everywhere, nocomp given as alternative where it matters (M179.5, M269.9, M485.w4).',
 'M179.5: the paper does not call the drives-redrawn interval exact; primary = bootstrap (10 x 1000), exact enumeration (5^5) as alternative.',
 'M227.3: "largest Depth Pro 2" read as run depthpro2_h; four-line average = mean of line means.',
 'M251.6/7: plain t prediction interval on raw c_place values is primary; a Fisher-z version (found only after comparing with the printed row) is listed as an alternative.',
 'M251.6/7, M251.w1: cut photos and Table 4 places assumed where the text does not say.',
 'M263.*: decomposition taken from LS2 RULES.md; ".09 to .10" read as the range over cut and whole feedings; "other groupings" read as PU1 NYUv2 units (rooms, index//16, //32, B*), with B* = 256 by my implementation of PU1 rule.',
 'M259.14/15: per-scene medians of X28 2a (all matches) and 2b (objects and empty-table frames pooled); alternatives given.',
 'M235.3/4: FIORD fraction from exact enumeration with degenerate draws counted as feasible; KITTI/iBims-1 by bootstrap.',
 'M267.w1: point read as the number of single-set removals that keep the true-camera mean shown (DIODE only).',
 'M485.w4: share = RELLIS change / net change of the three sets (1.50); share among worsening sets only = 1.0.',
 'M158.w3: photos equal within set (5.1 text); Table 4 places would give 7.',
]
notes = ('Blind recomputation from raw per-photo/per-pair stores. Bootstrap: 10 seeds (1..10) x B=1000, stratified by set, percentile (linear), same draws for every model of a comparison; exact enumeration (all n^n ordered draws via multisets) for HAMMER, ETH3D, FIORD in Table 4 statistics. '
         'Disclosures: while inspecting structure I saw the header "groups": 23 in scene_drives.json (M235.1 recomputed from per-scene times), the room count 215 in r0_official.json, and per-model MAE aggregates of cut TUM-Ref in parity.json (not used). '
         'The cluster login name appeared once in my own tool output (ilab status) before scrubbing; it is in no written file. Scripts: data.py, lib.py, linedata.py, lines_compute.py, gains.py, guess_share.py, hammer_check.py, assemble.py; outputs lines_out.json, gains_out.json, guess_share_out.json, hammer_out.json.')
out = {'group': 'N2_51_53_S1_S2', 'task': 'D11_new blind recomputation, sections 5.1-5.3, S1, S2', 'items': items, 'files_read': files_read, 'ambiguities': amb, 'notes': notes}
json.dump(out, open(HERE + '/recomputed.json', 'w'), indent=1, ensure_ascii=False)
print(len(items))
