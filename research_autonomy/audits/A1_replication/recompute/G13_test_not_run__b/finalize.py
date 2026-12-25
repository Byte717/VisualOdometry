import json
H='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/recompute/G13_test_not_run__b/'
items=json.load(open(H+'items.json'))
files_read=[
 'audits/A1_replication/recompute/TASKS.json (my key only)',
 'audits/A1_replication/LIST.json (my 41 rows)',
 'audits/A1_replication/LIST.md (sections Tolerances, Blindness)',
 'reports/PAPER_DRAFT.md (lines 1-175, 175-258, 269-290 part, 381-448 reference list grep, 459-466, 495-530, 542-575)',
 'experiments/X6_claim1/PROTOCOL.md (header and sections 1-9)',
 'experiments/X6_claim1/fault_hunt/readers.json',
 'experiments/X6_claim1/odds_exposed_errors.json.gz',
 'experiments/X6_claim1/groups/truck_dropped.txt',
 'experiments/X6_claim1/groups/wanderland_seen.txt',
 'experiments/X6_claim1/groups/wanderland_times335.json',
 'experiments/X6_claim1/groups/wanderland_scored166.json',
 'experiments/X6_claim1/groups/wanderland_groups60.json',
 'experiments/X6_claim1/groups/wanderland_sizes335.csv',
 'experiments/X6_claim1/groups/truck_scored.json',
 'experiments/X6_claim1/groups/{wanderland_photo_sizes.csv, ruler_places.csv, ruler_places_before_D85.csv, truck_ruler_places_check.csv, xperience2_groups.csv, wanderland_ruler50.json, wanderland_ruler40.json, truck_ruler_scenes.json} (first lines only)',
 'experiments/R2/PROTOCOL.md (lines 1-40)',
 'results/dimed_errors/README.md',
 'results/dimed_errors/errors_44runs.npz',
 'reports/PAPER_ENDINGS.md (lines 1-10, section 2 slot WHY, section 9)',
 'experiments/X14_old_truth/SPEC.md (headings, sections 2-7)',
 'experiments/X14_old_truth/READER.txt (first 60 lines)',
 'experiments/X14_old_truth/answers/a1-a5.csv, b1-b5.csv',
 'experiments/X14_old_truth/result/key.json',
 'experiments/X14_old_truth/result/shift.json',
 'experiments/X14_old_truth/size.json (first 1500 characters)',
 'git log / git show (PROTOCOL.md hunks and stats) of commits 1955010, ee973a9, c570674 for experiments/R2/PROTOCOL.md',
 'iLab /common/users/$USER/vo/data/moge_eval/ETH3D/.index.txt (line counts only) and its folder count',
 'iLab /common/users/$USER/vo/results/g2/ark_sparse_unusable/sfm/info.json and member counts of its *.npz',
 'iLab directory listings: ~, /common/users/$USER, vo/slurm (names), vo/results/g2, find for wander/truck/eth3d names',
 'grep (no hits) in context/dataset_batch1.json and context/DATASET_SESSION_BRIEF.md for ZEDD; file-name searches for stored paper texts',
 '/Users/<owner>/.claude/projects/.../memory/ilab-access.md (how to use ilab; not project data)']
ambiguities=[
 'Odds of S4 (L509.*): the paper does not say which old sets stand in for which new set, how many places are drawn, how many trials, how the ruler bound enters, or how truck map cells are mimicked. Primary reading R1 (fixed before running): on-foot sets (FIORD included, per the comment) pooled for Wanderland, vehicle sets (KITTI, DDAD, RELLIS-3D) pooled for TruckScenes, 104/75 places, tau_total = tau_place = bound, plan rule with 2000 redraws. R1 gives P(hold both) = 0 and P(refuted >= 1) = .991 at both bounds. Alternatives: R2 (each set alone, kind-matched, 104/75) 0 and .703; R3 (own size) 0 and .700; R4 (all pooled) .363/.307 and .001; R5 (each set alone, no kind split; added after R1-R4) .119/.088 and .461. No reading tried reproduces both .13 and .68.',
 'L509.1-.4: odds parts computed holding the other printed part fixed (8P, 1/P, 3Q, 2/Q). Under R1, 1/P is unbounded (P = 0 in 3000 trials), so L509.2 has a null point.',
 'L512.w1: count on seed-mean lower ends is 3 (ETH3D, iBims-1, DDAD); single seeds give 2 to 4 because leaving out NYUv2 puts the lower end at .21 (sd .51 over seeds), and ETH3D at -.98 (sd .61).',
 'L512.w3: key direction code read with image axes (90 = down on screen); the other axis matches 0 of 84 planted readings.',
 'L133.1: 104 is the count over the 166-scene list; over the 169 scenes before the three removals it would be 106.',
 'L137.w1 / L182.w1: zero rests on the absence of any stored prediction record for the two sets; iLab rehearsal folders under vo/code/x6_build were not opened (code, out of bounds).',
 'L505.w4: only the paper-internal sum 1 + 2 = 3; the components are not verifiable from raw files.']
notes=('31 rows computed, 10 cannot. Counts of the trial (scenes, photos, readers\' calls) come from fault_hunt/readers.json; plan counts from groups/*.json; ETH3D and ARKitScenes counts from raw files on iLab (read-only); the 13 s from git commit times; L512.w3 from the raw S7 answers and key; L512.w1 from the stored per-photo published errors. '
 'The odds rows are computed under a stated primary reading that the paper does not pin down; under it the printed odds are not reproduced (0 and .991 against .13 and .68). Place labels of the odds file give the place counts of Table 4 on all ten sets. Process counts (breaches, reviews, agents, corrections, faults found, withdrawn choices, runs started early) have no raw per-unit record and are marked cannot.')
out=dict(group='G13_test_not_run', task='G13_test_not_run__b', items=items, files_read=files_read, ambiguities=ambiguities, notes=notes)
json.dump(out,open(H+'recomputed.json','w'),indent=1)
print('written', len(items))
