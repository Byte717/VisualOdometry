import json, numpy as np
odds=json.load(open('odds_summary.json'))
loo=json.load(open('loo_avg5_truecam.json'))
s7=json.load(open('s7_fits.json'))
items=[]
def C(id,point,method,ambiguity='',note='',**kw):
    d=dict(id=id,status='computed',point=point,method=method,ambiguity=ambiguity,cannot_reason='',note=note); d.update(kw); items.append(d)
def X(id,reason,note=''):
    items.append(dict(id=id,status='cannot',point=None,method='',ambiguity='',cannot_reason=reason,note=note))
RD='experiments/X6_claim1/fault_hunt/readers.json'
m_sc3=f"{RD}: 9 drawings, two readers (one, two), verdict per drawing. Scenes = file-name prefix (1 Wanderland walk 1-9ZBp..., truck scenes 0044384a, 23160c4b, 30b0fa9f). Both readers call 7 drawings wrong, identical per drawing: all 3 walk photos, both photos of 0044384a and of 30b0fa9f; both photos of 23160c4b right. Scenes with any drawing called wrong by both readers = 3."
m_sc4=f"{RD}: distinct scenes among the 9 drawn photos = 4 (1 Wanderland walk + 3 MAN TruckScenes scenes); the same 4 are listed in experiments/X6_claim1/groups/truck_dropped.txt (3 truck scenes) and groups/wanderland_seen.txt (1 walk)."
C('L16.16',V['scenes_both_wrong'],m_sc3,note='Readers\' call, as the row says; not a measured state.')
C('L16.17',V['scenes'],m_sc4)
C('L20.w1',V['scenes'],m_sc4)
C('L42.w1',V['scenes'],m_sc4)
C('L133.1',V['groups166'],"Recomputed 60-minute groups from raw photo times (experiments/X6_claim1/groups/wanderland_times335.json, all 335 scenes): sort by first photo time, a gap of more than 3600 s after the latest last-photo so far starts a new group. Counted distinct groups among the 166 planned scenes of groups/wanderland_scored166.json: 104. The stored group60 labels give the same 104 and match the recomputed partition exactly (no recomputed group spans two stored labels).",
  ambiguity='The plan list is the 166-scene file (169 minus group g008 scene and two pose_scale scenes, PROTOCOL.md section 3); with the 169 scenes the count would be 106.')
C('L133.2',V['nonhighway'],"experiments/X6_claim1/groups/truck_scored.json: 327 picked places, of which 75 are not motorway (area != highway: rural 50, residential 13, city 10, other_area 1, parking 1), 75 distinct scenes, smallest distance between two of them 1000.5 m (rule: over 1 km), in 55 5x5-km UTM cells (PROTOCOL section 3 says 55).",
  ambiguity='A TruckScenes place = one picked non-motorway key frame scene over 1 km from the others (PROTOCOL.md section 3); the paper does not define it.')
X('L133.w1','The stored texts of the five model papers [10] to [14] are not in the checkout (searched research_autonomy/, DepthModelMax_Research/, research_autonomy/literature/, context/, scratch folders) nor in iLab home or /common/users/$USER (find for paper/lit/pdf folders and model-name files). Without the texts the text search cannot be repeated; no internet allowed.')
m0=("No stored run record contains a depth prediction for any Wanderland or MAN TruckScenes photo: file-name search of research_autonomy/results, research_autonomy/experiments, DepthModelMax_Research (local) and /common/users/$USER to depth 6 on iLab for wander/truck names found only scene lists, fetch plans, the laser-check files of X6_claim1 and, on iLab, folders named rehearse/reh_* under vo/code/x6_build (not opened: code folder, out of bounds under the blindness rules). Count of models run = 0.")
C('L137.w1',V['models_run'],m0,ambiguity='Zero is established from absence of run records, not from a positive record.',note='Weak evidence by nature; the rehearsal folders under iLab vo/code/x6_build were not opened.')
C('L182.1',V['scenes_both_wrong'],m_sc3)
C('L182.2',V['scenes'],m_sc4)
C('L182.w1',V['models_run'],m0,ambiguity='Zero from absence of run records.',note='As L137.w1.')
C('L505.1',V['eth3d'],"Count of photo entries in the MoGe benchmark's ETH3D index on iLab (/common/users/$USER/vo/data/moge_eval/ETH3D/.index.txt: 454 non-empty lines, 13 scene folders; counted without listing names or opening any photo). Cross-check: results/dimed_errors/errors_44runs.npz holds 373 ETH3D rows with the three locked scenes left out, so 454 - 373 = 81 locked photos, as the paper says.",
  ambiguity='The published per-photo results themselves (DIMED files on Hugging Face) are not on this Mac; the count is of the benchmark photos they cover.')
X('L505.w1','Which baseline check averaged published results over all 454 ETH3D photos, and with which models, is named only in the decision log and the locked-partition disclosure (DECISIONS.md is out of bounds; no raw run record of that check was identified). The stored per-photo file has the locked rows removed, so it cannot show the check either.')
X('L505.w2','The older work that scored photos of the locked ETH3D scenes is not identified in any raw record I may open; counting its locked-scene rows would need the locked scene names and that older record, and would touch locked material.')
X('L505.w3','Number of occasions on which averages were seen is a process fact (decision log, disclosure note); no raw per-unit record exists for it.')
C('L505.w4',1+2,"Arithmetic from the paper's own counts in the same paragraph: one check averaged over all 454 photos + averages seen 'twice' = 3 breaches.",
  ambiguity='Kind C, not A; the two components (L505.w3 and the one check) are not verifiable from raw files, so this only checks internal consistency.')
X('L506.w1','Needs the start times of the three runs and the time the winning setting was chosen; the latter is in the decision log / final report, both out of bounds, and no raw run log with these times was identified.')
C('L508.w1',V['drawings'],f"{RD}: 9 drawings per reader (3 walk photos + 2 front photos x 3 truck scenes).")
C('L508.w2',V['scenes'],m_sc4)
C('L508.w4',V['both_wrong'],f"{RD}: drawings called 'wrong' by both readers = 7 (each reader alone also 7; the readers agree on all 9).",note="Readers' calls.")
X('L508.w5',"Number of faults found in the project's program is a qualitative finding of the fault hunt; its records (fault_hunt/*_judge.md, *_docs.md, *_eyes.md) are write-ups with results and out of bounds; no raw per-unit record counts faults.")
C('L508.w6',V['dropped'],"experiments/X6_claim1/groups/truck_dropped.txt lists 3 truck scenes (0044384a parking, 30b0fa9f residential, 23160c4b city); none of them is in groups/truck_scored.json, whose 75 non-motorway places are the plan's 75 (= 78 - 3, PROTOCOL section 3).")
C('L508.w7',V['left_list'],"groups/wanderland_times335.json marks 169 scenes as planned (use 'scored' 168 + 'not scored (D49)' 1); groups/wanderland_scored166.json keeps 166. The 3 that left: 1YBzB_4d... (group g008, D49) and two scenes still marked 'scored' in times335 but absent from the 166 (1JA9RtEv..., g022; 1a3lCGhJ..., g081; per PROTOCOL section 3 the two tagged pose_scale).",
  ambiguity='The pose_scale tags themselves are not in the raw files I read; the identity of the two scenes rests on the set difference.')
X('L508.w8','A withdrawn choice of laser-check scenes is a decision-log fact. The groups folder holds superseded lists (ruler_places_before_D85.csv, wanderland_ruler40.json) but whether either was a withdrawn choice, and whether there were others, is not stated in any raw record I may open.')
# odds
def g(R,t,k): return odds[R][t][k]
P=lambda R,t: odds[R][t]['hold_mean']; Q=lambda R,t: odds[R][t]['ref_mean']
desc={'R1':'kind-matched pooled redraw (PRIMARY)','R2':'each old set alone, kind-matched, 104/75 places','R3':'each old set alone, kind-matched, own number of places','R4':'pooled, no kind split','R5':'each old set alone, no kind split (added after R1-R4 were computed)'}
def alts(f):
    out=[]
    for R in ('R2','R3','R4','R5'):
        try: v=f(R)
        except ZeroDivisionError: v=None
        out.append(dict(label=f"{R}: {desc[R]}",point=(None if v is None or not np.isfinite(v) else round(float(v),4))))
    return out
oddsm=("Simulation on experiments/X6_claim1/odds_exposed_errors.json.gz (per-photo e of 5 models, 10 exposed sets, stored place labels; place counts equal Table 4: NYUv2 157, KITTI 28, ETH3D 10, iBims-1 100, DDAD 50, DIODE 20, HAMMER 7, ZEDD 46, RELLIS-3D 20, FIORD 4). "
 "Place value per model = mean of its photos' e; line = mean of its two models (MoGe: moge2, metricanything_pointmap; Uni: unidepth_v2, unik3d). "
 "PRIMARY reading R1: on-foot sets (NYUv2, ETH3D, iBims-1, DIODE, HAMMER, ZEDD, FIORD; 'FIORD on foot' per the paper's comment) stand in for Wanderland, vehicle sets (KITTI, DDAD, RELLIS-3D) for TruckScenes; each trial draws 104 places from the pooled on-foot places and 75 from the pooled vehicle places (no place lost) and applies the plan's rule (PROTOCOL 6-7, paper 4.1) with 2000 redraws of places per mock set, percentile 95% bounds: M1 lower bound of (sqrt(c_place) - tau/sigma_p)^2 (0 if negative), M2 lower bound of Spearman rank correlation, M3 lower bounds of c - tau^2/sigma^2, c(a+tau,b+tau), c(a-tau,b-tau), all >= .15 => pass; upper bound of c_place or c (uncorrected) < .25 => refuted (refuted beats pass). tau_total = tau_place = bound. 10 seeds x 300 trials, same mock sets for both bounds. Scripts: odds_sim.py, odds_sim_r5.py, odds_aggregate.py; summary odds_summary.json.")
oddsamb=("The paper does not say which old sets stand in for which new set, how many places are drawn, how many trials, how the bound enters (here tau_total = tau_place = bound), or how trucks' map cells are mimicked (here places are redrawn). Reading chosen before running: kind split by how the set was filmed (on foot vs from a vehicle) with pooled places; alternatives R2-R4 fixed at the same time, R5 added afterwards. Wanderland levelling by photo size has no counterpart in old sets and is not applied. Under R1 the pooled vehicle places have c = -.09 overall, so TruckScenes stand-ins are refuted in almost every trial.")
sdnote=lambda R,t,k: f"sd over 10 seeds {odds[R][t][k+'_sd']:.4f}; trials/seed {odds[R][t]['trials_per_seed']}"
C('L509.6',round(P('R1','0.02'),4),oddsm,oddsamb,note='P(hold on both), bound .020. '+sdnote('R1','0.02','hold'),alternatives=alts(lambda R:P(R,'0.02')),n_seeds=10,B=2000)
C('L509.7',round(Q('R1','0.02'),4),oddsm,oddsamb,note='P(refuted on at least one), bound .020. '+sdnote('R1','0.02','ref'),alternatives=alts(lambda R:Q(R,'0.02')),n_seeds=10,B=2000)
C('L509.9',round(P('R1','0.025'),4),oddsm,oddsamb,note='P(hold on both), bound .025. '+sdnote('R1','0.025','hold'),alternatives=alts(lambda R:P(R,'0.025')),n_seeds=10,B=2000)
C('L509.10',round(Q('R1','0.025'),4),oddsm,oddsamb,note='P(refuted on at least one), bound .025. '+sdnote('R1','0.025','ref'),alternatives=alts(lambda R:Q(R,'0.025')),n_seeds=10,B=2000)
conv="Part of the odds expression computed with the other printed part held fixed: "
p1=P('R1','0.02'); q1=Q('R1','0.02')
C('L509.1',round(8*p1,4),conv+"numerator of 'N in 8' = 8 * P(hold, .020) under R1. "+oddsm,oddsamb,alternatives=alts(lambda R:8*P(R,'0.02')),n_seeds=10,B=2000)
items.append(dict(id='L509.2',status='computed',point=(round(1/p1,4) if p1>0 else None),
  method=conv+"denominator of '1 in N' = 1 / P(hold, .020) under R1. "+oddsm,ambiguity=oddsamb,cannot_reason='',
  note=('Under the primary reading P(hold) = 0 in all 3,000 trials, so N = 1/P is unbounded (N > 3000); point left null for that reason, not because it could not be computed.' if p1==0 else ''),
  alternatives=alts(lambda R:1/P(R,'0.02')),n_seeds=10,B=2000))
C('L509.3',round(3*q1,4),conv+"numerator of 'N in 3' = 3 * P(refuted, .020) under R1. "+oddsm,oddsamb,alternatives=alts(lambda R:3*Q(R,'0.02')),n_seeds=10,B=2000)
C('L509.4',round(2/q1,4),conv+"denominator of '2 in N' = 2 / P(refuted, .020) under R1. "+oddsm,oddsamb,alternatives=alts(lambda R:2/Q(R,'0.02')),n_seeds=10,B=2000)
C('L510.w1',V['causes'],"reports/PAPER_ENDINGS.md (the endings written before the run), section 2, slot WHY of ending E: its closed list has 9 causes (ruler bound above .025; bound not readable; ruler checked at under 20 units; good at no distance; trucks good only beyond 40 m; distances left hold under half of the depths; too many ruler scenes missing; too few units after the depth checks; files missing for scored units). Section 9 of the same file also says 'the nine causes above'.",
  ambiguity='PROTOCOL.md section 8 lists the same reasons in 7 phrases (two of them joined by \"or\").')
X('L510.w2','Number of reviews that advised the post-halt text is a process fact (decision log / draft_check notes); no raw per-unit record counts it.')
X('L511.w1','Number of fresh agents who checked the cut findings is a process fact recorded in the decision log (D144), out of bounds; no raw record identified.')
r=loo['results']
C('L512.w1',loo['count'],"results/dimed_errors/errors_44runs.npz, true-camera runs moge2_withK, foundationgeo_withK, depthpro2_withK (Depth Pro 2 L; '_h' is the largest, H+), unidepth_v2_withK, unik3d_withK. Plain average = mean of the five per-photo e. Size error = mean |e| over photos within a set, sets equal; gain = 100(1 - M_avg/M_MoGe-2). 95% percentile intervals by redrawing places within each set (NYUv2, DDAD, iBims-1 photos as own places; KITTI drives 28, ETH3D scenes 10, DIODE scans 20, HAMMER scenes 7), same draws for both models, 10 seeds x B=1000. All seven: "+f"{r['all']['point']:.2f} [{r['all']['lo']:.2f}, {r['all']['hi']:.2f}]. Leave-one-out lower ends (mean over seeds): "+', '.join(f"{k[8:]} {v['lo']:.2f} (sd {v['lo_sd']:.2f})" for k,v in r.items() if k!='all')+". Benchmarks other than DIODE whose omission puts the lower end at or below 0: "+', '.join(loo['lost_other_than_DIODE'])+'.',
  ambiguity="'Lose its interval above 0' read as lower end <= 0. Counting per seed instead of on seed-mean ends gives "+str(loo['per_seed_counts'])+" (NYUv2 left out is borderline: lower end "+f"{r['without NYUv2']['lo']:.2f}, sd {r['without NYUv2']['lo_sd']:.2f}).",
  n_seeds=10,B=1000)
X('L512.w2','How often the count for the missing 1% of DIODE\'s width was corrected is a process fact (decision log D139 / X15 notes); no raw per-unit record.')
C('L512.w3',s7['count'],"Recount from raw answers experiments/X14_old_truth/answers/a1-a5.csv (reader 1) and b1-b5.csv (reader 2) and the key result/key.json, with the rule of paper S7 / X14 SPEC section 5-6: proof (each reader <= 2 of the 8 exact made-up pictures wrong, and finds >= 2 of the set's 4 planted faults: called wrong, side within 45 degrees); fits = proof, no unplanted photo wrong by both, >= 60% right by one and right or cannot-say by the other, >= 5 of 8 planted readings found, >= 3 of 4 at size 1, and the common up-down move of result/shift.json below half of size 1 (size 1 px from Table S4's parameter column; not applied to RELLIS-3D). Fits: "+', '.join(s7['fits'])+'.',
  ambiguity="Direction code of the key (90/270) read with image axes (90 = down on screen): under it the readers' sides agree with 63 of 84 planted readings, under the other axis with 0 of 84. Slipped answers (S7) counted as stored; the paper says treating them as 'cannot say' changes no outcome.")
C('L513.1',V['seconds'],"git history of research_autonomy/experiments/R2/PROTOCOL.md (protocol of the Table 1 test): commit 1955010 at 2026-12-22 23:45:56 -0500 adds the line 'Reading an ambiguous case: ...' (rule for unclear cases); commit ee973a9 at 23:46:09 replaces it with the directive's decision rule ('restore the directive's Gate 1 decision rule'). Author and committer times agree. 23:46:09 - 23:45:56 = 13 s.")
ark="iLab /common/users/$USER/vo/results/g2/ark_sparse_unusable/sfm/info.json (raw output of the structure-from-motion step on the first ARKitScenes photos, one row per visit): 20 visits, sum of 'frames' = 391, sum of 'registered' = 30 (registered = placed)."
ark_why=('Only source is iLab results/g2/ark_sparse_unusable/sfm/info.json, which is not in the checkout and has no local copy; '
         'the twin uses no network and reads no stored A1 output.')
m_ark=('Bundle copy of iLab results/g2/ark_sparse_unusable/sfm/info.json (raw structure-from-motion output, one row per visit): '
       'sum of registered (placed) frames and sum of frames over the %d visits.' % V['ark_visits'])
C('L513.2',V['ark_registered'],m_ark)
C('L513.3',V['ark_frames'],m_ark)
ids=json.load(open(TASKS))['G13_test_not_run__b']
by={x['id']:x for x in items}
assert set(by)==set(ids), (set(ids)-set(by), set(by)-set(ids))
items=[by[i] for i in ids]
print(len(items), sum(x['status']=='computed' for x in items),'computed')
json.dump(items,open('items.json','w'),indent=1)
