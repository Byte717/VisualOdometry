"""Assemble recomputed.json for A1 group G13_test_not_run__a from counts.json (made by compute.py)."""
import json
import os

OUT = None  # set by run.py
TASKS = None  # set by run.py

RJ = 'experiments/X6_claim1/fault_hunt/readers.json'

WALK_FIT = (
    "Needs the walk's photos, laser cloud, camera poses and lens model: not in the checkout, iLab not logged in. "
    "walk_eyes_pairs.csv has pixels and scene-frame laser points only (no pose, no lens); paper states no fit method.")
WALK_DEPTH = "Needs published and shift-corrected depth maps of the photos. " + WALK_FIT
TRUCK_FIT = (
    "Needs TruckScenes calibration, ego poses, photos and sweeps of the 3 scenes: not in the checkout, iLab not "
    "logged in. trucks_eyes_pairs.csv has no calibration or projected laser pixel; paper states no fit method.")
TRUCK_DEPTH = "Needs depth maps as published and as moved by the fault, and a 10%-scatter model. " + TRUCK_FIT
TRUCK_DELAY = "Needs a time fit of photo vs laser and truck motion per front camera. " + TRUCK_FIT
SIM = (
    "Paper and S4 give no design of the made-up trials; stored only as code (judge_checks/chance.py, g2.py) and "
    "result write-ups (JUDGE.md, output.txt), all forbidden; no per-draw data (sizes.npy absent; inputs on iLab/scratch).")


def comp(i, point, method, ambiguity='', alternatives=None, note=''):
    d = {'id': i, 'status': 'computed', 'point': point, 'lo': None, 'hi': None, 'method': method,
         'ambiguity': ambiguity, 'cannot_reason': '', 'B': None, 'n_seeds': None, 'exact_interval': False}
    if alternatives:
        d['alternatives'] = alternatives
    if note:
        d['note'] = note
    return d


def cant(i, reason, ambiguity='', note=''):
    d = {'id': i, 'status': 'cannot', 'point': None, 'lo': None, 'hi': None, 'method': '',
         'ambiguity': ambiguity, 'cannot_reason': reason, 'B': None, 'n_seeds': None, 'exact_interval': False}
    if note:
        d['note'] = note
    return d


def main(argc: int, *argv: str) -> int:
    c = json.load(open(os.path.join(OUT, 'counts.json')))
    ids = json.load(open(TASKS))['G13_test_not_run__a']
    it = {}

    # ---- line 185: readers' records
    it['L185.1'] = comp('L185.1', c['n_both_wrong'],
                        f"{RJ}: drawings with verdict 'wrong' from both readers ('one', 'two'): 3 walk + 4 truck = 7.")
    it['L185.2'] = comp('L185.2', c['n_drawings'], f"{RJ}: number of drawings judged (same 9 files for both readers).",
                        note='dup_of L185.w2; computed directly.')
    it['L185.3'] = comp(
        'L185.3', c['close_call_tolerance_px'],
        f"{RJ}, reader one 'general': 'If up to 4 px ... 0044384a LEFT would be right; if up to 6 px is acceptable, "
        "30b0fa9f LEFT would be right too'. Smallest tolerance at which both close calls flip to right = max(4, 6) = 6 px "
        "(reader one's per-drawing largest misfits on still things: 4-5 px and about 6 px). The paper cites reader one.",
        ambiguity="The paper cites reader one's text. Reader two's own pixel numbers for the same two drawings are larger "
                  "(30b0 LEFT about 7 px on a still post; 0044 LEFT 3-4 px on clear edges, 7-8 px on leaves).",
        alternatives=[{'label': "reader two's largest misfit on still things over the two close calls (max of 4 and 7 px)",
                       'point': 7}])
    it['L185.4'] = comp('L185.4', int(c['truck_size_stated'][0][0]),
                        f"{RJ}, both readers' 'general': drawings are 'truck 816 x 612, walk 1520 x 1140'; both close calls "
                        "are truck drawings, so the width is 816 px.",
                        ambiguity="Width as stated by the readers; the PNG drawings and the native photos are not on this "
                                  "Mac, so the pixel size was not checked on the files themselves.")
    it['L185.w1'] = comp('L185.w1', c['n_scenes'],
                         f"{RJ}: distinct scenes in the 9 file names: 1 walk (1-9ZBp...) + 3 truck scenes = 4; same as "
                         "groups/wanderland_seen.txt (1) + groups/truck_dropped.txt (3).")
    it['L185.w2'] = comp('L185.w2', c['n_drawings'], f"{RJ}: 3 walk photos + 3 truck scenes x 2 front cameras = 9 drawings.")
    it['L185.w3'] = comp('L185.w3', c['n_walk_photos'], f"{RJ}: walk drawings, all of scene 1-9ZBp... = 3.")
    it['L185.w4'] = comp('L185.w4', max(len(v) for v in c['truck_photos_per_scene'].values()), f"{RJ}: each truck scene has CAMERA_LEFT_FRONT and CAMERA_RIGHT_FRONT = 2.")
    it['L185.w5'] = comp('L185.w5', len(c['truck_scenes']), f"{RJ}: distinct truck scenes = 3 (0044384a, 23160c4b, 30b0fa9f).")
    it['L185.w7'] = comp('L185.w7', c['n_agree'], f"{RJ}: drawings on which both readers gave the same verdict = 9 of 9.")
    it['L185.w8'] = comp('L185.w8', c['n_walk_both_wrong'], f"{RJ}: walk drawings called wrong by both = 3.")
    it['L185.w9'] = comp('L185.w9', c['n_truck_both_wrong'], f"{RJ}: truck drawings called wrong by both = 4 (0044384a and 30b0fa9f, both cameras).")
    it['L185.w10'] = comp('L185.w10', len(c['truck_scenes_both_wrong']), f"{RJ}: truck scenes with drawings called wrong by both = 2.")
    it['L185.w11'] = comp('L185.w11', c['n_close_calls'],
                          f"{RJ}, reader one 'general': drawings that would be called right with up to 6 px accepted: "
                          "0044384a LEFT (at 4 px) and 30b0fa9f LEFT (at 6 px) = 2. Reader two names the same two as "
                          "'closest call' and 'small but patterned'.")
    it['L185.w12'] = comp('L185.w12', sum(not h for h in c['reader_general_agent_hints'].values()),
                          f"{RJ}: the only per-answer record of the drawing check holds two readers, both agents (reader one: "
                          "'The text I was started with...'; reader two: work in /private/tmp/claude-501/.../scratchpad). "
                          "Human readers in the record = 0.",
                          ambiguity="An absence claim ('as far as our records show'). I checked the readers' record only, "
                                    "not every project record; no other reader record exists in fault_hunt/.")
    # ---- line 187
    it['L187.1'] = cant('L187.1', TRUCK_DEPTH, note='dup_of L194.8 (largest per-scene effect, laser 4.4 cm too low).')
    it['L187.2'] = comp('L187.2', c['n_both_wrong'], f"{RJ}: as L185.1.", note='dup_of L185.1')
    it['L187.3'] = comp('L187.3', c['n_drawings'], f"{RJ}: as L185.w2.", note='dup_of L185.w2')
    it['L187.4'] = cant('L187.4', TRUCK_DEPTH, note='dup_of L195.12 (bound on the delay effect).')
    it['L187.w1'] = comp('L187.w1', c['n_both_right'], f"{RJ}: drawings called right by both readers = 2, both of scene 23160c4b (the third truck scene).")
    # ---- line 189 arithmetic
    it['L189.2'] = comp('L189.2', round(c['ln_of_2pct'], 4),
                        "Arithmetic: the ln-unit value of a 2% factor is ln(1.02) = .0198, i.e. .02 to the printed precision.",
                        ambiguity="Row is the input of the claim '.02 is about 2%'; I return ln(1.02).")
    it['L189.3'] = comp('L189.3', round(c['pct_of_ln_02'], 3),
                        "Arithmetic: 100 * (exp(.02) - 1) = 2.020%.")
    # ---- line 193 Wanderland row of Table 2
    it['L193.1'] = comp('L193.1', len(c['walk_scenes']),
                        f"{RJ} and groups/wanderland_seen.txt: one walk scene (1-9ZBpkKoZwtjTHtv76NwaWM8uQwhi3RD).")
    for k in ('L193.2', 'L193.3', 'L193.4'):
        it[k] = cant(k, WALK_FIT)
    for k in ('L193.5', 'L193.6', 'L193.7', 'L193.8', 'L193.9', 'L193.10', 'L193.11', 'L193.12'):
        it[k] = cant(k, WALK_DEPTH)
    # ---- line 194 truck height row
    it['L194.1'] = comp('L194.1', len(c['truck_scenes']),
                        f"{RJ} and groups/truck_dropped.txt: three truck trial scenes.")
    for k in ('L194.2', 'L194.3', 'L194.4', 'L194.5', 'L194.6', 'L194.9', 'L194.15'):
        it[k] = cant(k, TRUCK_FIT)
    for k in ('L194.7', 'L194.8', 'L194.10', 'L194.11', 'L194.13', 'L194.14'):
        it[k] = cant(k, TRUCK_DEPTH)
    it['L194.9']['ambiguity'] = '4.4 cm is the assumed offset of the depth effect; the paper does not say how it was chosen.'
    it['L194.15']['note'] = 'dup_of L194.6'
    it['L194.w1'] = cant('L194.w1', 'Judgement from per-scene fits. ' + TRUCK_FIT)
    it['L194.w2'] = cant('L194.w2', 'Judgement from height vs tilt fits. ' + TRUCK_FIT)
    # ---- line 195 truck delay row
    it['L195.1'] = comp('L195.1', len(c['truck_scenes']), f"{RJ} and groups/truck_dropped.txt: the same three truck scenes.",
                        note='dup_of L194.1')
    for k in ('L195.2', 'L195.3', 'L195.4', 'L195.5', 'L195.6', 'L195.7', 'L195.8', 'L195.9', 'L195.10', 'L195.11'):
        it[k] = cant(k, TRUCK_DELAY)
    it['L195.12'] = cant('L195.12', TRUCK_DEPTH)
    # ---- line 197
    it['L197.1'] = cant('L197.1', 'Needs a time fit of the walking photos. ' + WALK_FIT)
    it['L197.2'] = cant('L197.2', 'Needs the third walk drawing redrawn after each correction. ' + WALK_FIT)
    it['L197.w1'] = cant('L197.w1',
                         "Needs the TruckScenes 'log' table (vehicle per scene): not in the checkout, no vehicle field in "
                         "groups/ lists, iLab not logged in; cited source trucks.md is a forbidden write-up.")
    it['L197.w2'] = cant('L197.w2', 'Needs the third walk drawing redrawn after each correction. ' + WALK_FIT)
    # ---- line 204
    for k in ('L204.1', 'L204.2', 'L204.3'):
        it[k] = cant(k, SIM)
    it['L204.4'] = comp('L204.4', c['ruler_counts']['trucks|bound'],
                        "experiments/X6_claim1/groups/ruler_places.csv: truck scenes with use = 'bound' (the scenes measured "
                        "for the ruler bound, never scored) = 125, in 26 places; the trial scenes are not among them.",
                        ambiguity="ruler_places.csv also lists 40 truck motorway scenes with use = 'printed beside' (165 in "
                                  "all). The plan (PROTOCOL.md section 5, read for this detail only) defines the truck ruler "
                                  "as 'all 125 unpicked non-motorway scenes, 26 places' and the 40 motorway places as "
                                  "'printed beside, in no bound'; I count use = bound.",
                        alternatives=[{'label': "all truck scenes on the ruler list (bound + printed beside)",
                                       'point': c['ruler_counts']['trucks|bound'] + c['ruler_counts']['trucks|printed beside']}])
    it['L204.5'] = comp('L204.5', c['ruler_counts']['wanderland|bound'],
                        "experiments/X6_claim1/groups/ruler_places.csv: Wanderland scenes with use = 'bound' = 50 (31 "
                        "groups); the same 50 scene ids as groups/wanderland_ruler50.json (checked as sets).",
                        ambiguity="ruler_places.csv also lists 2 Wanderland scenes with use = 'printed beside': the two of "
                                  "wanderland_ruler40.json left out of ruler50 (PROTOCOL.md section 5: the two tagged "
                                  "pose_scale); I count use = bound.",
                        alternatives=[{'label': "all Wanderland scenes on the ruler list (bound + printed beside)",
                                       'point': c['ruler_counts']['wanderland|bound'] + c['ruler_counts']['wanderland|printed beside']}])
    # ---- line 206
    it['L206.w1'] = comp('L206.w1', c['n_prediction_sets_of_the_two'],
                         "Stored per-photo model records hold no Wanderland or TruckScenes photo: results/dimed_errors/"
                         "errors_44runs.npz sets = DDAD, DIODE, ETH3D, HAMMER, KITTI, NYUv2, iBims-1; results/x22/"
                         "records.jsonl.gz sets = DDAD, ETH3D, HAMMER, KITTI, NYUv2, iBims-1; no file or folder named "
                         "*wander* or *truck* under results/ or experiments/ outside X6_claim1, and X6_claim1 holds only "
                         "md/csv/json/py/txt files (no prediction arrays). Count of models run on the two sets = 0.",
                         ambiguity="An absence claim; I checked the stored records in the checkout, not scratch folders or iLab.",
                         note='dup_of L182.w1')

    items = []
    for i in ids:
        assert i in it, i
        items.append(it[i])
    assert len(items) == 72

    files_read = [
        'research_autonomy/audits/A1_replication/recompute/TASKS.json',
        'research_autonomy/audits/A1_replication/LIST.json (rows of G13_test_not_run__a, header fields)',
        'research_autonomy/audits/A1_replication/LIST.md (lines 1-36: How made, Kinds, Tolerances, Blindness, Positive control; heading list)',
        'research_autonomy/reports/PAPER_DRAFT.md (lines 60-139, 176-210, 500-521)',
        'research_autonomy/experiments/X6_claim1/fault_hunt/readers.json (full)',
        'research_autonomy/experiments/X6_claim1/fault_hunt/trucks_eyes_pairs.csv (header, first rows, column value counts)',
        'research_autonomy/experiments/X6_claim1/fault_hunt/walk_eyes_pairs.csv (header, a few rows, column value counts)',
        'research_autonomy/experiments/X6_claim1/repair_trial/fetched_trucks.csv (non-sample rows, counts by scene and folder)',
        'research_autonomy/experiments/X6_claim1/repair_trial/judge_checks/README.txt',
        'research_autonomy/experiments/X6_claim1/groups/truck_dropped.txt',
        'research_autonomy/experiments/X6_claim1/groups/wanderland_seen.txt',
        'research_autonomy/experiments/X6_claim1/groups/ruler_places.csv',
        'research_autonomy/experiments/X6_claim1/groups/ruler_places_before_D85.csv (counts only)',
        'research_autonomy/experiments/X6_claim1/groups/truck_ruler_places_check.csv (head only)',
        'research_autonomy/experiments/X6_claim1/groups/truck_ruler_scenes.json (structure, trial-scene lookup)',
        'research_autonomy/experiments/X6_claim1/groups/truck_scored.json (structure, trial-scene lookup)',
        'research_autonomy/experiments/X6_claim1/groups/wanderland_ruler50.json (structure)',
        'research_autonomy/experiments/X6_claim1/groups/wanderland_ruler40.json (structure)',
        'research_autonomy/experiments/X6_claim1/groups/wanderland_scored166.json (structure)',
        'research_autonomy/experiments/X6_claim1/groups/wanderland_groups60.json (structure)',
        'research_autonomy/experiments/X6_claim1/PROTOCOL.md (grep for ruler/printed beside; lines 56-67, section 5; method detail only)',
        'research_autonomy/results/dimed_errors/errors_44runs.npz (array names, set and run names)',
        'research_autonomy/results/x22/records.jsonl.gz (keys and set names)',
        'directory listings (names only) of experiments/X6_claim1 and subfolders, results/',
    ]
    ambiguities = [
        "L185.3: the 6 px tolerance follows reader one's text, which the paper cites; reader two's pixel numbers for the same two drawings imply about 7 px (alternative given).",
        "L185.4: 816 px is the drawing width stated by both readers; the PNG files are not on this Mac, so it was not read from the files.",
        "L185.w12 and L206.w1: absence claims; checked against the readers' record and the stored per-photo records in the checkout only.",
        "L189.2: returned as ln(1.02) = .0198, the ln-unit size of 2%.",
        "L204.4/L204.5: counted ruler scenes with use = 'bound' (plan: 125 non-motorway truck scenes, 50 walking scenes); counting also the 'printed beside' scenes gives 165 and 52 (alternatives).",
        "Table 2 (lines 193-195, 197) and L187.1/L187.4: the paper does not state the fitting procedures ('fitted by agents'), and the data needed are not on this Mac; all returned as cannot.",
        "L204.1-3: the simulation design is not stated in the paper or S4; returned as cannot.",
    ]
    out = {
        'group': 'G13_test_not_run__a',
        'task': 'G13_test_not_run__a: section 5.2 and Table 2 (lines 185, 187, 189, 193, 194, 195, 197, 204, 206)',
        'items': items,
        'files_read': files_read,
        'ambiguities': ambiguities,
        'notes': (
            "Computed 33 of 72 rows: all counts from the readers' record (readers.json), the trial and ruler scene "
            "lists (groups/), the two arithmetic rows of line 189 and the two absence counts. 39 rows are cannot: "
            "the Table 2 fits and depth effects (Wanderland lens shift, truck laser height, tilt, photo delay, their "
            "effects on depth, the 10 ms walk delay, the 50 px residual, the one-truck count) need photos, laser "
            "sweeps, camera poses and calibration that are not in the checkout, and iLab was not logged in; the "
            "made-up-trial share (1.5%, .1 to 8%) has no stated design and no stored per-draw data. No row of this "
            "part uses a bootstrap, so no seeds or B; the Table 4 place-count check does not apply to these rows. "
            "No *.md write-up of fault_hunt or repair_trial, no *.py, no *.out.txt and no output.txt/lead_check.txt "
            "was opened. Shared reasons for cannot: the trial photos, laser, poses and calibration were fetched to "
            "scratch/iLab and are not in the checkout ('ilab status': NOT LOGGED IN); the write-ups that hold the Table 2 "
            "results (fault_hunt/*_eyes.md, *_judge.md, repair_trial/trucks.md, foot.md, after_misfit/*.md) are forbidden."),
    }
    n_comp = sum(1 for x in items if x['status'] == 'computed')
    out['notes'] = out['notes'].replace('Computed 33 of 72', f'Computed {n_comp} of 72').replace(
        '39 rows are cannot', f'{72 - n_comp} rows are cannot')
    json.dump(out, open(os.path.join(OUT, 'recomputed.json'), 'w'), indent=1, ensure_ascii=False)
    print(n_comp, 72 - n_comp)
    for x in items:
        print(x['id'], x['status'], x['point'])
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
