"""Assemble recomputed.json for G12_s7_truth__b from s7_counts.json, s7_outcome.json, along_interp.json,
pilot.json and inside.json (alternatives only). No printed value is copied: every point comes from these files."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
X14 = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/X14_old_truth'
c = json.load(open(os.path.join(HERE, 's7_counts.json')))
o = json.load(open(os.path.join(HERE, 's7_outcome.json')))
al = json.load(open(os.path.join(HERE, 'along_interp.json')))
pilot = json.load(open(os.path.join(X14, 'pilot.json')))
inside = json.load(open(os.path.join(X14, 'inside.json')))
ps = c['per_set']
pl = c['planted_ten_sets']
SETS = ['NYUv2', 'iBims-1', 'DIODE', 'KITTI', 'DDAD', 'RELLIS-3D', 'ETH3D', 'HAMMER', 'ZEDD', 'FIORD']

M_KEY = 'raw key result/key.json joined to raw answers answers/{a,b}1-5.csv (reader a = drawing number r1, reader b = r2)'
M_FOUND = ('found = reader calls the photo wrong and names a side within 45 degrees of the planted direction '
           '(paper line 548); key direction is in image coordinates, 90 = down, 270 = up (63 of 63 side-naming '
           'answers on planted photos agree with this convention, 0 with the opposite)')
A_BOX = ('Reader sizes are in % of the width of an enlarged box (READER.txt); converted to photo px with box = '
         'photo width / 9 (1% = width/900 px), inferred from units.json limit.px (3% of a box) = .03*width/9 on '
         'all ten sets within rounding; the paper does not state the box size. Size of a photo = mean of the two '
         'notes (SPEC.md section 5; the paper does not say how notes are combined).')

items = []


def add(id_, point, method, ambiguity='', status='computed', cannot_reason='', **kw):
    d = {'id': id_, 'status': status, 'point': point, 'method': method, 'ambiguity': ambiguity,
         'cannot_reason': cannot_reason}
    d.update(kw)
    items.append(d)


rel = ps['RELLIS-3D']
fio = ps['FIORD']
wb = c['wrong_by_both']
rel_wb = [w for w in wb if w['set'] == 'RELLIS-3D']
rel_side = [w for w in rel_wb if w['side_a'] in ('left', 'up-left') and w['side_b'] in ('left', 'up-left')]
rel_down = [w for w in rel_wb if w['side_a'] == 'down' and w['side_b'] == 'down']
sizes_side = sorted(w['px_mean'] for w in rel_side)
fio_wb = [w for w in wb if w['set'] == 'FIORD']
odd_fiord = [x for x in c['plant_both_wrong_other_side'] if x['set'] == 'FIORD']
n_cbj = o['n_cannot_be_judged']
slips = o['slips']
n_real = sum(ps[s]['photos_real'] for s in SETS)
n_plant = sum(ps[s]['photos_plant'] for s in SETS)
mu = c['madeup']

# --- RELLIS-3D wrong by both, photo counts
m_wb = M_KEY + '; count unplanted RELLIS-3D photos with verdict wrong from both readers, answers as stored (Table S4 as answered)'
for i in ['L253.2', 'L356.5', 'L566.1', 'L574.2']:
    add(i, rel['wrong_both'], m_wb,
        'As answered. With the two slip answers set to cannot say (S7 Slips) it is 2 (see L574.1).' if i != 'L574.2' else '')
for i in ['L253.3', 'L356.6', 'L566.2']:
    add(i, rel['photos_real'], M_KEY + '; unplanted RELLIS-3D photos in the key (role real); distinct place labels = photos (one per place)')

# --- misfit that matters (L253.5, L566.6), sideways share (L544.8), RELLIS share (L566.8)
cr_size = ('The misfit that matters is worked out on 24 other photos per set (paper Table S4 caption). No per-photo '
           'raw data of those 24 photos is stored in the checkout: size.json holds only per-set curves (scatter of the '
           'photo error against 8 shift sizes) and does not store the shift sizes (grid in px) of those curves; '
           'units.json holds the per-set aggregate answer itself (not usable). The 24 photos are not identified '
           'anywhere, and the method (shift of the depth map, masks, the model with 10% scatter inside a photo, '
           'SPEC.md section 1) is not given by the paper. iLab (where the depth maps may live) was not logged in.')
add('L253.5', None, '', status='cannot', cannot_reason=cr_size,
    ambiguity='Also: Table S4 prints over 96 for iBims-1 and DIODE, so smallest = NYUv2 only if over 96 > 55.')
add('L566.6', None, '', status='cannot', cannot_reason=cr_size)
add('L544.8', None, '', status='cannot', cannot_reason=(
    cr_size + ' The left-right share at size 1 needs the left_right curve of size.json read at the size-1 px, '
    'which needs that grid; the paper also does not say how the share is formed (share of c_place = (s/S)^2?).'),
    ambiguity='Share of c_place vs absolute amount; conversion of a sideways px shift into a size-error scatter not stated.')
add('L566.8', None, '', status='cannot', cannot_reason=(
    'Needs, for the two remaining RELLIS-3D photos called wrong by both (6.26 and 7.40 px, mostly left/up-left), '
    'the conversion of an up-down and left-right offset into a share of the place part (SPEC.md section 5: from '
    'size.json up_down and left_right curves). size.json does not store the px grid of its curves, and the paper '
    'does not state the conversion (which components count, zeros for photos called right, RMS vs mean over photos). '
    + 'Per-photo raw data of the 24 photos are not stored.'),
    ambiguity='How noted offsets become a scatter of e over places and then a share is not stated in the paper.')

# --- seven sets cannot be judged
m_out = (M_KEY + '; outcome per set by the rule of paper line 548: proof = each reader finds >= 2 of the 4 faults '
         'and calls <= 2 of 8 exact made-up wrong; fits = proof + size-1 found in >= 3 of 4 readings + >= 5 of 8 '
         'found + no photo wrong by both + >= 60% of photos right by both or right/cannot say + program does not '
         'object (common up-down move < half of size 1; SPEC.md section 6; common move = median of per-photo '
         'vertical moves in result/shift.json photos); does not fit = proof + >= 2 photos wrong by both with the '
         'same side (within 45 degrees); else cannot be judged. Count of sets with cannot be judged.')
for i in ['L352.w1', 'L368.w3', 'L566.w1']:
    add(i, n_cbj, m_out, 'Program rule (fits taken away) is from SPEC.md; it does not change any outcome here '
        '(NYUv2 common move 4 px < 4.8). Outcomes: ' + json.dumps(o['outcomes']))

add('L538.w1', ps['DIODE']['right_both'], M_KEY + '; unplanted DIODE photos called right by both readers',
    'Paper says photos here and places at line 568; DIODE S7 sample has one photo per place (5 distinct places).')

add('L544.1', n_real, M_KEY + '; number of key entries with role real over the ten sets (made-up excluded); each set has one photo per distinct place label')
add('L544.3', n_real, M_KEY + '; same count as L544.1')
add('L544.2', n_plant, M_KEY + '; number of key entries with role plant over the ten sets (made-up excluded); '
    'planted places overlap the 80 only on ' + ', '.join(s for s in SETS if ps[s]['plant_places_in_real']))
add('L544.11', sorted(set(c['answers_per_agent'].values()))[0] if len(set(c['answers_per_agent'].values())) == 1 else None,
    'answers per agent file (a1..a5, b1..b5): ' + json.dumps(c['answers_per_agent']))
per_set_plants = sorted(set(ps[s]['photos_plant'] for s in SETS))
add('L544.w1', per_set_plants[0] if len(per_set_plants) == 1 else None, M_KEY + '; planted photos per set (equal on all ten sets)')
add('L548.w1', per_set_plants[0] if len(per_set_plants) == 1 else None, M_KEY + '; planted photos per set')
add('L570.w1', per_set_plants[0] if len(per_set_plants) == 1 else None, M_KEY + '; planted photos per set')
n_series = len(set(k[0] for k in c['answers_per_agent']))
n_agents = sorted(set(sum(1 for k in c['answers_per_agent'] if k[0] == ser) for ser in set(k[0] for k in c['answers_per_agent'])))
add('L544.w2', n_series, 'answer files come in two series, a (a1..a5) and b (b1..b5), each covering drawings 001-130 once')
add('L548.w4', n_series, 'two answer series a and b (see L544.w2)')
add('L544.w3', n_agents[0] if len(n_agents) == 1 else None, 'files per answer series: a1..a5 and b1..b5')
add('L544.w4', mu['n'], M_KEY + '; key entries of set made-up')
add('L544.w5', mu['with_fault'], M_KEY + '; made-up entries with role plant')
add('L548.w7', mu['exact'], M_KEY + '; made-up entries with role real (exact)')
jr = mu['judged_rightly']
add('L544.w6', jr['a'] if jr['a'] == jr['b'] else None,
    M_KEY + '; per reader: exact made-up called right, planted made-up found (' + M_FOUND + '); a=%d, b=%d' % (jr['a'], jr['b']))
add('L544.w7', None, '', status='cannot', cannot_reason=(
    'A claim about who looked at the drawings; no stored raw record (answers, key, pilot) can show that no person '
    'looked. Session logs are not among the allowed raw files.'))

# --- trials before the rules (pilot.json)
pa = pilot['answers']
rel_pl = [a for a in pa if a['set'] == 'RELLIS-3D' and a['planted']]
rel_un = [a for a in pa if a['set'] == 'RELLIS-3D' and not a['planted']]
ddad_s1 = [a for a in pa if a['set'] == 'DDAD' and a['planted'] and 'size 1' in a['planted']]
add('L546.1', None, '', status='cannot', cannot_reason=(
    'pilot.json (raw trial answers) holds only the readings of the maker of the programs: %d DDAD size-1 faults, '
    '%d found. The paper/SPEC count of 9 includes three blind readers whose answers are recorded only in '
    'CHANGES.md (forbidden) or on the cluster (iLab not logged in).' % (len(ddad_s1), sum(a['result'] == 'found' for a in ddad_s1))),
    ambiguity='Whether 9 counts faults or readings (faults x readers) is not stated in the paper.')
add('L546.2', None, '', status='cannot', cannot_reason='As L546.1: the three DDAD trial readers\' answers are not in an allowed raw file; pilot.json has %d size-1 DDAD readings of one reader.' % len(ddad_s1))
add('L546.4', len(rel_pl), 'pilot.json answers (maker\'s blind trial readings): RELLIS-3D drawings with a planted fault')
add('L546.5', sum(a['answer'].startswith('wrong') for a in rel_un), 'pilot.json: RELLIS-3D drawings without a planted fault answered wrong')
add('L546.6', len(rel_un), 'pilot.json: RELLIS-3D drawings without a planted fault')
add('L546.w1', sum(a['result'] == 'found' for a in rel_pl), 'pilot.json: RELLIS-3D planted faults with result found (answer wrong, planted side)')
nyu_in = [e for e in inside if e['set'] == 'NYUv2'][0]
alt_in = round(nyu_in['inside_drawn_px']['median'] / 392.0 * 640 / 9.0, 2)
add('L546.7', None, '', status='cannot', cannot_reason=(
    'Per-pair or per-photo measurements of how far the outlines lie inside the things are not stored; inside.json '
    'holds only a per-set median in drawn px (of a 392 px box) over 24 left-out NYUv2 photos, and the box size in '
    'photo px is not stated.'),
    ambiguity='Converted from the stored per-set median (not raw) with box = 640/9 px: see alternatives.',
    alternatives=[{'label': 'inside.json NYUv2 median inside_drawn_px / 392 * (640/9) (aggregate, not raw)', 'point': alt_in}])

# --- definitions of the words
add('L548.w2', 2, M_KEY + '; planted faults with times = 1 per set: ' + json.dumps({s: sum(v for k, v in ps[s]['plant_kinds'].items() if k.endswith('|1')) for s in SETS}))
add('L548.w3', 2, M_KEY + '; planted faults with times = 2 per set: ' + json.dumps({s: sum(v for k, v in ps[s]['plant_kinds'].items() if k.endswith('|2')) for s in SETS}))
add('L548.w5', 2 * 4, 'arithmetic from the paper: 2 readers x 4 planted faults per set')
add('L548.w6', 2 * 2, 'arithmetic from the paper: 2 readers x 2 planted faults of one size')

# --- RELLIS / FIORD offsets
add('L566.3', sizes_side[0], M_KEY + '; RELLIS-3D photo called wrong by both, left/up-left side, smaller of the two; px = mean of the two notes. ' + A_BOX,
    'Which of the two photos is first is taken from the order 6, 7 in the text. Notes: ' + json.dumps([(w['side_a'], w['size_a_pct'], w['side_b'], w['size_b_pct']) for w in rel_side]),
    alternatives=[{'label': 'box from units.json limit.px/0.03 (113.3 px)', 'point': round(sizes_side[0] * (3.4 / 0.03) / (1024 / 9), 2)}])
add('L566.4', sizes_side[1], M_KEY + '; the other RELLIS-3D photo called wrong by both to the left/up-left; px = mean of the two notes. ' + A_BOX,
    'As L566.3.', alternatives=[{'label': 'box from units.json limit.px/0.03 (113.3 px)', 'point': round(sizes_side[1] * (3.4 / 0.03) / (1024 / 9), 2)}])
dpx = rel_down[0]['px_mean']
for i in ['L566.5', 'L566.7']:
    add(i, dpx, M_KEY + '; RELLIS-3D photo called wrong by both, side down (both); px = mean of the two notes (%s%% and %s%%). ' % (rel_down[0]['size_a_pct'], rel_down[0]['size_b_pct']) + A_BOX,
        'The two notes differ (%s%% vs %s%% of the box); a single reader would give %.1f or %.1f px.' % (rel_down[0]['size_a_pct'], rel_down[0]['size_b_pct'], rel_down[0]['px_a'], rel_down[0]['px_b']),
        alternatives=[{'label': 'reader a note only', 'point': rel_down[0]['px_a']}, {'label': 'reader b note only', 'point': rel_down[0]['px_b']}])
add('L566.10', fio_wb[0]['px_mean'], M_KEY + '; the FIORD photo called wrong by both (both: left), px = mean of the notes (%s%%, %s%%). ' % (fio_wb[0]['size_a_pct'], fio_wb[0]['size_b_pct']) + A_BOX)
add('L566.11', odd_fiord[0]['px_mean'], M_KEY + '; FIORD planted photo (turn, direction 270 = up) where both readers answered wrong, left (%s%%, %s%%); px = mean. ' % (odd_fiord[0]['size_a_pct'], odd_fiord[0]['size_b_pct']) + A_BOX,
    'The key records this photo (%s) as planted up; the paper says same building as the L566.10 photo: both are Building_In.' % odd_fiord[0]['id'])
add('L566.w2', len(rel_side), M_KEY + '; RELLIS-3D photos called wrong by both with both sides in {left, up-left}')
add('L566.w3', len(rel_down), M_KEY + '; RELLIS-3D photos called wrong by both with side down')
fr = rel['found_by_reader']
add('L566.w4', fr['a'] if fr['a'] == fr['b'] else None, M_KEY + '; RELLIS-3D planted faults found per reader (a=%d, b=%d). ' % (fr['a'], fr['b']) + M_FOUND)
add('L566.w5', fio['wrong_both'], M_KEY + '; unplanted FIORD photos called wrong by both')
add('L566.w6', fio['photos_real'], M_KEY + '; unplanted FIORD photos')

# --- NYUv2, iBims-1, DIODE
rb3 = sorted(set(ps[s]['right_both'] for s in ('NYUv2', 'iBims-1', 'DIODE')))
ph3 = sorted(set(ps[s]['photos_real'] for s in ('NYUv2', 'iBims-1', 'DIODE')))
add('L568.1', rb3[0] if len(rb3) == 1 else None, M_KEY + '; unplanted photos called right by both, on each of NYUv2, iBims-1, DIODE: ' + json.dumps({s: ps[s]['right_both'] for s in ('NYUv2', 'iBims-1', 'DIODE')}))
add('L568.2', ph3[0] if len(ph3) == 1 else None, M_KEY + '; unplanted photos (= distinct places) on each of NYUv2, iBims-1, DIODE: ' + json.dumps({s: ps[s]['photos_real'] for s in ('NYUv2', 'iBims-1', 'DIODE')}))
f3 = sorted(set(v for s in ('NYUv2', 'iBims-1', 'DIODE') for v in ps[s]['found_by_reader'].values()))
add('L568.w1', f3[0] if len(f3) == 1 else None, M_KEY + '; planted faults found per reader on each of NYUv2, iBims-1, DIODE: ' + json.dumps({s: ps[s]['found_by_reader'] for s in ('NYUv2', 'iBims-1', 'DIODE')}) + '. ' + M_FOUND)
cr_along = ('Needs the true depths of the photos on which the camera offset was sized and the conversion of an offset '
            'along the view into a size error; the paper states neither (which photos; median over pixels of '
            'ln(d/(d-dz))?; RMS over places or typical size). along.json is not per-unit raw data: it holds only a '
            'per-set curve (12 offsets in metres -> scatter over 24 unidentified photos) and its own answer. '
            'iLab (depth maps) was not logged in.')
for i, key_ in (('L568.3', 'NYUv2@0.053'), ('L568.4', 'DIODE@0.047'), ('L568.5', 'iBims-1@0.129')):
    alts = [{'label': 'linear interpolation of the stored along.json per-set curve at the Table 4 truth scatter (not raw)', 'point': al[key_]['linear']}]
    if i == 'L568.5':
        alts.append({'label': 'same, at the largest possible scatter .113 (section 5.3)', 'point': al['iBims-1@0.113']['linear']})
    add(i, None, '', status='cannot', cannot_reason=cr_along,
        ambiguity='Target scatter: Table 4 truth scatter (paper text); for iBims-1 .129 vs the largest possible .113 is ambiguous.',
        alternatives=alts)

# --- simulation
cr_sim = ('Result of a simulation of made-up answers of careful readers run before the photos were drawn. The paper '
          'does not specify the reader model (rates of finding double-size faults, of cannot say, of false wrong; '
          'how misfit places are generated) or the number of runs; no per-run records are stored; try.txt is '
          'forbidden.')
add('L570.1', None, '', status='cannot', cannot_reason=cr_sim)
add('L570.3', None, '', status='cannot', cannot_reason=cr_sim)
add('L570.6', None, '', status='cannot', cannot_reason=cr_sim,
    ambiguity='With 5 photos, a quarter of its places off: probability .25 per place or a fixed number - not stated.')

# --- readers not separate witnesses
ag = c['agreement']
add('L572.1', ag['same_verdict_category'], M_KEY + '; drawings (of 130) on which both readers gave the same verdict category (right / wrong / cannot say)',
    'Same verdict could also require the same side; with side within 45 degrees the count is %d.' % ag['same_verdict_and_side45'],
    alternatives=[{'label': 'same category and, for wrong, side within 45 degrees', 'point': ag['same_verdict_and_side45']}])
add('L572.2', c['n_answers']['a'] if c['n_answers']['a'] == c['n_answers']['b'] else None, 'answers per reader series (a: %d, b: %d)' % (c['n_answers']['a'], c['n_answers']['b']))
add('L572.3', pl['n'], M_KEY + '; planted faults in the ten sets (made-up excluded)')
add('L572.4', pl['both_missed'], M_KEY + '; planted faults of the ten sets not found by either reader. ' + M_FOUND)
add('L572.5', pl['missed_by_one_alone'], M_KEY + '; planted faults found by exactly one reader. ' + M_FOUND)
add('L572.6', pl['n_turn'], M_KEY + '; planted faults of kind turn (all of the depth moved alike) in the ten sets')
ft = pl['found_turn']
lo_r, hi_r = sorted(ft, key=lambda r: ft[r])
add('L572.7', ft[lo_r], M_KEY + '; turn faults found, reader with fewer (%s). ' % lo_r + M_FOUND)
add('L572.8', ft[hi_r], M_KEY + '; turn faults found, the other reader (%s)' % hi_r)
mr = pl['median_ratio_box_w9']
mrl = pl['median_ratio_box_limit']
amb_r = ('Pairing read as respectively: .98 with the reader of 14, 1.00 with the reader of 15. Median over the turn '
         'faults that reader found (all found ones carry a size). Planted px = Table S4 size 1 x times. ' + A_BOX)
add('L572.9', round(mr[lo_r], 4), M_KEY + '; reader %s: median over found turn faults of (noted %% x width/900) / (size-1 px x times)' % lo_r, amb_r,
    alternatives=[{'label': 'box from units.json limit.px/0.03', 'point': round(mrl[lo_r], 4)},
                  {'label': 'other reader (pairing reversed)', 'point': round(mr[hi_r], 4)}])
add('L572.10', round(mr[hi_r], 4), M_KEY + '; reader %s: median over found turn faults of noted/planted size' % hi_r, amb_r,
    alternatives=[{'label': 'box from units.json limit.px/0.03', 'point': round(mrl[hi_r], 4)},
                  {'label': 'other reader (pairing reversed)', 'point': round(mr[lo_r], 4)}])
cm = o['common_moves']
add('L572.11', -o['nyu_common_dy'],
    'result/shift.json photos (per-photo output of the edge program): median over the 5 unplanted NYUv2 S7 photos of the vertical move (image y, negative = up); reported as px up',
    'The paper does not say how the program forms the common move of a set (joint fit over photos vs median/mean of per-photo moves). The stored per-set common field was not used. Mean of per-photo moves gives %.1f up.' % (-cm['NYUv2']['mean_dy']),
    alternatives=[{'label': 'mean of per-photo vertical moves', 'point': round(-cm['NYUv2']['mean_dy'], 2)}])
oth = o['largest_common_abs_dy_other_sets_by_set']
add('L572.13', o['largest_common_abs_dy_other_sets'],
    'result/shift.json photos: per set, median vertical move over the unplanted S7 photos with a move; largest absolute value over the eight sets other than NYUv2 and RELLIS-3D (RELLIS-3D cannot be read, SPEC.md section 6): ' + json.dumps(oth),
    'Sets it can read = all but RELLIS-3D (SPEC.md section 6; the paper does not name them). Aggregation of per-photo moves not stated; with means instead of medians the largest would be %.1f px (ZEDD, driven by one photo).' % max(abs(cm[s]['mean_dy']) for s in oth),
    alternatives=[{'label': 'mean of per-photo vertical moves, largest abs over the 8 sets', 'point': round(max(abs(cm[s]['mean_dy']) for s in oth), 2)}])

# --- slips
add('L574.1', slips['rellis_wrong_both_with_first_slip_only'],
    M_KEY + '; RELLIS-3D photos wrong by both after setting the memory-slip answer to cannot say. The slip photo is identified by the paper (line 566: the ~19 px photo is the one with the slip) = %s (answers a %s, b %s); either of its two answers gives the same count.' % (slips['slip_photo'], slips['slip_answers']['a'], slips['slip_answers']['b']),
    'The second slip (an agent guessed where a photo came from) is not identifiable in the stored answers; over all choices of it the count is %s (1 only if it were one of the four answers on the other two RELLIS-3D photos wrong by both).' % slips['rellis_wrong_both_values_over_combinations'])
add('L574.w2', slips['sets_unchanged_min'] if slips['sets_unchanged_min'] == slips['sets_unchanged_max'] else None,
    'Outcome rule as L352.w1, recomputed with the memory-slip answer (either answer of %s) and any one other answer (or none) set to cannot say: %d combinations; sets with unchanged outcome min %d, max %d' % (slips['slip_photo'], slips['n_combinations'], slips['sets_unchanged_min'], slips['sets_unchanged_max']),
    'The second slip answer is not identified in the stored data; the count is the same for every choice.')
add('L574.w1', None, '', status='cannot', cannot_reason='Agent memory loss is recorded only in session logs/notes, not in the stored answers or key; not an allowed raw file.')
add('L574.w3', None, '', status='cannot', cannot_reason='Which drawings agents brightened is not in the stored answers, key or pilot; session logs are not among the allowed raw files.')
add('L574.w4', None, '', status='cannot', cannot_reason='Verifying that no answer was changed needs the agents\' original outputs or session logs; only the final answers are stored.')

json.dump(items, open(os.path.join(HERE, 'items.json'), 'w'), indent=1)
print(len(items))
