"""PU1 harness library (spec: RULES.md in this folder, descriptive design). Read-only on the repository; every file it writes lies in the scratch mirror.

Pieces, in the order of RULES.md:
  Units           place labels of NYUv2, DDAD and iBims-1 under a unit spec (paper, block B, real rooms, DDAD real scenes, DDAD drive groups, iBims blocks of k)
  DdadScenes      DDAD step -> scene from the pinned scene_list.json (last scene whose first <= step; our_photos reproduced for all 50 scenes)
  drive_groups    DDAD drive groups from scene_drives.json: scenes starting within 60 s of each other on one drive, joined transitively
  child_main      runs one paper program inside the mirror with paper_numbers.place, c1_score.site and e28_without_diode.read_public
                  replaced in memory (and x8_recount.blk, see X8_SWAP_BLK); with alt_seed, every numpy generator takes the alternate stream
  relabel_table4  the mirror's copy of the Table 4 file (odds_exposed_errors.json.gz) with the new place labels, for paper_numbers_3
  eta2, pair_test, ladder, choose_bstar   the B* rule
  measured_eta, plant_parts, calibrate_two, control   the positive control (two-level plant; describes each unit, gates nothing)
  r0_official_check   gate R0 (counts only)
  intervals, classify, line_map, compare_variant   flips
  not_recounted   the claims of claims_map.json that PU1 does not recount (RULES "Not recounted" a, b, c)
  Budget          the registered run's CPU stop (70 minutes, summed in the registered folder)
Definitions: a line's per-photo error = mean of its two models' camera-unknown errors (errors_44runs.npz); MoGe line = moge2 and
metricanything_pointmap, Uni line = unidepth_v2 and unik3d. A place mean = mean over the photos of the place. eta2 = between-group sum of
squares of the place means (group-size weighted) over their total sum of squares, as in ../truth_bound/verification/tb1_review/icc.py."""
import bisect
import csv
import difflib
import gzip
import hashlib
import importlib
import io
import json
import os
import re
import resource
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
RA = os.path.join(REPO, 'research_autonomy')
PY = os.path.expanduser('~/.venvs/orin/bin/python')
DEFAULT_MIRROR = '/private/tmp/claude-501/s/183973490038/scratchpad/pu_mirror'
SEED, DRAWS = 20261223, 10000                       # e28_without_diode.means
SEVEN = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
SWAP_SETS = ('NYUv2', 'DDAD', 'iBims-1')
PAPER_B = {'NYUv2': 8, 'DDAD': 80}
LADDER = {'NYUv2': (16, 32, 64, 128, 256), 'DDAD': (160, 320, 640, 1280)}
LINES = {'MoGe line': ('moge2', 'metricanything_pointmap'), 'Uni line': ('unidepth_v2', 'unik3d')}
ALPHA, N_PERM, LADDER_SEED, MIN_UNITS = .05, 2000, 1, 10
SEED_EXTRA = 99991
# the frozen files (RULES "Commands": HASHES.txt must list all six) and the r0 record of this folder
FROZEN_FILES = ('RULES.md', 'pu_run.py', 'pu_lib.py', 'claims_map.json', 'r0_official.py', 'r0_official.json')
R0_OFFICIAL = os.path.join(HERE, 'r0_official.json')
# DDAD real scenes and drive groups (RULES "Units", DDAD)
X20 = os.path.join(RA, 'experiments', 'X20_ddad_second_truth')
SCENE_LIST = os.path.join(X20, 'scene_list.json')
SCENE_LIST_SHA = '727da596ba2a873dc9f5f2462ec789e843da654de8207654ea5545444c815b1f'
SCENE_DRIVES = os.path.join(X20, 'scene_drives.json')
DDAD_SCENES, DDAD_PHOTOS, DRIVE_GAP_S = 50, 1000, 60.
DRIVE_KEYS = ('drive', 'drive_id', 'log')           # per-scene drive id fields the harness accepts
# positive control (RULES "Positive control")
COARSE = {'NYUv2': 256, 'DDAD': 800}                # coarse component: NYUv2 index // 256, DDAD frame // 800
ETA_GROUPS = {'NYUv2': (16, 64), 'DDAD': (160, 400)}    # groups of the paper's block means whose eta2 is matched
N_PLANTS, PLANT_SEED, CONTROL_LEVEL, ETA_TOL, COVER_MIN = 200, 7, .90, .03, .85
GRID_COARSE, GRID_FINE, GRID_FINE_HALF = .01, .0005, .01
# CPU stop of the registered run (RULES "Budget")
CPU_LIMIT_S = 70*60
LEDGER = 'cpu_ledger.jsonl'
BUDGET = None                                       # a Budget while a registered subcommand runs (set by pu_run.main)
# Interpretations that the rules leave open; each is reported with the harness. Change only before the freeze.
X8_SWAP_BLK = True          # RULES "How units are swapped" names x8_recount.blk: replaced like c1_score.site. False: x8 part 2 keeps the paper's places.
PN3_REFIT_TABLE4 = True     # RULES: paper_numbers_3 rebuilds its own Table 4 check (TABLE4 of the swapped sets set in memory to its own formulas on the new places).
DRIVE_GROUPS = 'file'       # 'rules': RULES' wording, scenes whose starts lie within 60 s of each other on one drive, joined transitively (from the
                            # file's 'start' times). 'file': the file's own 'drive_group' (its rule: a new group when a scene starts more than 60 s
                            # after the end of all earlier scenes). Both partitions are recorded with every use.
# Runs of RULES ("Runs: 9, each changing both sets together"; drive only when scene_drives.json exists): NYUv2 unit, DDAD unit, iBims-1 unit, alternate seed stream.
VARIANTS = {
    'baseline': ('paper', 'paper', 'paper', False),
    'seed': ('paper', 'paper', 'paper', True),
    'real': ('rooms', 'scenes', 'paper', False),
    'real_seed': ('rooms', 'scenes', 'paper', True),
    'x2': (16, 160, 'paper', False),
    'x4': (32, 320, 'paper', False),
    'bstar': ('B*', 'B*', 'paper', False),
    'ibims2': ('paper', 'paper', 2, False),
    'ibims4': ('paper', 'paper', 4, False),
    'drive': ('rooms', 'drives', 'paper', False),
}
NINE = [v for v in VARIANTS if v != 'drive']
PN2_PARTS = ['A5', 'A8', 'A13', 'A17', 'A18', 'A19', 'A22', 'B3', 'B4', 'B5', 'B5b', 'B6', 'B7', 'B8', 'B9', 'B9b', 'B10', 'B11', 'B12', 'STORED']
RUNS_C1 = 'results/r4_C1/runs/b0,results/r4_C1/runs/b1,results/r4_C1/runs/b2'
# key, script (relative to research_autonomy), arguments, committed stdout, patches. {pub}: unpacked DIMED results/main; {dimed}: its root; {out}: output folder.
PROGRAMS = [
    dict(key='paper_numbers', script='code/paper_numbers.py', args=['{pub}'], committed='code/paper_numbers.out.txt', patch=['paper_numbers']),
    dict(key='paper_numbers_2', script='code/paper_numbers_2.py', args=['{pub}'], parts=PN2_PARTS, committed='code/paper_numbers_2.out.txt', patch=['paper_numbers', 'c1_score']),
    dict(key='paper_numbers_3', script='code/paper_numbers_3.py', args=[], committed='code/paper_numbers_3.out.txt', patch=['table4']),
    dict(key='c1_score', script='code/c1_score.py', args=['{out}/c1_score.verdict.json', RUNS_C1, '{dimed}', '0.0469'], committed='results/r4_C1/verdict.txt',
         files={'c1_score.verdict.json': 'results/r4_C1/verdict.json'}, patch=['c1_score']),
    dict(key='e28_without_diode', script='code/x12/e28_without_diode.py', args=[], committed='code/x12/e28_without_diode.out.txt', patch=['e28']),
    dict(key='e28_without_diode_2', script='code/x12/e28_without_diode_2.py', args=[], committed='code/x12/e28_without_diode_2.out.txt', patch=['e28']),
    dict(key='last_checks_A', script='code/x12/last_checks.py', args=['A'], committed='code/x12/last_checks_A.out.txt', patch=['e28']),
    dict(key='last_checks_B', script='code/x12/last_checks.py', args=['B'], committed='code/x12/last_checks_B.out.txt', patch=['e28']),
    dict(key='last_checks_C', script='code/x12/last_checks.py', args=['C'], committed='code/x12/last_checks_C.out.txt', patch=['e28']),
    dict(key='diode_width', script='code/x12/diode_width.py', args=[], committed='code/x12/diode_width.out.txt', patch=['e28']),
    dict(key='x22_judge', script='code/x22/judge.py', args=['results/x22', 'results/x17/records.jsonl'], committed='experiments/X22_table5_uncut/judge.out.txt', patch=['e28']),
    dict(key='x22_after', script='code/x22/after.py', args=['results/x22'], committed='experiments/X22_table5_uncut/after.out.txt', patch=['e28']),
    dict(key='x22_shared', script='code/x22/shared.py', args=['results/x22'], committed='experiments/X22_table5_uncut/shared.out.txt', patch=['e28']),
    dict(key='x22_shared_after', script='code/x22/shared_after.py', args=['results/x22'], committed='experiments/X22_table5_uncut/shared_after.out.txt', patch=['e28']),
    dict(key='x8_recount', script='code/driver_x8/x8_recount.py', args=[], committed='code/driver_x8/x8_recount.out.txt', patch=['x8']),
]
TIMING = re.compile(r'^(?:[A-Z]\d+b?|STORED) \d+ s$')       # paper_numbers_2 prints these to stderr; removed from both sides if they ever reach stdout


# ---------------------------------------------------------------- small helpers

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def mirror_paths(mirror):
    m = os.path.abspath(mirror)
    return dict(root=m, tree=f'{m}/tree', dimed=f'{m}/dimed', pub=f'{m}/dimed/results/main', runs=f'{m}/runs', out=f'{m}/out', reg=f'{m}/registered')


def inside(path, root):
    p, r = os.path.realpath(path), os.path.realpath(root)
    return p == r or p.startswith(r + os.sep)


def fresh(path, root):
    """A registered output may not exist yet; refuse otherwise. Only inside the scratch mirror."""
    if not inside(os.path.dirname(os.path.abspath(path)) or '.', root):
        raise SystemExit(f'refused: {path} is not inside the mirror {root}')
    if os.path.lexists(path):
        raise SystemExit(f'refused: {path} exists; registered outputs are never overwritten')
    return path


def write_atomic(path, text, mode='w'):
    tmp = path + '.part'
    with open(tmp, mode) as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def cpu_children():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime + r.ru_stime


def cpu_self():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def git(*args):
    return subprocess.run(['git', '-C', REPO, *args], check=True, capture_output=True).stdout


def _int(x):
    return isinstance(x, (int, np.integer)) and not isinstance(x, bool)


def _num(x):
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool) and np.isfinite(x)


def frozen_check(here=HERE, required=FROZEN_FILES):
    """Rules frozen = HASHES.txt next to RULES.md lists every one of the six files with its current sha256 (and every other listed file of this folder matches)."""
    h = os.path.join(here, 'HASHES.txt')
    if not os.path.exists(h):
        return False, f'{h} does not exist: the rules are not frozen (RULES.md: "frozen only when committed (HASHES.txt)")'
    listed = {}
    for line in open(h):
        p = line.split()
        if len(p) >= 2 and re.fullmatch(r'[0-9a-f]{64}', p[0]):
            listed[os.path.basename(p[-1].lstrip('*'))] = p[0]
    unlisted = [n for n in required if n not in listed]
    if unlisted:
        return False, f'HASHES.txt does not list {unlisted} (RULES: it must list {", ".join(required)})'
    missing = [n for n in listed if n in required and not os.path.exists(os.path.join(here, n))]
    if missing:
        return False, f'files listed in HASHES.txt are missing: {missing}'
    bad = [n for n, s in listed.items() if os.path.exists(os.path.join(here, n)) and sha256(os.path.join(here, n)) != s]
    if bad:
        return False, f'files changed since the freeze: {bad}'
    return True, f'frozen: {len(listed)} files match HASHES.txt ({", ".join(required)} among them)'


# ---------------------------------------------------------------- CPU stop of the registered run

def ledger_sum(path):
    """CPU seconds recorded by earlier registered subcommands (one JSON line each)."""
    if not os.path.exists(path):
        return 0.
    tot = 0.
    for k, line in enumerate(open(path)):
        if not line.strip():
            continue
        try:
            tot += float(json.loads(line)['cpu_s'])
        except (ValueError, KeyError, TypeError):
            raise SystemExit(f'refused: line {k+1} of the CPU ledger {path} cannot be read')
    return tot


class Budget:
    """RULES "Budget": the registered run stops when its own CPU exceeds 70 minutes. Its CPU is the sum recorded in the registered folder
    (cpu_ledger.jsonl, one line per registered subcommand) plus what the running subcommand has used (itself and its finished children).
    A child program sets RLIMIT_CPU to what is left (limit_cpu), so one long program is stopped too."""

    def __init__(self, reg, limit=CPU_LIMIT_S):
        self.path, self.limit = os.path.join(reg, LEDGER), float(limit)
        self.before = ledger_sum(self.path)
        self.c0 = cpu_self()+cpu_children()

    def mine(self):
        return cpu_self()+cpu_children()-self.c0

    def used(self):
        return self.before+self.mine()

    def remaining(self):
        return self.limit-self.used()

    def check(self, where):
        if self.remaining() <= 0:
            raise SystemExit(f'CPU stop ({where}): the registered run has used {self.used()/60:.1f} CPU minutes, over its {self.limit/60:.0f}-minute limit (RULES "Budget")')

    def record(self, cmd, how, wall):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, 'a') as f:
            f.write(json.dumps(dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), cmd=cmd, cpu_s=round(self.mine(), 2), wall_s=round(wall, 1), how=how,
                                    run_total_cpu_s=round(self.used(), 2), limit_s=self.limit))+'\n')
            f.flush()
            os.fsync(f.fileno())


def limit_cpu(seconds):
    """Called by a child program first thing: soft RLIMIT_CPU at the seconds left of the registered run (SIGXCPU stops it), hard 2 s later."""
    soft = max(1, int(np.ceil(seconds)))
    hard = resource.getrlimit(resource.RLIMIT_CPU)[1]
    if hard != resource.RLIM_INFINITY:
        soft = min(soft, hard)
    resource.setrlimit(resource.RLIMIT_CPU, (soft, soft+2 if hard == resource.RLIM_INFINITY else hard))
    return soft


# ---------------------------------------------------------------- input files of the units

def nyu_number(name):
    return int(re.findall(r'\d+', name)[-1])


def ddad_frame(name):
    return int(name.split('/')[1])


def read_room_ids(path):
    """Integer room ids of our photos, as r0_official.py writes them: {"photos": [n, ...], "room_id": [k, ...]} (no names)."""
    d = json.load(open(path))
    p, k = d['photos'], d['room_id']
    if len(p) != len(k) or len(set(p)) != len(p) or not all(_int(x) for x in list(p)+list(k)):
        raise SystemExit('room-id file: photos and integer room ids do not pair up')
    return dict(zip(p, k))


def r0_official_check(rec, room_ids, ours):
    """Gate R0 of RULES.md (official labelled file, run on ilab3 by r0_official.py) read from its counts, and the room-id file against our photos."""
    g = {'1_entries_and_scenes': rec.get('entries') == 1449 and rec.get('distinct') == 464,
         '2_ours_share_no_scene_with_the_other_795': rec.get('our_photos') == 654 and rec.get('shared_off0') == 0,
         '3_shift_plus_and_minus_1_share_100': min(rec.get('shared_off_plus1', 0), rec.get('shared_off_minus1', 0)) >= 100,
         'recorded_pass': rec.get('R0') == 'pass',
         'room_ids_are_our_654_photos': sorted(room_ids) == sorted(ours) and len(ours) == 654}
    c = {k: rec.get(k) for k in ('entries', 'distinct', 'our_photos', 'test_scenes_off0', 'shared_off0', 'shared_off_plus1', 'shared_off_minus1')}
    c['rooms_of_our_photos'] = len(set(room_ids.values()))
    return c, g, all(g.values())


DDAD_DUP = {'val/001879/CAMERA_05': 'val/000148/CAMERA_05'}   # RULES: the duplicate photo gets the unit of its first row in every alternative unit map
SCENE_MAP_CSV = f'{REPO}/research_autonomy/experiments/X20_ddad_second_truth/ddad_val_scene_map.csv'
SCENE_MAP_CSV_SHA = '537f788073835de77f807a804d0de278b1b9c77a2ae1608d2fd8b221d0f170e2'


def scene_map_crosscheck(names, scenes_obj):
    """RULES: the scout's frame_id -> scene_id map must agree with the harness's own map on all 1,000 photos."""
    if sha256(SCENE_MAP_CSV) != SCENE_MAP_CSV_SHA:
        raise SystemExit('refused: ddad_val_scene_map.csv changed since the rules')
    rows = list(csv.DictReader(open(SCENE_MAP_CSV, newline='')))
    m = {r['frame_id']: str(r['scene_id']).replace('scene', '').zfill(6) for r in rows}
    bad = [n for n in names if m.get(n) != scenes_obj.scene(ddad_frame(n))]
    if bad:
        raise SystemExit(f'refused: scene map disagrees with ddad_val_scene_map.csv on {len(bad)} photos, e.g. {bad[:3]}')
    return dict(file=SCENE_MAP_CSV, sha256=SCENE_MAP_CSV_SHA, photos_agree=len(names))


class DdadScenes:
    """RULES: the step -> scene map built from scene_list.json (sha256 pinned). Photo val/<step>/<camera> belongs to the last scene whose `first` <= step.
    Refuses unless the map reproduces `our_photos` for all 50 scenes (1,000 photos)."""

    def __init__(self, names, path=None, sha=None, n_scenes=DDAD_SCENES, n_photos=DDAD_PHOTOS):
        path, sha = path or SCENE_LIST, sha or SCENE_LIST_SHA
        h = sha256(path)
        if h != sha:
            raise SystemExit(f'refused: {path} has sha256 {h}; RULES pins {sha}')
        d = json.load(open(path))
        S = d.get('scenes') if isinstance(d, dict) else None
        if not isinstance(S, list) or not all(isinstance(x, dict) and isinstance(x.get('scene'), str) and _int(x.get('first')) and _int(x.get('our_photos')) for x in S):
            raise SystemExit(f'refused: {path}: every scene needs a "scene" name and integer "first" and "our_photos"')
        S = sorted(S, key=lambda x: x['first'])
        if len({x['first'] for x in S}) != len(S) or len({x['scene'] for x in S}) != len(S):
            raise SystemExit(f'refused: {path}: a scene or a first step repeats')
        self.scenes, self.firsts, self.ids = S, [x['first'] for x in S], [x['scene'] for x in S]
        steps = [ddad_frame(f) for f in names]
        j = [self.index(t) for t in steps]
        cnt = np.bincount(j, minlength=len(S)) if j else np.zeros(len(S), int)
        bad = {x['scene']: dict(listed=x['our_photos'], mapped=int(c)) for x, c in zip(S, cnt) if x['our_photos'] != c}
        if len(S) != n_scenes or len(names) != n_photos or sum(x['our_photos'] for x in S) != n_photos or bad:
            raise SystemExit(f'refused: the step -> scene map does not reproduce scene_list.json: {len(S)} scenes (RULES {n_scenes}), {len(names)} photos '
                             f'(RULES {n_photos}), our_photos summed {sum(x["our_photos"] for x in S)}, scenes that differ {bad}')
        beyond = sum(1 for i, t in zip(j, steps) if _int(S[i].get('steps')) and t >= S[i]['first']+S[i]['steps'])
        self.info = dict(file=path, sha256=h, scenes=len(S), photos=len(names), our_photos_reproduced=True, photos_past_their_scene_steps=beyond)

    def index(self, step):
        i = bisect.bisect_right(self.firsts, step)-1
        if i < 0:
            raise SystemExit(f'refused: DDAD step {step} lies before the first scene of scene_list.json')
        return i

    def scene(self, step):
        return self.ids[self.index(step)]


def drive_groups(d, scenes, gap=DRIVE_GAP_S, rule=None):
    """RULES: drive groups = scenes starting within 60 s of each other on one drive, joined transitively. d: parsed scene_drives.json; scenes: the
    entries of scene_list.json. Returns ({scene: label}, info). Refuses with a message when the file's fields are unclear."""
    rule = rule or DRIVE_GROUPS
    def unclear(why):
        return SystemExit(f'refused: scene_drives.json is unclear ({why}); the drive row is not computed')
    S = d.get('scenes') if isinstance(d, dict) else None
    if not isinstance(S, list) or not S or not all(isinstance(x, dict) for x in S):
        raise unclear('no "scenes" list of objects')
    want = {x['scene']: x for x in scenes}
    names = [x.get('scene') for x in S]
    if sorted(map(str, names)) != sorted(want) or len(set(names)) != len(names):
        raise unclear(f'its scenes are not the {len(want)} scenes of scene_list.json')
    if not all(_num(x.get('start')) for x in S):
        raise unclear('a scene has no numeric "start"')
    for x in S:
        w = want[x['scene']]
        if 'first_step' in x and x['first_step'] != w['first']:
            raise unclear(f'scene {x["scene"]}: first_step {x["first_step"]} but scene_list.json has first {w["first"]}')
        if 'steps' in x and 'steps' in w and x['steps'] != w['steps']:
            raise unclear(f'scene {x["scene"]}: steps differ from scene_list.json')
    start = np.array([float(x['start']) for x in S])
    if not ((start > 1e8) & (start < 1e11)).all():
        raise unclear('"start" is not unix time in seconds')
    if all(_num(x.get('end')) and _int(x.get('steps')) and x['steps'] > 0 for x in S):
        per = np.median([(x['end']-x['start'])/x['steps'] for x in S])
        if not .01 <= per <= 1.:
            raise unclear(f'(end - start) / steps is {per:.4g} s per step, not seconds')
    keyed = [k for k in DRIVE_KEYS if any(k in x for x in S)]
    if keyed:
        k = keyed[0]
        if len(keyed) > 1 or not all(isinstance(x.get(k), (str, int)) and not isinstance(x.get(k), bool) and str(x.get(k)).strip() for x in S):
            raise unclear(f'per-scene drive fields {keyed} are not one complete field')
        drive = [str(x[k]) for x in S]
        note = f'per-scene drive field "{k}"'
    else:
        top = d.get('drive_id')
        if not (isinstance(top, str) and top.strip().lower().startswith('none')):
            raise unclear('no per-scene drive id, and the file does not say that none exists ("drive_id")')
        drive = ['']*len(S)
        note = f'the file has no drive id (drive_id: {top!r}); scenes are joined by start time alone'
    order = sorted(range(len(S)), key=lambda i: (drive[i], start[i], str(names[i])))
    gid, cur, prev = {}, -1, None
    for i in order:                                 # one dimension: transitive joining within 60 s = break where consecutive starts differ by more
        if prev is None or drive[i] != drive[prev] or start[i]-start[prev] > gap:
            cur += 1
        gid[i], prev = cur, i
    part = lambda g: sorted(sorted(str(names[i]) for i in range(len(S)) if g[i] == v) for v in set(g.values()))
    mine = part(gid)
    info = dict(rule='scenes starting within 60 s of each other on one drive, joined transitively', drive_field=note, groups_by_rules=len(mine))
    if all(_int(x.get('drive_group')) or isinstance(x.get('drive_group'), str) for x in S):
        theirs = part({i: x['drive_group'] for i, x in enumerate(S)})
        info.update(groups_in_file=len(theirs), file_rule=d.get('rule'), same_partition_as_file=mine == theirs)
    if rule == 'file':
        if 'groups_in_file' not in info:
            raise unclear('DRIVE_GROUPS = "file" but a scene has no drive_group')
        gid = {i: x['drive_group'] for i, x in enumerate(S)}
    elif rule != 'rules':
        raise SystemExit(f'DRIVE_GROUPS must be "rules" or "file", not {rule!r}')
    first = {}
    for i in range(len(S)):
        first[gid[i]] = min(first.get(gid[i], np.inf), start[i])
    rank = {g: k+1 for k, g in enumerate(sorted(first, key=lambda g: (first[g], str(g))))}
    info.update(used=rule, groups=len(rank))
    return {str(names[i]): f'drive{rank[gid[i]]:02d}' for i in range(len(S))}, info


# ---------------------------------------------------------------- units

class Units:
    """spec: {set: {'kind': ...}} for the sets that are swapped. Kinds: paper (the paper's units, computed here), block (B), rooms (room_ids and sha256),
    scenes (DDAD, scene_list and its sha256), drives (DDAD, scene_list, scene_drives file, its sha256 and the rule), ibims (k).
    Styles: 'int' as paper_numbers.place and x8_recount.blk return (blocks as int), 'str' as c1_score.site and e28 return. Real units are strings."""

    def __init__(self, spec, npz):
        self.spec = dict(spec or {})
        z = np.load(npz)
        ds, fn = z['ds'].astype(str), z['fn'].astype(str)
        self.names = {s: fn[ds == s] for s in SWAP_SETS}
        self.info = {}
        sp = self.spec.get('NYUv2')
        if sp and sp['kind'] == 'rooms':            # RULES: integer room ids from the official labelled file (gate R0 run on ilab3)
            if sha256(sp['room_ids']) != sp['sha256']:
                raise SystemExit('the room-id file changed since gate R0 was recorded')
            ids = read_room_ids(sp['room_ids'])
            if sorted(ids) != sorted(nyu_number(f) for f in self.names['NYUv2']):
                raise SystemExit('the room-id file does not hold exactly our NYUv2 photos')
            self.rooms = {n: f'room{k:04d}' for n, k in ids.items()}
        sp = self.spec.get('DDAD')
        if sp and sp['kind'] in ('scenes', 'drives'):
            self.scenes = DdadScenes(self.names['DDAD'], sp['scene_list'], sp['scene_list_sha256'])
            self.ddad_crosscheck = scene_map_crosscheck(self.names['DDAD'], self.scenes) if os.path.abspath(sp['scene_list']) == os.path.abspath(SCENE_LIST) else None
            self.info['DDAD scenes'] = self.scenes.info
            if sp['kind'] == 'drives':
                if sha256(sp['file']) != sp['sha256']:
                    raise SystemExit('scene_drives.json changed since its sha256 was recorded')
                self.drive, self.info['DDAD drive groups'] = drive_groups(json.load(open(sp['file'])), self.scenes.scenes, rule=sp['rule'])
        sp = self.spec.get('iBims-1')
        if sp and sp['kind'] == 'ibims':
            k, nm = int(sp['k']), sorted(self.names['iBims-1'])
            self.ib_first = {f: nm[(r//k)*k] for r, f in enumerate(nm)}

    def swaps(self, s):
        return s in self.spec

    def label(self, s, name, style):
        sp = self.spec[s]
        kind = sp['kind']
        if s == 'DDAD' and kind != 'paper':
            name = DDAD_DUP.get(name, name)
        if s in ('NYUv2', 'DDAD') and kind in ('paper', 'block'):
            v = (nyu_number(name) if s == 'NYUv2' else ddad_frame(name))//(PAPER_B[s] if kind == 'paper' else int(sp['B']))
            return v if style == 'int' else str(v)
        if s == 'NYUv2' and kind == 'rooms':
            return self.rooms[nyu_number(name)]
        if s == 'DDAD' and kind == 'scenes':
            return 'scene' + self.scenes.scene(ddad_frame(name))
        if s == 'DDAD' and kind == 'drives':
            return self.drive[self.scenes.scene(ddad_frame(name))]
        if s == 'iBims-1' and kind == 'paper':
            return name
        if s == 'iBims-1' and kind == 'ibims':
            return self.ib_first[name]
        raise ValueError(f'unit {kind} for {s}')

    def summary(self):
        out = {}
        for s in self.spec:
            lab = [self.label(s, f, 'str') for f in self.names[s]]
            out[s] = {k: v for k, v in self.spec[s].items() if k not in ('room_ids', 'file', 'scene_list')}
            out[s].update(units=len(set(lab)), photos=len(lab))
            if s == 'DDAD' and self.spec[s]['kind'] in ('scenes', 'drives'):
                blocks = {}
                for f, l in zip(self.names[s], lab):
                    blocks.setdefault(ddad_frame(f)//80, set()).add(l)
                out[s]['paper_blocks_spanning_two_or_more_units'] = sum(len(v) > 1 for v in blocks.values())
                out[s]['paper_blocks'] = len(blocks)
        if self.info:
            out['info'] = self.info
        return out


def relabel_block(ds, fn, block, U):
    """e28_without_diode.read_public's place labels (counting P) recomputed from the stored file names for the swapped sets."""
    return np.array([U.label(s, f, 'str') if U.swaps(s) else b for s, f, b in zip(ds.tolist(), fn.tolist(), block.tolist())])


def relabel_table4(src, dst, U, npz, identity=False):
    """Copy of the Table 4 file with new place labels (integers: rank of the string label, as the stored file has them) for the swapped sets. Rows are matched to the
    stored file in order (as checked in TB1: the five models' errors equal those of errors_44runs.npz within 1e-6)."""
    Z = json.load(gzip.open(src, 'rt'))
    z = np.load(npz)
    runs, ds, fn = list(z['runs'].astype(str)), z['ds'].astype(str), z['fn'].astype(str)
    done = {}
    for s in SWAP_SETS:
        if not U.swaps(s):
            continue
        e = np.array(Z['sets'][s]['e'], float)
        E = z['E'][ds == s][:, [runs.index(m) for m in Z['models']]].T
        if E.shape != e.shape or not np.isfinite(E).all() or np.abs(E-e).max() > 1e-6:
            raise SystemExit(f'{s}: rows of the Table 4 file do not match errors_44runs.npz')
        u, inv = np.unique([U.label(s, f, 'str') for f in fn[ds == s]], return_inverse=True)      # the stored file codes a place by the sorted order of its string label
        new = [int(x) for x in inv]
        if identity and new != list(Z['sets'][s]['place']):
            raise SystemExit(f'{s}: identity relabel of the Table 4 file differs from the stored places')
        Z['sets'][s]['place'] = new
        done[s] = len(u)
    tmp = dst + '.part'
    with gzip.open(tmp, 'wt') as f:
        json.dump(Z, f)
    os.replace(tmp, dst)
    return done


# ---------------------------------------------------------------- the child: one program, functions replaced in memory

def install_reseed():
    """Alternate stream (RULES "Runs"): every numpy default_rng(s) becomes default_rng([*SeedSequence(s).generate_state(4), 99991])."""
    orig = np.random.default_rng
    if getattr(orig, '_pu_reseeded', False):
        return
    def default_rng(seed=None):
        if seed is None or isinstance(seed, (np.random.Generator, np.random.BitGenerator, np.random.SeedSequence)):
            return orig(seed)
        return orig([int(x) for x in np.random.SeedSequence(seed).generate_state(4)]+[SEED_EXTRA])
    default_rng._pu_reseeded = True
    np.random.default_rng = default_rng


def _same(v, w):
    return v == w and type(v) is type(w)


def wrap_place(orig, U, identity):
    def place(s, f):
        if not U.swaps(s):
            return orig(s, f)
        v = U.label(s, f, 'int')
        if identity and not _same(v, orig(s, f)):
            raise AssertionError(f'identity place differs: {s} {f!r} {v!r} {orig(s, f)!r}')
        return v
    return place


def wrap_site(orig, U, identity):
    def site(f, r):
        if not U.swaps(f):
            return orig(f, r)
        v = U.label(f, r['id'], 'str')
        if identity and not _same(v, orig(f, r)):
            raise AssertionError(f'identity site differs: {f} {r["id"]!r} {v!r} {orig(f, r)!r}')
        return v
    return site


def wrap_blk(orig, U, identity):
    def blk(f, i, g):
        if not U.swaps(f):
            return orig(f, i, g)
        v = U.label(f, i, 'int')
        if identity and not _same(v, orig(f, i, g)):
            raise AssertionError(f'identity blk differs: {f} {i!r} {v!r} {orig(f, i, g)!r}')
        return v
    return blk


def wrap_read_public(orig, U, identity, npz):
    def read_public():
        E, ds, block, pl, bad = orig()
        z = np.load(npz)
        ok = np.isfinite(z['E']).all(1)
        fn = z['fn'].astype(str)[ok]
        if len(fn) != len(ds) or not (z['ds'].astype(str)[ok] == ds).all():
            raise AssertionError('read_public rows do not match the stored file')
        new = relabel_block(ds, fn, block, U)
        if identity and not np.array_equal(new, block):
            raise AssertionError('identity read_public labels differ')
        return E, ds, new, pl, bad
    return read_public


def refit_table4(mod, tree, U, identity, log):
    """paper_numbers_3: (places, c, c_place) of the swapped sets by the program's own formulas on the (relabelled) Table 4 file."""
    Z = json.load(gzip.open(f'{tree}/{mod.X6}/odds_exposed_errors.json.gz', 'rt'))['sets']
    for s in SWAP_SETS:
        if not U.swaps(s) or s not in mod.TABLE4:
            continue
        e, p = np.array(Z[s]['e']), np.array(Z[s]['place'])
        X = np.array([[e[:2, p == j].mean(), e[2:4, p == j].mean()] for j in np.unique(p)])
        a, b = X.T
        new = (len(X), mod.c_of(a, b), mod.c_of(a-a.mean(), b-b.mean()))
        old = mod.TABLE4[s]
        same = (new[0], mod.t(new[1]), mod.t(new[2])) == (old[0], mod.t(old[1]), mod.t(old[2]))
        if identity and not same:
            raise AssertionError(f'identity TABLE4 differs for {s}: {new} {old}')
        if PN3_REFIT_TABLE4 and not identity:
            mod.TABLE4[s] = new
        print(f'pu: TABLE4 {s} paper {old[0]} places; here {new[0]} places, refit {"on" if PN3_REFIT_TABLE4 and not identity else "off"}', file=log)


def child_main(cfg_path):
    cfg = json.load(open(cfg_path))
    if cfg.get('cpu_limit_s') is not None:
        limit_cpu(cfg['cpu_limit_s'])
    tree, script = cfg['tree'], os.path.join(cfg['tree'], cfg['script'])
    os.chdir(cfg['cwd'])
    sys.path[:] = [p for p in sys.path if p and os.path.abspath(p) != HERE]
    sys.path.insert(0, os.path.dirname(script))
    for d in ('code', 'code/x12'):
        if os.path.join(tree, d) not in sys.path:
            sys.path.append(os.path.join(tree, d))
    if cfg['alt_seed']:
        install_reseed()
    npz = f'{tree}/results/dimed_errors/errors_44runs.npz'
    U = Units(cfg['units'], npz) if cfg['units'] else None
    idt, patch = cfg['identity'], cfg['patch']
    if U and 'paper_numbers' in patch:
        import paper_numbers
        paper_numbers.place = wrap_place(paper_numbers.place, U, idt)
    if U and 'c1_score' in patch:
        import c1_score
        c1_score.site = wrap_site(c1_score.site, U, idt)
    if U and 'e28' in patch:
        import e28_without_diode
        e28_without_diode.read_public = wrap_read_public(e28_without_diode.read_public, U, idt, npz)
    mod = importlib.import_module(os.path.splitext(os.path.basename(script))[0])
    for m in list(sys.modules.values()):
        f = getattr(m, '__file__', None) or ''
        if f.startswith(REPO + os.sep) and not inside(f, tree) and not inside(f, HERE):
            raise AssertionError(f'a module was imported from the repository, not the mirror: {f}')
    if os.path.realpath(mod.__file__) != os.path.realpath(script):
        raise AssertionError(f'imported {mod.__file__}, not {script}')
    if 'x8' in patch:
        mod.D, mod.B = cfg['pub'].rstrip('/')+'/', tree.rstrip('/')+'/'          # its dead path, and its repository path, pointed at the mirror
        if U and X8_SWAP_BLK:
            mod.blk = wrap_blk(mod.blk, U, idt)
    if U and 'table4' in patch:
        refit_table4(mod, tree, U, idt, sys.stderr)
    sys.argv = [script]+list(cfg['args'])
    rc = mod.main(len(sys.argv), *sys.argv)
    sys.stdout.flush()
    return 0 if rc is None else int(rc)


# ---------------------------------------------------------------- running the programs

OPTIMIZE = False   # RULES: the 9 runs use python -O (pu_run.py variant sets it), so asserts that compare with the paper-unit printed values do not stop them


def run_program(prog, tree, mp, outdir, units, alt_seed, identity, here_script, part=None):
    key = prog['key']+(f'.{part}' if part else '')
    if BUDGET:
        BUDGET.check(f'before {key}')
    fill = dict(pub=mp['pub'], dimed=mp['dimed'], out=outdir)
    args = [a.format(**fill) for a in prog['args']]+([part] if part else [])
    cfg = dict(tree=tree, script=prog['script'], cwd=tree, args=args, units=units, alt_seed=alt_seed, identity=identity, patch=prog['patch'], pub=mp['pub'],
               cpu_limit_s=BUDGET.remaining() if BUDGET else None)
    cp = f'{outdir}/.cfg.{key}.json'
    write_atomic(cp, json.dumps(cfg, indent=1))
    c0, t0 = cpu_children(), time.time()
    with open(f'{outdir}/{key}.out.txt', 'w') as o, open(f'{outdir}/{key}.err.txt', 'w') as e:
        rc = subprocess.run([PY, '-I', '-B', *(['-O'] if OPTIMIZE else []), here_script, '_child', cp], stdout=o, stderr=e, cwd=tree).returncode
    r = dict(key=key, rc=rc, seconds=round(time.time()-t0, 1), cpu=round(cpu_children()-c0, 1))
    if BUDGET and BUDGET.remaining() <= 0:
        r['stopped'] = 'CPU limit'
    return r


def run_suite(mp, tree, outdir, units, alt_seed, identity, here_script, only=None, log=print, res=None):
    """Every program in order; res (a list) receives each result as it finishes, so a CPU stop leaves the partial list to the caller."""
    os.makedirs(outdir)
    res = [] if res is None else res
    for prog in PROGRAMS:
        if only and prog['key'] not in only:
            continue
        if prog.get('parts'):
            rs = []
            for p in prog['parts']:
                rs.append(run_program(prog, tree, mp, outdir, units, alt_seed, identity, here_script, p))
                if rs[-1].get('stopped'):
                    break
            with open(f'{outdir}/{prog["key"]}.out.txt', 'w') as o:
                for p in prog['parts'][:len(rs)]:
                    o.write(open(f'{outdir}/{prog["key"]}.{p}.out.txt').read())
            r = dict(key=prog['key'], rc=max(x['rc'] for x in rs), seconds=round(sum(x['seconds'] for x in rs), 1), cpu=round(sum(x['cpu'] for x in rs), 1),
                     parts={x['key']: x['rc'] for x in rs})
            if rs[-1].get('stopped'):
                r['stopped'] = 'CPU limit'
        else:
            r = run_program(prog, tree, mp, outdir, units, alt_seed, identity, here_script)
        res.append(r)
        log(f'  {r["key"]}: exit {r["rc"]}, {r["seconds"]} s, {r["cpu"]} CPU s' + (' (CPU stop)' if r.get('stopped') else ''))
        if BUDGET:
            BUDGET.check(f'after {r["key"]}')
    return res


def clone_tree(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    subprocess.run(['cp', '-cR', src, dst], check=True)


def strip_timing(text):
    keep, gone = [], []
    for line in text.splitlines(True):
        (gone if TIMING.match(line.rstrip('\n')) else keep).append(line)
    return ''.join(keep), len(gone)


def compare_outputs(got_dir, ref, ref_is_tree=True):
    """Byte comparison of each program's stdout (and extra files), timing lines apart, with the committed files of a tree (ref_is_tree)
    or with the outputs of another run folder (same names)."""
    rows = []
    for prog in PROGRAMS:
        got = f'{got_dir}/{prog["key"]}.out.txt'
        if not os.path.exists(got):
            continue
        want = f'{ref}/{prog["committed"]}' if ref_is_tree else f'{ref}/{prog["key"]}.out.txt'
        r = dict(key=prog['key'], reference=want)
        if not os.path.exists(want):
            r.update(identical=False, missing_reference=True)
            rows.append(r)
            continue
        a, na = strip_timing(open(got, encoding='utf-8', errors='surrogateescape').read())
        b, nb = strip_timing(open(want, encoding='utf-8', errors='surrogateescape').read())
        r.update(identical=a == b, timing_lines_removed=na+nb)
        if a != b:
            la, lb = a.splitlines(), b.splitlines()
            d = [i for i in range(max(len(la), len(lb))) if i >= len(la) or i >= len(lb) or la[i] != lb[i]]
            r.update(lines_run=len(la), lines_reference=len(lb), differing_lines=len(d), first_differing_line=d[0]+1 if d else None)
        for mine, theirs in prog.get('files', {}).items():
            p, q = f'{got_dir}/{mine}', (f'{ref}/{theirs}' if ref_is_tree else f'{ref}/{mine}')
            r[f'identical_{mine}'] = os.path.exists(p) and os.path.exists(q) and open(p, 'rb').read() == open(q, 'rb').read()
        rows.append(r)
    return rows


def compare_to_committed(outdir, tree):
    rows = compare_outputs(outdir, tree, True)
    for r in rows:
        r['committed'] = os.path.relpath(r.pop('reference'), tree)
    return rows


def all_identical(rows):
    return bool(rows) and all(r['identical'] and all(v for k, v in r.items() if k.startswith('identical_')) for r in rows)


# ---------------------------------------------------------------- B* rule

def eta2(x, g):
    """Between-group share of the variance of x; groups g = 0..k-1, weighted by size (icc.py of the TB1 review)."""
    g = np.asarray(g)
    k = g.max()+1
    m = x.mean()
    n = np.bincount(g, minlength=k)
    s = np.bincount(g, weights=x, minlength=k)
    gm = np.divide(s, n, out=np.zeros(k), where=n > 0)
    return float((n*(gm-m)**2).sum()/((x-m)**2).sum())


def block_means(idx, y, B):
    """Means of y in blocks index // B (photos equal in a block) and the pair of each block, index // 2B."""
    u, inv = np.unique(idx//B, return_inverse=True)
    return np.bincount(inv, weights=y)/np.bincount(inv), np.unique(u//2, return_inverse=True)[1]


def pair_test(m, g, rng, n_perm=N_PERM):
    """eta2 of the unit means m in groups g, and its permutation p: share of the eta2 of permuted group labels >= the observed one (icc.py)."""
    e = eta2(m, g)
    perm = np.array([eta2(m, rng.permutation(g)) for _ in range(n_perm)])
    return dict(units=len(m), pairs=int(g.max()+1), eta2=e, perm_mean=float(perm.mean()), p=float(np.mean(perm >= e)))


def ladder(idx, lines, Bs, seed=LADDER_SEED, n_perm=N_PERM):
    """For every B of the ladder and each line: B-block means of the line in pairs (index // 2B). One generator default_rng(seed), used in the order B ascending, MoGe line, Uni line."""
    rng = np.random.default_rng(seed)
    rows = []
    for B in Bs:
        for name in LINES:
            rows.append(dict(B=B, line=name, **pair_test(*block_means(idx, lines[name], B), rng, n_perm)))
    return rows


def choose_bstar(rows, Bs, idx, alpha=ALPHA, min_units=MIN_UNITS):
    """Smallest B at which neither line is related (p >= alpha); the top of the ladder if none."""
    ok = [B for B in Bs if all(r['p'] >= alpha for r in rows if r['B'] == B)]
    b = ok[0] if ok else Bs[-1]
    n = len(np.unique(idx//b))
    return dict(bstar=b, qualified=bool(ok), units=n, readable=n >= min_units, note='' if n >= min_units else 'too few units')


# ---------------------------------------------------------------- positive control (descriptive)

def means_operator(lab):
    u, inv = np.unique(lab, return_inverse=True)
    A = np.zeros((len(u), len(lab)))
    A[inv, np.arange(len(lab))] = 1
    return A/A.sum(1, keepdims=True), u


def block_groups(u, B0, G):
    """Group of each B0-block (block b holds indices b B0 .. b B0 + B0 - 1) by index // G; G = 2 B0 gives the pairs of block_means."""
    return np.unique((np.asarray(u)*B0)//G, return_inverse=True)[1]


def eta2_columns(M, g):
    """eta2 of every column of M (units x plants) for groups g."""
    k = g.max()+1
    G = np.zeros((k, len(g)))
    G[g, np.arange(len(g))] = 1
    n = G.sum(1)[:, None]
    mu = M.mean(0)
    gm = (G@M)/n
    return (n*(gm-mu)**2).sum(0)/((M-mu)**2).sum(0)


def blocks_eta(X, idx, B0, G):
    """eta2 of the B0-block means of each column of X (photos x plants) in groups index // G."""
    A, u = means_operator(idx//B0)
    return eta2_columns(A@X, block_groups(u, B0, G))


def measured_eta(idx, lines, B0, Gs):
    """RULES: the measured values = mean over the two lines of eta2 of the paper's B0-block means in groups index // G, for each G of Gs."""
    per = {}
    for n, y in lines.items():
        u, inv = np.unique(idx//B0, return_inverse=True)
        m = np.bincount(inv, weights=y)/np.bincount(inv)
        per[n] = [eta2(m, block_groups(u, B0, G)) for G in Gs]
    return dict(per_line=per, targets=[float(np.mean([per[n][k] for n in per])) for k in range(len(Gs))], groups=[f'index // {G}' for G in Gs], block=B0)


def plant_parts(real_lab, coarse_lab, n_plants=N_PLANTS, seed=PLANT_SEED):
    """The three parts of the plant per photo x plant, each standard normal: room or scene part, coarse part, photo noise.
    One generator default_rng(seed), drawn in that order (rooms or scenes in np.unique order, then coarse groups, then photos)."""
    rng = np.random.default_rng(seed)
    ru, rinv = np.unique(real_lab, return_inverse=True)
    cu, cinv = np.unique(coarse_lab, return_inverse=True)
    Zr = rng.standard_normal((len(ru), n_plants))
    Zc = rng.standard_normal((len(cu), n_plants))
    Zp = rng.standard_normal((len(real_lab), n_plants))
    return [Zr[rinv], Zc[cinv], Zp], dict(real_units=len(ru), coarse_units=len(cu), photos=len(real_lab), plants=n_plants,
                                          generator=f'default_rng({seed}): real units, coarse units, photos')


def weights(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.sqrt(np.stack([a, b, np.clip(1-a-b, 0, None)], -1))


def quad_forms(Ms, g):
    """Ms: the parts' block means (units x plants each); g: group of each unit. Between-group and total sums of squares per plant as
    quadratic forms in the parts' weights w: SS = w' Q w, Q plants x 3 x 3 (exact, as eta2_columns of the weighted sum)."""
    k = g.max()+1
    G = np.zeros((k, len(g)))
    G[g, np.arange(len(g))] = 1
    n = G.sum(1)
    T = np.array([M-M.mean(0) for M in Ms])
    B = np.array([np.sqrt(n)[:, None]*((G@M)/n[:, None]-M.mean(0)) for M in Ms])
    return np.einsum('kuj,luj->jkl', B, B), np.einsum('kuj,luj->jkl', T, T)


def mean_eta_grid(W, Qb, Qt):
    """Mean over plants of eta2 at every weight row of W (points x 3)."""
    WW = (W[:, :, None]*W[:, None, :]).reshape(len(W), -1)
    with np.errstate(invalid='ignore', divide='ignore'):
        return (WW@Qb.reshape(len(Qb), -1).T/(WW@Qt.reshape(len(Qt), -1).T)).mean(1)


def simplex(step, a_lo=0., a_hi=1., b_lo=0., b_hi=1.):
    a = np.arange(round(max(a_lo, 0.)/step), round(min(a_hi, 1.)/step)+1)*step
    b = np.arange(round(max(b_lo, 0.)/step), round(min(b_hi, 1.)/step)+1)*step
    A, B = np.meshgrid(a, b, indexing='ij')
    k = (A+B <= 1+1e-12) & (A >= -1e-12) & (B >= -1e-12)
    return A[k], B[k]


def calibrate_two(Ms, groups, targets, tol=ETA_TOL):
    """Shares (a: room or scene part, b: coarse part; photo noise 1 - a - b) such that the mean over plants of eta2 matches every target, each within tol.
    Search: the simplex on a .01 grid, then a .0005 grid within .01 of the best point; best = smallest largest miss, then smallest sum of squared
    misses, then the first in grid order. When no point is within tol for both, the closest pair is used and the miss is reported."""
    Q = [quad_forms(Ms, g) for g in groups]
    t = np.array(targets, float)
    def best(A, B):
        m = np.stack([mean_eta_grid(weights(A, B), *q) for q in Q], 1)
        d = m-t
        worst, ss = np.abs(d).max(1), (d*d).sum(1)
        worst, ss = np.where(np.isfinite(worst), worst, np.inf), np.where(np.isfinite(ss), ss, np.inf)
        i = int(np.lexsort((np.arange(len(A)), ss, worst))[0])
        return float(A[i]), float(B[i]), m[i]
    a, b, _ = best(*simplex(GRID_COARSE))
    a, b, m = best(*simplex(GRID_FINE, a-GRID_FINE_HALF, a+GRID_FINE_HALF, b-GRID_FINE_HALF, b+GRID_FINE_HALF))
    miss = m-t
    within = [bool(abs(x) <= tol) for x in miss]
    return dict(shares={'room_or_scene': a, 'coarse': b, 'photo': max(0., 1-a-b)}, targets=t.tolist(), mean_eta2=m.tolist(), miss=miss.tolist(),
                within_tol=within, matched=all(within), tol=tol,
                note='' if all(within) else 'both values could not be matched within .03: the closest pair is used and the miss is reported',
                search=f'simplex grid {GRID_COARSE}, then {GRID_FINE} within {GRID_FINE_HALF} of the best; closest = smallest largest miss, then squared misses')


def draws(n, set_index, m=DRAWS):
    """The redraw weights of e28_without_diode.means for a set with n places: row 0 = ones, then multinomial redraws, generator [SEED, set_index]."""
    return np.vstack([np.ones(n), np.random.default_rng([SEED, set_index]).multinomial(n, np.full(n, 1/n), m)])


def place_mean_draws(X, lab, set_index, m=DRAWS):
    """Place-equal mean of each column of X with draws: as e28_without_diode.means(..., photos=False) for one set (places sorted by np.unique)."""
    A, u = means_operator(lab)
    return draws(len(u), set_index, m)@(A@X)/len(u)


def coverage(X, lab, set_index, level=CONTROL_LEVEL, m=DRAWS):
    D = place_mean_draws(X, lab, set_index, m)[1:]
    lo, hi = np.percentile(D, [50*(1-level), 50*(1+level)], 0)
    c = (lo <= 0) & (hi >= 0)
    return dict(units=len(np.unique(lab)), coverage=float(c.mean()), covered=int(c.sum()), plants=len(c))


def unit_word(cov, units, cover_min=COVER_MIN, min_units=MIN_UNITS):
    """RULES: "covers" at >= 85% coverage, "too fine" below; with under 10 units also "too few units"."""
    return ('covers' if cov >= cover_min else 'too fine') + ('; too few units' if units < min_units else '')


def n_eff(X, paper_lab):
    """RULES (description only): N_eff = n V_indep / V_true; n = paper's places, V_indep = mean over plants of s2 / n (s2 = variance between the place
    means, ddof 1), V_true = variance across plants (ddof 1) of the place-equal mean."""
    A, u = means_operator(paper_lab)
    P = A@X
    n = len(u)
    v_ind = float((P.var(0, ddof=1)/n).mean())
    v_true = float(P.mean(0).var(ddof=1))
    return dict(n=n, V_indep=v_ind, V_true=v_true, N_eff=n*v_ind/v_true)


def control(idx, real_lab, set_name, units, targets, set_index, n_plants=N_PLANTS, seed=PLANT_SEED, check=None):
    """RULES "Positive control". idx: photo index (NYUv2 number, DDAD frame); real_lab: room or scene of each photo; units: {name: label of each photo}
    (the paper's unit first). Plant = sqrt(a) room/scene part + sqrt(b) coarse part (index // COARSE) + sqrt(1-a-b) photo noise, true mean 0;
    (a, b) calibrated to the measured eta2 values; then 90% coverage of 0 per unit (10,000 multinomial redraws as e28.means) and N_eff at the paper's unit."""
    B0, Gs = PAPER_B[set_name], ETA_GROUPS[set_name]
    parts, plant = plant_parts(real_lab, idx//COARSE[set_name], n_plants, seed)
    A, u = means_operator(idx//B0)
    Ms = [A@P for P in parts]
    cal = calibrate_two(Ms, [block_groups(u, B0, G) for G in Gs], targets)
    if check:
        check('calibrated')
    w = weights(cal['shares']['room_or_scene'], cal['shares']['coarse'])
    X = w[0]*parts[0]+w[1]*parts[1]+w[2]*parts[2]
    cal['mean_eta2_direct'] = [float(blocks_eta(X, idx, B0, G).mean()) for G in Gs]
    cov = {}
    for k, lab in units.items():
        cov[k] = coverage(X, lab, set_index)
        cov[k]['word'] = unit_word(cov[k]['coverage'], cov[k]['units'])
        if check:
            check(f'coverage {k}')
    ne = n_eff(X, idx//B0)
    ne['sentence'] = f'under the measured relatedness, {set_name} behaves like about {ne["N_eff"]:.0f} independent places (description only; the paper redraws {ne["n"]})'
    plant.update(coarse=f'index // {COARSE[set_name]}', true_mean=0)
    return dict(plant=plant, calibration=cal, coverage=cov, n_eff=ne, level=CONTROL_LEVEL, draws=DRAWS, draw_seed=f'[{SEED}, {set_index}] as e28_without_diode.means')


# ---------------------------------------------------------------- flips

NUM = r'[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?|nan|inf'
MASK = re.compile(NUM)
IV2 = re.compile(r'\[\s*(' + NUM + r')\s*,\s*(' + NUM + r')\s*\]')
IV3 = re.compile(r'\[\s*(' + NUM + r')\s*,\s*(' + NUM + r')\s*,\s*(' + NUM + r')\s*\]')


def mask(line):
    return MASK.sub('#', line)


def intervals(line, program):
    """Printed intervals [a, b] of a line as (start, a, b). c1_score prints [point, low, high] lists: those count with (low, high), except the 'per seed' list."""
    out = [(m.start(), m.group(1), m.group(2)) for m in IV2.finditer(line)]
    if program == 'c1_score':
        for m in IV3.finditer(line):
            if not line[:m.start()].rstrip().endswith('per seed'):
                out.append((m.start(), m.group(2), m.group(3)))
    return sorted(out)


def classify(a, b):
    a, b = float(a), float(b)
    if np.isnan(a) or np.isnan(b):
        return 'undefined'
    return 'above 0' if a > 0 else 'below 0' if b < 0 else 'includes 0'


def line_map(base, other):
    """Alignment of two outputs' lines after masking numbers (difflib, no junk heuristic): lines in equal stretches are aligned; lines of a replaced
    stretch are paired in order up to the shorter side and are "not aligned"; the rest have no counterpart.
    Returns ({base line: (other line, aligned)}, [other lines without a base counterpart])."""
    mb, mo = [mask(x) for x in base], [mask(x) for x in other]
    pair, extra = {}, []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, mb, mo, autojunk=False).get_opcodes():
        if tag == 'equal':
            pair.update({i1+k: (j1+k, True) for k in range(i2-i1)})
        elif tag == 'replace':
            n = min(i2-i1, j2-j1)
            pair.update({i1+k: (j1+k, False) for k in range(n)})
            extra += list(range(j1+n, j2))
        elif tag == 'insert':
            extra += list(range(j1, j2))
    return pair, extra


class Mapped:
    """One run's output of one program, read at the baseline's positions."""

    def __init__(self, base_lines, text, program):
        self.lines, self.program = text.splitlines(), program
        self.pair, self.extra = line_map(base_lines, self.lines)

    def at(self, i, k, n_base):
        """Interval k of the counterpart of baseline line i: dict(a, b, cls, aligned, line) or None (no counterpart, or interval counts differ on a not-aligned line)."""
        if i not in self.pair:
            return None
        j, al = self.pair[i]
        iv = intervals(self.lines[j], self.program)
        if len(iv) != n_base or k >= len(iv):
            return None
        a, b = iv[k][1:]
        return dict(a=a, b=b, cls=classify(a, b), aligned=al, line=j)


def script_tail(script):
    return os.path.basename(script) if not script.startswith('code/x22/') else 'x22/' + os.path.basename(script)


def cites(claims, script):
    """Indices of claims whose script field names the program (its file name; x22 programs with their folder)."""
    pat = re.compile(r'(?<![\w])' + re.escape(script_tail(script)))
    return [i for i, c in enumerate(claims) if pat.search(c['script'])]


def claim_candidates(claims, script, a, b):
    """Claims of claims_map.json that cite the program and print the same interval ends (a guide for the attribution by hand, not the attribution)."""
    norm = lambda x: re.sub(r'^([-+]?)0\.', r'\1.', x.replace('\u2212', '-').lstrip('+'))
    ends = f'[{norm(a)}, {norm(b)}]'
    cite = cites(claims, script)
    hit = [i for i in cite if ends in re.sub(r'(?<![\d.])0\.', '.', claims[i]['value_and_interval'].replace('\u2212', '-'))]
    return ('match: ' + '; '.join(f'#{i} {claims[i]["n_number"]}' for i in hit)) if hit else f'no end match; {len(cite)} claims cite {script_tail(script)}'


FLIP_RULE = {'seed': 'seed', 'real': 'pair', 'real_seed': 'control', 'x2': 'seed_edge', 'x4': 'seed_edge', 'bstar': 'seed_edge',
             'ibims2': 'seed_edge', 'ibims4': 'seed_edge', 'drive': 'seed_edge'}


def iv(x):
    return f'[{x["a"]}, {x["b"]}]' if x else ''


def compare_variant(texts, variant, program, script, claims):
    """Rows of flips.csv and of not_aligned.csv for one variant and one program, and its summary. texts: {'baseline', variant, 'seed', 'real_seed'} -> output
    text (or None when that run is missing). A flip: the class of an interval differs from the baseline's at the same (aligned) position. Kinds by RULES "Flips":
    seed: Monte Carlo edge; real: counted only if real_seed and seed differ there too, else Monte Carlo edge (four intervals listed); x2, x4, bstar
    (and ibims2, ibims4, drive): Monte Carlo edge when seed also flips there. real_seed is a control of real and gives no rows of its own."""
    lb = texts['baseline'].splitlines()
    V = Mapped(lb, texts[variant], program)
    S = Mapped(lb, texts['seed'], program) if texts.get('seed') is not None and variant != 'seed' else None
    RS = Mapped(lb, texts['real_seed'], program) if texts.get('real_seed') is not None and variant == 'real' else None
    rule = FLIP_RULE[variant]
    rows, nal = [], []
    n = dict(intervals=0, unit_flips=0, monte_carlo_edges=0, not_counted=0, flips_on_not_aligned_lines=0)
    cite = cites(claims, script)
    for i, line in enumerate(lb):
        ivb = intervals(line, program)
        n['intervals'] += len(ivb)
        if i not in V.pair or not V.pair[i][1]:
            j = V.pair.get(i, (None, False))[0]
            nv = len(intervals(V.lines[j], program)) if j is not None else None
            status = ('no counterpart line in the variant' if j is None else 'no intervals' if not ivb and not nv else
                      'intervals classified (count matches)' if nv == len(ivb) else 'interval counts differ: not classified')
            nal.append(dict(variant=variant, program=program, base_line=i+1, variant_line='' if j is None else j+1, intervals_base=len(ivb),
                            intervals_variant='' if nv is None else nv, status=status, claims_citing_program=' '.join(f'#{c}' for c in cite) or 'none',
                            attribution_by_hand='', base_text=line.strip()[:200], variant_text='' if j is None else V.lines[j].strip()[:200]))
        if not rule or rule == 'control':
            continue
        for k, (_, a, b) in enumerate(ivb):
            c = classify(a, b)
            v = V.at(i, k, len(ivb))
            if v is None or v['cls'] == c:
                continue
            s = S.at(i, k, len(ivb)) if S else None
            rs = RS.at(i, k, len(ivb)) if RS else None
            if 'undefined' in (c, v['cls']):
                kind = 'class undefined (nan interval): not counted'
            elif rule == 'seed':
                kind = 'seed-only flip (Monte Carlo edge)'
            elif rule == 'pair':
                if S is None or RS is None:
                    kind = 'flip not confirmed: the seed or real_seed run is missing'
                elif s is None or rs is None:
                    kind = 'flip not confirmed: the seed pair is not readable at this position'
                elif rs['cls'] != s['cls']:
                    kind = 'unit flip (real_seed and seed differ too)'
                else:
                    kind = 'Monte Carlo edge (real_seed and seed agree)'
            else:
                if S is None:
                    kind = 'unit flip; seed run missing'
                elif s is None:
                    kind = 'unit flip; seed not readable at this position'
                elif s['cls'] != c:
                    kind = 'Monte Carlo edge (seed also flips)'
                else:
                    kind = 'unit flip'
            counted = kind.startswith('unit flip')
            n['unit_flips'] += counted
            n['monte_carlo_edges'] += kind.startswith('Monte') or kind.startswith('seed-only')
            n['not_counted'] += not counted and not (kind.startswith('Monte') or kind.startswith('seed-only'))
            n['flips_on_not_aligned_lines'] += not v['aligned']
            rows.append(dict(variant=variant, program=program, line=i+1, variant_line=v['line']+1, interval_in_line=k+1, baseline_interval=f'[{a}, {b}]', baseline_class=c,
                             variant_interval=iv(v), variant_class=v['cls'], seed_interval=iv(s), seed_class=s['cls'] if s else '',
                             real_seed_interval=iv(rs), real_seed_class=rs['cls'] if rs else '', kind=kind, counted='yes' if counted else 'no',
                             line_aligned='yes' if v['aligned'] else 'line not aligned', claims_guide=claim_candidates(claims, script, a, b),
                             attribution_by_hand='', context=line.strip()[:240]))
    for j in V.extra:
        nal.append(dict(variant=variant, program=program, base_line='', variant_line=j+1, intervals_base='', intervals_variant=len(intervals(V.lines[j], program)),
                        status='variant line with no baseline counterpart', claims_citing_program=' '.join(f'#{c}' for c in cite) or 'none', attribution_by_hand='',
                        base_text='', variant_text=V.lines[j].strip()[:200]))
    not_aligned = sum(1 for i in range(len(lb)) if i not in V.pair or not V.pair[i][1])+len(V.extra)
    role = {'seed': 'Monte Carlo control', 'real_seed': 'control of real (no rows of its own)', 'ibims2': 'negative control', 'ibims4': 'negative control'}.get(variant, 'unit run')
    summ = dict(variant=variant, program=program, role=role, status='aligned' if not not_aligned else 'not aligned', lines_base=len(lb), lines_variant=len(V.lines),
                not_aligned_lines=not_aligned, **n)
    return rows, nal, summ


FLIP_FIELDS = ['variant', 'program', 'line', 'variant_line', 'interval_in_line', 'baseline_interval', 'baseline_class', 'variant_interval', 'variant_class',
               'seed_interval', 'seed_class', 'real_seed_interval', 'real_seed_class', 'kind', 'counted', 'line_aligned', 'claims_guide', 'attribution_by_hand', 'context']
NAL_FIELDS = ['variant', 'program', 'base_line', 'variant_line', 'intervals_base', 'intervals_variant', 'status', 'claims_citing_program', 'attribution_by_hand',
              'base_text', 'variant_text']


def write_csv(path, rows, fields):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
    write_atomic(path, buf.getvalue())


# ---------------------------------------------------------------- claims that are not recounted (RULES "Not recounted")

RECOUNTED_TAILS = ('paper_numbers.py', 'paper_numbers_2.py', 'paper_numbers_3.py', 'c1_score.py', 'e28_without_diode.py', 'e28_without_diode_2.py',
                   'last_checks.py', 'diode_width.py', 'x22/judge.py', 'x22/after.py', 'x22/shared.py', 'x22/shared_after.py', 'x8_recount.py')
SINGLE_PHOTO = [r'per[- ]photo', r'\bcounting [FT]\b', r'each photo', r'stored pl\b', r'file name \(each photo']
BLOCK_PLACES = [r'//\s*8\b', r'//\s*80\b', r'\be28(?:_without_diode\.py)?:28\b', r'\bcounting P\b', r'paper_numbers\.py:(?:19|21)', r'c1_score\.py(?::22| places)',
                r"place'? field", r'odds_exposed_errors', r'judge\.py:53', r'after\.py:12', r'shared\.py:17', r'b_panel\.py', r'judge_x7/load\.py']
NOT_RUN = {'the CLAIM2 judge (uncommitted)': r'CLAIM2_RULING|uncommitted program|judge_x7', 'K50': r'x8_floor\.py|x1_trunk\.py|\bk50\(|\bK50\b',
           'X16': r'\bx16/'}
E28_C1 = r'e28[^;]*(?:\bC1\b|own run|trained network)'


def not_recounted(claims):
    """RULES "Not recounted", from claims_map.json: (a) places are single photos (by the place code; 'partly' when the place code also names the paper's blocks);
    (b) programs uncommitted or not runnable (CLAIM2 judge, K50, X16; 'partly' when a recounted program is cited too); (c) e28's three C1 lines (cited by the
    script field; claims on the same quantities cite c1_score and are listed as recounted there); and, separately, claims that cite no recounted program at all."""
    out = []
    for i, c in enumerate(claims):
        pc, sc = c.get('place_code', ''), c.get('script', '')
        rec = [t for t in RECOUNTED_TAILS if re.search(r'(?<![\w])' + re.escape(t), sc)]
        single = [p for p in SINGLE_PHOTO if re.search(p, pc)]
        block = [p for p in BLOCK_PLACES if re.search(p, pc)]
        cat = []
        if single:
            cat.append('a: single photos' + (' (partly: the place code also names the paper\'s blocks)' if block else ''))
        for name, p in NOT_RUN.items():
            if re.search(p, sc):
                cat.append(f'b: {name}' + (f' (partly: recounted programs cited too: {", ".join(rec)})' if rec else ''))
        if re.search(E28_C1, sc):
            cat.append("c: e28's C1 lines")
        if not rec and not cat:
            cat.append('cites no recounted program (none of a, b, c)')
        if cat:
            out.append(dict(index=i, n_number=c.get('n_number', ''), category='; '.join(cat), recounted_programs_cited=', '.join(rec) or 'none',
                            place_code=pc[:160], script=sc[:160]))
    c1 = [i for i, c in enumerate(claims) if re.search(r'(?<![\w])c1_score\.py', c.get('script', ''))]
    return out, c1
