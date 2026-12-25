"""Claim 1: the whole order of section 5 (experiments/X6_claim1/PROTOCOL.md) and the scoring, on made-up scenes in the makers' file form, through the real command lines of RUNBOOK.md. No real photo, laser file or mask is opened. The masks and the five models are stand-ins; everything else is the code of the run.
usage: python x6_chain_test.py selftest [dir]          a small world (63 scenes on foot, 42 truck scenes, 49 ruler scenes, 4 dry-run scenes), built once, then the eight worlds side by side
       python x6_chain_test.py base <new dir> [full]   only the made-up scenes and all steps up to the ruler cells; "full" = one made-up scene for every name in the committed lists, and not one number in the scripts is changed
       python x6_chain_test.py world <dir> <name>      one world on such a base: clean, bad_ruler, unrelated, band_cut, changed_file, scenes_gone, wrong_shape, pushed. After "full" only those without a ruler of their own
The small world changes the counts of scenes and places (COUNT, SCORED) in copies of x6_tau.py and x6_table.py, and nothing else. Every limit, bar, seed and rule is the real one."""
import concurrent.futures
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

import x6_predict as predict
import x6_table as table
import x6_truth as truth

HERE = os.path.dirname(os.path.abspath(__file__)); GROUPS = f'{HERE}/../experiments/X6_claim1/groups'; FIVE = list(table.KINDS); JOBS = int(os.environ.get('X6_JOBS', min(24, os.cpu_count())))
STREETS, ROOMS, T0 = 5, 5, 1695473372698161
COUNTS = {'x6_tau.py': (('COUNT = {', "COUNT = {('trucks', 'bound'): (23, 22), ('trucks', 'printed beside'): (3, 3), ('wanderland', 'bound'): (22, 21), ('wanderland', 'printed beside'): (1, 1)}"), ('SCORED = {', "SCORED = {'trucks': 36, 'wanderland': 62}")), 'x6_table.py': (('COUNT = {', "COUNT = {'Wanderland': (63, 62), 'TruckScenes': (36, 32), 'motorway': (6, 2)}"),)}
LASERS = {'LIDAR_LEFT': ('side', [5., 1.3, 2.2], 0, 0), 'LIDAR_RIGHT': ('side', [5., -1.3, 2.2], 0, 0), 'LIDAR_TOP_FRONT': ('roof', [4.5, 0, 3.2], 25, 0), 'LIDAR_TOP_LEFT': ('roof', [4., 1.2, 3.2], 25, 60), 'LIDAR_TOP_RIGHT': ('roof', [4., -1.2, 3.2], 25, -60)}
CAMS = {'CAMERA_LEFT_FRONT': (15, 1.4), 'CAMERA_RIGHT_FRONT': (-15, -1.4)}; KT = np.array([[640, 0, 985.3], [0, 640, 466.2], [0, 0, 1]])
LENS = dict(w=3040, h=4032, fl_x=1190.5, fl_y=1190.5, cx=1528.5, cy=2001.5, k1=.03, k2=-.01, k3=.002, k4=0.); K8 = np.array([[400, 0, 400], [0, 400, 400], [0, 0, 1.]])
STAND_IN = '''"""Stand-in for models.py: knows every made-up photo by its pixels, and answers with its true depth times exp(planted error). The planted errors are its checkpoint."""
import hashlib, json, os
import numpy as np
V = os.environ['VO']; KNOWN = json.load(open(V+'/known.json'))
def get_paddings(hw, r): return (0, 0, 0, 0), hw
class Net: pass
class Model:
    def __init__(self, path): self.m = Net(); self.e = json.load(open(path))
    def predict(self, rgb, K=None):
        path, photo = KNOWN[hashlib.sha256(rgb.tobytes()).hexdigest()]; n = int(hashlib.sha256((photo+str(self.e['name'])).encode()).hexdigest()[:6], 16)/2**24; d = np.load(path)*np.float32(np.exp(self.e['e'][photo]+(0 if K is None else .002+.004*n)))
        return dict(depth=d[:, 1:] if photo == self.e['wrong'] else d, fov_x=65.)
def load(name): return Model(json.load(open(V+'/where.json'))[name])
'''


# ---- made-up scenes
def quat(R):
    return Rotation.from_matrix(R).as_quat()[[3, 0, 1, 2]].tolist()


def see(K, wh, S, R, c):
    """x6_truth.see() in strips of 16 rows, which is several times faster."""
    P = [truth.see(dict(K=[K[0], [0, K[1][1], K[1][2]-y], K[2]], wh=[wh[0], min(16, wh[1]-y)]), S, R, c) for y in range(0, wh[1], 16)]; return np.concatenate([p[0] for p in P]), np.concatenate([p[1] for p in P])


def street(i, out, part):
    """One street: the photo and the true depth of one front camera (part 0 or 1), or one turn of each of the five lasers (part 2)."""
    S = truth.street(np.random.default_rng(100+i)); r, o = truth.truck(speed=15., rate=.05); D = {}
    for c, (yaw, y) in list(CAMS.items())[part:part+1]:
        t, img = see(KT.tolist(), [1980, 943], S, Rotation.from_euler('z', yaw, degrees=True).as_matrix()@truth.LAY, [5.1, y, 2.1]); np.save(f'{out}/street{i}_{c}_wide.npy', t.astype(np.float32)); cv2.imwrite(f'{out}/street{i}_{c}.png', img)
    if part < 2:
        return
    for l, (kind, at, tilt, turn) in LASERS.items():
        p, t, _ = truth.sweep(r, o, S, kind, np.array(at), -12000, tilt, turn); s = np.linalg.norm(p, axis=1) < (200 if kind == 'side' else 35); D[l], D[l+'_t'] = p[s], t[s]
    np.savez(f'{out}/street{i}.npz', **D)


def room(i, out):
    """One room: three raw fisheye photos at full size (only the middle holds a picture), three straightened ones, the cloud and the makers' tables."""
    G = np.random.default_rng(200+i); S = truth.room(G); F = np.diag([1., -1, -1]); truth.put_ply(f'{out}/room{i}.ply', truth.sprinkle(S, 20, G)@F+[10, 1, -4]); q = LENS; x0, y0 = 720, 1360; v, u = np.mgrid[:1280, :1600]; x, y = (u+x0-q['cx'])/q['fl_x'], (v+y0-q['cy'])/q['fl_y']; h = np.hypot(x, y); a = np.linspace(0, 1.5, 3000); n = b''; J = []
    a = np.interp(h, a*(1+q['k1']*a**2+q['k2']*a**4+q['k3']*a**6), a); ray = np.stack([np.tan(a)*x/np.maximum(h, 1e-9), np.tan(a)*y/np.maximum(h, 1e-9), np.ones(h.shape)], -1)
    for j in range(3):
        c = np.array([.1*j-.1, 0, 0]); g = np.full((4032, 3040), 90, np.uint8); g[y0:y0+1280, x0:x0+1600] = np.concatenate([truth.cast(c, ray[k:k+16], S)[1] for k in range(0, 1280, 16)]).clip(0, 255); cv2.imwrite(f'{out}/room{i}_{j}.png', g); cv2.imwrite(f'{out}/room{i}_{j}_800.png', see(K8.tolist(), [800, 800], S, np.eye(3), c)[1])
        n += np.array([j], '<u4').tobytes()+np.array([0, 1., 0, 0, *(-F@(c@F+[10, 1, -4]))], '<f8').tobytes()+np.array([1], '<u4').tobytes()+f'left_{j}.jpg\0'.encode()+np.array([1], '<u8').tobytes()+bytes(24); J.append(dict(file_path=f'left/{j}.png', transform_matrix=np.eye(4).tolist(), **q))
    open(f'{out}/room{i}.bin', 'wb').write(np.array([3], '<u8').tobytes()+n); json.dump(dict(frames=J), open(f'{out}/room{i}.json', 'w'))


def stamp(img, code, x, y, s):
    """Three grey blocks that name the scene, so that no two scenes have the same photo."""
    img = img.copy()
    for k in range(3):
        img[y:y+s, x+k*s:x+(k+1)*s] = 8*(code//32**k % 32)
    return img


def half(path):
    b = open(path, 'rb').read(); os.remove(path); open(path, 'wb').write(b[:len(b)//2])


def truck_scene(q, geo, root):
    """q: scene, number, factor (of the side lasers), near (only between 5 and 10 m), short (a file that is cut off)."""
    s, i = q['scene'], q['number'] % STREETS; g = np.load(f'{geo}/street{i}.npz')
    for c in CAMS:
        cv2.imwrite(f'{root}/{s}_{c}.jpg', stamp(cv2.imread(f'{geo}/street{i}_{c}.png'), q['number'], 620, 190, 16), [cv2.IMWRITE_JPEG_QUALITY, 98])
    for l in LASERS:
        p = g[l]; d = np.linalg.norm(p, axis=1); f = 1. if 'TOP' in l else np.where((d > 5) & (d < 10) | (not q.get('near')), q.get('factor', 1.), 1.)[:, None]; truth.put_pcd(f'{root}/{s}_{l}.pcd', p*f, g[l+'_t']+T0+20_000_000*q['number'])
    if q.get('short'):
        half(f"{root}/{s}_{q['short']}")


def foot_scene(q, geo, root):
    s, i, w = q['scene'], q['number'] % ROOMS, q['stored']; d = f'{root}/data/v1/02_evaluation_ready/{s}'; [os.makedirs(f'{d}/{x}') for x in ('fisheye', 'images', 'sparse/0')]; m = 3040//w; [os.link(f'{geo}/room{i}.{a}', f'{d}/{b}') for a, b in (('ply', 'raw_pcd.ply'), ('bin', 'sparse/0/images.bin'), ('json', 'transforms.json'))]
    for j in range(3):
        g = cv2.imread(f'{geo}/room{i}_{j}.png'); g = g if m == 1 else cv2.resize(g, (w, 4032//m), interpolation=cv2.INTER_AREA); cv2.imwrite(f'{d}/fisheye/left_{j}.jpg', stamp(g, q['number'], 1100//m, 1700//m, max(8, 32//m)), [cv2.IMWRITE_JPEG_QUALITY, 98]); cv2.imwrite(f'{d}/images/left_{j}.png', stamp(cv2.imread(f'{geo}/room{i}_{j}_800.png'), q['number'], 250, 300, 10))
    if q.get('short'):
        half(f"{d}/{q['short']}")


def tables(L, out):
    """The public tables of all truck scenes. Two dozen poses, 10 ms apart, around each photo; the scenes are 20 s apart."""
    r, _ = truth.truck(speed=15., rate=.05); T = {n: [] for n in ('scene', 'sample', 'sample_data', 'ego_pose')}; cal = [(c, quat(Rotation.from_euler('z', yaw, degrees=True).as_matrix()@truth.LAY), [5.1, y, 2.1]) for c, (yaw, y) in CAMS.items()]+[(l, Rotation.from_euler('zy', [turn, tilt], degrees=True).as_quat()[[3, 0, 1, 2]].tolist(), at) for l, (_, at, tilt, turn) in LASERS.items()]
    for q in L:
        s, t = q['scene'], T0+20_000_000*q['number']; T['scene'].append(dict(token='s'+s, name=s, description='area.city')); T['sample'].append(dict(token=q['sample'], scene_token='s'+s)); T['ego_pose'] += [dict(timestamp=p[0]+t, translation=p[1:4], rotation=p[4:]) for p in r['poses']]
        T['sample_data'] += [dict(sample_token=q['sample'], calibrated_sensor_token='c'+c, filename=f"{s}_{c}.{'jpg' if c in CAMS else 'pcd'}", timestamp=t, is_key_frame=True, width=1980, height=943) for c, *_ in cal]
    T['sensor'] = [dict(token=c, channel=c) for c, *_ in cal]; T['calibrated_sensor'] = [dict(token='c'+c, sensor_token=c, translation=t, rotation=q, camera_intrinsic=KT.tolist() if c in CAMS else []) for c, q, t in cal]; os.makedirs(out); [json.dump(v, open(f'{out}/{n}.json', 'w')) for n, v in T.items()]


# ---- the lists of the small world
def small_lists(G):
    """On foot 62 groups, 18 of them with quarter-size photos only, one with two scenes. 36 truck places in 32 map cells, 6 on motorways. Ruler: 22 truck places (one with two scenes) and 3 beside, 21 groups (one with two scenes) and 1 beside. Four scenes have only a predicted stored size, one of them a wrong one."""
    J = lambda n, x: json.dump(x, open(f'{G}/{n}', 'w')); size = lambda i: 760 if i < 18 else 3040 if i > 57 else 1520; F = [dict(scene_id=f'f{i:03d}', group60=f'g{i:03d}', stored=size(i), lens=1191.57, only_quarter_size=i < 18, day_block=f'd{i//2:02d}') for i in range(62)]; J('wanderland_scored166.json', F+[dict(F[20], scene_id='f020b', stored=760)])
    J('truck_scored.json', [dict(scene=f't{i:03d}', sample=f'k{i}', area=('city', 'rural', 'terminal')[i % 3], xyz=[5000*(i % 32)+100, 5.3e6, 0]) for i in range(36)]+[dict(scene=f'm{i}', sample=f'km{i}', area='highway', xyz=[1e5*(i//3)+i, 0, 0]) for i in range(6)]); open(f'{G}/truck_dropped.txt', 'w').write('dry1  city\ndry2  rural\ndry3  city\n'); open(f'{G}/wanderland_seen.txt', 'w').write('dryfoot\n')
    R = [dict(set='trucks', scene=f'r{i:02d}', place=f'o{min(i, 21):02d}', area=('city', 'rural')[i % 2], use='bound') for i in range(23)]+[dict(set='trucks', scene=f'rm{i}', place=f'om{i}', area='motorway', use='printed beside') for i in range(3)]; J('truck_ruler_scenes.json', [dict(scene=r['scene'], sample='k'+r['scene']) for r in R])
    w = lambda i: (760, 1520, 1520)[i % 3]; Q = [dict(set='wanderland', scene=f'h{i:02d}', place=f'n{min(i, 20):02d}', area='', use='bound' if i < 22 else 'printed beside', stored=w(i) if i != 3 else 1520, lens='1191.57', stored_from='predicted' if i < 4 else 'header') for i in range(23)]; Q[22]['place'] = 'n99'
    with open(f'{G}/ruler_places.csv', 'w') as f:
        f.write('set,scene,place,area,use,stored,lens,stored_from\n'+''.join(','.join(str(r.get(k, '')) for k in ('set', 'scene', 'place', 'area', 'use', 'stored', 'lens', 'stored_from'))+'\n' for r in R+Q))
    J('wanderland_ruler50.json', [dict(scene_id=r['scene'], stored=r['stored'], stored_from=r['stored_from']) for r in Q if r['use'] == 'bound']); open(f'{G}/wanderland_extra12_photos.csv', 'w').write('scene_id,photo,raw_width\n'+''.join(f"{r['scene']},left_{j},{w(i)}\n" for i, r in enumerate(Q[:4]) for j in range(3)))


# ---- the steps, as command lines
def sh(repo, *a, vo=None, threads=2):
    p = subprocess.run([sys.executable, f'{repo}/code/{a[0]}', *map(str, a[1:])], capture_output=True, text=True, env=dict(os.environ, OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS=str(threads), PYTHONDONTWRITEBYTECODE='1', **({'VO': vo} if vo else {}))); return p.returncode, p.stdout+p.stderr


def ok(repo, *a, **k):
    c, said = sh(repo, *a, **k); assert c == 0, f"{' '.join(map(str, a))}\nexit code {c}\n{said[-3000:]}"; return said


def side(jobs, n=JOBS):
    """Functions side by side; the first error comes out."""
    with concurrent.futures.ThreadPoolExecutor(n) as x:
        return [f.result() for f in [x.submit(*j) if isinstance(j, tuple) else x.submit(j) for j in jobs]]


def corner(r):
    """The stand-in mask: something in the lower left corner moves."""
    w, h = r['wh']; m = np.full((h, w), 255, np.uint8); m[-h//8:, :w//8] = 0; return m


def base(d, size='small'):
    """Files, lists, dry run, cuts, masks, truth for all photos, ruler cells. Small: also three other sets of ruler trucks."""
    table.need(size in ('small', 'full'), 'small or full'); T = [time.time()]; os.makedirs(d); repo, geo, raw, B = f'{d}/repo/research_autonomy', f'{d}/geo', f'{d}/raw', f'{d}/base'; G = f'{repo}/experiments/X6_claim1/groups'; [os.makedirs(x) for x in (f'{repo}/code', geo, B)]; lap = lambda s: (T.append(time.time()), print(f'  {s}: {T[-1]-T[-2]:.0f} s', flush=True))
    for f in [*sorted(os.path.basename(f) for f in glob.glob(f'{HERE}/x6_*.py')), 'depth_guard.py']:
        t = open(f'{HERE}/{f}').read()
        for a, b in COUNTS.get(f, ()) if size == 'small' else ():
            assert len(re.findall(f'(?m)^{re.escape(a)}', t)) == 1; t = re.sub(f'(?m)^{re.escape(a)}.*$', lambda _: b, t)      # the whole line
        open(f'{repo}/code/{f}', 'w').write(t)
    open(f'{repo}/code/models.py', 'w').write(STAND_IN)
    if size == 'small':
        os.makedirs(G); small_lists(G)
    else:
        shutil.copytree(GROUPS, G); [os.remove(f) for f in glob.glob(f'{G}/ruler_missing.csv')+glob.glob(f'{G}/ruler_files.sha256')]
    said = ok(repo, 'x6_lists.py', 'names', f'{d}/names')
    if size == 'full':
        ok(repo, 'x6_lists.py', 'check')
    ok(repo, 'x6_lists.py', 'stored', f'{G}/wanderland_extra12_photos.csv'); N = {k: [x.split() for x in open(f'{d}/names/{k}.txt')] for k in ('trucks', 'dry_trucks', 'ruler_trucks', 'wanderland', 'dry_wanderland', 'ruler_wanderland')}
    width = {**{r['scene_id']: r['stored'] for r in json.load(open(f'{G}/wanderland_scored166.json'))}, **{x[1]: int(x[5]) for x in (l.split(',') for l in open(f'{G}/ruler_places.csv')) if x[0] == 'wanderland'}}; place = {x[1]: x[2] for x in (l.split(',') for l in open(f'{G}/ruler_places.csv'))}; P = sorted(set(place.values()))
    cars = [dict(scene=x[0], sample=(x+['k'+x[0]])[1], number=i, root='ruler_trucks' if k == 'ruler_trucks' else 'trucks') for i, (k, x) in enumerate((k, x) for k in ('trucks', 'dry_trucks', 'ruler_trucks') for x in N[k])]; feet = [dict(scene=x[0], number=i, stored=width.get(x[0], 1520), root='ruler_wanderland' if k == 'ruler_wanderland' else 'wanderland') for i, (k, x) in enumerate((k, x) for k in ('wanderland', 'dry_wanderland', 'ruler_wanderland') for x in N[k])]
    by = {q['scene']: q for q in cars+feet}; by[N['trucks'][5][0]]['short'] = 'LIDAR_LEFT.pcd'; by[N['ruler_trucks'][0][0]]['short'] = 'LIDAR_TOP_FRONT.pcd'; by[N['wanderland'][30][0]]['short'] = 'fisheye/left_1.jpg'      # three data faults, within the limits
    rul = [q for q in cars if q['root'] == 'ruler_trucks']; sign = lambda q: (-1)**P.index(place[q['scene']]); other = {} if size == 'full' else dict(bad_ruler=[dict(q, factor=np.exp(.0192*sign(q))) for q in rul], band_cut=[dict(q, factor=np.exp(.09*sign(q)), near=True) for q in rul], scenes_gone=[dict(q, short='LIDAR_LEFT.pcd') if i in (1, 2) else q for i, q in enumerate(rul)])
    with concurrent.futures.ProcessPoolExecutor(JOBS) as x:
        L = [x.submit(street, i, geo, k) for i in range(STREETS) for k in range(3)]+[x.submit(room, i, geo) for i in range(ROOMS)]; [f.result() for f in L]; lap('streets and rooms'); [os.makedirs(f'{raw}/{k}') for k in ('trucks', 'ruler_trucks', 'wanderland', 'ruler_wanderland', *other)]
        L = [x.submit(truck_scene, q, geo, f"{raw}/{q['root']}") for q in cars]+[x.submit(foot_scene, q, geo, f"{raw}/{q['root']}") for q in feet]+[x.submit(truck_scene, q, geo, f'{raw}/{k}') for k, R in other.items() for q in R]; [f.result() for f in L]
    tables(cars, f'{raw}/meta'); lap(f'{len(cars)} truck scenes, {len(feet)} scenes on foot in the makers\' form')
    # work folder: kind, root, names, folder
    W = [(k, 'trucks' if 'trucks' in k else 'wanderland', 'trucks' if 'trucks' in k else 'wanderland', f'{B}/{k}') for k in FIVE]+[(k, f'ruler_{k}', f'ruler_{k}', f'{B}/ruler_{k}') for k in ('trucks', 'wanderland')]+[(k, k, f'dry_{k}', f'{d}/dry/{k}') for k in ('trucks', 'wanderland')]+[('trucks', k, 'ruler_trucks', f'{d}/other/{k}/ruler_trucks') for k in other]
    cuts = side([(lambda k=k, r=r, n=n, w=w: ok(repo, 'x6_truth.py', 'cut', k, f'{raw}/{r}', f'{d}/names/{n}.txt', w, *[f'{raw}/meta']*('trucks' in k))) for k, r, n, w in W]); lap('cuts')
    for *_, w in W:                            # one after the other: the stand-in detector keeps a cache
        truth.put_masks(w, w.replace('/other/', '/masks_other/') if '/other/' in w else f'{os.path.dirname(w)}/masks_{os.path.basename(w)}', corner)
    M = lambda w: w.replace('/other/', '/masks_other/') if '/other/' in w else f'{os.path.dirname(w)}/masks_{os.path.basename(w)}'; lap('masks, made up'); where = lambda n: f"{G}/{dict(trucks='truck_scored.json', wanderland='wanderland_scored166.json').get(n, 'ruler_places.csv')}"
    said = side([(lambda r=r, n=n, w=w: ok(repo, 'x6_truth.py', 'truth', f'{raw}/{r}', w, M(w), where(n), f'jobs={max(2, JOBS//4)}', threads=1)) for _, r, n, w in W if n[:3] != 'dry']); lap(f"truth of {sum(len(open(w+'/truth.jsonl').readlines()) for _, _, n, w in W if n[:3] != 'dry')} photos")
    share = 8 if size == 'small' else JOBS; C = [(f'{raw}/{r}', w, M(w), f'{B}/cells' if '/other/' not in w else f'{os.path.dirname(w)}/cells', i) for _, r, n, w in W if n[:5] == 'ruler' and 'scenes_gone' not in w for i in range(1, share+1)]
    said = side([(lambda a=a, i=i: ok(repo, 'x6_tau.py', 'cells', *a, f'{i}/{share}', threads=1)) for *a, i in C]+[(lambda k=k: ok(repo, 'x6_truth.py', 'dry', f'{raw}/{k}', f'{d}/dry/{k}', f'{d}/dry/masks_{k}', f'{d}/drawings')) for k in ('trucks', 'wanderland')]); lap(f"{len(glob.glob(f'{B}/cells/*.npz'))} ruler photos measured, dry run"); [print('  dry run:', x.strip().split('\n')[0], '|', x.strip().split('\n')[-1]) for x in said[-2:]]
    os.makedirs(f'{d}/worlds'); known(d, by); lap('true depth of every scored photo, for the stand-in models'); print(f'base: {T[-1]-T[0]:.0f} s in all, {sum(len(f) for *_, f in os.walk(B))} files')


def true_map(kind, scene, j, K, wh, i, geo, out):
    """The true depth of one kind of cut, from the made-up scene itself."""
    if 'trucks' in kind:
        d = np.load(f'{geo}/street{i}_{j}_wide.npy'); x, y = (np.round(KT[:2, 2]-np.array(K)[:2, 2]).astype(int)); assert np.allclose(np.array(K)[:2, 2]+[x, y], KT[:2, 2]) and K[0][0] == 640; d = d[y:y+wh[1], x:x+wh[0]]
    else:
        d = see(K, wh, truth.room(np.random.default_rng(200+i)), np.eye(3), [.1*int(j)-.1, 0, 0])[0].astype(np.float32)
    assert d.shape == (wh[1], wh[0]); np.save(out, d)


def known(d, by):
    """SHA-256 of the pixels of every scored photo -> its true depth and its name."""
    J, X = {}, []
    for k in FIVE:
        for r in truth.rows_of(f'{d}/base/{k}/photos.jsonl'):
            j = r['channel'] if 'trucks' in k else r['id'][-1]; i = by[r['scene']]['number'] % (STREETS if 'trucks' in k else ROOMS); f = f"{d}/geo/true_{'trucks' if 'trucks' in k else 'foot'}{i}_{j}_{k}_{r['wh'][0]}.npy"; J[f] = k, r['scene'], j, r['K'], r['wh'], i, f'{d}/geo', f; X.append((f"{d}/base/{k}/{r['id']}.png", f, r['id']))
    with concurrent.futures.ProcessPoolExecutor(JOBS) as x:
        L = [x.submit(true_map, *a) for a in J.values()]; [f.result() for f in L]
    h = side([(lambda p=p: hashlib.sha256(cv2.imread(p)[:, :, ::-1].tobytes()).hexdigest()) for p, *_ in X]); assert len(set(h)) == len(h), 'two made-up photos are the same'; json.dump({a: (f, n) for a, (_, f, n) in zip(h, X)}, open(f'{d}/known.json', 'w'))


# ---- the worlds
def planted(name, L):
    """Photo -> error of the four models and FoundationGeo. Lines: sqrt(share) of a common part, the rest their own. Pushed: on foot nothing in common, but all models read quarter-size groups 10% too far."""
    g = np.random.default_rng(11); U = sorted({r['unit'] for r in L}); push = name == 'pushed'; share = 0 if name == 'unrelated' else .85; X = {}
    for u in U:
        r = next(r for r in L if r['unit'] == u); foot = r['set'] == 'Wanderland'; k, sd = (0, .04) if push and foot else (share, .1); a = g.normal(size=3); X[u] = sd*(np.sqrt(k)*a[0]+np.sqrt(1-k)*a[1:])+(.10 if push and foot and r['small'] else 0)
    return {r['photo']: X[r['unit']][[0, 0, 1, 1, 0]]+np.array([.01, -.01, .012, -.012, .02])+.004*g.normal(size=5) for r in L}, X


def tree(a, b, but=()):
    """Every file of a, linked into b. The steps write new files only; a file that is changed here is written anew."""
    for p, _, F in os.walk(a):
        os.makedirs(f'{b}/{os.path.relpath(p, a)}', exist_ok=True); [os.link(f'{p}/{f}', f'{b}/{os.path.relpath(p, a)}/{f}') for f in F if f not in but]


class Wrong(Exception):
    pass


def world(d, name):
    """The order of section 5 from the list of missing scenes to the score. Returns wanted and found."""
    d = os.path.abspath(d); t0 = time.time(); w = f'{d}/worlds/{name}'; repo, B, vo = f'{w}/repo/research_autonomy', f'{w}/base', f'{w}/vo'; X6 = f'{repo}/experiments/X6_claim1'; G = f'{X6}/groups'; table.need(not os.path.exists(w), f'{w} exists'); shutil.copytree(f'{d}/repo', f'{w}/repo'); found = []
    other = f'{d}/other/{name}'
    if os.path.isdir(other):
        [tree(x, f'{B}/{os.path.basename(x)}') for x in glob.glob(f'{d}/base/*') if os.path.basename(x) not in ('ruler_trucks', 'masks_ruler_trucks', 'cells')]; tree(f'{other}/ruler_trucks', f'{B}/ruler_trucks'); tree(f'{d}/masks_other/{name}/ruler_trucks', f'{B}/masks_ruler_trucks'); mine = f'{other}/cells'; trucks = {r['id'] for r in truth.rows_of(f'{B}/ruler_trucks/photos.jsonl')}
        if os.path.isdir(mine):                # its own truck cells, the common ones on foot
            tree(mine, f'{B}/cells'); tree(f'{d}/base/cells', f'{B}/cells', {f'{x}.npz' for x in trucks}|{os.path.basename(f) for f in glob.glob(f'{mine}/missing_*')})
        else:                                  # the lasers that are left are the common ones
            tree(f'{d}/base/cells', f'{B}/cells', {f"{q['id']}.npz" for q in truth.rows_of(f'{B}/ruler_trucks/truth.jsonl') if q.get('fault')})
    else:
        tree(f'{d}/base', B)
    G_ = lambda *a: subprocess.run(['git', '-C', f'{w}/repo', '-c', 'user.name=x', '-c', 'user.email=x', '-c', 'commit.gpgsign=false', *a], check=True, capture_output=True, text=True).stdout.strip()
    commit = lambda m: (G_('add', '-A'), G_('commit', '-q', '-m', m), G_('rev-parse', 'HEAD'))[2]; plan = lambda t: open(f'{X6}/PROTOCOL.md', 'w').write(t); G_('init', '-q'); plan('> **DRAFT, NOT REGISTERED.** made up\n'); commit('lists and code')
    run = lambda *a, **k: ok(repo, *a, vo=vo, **k)

    def stops(why, *a):
        c, said = sh(repo, *a, vo=vo)
        if c == 0 or why not in said:
            raise Wrong(f"{a[0]} {a[1]} did not stop with \"{why}\": exit code {c}, {said[-600:]}")
        return next(x for x in said.split('\n') if why in x).strip()[:300]
    tau = ('x6_tau.py', 'tau', f'{B}/cells', f'{w}/photos.jsonl', f'{B}/trucks', f'{B}/wanderland'); run('x6_lists.py', 'missing', f'{B}/cells', *(f'{B}/{x}' for x in ('trucks', 'wanderland', 'ruler_trucks', 'ruler_wanderland'))); run('x6_table.py', 'list', f'{w}/photos.jsonl', *(f'{k}={B}/{k}' for k in FIVE))
    if name == 'clean':
        stops('run "hashes"', *tau)
    run('x6_tau.py', 'hashes', B); commit('hashes and missing scenes')
    if name == 'changed_file':                 # one number of one truth line, after the hashes
        f = f'{B}/wanderland/truth.jsonl'; t = open(f).read(); os.remove(f); open(f, 'w').write(re.sub(r'"cells": (\d+)', lambda m: f'"cells": {int(m[1])+1}', t, count=1)); found.append(stops('files are new, gone or not those of', *tau)); assert not os.path.exists(f'{X6}/ruler_tau.json'); return 'x6_tau.py tau stops, nothing is measured', found, True, t0
    if name == 'scenes_gone':
        found.append(stops('counted scenes of TruckScenes are missing', *tau)); assert not os.path.exists(f'{X6}/ruler_tau.json'); return 'x6_tau.py tau stops, nothing is measured', found, True, t0
    said = run(*tau); R = json.load(open(f'{X6}/ruler_tau.json')); s = R['sets']; say = lambda k: f"{k} {s[k]['tau_total'] if s[k]['tau_total'] is None else round(s[k]['tau_total'], 4)} / {s[k]['tau_place'] if s[k]['tau_place'] is None else round(s[k]['tau_place'], 4)}, n {s[k]['n']}, cut {s[k]['bands_cut'] or 'none'}"; found.append(f"{R['verdict']}: tau_total / tau_place {say('trucks')}; {say('wanderland')}; missing {len(R['missing_scenes'])} ruler and {len(R['missing_scored_scenes'])} scored scenes")
    stops('the ruler error is measured once', *tau); commit('ruler error'); cut = lambda k: ('x6_tau.py', 'bands', f'{B}/{k}', f'{w}/bands/{k}'); os.makedirs(f'{w}/bands'); K = [f'{k}={w}/bands/{k},{B}/{k}' for k in FIVE]; T, H, S, out = f'{w}/table.jsonl', f'{w}/hashes.json', f'{X6}/slots.json', f'{w}/predictions'
    model = fake_models(d, w, name, B, G); photos = [r for r in truth.rows_of(f'{w}/photos.jsonl')]
    if name == 'bad_ruler':
        run('x6_predict.py', 'hashes', H); found += [stops('NO RUN', *cut('trucks')), stops('No such file', 'x6_predict.py', 'slots', S, '2027-01-31', T, f'{X6}/ruler_tau.json', H)]; table.put(T+'.slots.json', [{}]); found.append(stops('NO RUN', 'x6_predict.py', 'slots', S, '2027-01-31', T, f'{X6}/ruler_tau.json', H)); return 'NO RUN, because tau_total of the trucks is above .025; no bands, no slots, no prediction', found, R['verdict'] == 'NO RUN' and s['trucks']['tau_total'] > .025 and s['wanderland']['tau_total'] < .025 and all(v is None for x in R['slots'].values() for v in x.values()), t0
    if R['verdict'] != 'RUN ALLOWED':
        raise Wrong(said[-1500:])
    side([(lambda k=k: run(*cut(k))) for k in FIVE]); run('x6_table.py', 'make', T, *K); run('x6_predict.py', 'hashes', H); run('x6_predict.py', 'slots', S, '2027-01-31', T, f'{X6}/ruler_tau.json', H); C = json.load(open(S)); one = lambda c, m: ('x6_predict.py', 'run', c, S, T, out, m, *K); c = commit('not registered yet')
    if name == 'clean':                        # the gate: without the word, and with a slot left
        stops('does not carry the word REGISTERED', *one(c, 'moge2')); plan('> **REGISTERED 2027-01-31.**\ntau: SLOT\n'); stops('still has 1 SLOTs', *one(commit('a slot left'), 'moge2')); stops('join" comes first', 'x6_score.py', 'score', S, T, f'{out}/predictions.jsonl', f'{w}/score.json'); assert not os.path.exists(f'{w}/score.json')
    plan('> **REGISTERED 2027-01-31.** made up\n'+'\n'.join(f'{m}: {h}' for m, h in C['hashes'].items())+f"\ntable {C['table_sha256']}\nruler {C['tau_sha256']}\n"); c = commit('registered')
    if name == 'clean':                        # slots changed by hand after the commit
        t = open(S).read(); open(S, 'w').write(t.replace('2027-01-31', '2027-02-01')); stops('slots.json here is not the one of the commit', *one(c, 'moge2')); open(S, 'w').write(t); assert not os.path.exists(out)
    L = side([(lambda m=m: sh(repo, *one(c, m), vo=vo)) for m in predict.MODELS]); bad = {m: x for m, (e, x) in zip(predict.MODELS, L) if e}
    if name == 'wrong_shape':
        x = bad.get('unik3d', ''); x = x.strip().split('\n')[-1]; found += [x, stops('unik3d: ', 'x6_predict.py', 'join', T, out, *K)]; n = found[-1]; stops('join" comes first', 'x6_score.py', 'score', S, T, f'{out}/predictions.jsonl', f'{w}/score.json'); return 'the run of unik3d stops and names model, photo and both shapes; join refuses; no score', found, set(bad) == {'unik3d'} and 'wrong shape' in x and model['wrong'] in x and 'unik3d' in x and 'predictions are missing' in n and not os.path.exists(f'{w}/score.json'), t0
    if bad:
        raise Wrong(str({m: x[-700:] for m, x in bad.items()}))
    run('x6_predict.py', 'join', T, out, *K); said = run('x6_score.py', 'score', S, T, f'{out}/predictions.jsonl', f'{w}/score.json'); o = json.load(open(f'{w}/score.json')); stops('there is no second run', 'x6_score.py', 'score', S, T, f'{out}/predictions.jsonl', f'{w}/score.json')
    # do the planted errors come out? per photo, and c and c_place counted again from the planted ones
    E = {(r['photo'], r['model'], r['input']): r['e'] for r in table.rows_of(f'{out}/predictions.jsonl')}; off = np.array([abs(e-model['e'][p][predict.MODELS.index(m)]) for (p, m, i), e in E.items() if e is not None and i in ('main', 'wide', 'straightened')]); again = {}
    for q in ('Wanderland', 'TruckScenes'):
        A = {}
        for r in table.rows_of(T):
            if r['set'] == q and r['input'] == 'cut' and r['truth'] and not r['motorway']:
                A.setdefault(r['unit'], {}).setdefault(r['scene'], []).append(model['e'][r['photo']])
        x = np.array([np.mean([np.mean(v, 0) for v in u.values()], 0) for u in A.values()]); a, b = x[:, :2].mean(1), x[:, 2:4].mean(1); again[q] = 2*np.mean(a*b)/np.mean(a*a+b*b), 2*np.mean((a-a.mean())*(b-b.mean()))/(a.var()+b.var())
    near = max(abs(o['sets'][q]['main'][k][0]-v) for q, x in again.items() for k, v in zip(('c', 'c_place'), x)); F, Z = (o['sets'][q] for q in ('Wanderland', 'TruckScenes')); before = F['report_only']['marks as measured, before levelling']
    found += [f"{o['overall']}; on foot {F['verdict']} (marks {F['marks_held']}, before levelling {before}), trucks {Z['verdict']} (marks {Z['marks_held']})", f"photos {F['photos']} and {Z['photos']}, places {F['places']} and {Z['places']}, draw units {F['draw_units']} and {Z['draw_units']}", f'error of a photo against the planted one: median {np.median(off):.4f}, largest {off.max():.4f}; c and c_place against a recount: {near:.4f}']; right = np.median(off) < .003 and near < .02
    want, good = {'clean': ('a pass on both sets', o['overall'] == 'PASS'), 'unrelated': ('refuted or not shown', o['overall'] in ('REFUTED', 'NOT SHOWN') and 'pass' not in (F['verdict'], Z['verdict'])), 'band_cut': ('5-10 m cut on trucks (2-5 m is empty in every world), then a pass that names the distances left', o['overall'] == 'PASS' and s['trucks']['bands_cut'] == ['2-5', '5-10'] and 'only 10 to 80 m' in o['sentence'] and all(r['cut'] == ['2-5', '5-10'] and r['bands']['5-10'] == 0 for r in table.rows_of(T) if r['set'] == 'TruckScenes' and r['bands'])),
                  'pushed': ('on foot all marks hold before levelling and not after: not shown', F['verdict'] == 'not shown' and before == ['M1', 'M2', 'M3'] and len(F['marks_held']) < 3 and Z['verdict'] == 'pass')}[name]
    return want, found, bool(good and right), t0


def fake_models(d, w, name, B, G):
    """The checkpoint and code folders that x6_predict.py hashes. The checkpoint of a stand-in is its list of planted errors."""
    vo = f'{w}/vo'; small = {r['group60'] for r in json.load(open(f'{G}/wanderland_scored166.json')) if r['only_quarter_size']}; L = [dict(r, small=r['unit'] in small) for r in table.rows_of(f'{w}/photos.jsonl')]; e, X = planted(name, L); have = {r['photo'] for r in L}; at = {}
    more = {r['id']: r['scene'] for k in FIVE for r in truth.rows_of(f'{B}/{k}/photos.jsonl')}; of = {r['scene']: r for r in L}; e.update({p: X[of[s]['unit']][[0, 0, 1, 1, 0]]+np.array([.01, -.01, .012, -.012, .02]) for p, s in more.items() if p not in have and s in of}); wrong = sorted(have)[7] if name == 'wrong_shape' else None      # a photo that lacks its 65-degree cut may still have the other forms
    for j, m in enumerate(predict.MODELS):
        r, pat, dirs = predict.WHERE[m]; s = f"{vo}/weights/hf/hub/models--{r.replace('/', '--')}/snapshots/1"; os.makedirs(s); at[m] = f"{s}/{'model.pt' if pat == '*.pt' else 'config.json'}"; json.dump(dict(name=m, e={p: float(x[j]) for p, x in e.items()}, wrong=wrong if m == 'unik3d' else None), open(at[m], 'w'))
        if pat != '*.pt':
            open(f'{s}/model.safetensors', 'w').write(m)
        for x in dirs:
            os.makedirs(f'{vo}/code/{x}', exist_ok=True); open(f'{vo}/code/{x}/a.py', 'w').write('# made up\n')
    json.dump(at, open(f'{vo}/where.json', 'w')); os.link(f'{d}/known.json', f'{vo}/known.json'); return dict(e=e, wrong=wrong)


WORLDS = ('clean', 'bad_ruler', 'unrelated', 'band_cut', 'changed_file', 'scenes_gone', 'wrong_shape', 'pushed')


def tell(d, name):
    table.need(name in WORLDS and os.path.isdir(f'{d}/base'), f'worlds: {", ".join(WORLDS)}, on a finished base')
    try:
        want, found, good, t0 = world(d, name)
    except Wrong as x:
        print(f'WRONG {name}: {x}'); return 1
    print(f"{'ok   ' if good else 'WRONG'} {name}, {time.time()-t0:.0f} s | wanted: {want}\n"+'\n'.join(f'        found: {x}' for x in found)); return int(not good)


def selftest(d=None):
    if d is None:
        with tempfile.TemporaryDirectory() as t:
            return selftest(f'{t}/chain')
    t0 = time.time(); base(d); J = [(n, subprocess.Popen([sys.executable, os.path.abspath(__file__), 'world', d, n], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=dict(os.environ, OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2'))) for n in WORLDS]; L = [(n, p.communicate()[0], p.returncode) for n, p in J]; [print(x, end='') for _, x, _ in L]; bad = [n for n, _, c in L if c]; print(f"worlds {len(L)}, wrong: {', '.join(bad) or 'none'}; {time.time()-t0:.0f} s in all"); return int(bool(bad))


def main(argc: int, *argv: str) -> int:
    a = argv[1:]; f = {'selftest': (selftest, 0, 1), 'base': (base, 1, 2), 'world': (tell, 2, 2)}.get(a[0] if a else ''); table.need(f and f[1] <= len(a)-1 <= f[2], 'see the usage lines at the top of this file'); return f[0](*a[1:]) or 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
