"""Data loading for replicator N2_51_53_S1_S2 (D11_new). Raw per-photo stores only."""
import numpy as np, json, gzip, collections, os
RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
HERE = os.path.dirname(os.path.abspath(__file__))
SETS7 = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
SETS3 = ['ZEDD', 'RELLIS-3D', 'FIORD']
G1FILE = {'ZEDD': 'zedd', 'RELLIS-3D': 'rellis', 'FIORD': 'fiord'}

_npz = None
def npz():
    global _npz
    if _npz is None:
        z = np.load(RA + '/results/dimed_errors/errors_44runs.npz', allow_pickle=False)
        _npz = {k: z[k] for k in z.files}
    return _npz

def ddad_step(fn):
    # fn like val/000007/CAMERA_06 (possibly with suffix)
    return int(fn.split('/')[1])

def table4_place(setname, fn, pl):
    if setname == 'NYUv2':
        return str(int(fn) // 8)
    if setname == 'DDAD':
        return str(ddad_step(fn) // 80)
    return pl

def published(setname, run):
    """per-photo e of a published run on a set; returns (fn array, e array, store place label array)"""
    z = npz()
    m = z['ds'] == setname
    j = list(z['runs']).index(run)
    return z['fn'][m], z['E'][m, j], z['pl'][m]

_x22 = None
def x22():
    global _x22
    if _x22 is None:
        _x22 = [json.loads(l) for l in gzip.open(RA + '/results/x22/records.jsonl.gz')]
    return _x22

def x22_whole(setname, model, cam):
    """dict id -> (e, place) for frame W"""
    out = {}
    for r in x22():
        if r['set'] == setname and r['model'] == model and r['frame'] == 'W' and r['cam'] == cam:
            assert r['id'] not in out, ('dup', setname, model, r['id'])
            out[r['id']] = (r['e'], r['place'])
    return out

_g1 = {}
def gate1(setname, rellis_file='rellis'):
    key = (setname, rellis_file)
    if key not in _g1:
        f = rellis_file if setname == 'RELLIS-3D' else G1FILE[setname]
        _g1[key] = [json.loads(l) for l in gzip.open(RA + '/experiments/R2/gate1_records/%s.jsonl.gz' % f)]
    return _g1[key]

def gate1_arm(setname, arm, rellis_file='rellis'):
    out = {}
    for r in gate1(setname, rellis_file):
        if r['arm'] == arm:
            assert r['id'] not in out
            out[r['id']] = (r['e_med'], r['scene'])
    return out

def nyu_rooms():
    d = json.load(open('/private/tmp/claude-501/s/183973490038/scratchpad/pu1_private/nyu_room_ids.json'))
    return d

def ddad_scene_of_step():
    sl = json.load(open(RA + '/experiments/X20_ddad_second_truth/scene_list.json'))['scenes']
    firsts = sorted((s['first'], s['scene']) for s in sl)
    def f(step):
        best = None
        for fi, sc in firsts:
            if fi <= step:
                best = sc
        return best
    return f, sl

def ddad_drive_groups():
    sd = json.load(open(RA + '/experiments/X20_ddad_second_truth/scene_drives.json'))
    sc = sorted(sd['scenes'], key=lambda s: s['start'])
    grp = {}
    g = -1
    maxend = -1e18
    for s in sc:
        if s['start'] > maxend + 60.0:
            g += 1
        grp[s['scene']] = g
        maxend = max(maxend, s['end'])
    return grp, g + 1
