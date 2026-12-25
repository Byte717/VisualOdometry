"""Per-photo comparisons of S8: our runs against the published per-photo errors of [1], and
TUM-Ref uncut against cut. All values are ln units. 'Middle photo' = median over photos."""
import gzip
import json
import os
import collections
import numpy as np

HERE = os.environ['TWIN_BUNDLE']
OUT = os.environ['TWIN_OUT']
RA = os.environ['TWIN_ROOT'] + '/research_autonomy'
RR = os.environ['TWIN_ROOT'] + '/research_reset'


def pub():
    z = np.load(RA + '/results/dimed_errors/errors_44runs.npz', allow_pickle=False)
    runs = [str(r) for r in z['runs']]
    E = z['E']
    idx = {(str(s), str(f)): i for i, (s, f) in enumerate(zip(z['ds'], z['fn']))}
    return E, runs, idx


def stats(d):
    d = np.asarray(d, float)
    return dict(n=int(d.size), med_abs=float(np.median(np.abs(d))), abs_med=float(abs(np.median(d))),
                med_signed=float(np.median(d)), max_abs=float(np.max(np.abs(d))))


def main(argc: int, *argv: str) -> int:
    E, runs, idx = pub()
    col = {r: j for j, r in enumerate(runs)}
    out = {}

    # 1. older MoGe-2 runs on the loader's cut photos at our older size (data/mb), camera unknown
    sets = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
    mb = {}
    pool = {}
    for s in sets:
        R = [json.loads(l) for l in open(f'{HERE}/ilab/mb/{s}/moge2.jsonl')]
        for pubrun in ['moge2', 'moge2_vitl_normal']:
            d = [r['e_med'] - E[idx[(s, r['id'])], col[pubrun]] for r in R if r['reg'] == 'U']
            mb[(s, pubrun)] = stats(d)
            pool[(s, pubrun)] = np.abs(np.asarray(d, float))
    out['mb_pooled_med_abs'] = {k: float(np.median(np.concatenate([pool[(s, 'moge2')] for s in v])))
                                for k, v in (('four', ['NYUv2', 'KITTI', 'iBims-1', 'DIODE']),
                                             ('three', ['ETH3D', 'DDAD', 'HAMMER']))}
    out['mb_moge2_vs_pub'] = {f'{s}|{p}': v for (s, p), v in mb.items()}

    # 2. KITTI 40 photos of Table S6: older uncut run of MoGe-2 (normals version), camera unknown
    coh = json.load(open(os.environ['TWIN_ROOT'] + '/DepthModelMax_Research/campaigns/v5_macos_20261216/manifests/cohort_v1.json'))
    src = {}
    for dom, v in coh['domains'].items():
        for e in v['entries']:
            src[(dom, e['index'])] = (e['source'], e['scene'])
    rec = [json.loads(l) for l in open(RR + '/experiments/E020_camera_consistency/records_moge2_vitl.jsonl')]
    dset = {'nyu': 'NYUv2', 'kitti': 'KITTI', 'eth3d': 'ETH3D', 'diode_indoor': 'DIODE', 'diode_outdoor': 'DIODE'}
    mapped = []
    for r in rec:
        dom, i = r['sample_id'].rsplit('_', 1)
        source, scene = src[(dom, int(i))]
        assert scene == r['scene'].split('/')[-1], (r['sample_id'], scene, r['scene'])
        mapped.append((dset[dom], source, r))
    kit = [(s, f, r) for s, f, r in mapped if s == 'KITTI']
    o = {}
    for pubrun in ['moge2_vitl_normal', 'moge2']:
        d = [r['full_U']['log_scale'] - E[idx[(s, f)], col[pubrun]] for s, f, r in kit]
        o[pubrun] = stats(d)
    # sign check on DIODE (loader changes nothing there)
    dio = [(s, f, r) for s, f, r in mapped if s == 'DIODE']
    x = np.array([r['full_U']['log_scale'] for s, f, r in dio])
    y = np.array([E[idx[(s, f)], col['moge2_vitl_normal']] for s, f, r in dio])
    o['diode_sign_check_corr'] = float(np.corrcoef(x, y)[0, 1])
    o['n_mapped'] = len(mapped)
    o['n_kitti'] = len(kit)
    out['kitti40_old_uncut_vs_pub'] = o

    # 3. X17: MoGe-2 (normals) on the 40 loader-cut KITTI photos, 3,600 tokens, new score
    X = [json.loads(l) for l in open(RA + '/results/x17/records.jsonl')]
    o = {}
    for cam, pubrun in [('K', 'moge2_vitl_normal_withK'), ('U', 'moge2_vitl_normal')]:
        L = [r for r in X if r['setting'] == 'L36' and r['cam'] == cam]
        d = [r['new'] - E[idx[('KITTI', r['id'])], col[pubrun]] for r in L]
        o[cam] = stats(d)
    # the same 40 ids as the old runs?
    o['same_ids_as_old_runs'] = sorted(r['id'] for r in X if r['setting'] == 'L36' and r['cam'] == 'K') == sorted(f for s, f, r in kit)
    out['x17_L36_vs_pub'] = o

    # 4. X22: five models on the loader's cut photos (every 20th photo, 179), U and K
    pubname = {'moge2': 'moge2', 'metricanything_pointmap': 'metricanything_pointmap',
               'foundationgeo': 'foundationgeo', 'unidepth_v2': 'unidepth_v2', 'unik3d': 'unik3d'}
    D = collections.defaultdict(list)
    Dset = collections.defaultdict(list)
    for l in gzip.open(RA + '/results/x22/records.jsonl.gz', 'rt'):
        r = json.loads(l)
        if r['frame'] != 'L' or r['model'] not in pubname or r['cam'] not in ('U', 'K'):
            continue
        p = pubname[r['model']] + ('_withK' if r['cam'] == 'K' else '')
        dv = r['e'] - E[idx[(r['set'], r['id'])], col[p]]
        D[(r['model'], r['cam'])].append(dv)
        Dset[(r['model'], r['cam'], r['set'])].append(dv)
    out['x22_cut_vs_pub'] = {f'{m}|{c}': stats(v) for (m, c), v in D.items()}
    out['x22_cut_vs_pub_per_set_medabs_max'] = {
        f'{m}|{c}': max(float(np.median(np.abs(v))) for (m2, c2, s), v in Dset.items() if (m2, c2) == (m, c))
        for (m, c) in D}

    # 5. TUM-Ref: our uncut runs against our cut runs, camera unknown
    o = {}
    scenes = set()
    for m in ['moge2', 'moge2_normal', 'metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d']:
        A = {r['id']: r for r in map(json.loads, open(f'{HERE}/ilab/tumref/{m}.jsonl')) if r['reg'] == 'U'}
        B = {r['id']: r for r in map(json.loads, open(f'{HERE}/ilab/tumref_eval/{m}.jsonl')) if r['reg'] == 'U'}
        assert set(A) == set(B)
        scenes |= {r['scene'] for r in A.values()} | {r['scene'] for r in B.values()}
        d = [A[k]['e_med'] - B[k]['e_med'] for k in sorted(A)]
        o[m] = stats(d)
        o[m]['fov_gt_uncut'] = float(np.median([A[k]['fov_gt'] for k in A]))
        o[m]['fov_gt_cut'] = float(np.median([B[k]['fov_gt'] for k in B]))
    o['scenes'] = sorted(scenes)
    out['tumref_uncut_vs_cut_U'] = o

    # 6. widths of the photos fed in the older runs (data/mb loader outputs)
    W = collections.defaultdict(collections.Counter)
    for r in map(json.loads, open(HERE + '/ilab/mb_shapes.jsonl')):
        W[r['set']][r['rgb.npy'][1]] += 1
    out['mb_widths'] = {s: dict(c) for s, c in W.items()}

    json.dump(out, open(OUT + '/parity.json', 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
