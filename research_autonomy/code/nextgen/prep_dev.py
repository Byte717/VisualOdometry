"""X38 (NEXTGEN) dev tier: writes the manifest that evaluate.py reads (dev:<manifest>), checks it on the cluster, and sizes it with planted power controls.
Rules: research_autonomy/code/nextgen/DEV_TIER.md. Role 'rank' = whole families no teacher listed and the student never trains on (the only sets that rank arms);
role 'report' = held-out sites of training families (reported apart, never ranked). No model is run; no depth file is opened except by `check` (on the cluster).
usage (Mac, stored records only):
  python prep_dev.py gate1 <manifest>                         ZEDD, RELLIS-3D, FIORD whole-photo panels ($VO/data/<set>/panel), the photos scored in Gate 1
  python prep_dev.py heldout <manifest>                       C1's gate and stop sites of ARKitScenes, Argoverse 2, Hypersim, TartanAir V2, MetricScenes (report only)
  python prep_dev.py power [<out json>]                       planted power controls and the projected resolution of the tier (numbers of DEV_TIER.md)
usage (cluster, after `ilab login`; reads index files and panels only):
  python prep_dev.py rawindex infinigen2|orad3d <dataset root> <panel dir>   index of a dataset kept as files (jpg + 16-bit png + json): rows name the files, nothing is copied
  python prep_dev.py family <manifest> <set> <panel dir>[,<panel dir>...] [--places=N|N1,N2,..] [--per=K] [--place=scene|<regex on id>]   a whole ranking family, sampled
                                                              by hash (N1,N2,..: that many places from each panel dir; index rows' 'alt' places -> alt_places)
  python prep_dev.py resolve <manifest> <search root>         points every 'report' set at the source panel(s) that hold its ids
  python prep_dev.py check <manifest> [--sets=a,b] [--out=<json>]   opens every listed photo on this host: files present, counts, truth share, depth range, focal,
                                                              bytes; sha256 per set -> <manifest>.check.<host>.json (sets whose files are elsewhere: present false)
  python prep_dev.py finish <manifest> <check json>...       merges the checks (host of every set and panel), completes the training exclusions, freezes: <manifest>.sha256
  python prep_dev.py summary <manifest>                       the per-family table of DEV_MANIFEST.md
  python prep_dev.py ist_check <eval dir>                     InSpaceType eval set (ilab3 /freespace/local/$USER/fresh_test/inspacetype/eval): names, pairs, PFM header, units, orientation
  python prep_dev.py inspacetype <manifest> <eval dir> <panel dir> [--place=run|h2|h1] [--per=N] [--K=fx,fy,cx,cy]   the indoor ranking set; index only, no copy
Selection by hash (never by look): places in order of sha256('x38dev:<set>:<place>'), photos in a place in order of sha256('x38dev:<id>')."""
import collections
import gzip
import hashlib
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE); RA = os.path.dirname(CODE)
G1 = dict(ZEDD='zedd', **{'RELLIS-3D': 'rellis'}, FIORD='fiord')
G1_TRUTH = dict(ZEDD='dense laser scan, z-depth; 1024 px panel made by code/prep_zedd.py (f/16, focus run 5); 4 viewed scenes removed (val_0004, 0015, 0028, 0042)',
                **{'RELLIS-3D': 'Ouster lidar, sparse (about 1% of pixels), motion-compensated by the team: $VO/data/rellis/panel (prep_rellis.py DELTA 0.0; recenter.py '
                                'of it is byte-equal to the scored $VO/data/g1/rellis, R2 hash ef85de87); panel_nocomp is the sensitivity panel'},
                FIORD='Faro scan rendered into 70-degree pinhole views cut from a calibrated fisheye; SfM scale fitted by the team to the scan (two ways, 0.4% apart, not independent)')
SRC = dict(ARKitScenes=['ark'], Argoverse2=['av2'], Hypersim=['hs'], TartanAirV2=['ta'], **{'MetricScenes-photo': ['ms1', 'ms2'], 'MetricScenes-video': ['ms1', 'ms2']})
TEACHERS = dict(ARKitScenes='all five teachers', Argoverse2='all five teachers', Hypersim='MoGe-2, MetricAnything, FoundationGeo', TartanAirV2='all five (V1 worlds, likely the same)',
                **{'MetricScenes-photo': 'MegaDepth part: MoGe-2 (not metric), UniDepthV2, UniK3D; MetricAnything inherits MoGe-2', 'MetricScenes-video': 'Stereo4D part filtered to 0.5-2x MoGe-2\'s own scale (PR:49)'})
RANK_FAMILIES = ['ZEDD', 'RELLIS-3D', 'FIORD', 'PanoInfinigen', 'Infinigen2', 'CARLA', 'ORAD-3D', 'InSpaceType']      # never trained on, never pseudo-labelled (whole families)
# Other names the same photos carry on disk (set names, panel-row families, dataset folders), and UniSIN (out of training for InSpaceType's places, DEV_TIER rule 3).
# The trainer matches family / part / source name exactly, so every spelling is listed.
EXCLUDE_ALIASES = ['Infinigen', 'FIORD-indoor', 'FIORD-outdoor', 'zedd', 'rellis', 'fiord', 'infinigen2', 'orad3d', 'inspacetype', 'UniSIN']
UNITS = dict(mm=.001, m256=1/256)          # the 'unit' field of the per-photo json of the files-kept datasets (16-bit PNG value x this = metres)
RAW = dict(infinigen2=dict(family='Infinigen2', truth='rendered planar z, exact; 16-bit PNG in mm (json unit), K from the json (600 px at 1280x720); place = generator seed '
                                                      '(rooms of one seed may be one house), alt room'),
           orad3d=dict(family='ORAD-3D', truth='Hesai lidar projected to the photo, planar z, sparse (~1% of pixels), 16-bit PNG value/256 m (json unit m256); never the '
                                                  'interpolated dense_depth; K from the json; place = recording day (from the sequence name), alt seq'))
FAMILY_TRUTH = dict(Infinigen='PanoInfinigen: rendered, exact (C1 source panel, code/prep_pi.py; C1 trained on it). Infinigen2: '+RAW['infinigen2']['truth'],
                    CARLA='rendered, exact, metres, 0 beyond 200 m (C1 source panel, code/prep_ca.py; C1 trained on it); place = town', **{'ORAD-3D': RAW['orad3d']['truth']})


def h(s): return hashlib.sha256(s.encode()).hexdigest()


def load(path): return json.load(open(path)) if os.path.exists(path) else dict(x38_dev_manifest=1, sets={}, exclude_from_training=dict(families=RANK_FAMILIES, sites={}))


def save(M, path, new):
    clash = [s for s in new if s in M['sets']]; assert not clash or '--replace' in sys.argv, f'sets already in {path}: {clash} (use --replace)'
    M['sets'].update(new); M['written'] = time.strftime('%Y-%m-%d %H:%M:%S %Z'); tmp = path+'.tmp'; json.dump(M, open(tmp, 'w'), indent=1); os.replace(tmp, path)
    for s, v in new.items(): print(f"{s}: role {v['role']}, {len(v['photos'])} photos, {len({p for _, p in v['photos']})} places", flush=True)


def gate1(path):
    """The Gate-1 photos (R2/PANEL.md) as whole photos: $VO/data/<set>/panel holds the photos before code/recenter.py made the cut panels $VO/data/g1/<set> (code/x16/cutouts.py reads them)."""
    new = {}
    for s, k in G1.items():
        R = {r['id']: r['scene'] for r in map(json.loads, gzip.open(f'{RA}/experiments/R2/gate1_records/{k}.jsonl.gz', 'rt'))}
        place = (lambda sc: sc.split('_')[0]) if s == 'RELLIS-3D' else (lambda sc: sc)              # RELLIS-3D: a drive is the place (paper 3.1; the 20 time blocks are not independent)
        new[s] = dict(role='rank', panel=f'$VO/data/{k}/panel', cut_panel=f'$VO/data/g1/{k}', truth=G1_TRUTH[s], exposure='SPENT (Gate 1, 2026-12-23); not listed by any teacher',
                      photos=[[i, place(R[i])] for i in sorted(R)], blocks={i: R[i] for i in sorted(R)} if s == 'RELLIS-3D' else None,
                      alt_places=dict(blocks={i: R[i] for i in sorted(R)}) if s == 'RELLIS-3D' else None)
    save(load(path), path, new); return 0


def heldout(path):
    """C1's gate (10%) and stop (6%) sites of the families the teachers trained on (results/r4_C1/runs/b0/gate.jsonl, full views v0). The student must not train on them."""
    G = [r for r in map(json.loads, open(f'{RA}/results/r4_C1/runs/b0/gate.jsonl')) if r['v'] == 0 and r['family'] not in ('PanoInfinigen', 'CARLA')]; new = {}; M = load(path)
    for part in sorted({r['part'] for r in G}):
        R = [r for r in G if r['part'] == part]
        new[part] = dict(role='report', panel=None, panel_candidates=[f'/freespace/local/$USER/train/src/{k}' for k in SRC[part]], family=R[0]['family'], teachers=TEACHERS[part],
                         truth='C1 source panel (code/prep_*.py)', exposure='C1 gate/stop sites: scored for C1, never trained on by our models; teachers saw the family',
                         photos=[[r['id'], r['scene']] for r in sorted(R, key=lambda r: r['id'])], roles=dict(collections.Counter(r['role'] for r in R)))
        M['exclude_from_training']['sites'][part] = sorted({r['scene'] for r in R})
    save(M, path, new); return 0


def family(path, name, dirs, places=None, per=None, key='scene'):
    """A whole ranking family from its panel(s): up to `places` places by hash, up to `per` photos each by hash. places = [n per panel dir] draws that many
    places from each dir apart (place names must then differ between dirs). Index rows may carry 'alt' {rule: place}: kept as alt_places (judge.py --regroup)."""
    D = dirs.split(','); rows = []
    for d in D: rows += [dict(r, _dir=d) for r in map(json.loads, open(f'{os.path.expandvars(d)}/index.jsonl'))]
    assert len({r['id'] for r in rows}) == len(rows), f'{name}: an id in two rows'
    pl = (lambda r: r['scene']) if key == 'scene' else (lambda r: re.search(key, r['id']).group(0)); by = collections.defaultdict(list); [by[pl(r)].append(r) for r in rows]
    rank = lambda P: sorted(P, key=lambda p: h(f'x38dev:{name}:{p}'))
    if isinstance(places, list):
        assert len(places) == len(D), (places, D); src = {p: {r['_dir'] for r in v} for p, v in by.items()}; assert all(len(v) == 1 for v in src.values()), f'{name}: a place in two dirs'
        order = [p for d, n in zip(D, places) for p in rank([p for p in by if src[p] == {d}])[:n]]
    else: order = rank(by)[:places or None]
    ph = [[r['id'], p] for p in order for r in sorted(by[p], key=lambda r: h(f"x38dev:{r['id']}"))[:per or None]]; keep = {i for i, _ in ph}
    rules = sorted({k for r in rows for k in (r.get('alt') or {})}); R = {r['id']: r for r in rows}
    alt = {u: {i: (R[i].get('alt') or {}).get(u, p) for i, p in ph} for u in rules}
    by_dir = collections.Counter(R[i]['_dir'] for i in keep); pl_dir = collections.Counter(R[i]['_dir'] for i in {p: i for i, p in ph}.values())
    new = {name: dict(role='rank', family=name, panel=D, truth=FAMILY_TRUTH.get(name, 'see DEV_TIER.md'),
                      exposure='not listed by any teacher; whole family excluded from student training and pseudo-labels', photos=ph, alt_places=alt or None,
                      selection=dict(places=places, per=per, place_key=key, places_available=len(by), photos_available=len(rows),
                                     photos_by_panel={d: by_dir[d] for d in D}, places_by_panel={d: pl_dir[d] for d in D}))}
    save(load(path), path, new); return 0


def rawindex(kind, root, panel):
    """<panel>/index.jsonl for a dataset kept as files, <root>/frames/<dir>/<stem>.{jpg,png,json} (the acquisition layout of Infinigen2 and ORAD-3D on ilab3):
    one row per complete triple, naming the files (nothing copied); depth_scale from the json unit, K from the json; planar z only.
    Places: infinigen2 = generator seed (<seed>_<n> dirs), alt room = the dir; orad3d = recording day MMDD of the sequence name ([a-z][2021_]MMDD_HHMM[_k]), alt seq."""
    rows, skip = [], collections.Counter(); base = f'{root}/frames'
    for d in sorted(x for x in os.listdir(base) if os.path.isdir(f'{base}/{x}')):
        if kind == 'infinigen2': place, alt = f"inf2_{d.rsplit('_', 1)[0]}", dict(room=f'inf2_{d}')
        else:
            m = re.fullmatch(r'[a-z](?:2021_)?(\d{4})_\d{4}(?:_\d)?', d); assert m, f'ORAD-3D sequence name {d}: not [a-z][2021_]MMDD_HHMM[_k]'; place, alt = f'day{m.group(1)}', dict(seq=d)
        for stem in sorted({f.rsplit('.', 1)[0] for f in os.listdir(f'{base}/{d}')}):
            q = {e: f'{base}/{d}/{stem}.{e}' for e in ('jpg', 'png', 'json')}
            if not all(os.path.isfile(x) for x in q.values()): skip['incomplete'] += 1; continue
            j = json.load(open(q['json']))
            if j.get('unit') not in UNITS or j.get('convention') != 'planar z': skip[f"unit {j.get('unit')}, {j.get('convention')}"] += 1; continue
            rows.append(dict(id=f'{d}/{stem}', family=RAW[kind]['family'], scene=place, rgb=anon(q['jpg']), depth=anon(q['png']), depth_scale=UNITS[j['unit']], K=j['K'], alt=alt))
    assert rows, f'{base}: no complete jpg + png + json triple'
    os.makedirs(panel, exist_ok=True); tmp = f'{panel}/index.jsonl.tmp'; open(tmp, 'w').writelines(json.dumps(r)+'\n' for r in rows); os.replace(tmp, f'{panel}/index.jsonl')
    P = collections.Counter(r['scene'] for r in rows)
    print(f'{kind}: {len(rows)} photos, {len(P)} places (photos per place min {min(P.values())}, median {int(np.median(list(P.values())))}, max {max(P.values())}), '
          f'{len({r["alt"][next(iter(alt))] for r in rows})} alt places; skipped {dict(skip)}; -> {anon(panel)}/index.jsonl', flush=True)
    return 0


def resolve(path, root):
    """Each 'report' set gets the first candidate panel whose index holds all its ids, else the candidates that hold them together (no id in two of them)."""
    M = load(path)
    for s, v in M['sets'].items():
        if v['role'] != 'report' or v.get('panel'): continue
        want = {i for i, _ in v['photos']}; have = {}
        for d in v['panel_candidates']+[anon(f'{root}/{x}') for x in sorted(os.listdir(root))]:
            p = f'{os.path.expandvars(d)}/index.jsonl'
            if d not in have and os.path.exists(p):
                have[d] = {json.loads(x)['id'] for x in open(p)} & want
                if have[d] == want: v['panel'] = d; break
        if not v.get('panel'):
            D = [d for d in v['panel_candidates'] if have.get(d)]
            if D and set().union(*(have[d] for d in D)) == want and sum(map(len, (have[d] for d in D))) == len(want): v['panel'] = D
        print(s, 'panel', v.get('panel') or f'NOT FOUND ({max(map(len, have.values()), default=0)} of {len(want)} ids in one index)', flush=True)
    json.dump(M, open(path+'.tmp', 'w'), indent=1); os.replace(path+'.tmp', path); return 0


def host(): return __import__('socket').gethostname().split('.')[0]


def photo_files(v):
    """({id: npz path or raw row with expanded paths}, [index files], {id: [files]}) of a set; raises FileNotFoundError when an index is not on this host."""
    ix, files, idx = {}, {}, []
    for d in ([v['panel']] if isinstance(v['panel'], str) else v['panel']):
        d = os.path.expandvars(d); idx.append(f'{d}/index.jsonl')
        for r in map(json.loads, filter(None, open(idx[-1]).read().split('\n'))):
            ix[r['id']] = f"{d}/{r['npz']}" if 'npz' in r else r | {k: os.path.join(d, os.path.expandvars(r[k])) for k in ('rgb', 'depth')}
    for i, _ in v['photos']:
        files[i] = [ix[i]] if isinstance(ix[i], str) else [ix[i]['rgb'], ix[i]['depth']]
    return ix, idx, files


def check(path, sets=None, out_path=None):
    """Opens every listed photo of the sets whose files are all on this host; prints and stores counts, truth share, depth range, focal, sizes and bytes per set,
    and one sha256 over the index files and listed photo files. Sets with an index or a photo file elsewhere get present false (no read).
    Rows that name their own files (InSpaceType, Infinigen2, ORAD-3D) are read by evaluate.read_raw, so with the same depth range as the evaluation."""
    M = load(path); out = {}; hn = host()
    for s, v in M['sets'].items():
        if sets and s not in sets: continue
        try: ix, idx, files = photo_files(v)
        except (FileNotFoundError, TypeError) as e: out[s] = dict(host=hn, present=False, why=f'index: {e}'); print(s, out[s], flush=True); continue
        miss = [i for i, fs in files.items() if not all(os.path.isfile(x) for x in fs)]
        if miss: out[s] = dict(host=hn, present=False, why=f'{len(miss)} of {len(files)} photos lack a file here, e.g. {miss[:2]}'); print(s, out[s], flush=True); continue
        H = hashlib.sha256(); [H.update(open(p, 'rb').read()) for p in idx]
        nbytes = sum(os.path.getsize(p) for p in idx)+sum(os.path.getsize(x) for fs in files.values() for x in fs)
        cov, med, f, size = [], [], [], collections.Counter()
        for i, _ in v['photos']:
            if isinstance(ix[i], dict):
                sys.path.insert(0, HERE); import evaluate as EV; [H.update(open(ix[i][k], 'rb').read()) for k in ('rgb', 'depth')]; rgb, d, K = EV.read_raw(ix[i])
            else: H.update(open(ix[i], 'rb').read()); z = np.load(ix[i]); rgb, d, K = z['rgb'], z['depth'], z['K']
            m = np.isfinite(d) & (d > 0); cov.append(m.mean()); med.append(float(np.median(d[m])) if m.any() else np.nan)
            f.append(float(K[0, 0])/rgb.shape[1] if K is not None else np.nan); size[(*rgb.shape[:2], *d.shape)] += 1
        fx = [float(np.nanmin(f)), float(np.nanmedian(f)), float(np.nanmax(f))] if np.isfinite(f).any() else 'no camera'
        out[s] = dict(host=hn, present=True, photos=len(v['photos']), places=len({p for _, p in v['photos']}), truth_share=[float(np.min(cov)), float(np.median(cov))],
                      median_depth=[float(np.nanmin(med)), float(np.nanmedian(med)), float(np.nanmax(med))], fx_over_width=fx, sizes_rgb_depth=[[list(k), n] for k, n in size.most_common(4)],
                      no_truth=int(sum(c == 0 for c in cov)), files=len(idx)+sum(map(len, files.values())), bytes=nbytes, sha256=H.hexdigest())
        print(s, out[s], flush=True)
    o = out_path or f'{path}.check.{hn}.json'; json.dump(out, open(o+'.tmp', 'w'), indent=1); os.replace(o+'.tmp', o); print('wrote', anon(o)); return 0


def storage(d):
    """'shared' for /common and home (every iLab host sees them), else 'node-local'."""
    d = os.path.expandvars(d); return 'node-local' if d.startswith(('/freespace/', '/tmp/', '/var/')) else 'shared'


def finish(path, checks):
    """Merges the per-host checks into the manifest and freezes it: per set check (counts, truth, sizes, sha256), host (the hosts that hold every file),
    panel_hosts {panel dir: storage and hosts}; exclude_from_training.families completed with EXCLUDE_ALIASES. Writes <manifest>.sha256 (sha256sum format)."""
    M = load(path); C = collections.defaultdict(list)
    for c in checks:
        for s, r in json.load(open(c)).items(): C[s].append(r)
    bad = []
    for s, v in M['sets'].items():
        ok = [r for r in C[s] if r.get('present')]
        if not ok: bad.append(f'{s}: no host holds every file ({[(r["host"], r.get("why")) for r in C[s]]})'); continue
        if len({r['sha256'] for r in ok}) > 1: bad.append(f'{s}: the files differ between {[r["host"] for r in ok]}'); continue
        v['check'] = {k: x for k, x in ok[0].items() if k not in ('host', 'present')}; v['host'] = sorted({r['host'] for r in ok})
        v['report_only'] = v['role'] == 'report'; v['excluded_from_training'] = 'whole family' if v['role'] == 'rank' else 'its sites (exclude_from_training.sites)'
    assert not bad, bad
    P = {}
    for s, v in M['sets'].items():
        for d in ([v['panel']] if isinstance(v['panel'], str) else v['panel']):
            P.setdefault(d, dict(storage=storage(d), sets=[], hosts=set()))['sets'].append(s); P[d]['hosts'] |= set(v['host'])
    M['panel_hosts'] = {d: dict(x, hosts=sorted(x['hosts'])) for d, x in sorted(P.items())}
    X = M['exclude_from_training']; X['families'] = list(dict.fromkeys(X['families']+RANK_FAMILIES+EXCLUDE_ALIASES))
    M['frozen'] = time.strftime('%Y-%m-%d %H:%M:%S %Z'); M['code'] = {f: hashlib.sha256(open(f'{HERE}/{f}', 'rb').read()).hexdigest() for f in ('prep_dev.py', 'evaluate.py')}
    tmp = path+'.tmp'; json.dump(M, open(tmp, 'w'), indent=1); os.replace(tmp, path); sha = hashlib.sha256(open(path, 'rb').read()).hexdigest()
    open(path+'.sha256', 'w').write(f'{sha}  {os.path.basename(path)}\n'); print('frozen', anon(path), sha); summary(path); return 0


def summary(path):
    """Per set: role, places, photos, host, truth share, median depth, camera; panel dirs with storage and hosts; the node-local files ilab3 lacks."""
    M = load(path); lines = ['| Set | Role | Places | Photos | Host of the files | Truth share (min / median) | Median depth m (min / med / max) | f/W | Size RGB, depth |', '|'+'---|'*9]
    for s, v in M['sets'].items():
        c = v.get('check') or {}; f = c.get('fx_over_width'); sz = (c.get('sizes_rgb_depth') or [[None]])[0][0]
        lines.append(f"| {s} | {v['role']} | {len({p for _, p in v['photos']})} | {len(v['photos'])} | {', '.join(v.get('host') or ['?'])} | "
                     f"{'/'.join(f'{x:.3f}' for x in c.get('truth_share', [])) or '?'} | {'/'.join(f'{x:.2f}' for x in c.get('median_depth', [])) or '?'} | "
                     f"{f if isinstance(f, str) else '/'.join(f'{x:.2f}' for x in f) if f else '?'} | {'x'.join(map(str, sz[:2]))+', '+'x'.join(map(str, sz[2:])) if sz else '?'} |")
    for d, x in (M.get('panel_hosts') or {}).items(): lines.append(f"- `{d}`: {x['storage']}, files on {', '.join(x['hosts'])}; sets {', '.join(x['sets'])}")
    loc = [(s, v['check']) for s, v in M['sets'].items() if 'ilab3' not in (v.get('host') or []) and v.get('check')]
    each = ', '.join('%s (%d files, %.2f GB)' % (s, c['files'], c['bytes']/1e9) for s, c in loc) or 'none'
    lines.append(f"- Not on ilab3 yet (X38a RUN_ORDER 1.3/1.5 copies them): {each}; total {sum(c['files'] for _, c in loc)} files, {sum(c['bytes'] for _, c in loc)/1e9:.2f} GB")
    print('\n'.join(lines)); return 0


# ---------------------------------------------------------------- InSpaceType (the indoor ranking set, DEV_TIER.md)
# The makers' InSpaceType_meta.csv (github.com/DepthComputation/InSpaceType_Benchmark, main, read 2026-12-28), run-length coded: (photos, H0, H1, H2, range bin) in id order.
# Their scripts (Unidepth/demo.py, DistDepth/demo.py) read it with pandas, whose first column becomes the index: row id = position in the sorted list of *_L.jpg (0001 = 1).
IST_META_SHA = '8f84b223dc1493ea2c17f008af31f92e539c8176dc289d636414a652c7bb27b1'
IST_RUNS = [(4,2,2,8,2), (1,1,9,23,1), (10,2,2,8,2), (5,2,2,8,1), (3,4,2,13,2), (24,4,3,11,2), (12,2,2,7,1), (4,3,6,15,2), (7,4,3,11,2), (41,2,5,14,1), (119,3,8,20,3),
            (39,3,8,21,3), (23,4,3,12,2), (6,2,2,9,1), (4,4,3,12,2), (9,4,4,13,2), (10,4,6,13,3), (3,4,3,12,3), (4,4,6,13,3), (8,4,3,12,2), (7,3,6,18,3), (38,3,4,15,3),
            (5,4,3,12,2), (49,2,5,14,1), (110,3,7,19,1), (41,1,1,1,1), (6,4,3,11,2), (8,4,4,13,2), (9,4,4,16,2), (11,4,10,24,1), (6,1,1,1,1), (7,4,4,13,3), (26,1,1,1,1),
            (12,4,3,11,2), (24,3,4,17,2), (23,1,1,1,1), (6,4,3,11,2), (5,4,4,13,1), (6,4,3,12,1), (7,1,1,25,2), (12,1,1,3,1), (5,1,1,3,2), (8,1,1,25,2), (11,1,11,25,2),
            (11,1,1,3,1), (4,1,12,27,1), (8,1,11,25,2), (20,2,2,10,1), (9,1,2,6,1), (10,2,2,10,1), (8,1,2,6,1), (43,1,11,25,2), (14,2,2,10,1), (17,1,11,25,2),
            (22,1,1,3,1), (5,1,1,3,2), (14,1,1,3,1), (7,4,3,11,1), (24,2,1,10,1), (4,1,12,27,1), (33,1,1,3,1), (12,1,2,4,1), (2,4,3,11,1), (17,1,1,5,1), (35,1,11,25,1),
            (12,1,11,4,1), (8,1,9,22,1), (3,1,9,22,2), (6,1,9,22,1), (6,1,11,4,1), (8,1,11,25,2), (1,1,11,4,2), (4,1,11,25,1), (6,1,11,4,1), (4,1,11,25,2),
            (6,1,11,25,1), (5,1,11,25,2), (2,1,11,3,1), (26,1,1,3,1), (5,1,3,3,1), (27,1,1,2,1), (34,3,7,19,1)]
IST_RANGE = (.01, 10.)     # the makers' valid truth in both scripts: .01 m < depth <= 10 m (ZED stereo: ~0.8% at 3 m, 4.2% at 15 m)
IST_TRUTH = ('ZED 2i stereo depth from the maker\'s software, metres (sample: 17 photos), kept in (.01, 10] m as the makers do; RGB = left photo NNNN_L.jpg (2208x1242 per the '
             'makers\' scripts, which resize the truth to it); camera unknown: frame W, camera U only until intrinsics are confirmed')


def ist_meta():
    """{'NNNN': (H0, H1, H2, range)} from the embedded copy; rebuilds the makers' file byte for byte and checks its sha256."""
    rows = [v for n, *v in IST_RUNS for _ in range(n)]
    text = 'H0,H1,H2,range\r\n'+''.join(f'{i},'+','.join(map(str, v))+'\r\n' for i, v in enumerate(rows, 1))
    assert hashlib.sha256(text.encode()).hexdigest() == IST_META_SHA, 'the embedded InSpaceType meta copy differs from the makers\' file'
    return {f'{i:04d}': tuple(v) for i, v in enumerate(rows, 1)}


def ist_places(meta):
    """Places by rule. The eval set names no environment or sequence (the meta file holds only the space types H0-H2 and a range bin; the 88 environments and the
    <seq_num> folders belong to the 40K full set), so environment is not derivable. Proxy 'run' (ranking): a maximal run of consecutive ids with the same (H0, H1, H2),
    74 places, median 10 photos. Sensitivity: 'h2' (the H2 type, 26 used) and 'h1' (12 types), coarser; read them with judge.py --regroup=<manifest>:h2."""
    out = dict(run={}, h2={}, h1={}); n, prev = 0, None
    for i in sorted(meta):
        t = meta[i][:3]; n += t != prev; prev = t; out['run'][i] = f'run{n:02d}'; out['h2'][i] = f'H2_{t[2]:02d}'; out['h1'][i] = f'H1_{t[1]:02d}'
    return out


def ist_files(root):
    """{'NNNN': {'rgb': path, 'depth': path}} of the makers' layout (NNNN_L.jpg + NNNN.pfm, any folder depth); also the names that fit neither."""
    files, other = collections.defaultdict(dict), []
    for d, _, fs in os.walk(root):
        for f in fs:
            m = re.fullmatch(r'(\d{4})(_L\.jpg|\.pfm)', f)
            if m: files[m.group(1)]['rgb' if m.group(2) == '_L.jpg' else 'depth'] = os.path.join(d, f)
            else: other.append(os.path.join(d, f))
    return dict(files), other


def anon(p):
    """A path as stored in a manifest: the login name replaced by $USER (evaluate.py expands it)."""
    u = os.environ.get('USER'); return p.replace(f'/{u}/', '/$USER/') if u else p


def inspacetype(path, root, panel, rule='run', K=None, per=None, need_all=True):
    """InSpaceType's evaluation set as the indoor ranking set: <panel>/index.jsonl names the makers' files (nothing is copied; on ilab3 they sit on its local disk,
    so evaluate it there). K = [fx, fy, cx, cy] in px of the RGB if confirmed, else none (frame W, camera U only). per = photos per place by hash (default all)."""
    meta = ist_meta(); P = ist_places(meta); files, other = ist_files(root); pairs = sorted(i for i, v in files.items() if len(v) == 2); half = sorted(set(files)-set(pairs))
    if need_all and (pairs != sorted(meta) or half):
        raise SystemExit(f'{root}: {len(pairs)} pairs, {len(half)} half pairs {half[:5]}, {len(other)} other files {other[:3]}; want the 1,260 pairs 0001..1260 of the makers\' meta file. Run ist_check.')
    assert set(pairs) <= set(meta), sorted(set(pairs)-set(meta))[:5]
    Km = None if K is None else [[K[0], 0., K[2]], [0., K[1], K[3]], [0., 0., 1.]]
    rows = [dict(id=i, family='InSpaceType', scene=P[rule][i], rgb=anon(files[i]['rgb']), depth=anon(files[i]['depth']), depth_min=IST_RANGE[0], depth_max=IST_RANGE[1], K=Km,
                 H0=meta[i][0], H1=meta[i][1], H2=meta[i][2], range=meta[i][3]) for i in pairs]
    os.makedirs(panel, exist_ok=True); tmp = f'{panel}/index.jsonl.tmp'; open(tmp, 'w').writelines(json.dumps(r)+'\n' for r in rows); os.replace(tmp, f'{panel}/index.jsonl')
    by = collections.defaultdict(list); [by[r['scene']].append(r['id']) for r in rows]
    ph = [[i, p] for p in sorted(by) for i in sorted(by[p], key=lambda i: h(f'x38dev:InSpaceType:{i}'))[:per or None]]; keep = {i for i, _ in ph}
    new = dict(InSpaceType=dict(role='rank', panel=anon(os.path.abspath(panel)), truth=IST_TRUTH, exposure='FRESH: never scored by us; designated indoor dev set (lead, REVIEW_PLAN_v1 3); '
                                'never trained on or pseudo-labelled, nor UniSIN', photos=ph, place_rule=rule, alt_places={r: {i: v[i] for i in sorted(keep)} for r, v in P.items()},
                                meta_sha256=IST_META_SHA, camera='unknown' if K is None else 'given', selection=dict(per=per, places_available=len(by), photos_available=len(rows))))
    save(load(path), path, new); return 0


def ist_check(root):
    """Format and units of the eval set, read only: file names, pairs, other files; for five pairs (first, last, three by hash) the photo size and EXIF focal tags,
    the PFM header, depth size and values, whether the depth is upright (edge agreement with the photo, as read vs flipped) and equality with cv2.imread(-1)."""
    from PIL import Image
    sys.path.insert(0, HERE); import evaluate as EV
    files, other = ist_files(root); pairs = sorted(i for i, v in files.items() if len(v) == 2); meta = ist_meta()
    print(f'{root}: {len(pairs)} pairs ({pairs[:2]} .. {pairs[-2:]}); half pairs {sorted(set(files)-set(pairs))[:5]}; other files {len(other)} {[os.path.relpath(o, root) for o in other[:6]]}')
    print(f'  ids equal the makers\' 0001..1260: {pairs == sorted(meta)}')
    try: import cv2
    except ImportError: cv2 = None
    for i in [pairs[0], pairs[-1]]+sorted(pairs[1:-1], key=lambda i: h(f'x38check:{i}'))[:3]:
        im = Image.open(files[i]['rgb']); ex = im.getexif(); sub = ex.get_ifd(0x8769) if ex else {}
        head = open(files[i]['depth'], 'rb').read(40).split(b'\n')[:3]; d = EV.read_pfm(files[i]['depth']); f = np.isfinite(d); v = d[f & (d > 0)]
        g = np.asarray(im.convert('L').resize(d.shape[::-1]), np.float32); e = lambda a: np.hypot(*np.gradient(a)).ravel()
        dd = np.where(f & (d > 0), np.log(np.clip(d, 1e-3, None)), np.nan); dd = np.where(np.isfinite(dd), dd, np.nanmedian(dd)); c = [float(np.corrcoef(e(g), e(x))[0, 1]) for x in (dd, dd[::-1])]
        same = 'no cv2' if cv2 is None else bool(np.array_equal(np.nan_to_num(cv2.imread(files[i]['depth'], -1), nan=-1), np.nan_to_num(d, nan=-1)))
        print(f'  {i}: rgb {im.size[0]}x{im.size[1]} {im.mode}, EXIF tags {len(ex)} (focal {sub.get(37386)}, 35 mm {sub.get(41989)}); pfm {head}; depth {d.shape[1]}x{d.shape[0]} '
              f'non-finite {1-f.mean():.3f}, <=0 {np.mean(f & (d <= 0)):.3f}, in (.01, 10] {np.mean((d > .01) & (d <= 10)):.3f}, > 10 {np.mean(d > 10):.3f}; '
              f'p1 / median / p99 {np.percentile(v, 1):.3f} / {np.median(v):.3f} / {np.percentile(v, 99):.3f}; edge agreement as read {c[0]:.2f}, flipped {c[1]:.2f}; equals cv2: {same}; type {meta.get(i)}')
    print('  expect: 1260 pairs, no other files that hold cameras or sequences (else tell Y3), depth in metres (median about 1-5), upright (as read > flipped), cv2 equal')
    return 0


# ---------------------------------------------------------------- power (stored records only)
def c1_records():
    """C1's three seeds as evaluate-style records in memory: model moge2 (C1's frozen MoGe-2, e_old) and c1_s0..2 (e_new); full views (v0). Frame 'W' is a label only:
    these are C1's inputs (cut panels for the Gate-1 sets, training views of at most 700 px for the C1 families)."""
    sys.path.insert(0, CODE); import c1_score as c; R = []
    runs = [f'{RA}/results/r4_C1/runs/b{k}' for k in range(3)]
    def add(s, rows, place):
        for i, r in rows.items():
            base = dict(set=s, id=i, place=place(r), frame='W', cam='U', level='top', n=1, n_truth=1, last=True)
            R.append(base | dict(model='moge2', e=r[0]['e_old'])); R.extend(base | dict(model=f'c1_s{k}', e=x['e_new']) for k, x in enumerate(r))
    G = [{(r['family'], r['id']): r for r in map(json.loads, open(f'{d}/gate.jsonl')) if r['v'] == 0} for d in runs]
    for f in ('PanoInfinigen', 'CARLA', 'ARKitScenes', 'Argoverse2', 'Hypersim', 'TartanAirV2', 'MetricScenes'):
        add(f, {i: [g[f, i] for g in G] for (q, i) in G[0] if q == f}, lambda r: r[0]['scene'])
    for s in c.SETS+c.FRESH:
        P = [{r['id']: r for r in map(json.loads, open(f'{d}/panel/{s}.jsonl')) if r['v'] == 0 and r.get('scene') not in c.LOCKED and r['id'].split('/')[0] not in c.LOCKED} for d in runs]
        rows = {i: [p[i] for p in P] for i in P[0]}
        if s == 'RELLIS-3D':
            add('RELLIS-3D', rows, lambda r: r[0]['scene'].split('_')[0]); add('RELLIS-3D blocks', rows, lambda r: r[0]['scene'])
        else: add(s, rows, lambda r: c.site(s, r[0]))
    return {(r['model'], r['set'], r['id'], r['frame'], r['level'], r['cam']): r for r in R}


def gate1_records():
    """Gate-1 records (cut photos, R2) of MoGe-2 and MetricAnything, U: the public-model template."""
    R = {}
    for s, k in G1.items():
        for r in map(json.loads, gzip.open(f'{RA}/experiments/R2/gate1_records/{k}.jsonl.gz', 'rt')):
            m, a = r['arm'].rsplit('/', 1)
            if a == 'U' and m in ('moge2', 'metricanything_pointmap') and r['e_med'] is not None:
                for name, pl in ((s, r['scene'].split('_')[0] if s == 'RELLIS-3D' else r['scene']),)+((('RELLIS-3D blocks', r['scene']),) if s == 'RELLIS-3D' else ()):
                    R[m, name, r['id'], 'W', 'top', 'U'] = dict(model=m, set=name, id=r['id'], place=pl, e=r['e_med'], n=1, n_truth=1)
    return R


def parts(T, cand, ref, sets):
    """Per set: places P, reference score A (places equal) and the relative spread r = sd over places of (cand - R ref) / A, R = cand/ref of the set (delta method)."""
    import judge as JD
    a, b = T.col(cand, 'e'), T.col(ref, 'e'); out = {}
    for s in sets:
        k = (T.ds == s) & np.isfinite(a) & np.isfinite(b); P = np.unique(T.pl[k]); C = np.array([a[k & (T.pl == p)].mean() for p in P]); A = np.array([b[k & (T.pl == p)].mean() for p in P])
        out[s] = dict(P=len(P), A=float(A.mean()), gain=float(100*(1-C.mean()/A.mean())), r=float(np.std(C-C.mean()/A.mean()*A, ddof=1)/A.mean()) if len(P) > 1 else np.nan)
    return out


def project(comp):
    """SE of the sets-equal gain (%) for a planned tier: comp = [(set, A, r, P)]; SE = 100 sqrt(sum A^2 r^2 / P) / sum A. MDE80 = 2.80 SE."""
    se = 100*np.sqrt(sum(A*A*r*r/P for _, A, r, P in comp))/sum(A for _, A, _, _ in comp); return float(se), float(2.801585*se)


def power(out=None):
    sys.path.insert(0, HERE); import judge as JD
    C1 = c1_records(); G = gate1_records(); res = dict(templates={}, planted={}, projection={}, slope={})
    T = JD.Table(C1, 'W', 'top', 'U'); TG = JD.Table(G, 'W', 'top', 'U')
    print('1. Spread per set (r = sd over places of the paired residual / reference score); templates: T1 C1 (mean of 3 seeds) over its frozen MoGe-2; T2 C1 seed 0 over seed 1; T3 MetricAnything over MoGe-2 (Gate-1 cut records)')
    sets = ['ZEDD', 'RELLIS-3D', 'RELLIS-3D blocks', 'FIORD', 'PanoInfinigen', 'CARLA', 'NYUv2', 'iBims-1', 'KITTI', 'DDAD', 'ARKitScenes', 'Argoverse2', 'Hypersim', 'TartanAirV2', 'MetricScenes']
    tp = dict(T1=parts(T, 'c1_s0+c1_s1+c1_s2', 'moge2', sets), T2=parts(T, 'c1_s0', 'c1_s1', sets), T3=parts(TG, 'metricanything_pointmap', 'moge2', ['ZEDD', 'RELLIS-3D', 'RELLIS-3D blocks', 'FIORD']))
    for name, v in tp.items():
        print(f'  {name}: '+'; '.join(f"{s} P {x['P']} A {x['A']:.3f} gain {x['gain']:+.1f} r {x['r']:.2f}" for s, x in v.items()))
    res['templates'] = tp
    print('\n2. Planted power control on stored records (judge.power: candidate rescaled to gain g; the 10,000 place redraws stand in for new tiers), size error, U')
    for tier, S in (('Gate-1 three, drives', ['ZEDD', 'RELLIS-3D', 'FIORD']), ('Gate-1 three, blocks', ['ZEDD', 'RELLIS-3D blocks', 'FIORD']), ('Gate-1 three + PanoInfinigen', ['ZEDD', 'RELLIS-3D', 'FIORD', 'PanoInfinigen'])):
        for name, (cand, ref) in (('T1', ('c1_s0+c1_s1+c1_s2', 'moge2')), ('T1, seeds redrawn', ('c1_s0+c1_s1+c1_s2', 'moge2')), ('T2', ('c1_s0', 'c1_s1'))):
            cols = [T.col(x, 'e') for x in (cand.split('+') if 'seeds' in name else [cand])]+[T.col(ref, 'e')]; k = np.isin(T.ds, S) & np.logical_and.reduce([np.isfinite(x) for x in cols])
            p = JD.power(np.stack([x[k] for x in cols], 1), T.ds[k], T.pl[k], S, 'lower', len(cols)-1, 1)
            res['planted'][f'{tier}/{name}'] = p; print(f"  {tier}, {name}: MDE80 planted {p['mde80_planted'] if p['mde80_planted'] is None else round(p['mde80_planted'], 1)}%, analytic {p['mde80_analytic']:.1f}%; false alarm {p['false_alarm']:.3f}; power "+', '.join(f'{g}: {v:.2f}' for g, v in p['power'].items() if g))
            if 'seeds' in name: continue
            comp = [(s, tp[name][s]['A'], tp[name][s]['r'], tp[name][s]['P']) for s in S]; print(f'     delta-method projection with the same sets: MDE80 {project(comp)[1]:.1f}%')
    print('\n3. Projection to the planned ranking tier (DEV_TIER.md section 2); proxies where no record exists')
    plan = [('ZEDD', 'ZEDD', 46), ('RELLIS-3D', 'RELLIS-3D', 5), ('FIORD', 'FIORD', 4), ('Infinigen', 'PanoInfinigen', 300), ('CARLA', 'CARLA', 8), ('ORAD-3D', 'RELLIS-3D', 9), ('InSpaceType', 'iBims-1', 74)]
    for name in ('T1', 'T2'):
        v = tp[name]; rr = np.nanmedian([v[s]['r'] for s in ('ZEDD', 'RELLIS-3D', 'FIORD', 'PanoInfinigen', 'iBims-1')])
        comp = [(s, v[p]['A'], v[p]['r'] if np.isfinite(v[p]['r']) and v[p]['P'] > 2 else rr, P) for s, p, P in plan]
        for label, cc in (('all seven', comp), ('without InSpaceType', comp[:-1]), ('real only (no Infinigen, CARLA)', [x for x in comp if x[0] not in ('Infinigen', 'CARLA')]), ('Gate-1 three only', comp[:3])):
            se, mde = project(cc); res['projection'][f'{name}/{label}'] = dict(se=se, mde80=mde, comp=cc); print(f'  {name}, {label}: SE {se:.2f}%, MDE80 {mde:.1f}%')
    a, b = res['planted']['Gate-1 three + PanoInfinigen/T1, seeds redrawn']['se'], res['planted']['Gate-1 three + PanoInfinigen/T1']['se']; sd = float(np.sqrt(max(a*a-b*b, 0)))
    sp = res['projection']['T1/all seven']['se']; sdc = sd*np.sqrt(3/2); res['seed_term'] = dict(se_seed_4sets=sd, se_seed_4sets_k_corrected=sdc)
    print(f'  seed term (C1, 3 seeds, Gate-1 three + PanoInfinigen): SE {sd:.2f}% = sqrt(SE with seeds redrawn^2 - SE places only^2); x sqrt(3/2) for the 3-seed redraw: {sdc:.2f}%')
    for label, f in (('3-seed arm over a fixed public model', 1), ('3-seed arm over another 3-seed arm', np.sqrt(2))):
        x = [2.801585*np.sqrt(sp*sp+s*s) for s in (sd*f*np.sqrt(4/7), sd*f, sdc*f*np.sqrt(4/7), sdc*f)]; res['seed_term'][label] = x
        print(f'  T1, all seven, {label}: MDE80 {x[0]:.1f}% (seed effects independent across sets) to {x[1]:.1f}% (shared); k-corrected {x[2]:.1f}% to {x[3]:.1f}%')
    print('\n4. Transfer slope (C1 definition): what the stored C1 records give, and the smallest slope told apart from .11 at 80% power')
    for label, S in (('C1 away: seven benchmarks', ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']), ('Gate-1 three (drives)', ['ZEDD', 'RELLIS-3D', 'FIORD']),
                     ('Gate-1 three + PanoInfinigen', ['ZEDD', 'RELLIS-3D', 'FIORD', 'PanoInfinigen'])):
        o = JD.transfer(T, 'moge2', 'c1_s0+c1_s1+c1_s2', S); res['slope'][label] = dict(within=o['within'], c1=o['c1_audit']['within_family'], mde=o['mde80_over_c1_away'], analytic=o['mde80_analytic'], power=o['power_over_c1_away'], planted=o['planted'])
        m = o['mde80_over_c1_away']; print(f"  {label}: within {JD.D.t(o['within']['slope'], 3)} (c1_audit {o['c1_audit']['within_family']['slope']:.3f}); SE {o['within']['se']:.3f}; planted .11 -> {JD.D.t(o['planted'][.11]['recovered'], 3)} (redraw bias {o['planted'][.11]['bias']:+.3f}), "
              f".48 -> {JD.D.t(o['planted'][.48]['recovered'], 3)}; told apart from .11 at 80%: {'beyond grid' if m is None else round(m, 3)} (analytic {o['mde80_analytic']:.3f}); power "+', '.join(f'{b}: {v:.2f}' for b, v in o['power_over_c1_away'].items()))
    if out: json.dump(res, open(out, 'w'), indent=1, default=lambda x: x.tolist() if isinstance(x, np.ndarray) else str(x))
    return 0


def opt(argv, k, d=None): return next((a.split('=', 1)[1] for a in argv if a.startswith(f'--{k}=')), d)


def main(argc: int, *argv: str) -> int:
    if argc < 2: print(__doc__); return 2
    c = argv[1]; a = [x for x in argv[2:] if not x.startswith('--')]
    if c == 'gate1': return gate1(a[0])
    if c == 'heldout': return heldout(a[0])
    if c == 'power': return power(a[0] if a else None)
    if c == 'family':
        n = opt(argv, 'places', '0'); n = [int(x) for x in n.split(',')] if ',' in n else int(n) or None
        return family(a[0], a[1], a[2], n, int(opt(argv, 'per', 0)) or None, opt(argv, 'place', 'scene'))
    if c == 'rawindex': return rawindex(a[0], a[1], a[2])
    if c == 'resolve': return resolve(a[0], a[1])
    if c == 'check': return check(a[0], opt(argv, 'sets', '').split(',') if opt(argv, 'sets') else None, opt(argv, 'out'))
    if c == 'finish': return finish(a[0], a[1:])
    if c == 'summary': return summary(a[0])
    if c == 'ist_check': return ist_check(a[0])
    if c == 'inspacetype':
        K = opt(argv, 'K'); return inspacetype(a[0], a[1], a[2], opt(argv, 'place', 'run'), [float(x) for x in K.split(',')] if K else None, int(opt(argv, 'per', 0)) or None)
    print(__doc__); return 2


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
