"""PU1 runner: how much do the paper's NYUv2 and DDAD intervals depend on the unit of redraw? Spec: RULES.md in this folder (descriptive; no PASS or KILL).
CPU only, stored files only. Writes only in the scratch mirror (default /private/tmp/claude-501/s/183973490038/scratchpad/pu_mirror; --mirror DIR or PU_MIRROR).
Python: ~/.venvs/orin/bin/python -I -B pu_run.py ...

  mirror                      build the mirror: a cp -cR clone of research_autonomy, tracked files put back to HEAD where the working tree differs,
                              caches and the git-ignored x22 *.jsonl removed, results/x22/records.jsonl.gz unpacked, errors_44runs.npz unpacked (dimed/results/main)
  fidelity [--tag T]          every program at the paper's units, then with the identity swap; byte comparison with the committed outputs (timing lines
                              apart); report in fidelity[_T]/. Untagged = the registered run's fidelity step, whose paper outputs flips compares with.
  r0 --official R0_JSON ROOM_IDS_JSON   gate R0 as frozen: the counts of r0_official.py (R0_JSON must be this folder's r0_official.json) checked against
                              the gates, and the integer room-id file ({"photos": [...], "room_id": [...]}, kept in scratch) against our 654 photos
  ladder NYUv2|DDAD           the B* rule                                                       (after the freeze)
  control NYUv2|DDAD          the positive control: two-level plant, coverage and N_eff per unit; describes, gates nothing (after the freeze, after ladder)
  variant NAME                all programs at a unit, with python -O: baseline, seed, real, real_seed, x2, x4, bstar, ibims2, ibims4; drive when
                              research_autonomy/experiments/X20_ddad_second_truth/scene_drives.json is committed     (all but baseline after the freeze)
  flips                       every run against the baseline -> registered/flips.csv and registered/not_aligned.csv   (after the freeze)
  notrecounted                claims of claims_map.json that PU1 does not recount (RULES "Not recounted" a, b, c), by index and N-number
  selftest                    the machinery on made-up arrays and made-up files only
Registered outputs (registered/, out/<variant>/, fidelity/) are never overwritten. The registered subcommands (fidelity without --tag, r0, ladder,
control, variant, flips) add their CPU to registered/cpu_ledger.jsonl and stop once the sum exceeds 70 minutes (RULES "Budget")."""
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pu_lib as L

ME = os.path.abspath(__file__)
PAPER_SPEC = {s: {'kind': 'paper'} for s in L.SWAP_SETS}
REGISTERED = ('fidelity', 'r0', 'ladder', 'control', 'variant', 'flips')


def say(*a):
    print(*a, flush=True)


def need_frozen():
    ok, msg = L.frozen_check()
    if not ok:
        raise SystemExit('refused before the freeze: '+msg)
    say(msg)


def need_mirror(mp):
    if not os.path.exists(f'{mp["root"]}/manifest.json'):
        raise SystemExit(f'no mirror at {mp["root"]}: run "pu_run.py mirror" first')
    return json.load(open(f'{mp["root"]}/manifest.json'))


# ---------------------------------------------------------------- mirror

def cmd_mirror(mp):
    if os.path.lexists(mp['tree']):
        raise SystemExit(f'refused: {mp["tree"]} exists')
    os.makedirs(mp['root'], exist_ok=True)
    head = L.git('rev-parse', 'HEAD').decode().strip()
    L.clone_tree(L.RA, mp['tree'])
    t = mp['tree']
    gone = []
    for d, sub, files in os.walk(t):
        for s in list(sub):
            p = os.path.join(d, s)
            if s == '__pycache__' and not os.path.islink(p) and L.inside(p, t):
                shutil.rmtree(p)
                sub.remove(s)
                gone.append(os.path.relpath(p, t))
    for f in sorted(os.listdir(f'{t}/results/x22')):
        if f.endswith('.jsonl'):
            os.remove(f'{t}/results/x22/{f}')
            gone.append(f'results/x22/{f}')
    restored = []
    for p in filter(None, L.git('diff', '--name-only', '-z', 'HEAD', '--', 'research_autonomy').decode().split('\0')):
        rel = p[len('research_autonomy/'):]
        if subprocess.run(['git', '-C', L.REPO, 'cat-file', '-e', f'HEAD:{p}'], capture_output=True).returncode == 0:
            L.write_atomic(f'{t}/{rel}', L.git('show', f'HEAD:{p}'), 'wb')
            restored.append(rel)
        elif os.path.lexists(f'{t}/{rel}'):
            os.remove(f'{t}/{rel}')
            restored.append(rel+' (removed: not in HEAD)')
    untracked = [x for x in L.git('ls-files', '--others', '--exclude-standard', '-z', '--', 'research_autonomy').decode().split('\0') if x]
    want = {l.split()[1]: l.split()[0] for l in open(f'{t}/results/x22/SHA256.txt') if l.strip()}
    gz = f'{t}/results/x22/records.jsonl.gz'
    if L.sha256(gz) != want['records.jsonl.gz']:
        raise SystemExit('records.jsonl.gz does not match results/x22/SHA256.txt')
    with gzip.open(gz, 'rb') as a, open(f'{t}/results/x22/records.jsonl', 'wb') as b:
        shutil.copyfileobj(a, b)
    os.makedirs(f'{mp["dimed"]}/results', exist_ok=True)
    r = subprocess.run([L.PY, '-I', '-B', f'{t}/code/dimed_store.py', 'unpack', f'{t}/results/dimed_errors/errors_44runs.npz', mp['pub']], capture_output=True, text=True, cwd=t)
    if r.returncode:
        raise SystemExit('dimed_store unpack failed:\n'+r.stderr)
    files = ['results/dimed_errors/errors_44runs.npz', 'results/x22/records.jsonl.gz', 'results/x17/records.jsonl', 'experiments/X6_claim1/odds_exposed_errors.json.gz',
             'results/r4_C1/verdict.json', 'experiments/R2/gate1_records/zedd.jsonl.gz', 'experiments/R2/gate1_records/rellis.jsonl.gz', 'experiments/R2/gate1_records/fiord.jsonl.gz']
    files += sorted({p['script'] for p in L.PROGRAMS} | {p['committed'] for p in L.PROGRAMS} | {'code/c1_score.py', 'code/x12/e28_without_diode.py', 'code/dimed_store.py'})
    m = dict(made=time.strftime('%Y-%m-%d %H:%M:%S %Z'), repo_head=head, source=L.RA, tree=t, pub=mp['pub'], restored_to_head=restored, removed=gone,
             untracked_left_in_place=len(untracked), dimed_unpack=r.stdout.strip(), sha256={f: L.sha256(f'{t}/{f}') for f in files})
    L.write_atomic(f'{mp["root"]}/manifest.json', json.dumps(m, indent=1))
    say(f'mirror at {t} (HEAD {head[:7]}); restored to HEAD: {restored or "none"}; removed {len(gone)} cache or ignored paths; {len(untracked)} untracked files left in place; {r.stdout.strip()}')


# ---------------------------------------------------------------- fidelity

def cmd_fidelity(mp, tag):
    man = need_mirror(mp)
    base = L.fresh(f'{mp["root"]}/fidelity'+(f'_{tag}' if tag else ''), mp['root'])
    os.makedirs(base)
    c0 = L.cpu_children()
    say('paper units (no function replaced; x8_recount paths pointed at the mirror)')
    paper = L.run_suite(mp, mp['tree'], f'{base}/paper', None, False, False, ME, log=say)
    say('identity swap (the three functions, x8_recount.blk and the Table 4 file at the paper units, computed by the harness; every label checked against the original)')
    it = f'{base}/identity_tree'
    L.clone_tree(mp['tree'], it)
    t4 = f'{it}/experiments/X6_claim1/odds_exposed_errors.json.gz'
    done = L.relabel_table4(t4, t4, L.Units(PAPER_SPEC, f'{it}/results/dimed_errors/errors_44runs.npz'), f'{it}/results/dimed_errors/errors_44runs.npz', identity=True)
    ident = L.run_suite(mp, it, f'{base}/identity', PAPER_SPEC, False, True, ME, log=say)
    cp, ci = L.compare_to_committed(f'{base}/paper', mp['tree']), L.compare_to_committed(f'{base}/identity', mp['tree'])
    rows = []
    for a, b, rp, ri in zip(paper, ident, cp, ci):
        x = lambda r, q: ('yes' if r['identical'] and all(v for k, v in r.items() if k.startswith('identical_')) else 'NO') + ('' if q['rc'] == 0 else f' (exit {q["rc"]})')
        rows.append(dict(program=a['key'], committed=rp['committed'], paper=x(rp, a), identity=x(ri, b), seconds_paper=a['seconds'], seconds_identity=b['seconds'],
                         cpu_paper=a['cpu'], cpu_identity=b['cpu'], detail_paper=rp, detail_identity=ri))
    keep = [r['program'] for r in rows if r['paper'] == 'yes' and r['identity'] == 'yes']
    drop = [r['program'] for r in rows if r['program'] not in keep]
    rep = dict(mirror_manifest=man['repo_head'], table4_identity_relabel=done, rows=rows, kept=keep, dropped=drop, cpu_seconds=round(L.cpu_children()-c0, 1))
    L.write_atomic(f'{base}/fidelity.json', json.dumps(rep, indent=1))
    lines = [f'PU1 fidelity gate, mirror of research_autonomy at {man["repo_head"]}, {time.strftime("%Y-%m-%d %H:%M %Z")}',
             'program | committed output | paper units identical | identity swap identical | seconds (paper, identity)']
    lines += [f'{r["program"]} | {r["committed"]} | {r["paper"]} | {r["identity"]} | {r["seconds_paper"]}, {r["seconds_identity"]}' for r in rows]
    lines += [f'kept: {len(keep)}; dropped: {drop or "none"}', f'CPU seconds of the programs: {rep["cpu_seconds"]}']
    L.write_atomic(f'{base}/REPORT.txt', '\n'.join(lines)+'\n')
    say('\n'.join(lines))


# ---------------------------------------------------------------- data and units of the registered steps

def photos(tree, s):
    """Index (NYUv2 photo number, DDAD frame), names, and the two lines, camera unknown, of the photos read_public keeps (all 44 runs finite)."""
    z = np.load(f'{tree}/results/dimed_errors/errors_44runs.npz')
    ok = np.isfinite(z['E']).all(1)
    runs, ds, fn, E = list(z['runs'].astype(str)), z['ds'].astype(str)[ok], z['fn'].astype(str)[ok], z['E'][ok]
    k = ds == s
    idx = np.array([L.nyu_number(f) if s == 'NYUv2' else L.ddad_frame(f) for f in fn[k]])
    return idx, fn[k], {n: E[k][:, [runs.index(m) for m in ms]].mean(1) for n, ms in L.LINES.items()}


def r0_record(mp):
    p = f'{mp["reg"]}/r0.json'
    return json.load(open(p)) if os.path.exists(p) else None


def rooms_spec(mp):
    r = r0_record(mp)
    if not r or not r.get('pass') or 'room_ids' not in r:
        raise SystemExit('real rooms need the registered gate R0 to have passed: run "pu_run.py r0 --official r0_official.json <scratch>/nyu_room_ids.json" first')
    return {'kind': 'rooms', 'room_ids': r['room_ids'], 'sha256': r['room_ids_sha256']}


def scenes_spec():
    return {'kind': 'scenes', 'scene_list': L.SCENE_LIST, 'scene_list_sha256': L.SCENE_LIST_SHA}


def drives_state():
    """(available, why): scene_drives.json exists and is committed unchanged (RULES: "added ... whenever that file is committed")."""
    f = L.SCENE_DRIVES
    if not os.path.exists(f):
        return False, f'not computed: {f} does not exist'
    rel = os.path.relpath(f, L.REPO)
    tracked = subprocess.run(['git', '-C', L.REPO, 'ls-files', '--error-unmatch', rel], capture_output=True).returncode == 0
    clean = subprocess.run(['git', '-C', L.REPO, 'diff', '--quiet', 'HEAD', '--', rel], capture_output=True).returncode == 0
    if not (tracked and clean):
        return False, f'not computed: {rel} is {"not committed" if not tracked else "changed since its commit"}'
    return True, 'committed'


def drives_spec():
    ok, why = drives_state()
    if not ok:
        raise SystemExit(f'drive groups: {why}')
    return dict(scenes_spec(), kind='drives', file=L.SCENE_DRIVES, sha256=L.sha256(L.SCENE_DRIVES), rule=L.DRIVE_GROUPS)


def bstar(mp, s):
    p = f'{mp["reg"]}/ladder_{s}.json'
    if not os.path.exists(p):
        raise SystemExit(f'no ladder for {s}: run "pu_run.py ladder {s}" first')
    return int(json.load(open(p))['choice']['bstar'])


def variant_units(mp, name):
    """(units spec, alternate seed stream) of a run of RULES "Runs"."""
    if name not in L.VARIANTS:
        raise SystemExit(f'unknown variant {name}; RULES runs: {", ".join(L.VARIANTS)}')
    nyu, dd, ib, alt = L.VARIANTS[name]
    spec = {}
    if nyu == 'rooms':
        spec['NYUv2'] = rooms_spec(mp)
    elif nyu == 'B*':
        spec['NYUv2'] = {'kind': 'block', 'B': bstar(mp, 'NYUv2')}
    elif nyu != 'paper':
        spec['NYUv2'] = {'kind': 'block', 'B': nyu}
    if dd == 'scenes':
        spec['DDAD'] = scenes_spec()
    elif dd == 'drives':
        spec['DDAD'] = drives_spec()
    elif dd == 'B*':
        spec['DDAD'] = {'kind': 'block', 'B': bstar(mp, 'DDAD')}
    elif dd != 'paper':
        spec['DDAD'] = {'kind': 'block', 'B': dd}
    if ib != 'paper':
        spec['iBims-1'] = {'kind': 'ibims', 'k': ib}
    return spec, alt


def labels_of(spec_set, spec, npz, fn):
    U = L.Units({spec_set: spec}, npz)
    return np.array([U.label(spec_set, f, 'str') for f in fn]), U


# ---------------------------------------------------------------- registered steps

def cmd_r0(mp, args):
    need_mirror(mp)
    if args[0] != '--official' or len(args) != 3:
        raise SystemExit('usage: pu_run.py r0 --official r0_official.json <scratch>/nyu_room_ids.json (RULES: gate R0 on the official labelled file)')
    os.makedirs(mp['reg'], exist_ok=True)
    out = L.fresh(f'{mp["reg"]}/r0.json', mp['root'])
    r0j, ids = map(os.path.abspath, args[1:3])
    if L.sha256(r0j) != L.sha256(L.R0_OFFICIAL):
        raise SystemExit(f'refused: {r0j} is not this folder\'s r0_official.json (the record frozen with the rules)')
    if L.inside(ids, L.REPO):
        say('warning: the room-id file lies inside the repository; RULES.md keeps per-photo room ids out of it')
    idx, _, _ = photos(need_mirror(mp)['tree'], 'NYUv2')
    c, g, ok = L.r0_official_check(json.load(open(r0j)), L.read_room_ids(ids), idx.tolist())
    rec = {'pass': ok, 'source': 'official labelled file (r0_official.py on ilab3)', 'gates': g, 'counts': c, 'r0_official_json': r0j, 'r0_official_sha256': L.sha256(r0j),
           'room_ids': ids, 'room_ids_sha256': L.sha256(ids)}
    L.write_atomic(out, json.dumps(rec, indent=1))
    say(json.dumps({'pass': ok, 'gates': g, 'counts': c}, indent=1))


def cmd_ladder(mp, s):
    need_frozen()
    tree = need_mirror(mp)['tree']
    os.makedirs(mp['reg'], exist_ok=True)
    out = L.fresh(f'{mp["reg"]}/ladder_{s}.json', mp['root'])
    idx, fn, lines = photos(tree, s)
    rows = L.ladder(idx, lines, L.LADDER[s])
    choice = L.choose_bstar(rows, L.LADDER[s], idx)
    rec = dict(set=s, ladder=L.LADDER[s], alpha=L.ALPHA, permutations=L.N_PERM, generator=f'default_rng({L.LADDER_SEED}), B ascending, MoGe line then Uni line', rows=rows, choice=choice)
    L.write_atomic(out, json.dumps(rec, indent=1))
    for r in rows:
        say(f'{s} B={r["B"]} {r["line"]}: {r["units"]} blocks in {r["pairs"]} pairs, eta2 {r["eta2"]:.3f} (permuted mean {r["perm_mean"]:.3f}), p {r["p"]:.4f}')
    say(f'B* = {choice["bstar"]} ({"qualified" if choice["qualified"] else "none qualified: top of the ladder"}), {choice["units"]} units {choice["note"]}')


def cmd_control(mp, s):
    need_frozen()
    tree = need_mirror(mp)['tree']
    os.makedirs(mp['reg'], exist_ok=True)
    out = L.fresh(f'{mp["reg"]}/control_{s}.json', mp['root'])
    bs = bstar(mp, s)
    b0 = L.PAPER_B[s]
    x2, x4 = (2*b0, 4*b0)
    npz = f'{tree}/results/dimed_errors/errors_44runs.npz'
    idx, fn, lines = photos(tree, s)
    info, notes = {}, []
    if s == 'NYUv2':
        real, U = labels_of('NYUv2', rooms_spec(mp), npz, fn)
        real_name = 'rooms'
    else:
        real, U = labels_of('DDAD', scenes_spec(), npz, fn)
        real_name = 'scenes'
        info.update(U.info)
    units = {f'paper //{b0}': idx//b0, real_name: real, f'2x //{x2}': idx//x2, f'4x //{x4}': idx//x4, f'B* //{bs}': idx//bs}
    if s == 'DDAD':
        ok, why = drives_state()
        if ok:
            dspec = drives_spec()
            units['drive groups'], Ud = labels_of('DDAD', dspec, npz, fn)
            info['DDAD drive groups'] = dict(Ud.info['DDAD drive groups'], file_sha256=dspec['sha256'])
        else:
            notes.append(f'drive groups: {why}')
    meas = L.measured_eta(idx, lines, b0, L.ETA_GROUPS[s])
    if L.BUDGET:
        L.BUDGET.check('control: after the measured values')
    res = L.control(idx, real, s, units, meas['targets'], L.SEVEN.index(s), check=(lambda w: L.BUDGET.check(f'control: {w}')) if L.BUDGET else None)
    rec = dict(set=s, reading='describes how each unit behaves under a planted structure at the measured strength; gates nothing (RULES)', measured=meas,
               paper_B=b0, bstar=bs, units_info=info, notes=notes, toggles=dict(DRIVE_GROUPS=L.DRIVE_GROUPS), **res)
    L.write_atomic(out, json.dumps(rec, indent=1, default=float))
    c = res['calibration']
    say(f'{s}: measured eta2 of the {b0}-block means (mean of the two lines): ' + '; '.join(f'{g} {t:.3f}' for g, t in zip(meas['groups'], meas['targets'])))
    say(f'plant shares: {real_name} {c["shares"]["room_or_scene"]:.4f}, coarse (index // {L.COARSE[s]}) {c["shares"]["coarse"]:.4f}, photo {c["shares"]["photo"]:.4f}; '
        f'mean eta2 {", ".join(f"{x:.3f}" for x in c["mean_eta2"])} (miss {", ".join(f"{x:+.3f}" for x in c["miss"])}; within .03: {c["within_tol"]}) {c["note"]}')
    for k, v in res['coverage'].items():
        say(f'  {k}: {v["units"]} units, 90% interval covers 0 in {100*v["coverage"]:.1f}% of {v["plants"]} plants: {v["word"]}')
    say(f'  N_eff {res["n_eff"]["N_eff"]:.1f}: {res["n_eff"]["sentence"]}')
    for n in notes:
        say(f'  {n}')


def cmd_variant(mp, name):
    L.OPTIMIZE = True
    if name != 'baseline':
        need_frozen()
    man = need_mirror(mp)
    units, alt = variant_units(mp, name)
    os.makedirs(mp['out'], exist_ok=True)
    outdir = L.fresh(f'{mp["out"]}/{name}', mp['root'])
    tree, t4 = mp['tree'], None
    npz = f'{mp["tree"]}/results/dimed_errors/errors_44runs.npz'
    U = L.Units(units, npz) if units else None
    summary = U.summary() if U else {}
    if units:
        tree = L.fresh(f'{mp["runs"]}/{name}/tree', mp['root'])
        L.clone_tree(mp['tree'], tree)
        p = f'{tree}/experiments/X6_claim1/odds_exposed_errors.json.gz'
        t4 = L.relabel_table4(p, p, U, npz)
    say(f'variant {name}: units {json.dumps(summary)}; alternate seed stream: {alt}; python -O')
    c0, res = L.cpu_children(), []
    meta = dict(variant=name, rule=L.VARIANTS[name], units=units, unit_summary=summary, alt_seed=alt, optimize=L.OPTIMIZE, table4_relabel=t4, tree=tree,
                mirror_head=man['repo_head'], harness={f: L.sha256(os.path.join(L.HERE, f)) for f in L.FROZEN_FILES if os.path.exists(os.path.join(L.HERE, f))},
                frozen=L.frozen_check()[1], toggles=dict(X8_SWAP_BLK=L.X8_SWAP_BLK, PN3_REFIT_TABLE4=L.PN3_REFIT_TABLE4, DRIVE_GROUPS=L.DRIVE_GROUPS), programs=res)
    try:
        L.run_suite(mp, tree, outdir, units or None, alt, False, ME, log=say, res=res)
    except BaseException as e:
        meta.update(stopped=f'{type(e).__name__}: {e}', cpu_seconds=round(L.cpu_children()-c0, 1), finished=time.strftime('%Y-%m-%d %H:%M:%S %Z'))
        L.write_atomic(f'{outdir}/stopped.json', json.dumps(meta, indent=1))
        raise
    meta.update(cpu_seconds=round(L.cpu_children()-c0, 1), finished=time.strftime('%Y-%m-%d %H:%M:%S %Z'))
    L.write_atomic(f'{outdir}/meta.json', json.dumps(meta, indent=1))
    bad = [r['key'] for r in res if r['rc']]
    say(f'done; programs with a nonzero exit: {bad or "none"}; CPU seconds {meta["cpu_seconds"]}')


def read_out(d, key):
    p = f'{d}/{key}.out.txt'
    return L.strip_timing(open(p, encoding='utf-8', errors='surrogateescape').read())[0] if os.path.exists(p) else None


def cmd_flips(mp):
    need_frozen()
    need_mirror(mp)
    os.makedirs(mp['reg'], exist_ok=True)
    out, nal_out = L.fresh(f'{mp["reg"]}/flips.csv', mp['root']), L.fresh(f'{mp["reg"]}/not_aligned.csv', mp['root'])
    base, fid = f'{mp["out"]}/baseline', f'{mp["root"]}/fidelity/paper'
    if not os.path.exists(f'{base}/meta.json'):
        raise SystemExit('no baseline run: run "pu_run.py variant baseline" first')
    if not json.load(open(f'{base}/meta.json')).get('optimize'):
        raise SystemExit('refused: the baseline was not run with python -O (RULES "Python -O for all 9 runs")')
    if not os.path.isdir(fid):
        raise SystemExit(f'refused: no fidelity run at {fid}: run "pu_run.py fidelity" first')
    same = L.compare_outputs(base, fid, ref_is_tree=False)
    if len(same) != len(L.PROGRAMS) or not L.all_identical(same):
        bad = [r['key'] for r in same if not (r['identical'] and all(v for k, v in r.items() if k.startswith('identical_')))]
        bad += [p['key'] for p in L.PROGRAMS if p['key'] not in {r['key'] for r in same}]
        raise SystemExit(f'refused: the baseline outputs at -O differ from the fidelity run\'s paper outputs (timing lines apart) for {bad}')
    say(f'baseline at -O equals the fidelity run\'s paper outputs for all {len(same)} programs (timing lines apart)')
    claims = json.load(open(os.path.join(L.HERE, 'claims_map.json')))['claims']
    have = {v for v in L.VARIANTS if os.path.exists(f'{mp["out"]}/{v}/meta.json')}
    rows, nal, summ = [], [], []
    for d in sorted(os.listdir(mp['out'])):
        if d not in L.VARIANTS:
            summ.append(dict(variant=d, program='*', status='not a run of RULES: not compared'))
    for v in [x for x in L.VARIANTS if x != 'baseline']:
        if v not in have:
            st = 'stopped or incomplete (stopped.json)' if os.path.exists(f'{mp["out"]}/{v}/stopped.json') else 'incomplete (no meta.json)' if os.path.isdir(f'{mp["out"]}/{v}') else 'not run'
            summ.append(dict(variant=v, program='*', status=st))
            continue
        rcs = {r['key']: r['rc'] for r in json.load(open(f'{mp["out"]}/{v}/meta.json')).get('programs', [])}
        for prog in L.PROGRAMS:
            k = prog['key']
            texts = {'baseline': read_out(base, k), v: read_out(f'{mp["out"]}/{v}', k),
                     'seed': read_out(f'{mp["out"]}/seed', k) if 'seed' in have else None, 'real_seed': read_out(f'{mp["out"]}/real_seed', k) if 'real_seed' in have else None}
            if texts[v] is None:
                summ.append(dict(variant=v, program=k, status='missing output', exit_status=rcs.get(k)))
                continue
            r, n_, s_ = L.compare_variant(texts, v, k, prog['script'], claims)
            s_['exit_status'] = rcs.get(k)
            rows += r
            nal += n_
            summ.append(s_)
    L.write_csv(out, rows, L.FLIP_FIELDS)
    L.write_csv(nal_out, nal, L.NAL_FIELDS)
    by_prog = {}
    for x in nal:
        by_prog.setdefault(f'{x["variant"]} | {x["program"]}', []).append(x['base_line'] if x['base_line'] != '' else f'v{x["variant_line"]}')
    L.write_atomic(f'{mp["reg"]}/flips_summary.json', json.dumps(dict(baseline_equals_fidelity=same, runs=summ, not_aligned_lines=by_prog), indent=1))
    txt = [f'{s["variant"]} | {s["program"]} | {s.get("role", "")} | {s["status"]} | exit {s.get("exit_status")} | intervals {s.get("intervals")} | unit flips {s.get("unit_flips")} | '
           f'Monte Carlo edges {s.get("monte_carlo_edges")} | not counted {s.get("not_counted")} | on not-aligned lines {s.get("flips_on_not_aligned_lines")} | '
           f'not-aligned lines {s.get("not_aligned_lines")}' for s in summ]
    txt += ['', 'not-aligned lines per program (baseline line numbers; vN = a variant line without a baseline counterpart):']
    txt += [f'{k}: {", ".join(map(str, v))}' for k, v in by_prog.items()]
    L.write_atomic(f'{mp["reg"]}/flips_summary.txt', '\n'.join(txt)+'\n')
    say('\n'.join(txt))
    say(f'{out}: {len(rows)} rows; {nal_out}: {len(nal)} rows. Attribution by hand (RULES "Flips") fills the attribution_by_hand columns, after the run.')


def cmd_notrecounted(mp):
    claims = json.load(open(os.path.join(L.HERE, 'claims_map.json')))['claims']
    rows, c1 = L.not_recounted(claims)
    groups = {}
    for r in rows:
        for c in r['category'].split('; '):
            groups.setdefault(c, []).append(f'#{r["index"]} {r["n_number"]}')
    say(f'claims_map.json: {len(claims)} entries; {len(rows)} are listed below (RULES "Not recounted"; one entry can fall under several headings)')
    for c in sorted(groups):
        say(f'\n{c}: {len(groups[c])}')
        for x in groups[c]:
            say(f'  {x}')
    say(f"\nc: e28's three C1 lines stay at the paper's units; claims on the same quantities cite c1_score (recounted): {', '.join(f'#{i}' for i in c1) or 'none'}")
    ok, msg = L.frozen_check()
    if not ok:
        say(f'\nnot written to the registered folder: {msg}')
    elif os.path.isdir(mp['root']):
        os.makedirs(mp['reg'], exist_ok=True)
        p = f'{mp["reg"]}/not_recounted.csv'
        buf = f'{p}.new'
        L.write_csv(buf, rows, ['index', 'n_number', 'category', 'recounted_programs_cited', 'place_code', 'script'])
        if os.path.exists(p):
            same = open(p).read() == open(buf).read()
            os.remove(buf)
            say(f'{p} exists ({"same content" if same else "DIFFERENT content: not overwritten"})')
        else:
            os.replace(buf, p)
            say(f'written: {p}')


# ---------------------------------------------------------------- self-test on made-up data only

def made_up_scene_list(path, rng, n_scenes=50, n_photos=1000):
    """A made-up scene_list.json: scenes of 50 or 100 steps, our_photos summing to n_photos; returns (scenes, our DDAD photo names)."""
    steps = rng.choice([50, 100], n_scenes)
    first = np.concatenate([[0], np.cumsum(steps)[:-1]])
    k = rng.multinomial(n_photos-n_scenes*5, np.full(n_scenes, 1/n_scenes))+5
    k = np.minimum(k, steps)
    k[-1] += n_photos-k.sum()
    scenes = [dict(scene=f'{150+i:06d}', first=int(f), steps=int(s), our_photos=int(c)) for i, (f, s, c) in enumerate(zip(first, steps, k))]
    json.dump(dict(note='made up', scenes=scenes), open(path, 'w'))
    names = []
    for x in scenes:
        st = np.sort(rng.choice(x['steps'], x['our_photos'], replace=False))+x['first']
        names += [f'val/{t:06d}/CAMERA_{1+t % 9:02d}' for t in st]
    return scenes, names


def selftest(mp):
    """Made-up arrays and files only: no real error enters any unit, ladder or control here. The real scene_list.json, scene_drives.json and
    claims_map.json (metadata, no errors) are read for their own checks."""
    root = f'{mp["root"]}/selftest_{time.strftime("%Y%m%d_%H%M%S")}'
    os.makedirs(root)
    rng = np.random.default_rng(12345)
    res = []

    def check(name, cond, info=''):
        res.append((name, bool(cond)))
        say(f'{"PASS" if cond else "FAIL"} {name} {info}')

    def refused(f, *a, **k):
        try:
            f(*a, **k)
            return False
        except SystemExit as e:
            return str(e) or True

    # made-up stored file: names as in errors_44runs.npz, errors made up; DDAD names follow a made-up scene list
    nyu = np.sort(rng.choice(1449, 654, replace=False))
    sl_path = f'{root}/scene_list_made_up.json'
    sl, ddn = made_up_scene_list(sl_path, rng)
    sl_sha = L.sha256(sl_path)
    dd = np.array([L.ddad_frame(f) for f in ddn])
    ib = sorted(f'{r}_{i:02d}' for r in ('corridor', 'kitchen', 'office', 'storageroom') for i in range(1, 26))
    fn = [f'{n:05d}' for n in nyu]+ddn+ib+[f'drive_{i//20}/{i}' for i in range(60)]
    ds = ['NYUv2']*654+['DDAD']*1000+['iBims-1']*100+['KITTI']*60
    runs = ['moge2', 'metricanything_pointmap', 'unidepth_v2', 'unik3d', 'foundationgeo', 'other']
    E = rng.normal(0, .1, (len(fn), len(runs)))
    npz = f'{root}/made_up.npz'
    np.savez(npz, E=E, runs=np.array(runs), ds=np.array(ds), fn=np.array(fn), pl=np.array(fn))
    idx = nyu

    # 1. eta2 against the naive formula of icc.py
    x, g = rng.normal(size=50), rng.integers(0, 7, 50)
    g = np.unique(g, return_inverse=True)[1]
    m = x.mean()
    naive = sum(((x[g == j].mean()-m)**2)*(g == j).sum() for j in range(g.max()+1))/((x-m)**2).sum()
    check('eta2 equals the formula of icc.py', abs(L.eta2(x, g)-naive) < 1e-12)

    # 2. pairs are index // 2B, as the groups of icc.py
    y = rng.normal(size=654)
    mm, gg = L.block_means(idx, y, 8)
    labs = np.unique(idx//8)
    first = [idx[idx//8 == b].min() for b in labs]
    tb1 = np.unique(np.array(first)//16, return_inverse=True)[1]
    check('block pairs follow index // 2B', np.array_equal(gg, tb1) and np.allclose(mm, [y[idx//8 == b].mean() for b in labs]))

    # 3. B* rule
    rows = [dict(B=B, line=n, p=p) for B, ps in ((16, (.0, .0)), (32, (.01, .2)), (64, (.3, .06)), (128, (.5, .5))) for n, p in zip(L.LINES, ps)]
    c = L.choose_bstar(rows, (16, 32, 64, 128), idx)
    c2 = L.choose_bstar([dict(r, p=.0) for r in rows], (16, 32, 64, 128), idx)
    check('B* = smallest B with both lines p >= .05; top of the ladder if none', c['bstar'] == 64 and c['qualified'] and c2['bstar'] == 128 and not c2['qualified'], f'{c["bstar"]}, {c2["bstar"]}')
    sup = rng.normal(size=1449//64+1)
    lines = {n: 1.0*sup[idx//64]+.3*rng.normal(size=654) for n in L.LINES}
    lad = L.ladder(idx, lines, L.LADDER['NYUv2'])
    b = L.choose_bstar(lad, L.LADDER['NYUv2'], idx)
    low = all(r['p'] < .05 for r in lad if r['B'] in (16, 32))
    check('made-up lines related within index // 64: B* is 64 or 128, and B 16, 32 are related', b['bstar'] in (64, 128) and low, f'B* {b["bstar"]}; '+', '.join(f'{r["B"]}:{r["p"]:.3f}' for r in lad))
    check('ladder is reproducible', [r['p'] for r in L.ladder(idx, lines, L.LADDER['NYUv2'])] == [r['p'] for r in lad])
    check('B* units and the 10-unit floor', L.choose_bstar([dict(B=256, line=n, p=.5) for n in L.LINES], (256,), idx)['note'] == 'too few units')

    # 4. eta2 of block means in groups index // G
    X = rng.normal(size=(654, 5))
    ok4 = all(np.allclose(L.blocks_eta(X, idx, 8, G), [L.eta2(mm_, np.unique(np.array([idx[idx//8 == b_].min() for b_ in np.unique(idx//8)])//G, return_inverse=True)[1])
                                                         for mm_ in [L.block_means(idx, X[:, j], 8)[0] for j in range(5)]]) for G in (16, 64))
    check('blocks_eta per column equals eta2 of the 8-block means in groups index // 16 and // 64 (pairs = // 16)', ok4 and np.allclose(L.blocks_eta(X, idx, 8, 16), [L.eta2(*L.block_means(idx, X[:, j], 8)) for j in range(5)]))
    me = L.measured_eta(idx, {n: X[:, j] for j, n in enumerate(L.LINES)}, 8, (16, 64))
    check('measured values = mean over the two lines', np.allclose(me['targets'], [np.mean([L.blocks_eta(X[:, [j]], idx, 8, G)[0] for j in range(2)]) for G in (16, 64)]), json.dumps(me['targets']))

    # 5. the redraws are those of e28_without_diode.means
    sys.path.insert(0, f'{mp["tree"]}/code/x12')
    sys.path.insert(0, f'{mp["tree"]}/code')
    import e28_without_diode as e28
    dsm = np.array(sum(([s]*40 for s in L.SEVEN), []))
    plm = np.array([f'{s}{i % (5+j)}' for j, s in enumerate(L.SEVEN) for i in range(40)])
    Xm = rng.normal(size=(len(dsm), 3))
    M = e28.means(Xm, dsm, plm)
    check('place_mean_draws equals e28_without_diode.means, set by set', all(np.allclose(M[s], L.place_mean_draws(Xm[dsm == s], plm[dsm == s], j)) for j, s in enumerate(L.SEVEN)))

    # 6. positive control on a made-up index with made-up rooms (contiguous runs of 1 to 6 photos)
    t0 = time.process_time()
    cut = np.sort(rng.choice(np.arange(1, 654), 214, replace=False))
    rooms = np.repeat(np.arange(215), np.diff(np.concatenate([[0], cut, [654]])))
    parts, plant = L.plant_parts(rooms, idx//256)
    A, u = L.means_operator(idx//8)
    Ms = [A@P for P in parts]
    grp = [L.block_groups(u, 8, G) for G in (16, 64)]
    a0, b0 = .35, .25
    w = L.weights(a0, b0)
    Xp = w[0]*parts[0]+w[1]*parts[1]+w[2]*parts[2]
    direct = [float(L.blocks_eta(Xp, idx, 8, G).mean()) for G in (16, 64)]
    quad = [float(L.mean_eta_grid(L.weights([a0], [b0]), *L.quad_forms(Ms, g_))[0]) for g_ in grp]
    check('control: eta2 through the quadratic forms equals eta2 of the weighted plant', np.allclose(direct, quad), f'{direct} {quad}')
    cal = L.calibrate_two(Ms, grp, direct)
    check('control: two shares calibrated to reachable made-up targets, each within .03', cal['matched'] and all(cal['within_tol']) and max(map(abs, cal['miss'])) < .005,
          f'shares {cal["shares"]}, miss {cal["miss"]}')
    cal2 = L.calibrate_two(Ms, grp, [.30, .97])
    check('control: unreachable targets give the closest pair and report the miss', not cal2['matched'] and cal2['note'] and max(map(abs, cal2['miss'])) > .03, f'miss {cal2["miss"]}')
    uni = {'paper //8': idx//8, 'rooms': rooms, '2x //16': idx//16, '4x //32': idx//32, 'B* //256': idx//256}
    ctl = L.control(idx, rooms, 'NYUv2', uni, direct, 0)
    cv = {k: v['coverage'] for k, v in ctl['coverage'].items()}
    check('control end to end: shares matched, a word per unit, the 6 coarse units are "too few units", paper unit covers less than the coarse unit',
          ctl['calibration']['matched'] and np.allclose(ctl['calibration']['mean_eta2'], ctl['calibration']['mean_eta2_direct'])
          and all('word' in v for v in ctl['coverage'].values()) and ctl['coverage']['B* //256']['word'].endswith('too few units') and cv['paper //8'] < cv['B* //256'],
          json.dumps({k: (round(v['coverage'], 3), v['word']) for k, v in ctl['coverage'].items()}) + f'; {time.process_time()-t0:.1f} CPU s')
    check('unit words', L.unit_word(.85, 50) == 'covers' and L.unit_word(.849, 50) == 'too fine' and L.unit_word(.9, 9) == 'covers; too few units' and L.unit_word(.5, 4) == 'too fine; too few units')
    ne0 = L.n_eff(parts[2], idx//8)
    w1 = L.weights(0., .6)
    ne1 = L.n_eff(w1[0]*parts[0]+w1[1]*parts[1]+w1[2]*parts[2], idx//8)
    check('N_eff: photo noise alone behaves like about n places; a strong coarse part like far fewer', .75*ne0['n'] < ne0['N_eff'] < 1.33*ne0['n'] and ne1['N_eff'] < ne1['n']/3
          and 'behaves like about' in ctl['n_eff']['sentence'], f'{ne0["N_eff"]:.1f} and {ne1["N_eff"]:.1f} of {ne0["n"]}')
    check('plant: one generator default_rng(7), rooms then coarse then photos', plant['generator'] == 'default_rng(7): real units, coarse units, photos'
          and np.array_equal(parts[0][:, 0], np.random.default_rng(7).standard_normal((215, 200))[rooms, 0]))

    # 7. gate R0 (official counts) and the integer room ids
    ours = nyu.tolist()
    rid_of = {n: int(r) for n, r in zip(ours, rooms)}
    ids_path = f'{root}/room_ids.json'
    json.dump({'photos': ours, 'room_id': [rid_of[n] for n in ours]}, open(ids_path, 'w'))
    off = {'entries': 1449, 'distinct': 464, 'our_photos': 654, 'test_scenes_off0': 215, 'shared_off0': 0, 'shared_off_plus1': 220, 'shared_off_minus1': 219, 'R0': 'pass'}
    ri = L.read_room_ids(ids_path)
    c7, g7, ok7 = L.r0_official_check(off, ri, ours)
    other = sorted(set(range(1449))-set(ours))[0]
    bad = [L.r0_official_check(dict(off, **d), ri, ours)[2] for d in ({'shared_off_minus1': 99}, {'shared_off0': 1}, {'distinct': 463}, {'R0': 'FAIL'})]+[L.r0_official_check(off, ri, ours[:-1]+[other])[2]]
    check('official R0: counts of r0_official.py pass the gates; each broken gate fails', ok7 and not any(bad) and c7['rooms_of_our_photos'] == 215, json.dumps(g7))
    check('the real r0_official.json of this folder passes the count gates (counts only)', L.r0_official_check(json.load(open(L.R0_OFFICIAL)), ri, ours)[1]['1_entries_and_scenes'])

    # 8. units: paper labels equal the original functions; blocks, rooms, iBims, DDAD scenes and drive groups
    import paper_numbers
    import c1_score
    sys.path.insert(0, f'{mp["tree"]}/code/driver_x8')
    import x8_recount
    U = L.Units(PAPER_SPEC, npz)
    okp = all(L._same(U.label(s, f, 'int'), paper_numbers.place(s, f)) for s, f in zip(ds, fn) if s in L.SWAP_SETS)
    rr = lambda s, f: dict(id=f, scene=(f.split('/')[0]+'/'+f.split('/')[1]) if s == 'DDAD' else f)
    okc = all(L._same(U.label(s, f, 'str'), c1_score.site(s, rr(s, f))) for s, f in zip(ds, fn) if s in L.SWAP_SETS)
    okx = all(L._same(U.label(s, f, 'int'), x8_recount.blk(s, f, rr(s, f)['scene'])) for s, f in zip(ds, fn) if s in L.SWAP_SETS)
    e28_inline = lambda s, f, p: str(int(re.findall(r'\d+', f)[-1])//8) if s == 'NYUv2' else str(int(f.split('/')[1])//80) if s == 'DDAD' else p      # the expression of read_public
    blk = np.array([e28_inline(s, f, f) for s, f in zip(ds, fn)])
    oke = np.array_equal(L.relabel_block(np.array(ds), np.array(fn), blk, U), blk)
    check('identity labels equal paper_numbers.place, c1_score.site, x8_recount.blk and read_public (types too)', okp and okc and okx and oke)
    U16 = L.Units({'NYUv2': {'kind': 'block', 'B': 16}, 'DDAD': {'kind': 'block', 'B': 160}}, npz)
    s16 = U16.summary()
    check('block labels (x2: //16 and //160)', all(U16.label('NYUv2', f, 'int') == int(f)//16 for f in fn[:654]) and s16['NYUv2']['units'] == len(np.unique(nyu//16))
          and s16['DDAD']['units'] == len(np.unique(dd//160)))
    UR = L.Units({'NYUv2': {'kind': 'rooms', 'room_ids': ids_path, 'sha256': L.sha256(ids_path)}}, npz)
    lab2 = [UR.label('NYUv2', f'{n:05d}', 'str') for n in ours]
    check('integer room ids give the room partition, labels carry no name', len(set(zip(lab2, rooms))) == len(set(lab2)) == 215 and all(re.fullmatch(r'room\d{4}', v) for v in lab2))
    check('a room-id file that changed after R0 is refused', refused(L.Units, {'NYUv2': {'kind': 'rooms', 'room_ids': ids_path, 'sha256': '0'*64}}, npz))
    for k in (2, 4):
        Ui = L.Units({'iBims-1': {'kind': 'ibims', 'k': k}}, npz)
        lab = [Ui.label('iBims-1', f, 'str') for f in ib]
        sizes_i = np.unique(lab, return_counts=True)[1]
        check(f'iBims-1 in sorted blocks of {k}', len(sizes_i) == 100//k and (sizes_i == k).all() and all(lab[i] == ib[(i//k)*k] for i in range(100)))
    sspec = {'kind': 'scenes', 'scene_list': sl_path, 'scene_list_sha256': sl_sha}
    Us = L.Units({'DDAD': sspec}, npz)
    want_sc = {f: 'scene'+[x['scene'] for x in sl if x['first'] <= L.ddad_frame(f)][-1] for f in ddn}
    sm = Us.summary()['DDAD']
    span = sum(len({want_sc[f] for f in ddn if L.ddad_frame(f)//80 == b_}) > 1 for b_ in np.unique(dd//80))
    check('DDAD scenes: last scene with first <= step; our_photos of all 50 scenes reproduced; paper blocks spanning two scenes counted',
          all(Us.label('DDAD', f, 'str') == want_sc[f] for f in ddn) and sm['units'] == 50 and sm['paper_blocks_spanning_two_or_more_units'] == span, f'{span} of {sm["paper_blocks"]}')
    check('DDAD scenes: a scene_list whose sha256 is not the pinned one is refused', refused(L.Units, {'DDAD': dict(sspec, scene_list_sha256='0'*64)}, npz))
    d_bad = json.load(open(sl_path))
    d_bad['scenes'][3]['our_photos'] += 1
    d_bad['scenes'][4]['our_photos'] -= 1
    json.dump(d_bad, open(f'{root}/scene_list_bad.json', 'w'))
    check('DDAD scenes: a list whose our_photos the map does not reproduce is refused', refused(L.Units, {'DDAD': dict(sspec, scene_list=f'{root}/scene_list_bad.json', scene_list_sha256=L.sha256(f'{root}/scene_list_bad.json'))}, npz))
    check('DDAD scenes: the photo count must be 1,000', refused(L.DdadScenes, ddn[:-1], sl_path, sl_sha))
    check('DDAD scenes: the real scene_list.json has the pinned sha256, 50 scenes and 1,000 of our photos (metadata only)',
          L.sha256(L.SCENE_LIST) == L.SCENE_LIST_SHA and len(json.load(open(L.SCENE_LIST))['scenes']) == 50 and sum(x['our_photos'] for x in json.load(open(L.SCENE_LIST))['scenes']) == 1000)
    # drive groups on made-up times: starts within 60 s joined transitively (0, 50, 100 one group although 0 and 100 are 100 s apart)
    st0 = 1.56e9
    starts = []
    t_ = st0
    for i in range(50):
        t_ += [50, 50, 70, 30, 200][i % 5]
        starts.append(t_)
    dj = dict(drive_id='none: made up', rule='made up', scenes=[dict(scene=x['scene'], first_step=x['first'], steps=x['steps'], start=s_, end=s_+x['steps']*.099,
                                                                     drive_group=0) for x, s_ in zip(sl, starts)])
    lab_d, info_d = L.drive_groups(dj, sl)
    exp, gidx = {}, 0
    for i, s_ in enumerate(starts):
        if i and s_-starts[i-1] > 60:
            gidx += 1
        exp[sl[i]['scene']] = gidx
    same_part = len(set(zip(lab_d.values(), (exp[k] for k in lab_d)))) == len(set(lab_d.values())) == len(set(exp.values()))
    check('drive groups: starts within 60 s joined transitively; file partition compared', same_part and info_d['groups'] == len(set(exp.values())) and info_d['same_partition_as_file'] is False,
          f'{info_d["groups"]} groups')
    dk = json.loads(json.dumps(dj))
    for i, x in enumerate(dk['scenes']):
        x['drive'] = 'A' if i < 25 else 'B'
    lab_k, info_k = L.drive_groups(dk, sl)
    check('drive groups: a per-scene drive field splits groups across drives', len({lab_k[sl[i]['scene']] for i in (24, 25)}) == 2 or info_k['groups'] > info_d['groups'], f'{info_k["groups"]} groups')
    unclear = []
    for f_ in (lambda d: d.pop('drive_id'), lambda d: d['scenes'][0].pop('start'), lambda d: d['scenes'].pop(), lambda d: d['scenes'][0].update(start=d['scenes'][0]['start']*1e6),
               lambda d: d['scenes'][2].update(first_step=1), lambda d: d['scenes'][0].update(drive='A')):
        dx = json.loads(json.dumps(dj))
        f_(dx)
        unclear.append(bool(refused(L.drive_groups, dx, sl)))
    check('drive groups: unclear files are refused (no drive-id statement, no start, a scene missing, microseconds, first_step differs, a partial drive field)', all(unclear), json.dumps(unclear))
    real_d = L.drive_groups(json.load(open(L.SCENE_DRIVES)), json.load(open(L.SCENE_LIST))['scenes']) if os.path.exists(L.SCENE_DRIVES) else None
    check('drive groups: the real scene_drives.json is read without refusal (metadata only)', real_d is None or 1 <= real_d[1]['groups'] <= 50,
          'absent' if real_d is None else json.dumps({k: real_d[1].get(k) for k in ('groups_by_rules', 'groups_in_file', 'same_partition_as_file', 'drive_field')}))
    json.dump(dj, open(f'{root}/drives.json', 'w'))
    dspec = dict(sspec, kind='drives', file=f'{root}/drives.json', sha256=L.sha256(f'{root}/drives.json'), rule='rules')
    Ud = L.Units({'DDAD': dspec}, npz)
    check('Units with drive groups: labels follow scene -> group; a changed drives file is refused',
          all(Ud.label('DDAD', f, 'str') == lab_d[want_sc[f][5:]] for f in ddn) and refused(L.Units, {'DDAD': dict(dspec, sha256='0'*64)}, npz))

    # 9. Table 4 file relabelled
    five = ['moge2', 'metricanything_pointmap', 'unidepth_v2', 'unik3d', 'foundationgeo']
    paper_str = {'NYUv2': [str(int(f)//8) for f in fn[:654]], 'DDAD': [str(int(f.split('/')[1])//80) for f in fn[654:1654]], 'iBims-1': ib}
    Z = {'models': five, 'sets': {s: {'e': E[np.array(ds) == s][:, :5].T.tolist(), 'place': np.unique(paper_str[s], return_inverse=True)[1].tolist()} for s in L.SWAP_SETS}}
    t4 = f'{root}/odds.json.gz'
    with gzip.open(t4, 'wt') as f:
        json.dump(Z, f)
    d1 = L.relabel_table4(t4, f'{root}/odds_identity.json.gz', U, npz, identity=True)
    same = json.load(gzip.open(f'{root}/odds_identity.json.gz', 'rt')) == Z
    U16n = L.Units({'NYUv2': {'kind': 'block', 'B': 16}}, npz)
    d2 = L.relabel_table4(t4, f'{root}/odds_b16.json.gz', U16n, npz)
    Z16 = json.load(gzip.open(f'{root}/odds_b16.json.gz', 'rt'))
    d3 = L.relabel_table4(t4, f'{root}/odds_scenes.json.gz', Us, npz)
    check('Table 4 file: identity keeps every place; block 16 gives the //16 partition; scenes give 50 places', same and d1 == {'NYUv2': len(np.unique(nyu//8)), 'DDAD': len(np.unique(dd//80)), 'iBims-1': 100}
          and d2 == {'NYUv2': len(np.unique(nyu//16))} and Z16['sets']['NYUv2']['place'] == np.unique([str(n//16) for n in nyu], return_inverse=True)[1].tolist() and d3 == {'DDAD': 50})
    Zb = json.loads(json.dumps(Z))
    Zb['sets']['NYUv2']['e'][0][3] += .01
    with gzip.open(f'{root}/odds_bad.json.gz', 'wt') as f:
        json.dump(Zb, f)
    check('Table 4 rows that do not match the stored errors are refused', refused(L.relabel_table4, f'{root}/odds_bad.json.gz', f'{root}/x.json.gz', U16n, npz))

    # 10. alternate seed stream
    orig = np.random.default_rng
    a0_ = orig(20261223).random(3)
    L.install_reseed()
    a1, a2 = np.random.default_rng(20261223).random(3), np.random.default_rng(20261223).random(3)
    gen = orig(1)
    b1 = np.random.default_rng([20261223, 4]).random(2)
    want = orig([int(v) for v in np.random.SeedSequence([20261223, 4]).generate_state(4)]+[99991]).random(2)
    passthrough = np.random.default_rng(gen) is gen
    np.random.default_rng = orig
    check('alternate stream: another stream, deterministic, seeds as SeedSequence(seed).generate_state(4) + [99991], generators passed through',
          not np.allclose(a0_, a1) and np.array_equal(a1, a2) and np.array_equal(b1, want) and passthrough)

    # 11. variants of RULES on a made-up registered folder
    fm = L.mirror_paths(f'{root}/fake_mirror')
    os.makedirs(fm['reg'])
    check('real is refused without a registered R0 pass', refused(variant_units, fm, 'real'))
    json.dump({'pass': True, 'room_ids': ids_path, 'room_ids_sha256': L.sha256(ids_path)}, open(f'{fm["reg"]}/r0.json', 'w'))
    check('bstar is refused without the ladders', refused(variant_units, fm, 'bstar'))
    for s, b_ in (('NYUv2', 64), ('DDAD', 640)):
        json.dump({'choice': {'bstar': b_}}, open(f'{fm["reg"]}/ladder_{s}.json', 'w'))
    V = {n: variant_units(fm, n) for n in L.VARIANTS if n != 'drive'}
    rs = {'kind': 'rooms', 'room_ids': ids_path, 'sha256': L.sha256(ids_path)}
    want_v = {'baseline': ({}, False), 'seed': ({}, True), 'real': ({'NYUv2': rs, 'DDAD': scenes_spec()}, False), 'real_seed': ({'NYUv2': rs, 'DDAD': scenes_spec()}, True),
              'x2': ({'NYUv2': {'kind': 'block', 'B': 16}, 'DDAD': {'kind': 'block', 'B': 160}}, False), 'x4': ({'NYUv2': {'kind': 'block', 'B': 32}, 'DDAD': {'kind': 'block', 'B': 320}}, False),
              'bstar': ({'NYUv2': {'kind': 'block', 'B': 64}, 'DDAD': {'kind': 'block', 'B': 640}}, False), 'ibims2': ({'iBims-1': {'kind': 'ibims', 'k': 2}}, False),
              'ibims4': ({'iBims-1': {'kind': 'ibims', 'k': 4}}, False)}
    check('the 9 runs of RULES change both sets as the table says; seed and real_seed take the alternate stream', V == want_v and len(L.NINE) == 9)
    dok, dwhy = drives_state()
    dv = variant_units(fm, 'drive') if dok else None
    check('drive: NYUv2 rooms and DDAD drive groups when scene_drives.json is committed; refused otherwise; unknown names refused',
          (dv is not None and dv[0]['NYUv2'] == rs and dv[0]['DDAD']['kind'] == 'drives' and dv[0]['DDAD']['sha256'] == L.sha256(L.SCENE_DRIVES) or (not dok and refused(variant_units, fm, 'drive')))
          and refused(variant_units, fm, 'nyu_b16') and refused(variant_units, fm, 'primary'), dwhy)

    # 12. flips on made-up outputs
    prog = 'e28_without_diode'
    base = ('head line\nplaces: NYUv2 157\nconstant | 7.9 [5.2, 10.7] | 1.0 [-0.5, 2.0] | -3.0 [-6.0, -1.0]\nruns above 0: 2 [\'a\', \'b\'] | 3.0 [1.0, 4.0]\n'
            'mixed | 2.0 [0.5, 3.0] | 1.0 [0.2, 1.5]\nnan line [nan, nan]\ntail | 4.0 [2.0, 6.0]\n')
    x2 = ('head line\nplaces: NYUv2 87\nconstant | 6.9 [-0.2, 10.7] | 1.0 [.5, 2.0] | -3.0 [-6.0, -1.0]\nruns above 0: 1 [\'a\'] | 3.0 [-1.0, 4.0]\n'
          'mixed now worded otherwise | 2.0 [0.5, 3.0]\nan inserted line [1.0, 2.0]\nnan line [nan, nan]\ntail | 4.0 [-2.0, 6.0]\n')
    seed = ('head line\nplaces: NYUv2 157\nconstant | 7.9 [5.3, 10.6] | 1.0 [.1, 2.0] | -3.0 [-6.1, -0.9]\nruns above 0: 2 [\'a\', \'b\'] | 3.0 [1.0, 4.0]\n'
            'mixed | 2.0 [0.5, 3.0] | 1.0 [0.2, 1.5]\nnan line [nan, nan]\ntail | 4.0 [2.0, 6.0]\n')
    claims = [dict(script='code/x12/e28_without_diode.py part 1', value_and_interval='7.9 [5.2, 10.7]', n_number='N1'), dict(script='code/c1_score.py', value_and_interval='x', n_number='N2'),
              dict(script='recount e28_without_diode.py part 2', value_and_interval='y', n_number='N3')]
    r12, n12, s12 = L.compare_variant({'baseline': base, 'x2': x2, 'seed': seed}, 'x2', prog, 'code/x12/e28_without_diode.py', claims)
    k12 = sorted((r['line'], r['interval_in_line'], r['kind'], r['line_aligned']) for r in r12)
    want12 = [(3, 1, 'unit flip', 'yes'), (3, 2, 'Monte Carlo edge (seed also flips)', 'yes'), (4, 1, 'unit flip', 'line not aligned'), (7, 1, 'unit flip', 'yes')]     # base line 7 = variant line 8
    check('flips x2: unit flip, Monte Carlo edge when seed flips, flip on a not-aligned line with a matching count, inserted line keeps later lines aligned', k12 == want12, json.dumps(k12))
    st12 = {(x['base_line'], x['status']) for x in n12}
    check('not-aligned list: count matches -> classified; counts differ -> not classified; inserted line listed; claims citing the program named',
          st12 == {(4, 'intervals classified (count matches)'), (5, 'interval counts differ: not classified'), ('', 'variant line with no baseline counterpart')}
          and all(x['claims_citing_program'] == '#0 #2' for x in n12) and s12['status'] == 'not aligned' and s12['unit_flips'] == 3 and s12['monte_carlo_edges'] == 1, json.dumps(sorted(map(str, st12))))
    cg = {(r['line'], r['interval_in_line']): r['claims_guide'] for r in r12}
    check('flips: claim guide by the printed ends', cg[(3, 1)] == 'match: #0 N1' and cg[(7, 1)].startswith('no end match; 2 claims cite'), json.dumps({str(k): v for k, v in cg.items()}))
    real = base.replace('[5.2, 10.7]', '[-1.0, 10.7]').replace('[-6.0, -1.0]', '[-6.0, 1.0]').replace('tail | 4.0 [2.0, 6.0]', 'tail | 4.0 [-2.0, 6.0]')
    real_seed = seed.replace('[5.3, 10.6]', '[-0.5, 10.6]').replace('tail | 4.0 [2.0, 6.0]', 'tail | 4.0 [2.5, 6.0]')
    r13 = L.compare_variant({'baseline': base, 'real': real, 'seed': seed, 'real_seed': real_seed}, 'real', prog, 'code/x12/e28_without_diode.py', claims)[0]
    k13 = sorted((r['line'], r['interval_in_line'], r['kind'], r['counted']) for r in r13)
    want13 = [(3, 1, 'unit flip (real_seed and seed differ too)', 'yes'), (3, 3, 'Monte Carlo edge (real_seed and seed agree)', 'no'), (7, 1, 'Monte Carlo edge (real_seed and seed agree)', 'no')]
    four = all(r['baseline_interval'] and r['variant_interval'] and r['seed_interval'] and r['real_seed_interval'] for r in r13)
    check('flips real: counted only when real_seed and seed differ too, else Monte Carlo edge; all four intervals listed', k13 == want13 and four, json.dumps(k13))
    r14 = L.compare_variant({'baseline': base, 'real': real, 'seed': seed, 'real_seed': None}, 'real', prog, 'code/x12/e28_without_diode.py', claims)[0]
    r15 = L.compare_variant({'baseline': base, 'seed': seed}, 'seed', prog, 'code/x12/e28_without_diode.py', claims)[0]
    r16 = L.compare_variant({'baseline': base, 'real_seed': real_seed, 'seed': seed}, 'real_seed', prog, 'code/x12/e28_without_diode.py', claims)[0]
    r17 = L.compare_variant({'baseline': base, 'x4': x2, 'seed': None}, 'x4', prog, 'code/x12/e28_without_diode.py', claims)[0]
    check('flips: real without real_seed not confirmed; seed rows are Monte Carlo edges; real_seed gives no rows of its own; no seed run marked',
          {r['kind'] for r in r14} == {'flip not confirmed: the seed or real_seed run is missing'} and {r['kind'] for r in r15} == {'seed-only flip (Monte Carlo edge)'} and not r16
          and {r['kind'] for r in r17} == {'unit flip; seed run missing'})
    base_c = "macro {'old': 0.141, 'gain': [11.1, 7.3, 14.9]} seeds resampled [11.1, 7.1, 15.1] per seed [10.4, -1.0, 12.6] \n"
    var_c = "macro {'old': 0.150, 'gain': [11.1, -0.3, 14.9]} seeds resampled [11.1, 7.1, 15.1] per seed [10.4, 1.0, 12.6] \n"
    r18 = L.compare_variant({'baseline': base_c, 'x2': var_c, 'seed': base_c}, 'x2', 'c1_score', 'code/c1_score.py', claims)[0]
    check('flips: c1 [point, low, high] lists count with (low, high), the "per seed" list does not', [(r['interval_in_line'], r['kind']) for r in r18] == [(1, 'unit flip')])
    check('masking of numbers', L.mask('a -0.5 +.2 1e-05 12 [3.0, -4] x22') == 'a # # # # [#, #] x#')
    check('interval classes at the printed level', [L.classify(*p) for p in (('0.1', '2'), ('0.0', '2'), ('-2', '-0.1'), ('-2', '0.0'), ('nan', '1'))] == ['above 0', 'includes 0', 'below 0', 'includes 0', 'undefined'])
    fa, fb = f'{root}/fid_a', f'{root}/fid_b'
    for d_ in (fa, fb):
        os.makedirs(d_)
        for p_ in L.PROGRAMS:
            open(f'{d_}/{p_["key"]}.out.txt', 'w').write('x [1.0, 2.0]\n' + ('A5 12 s\n' if d_ == fa else ''))
        open(f'{d_}/c1_score.verdict.json', 'w').write('{}')
    eq1 = L.all_identical(L.compare_outputs(fa, fb, ref_is_tree=False))
    open(f'{fb}/c1_score.verdict.json', 'w').write('{"x": 1}')
    eq2 = L.all_identical(L.compare_outputs(fa, fb, ref_is_tree=False))
    check('baseline against the fidelity run: equal apart from timing lines; a differing extra file is not equal', eq1 and not eq2)

    # 13. freeze guard (all six files) and refusal to overwrite
    fz = f'{root}/freeze'
    os.makedirs(fz)
    for n_ in L.FROZEN_FILES:
        open(f'{fz}/{n_}', 'w').write(n_+'\n')
    g0 = L.frozen_check(fz)[0]
    open(f'{fz}/HASHES.txt', 'w').write(''.join(f'{L.sha256(f"{fz}/{n_}")}  {n_}\n' for n_ in L.FROZEN_FILES[:-1]))
    g1 = L.frozen_check(fz)[0]
    open(f'{fz}/HASHES.txt', 'w').write(''.join(f'{L.sha256(f"{fz}/{n_}")}  {n_}\n' for n_ in L.FROZEN_FILES))
    g2 = L.frozen_check(fz)[0]
    open(f'{fz}/claims_map.json', 'a').write('changed\n')
    g3 = L.frozen_check(fz)[0]
    open(f'{fz}/claims_map.json', 'w').write('claims_map.json\n')
    os.remove(f'{fz}/r0_official.py')
    g4 = L.frozen_check(fz)[0]
    check('freeze guard: refuses without HASHES.txt, with one of the six unlisted, after a change, with a listed file missing; accepts all six matching',
          not g0 and not g1 and g2 and not g3 and not g4, json.dumps([g0, g1, g2, g3, g4]))
    check('registered outputs: an existing file and a path outside the mirror are refused', refused(L.fresh, f'{fz}/HASHES.txt', root) and refused(L.fresh, '/private/tmp/elsewhere_pu_test', root))

    # 14. CPU stop of the registered run
    rg = f'{root}/budget'
    os.makedirs(rg)
    open(f'{rg}/{L.LEDGER}', 'w').write(json.dumps({'cmd': 'variant x2', 'cpu_s': 69*60.})+'\n'+json.dumps({'cmd': 'variant x4', 'cpu_s': 59.})+'\n')
    B1 = L.Budget(rg)
    ok_left = 0 < B1.remaining() <= 1.
    open(f'{rg}/{L.LEDGER}', 'a').write(json.dumps({'cmd': 'variant bstar', 'cpu_s': 2.})+'\n')
    B2 = L.Budget(rg)
    stop = refused(B2.check, 'test')
    B2.record('selftest', 'refused', 0.)
    rec_ok = L.ledger_sum(f'{rg}/{L.LEDGER}') >= 70*60+1 and json.loads(open(f'{rg}/{L.LEDGER}').read().splitlines()[-1])['cmd'] == 'selftest'
    open(f'{rg}/{L.LEDGER}', 'a').write('not json\n')
    check('CPU stop: the ledger sums the registered subcommands; over 70 minutes a registered step stops; an unreadable ledger is refused',
          ok_left and stop and 'CPU stop' in str(stop) and rec_ok and refused(L.Budget, rg), str(stop)[:90])
    t1 = time.time()
    r = subprocess.run([L.PY, '-I', '-B', '-c', f'import sys; sys.path.insert(0, {L.HERE!r}); import pu_lib; pu_lib.limit_cpu(1)\nwhile True: pass'], capture_output=True, timeout=60)
    check('CPU stop inside a child: limit_cpu stops a busy program by SIGXCPU', r.returncode == -24, f'exit {r.returncode} after {time.time()-t1:.1f} s')

    # 15. claims that are not recounted (real claims_map.json: text only)
    cl = json.load(open(os.path.join(L.HERE, 'claims_map.json')))['claims']
    nr, c1 = L.not_recounted(cl)
    cat = {r['index']: r['category'] for r in nr}
    check('not recounted: per-photo places (a), CLAIM2 judge, K50 and X16 (b), x6_odds cites no recounted program; recounted claims not listed; c1_score claims named for (c)',
          all(cat.get(i, '').startswith('a: single photos') and 'partly' not in cat[i] for i in (10, 11, 12, 13, 14, 15, 51, 54, 56, 58)) and 'partly' in cat.get(9, '')
          and 'b: K50' in cat.get(57, '') and all('b: X16' in cat.get(i, '') for i in range(67, 73)) and all('b: the CLAIM2 judge' in cat.get(i, '') for i in (1, 4, 28, 29, 31, 33, 42))
          and 'cites no recounted program' in cat.get(62, '') and not any(i in cat for i in (5, 6, 16, 17, 25, 61, 74)) and {6, 25, 61} <= set(c1),
          f'{len(nr)} listed of {len(cl)}')

    n_fail = sum(not ok for _, ok in res)
    say(f'selftest: {len(res)-n_fail} of {len(res)} checks pass; made-up files in {root}; CPU {L.cpu_self()+L.cpu_children():.1f} s')
    return 1 if n_fail else 0


# ---------------------------------------------------------------- main

def main(argc: int, *argv: str) -> int:
    a = list(argv[1:])
    mirror = os.environ.get('PU_MIRROR', L.DEFAULT_MIRROR)
    if a[:1] == ['--mirror']:
        mirror, a = a[1], a[2:]
    if not a:
        print(__doc__)
        return 2
    if a[0] == '_child':
        return L.child_main(a[1])
    mp = L.mirror_paths(mirror)
    t0, c0 = time.time(), L.cpu_self()+L.cpu_children()
    cmd = a[0]
    rc, how = 0, 'done'
    registered = cmd in REGISTERED and not (cmd == 'fidelity' and '--tag' in a) and os.path.isdir(mp['root'])
    try:
        if registered:
            L.BUDGET = L.Budget(mp['reg'])
            L.BUDGET.check(f'start of "{" ".join(a)}"')
        if cmd == 'mirror':
            cmd_mirror(mp)
        elif cmd == 'fidelity':
            cmd_fidelity(mp, a[2] if a[1:2] == ['--tag'] else None)
        elif cmd == 'r0' and len(a) >= 2:
            cmd_r0(mp, a[1:])
        elif cmd == 'ladder' and a[1:2] in (['NYUv2'], ['DDAD']):
            cmd_ladder(mp, a[1])
        elif cmd == 'control' and a[1:2] in (['NYUv2'], ['DDAD']):
            cmd_control(mp, a[1])
        elif cmd == 'variant' and len(a) == 2:
            cmd_variant(mp, a[1])
        elif cmd == 'flips':
            cmd_flips(mp)
        elif cmd == 'notrecounted':
            cmd_notrecounted(mp)
        elif cmd == 'selftest':
            rc = selftest(mp)
        else:
            print(__doc__)
            return 2
    except BaseException as e:
        how = f'stopped: {type(e).__name__} {str(e)[:160]}'
        raise
    finally:
        used = L.cpu_self()+L.cpu_children()-c0
        if registered and L.BUDGET:
            L.BUDGET.record(' '.join(a), how, time.time()-t0)
            how += f'; registered run CPU {L.BUDGET.used()/60:.1f} of {L.BUDGET.limit/60:.0f} min'
        say(f'[{cmd}: {how}; {time.time()-t0:.0f} s wall, {used:.1f} CPU s]')
        if os.path.isdir(mp['root']):
            with open(f'{mp["root"]}/cpu_log.txt', 'a') as f:
                f.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")} {" ".join(a)}: {how}; {time.time()-t0:.0f} s wall, {used:.1f} CPU s\n')
    return rc


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
