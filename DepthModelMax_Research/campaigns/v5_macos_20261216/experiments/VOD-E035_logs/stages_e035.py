"""VOD-E035 stages (Amendment 35).  Usage: stages_e035.py STAGE [--repo R] [--smoke]
                                         stages_e035.py check STAGE [--repo R] [--smoke]

A finished stage writes logs/done/STAGE.json with the driver digests and the sha256 of its inputs and outputs.  "check"
verifies that record: exit 0 done and unchanged, 6 not done, 3 (HOLD) done with other code, inputs or outputs.  Every
stage checks all earlier ones the same way before it starts.

  identity    pinned inputs, code identity, code event
  folds       freeze folds.json
  knockin     teacher-relative knock-in of H0 components on the train frames (RGB only)
  sw          w = 1 regression, then the reweighted allocation of each fold and of all groups
  buildcheck  rebuild H0 through the build path used for SW; the digest must be H0's
  fold0..2    per outer fold: H0, A, W and P (built and refitted on the other folds) read on the held-out frames
  gate        G35a, G35b and the admission decision (written before any label or dev frame is opened)
  reads       final arms (all train groups), frozen by digest; primary saved; then the dev_select rows
  trainread   H35b: the held-out predictions of the fold models against ground truth
  verdicts    H35a, H35b, descriptive tables, the Use rule

--smoke: 6 train frames, blocks 5-6, fold 0 only, synthetic labels instead of ground truth, a forced admission, and
every output under SMOKE_NOT_REGISTERED.  Nothing a smoke run writes is a result."""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import e035lib as L

STAGES = ('identity', 'folds', 'knockin', 'sw', 'buildcheck', 'fold0', 'fold1', 'fold2', 'gate', 'reads', 'trainread',
          'verdicts')


def progress(P, stage: str, done: int, total: int, what: str = '') -> None:
    L.write_json(P.logs / 'progress.json', dict(stage=stage, done=done, total=total, what=what, t=L.now()))


def frames_and_folds(P):
    """(train frames of this run, folds).  Smoke: the 6 smoke frames and their folds."""
    train, _, _ = L.split_frames(P)
    if P.smoke:
        frames, _ = L.smoke_folds(train)
    else:
        frames = train
    if not P.folds.is_file():
        raise L.Hold(f'{P.folds} is missing: run the folds stage first')
    doc = L.read_json(P.folds)
    if bool(doc.get('smoke')) != P.smoke:
        raise L.CheckFailed('folds.json belongs to another kind of run')
    L.check_folds(doc['folds'], frames)
    return frames, doc['folds']


def refit_blocks(P) -> tuple:
    return (5, 6) if P.smoke else L.REFIT_BLOCKS


# ------------------------------------------------------------------------------------------------ done records
def stage_files(P, stage: str) -> tuple:
    """(inputs, outputs) of a finished stage."""
    tags = ('0', 'final') if P.smoke else ('0', '1', '2', 'final')
    know, sw = [P.knockin / 'knockin.csv', P.knockin / 'knockin.json'], P.sw / 'sw.json'
    fold = lambda k: [P.gate / f'fold{k}_{n}.json' for n in ('inputs', 'H0', 'A', 'W', 'P')]
    if stage == 'folds':
        return [P.native], [P.folds]
    if stage == 'knockin':
        return [P.folds], [P.knockin / 'inputs.json', *know]
    if stage == 'sw':
        return [P.folds, *know], [P.sw / 'regression.json', sw, *(P.composed_file(t) for t in tags)]
    if stage == 'buildcheck':
        return [P.composed], [P.logs / 'buildcheck.json']
    if stage.startswith('fold'):
        return [P.folds, sw, P.composed_file(stage[4:])], fold(stage[4:])
    if stage == 'gate':
        return [P.folds, *(p for k in smoke_folds_used(P) for p in fold(k))], [P.decision]
    if stage == 'reads':
        out = [P.reads / 'reads.json']
        if out[0].is_file() and L.read_json(out[0])['dev_read']:
            out += [P.reads / 'final_arms.json', P.export / 'tensors.pt', P.export / 'map.json']
        return [P.decision, P.composed_file('final')], out
    if stage == 'trainread':
        out = [P.trainread / 'h35b.json']
        return [P.decision], out + ([P.trainread / 'per_frame.csv'] if L.read_json(out[0])['read'] else [])
    if stage == 'verdicts':
        return [P.decision, P.reads / 'reads.json', P.trainread / 'h35b.json'], [P.analysis / 'verdicts.json',
                                                                                 P.analysis / 'verdicts.txt']
    raise ValueError(stage)


def smoke_folds_used(P) -> tuple:
    return (0,) if P.smoke else tuple(range(L.N_OUTER))


def done_file(P, stage: str) -> Path:
    return P.logs / 'done' / f'{stage}.json'


def mark_done(P, stage: str) -> None:
    core = L.core_shas()
    inputs, outputs = ({str(p): L.sha256_file(p) for p in v} for v in stage_files(P, stage))
    L.write_json(done_file(P, stage), dict(stage=stage, smoke=P.smoke, t=L.now(), core_id=L.core_id(core), core=core,
                                           inputs=inputs, outputs=outputs))


def is_done(P, stage: str) -> bool:
    """False: not done.  True: done by this driver (or an accepted older one) and every file is as it was.  Else Hold."""
    f = done_file(P, stage)
    if not f.is_file():
        return False
    d, why = L.read_json(f), []
    if d['smoke'] != P.smoke or d['stage'] != stage:
        raise L.CheckFailed(f'{f} belongs to another run')
    if L.core_id(d['core']) not in L.accepted_cores(P):
        why.append(f'done by other driver code (core id {L.core_id(d["core"])[:12]}...)')
    for name, sha in {**d['inputs'], **d['outputs']}.items():
        if not Path(name).is_file():
            why.append(f'{name} is missing')
        elif L.sha256_file(name) != sha:
            why.append(f'{name} changed')
    if why:
        raise L.Hold(f'stage {stage} is marked done, but: ' + '; '.join(why) + f'.  Nothing was skipped or mixed.  Move '
                     f'{f} (and the stage folder, to start it from nothing) aside, or accept the older code in the code event')
    return True


def require_earlier(P, stage: str) -> None:
    for s in STAGES[1:STAGES.index(stage)]:
        if P.smoke and s in ('fold1', 'fold2'):
            continue
        if not is_done(P, s):
            raise L.Hold(f'stage {s} is not done; {stage} needs it')


# ------------------------------------------------------------------------------------------------ identity, folds
def stage_identity(P) -> int:
    import torch
    rep = dict(t=L.now(), smoke=P.smoke, repo=str(P.repo), torch=str(torch.__version__), driver_sha256=L.driver_shas())
    for path, want in ((P.native, L.MANIFEST_SHA), (P.spectra, L.SPECTRA_SHA), (P.composed, L.COMPOSED_SHA),
                       (P.export_check / 'verify_hyb221_export.py', L.VERIFY_SHA),
                       (P.export_check / 'build.json', L.BUILD_SHA), (P.rows_eq, L.ROWS_EQ_SHA),
                       (P.e024_row / 'per_image.csv', L.E024_CSV_SHA), (P.package, L.PACKAGE_SHA),
                       *((P.composed_pairs / f'{k.replace("-", "_")}.json', v) for k, v in L.COMPOSED_PAIR_SHA.items())):
        rep[str(path)] = L.check_sha(path, want)
    rep['code_identity'] = L.assert_identity()
    rep['code_event'] = L.code_event_status(P.events, rep['driver_sha256'])
    L.write_json(P.logs / 'identity.json', rep)
    L.Guard(P)
    if not P.smoke:
        L.require_code_event(P)
    L.log('identity and pinned inputs match')
    return L.EXIT_OK


def stage_folds(P) -> int:
    train, _, _ = L.split_frames(P)
    if P.smoke:
        _, folds = L.smoke_folds(train)
    else:
        folds = L.make_folds(train)
        L.check_folds(folds, train)
    doc = dict(smoke=P.smoke, amendment=L.AMENDMENT, manifest_sha256=L.MANIFEST_SHA, folds=folds)
    if P.folds.is_file():
        if L.read_json(P.folds) != json.loads(json.dumps(doc)):
            raise L.CheckFailed(f'{P.folds} exists and differs; the frozen folds are never rewritten')
        L.log('folds.json already frozen and identical')
    else:
        L.write_json(P.folds, doc)
        L.log(f'folds.json frozen, sha256 {L.sha256_file(P.folds)}')
    for f in L.FAMILIES:
        L.log(f'{f}: groups per outer fold ' + str([sum(v == k for g, v in folds['outer'].items() if g.startswith(f + '/'))
                                                   for k in range(L.N_OUTER)]))
    return L.EXIT_OK


# ------------------------------------------------------------------------------------------------ knock-in
def stage_knockin(P) -> int:
    import e035model as M
    from research_reset.vodepth import harness as HA
    frames, _ = frames_and_folds(P)
    L.stage_inputs(P.knockin / 'inputs.json', dict(smoke=P.smoke, folds_sha256=L.sha256_file(P.folds),
                                                   core=L.core_shas()), L.accepted_cores(P))
    path = P.knockin / 'frames.jsonl'
    rows = L.read_jsonl_tolerant(path)
    L.rewrite_jsonl(path, rows)
    done = {r['id'] for r in rows}
    V = M.variants()
    guard = L.Guard(P)
    teacher = M.setup(P)
    h0 = M.load_h0(P, teacher)
    bb = HA.teacher_backbone(teacher)
    T, S = list(bb.blocks), list(h0.blocks)
    sets = {n: [M.mixed_block(t, s, k in at, k in ml) for k, (t, s) in enumerate(zip(T, S))] for n, (at, ml) in V.items()}
    direct = {f: next(r['id'] for r in frames if r['family'] == f) for f in L.FAMILIES}
    t0 = time.time()
    with open(path, 'a') as fh:
        for i, f in enumerate(frames):
            if f['id'] in done:
                continue
            guard(f'knock-in frame {i}')
            x, out = M.rgb(f), {}
            rt = M.predict(teacher, x)
            for name, blocks in sets.items():
                with HA.swapped_blocks(bb, blocks):
                    rs = M.predict(teacher, x)
                out[name] = M.compare(rt, rs)
                if name == 'none' and not (np.array_equal(rt['depth'], rs['depth']) and out[name]['var'] == 0
                                           and out[name]['dls'] == 0 and np.array_equal(rt['valid'], rs['valid'])):
                    raise L.CheckFailed(f'{f["id"]}: the null knock-in is not exact')
                if name == 'all' and f['id'] == direct[f['family']]:
                    with M.student_in(teacher, h0):
                        rd = M.predict(teacher, x)
                    if not (np.array_equal(rd['depth'], rs['depth']) and rd['log_scale'] == rs['log_scale']):
                        raise L.CheckFailed(f'{f["id"]}: the full knock-in is not the H0 package output')
            fh.write(json.dumps(dict(id=f['id'], family=f['family'], group=f['group'], variants=out)) + '\n')
            fh.flush()
            os.fsync(fh.fileno())
            progress(P, 'knockin', i + 1, len(frames), f'{time.time() - t0:.0f} s')
            L.log(f'knock-in {i + 1}/{len(frames)} {f["family"]} ({time.time() - t0:.0f} s)')
    M.teacher_unchanged(teacher)
    rows = L.read_jsonl_tolerant(path)
    if sorted(r['id'] for r in rows) != sorted(f['id'] for f in frames) or any(set(r['variants']) != set(V) for r in rows):
        raise L.CheckFailed('the knock-in table is not complete')
    with open(P.knockin / 'knockin.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['id', 'family', 'group', 'variant', 'n', 'var', 'median', 'dls', 'dfocal'])
        for r in rows:
            for v, c in r['variants'].items():
                w.writerow([r['id'], r['family'], r['group'], v, c['n'], c['var'], c['median'], c['dls'], c['dfocal']])
    L.write_json(P.knockin / 'knockin.json', dict(smoke=P.smoke, t=L.now(), frames=len(rows), variants=sorted(V),
                                                  null_exact=True, seconds=time.time() - t0,
                                                  csv_sha256=L.sha256_file(P.knockin / 'knockin.csv')))
    return L.EXIT_OK


def knockin_rows(P) -> list:
    rec = L.read_json(P.knockin / 'knockin.json')
    L.check_sha(P.knockin / 'knockin.csv', rec['csv_sha256'])
    with open(P.knockin / 'knockin.csv', newline='') as fh:
        return list(csv.DictReader(fh))


# ------------------------------------------------------------------------------------------------ SW allocation
def stage_sw(P) -> int:
    import e035sw as SW
    L.use_repo(P.repo)
    frames, folds = frames_and_folds(P)
    tab = SW.load_tables(P)
    reg = SW.regression(tab)
    L.write_json(P.sw / 'regression.json', dict(reg, smoke=P.smoke, t=L.now()))
    L.log('w = 1 regression reproduces HYB221: ' + json.dumps(reg))
    rho = SW.component_rho(tab)
    rows, out = knockin_rows(P), {}
    budget = min(L.BUDGET, reg['dp_cost'])          # also "H0's parameter count or fewer" (Amendment 35 section 4, Arms)
    if budget != L.SOLVE_BUDGET:
        raise L.CheckFailed(f'solve budget {budget} is not the recorded {L.SOLVE_BUDGET}')
    for tag in (('0', 'final') if P.smoke else ('0', '1', '2', 'final')):
        fit, held, _ = L.fold_sets(folds, frames, tag)
        ids = {f['id'] for f in fit}
        use = [r for r in rows if r['id'] in ids]
        if {r['id'] for r in use} != ids or ids & {f['id'] for f in held}:
            raise L.CheckFailed(f'fold {tag}: the weight rows are not exactly the fit frames')
        w = SW.weights_from_rows(use, rho)
        doc = SW.solve(tab, w, True, budget)
        full = SW.solve(tab, w, True, L.BUDGET)     # recorded only: the solution without the extra H0-count limit
        doc.update(smoke=P.smoke, weight_ids=sorted(ids), weights={f'{c}{p}': v for (c, p), v in w.items()},
                   without_h0_count_limit=dict(planned_trunk_net=full['planned_trunk_net'],
                                               mlp_plan_digest=full['mlp_plan_digest'],
                                               rank_map_digest=full['rank_map_digest'],
                                               surrogate_change=full['e035']['surrogate_change']))
        out[tag] = SW.write_composed(P.composed_file(tag), doc, P)
        L.log(f'SW {tag}: trunk {doc["planned_trunk_net"]:,}, surrogate change '
              f'{100 * doc["e035"]["surrogate_change"]:.1f} %')
        for it in doc['e035']['items']:
            L.log(f'    {it["pair"]:>5} {it["matrix"]:<5} {it["h0"]} -> {it["choice"]}')
    L.write_json(P.sw / 'sw.json', dict(smoke=P.smoke, t=L.now(), folds=out, knockin_sha256=L.sha256_file(
        P.knockin / 'knockin.csv'), component_rho={f'{c}{p}': v for (c, p), v in rho.items()}, budget=budget,
        budget_note=L.BUDGET_NOTE))
    return L.EXIT_OK


def checked_composed(P, tag: str, fit) -> Path:
    rec = L.read_json(P.sw / 'sw.json')['folds'][tag]
    L.check_sha(P.composed_file(tag), rec['sha256'])
    if L.read_json(P.composed_file(tag))['weight_ids'] != sorted(f['id'] for f in fit):
        raise L.CheckFailed(f'composed file {tag}: its weights were not estimated on exactly the fit frames')
    return P.composed_file(tag)


def stage_buildcheck(P) -> int:
    import e035model as M
    guard = L.Guard(P)
    teacher = M.setup(P)
    t0 = time.time()
    _, rec = M.build_hyb(P, teacher, P.composed, guard)
    rec.update(smoke=P.smoke, seconds=time.time() - t0, t=L.now(), passed=rec['backbone_sha256'] == L.H0_DIGEST)
    L.write_json(P.logs / 'buildcheck.json', rec)
    L.log('build check: ' + json.dumps(rec))
    if not rec['passed']:
        raise L.CheckFailed('rebuilding H0 through the SW build path does not give the H0 digest')
    return L.EXIT_OK


# ------------------------------------------------------------------------------------------------ cross-fitted gate
def score_held(P, teacher, bb, arm: str, held, truth: dict, guard, keep: bool) -> dict:
    """Teacher-relative rows of `bb` on held-out frames; with `keep` the U depth is stored (frozen by sha256) for H35b."""
    import e035model as M
    rows = []
    with M.student_in(teacher, bb):
        for f in held:
            guard(f'gate {arm}')
            r = M.predict(teacher, M.rgb(f))
            row = dict(id=f['id'], family=f['family'], group=f['group'], **M.compare(truth[f['id']], r))
            if keep:
                row['prediction_sha256'] = M.save_prediction(P.preds / arm / f'{f["id"]}.npz', r)
            rows.append(row)
    return rows


def stage_fold(P, k: int) -> int:
    import e035model as M
    import e035o3 as O
    from research_reset.vodepth import harness as HA, p1
    frames, folds = frames_and_folds(P)
    fit, held, inner = L.fold_sets(folds, frames, str(k))
    composed = checked_composed(P, str(k), fit)
    P.gate.mkdir(parents=True, exist_ok=True)
    inputs = dict(smoke=P.smoke, fold=k, folds_sha256=L.sha256_file(P.folds), composed_sha256=L.sha256_file(composed),
                  core=L.core_shas(), held=[f['id'] for f in held], fit=[f['id'] for f in fit])
    L.stage_inputs(P.gate / f'fold{k}_inputs.json', inputs, L.accepted_cores(P))
    files = {a: P.gate / f'fold{k}_{a}.json' for a in ('H0', 'A', 'W', 'P')}
    guard = L.Guard(P)
    store = L.Store(P.resume / f'fold{k}', inputs, guard)
    teacher = M.setup(P)
    truth = {}
    for f in held:
        guard('gate teacher')
        truth[f['id']] = M.predict(teacher, M.rgb(f))
    base = dict(smoke=P.smoke, fold=k, held=inputs['held'], fit=inputs['fit'])

    def finish(arm, bb, rec, keep):
        t = time.time()
        rows = score_held(P, teacher, bb, arm, held, truth, guard, keep)
        L.write_json(files[arm], dict(base, arm=arm, backbone_sha256=HA.backbone_digest(bb), record=rec, rows=rows,
                                      t=L.now()))
        L.log(f'fold {k} arm {arm}: {len(rows)} held-out frames read ({time.time() - t:.0f} s)')
        progress(P, f'fold{k}', sum(p.is_file() for p in files.values()), 4, f'arm {arm} done')

    if not (files['H0'].is_file() and files['A'].is_file()):
        h0 = M.load_h0(P, teacher)
        finish('H0', h0, dict(kind='HYB221 package'), True)
        finish('A', h0, O.refit(teacher, h0, fit, inner, guard, refit_blocks(P), store=store, name='A'), True)
        store.clear('A_')
        del h0
        p1.free(HA.teacher_backbone(teacher).cls_token.device)
    if not (files['W'].is_file() and files['P'].is_file()):
        sw, rec = M.sw_model(P, teacher, composed, guard, store)
        guard('SW model ready', force=True)
        finish('W', sw, rec, False)
        finish('P', sw, dict(rec, refit=O.refit(teacher, sw, fit, inner, guard, refit_blocks(P), store=store, name='P')),
               True)
        del sw
    M.teacher_unchanged(teacher)
    store.clear()                       # no fold model stays on disk
    return L.EXIT_OK


def stage_gate(P) -> int:
    import e035stats as ST
    L.use_repo(P.repo)
    frames, folds = frames_and_folds(P)
    key = {f['id']: (f['family'], f['group']) for f in frames}
    use, want = smoke_folds_used(P), set()
    rows, shas = {a: [] for a in ('H0', 'A', 'W', 'P')}, {}
    composed, cores, accepted = L.read_json(P.sw / 'sw.json')['folds'], {}, L.accepted_cores(P)
    for k in use:                                       # one code version, the present folds and allocations
        p = P.gate / f'fold{k}_inputs.json'
        d = L.read_json(p)
        cores[f'fold{k}'] = L.core_id(d['core'])
        if cores[f'fold{k}'] not in accepted:
            raise L.Hold(f'{p}: fold {k} was computed by other driver code; the gate does not pool it')
        if d['folds_sha256'] != L.sha256_file(P.folds) or d['composed_sha256'] != composed[str(k)]['sha256']:
            raise L.CheckFailed(f'{p}: other folds or another allocation than sw.json')
        shas[p.name] = L.sha256_file(p)
    for k in use:
        fit, held, _ = L.fold_sets(folds, frames, str(k))
        fit_ids, held_ids = sorted(f['id'] for f in fit), sorted(f['id'] for f in held)
        want |= set(held_ids)
        for a in rows:
            p = P.gate / f'fold{k}_{a}.json'
            d = L.read_json(p)
            refit = d['record'].get('refit') or (d['record'] if a == 'A' else None)
            ok = (sorted(d['held']) == held_ids and sorted(d['fit']) == fit_ids and d['fold'] == k and d['arm'] == a
                  and sorted(r['id'] for r in d['rows']) == held_ids and d['smoke'] == P.smoke
                  and all((r['family'], r['group']) == key[r['id']] for r in d['rows'])
                  and (a in ('H0', 'W') or refit['fit_ids'] == fit_ids)
                  and (a != 'H0' or d['backbone_sha256'] == L.H0_DIGEST))
            if not ok:
                raise L.CheckFailed(f'{p} is not the held-out read of fold {k}, arm {a}')
            rows[a] += d['rows']
            shas[p.name] = L.sha256_file(p)
    if not P.smoke and want != set(key):
        raise L.CheckFailed('the held-out folds do not cover all train frames')
    arms = {a: dict(G35a=ST.g35a(rows[a], rows['H0'], 100 if P.smoke else L.DRAWS), G35b=ST.g35b(rows[a], rows['H0']))
            for a in L.ARMS}
    passed = {a: arms[a]['G35a']['passed'] and arms[a]['G35b']['passed'] for a in L.ARMS}
    adm = ST.admission(passed)
    if P.smoke:
        adm = dict(ST.admission(dict(P=True, A=True)), forced_by_smoke=True, computed=adm)
    doc = dict(experiment=L.EXPERIMENT, smoke=P.smoke, registered=not P.smoke, t=L.now(), passed=passed, admission=adm,
               arms=arms, frames=len(want), inputs=shas, labels_or_dev_frames_opened=False,
               code=dict(core=L.core_shas(), core_id=L.core_id(L.core_shas()), folds=cores, vodepth_identity=L.IDENTITY),
               note='W is gated for information only (it is never primary).  ' + L.STATS_NOTE)
    if P.decision.is_file():
        old = L.read_json(P.decision)
        if {k: v for k, v in old.items() if k != 't'} != {k: v for k, v in json.loads(json.dumps(doc)).items() if k != 't'}:
            raise L.CheckFailed('decision.json exists and differs; a written decision is never replaced')
    else:
        L.write_json(P.decision, doc)
        os.chmod(P.decision, 0o444)
    for a in L.ARMS:
        s, b = arms[a]['G35a'], arms[a]['G35b']
        L.log(f'{a}: G35a {"pass" if s["passed"] else "fail"} {s["pooled"]["point"]:+.1f} [UB '
              f'{s["pooled"].get("ub95", float("nan")):+.1f}] '
              + ', '.join(f'{f} {v["point"]:+.1f}' for f, v in s['families'].items())
              + f'; G35b {"pass" if b["passed"] else "fail"} d rms {b["difference"]["rms"]:+.2f}, d |mean| '
              f'{b["difference"]["abs_mean"]:+.2f} lp')
    L.log(f'admission: primary {adm["primary"]}, descriptive {adm["descriptive"]}')
    return L.EXIT_OK


def decision(P) -> dict:
    """The admission decision; every label or dev read goes through here."""
    if not P.decision.is_file():
        raise L.Hold('no decision.json: labels and dev frames stay closed until the gate decision is written')
    d = L.read_json(P.decision)
    if d['smoke'] != P.smoke:
        raise L.CheckFailed('decision.json belongs to another kind of run')
    for name, sha in d['inputs'].items():
        L.check_sha(P.gate / name, sha)
    if L.core_id(d['code']['core']) not in L.accepted_cores(P):
        raise L.Hold('decision.json was written by other driver code; accept it in the code event to go on')
    return d


# ------------------------------------------------------------------------------------------------ final arms, dev reads
def synthetic_manifest(P, frames) -> Path:
    """Smoke only: train RGB with invented planar depth labels and intrinsics.  Not ground truth."""
    root = P.smoke_data
    root.mkdir(parents=True, exist_ok=True)
    lines = []
    for i, f in enumerate(frames):
        with np.load(f['path'], allow_pickle=False) as z:
            rgb = z['rgb']
        hw = rgb.shape[-2:] if rgb.shape[0] == 3 else rgb.shape[:2]
        yy, xx = np.mgrid[0:hw[0], 0:hw[1]]
        depth = (2.0 + i + 1.5 * yy / hw[0] + 0.5 * xx / hw[1]).astype(np.float32)
        np.savez(root / f'{f["id"]}.npz', rgb=rgb, depth=depth, valid=np.ones(hw, bool),
                 k=np.array([[0.8, 0, 0.5], [0, 0.8 * hw[1] / hw[0], 0.5], [0, 0, 1.0]]))
        lines.append(json.dumps(dict(id=f['id'], family=f['family'], group=f['group'], split='train',
                                     bucket=f['bucket'], npz=f'{f["id"]}.npz', status='ok')))
    (root / 'frames.jsonl').write_text('\n'.join(lines) + '\n')
    return root / 'frames.jsonl'


def check_h0_row(P) -> dict:
    """The existing H0 dev row: this code identity, the H0 backbone, and ALL IDENTICAL to the E024 row."""
    from research_reset.vodepth import harness as HA
    g, ident = L.read_json(P.h0_gate), L.read_json(P.h0_row / 'identity.json')
    L.check_sha(P.e024_row / 'per_image.csv', L.E024_CSV_SHA)
    L.check_sha(P.rows_eq, L.ROWS_EQ_SHA)
    r = subprocess.run([sys.executable, str(P.rows_eq), '--ignore-model', str(P.h0_row), str(P.e024_row)],
                       capture_output=True, text=True)
    same = r.returncode == 0 and r.stdout.strip().splitlines()[-1] == 'ALL IDENTICAL'
    if not (g.get('passed') and g.get('code_identity') == L.IDENTITY and ident['student_sha256'] == L.H0_DIGEST
            and HA.row_code_identity(P.h0_row) == L.IDENTITY and same):
        raise L.CheckFailed('the existing H0 dev row is not the registered one')
    return dict(row=str(P.h0_row), rows_eq='ALL IDENTICAL', student_sha256=ident['student_sha256'])


def row_dirs(P, arms) -> dict:
    suffix = '_train' if P.smoke else '_dev'
    d = {'vitl': P.reads / f'L{L.TOKENS}{suffix}', 'vitb': P.reads / f'B{L.TOKENS}{suffix}',
         L.H0_LABEL: P.reads / f'{L.H0_LABEL}{suffix}' if P.smoke else P.h0_row}
    d.update({L.LABELS[a]: P.reads / f'{L.LABELS[a]}{suffix}' for a in arms})
    return d


def stage_reads(P) -> int:
    import e035model as M
    import e035o3 as O
    from research_reset.vodepth import harness as HA
    dec = decision(P)
    prim, arms = dec['admission']['primary'], [dec['admission']['primary'], *dec['admission']['descriptive']]
    if prim is None:
        L.log('neither P nor A passed the gate: no dev read (Amendment 35 section 6)')
        L.write_json(P.reads / 'reads.json', dict(smoke=P.smoke, dev_read=False))
        return L.EXIT_OK
    frames, folds = frames_and_folds(P)
    fit, _, inner = L.fold_sets(folds, frames, 'final')
    composed, blocks = checked_composed(P, 'final', fit), refit_blocks(P)
    inputs = dict(smoke=P.smoke, decision_sha256=L.sha256_file(P.decision), composed_sha256=L.sha256_file(composed),
                  core=L.core_shas())
    L.stage_inputs(P.reads / 'inputs.json', inputs, L.accepted_cores(P))
    guard = L.Guard(P)
    store = L.Store(P.resume / 'reads', inputs, guard)
    teacher = M.setup(P)
    # 1. all admitted arms are built from the train frames and frozen by digest before a dev frame is opened
    models, recs = {}, {}
    if 'W' in arms or 'P' in arms:
        sw, rec = M.sw_model(P, teacher, composed, guard, store)
        guard('SW model ready', force=True)
        models['W'], recs['W'] = (sw, O.fc2_state(sw, blocks)), rec
        if 'P' in arms:
            recs['P'] = dict(rec, refit=O.refit(teacher, sw, fit, inner, guard, blocks, store=store, name='P'))
            models['P'] = (sw, O.fc2_state(sw, blocks))
    h0 = M.load_h0(P, teacher)
    h0_state = M.state_cpu(h0)
    h0_fc2 = O.fc2_state(h0, blocks)
    if 'A' in arms:
        recs['A'] = dict(refit=O.refit(teacher, h0, fit, inner, guard, blocks, store=store, name='A'))
        models['A'] = (h0, O.fc2_state(h0, blocks))

    def install(arm):
        bb, state = models[arm]
        for k, wb in state.items():
            O.set_fc2(bb, k, wb)
        return bb

    digests = {a: HA.backbone_digest(install(a)) for a in arms}
    params = {a: HA.count_params(models[a][0]) for a in arms}
    if any(n > L.H0_BACKBONE_PARAMS for n in params.values()):
        raise L.CheckFailed(f'parameter counts {params} exceed H0')
    frozen = P.reads / 'final_arms.json'
    save = lambda: M.save_arm(P, teacher, install(prim), h0_state, dict(
        experiment=L.EXPERIMENT, arm=prim, record=recs[prim], composed=L.read_json(composed) if prim == 'P' else None), guard)
    if frozen.is_file():
        old = L.read_json(frozen)
        if old['backbone_sha256'] != digests:
            raise L.CheckFailed('the rebuilt final arms differ from the frozen digests; no further read')
        L.log('final arms rebuilt: digests equal the frozen ones')
        if not M.saved_arm_ok(P, old['saved']):
            L.log('the saved primary is missing or changed: writing it again from the arm with the frozen digest')
            L.write_json(frozen, dict(old, saved=save(), saved_again=[*old.get('saved_again', []), L.now()]))
    else:
        saved = save()
        L.write_json(frozen, dict(smoke=P.smoke, t=L.now(), primary=prim, arms=arms, backbone_sha256=digests,
                                  backbone_params=params, records=recs, saved=saved, dev_frames_opened_before_this=False))
        L.log(f'final arms frozen: {digests}')
    del h0_state
    M.teacher_unchanged(teacher)
    # 2. rows: controls, then the primary, then the descriptive arms
    opts = dict(row_max_minutes=60)
    if P.smoke:
        held = L.fold_sets(folds, frames, '0')[1]
        manifest = synthetic_manifest(P, held)
        opts.update(splits='train', dump_root=str(P.reads / 'dumps'))
    else:
        manifest = P.native
    out = {}
    guard('controls', force=True, extra=2 * 90_000_000)
    ctl = HA.controls(teacher, P.reads, manifest, M.DEVICE, **opts)
    out.update(ctl)
    todo = [(L.LABELS[a], a) for a in arms]
    if P.smoke:
        for k, wb in h0_fc2.items():
            O.set_fc2(h0, k, wb)
        out[L.H0_LABEL] = HA.read_backbone(h0, teacher=teacher, label=L.H0_LABEL, out_dir=P.reads, manifest=manifest,
                                           device=M.DEVICE, **opts)
    else:
        out[L.H0_LABEL] = check_h0_row(P)
    for i, (label, a) in enumerate(todo):
        guard(f'read {a}', force=True, extra=90_000_000)
        bb = install(a)
        r = HA.read_backbone(bb, teacher=teacher, label=label, out_dir=P.reads, manifest=manifest, device=M.DEVICE,
                             identity=dict(experiment=L.EXPERIMENT, arm=a, smoke=P.smoke), **opts)
        if r['student_sha256'] != digests[a]:
            raise L.CheckFailed(f'arm {a}: the model read is not the frozen one')
        out[label] = r
        L.write_json(P.reads / 'reads.json', dict(smoke=P.smoke, dev_read=True, primary=prim, arms=arms, rows=out))
        progress(P, 'reads', i + 1, len(todo), f'arm {a} read')
        L.log(f'arm {a}: {r["status"]}, {r["n_ok"]} frames ok')
    want = 3 if P.smoke else L.N_DEV
    for label, r in out.items():
        if r.get('status', 'complete') != 'complete':
            raise L.CheckFailed(f'row {label} is {r["status"]}: {r.get("error") or r.get("detail")}')
        if 'n_ok' in r and r['n_ok'] != want:       # a failed frame must not silently drop out of the verdict
            raise L.CheckFailed(f'row {label}: {r["n_ok"]} of {want} frames ok; no verdict on a partial row')
    store.clear()
    return L.EXIT_OK


# ------------------------------------------------------------------------------------------------ H35b
def score_pair(gt: np.ndarray, preds: dict, min_pixels: int = 50):
    """Per-row metrics of one frame on the common mask (GT valid and every row finite, positive and valid)."""
    from research_reset.vodepth import teacher_eval as TE
    m = np.isfinite(gt) & (gt > 0)
    for depth, valid in preds.values():
        if depth.shape != gt.shape:
            raise L.CheckFailed(f'prediction grid {depth.shape} != label grid {gt.shape}')
        m = m & valid & np.isfinite(depth) & (depth > 0)
    n = int(m.sum())
    if n < min_pixels:
        return n, None
    return n, {k: TE.ratio_metrics(np.sort(d[m] / gt[m])) for k, (d, _) in preds.items()}


def stage_trainread(P) -> int:
    import e035model as M
    import e035stats as ST
    dec = decision(P)
    L.use_repo(P.repo)
    from research_reset.vodepth import teacher_eval as TE
    prim = dec['admission']['primary']
    out = P.trainread / 'h35b.json'
    if prim is None:
        L.write_json(out, dict(smoke=P.smoke, read=False))
        L.log('no primary arm: H35b is not read')
        return L.EXIT_OK
    frames, folds = frames_and_folds(P)
    shas, by_id = {}, {f['id']: f for f in frames}
    for k in ((0,) if P.smoke else range(L.N_OUTER)):
        for a in ('H0', prim):
            for r in L.read_json(P.gate / f'fold{k}_{a}.json')['rows']:
                shas[(a, r['id'])] = r['prediction_sha256']
    ids = sorted({i for _, i in shas})
    if P.smoke:
        root = synthetic_manifest(P, [by_id[i] for i in ids]).parent
        src = {i: root / f'{i}.npz' for i in ids}
    else:
        src = {i: Path(by_id[i]['path']) for i in ids}
    data, rows, excluded = {('arm', 'U'): {}, ('h0', 'U'): {}}, [], []
    guard = L.Guard(P)
    for n_done, i in enumerate(ids):
        guard('H35b')
        f, preds = by_id[i], {}
        for name, a in (('arm', prim), ('h0', 'H0')):
            path = P.preds / a / f'{i}.npz'
            L.check_sha(path, shas[(a, i)])         # the predictions the gate decision was made with
            preds[name] = M.load_prediction(path)
        rgb, gt, k = TE.load_frame(dict(id=i, npz=str(src[i])), src[i].parent)
        _, gt, _, _ = TE.prepare_frame(rgb, gt, k, TE.MAX_AREA, 'error')
        n, met = score_pair(gt, preds, TE.MIN_PIXELS)
        if met is None:
            excluded.append(dict(id=i, pixels=n))
            continue
        for name, m in met.items():
            data[(name, 'U')][i] = dict(family=f['family'], group=f['group'], **m)
            rows.append(dict(id=i, family=f['family'], group=f['group'], model=name, n=n, **m))
        progress(P, 'trainread', n_done + 1, len(ids))
    TE.write_csv(P.trainread / 'per_frame.csv', rows)
    draws = 100 if P.smoke else L.DRAWS
    res = {m: ST.ratio(data, ('arm', 'U'), ('h0', 'U'), m, draws) for m in ('oracle_absrel', 'raw_absrel')}
    L.write_json(out, dict(smoke=P.smoke, read=True, primary=prim, frames=len(ids), scored=len(data[('arm', 'U')]),
                           excluded=excluded, oracle=res['oracle_absrel'], raw_descriptive=res['raw_absrel'], t=L.now(),
                           labels='SYNTHETIC (smoke)' if P.smoke else 'train ground truth',
                           protocol='common <= 0.4 MP, 1200 tokens, U readout, common mask of the two rows, held-out folds',
                           note=L.STATS_NOTE,
                           per_frame_sha256=L.sha256_file(P.trainread / 'per_frame.csv')))
    L.log('H35b read: ' + json.dumps(res['oracle_absrel']['pooled']))
    return L.EXIT_OK


# ------------------------------------------------------------------------------------------------ verdicts
def teacher_relative(rows: list, meta: dict, label: str, split: str) -> list:
    """Descriptive: shape variance, log-scale and focal difference to the ViT-L row on GT-valid pixels, from the dumps
    (float16 log ratios; the ground truth cancels in the difference)."""
    t = {r['id']: r for r in rows if r['model'] == 'vitl' and r['mode'] == 'U' and r['status'] == 'ok'}
    out = []
    for r in rows:
        if r['model'] != label or r['mode'] != 'U' or r['status'] != 'ok' or r['id'] not in t:
            continue
        lr = []
        for m in (label, 'vitl'):
            with np.load(Path(meta[(m, L.TOKENS, split)]['dump_dir']) / f'{r["id"]}.npz', allow_pickle=False) as z:
                lr.append(z['U'].astype(np.float64))
        d = 100 * (lr[0] - lr[1])
        d = d[np.isfinite(d)]
        q = t[r['id']]
        out.append(dict(id=r['id'], family=r['family'], group=r['group'], var=float(d.var()),
                        dls=100 * (r['log_metric_scale'] - q['log_metric_scale']),
                        dfocal=100 * float(np.log(r['pred_fx_n'] / q['pred_fx_n']))))
    return out


def stage_verdicts(P) -> int:
    import e035stats as ST
    dec = decision(P)
    L.use_repo(P.repo)
    from research_reset.vodepth import harness as HA, teacher_eval as TE
    prim = dec['admission']['primary']
    doc = dict(experiment=L.EXPERIMENT, smoke=P.smoke, registered=not P.smoke, t=L.now(), gate=dec['passed'],
               admission=dec['admission'], units='lp = 100 ln; group bootstrap, equal family weights, one-sided 95 %')
    if prim is None:
        doc['result'] = 'neither P nor A passed the train gate; no dev read; H0 stays the lead candidate'
        L.write_json(P.analysis / 'verdicts.json', doc)
        (P.analysis / 'verdicts.txt').write_text(doc['result'] + '\n')
        L.log(doc['result'])
        return L.EXIT_OK
    arms = [prim, *dec['admission']['descriptive']]
    dirs, split = row_dirs(P, arms), 'train' if P.smoke else 'dev_select'
    for label, d in dirs.items():
        if L.read_json(d / 'summary.json').get('status') != 'complete' or HA.row_code_identity(d) != L.IDENTITY:
            raise L.CheckFailed(f'row {label} ({d}) is not complete under the registered code identity')
    paths = [d / 'per_image.csv' for d in dirs.values()]
    rows, meta = TE.read_rows(paths), TE.run_meta(paths)
    TE.check_buckets(rows, 'error')
    n = 3 if P.smoke else L.N_DEV
    counts = {lab: min(len({r['id'] for r in rows if r['model'] == lab and r['mode'] == m and r['status'] == 'ok'})
                       for m in TE.MODES) for lab in dirs}      # frames scored 'ok' in every mode
    if set(counts.values()) != {n} or len({json.dumps(m['protocol'], sort_keys=True) for m in meta.values()}) != 1:
        raise L.CheckFailed(f'rows do not share {n} frames and one protocol: {counts}')
    A = TE.Analysis(rows, None, meta, 'common', 'frame', min_pixels=TE.MIN_PIXELS, need_curve=lambda key, mode: False)
    draws = 100 if P.smoke else L.DRAWS

    def cmp(a, b, mode, metric):
        t = HA.compare_table(A, ((a, L.TOKENS, split), mode), ((b, L.TOKENS, split), mode), metric, draws, L.SEED)
        if t['pooled'].get('status') != 'ok' or sorted(t['pooled']['families']) != sorted(L.FAMILIES):
            raise L.CheckFailed(f'{a} vs {b} {mode} {metric}: not estimable over the three families')
        return dict(pooled=ST.lp(t['pooled']), families={f: dict(ST.lp(r['log_ratio']), n_frames=r['n_frames'],
                                                                n_groups=r['n_groups']) for f, r in t['families'].items()})

    labs = {L.H0_LABEL: ('vitl', 'vitb'), **{L.LABELS[a]: (L.H0_LABEL, 'vitl', 'vitb') for a in arms}}
    table = {f'{s} - {r} | {mode} {metric}': cmp(s, r, mode, metric) for s, refs in labs.items() for r in refs
             for mode, metric in (('U', 'oracle_absrel'), ('K', 'oracle_absrel'), ('U', 'raw_absrel'),
                                  ('K', 'raw_absrel'), ('Kc', 'raw_absrel'))}
    get = lambda mode, metric: table[f'{L.LABELS[prim]} - {L.H0_LABEL} | {mode} {metric}']['pooled']
    h35a = get('U', 'oracle_absrel')
    tr = L.read_json(P.trainread / 'h35b.json')
    if not tr.get('read') or tr['primary'] != prim:
        raise L.CheckFailed('H35b was not read for the primary arm')
    h35b = tr['oracle']['pooled']
    rel = {lab: teacher_relative(rows, meta, lab, split) for lab in labs}
    tab = lambda v: {r['id']: dict(family=r['family'], group=r['group'], var=r['var']) for r in v}
    doc.update(
        primary=prim,
        H35a=dict(h35a, verdict=ST.superiority(h35a), statement='dev_select U oracle AbsRel, primary - H0 (primary)'),
        H35b=dict(h35b, verdict=ST.superiority(h35b), families=tr['oracle']['families'], scored=tr['scored'],
                  excluded=tr['excluded'], statement='the same statistic on the held-out train folds.  ' + L.STATS_NOTE),
        null_reading=ST.null_reading(h35a['point']),
        use=ST.use_rule(h35a, h35b, get('K', 'raw_absrel')['point'], get('U', 'raw_absrel')['point'],
                        dec['arms'][prim]['G35b']['passed']),
        descriptive=dict(
            comparisons=table, frames=counts, excluded=A.common_excluded, incomplete=A.incomplete,
            teacher_relative={lab: dict(scale=ST.scale_error(v), focal=ST.scale_error([dict(r, dls=r['dfocal']) for r in v]),
                                        shape_vs_h0=None if lab == L.H0_LABEL else ST.ratio(
                                            {('a', 'v'): tab(v), ('b', 'v'): tab(rel[L.H0_LABEL])}, ('a', 'v'), ('b', 'v'),
                                            'var', draws)) for lab, v in rel.items()}),
        inputs={str(p): L.sha256_file(p) for p in paths},
        note='No parity or generalisation claim follows.  dev_select has been read many times and HYB221 was selected on it.')
    P.analysis.mkdir(parents=True, exist_ok=True)
    TE.write_csv(P.analysis / 'per_image.csv', A.per_image())
    TE.write_csv(P.analysis / 'family_table.csv', A.family_table())
    L.write_json(P.analysis / 'verdicts.json', doc)
    f = lambda b: f'{b["point"]:+.2f} [LB {b.get("lb95", float("nan")):+.2f}, UB {b.get("ub95", float("nan")):+.2f}]'
    lines = [*(['SMOKE TEST ON SYNTHETIC LABELS: NOT A RESULT'] if P.smoke else []),
             f'VOD-E035 verdicts (common <= 0.4 MP, 1200 tokens, common mask; {doc["units"]})',
             f'Primary arm {prim}; descriptive {dec["admission"]["descriptive"]}',
             f'H35a {doc["H35a"]["verdict"]}: {f(h35a)}  dev_select U oracle, {prim} - H0 '
             f'({n - len(A.common_excluded)} of {n} frames; {len(A.common_excluded)} excluded from the common mask)',
             f'H35b {doc["H35b"]["verdict"]}: {f(h35b)}  held-out train folds, U oracle, {prim} - H0 '
             f'({tr["scored"]} of {tr["frames"]} frames)',
             f'  {L.STATS_NOTE}',
             f'Null reading (gate passed, dev point >= -0.3 lp): {"yes, no transfer" if doc["null_reading"] else "no"}',
             f'Use: {"NEW LEAD CANDIDATE" if doc["use"]["new_lead_candidate"] else "H0 stays the lead"} '
             f'{json.dumps(doc["use"]["checks"])}', '', 'Descriptive (pooled; then per family points)']
    lines += [f'  {k}: {f(v["pooled"])}  ' + ', '.join(f'{x} {y["point"]:+.2f}' for x, y in v['families'].items())
              for k, v in table.items()]
    lines += [f'  {lab} vs teacher: scale rms {v["scale"]["rms"]:.2f} |mean| {v["scale"]["abs_mean"]:.2f}, focal rms '
              f'{v["focal"]["rms"]:.2f} lp' + ('' if v['shape_vs_h0'] is None else
                                               f', shape variance vs H0 {f(v["shape_vs_h0"]["pooled"])}')
              for lab, v in doc['descriptive']['teacher_relative'].items()]
    (P.analysis / 'verdicts.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)
    return L.EXIT_OK


# ------------------------------------------------------------------------------------------------ command line
FOLDER = dict(knockin='knockin', sw='sw', fold0='gate', fold1='gate', fold2='gate', gate='gate', reads='reads',
              trainread='trainread', verdicts='analysis')
RUN = dict(identity=stage_identity, folds=stage_folds, knockin=stage_knockin, sw=stage_sw, buildcheck=stage_buildcheck,
           fold0=lambda P: stage_fold(P, 0), fold1=lambda P: stage_fold(P, 1), fold2=lambda P: stage_fold(P, 2),
           gate=stage_gate, reads=stage_reads, trainread=stage_trainread, verdicts=stage_verdicts)


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser(prog='stages_e035.py')
    ap.add_argument('stage', choices=(*STAGES, 'check'))
    ap.add_argument('of', nargs='?', choices=STAGES[1:])
    ap.add_argument('--repo', default=None)
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args(list(argv[1:argc]))
    if (a.stage == 'check') != (a.of is not None):
        ap.error('usage: STAGE, or check STAGE')
    try:
        P = L.Paths(L.repo_root(a.repo), a.smoke)
        if not P.smoke and Path(__file__).resolve().parent != P.logs.resolve():     # before anything is written
            raise L.Hold(f'a registered stage runs only from the installed folder {P.logs}; use --smoke here')
        L.use_repo(P.repo)
        if a.stage == 'identity':
            return stage_identity(P)
        L.assert_identity()
        if not P.smoke:
            L.require_code_event(P)
        if a.stage == 'check':
            return L.EXIT_OK if is_done(P, a.of) else L.EXIT_NOT_DONE
        require_earlier(P, a.stage)
        if a.stage not in FOLDER:
            rc = RUN[a.stage](P)
            if rc == L.EXIT_OK:
                mark_done(P, a.stage)
            return rc
        from research_reset.vodepth import assets as AS
        out = getattr(P, FOLDER[a.stage])
        config = dict(experiment=L.EXPERIMENT, amendment=L.AMENDMENT, stage=a.stage, smoke=P.smoke, tokens=L.TOKENS,
                      seed=L.SEED, draws=L.DRAWS, code_identity=L.IDENTITY, driver_sha256=L.driver_shas(),
                      folds_sha256=L.sha256_file(P.folds) if P.folds.is_file() else None)
        with AS.Experiment(out, [str(Path(__file__)), *argv[1:argc]], config) as exp:
            exp.rc = RUN[a.stage](P)
        L.assert_identity()
        if exp.rc == L.EXIT_OK:
            mark_done(P, a.stage)
        return exp.rc
    except L.Hold as e:
        L.log(f'HOLD: {e}')
        return L.EXIT_HOLD
    except L.CheckFailed as e:
        L.log(f'FAIL: {e}')
        return L.EXIT_FAIL
    except L.DiskStop as e:
        L.log(f'STOPPED by the disk guard: {e}.  Free scratch space, then run the same command again')
        return L.EXIT_DISK
    except L.GuardStop as e:
        L.log(f'STOPPED by the memory guard: {e}.  Finished work is kept; run the same command again')
        return L.EXIT_GUARD
    except RuntimeError as e:
        if type(e).__name__ == 'GuardError':            # teacher_eval's own memory or disk stop
            L.log(f'STOPPED by the harness guard: {e}.  Finished frames are kept; run the same command again')
            return L.EXIT_DISK if 'stopped_disk' in str(e) else L.EXIT_GUARD
        raise


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
