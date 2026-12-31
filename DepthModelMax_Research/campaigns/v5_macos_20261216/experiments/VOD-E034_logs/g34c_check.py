"""VOD-E034 gate G34c (Amendment 34 section 5) on the plan and the fetched cohort.  Read-only except for its report
<logs>/g34c.json.  Exit 0 = pass, 1 = violation, 3 = HOLD (an input is missing).

Checks: the pinned frozen list and exclusion inputs; planned groups = the primary list plus listed replacements taken
from the reserve in order (at most 22 / 15); every group train bucket, exposed flag true, not native, not VOD-E033, not
V6-locked; frames per group as designed (short groups listed; none empty); Argoverse2 frames from the first camera;
nothing trimmed; cohort check ok with npz sha256 verification; downloads within the venue's cap.
"""
from __future__ import annotations

import argparse
import json

import e034lib as L


def frame_violations(frames: list, groups: dict):
    """(violations, short groups).  `groups`: (family, group) -> designed frames."""
    v, per, ids = [], {}, set()
    for f in frames:
        key = (f['dataset'], str(f['group']))
        per[key] = per.get(key, 0) + 1
        if f['id'] in ids:
            v.append(f'duplicate frame id {f["id"]}')
        ids.add(f['id'])
        if key not in groups:
            v.append(f'frame {f["id"]}: group {key} is not in the final plan')
        if f.get('role') != 'train' or f.get('split') != 'train':
            v.append(f'frame {f["id"]}: role/split {f.get("role")}/{f.get("split")}')
        if key[0] == 'Argoverse2' and not str(f.get('frame', '')).startswith('ring_front_left_'):
            v.append(f'frame {f["id"]}: camera of {f.get("frame")} is not the first camera')
    short = []
    for key, want in groups.items():
        n = per.get(key, 0)
        if n == 0:
            v.append(f'group {key}: no fetched frame and not replaced')
        elif n > want:
            v.append(f'group {key}: {n} frames > {want} designed')
        elif n < want:
            short.append(dict(dataset=key[0], group=key[1], planned=want, ok=n))
    return v, short


def check(P) -> dict:
    frozen = L.load_frozen(P.frozen)
    L.use_repo(P.repo)
    from research_reset.vodepth import assets as A
    from research_reset.vodepth import cohort as CO
    need = [P.plan_dir / 'plan.json', P.plan_dir / 'plan.sidecar.json', P.plan_dir / 'replacements.json',
            P.fetch_dir / 'plan_final.json', P.fetch_dir / 'replacements.json', P.frames,
            P.conf_root / 'frames.plan.json']
    missing = [str(p) for p in need if not p.is_file()]
    if missing:
        raise L.Hold(f'missing inputs: {missing}')
    v = []
    for name, path in (('candidates', P.candidates), ('native_frames', P.native), ('e033_exposure', P.e033_exposure)):
        if L.sha256_file(path) != frozen['inputs'][name][1]:
            v.append(f'exclusion input {path} differs from the frozen list record')
    side = json.loads((P.plan_dir / 'plan.sidecar.json').read_text())
    if L.sha256_file(P.plan_dir / 'plan.json') != side['plan_sha256']:
        v.append('plan.json differs from plan.sidecar.json')
    primary_plan = json.loads((P.plan_dir / 'plan.json').read_text())
    final = json.loads((P.fetch_dir / 'plan_final.json').read_text())
    records = json.loads((P.fetch_dir / 'replacements.json').read_text())
    planned_records = json.loads((P.plan_dir / 'replacements.json').read_text())
    for doc, label in ((primary_plan, 'plan'), (final, 'final plan')):
        if doc.get('trimmed'):
            v.append(f'{label}: trimmed groups')
    groups = {(g['dataset'], str(g['group'])): int(g['frames']) for g in final['groups']}
    if len(groups) != len(final['groups']):
        v.append('a group is planned twice')
    for fam in L.FAMILIES:
        order = [e['group'] for e in frozen['families'][fam]['order']]
        n = int(frozen['families'][fam]['primary_n'])
        first = [str(g['group']) for g in primary_plan['groups'] if g['dataset'] == fam]
        v += [f'{fam} plan: {p}' for p in L.check_replacements(order, n, L.MAX_REPLACEMENTS[fam],
                                                               planned_records[fam], first)]
        if records[fam][:len(planned_records[fam])] != planned_records[fam]:
            v.append(f'{fam}: the plan-time replacements were changed by the fetch')
        v += [f'{fam}: {p}' for p in L.check_replacements(order, n, L.MAX_REPLACEMENTS[fam], records[fam],
                                                          [g for f, g in groups if f == fam])]
    if any(f not in L.FAMILIES for f, _ in groups):
        v.append('a family outside the two registered ones is planned')
    for key, k in groups.items():
        if key[0] in L.FRAMES_PER_GROUP and k != L.FRAMES_PER_GROUP[key[0]]:
            v.append(f'group {key}: {k} frames planned, design {L.FRAMES_PER_GROUP[key[0]]}')
    cand, native, e033 = L.exclusion_sets(P)
    info = {(g['dataset'], str(g['group'])): g.get('info') for g in final['groups']}
    v += L.exclusion_violations(groups, candidates=cand, native=native, e033=e033, bucket=CO.bucket_of,
                                locked=lambda f, g: CO.firewall(f, g, info.get((f, g))))
    frames = L.read_jsonl(P.frames)
    fv, short = frame_violations(frames, groups)
    v += fv
    CO.ROLE_CAP['train'] = L.TRAIN_CAP
    rep = CO.check_plan(final, frames, data_root=P.conf_root, verify_npz=True,
                        s7_frames=A.REPO / 'research_reset' / 'architecture_v1' / 's7' / 'frames.jsonl')
    v += [f'cohort check: {p}' for p in rep['problems']]
    sidecar = json.loads((P.conf_root / 'frames.plan.json').read_text())
    if sidecar.get('plan_sha256') != L.sha256_file(P.fetch_dir / 'plan_final.json'):
        v.append('frames.plan.json does not name plan_final.json')
    try:
        licence = CO.licence_record(list(L.FAMILIES))
    except CO.LicenceMissing as e:
        licence = None
        v.append(f'licence record: {e}')
    cap, cap_record = L.resolve_download_cap(P.owner_caps, A.DOWNLOAD_CAP)
    used = A.Budget().used()
    if used > cap:
        v.append(f'ledger bytes {used} > download cap {cap}')
    return dict(t=L.now(), passed=not v, violations=v, groups={f: sum(k[0] == f for k in groups) for f in L.FAMILIES},
                frames=len(frames), short_groups=short, replacements=records, ledger_bytes=used,
                download_cap=cap_record, cohort_check=rep, licence=licence, frames_sha256=L.sha256_file(P.frames),
                plan_final_sha256=L.sha256_file(P.fetch_dir / 'plan_final.json'))


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser(prog='g34c_check.py')
    ap.add_argument('--repo', default=None)
    a = ap.parse_args(list(argv[1:argc]))
    try:
        P = L.Paths(L.repo_root(a.repo))
        res = check(P)
    except L.Hold as e:
        L.log(f'HOLD: {e}')
        return L.EXIT_HOLD
    except L.CheckFailed as e:
        L.log(f'FAIL: {e}')
        return L.EXIT_FAIL
    L.write_json(P.logs / 'g34c.json', res)
    print(json.dumps(dict(passed=res['passed'], groups=res['groups'], frames=res['frames'],
                          short_groups=len(res['short_groups']), ledger_bytes=res['ledger_bytes'],
                          violations=res['violations'][:20]), indent=1))
    if not res['passed']:
        L.log(f'FAIL: G34c, {len(res["violations"])} violation(s)')
        return L.EXIT_FAIL
    L.log('G34c passed')
    return L.EXIT_OK


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
