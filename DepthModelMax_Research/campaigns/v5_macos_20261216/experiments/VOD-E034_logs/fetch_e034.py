"""VOD-E034 fetch: the planned groups into <scratch>/vod/data/conf_exp1 through cohort.run_fetch (its refusals, byte
metering, done markers and conversion), with the registered replacement rule.  run_fetch is called directly (not the
`cohort fetch` command) because a replacement round is a new set of rows and `cohort fetch` refuses to rewrite
frames.jsonl of another plan; this script writes frames.jsonl, frames.plan.json and the checks once, at the end.

Usage: fetch_e034.py [--repo R] [--workers 4] [--resume] [--accept-failures]
A network or local fault never replaces a group (in-place retries, then HOLD; --resume retries the same groups).
An unreadable zip counts as a network fault (it is how a failed first read shows); a corrupt zip therefore HOLDs.
Needs: the frozen plan, the code event, a passed G34b, the owner's licence record.  Nothing is requested when the
projected bytes do not fit the download cap or the disk limits.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import time
from pathlib import Path

import e034lib as L
import plan_e034 as PL

FRAME_BYTES = {'ARKitScenes': 3_700_000, 'Argoverse2': 4_900_000}   # npz bytes per frame measured in VOD-E033
DUMP_BYTES = 1_000_000                                              # per frame and row, measured in VOD-E033
NETWORK_WORDS = ('connectionerror', 'connecttimeout', 'readtimeout', 'timed out', 'max retries', 'nameresolution',
                 'connection aborted', 'connection reset', 'connection refused', 'connection broken',
                 'remotedisconnected', 'network is unreachable', 'brokenpipe', 'chunkedencodingerror', 'protocolerror',
                 'http 5', 'http 408', 'http 429', 'server error', 'too many requests', 'sslerror', 'incompleteread',
                 'short read', 'server ignored range',
                 '408 client error', 'request timeout',   # raise_for_status form (Argoverse2 listing)
                 'badzipfile')     # zipfile turns an OSError of an ARKit zip's first range read into BadZipFile
TRUNCATED = re.compile(r': size \d+ != \d+')                       # prep net.Store.get_file, cut-off transfer
LOCAL_WORDS = ('no space left', 'npz file(s) are absent')           # this machine's fault, not the group's
NETWORK_RETRY_WAITS = (30, 120, 300)                               # seconds, in-place retries of the same groups


def done_marker(CO, row) -> Path:
    return Path(CO.STATE) / f'{CO.state_key(row, "native")}.json'


def precheck(CO, budget, rows: list, out_root: Path) -> dict:
    """Refuse before the first request if the projected download or the disk footprint does not fit."""
    A = CO.A
    todo = [r for r in rows if not done_marker(CO, r).is_file()]
    need = sum(r['est_bytes'] for r in todo)
    used = budget.used()
    if used + need > budget.cap:
        raise L.Hold(f'download cap: {used} used + {need} projected > {budget.cap}.  Nothing was requested.  Only '
                     'the owner can raise it (VOD-E034_logs/owner_caps.json)')
    frames = sum(r['frames'] for r in rows)
    data = sum(r['frames'] * FRAME_BYTES[r['dataset']] for r in todo)
    dumps = frames * DUMP_BYTES * len(L.ROWS)
    foot = A.footprint(A.SCRATCH, cap=None, min_free=None)
    extra = int(1.1 * (data + dumps))
    if foot + extra > A.DISK_CAP:
        raise L.Hold(f'disk cap: footprint {foot} + projected data and dumps {extra} > {A.DISK_CAP}.  Nothing was '
                     'requested.  A person decides what ledger-listed campaign data to remove')
    free = shutil.disk_usage(A._nearest_existing(out_root)).free
    if free - extra < A.MIN_FREE:
        raise L.Hold(f'free space: {free} - {extra} < {A.MIN_FREE}.  Nothing was requested')
    return dict(used=used, projected_download=need, footprint=foot, projected_disk=extra, free=free)


def group_outcomes(results: list):
    """run_fetch results -> (groups fetched with >= 1 ok frame, group -> {stage, reason}), keyed (family, group)."""
    ok, failed = [], {}
    for res in results:
        key = (res['row']['dataset'], res['row']['group'])
        n_ok = sum(f.get('status') == 'ok' for f in res['frames'])
        if res['status'] in ('ok', 'done_before') and n_ok:
            ok.append(key)
        elif res['status'] in ('ok', 'done_before'):
            why = '; '.join(sorted({str(f.get('reason')) for f in res['frames']})) or 'no frame listed'
            failed[key] = dict(stage='fetch', reason=f'no valid frame: {why}')
        else:
            failed[key] = dict(stage='fetch', reason=f'{res["status"]}: {res.get("reason")}')
    return ok, failed


def classify_failures(failed: dict):
    """(network-class keys, local-fault keys).  Neither says that the group itself cannot be fetched."""
    low = {k: v['reason'].lower() for k, v in failed.items()}
    local = [k for k, r in low.items() if any(w in r for w in LOCAL_WORDS)]
    net = [k for k, r in low.items() if k not in local and (any(w in r for w in NETWORK_WORDS) or TRUNCATED.search(r))]
    return net, local


def failure_guard(frozen, state, failed: dict, accept_outage: bool, accept_max: bool) -> None:
    """Holds before anything of a round is recorded: ANY network or local fault (whatever the count), or more
    failures than replacements left."""
    if not failed:
        return
    net, local = classify_failures(failed)
    if (net or local) and not accept_outage:
        first = (local + net)[0]
        raise L.Hold(f'{len(net)} network and {len(local)} local fault(s) among {len(failed)} failed group(s) (first: '
                     f'{first[0]} {first[1]}: {failed[first]["reason"]}); nothing of this round is recorded as failed '
                     'or replaced.  Rerun with --resume (driver: --resume fetch) when fixed: the same groups are '
                     'retried.  Only if a group is broken for good: add --accept-failures')
    if accept_max:
        return
    for fam in L.FAMILIES:
        n = sum(k[0] == fam for k in failed)
        left = L.MAX_REPLACEMENTS[fam] - sum(r['in'] is not None for r in state['records'][fam])
        if n > left:
            first = next(v['reason'] for k, v in failed.items() if k[0] == fam)
            raise L.Hold(f'{fam}: {n} failures in one round but {left} replacement(s) left (first: {first}); no '
                         'replacement recorded.  --accept-failures proceeds with the recorded shortfall')


def new_state(CO, frozen, plan_records: dict, budget) -> dict:
    return dict(records={f: plan_records[f] for f in L.FAMILIES}, failed={f: {} for f in L.FAMILIES},
                ok={f: [] for f in L.FAMILIES}, attempted={f: [] for f in L.FAMILIES},
                baseline={f: budget.used(f) for f in L.FAMILIES}, rounds=0)


def selection(frozen, pool_doc, state, fam):
    order = [e['group'] for e in frozen['families'][fam]['order']]
    unavailable = dict(pool_doc['unavailable'][fam])
    unavailable.update(state['failed'][fam])
    return L.select_with_replacement(order, int(frozen['families'][fam]['primary_n']), L.MAX_REPLACEMENTS[fam],
                                     unavailable, state['records'][fam])


def set_aside_partial_intrinsics(A, CO, rows: list) -> list:
    """prep ARKitScenes.fetch writes the .pincam files one by one and skips the download when the folder is not empty,
    so a fetch cut off there would later be read with a partial intrinsics set.  For every ARKit group about to be
    fetched without a done marker, an existing wide_intrinsics folder is renamed aside (nothing is deleted)."""
    moved = []
    for row in rows:
        if row['dataset'] != 'ARKitScenes' or CO.unsafe_ids(row) or done_marker(CO, row).is_file():
            continue
        d = Path(A.RAW) / 'arkitscenes' / str(row['info']['video']) / 'wide_intrinsics'
        if d.is_dir() and not d.is_symlink() and A._inside(d, Path(A.RAW)):
            aside = d.with_name(f'wide_intrinsics.partial-{time.time_ns()}')
            os.replace(d, aside)
            moved.append(str(aside))
    return moved


def fetch_rounds(frozen, pool_doc, state, run_round, save, accept: bool = False, waits=NETWORK_RETRY_WAITS,
                 sleep=time.sleep) -> dict:
    """Pure control flow.  run_round(rows, caps) -> cohort.run_fetch result; save(state) persists after each round.
    A round with a network fault records no failure: the same groups are retried after `waits`, then HOLD.
    `accept` (--accept-failures) lets the faults of one round through (the next round is guarded again) and waives the
    per-family maximum.  Returns family -> selected groups."""
    pool = pool_doc['pool']
    tries, accept_outage = 0, accept
    while True:
        rows, selected = [], {}
        for fam in L.FAMILIES:
            selected[fam], state['records'][fam] = selection(frozen, pool_doc, state, fam)
            done = set(state['ok'][fam])
            rows += [pool[fam][g] for g in selected[fam] if g not in done]
        save(state)
        if not rows:
            return selected
        caps = {}
        for fam in L.FAMILIES:
            attempted = set(state['attempted'][fam]) | {r['group'] for r in rows if r['dataset'] == fam}
            caps[fam] = state['baseline'][fam] + int(math.ceil(1.15 * sum(pool[fam][g]['est_bytes']
                                                                          for g in attempted)))
        state['rounds'] += 1
        L.log(f'fetch round {state["rounds"]}: {len(rows)} group(s); family byte guards {caps}')
        res = run_round(rows, caps)
        ok, failed = group_outcomes(res['results'])
        for fam, g in ok:
            state['ok'][fam].append(g)
        for fam in L.FAMILIES:
            state['attempted'][fam] = sorted(set(state['attempted'][fam])
                                             | {r['group'] for r in rows if r['dataset'] == fam})
        if res.get('stopped'):
            save(state)
            raise L.Hold(f'the fetch stopped on a cap: {res["stopped"]}; no group is replaced for a cap stop')
        missing = [(r['dataset'], r['group']) for r in rows
                   if (r['dataset'], r['group']) not in failed and (r['dataset'], r['group']) not in ok]
        if missing:
            save(state)
            raise L.Hold(f'run_fetch returned no result for {len(missing)} group(s)')
        save(state)
        net, local = classify_failures(failed)
        if net and not local and tries < len(waits):
            state['network_rounds'] = state.get('network_rounds', 0) + 1
            save(state)
            L.log(f'{len(net)} group(s) failed with network errors (first: {failed[net[0]]["reason"]}); nothing '
                  f'recorded, retry {tries + 1}/{len(waits)} in {waits[tries]} s')
            sleep(waits[tries])
            tries += 1
            continue
        failure_guard(frozen, state, failed, accept_outage, accept)
        if net or local:
            accept_outage = False                                  # one round only: no cascade into the reserves
        tries = 0
        for (fam, g), why in failed.items():
            state['failed'][fam][g] = why
            L.log(f'group not fetched: {fam} {g}: {why["reason"]}')


def finalize(P, CO, pool_doc, state, selected, licence, cap_record, budget, exp) -> int:
    out_root = P.conf_root
    rows = [pool_doc['pool'][f][g] for f in L.FAMILIES for g in selected[f]]
    ledger = dict(path=str(CO.A.LEDGER), used_after=budget.used(), cap=budget.cap)
    final = PL.make_plan(CO, rows, licence=licence, ledger=ledger,
                         note='VOD-E034 final cohort: primary list plus replacements (replacements.json)')
    text = json.dumps(final, indent=1, sort_keys=True, default=str) + '\n'
    plan_sha = L.sha256_bytes(text.encode())
    missing = []
    frames = CO.collect_done(final, 'native', CO.STATE, out_root=out_root, missing=missing)
    if missing:
        L.log(f'FAIL: done markers name npz files absent under {out_root}: {missing[:3]}')
        return L.EXIT_FAIL
    check = CO.check_plan(final, frames, data_root=out_root,
                          s7_frames=CO.A.REPO / 'research_reset' / 'architecture_v1' / 's7' / 'frames.jsonl')
    if not check['ok']:
        exp.write('check_failed.json', check)
        L.log(f'FAIL: cohort check after fetch: {check["problems"][:10]}')
        return L.EXIT_FAIL
    refusal = CO.frames_plan_refusal(out_root, final, plan_sha, 'native', CO.STATE)
    if refusal:
        raise L.Hold(refusal)
    out_root.mkdir(parents=True, exist_ok=True)
    (P.fetch_dir / 'plan_final.json').write_text(text)
    L.write_json(P.fetch_dir / 'replacements.json', state['records'])
    CO.A.write_json_atomic(out_root / CO.PLAN_SIDECAR, dict(plan=str(P.fetch_dir / 'plan_final.json'),
                                                            plan_sha256=plan_sha, layout='native'))
    lines = ''.join(json.dumps(f, sort_keys=True, default=str) + '\n' for f in frames)
    (P.fetch_dir / 'frames.jsonl').write_text(lines)
    with open(P.fetch_dir / 'per_image.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(CO.PER_IMAGE_FIELDS))
        w.writeheader()
        for r in frames:
            w.writerow(CO.per_image_row(r))
    per = {}
    for r in frames:
        per[(r['dataset'], r['group'])] = per.get((r['dataset'], r['group']), 0) + 1
    short = [dict(dataset=g['dataset'], group=g['group'], planned=g['frames'], ok=per.get((g['dataset'], g['group']), 0))
             for g in rows if per.get((g['dataset'], g['group']), 0) != g['frames']]
    exp.write('summary.json', dict(
        status='complete', frames_file=str(out_root / 'frames.jsonl'), frames_sha256=L.sha256_bytes(lines.encode()),
        frames_ok=len(frames), groups={f: len(selected[f]) for f in L.FAMILIES}, replacements=state['records'],
        shortfall={f: sum(r['in'] is None for r in state['records'][f]) for f in L.FAMILIES}, short_groups=short,
        plan_final_sha256=plan_sha, bytes={f: budget.used(f) for f in L.FAMILIES},
        bytes_by_this_fetch={f: budget.used(f) - state['baseline'][f] for f in L.FAMILIES},
        total_bytes=budget.used(), download_cap=cap_record, check=check, licence=licence,
        footprint=CO.A.footprint(CO.A.SCRATCH, cap=None, min_free=None)))
    # commit point, written last: killed before it, --resume redoes this function from the done markers (nothing is
    # fetched again); after it, summary.json already vouches for the file
    tmp = out_root / 'frames.jsonl.tmp'
    tmp.write_text(lines)
    os.replace(tmp, out_root / 'frames.jsonl')
    L.log(f'fetch complete: {len(frames)} frames, groups { {f: len(selected[f]) for f in L.FAMILIES} }, ledger '
          f'{budget.used()} B of {budget.cap} B')
    return L.EXIT_OK


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser(prog='fetch_e034.py')
    ap.add_argument('--repo', default=None)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--accept-failures', action='store_true')
    a = ap.parse_args(list(argv[1:argc]))
    try:
        P = L.Paths(L.repo_root(a.repo))
        frozen = L.load_frozen(P.frozen)
        L.require_code_event(P)
        L.require_g34b(P)
        if P.conf_dir.is_dir() and any(P.conf_dir.iterdir()):
            raise L.Hold(f'{P.conf_dir} is not empty: replacements and fetches are decided before any prediction')
        for name in ('plan.json', 'pool.json', 'plan.sidecar.json'):
            if not (P.plan_dir / name).is_file():
                raise L.Hold(f'no frozen plan ({P.plan_dir / name} missing)')
        side = json.loads((P.plan_dir / 'plan.sidecar.json').read_text())
        if L.sha256_file(P.plan_dir / 'plan.json') != side['plan_sha256'] \
                or L.sha256_file(P.plan_dir / 'pool.json') != side['pool_sha256']:
            raise L.CheckFailed('plan.json or pool.json differs from plan.sidecar.json')
        if P.frames.exists():
            s = P.fetch_dir / 'summary.json'
            if s.is_file():
                j = json.loads(s.read_text())
                if j.get('status') == 'complete' and j.get('frames_sha256') == L.sha256_file(P.frames):
                    L.log('fetch already complete')
                    return L.EXIT_OK
            raise L.Hold(f'{P.frames} exists but the fetch record is not complete for it')
        state_path = P.fetch_dir / 'fetch_state.json'
        if P.fetch_dir.is_dir() and any(P.fetch_dir.iterdir()) and not a.resume:
            raise L.Hold(f'{P.fetch_dir} holds partial records; pass --resume (driver: --resume fetch)')
        L.use_repo(P.repo)
        L.vodepth_identity()
        from research_reset.vodepth import assets as A
        from research_reset.vodepth import cohort as CO
        try:
            licence = CO.licence_record(list(L.FAMILIES))
        except CO.LicenceMissing as e:
            raise L.Hold(f'licence record: {e}.  The owner accepts the licences; the driver never writes the record')
        A.setup()
        cap, cap_record = L.resolve_download_cap(P.owner_caps, A.DOWNLOAD_CAP)
        A.DOWNLOAD_CAP = cap
        CO.ROLE_CAP['train'] = L.TRAIN_CAP
        budget = A.Budget()
        if not A._inside(P.frames, A.ROOT):
            raise L.Hold(f'{P.conf_root} is outside the scratch root {A.ROOT}')
        plan = json.loads((P.plan_dir / 'plan.json').read_text())
        check = CO.check_plan(plan)
        if not check['ok']:
            raise L.CheckFailed(f'plan check failed: {check["problems"][:10]}')
        pool_doc = json.loads((P.plan_dir / 'pool.json').read_text())
        if state_path.is_file():
            state = json.loads(state_path.read_text())
        else:
            state = new_state(CO, frozen, json.loads((P.plan_dir / 'replacements.json').read_text()), budget)
        rows = [pool_doc['pool'][f][g] for f in L.FAMILIES for g in selection(frozen, pool_doc, state, f)[0]]
        pre = precheck(CO, budget, rows, P.conf_root)
        L.log(f'download cap {cap} B ({cap_record["source"]}); precheck {pre}')
        config = dict(amendment=L.AMENDMENT, stage='fetch', out_root=str(P.conf_root), workers=a.workers,
                      plan_sha256=side['plan_sha256'], role_caps=CO.ROLE_CAP, download_cap=cap_record,
                      precheck=pre, code_identity=L.IDENTITY, driver_sha256=L.driver_shas())
        with A.Experiment(P.fetch_dir, [str(Path(__file__)), *argv[1:argc]], config, budget) as exp:
            def run_round(todo, caps):
                for path in set_aside_partial_intrinsics(A, CO, todo):
                    L.log(f'intrinsics of an unfinished fetch set aside: {path}')
                return CO.run_fetch(dict(plan, groups=todo), families=list(L.FAMILIES), roles=['train'], caps=caps,
                                    layout='native', out_root=P.conf_root, state_dir=CO.STATE, budget=budget,
                                    workers=a.workers, exp=exp.path)
            selected = fetch_rounds(frozen, pool_doc, state, run_round,
                                    lambda s: L.write_json(state_path, s), a.accept_failures)
            exp.rc = finalize(P, CO, pool_doc, state, selected, licence, cap_record, budget, exp)
        return exp.rc
    except L.Hold as e:
        L.log(f'HOLD: {e}')
        return L.EXIT_HOLD
    except L.CheckFailed as e:
        L.log(f'FAIL: {e}')
        return L.EXIT_FAIL


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
