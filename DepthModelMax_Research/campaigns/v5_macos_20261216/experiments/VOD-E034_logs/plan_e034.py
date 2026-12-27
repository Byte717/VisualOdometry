"""VOD-E034 plan: the frozen primary list (ARKitScenes 216 groups x 2 frames, Argoverse2 150 x 1) planned with the
cohort tool's own listing, group pick, frame-count, byte-estimate and check code.  Metadata only: no frame is fetched.

Usage: plan_e034.py [--repo R] [--dry-list] [--resume] [--accept-failures]
  --dry-list          print the groups that would be planned; no import of the cohort tool, no network, no file written
  --resume            an earlier planning attempt left partial records and no plan.json
  --accept-failures   proceed although planning failures look systematic (lead decision)

Writes <experiments>/VOD-E034_cohort_plan/: plan.json (vod-cohort-plan/1, never overwritten), pool.json (the planned
row of every plannable frozen group, so the fetch can take reserve groups without a new listing), replacements.json,
plan.sidecar.json (sha256s, caps, listing bytes) and the usual assets.Experiment records.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import e034lib as L


def one_group_policy(CO, family: str, groups: int = 1) -> dict:
    per = L.FRAMES_PER_GROUP[family]
    return dict(CO.POLICY[family], dev_frames=0, train_frames=per * groups, train_per_group=per)


def check_order(CO, family: str, order: list) -> None:
    """The frozen order must be cohort.pick_role's salted hash order."""
    got = [r['group'] for r in CO.net.deterministic_pick([dict(group=g) for g in order], lambda r: r['group'],
                                                          len(order), f'{CO.SALT}-train:{family}')]
    if got != list(order):
        raise L.CheckFailed(f'{family}: the frozen order is not the pick_role order')


def build_pool(CO, family: str, entries: list, info: dict):
    """(group -> planned row, group -> {stage, reason}) for every group of the frozen order.  `info`: group -> the
    listing's info (cohort.list_family)."""
    pool, unavailable = {}, {}
    for rank, e in enumerate(entries):
        g = e['group']

        def no(reason):
            unavailable[g] = dict(stage='plan', reason=reason)
        if g not in info:
            no('not in the family listing')
            continue
        why = CO.firewall(family, g, info[g])
        if why:
            no(f'firewall: {why}')
            continue
        b = CO.bucket_of(family, g)
        if CO.role_of(b) != 'train':
            no(f'bucket {b} is not train')
            continue
        exposure = ['cohort-tool exposed flag (manifests/vod_cohort_plan_e033.candidates.jsonl)']
        if e.get('in_a1_list'):
            exposure.append('a1 exposure list')
        row = dict(dataset=family, group=g, bucket=b, role='train', info=dict(info[g]), exposure=exposure)
        if CO.unsafe_ids(row):
            no(f'unsafe id(s) {CO.unsafe_ids(row)}')
            continue
        try:
            picks, _ = CO.pick_role(family, [row], 'train', one_group_policy(CO, family), None)
        except Exception as err:  # noqa: BLE001  (a group that cannot be planned: replaced, listed)
            no(f'{type(err).__name__}: {err}')
            continue
        if len(picks) != 1 or picks[0]['frames'] != L.FRAMES_PER_GROUP[family]:
            no('the cohort tool picked no frames')
            continue
        pool[g] = dict(picks[0], rank=rank)
    return pool, unavailable


def make_plan(CO, rows: list, *, licence, ledger: dict, note: str) -> dict:
    """A vod-cohort-plan/1 document over `rows` (role train), checked by cohort.check_plan."""
    rows = sorted(rows, key=lambda g: (g['role'], g['dataset'], g['group']))
    families, policy, recommended = {}, {}, {}
    for fam in L.FAMILIES:
        mine = [g for g in rows if g['dataset'] == fam]
        policy[fam] = one_group_policy(CO, fam, len(mine))
        families[fam] = dict(status='planned', picks={'train': dict(groups=len(mine),
                             frames=sum(g['frames'] for g in mine), est_bytes=sum(g['est_bytes'] for g in mine))},
                             policy=policy[fam])
        recommended[fam] = int(math.ceil(CO.A.OVERSIZE * sum(g['est_bytes'] for g in mine)))
    plan = dict(schema='vod-cohort-plan/1', created=L.now(), salt=CO.SALT,
                buckets={r: [lo, hi] for r, lo, hi in CO.BUCKETS}, selection_roles=CO.SELECTION_ROLE, policy=policy,
                firewall=CO.FIREWALL_DOC, licence=licence, exposure=dict(note=note), families=families, groups=rows,
                trimmed=[], role_caps=dict(CO.ROLE_CAP), fetch_default_families=list(L.FAMILIES),
                recommended_max_bytes=recommended, ledger=ledger, complete=True, amendment=L.AMENDMENT,
                frozen_sha256=L.FROZEN_SHA)
    plan['check'] = CO.check_plan(plan)
    return plan


def dry_list(frozen: dict) -> int:
    for fam in L.FAMILIES:
        sec = frozen['families'][fam]
        n = int(sec['primary_n'])
        for i, e in enumerate(sec['order'][:n]):
            print(f'{fam} {i + 1:3d}/{n} {e["group"]} bucket={e["bucket"]} frames={L.FRAMES_PER_GROUP[fam]} '
                  f'a1={int(bool(e.get("in_a1_list")))}')
        a1 = sum(bool(e.get('in_a1_list')) for e in sec['order'][:n])
        print(f'# {fam}: {n} primary groups, {n * L.FRAMES_PER_GROUP[fam]} frames, {a1} in the a1 list, '
              f'{len(sec["order"]) - n} reserve, at most {L.MAX_REPLACEMENTS[fam]} replacements')
    return 0


def run(P, frozen, CO, budget, exp, licence, cap_record, accept: bool) -> int:
    used0 = budget.used()
    pool_all, unavailable_all, records_all, rows = {}, {}, {}, []
    for fam in L.FAMILIES:
        entries = frozen['families'][fam]['order']
        order = [e['group'] for e in entries]
        primary_n = int(frozen['families'][fam]['primary_n'])
        check_order(CO, fam, order)
        L.log(f'{fam}: listing (metadata only)')
        try:
            ds = CO.readers(fam, budget, budget.used(fam) + CO.LISTING_CAP, purpose='listing')
            cands, _ids, _sample, _facts = CO.list_family(fam, ds)
        except Exception as e:  # noqa: BLE001  (a listing failure is not a group failure)
            raise L.Hold(f'{fam}: listing failed, no group replaced ({type(e).__name__}: {e}); rerun with --resume')
        info = {str(c['group']): c['info'] for c in cands}
        pool, unavailable = build_pool(CO, fam, entries, info)
        bad = [g for g in order[:primary_n] if g in unavailable]
        if len(bad) > L.MAX_REPLACEMENTS[fam] and not accept:
            raise L.Hold(f'{fam}: {len(bad)} primary groups cannot be planned (> {L.MAX_REPLACEMENTS[fam]}); first: '
                         f'{bad[0]}: {unavailable[bad[0]]["reason"]}.  Check the listing; --accept-failures proceeds')
        selected, records = L.select_with_replacement(order, primary_n, L.MAX_REPLACEMENTS[fam], unavailable)
        pool_all[fam], unavailable_all[fam], records_all[fam] = pool, unavailable, records
        rows += [pool[g] for g in selected]
        L.log(f'{fam}: {len(selected)} groups planned, {len(records)} replacement record(s)')
    kept, dropped = CO.trim_to_caps(rows)
    if dropped or len(kept) != len(rows):
        exp.write('trim_refused.json', dict(dropped=dropped, role_caps=CO.ROLE_CAP))
        L.log(f'FAIL: the role cap {CO.ROLE_CAP["train"]} B would trim {len(dropped)} group(s); no plan written')
        return L.EXIT_FAIL
    ledger = dict(path=str(CO.A.LEDGER), used_before=used0, used_after=budget.used(), cap=budget.cap)
    plan = make_plan(CO, rows, licence=licence, ledger=ledger,
                     note='VOD-E034 frozen list; every group is exposed (cohort-tool flag); see Amendment 34')
    if not plan['check']['ok']:
        exp.write('plan.incomplete.json', plan)
        L.log(f'FAIL: cohort check: {plan["check"]["problems"][:10]}')
        return L.EXIT_FAIL
    pool_doc = dict(pool=pool_all, unavailable=unavailable_all)
    L.write_json(P.plan_dir / 'pool.json', pool_doc)
    L.write_json(P.plan_dir / 'replacements.json', records_all)
    text = json.dumps(plan, indent=1, sort_keys=True, default=str) + '\n'
    with open(P.plan_dir / 'plan.json', 'x') as f:
        f.write(text)
    est = {fam: sum(g['est_bytes'] for g in rows if g['dataset'] == fam) for fam in L.FAMILIES}
    side = dict(plan_sha256=L.sha256_bytes(text.encode()), pool_sha256=L.sha256_file(P.plan_dir / 'pool.json'),
                frozen_sha256=L.FROZEN_SHA, role_cap=CO.ROLE_CAP['train'], download_cap=cap_record,
                listing_bytes_charged=budget.used() - used0, est_bytes=est, est_bytes_total=sum(est.values()),
                ledger_used=budget.used(), driver_sha256=L.driver_shas())
    L.write_json(P.plan_dir / 'plan.sidecar.json', side)
    exp.write('summary.json', dict(status='complete', **{k: side[k] for k in side if k != 'driver_sha256'},
                                   groups={f: sum(g['dataset'] == f for g in rows) for f in L.FAMILIES},
                                   replacements=records_all, check=plan['check'],
                                   per_image='not applicable (plan has no images)'))
    L.log(f'plan frozen: {P.plan_dir / "plan.json"} sha256 {side["plan_sha256"]}; listing bytes '
          f'{side["listing_bytes_charged"]}; projected fetch {side["est_bytes_total"]} B; download cap '
          f'{cap_record["download_cap"]} ({cap_record["source"]}), used {budget.used()}')
    return L.EXIT_OK


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser(prog='plan_e034.py')
    ap.add_argument('--repo', default=None)
    ap.add_argument('--dry-list', action='store_true')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--accept-failures', action='store_true')
    a = ap.parse_args(list(argv[1:argc]))
    try:
        P = L.Paths(L.repo_root(a.repo))
        frozen = L.load_frozen(P.frozen)
        if a.dry_list:
            return dry_list(frozen)
        L.require_code_event(P)
        if (P.plan_dir / 'plan.json').exists():
            raise L.Hold(f'{P.plan_dir / "plan.json"} already exists (a frozen plan); it is not overwritten')
        if P.plan_dir.is_dir() and any(P.plan_dir.iterdir()) and not a.resume:
            raise L.Hold(f'{P.plan_dir} holds partial records; pass --resume (driver: --resume plan)')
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
        CO.ROLE_CAP['train'] = L.TRAIN_CAP                # in place: trim_to_caps and check_plan read this dict
        budget = A.Budget()
        L.log(f'download cap {cap} B ({cap_record["source"]}); used {budget.used()} B; train-role cap {L.TRAIN_CAP} B')
        config = dict(amendment=L.AMENDMENT, stage='plan', frozen_sha256=L.FROZEN_SHA, role_caps=CO.ROLE_CAP,
                      download_cap=cap_record, code_identity=L.IDENTITY, driver_sha256=L.driver_shas())
        with A.Experiment(P.plan_dir, [str(Path(__file__)), *argv[1:argc]], config, budget) as exp:
            exp.rc = run(P, frozen, CO, budget, exp, licence, cap_record, a.accept_failures)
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
