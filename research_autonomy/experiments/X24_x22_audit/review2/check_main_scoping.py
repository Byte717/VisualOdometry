"""Second review of X24: compare.main end to end on SYNTHETIC data only (real sample identities, made-up errors), to check which gate
failure removes which mark. No X22 or DIMED value is read. git is stubbed out. usage: python check_main_scoping.py <X24 dir>"""
import contextlib, gzip, io, json, os, sys, tempfile, types
import numpy as np


def main(argc, *argv):
    x24 = argv[1]
    sys.path.insert(0, os.path.join(x24, 'code'))
    import compare
    compare.subprocess.run = lambda *a, **k: types.SimpleNamespace(stdout='stub')
    J = json.load(open(os.path.join(x24, 'sample.json')))
    photos, gates = J['photos'], J['gate']
    rng = np.random.default_rng(42)
    runs_ = [m + x for m in compare.MODELS for x in ('', '_withK')]
    E = rng.normal(0, .2, (len(gates), len(runs_)))

    def build(d, edit_mine=lambda m: None, g0_failed=(), sha_ok=True, starts_edit=lambda s: s, summ_edit=lambda s: s):
        npz = os.path.join(d, 'e.npz')
        np.savez(npz, E=E, runs=np.array(runs_), ds=np.array([p['set'] for p in gates]), fn=np.array([p['id'] for p in gates]))
        x22, mine = [], {}
        for p in photos:
            for mo in compare.MODELS:
                for c in compare.CAMS:
                    e = float(rng.normal(0, .2))
                    r = dict(set=p['set'], id=p['id'], place=p['place'], frame='W', model=mo, cam=c, e=e, n=100, n_truth=100, fed=[10, 20],
                             tokens=3600 if mo in compare.MOGE_LIKE else None, fov_true=50.0, sec=.1)
                    x22.append(r); mine[('W', p['set'], p['id'], mo, c)] = dict(r, e=e + float(rng.normal(0, .0003)))
        for i, p in enumerate(gates):
            for j, rn in enumerate(runs_):
                mo, c = (rn[:-6], 'K') if rn.endswith('_withK') else (rn, 'U')
                r = dict(set=p['set'], id=p['id'], place=p['place'], frame='L', model=mo, cam=c, e=float(E[i, j]) + .0002, n=50, n_truth=50,
                         fed=[5, 10], tokens=None, fov_true=50.0, sec=.1)
                x22.append(r); mine[('L', p['set'], p['id'], mo, c)] = dict(r, e=float(E[i, j]) + .0003)
        gz = os.path.join(d, 'records.jsonl.gz')
        with gzip.open(gz, 'wt') as f:
            for r in x22:
                f.write(json.dumps(r) + '\n')
        edit_mine(mine)
        rec = os.path.join(d, 'rec'); os.makedirs(rec)
        good = {'run.py': compare.sha(os.path.join(compare.HERE, 'run.py')), 'x24_io.py': compare.sha(os.path.join(compare.HERE, 'x24_io.py')), **compare.SHARED}
        for mo in compare.MODELS:
            with open(os.path.join(rec, f'x24_{mo}.jsonl'), 'w') as f:
                for s in starts_edit([dict(run='start', model=mo, code=dict(good), index_sha256='abc')]):
                    if s['model'] == mo:
                        f.write(json.dumps(s) + '\n')
                for k, r in mine.items():
                    if k[3] == mo:
                        f.write(json.dumps(r) + '\n')
        summ = os.path.join(d, 'summary.json')
        json.dump(summ_edit(dict(G0=not g0_failed, G0_failed=list(g0_failed), G2=True, photos=156, gate=40, index_sha256='abc')), open(summ, 'w'))
        shaf = os.path.join(d, 'SHA256.txt')
        open(shaf, 'w').write(f'{compare.sha(gz) if sha_ok else "0" * 64}  records.jsonl.gz\n')
        sample = os.path.join(x24, 'sample.json')
        return ['compare.py', sample, rec, gz, npz, summ, shaf]

    def marks(**kw):
        with tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.abspath(__file__))) as d:
            a = build(d, **kw)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                compare.main(len(a), *a)
            out = buf.getvalue().split('\nMarks\n')[1].split('\nDescription')[0]
            return {l.split(':')[0].strip(): l.split(':', 1)[1].strip()[:60] for l in out.strip().splitlines()}

    def off(sets_ids, val, frame='L', mo='moge2', c='K'):
        def f(m):
            for k in m:
                if k[0] == frame and (k[1], k[2]) in sets_ids and k[3] == mo and k[4] == c:
                    m[k]['e'] += val
        return f
    ib = [(p['set'], p['id']) for p in gates if p['set'] == 'iBims-1'][:2]
    hm = [(p['set'], p['id']) for p in gates if p['set'] == 'HAMMER'][:8]
    one_L = ('L', gates[0]['set'], gates[0]['id'], 'unik3d', 'U')
    cases = {
        'all good': {},
        'G0 fails on one iBims-1 photo': dict(g0_failed=[f'iBims-1/{[p for p in photos if p["set"] == "iBims-1"][0]["id"]}']),
        'G0 fails on one KITTI photo (id has a slash)': dict(g0_failed=[f'KITTI/{[p for p in photos if p["set"] == "KITTI"][0]["id"]}']),
        'G1 per-set: 2 of 3 iBims-1 cut photos off .02': dict(edit_mine=off(set(ib), .02)),
        'G1 per-set: 8 of 14 HAMMER cut photos off .01': dict(edit_mine=off(set(hm), .01)),
        'G1 global: one cut map missing': dict(edit_mine=lambda m: m.pop(one_L)),
        'identity: a second start record for moge2': dict(starts_edit=lambda s: s * 2),
        'inputs: X22 records sha differs': dict(sha_ok=False),
        'inputs: summary gate 39': dict(summ_edit=lambda s: dict(s, gate=39)),
    }
    for name, kw in cases.items():
        print(f'{name:50s}', marks(**kw))
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
