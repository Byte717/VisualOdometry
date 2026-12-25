"""Recount the idea and test counts of section 1 and Table 6 from the project's records.

Sources (all read-only):
  experiments/R3_explore/ideas_agents.json          33 agent ideas (first round)
  context/driver/R3_ideas_driver.md                  driver ideas, headings '### N. ...'
  experiments/R3_explore/README.md                   which ideas each first-round test covers
  experiments/R3_explore/*/result.json               tester verdict per idea
  experiments/R3_explore/*/CHECK*.md                 second agent's final verdict (overrides)
  EXPERIMENT_LEDGER.jsonl                            later-search tests (ids starting with X)
  context/driver/X{1..9}_ideas.md, X10_fresh_ideas.md  later-search ideas
  experiments/X12_reasoned_ideas/IDEAS.md            per-idea table of the 16 further ideas
"""
import json
import os
import re
import glob
import collections


def main(argc: int, *argv: str) -> int:
    root, bundle, out_dir = argv[1:4]
    here = os.path.join(out_dir, 'work')
    ra = os.path.join(root, 'research_autonomy')
    out = {}

    # ---- first round: written ideas
    agents = json.load(open(os.path.join(ra, 'experiments/R3_explore/ideas_agents.json')))
    drv = open(os.path.join(ra, 'context/driver/R3_ideas_driver.md')).read()
    drv_ideas = re.findall(r'^### (\d+)\. ', drv, flags=re.M)
    out['first_round_written'] = {'agents': len(agents), 'driver': len(drv_ideas),
                                  'total': len(agents) + len(drv_ideas)}

    # ---- first round: tested ideas and verdicts
    R3 = os.path.join(ra, 'experiments/R3_explore')
    tester = {}
    for f in sorted(glob.glob(os.path.join(R3, '*/result.json'))):
        t = os.path.basename(os.path.dirname(f))
        d = json.load(open(f))
        if 'verdicts' in d:
            for k, v in d['verdicts'].items():
                tester[k] = v
        elif t == 'gpu-sweep':
            for k in ['shared-bias-3', 'driver-9', 'driver-10', 'driver-12', 'error-model-5', 'test-time-3']:
                tester[k] = 'killed' if d[k].get('killed') else str(d[k])
        elif t == 'normal-head':
            tester['architecture-2'] = 'killed' if d['killed'] else 'not killed'
        elif t == 'observability':
            for k, v in d['ideas'].items():
                tester[k] = v['verdict']
        elif t == 'rangefinder':
            for k, v in d['ideas'].items():
                tester[k.replace(' step 1', '')] = v['verdict']
        elif t == 'per-pixel-size':
            for k in ['driver-6', 'driver-15']:
                tester[k] = d[k]['verdict']
        elif t == 'same-camera':
            tester['camera-1'] = d['camera1']['verdict']
            tester['contrarian-3'] = d['contrarian3']['verdict']
        else:
            tester[d['idea'].replace(' step 0', '')] = d['verdict']
    # second agent's final verdicts where they differ from the tester (CHECK*.md, lines cited)
    final_override = {
        'driver-5': 'killed',               # focal-gain/CHECK.md l.10
        'architecture-3': 'test-invalid',   # focal-gain/CHECK.md l.11
        'distillation-1': 'inconclusive',   # rangefinder/CHECK.md l.5
        'weak-supervision-1': 'inconclusive',  # rangefinder/CHECK.md l.15
        'driver-6': 'inconclusive',         # per-pixel-size/CHECK.md l.6
        'distillation-2': 'survived as a ceiling only',  # privileged-focal/CHECK.md l.2
    }

    def cls(v):
        v = v.lower()
        if 'invalid' in v:
            return 'not valid'
        if 'inconclusive' in v:
            return 'unclear'
        if 'surviv' in v:
            return 'passed first test'
        if 'kill' in v:
            return 'rejected'
        return 'other:' + v
    final = {k: final_override.get(k, v) for k, v in tester.items()}
    out['first_round_tested'] = len(final)
    out['first_round_final_classes'] = dict(collections.Counter(cls(v) for v in final.values()))
    out['first_round_tester_classes'] = dict(collections.Counter(cls(v) for v in tester.values()))
    out['first_round_ideas'] = {k: [tester[k], final[k]] for k in sorted(final)}
    # tested ideas must be among the written ones
    written = {a['id'] for a in agents} | {f'driver-{n}' for n in drv_ideas}
    out['first_round_tested_not_in_written'] = sorted(set(final) - written)

    # ---- later search: tests from the ledger
    led = [json.loads(l) for l in open(os.path.join(ra, 'EXPERIMENT_LEDGER.jsonl')) if l.strip()]
    X = [r for r in led if r['id'].startswith('X')]
    cat = {}
    for r in X:
        s = r['status'].lower()
        if s.startswith('killed') or s == 'kill':
            c = 'rejected'
        elif s == 'stopped':
            c = 'stopped at its gate'
        elif s in ('not shown', 'between') or s.startswith('open'):
            c = 'not shown'
        elif s == 'number only':
            c = 'missed both marks, number only'
        elif s in ('not valid', 'not read') or s.startswith('not read'):
            c = 'not valid or not readable'
        elif s.startswith('stopped, not finished'):
            c = 'broken off unfinished'
        elif s == 'described':
            c = 'describes without a mark'
        elif 'pass' in s or s.startswith('shown'):
            c = 'met at least one mark'
        else:
            c = 'other:' + s
        cat[r['id']] = c
    out['later_tests'] = len(X)
    out['later_test_classes'] = dict(collections.Counter(cat.values()))
    out['later_test_ids'] = {r['id']: [r['status'], cat[r['id']], r.get('registered')] for r in X}
    out['later_not_registered'] = [r['id'] for r in X if r.get('registered') is not True]

    # ---- later search: written ideas
    D = os.path.join(ra, 'context/driver')
    per = {}
    for b in range(1, 10):
        t = open(os.path.join(D, f'X{b}_ideas.md')).read()
        ids = {int(m) for m in re.findall(rf'\bX{b}\.(\d+)\b', t)}
        per[f'X{b}'] = len(ids)
        assert ids == set(range(1, max(ids) + 1)), (b, sorted(ids))
    t10 = open(os.path.join(D, 'X10_fresh_ideas.md')).read()
    sec = t10.split('## The judge\'s verdicts')[1].split('## What the judge would still run')[0]
    per['X10'] = len(re.findall(r'^### ', sec, flags=re.M))
    out['later_ideas_per_batch'] = per
    out['later_ideas_total'] = sum(per.values())

    # ---- X12: 16 further ideas
    t = open(os.path.join(ra, 'experiments/X12_reasoned_ideas/IDEAS.md')).read()
    kept = re.findall(r'^## Kept \d+\.', t, flags=re.M)
    rej = t.split('## Rejected, one reason each')[1].split('\n---')[0]
    rej_rows = [l for l in rej.splitlines() if l.startswith('| ') and not l.startswith('| Idea') and not l.startswith('|---')]
    out['x12'] = {'kept': len(kept), 'rejected': len(rej_rows), 'total': len(kept) + len(rej_rows)}
    spec = open(os.path.join(ra, 'experiments/X12_reasoned_ideas/SPEC.md')).read()
    a = re.search(r'\*\*Fix A\(s\)\*\*, s = ([0-9., ]+):', spec).group(1)
    nA = len([x for x in a.split(',') if x.strip()])
    nB = len(re.findall(r'^- \*\*Fix B\*\*', spec, flags=re.M))
    out['x12_E12_fixes'] = {'A_strengths': nA, 'B': nB, 'total': nA + nB}

    with open(os.path.join(here, 'records_out.json'), 'w') as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ('first_round_ideas', 'later_test_ids')}, indent=1))
    print(json.dumps(out['later_test_ids'], indent=0))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
