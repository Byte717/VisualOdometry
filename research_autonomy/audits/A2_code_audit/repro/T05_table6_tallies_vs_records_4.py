"""T05 candidate 4: section 5.6 'We looked 279 times at the judging half; 147 ... checks' = lines of judge_log.jsonl (N117, N118); the records name judge-half reads that bypassed the log.
usage: py.sh T05_table6_tallies_vs_records_4.py   (read-only; the log and the R3 notes only, no judge data is opened)"""
import json

RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'; R3 = f'{RA}/experiments/R3_explore'
UNLOGGED = [('capacity/CHECK.md', 'The upper bounds, slopes and set means also read judge scenes through `lib.published` and are not in the log.'),
            ('deshrink/CHECK.md', 'The judge-half slopes were computed outside `lib.judge`, so that look is not in the log.'),
            ('gpu-sweep/CHECK_A.md', 'Bounds, controls and scene tables also used judge scenes outside it.'),
            ('gpu-sweep/CHECK_B.md', 'parameter searches, all-scene numbers and a look at sample images used judge scenes outside `lib.judge`.'),
            ('intervals/CHECK.md', 'Judge half was computed twice by check.py while I wrote it (settings were not tuned between runs); one line logged'),
            ('normal-head/CHECK.md', 'Outside it I read the judge half for rank correlations of all variants'),
            ('privileged-focal/CHECK.md', 'the other numbers read both exposed halves without a logged look'),
            ('rangefinder/RESULT.md', 'judge half, computed once, not logged in judge_log.jsonl.'),
            ('rangefinder/CHECK.md', 'Seed, gate and window sweeps on the judge half used lib.compare and are not logged'),
            ('relief/CHECK.md', '`test.py` was rerun on judge without logging.')]


def main(argc: int, *argv: str) -> int:
    J = [json.loads(l) for l in open(f'{R3}/judge_log.jsonl') if l.strip()]
    n, c = len(J), sum(r['note'].strip().lower().startswith('check') for r in J)
    print(f'ORIGINAL (N117 = lines, N118 = notes starting "check"): {n} looks, {c} checks   [printed: 279, 147]')
    assert 'judge_log.jsonl` records each look' in open(f'{R3}/README.md').read()
    hits = [f for f, s in UNLOGGED if ' '.join(s.split()) in ' '.join(open(f'{R3}/{f}').read().split())]
    print(f'records that state judge-half reads outside the log: {len(hits)} of {len(UNLOGGED)} quoted strings found, in {len({h.split("/")[0] for h in hits})} test folders: {", ".join(hits)}')
    logged = {r['idea'] for r in J}; print('ideas scored on the judge half with no log line at all:', sorted({'weak-supervision-1', 'distillation-1'} - logged), '(weak-supervision-1: its only, verdict-deciding judge score was not logged; distillation-1 is logged)')
    # Unlogged reads that the records themselves call a look or a judge-half score (one each, the least they can be): tester = by the test's own agent
    sure = {'rangefinder/RESULT.md': 'tester', 'deshrink/CHECK.md': 'tester (slopes, RESULT.md:44 "judge, computed once")', 'relief/CHECK.md': 'check', 'intervals/CHECK.md': 'check', 'privileged-focal/CHECK.md': 'check'}
    assert set(sure) <= set(hits); k = sum(v == 'check' for v in sure.values())
    print(f'at least {len(sure)} of them are judge-half scores or "looks" by the records\' own word ({", ".join(f"{f} [{v}]" for f, v in sure.items())}): looks >= {n + len(sure)}, checks >= {c + k}')
    print(f'FIXED: looks at the judging half >= {n + len(sure)} ({n} logged lib.judge calls; {len(hits)} records add unlogged reads, their number not recorded); checks >= {c + k}. '
          f'The exact count cannot be rebuilt from the stored records; the sentence should say "{n} logged looks, and more unlogged" (FINAL_REPORT.md says "The log holds {n} looks").')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
