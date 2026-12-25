"""Write recomputed.json (task return value) from items.json."""
import json
import os

OUT = os.path.dirname(os.path.abspath(__file__))
R = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/'


def main(argc: int, *argv: str) -> int:
    items = json.load(open(os.path.join(OUT, 'items.json')))
    files_read = [
        R + 'audits/A1_replication/recompute/TASKS.json',
        R + 'audits/A1_replication/LIST.json (rows of this task only)',
        R + 'audits/A1_replication/LIST.md (lines 1-36: Tolerances, Blindness; heading list)',
        R + 'reports/PAPER_DRAFT.md (lines 67-125, 227-247, 249, 251, 253, 352, 510 (first 2 KB of a preview), 518, 540-576)',
        R + 'experiments/X14_old_truth/SPEC.md (written before the run; method details)',
        R + 'experiments/X14_old_truth/READER.txt (written before the run)',
        R + 'experiments/X14_old_truth/answers/a1.csv ... a5.csv, b1.csv ... b5.csv (raw per-answer)',
        R + 'experiments/X14_old_truth/result/key.json (raw key per drawing)',
        R + 'experiments/X14_old_truth/size.json (per-set curves of scatter vs shift; used for the .9 rows)',
        R + 'experiments/X14_old_truth/units.json (structure, set, width and unit fields only; not used: per-set derived values)',
        R + 'experiments/X14_old_truth/shift_test.json, inside.json, pilot.json, along.json (structure and first entries only; not used)',
        R + 'results/dimed_errors/README.md and errors_44runs.npz (keys ds, pl, fn only: place-count check)',
        'iLab ilab1: directory listings of /common/users/$USER/vo/old_truth and old_truth_run (no file contents; a later read was refused because the login had lapsed)',
        '/Users/<owner>/.claude/projects/-Users-<owner>-Programming-collaborations-VisualOdometry-VisualOdometry/memory/ilab-access.md (how to use the ilab tool)',
    ]
    ambiguities = [
        'Fault found: "within 45 degrees" read as inclusive; only FIORD double size is affected (4 inclusive, 0 strict; both answers there were exactly 45 degrees off).',
        'RELLIS-3D "wrong by both": answers as stored (3); the paper says 2 with the two slip answers taken as "cannot say", but the answer files do not mark the slips, so that alternative was not recounted.',
        'Misfit that matters (.9 rows): per-photo data are not stored; recomputed from the stored per-set curve size.json (aggregate over 24 photos), so only the inversion step and target are independently checked.',
        'Misfit that matters: the shift grid (1, 2, 4, 8, 16, 32, 64, 96 px) is inferred from the shape of the curves and the paper\'s "over 96", not stored; a different grid would scale all crossings.',
        'Misfit that matters: kind (turn = all points alike vs shift = near things more), variant (push vs clean, meaning not documented), column (up_down vs all directions) and interpolation are not stated in the paper. Primary: turn, push, up_down, linear in pixels; others given as alternatives.',
        'Misfit that matters: target S taken from Table 4 as printed (caption). For KITTI (dagger) the limit .041 is an alternative; for iBims-1 the limit .113 also gives over 96.',
        'ETH3D, HAMMER and FIORD: all places are in the S7 sample, so the "24 other photos" cannot come from other places; their source is not stated.',
    ]
    notes = ('Counts recomputed from raw answers (a* = reader 1 via key r1, b* = reader 2 via key r2; the pairing '
             'is confirmed by near-identical sizes noted by the two readers on planted photos). Direction code: 90 = '
             'down, 270 = up. Checks: 130 drawings per reader; 123 of 130 same verdict; both readers called all 10 '
             'made-up pictures rightly; the real photos come from distinct places (one per place); ETH3D 10, HAMMER 7, '
             'FIORD 4 real photos = all their places in Table 4, and their planted photos come from places already '
             'among the real ones. Place counts of Table 4 checked against errors_44runs.npz place labels for 7 sets: '
             'NYUv2 157 blocks of 8 photo numbers, DDAD 50 blocks of 80 frame numbers, iBims-1 100, DIODE 20, '
             'ETH3D 10, HAMMER 7, KITTI 28 all agree; RELLIS-3D (20), ZEDD (46), FIORD (4) are not in that file '
             '(RELLIS-3D key labels are sequence blocks b0-b3, consistent with 5 x 4 = 20; FIORD 4 places in key). '
             'No bootstrap rows in this task. The .9 rows of the "over 96" sets are reported as 96 with the meaning '
             '"over 96" (lower bound).')
    out = {'group': 'G12_s7_truth', 'task': 'G12_s7_truth__a', 'items': items, 'files_read': files_read,
           'ambiguities': ambiguities, 'notes': notes}
    json.dump(out, open(os.path.join(OUT, 'recomputed.json'), 'w'), indent=1)
    print(len(items))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
