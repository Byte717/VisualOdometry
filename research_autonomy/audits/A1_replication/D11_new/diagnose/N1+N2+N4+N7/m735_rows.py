"""Diagnose M735.w3 ('they change three entries behind row 6 and no other row'): read X29e's calib.csv (110 cells,
usual and widened 95% intervals at the base seed of the printed table) and list every cell whose class changes,
mapped to the rows of Table S8 (row map from the paper's comment under Table S8). Also lists the edge cells of rows
9, 12 and 15. Read-only."""
import csv
import io
import json

ROWMAP = {'L04': 1, 'L05': 2, 'L06': 3, 'L07': 4, 'L23': 5, 'L01': 6, 'L02': 7, 'L13': 8, 'L12': 9, 'L03': 10, 'L14': 11,
          'L08': 12, 'L15': 13, 'L16': 14, 'L19': 15, 'L17': 16, 'L21': 17, 'L22': 18, 'L25': 19, 'L20': 20, 'L18': 21,
          'L24': 22, 'L11': 23}


def main(argc: int, *argv: str) -> int:
    txt = [l for l in open(argv[1]) if not l.startswith('#')]
    rows = list(csv.DictReader(io.StringIO(''.join(txt))))
    changed = [(r['cell'], r['usual_class'], r['cal_class'], r['u_low'], r['u_high'], r['c_low'], r['c_high']) for r in rows if r['usual_class'] != r['cal_class']]
    by_row = {}
    for c in changed:
        code = c[0].split('/')[0].split(' ')[0]; by_row.setdefault(ROWMAP.get(code, code), []).append(c)
    edge = [(r['cell'], ROWMAP.get(r['cell'].split('/')[0].split(' ')[0]), r['usual'], r['u_low'], r['u_high'], r['usual_class'], r['c_low'], r['c_high'], r['cal_class'])
            for r in rows if r['cell'].split('/')[0] in ('L12', 'L19') or r['cell'].startswith('L08')]
    out = dict(n_cells=len(rows), n_changed=len(changed), changed_by_table_S8_row=by_row,
               word_change_column_sum=sum(int(r['word_change']) for r in rows), rows_9_12_15_cells=edge)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
