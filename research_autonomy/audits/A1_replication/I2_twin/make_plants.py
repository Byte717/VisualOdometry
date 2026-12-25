"""A1-I2 positive control: a copy of draft 10 with 12 planted printed values (amendment 1). Writes
scratch/draft10_planted.md and PLANTS.json (row, line, old, new, expected class)."""
import json

PLANTS = [  # (row, line, old text, new text, expected class)
    ('L585.4', 585, '| 99 | 90 |', '| 99 | 91 |', 'AGREES'),
    ('L585.5', 585, '| 91 | 81 |', '| 91 | 84 |', 'AGREES'),
    ('L554.9', 554, '| 9.6 | 55 | fits |', '| 9.6 | 57 | fits |', 'AGREES'),
    ('L604.1', 604, '| −.182 |', '| −.179 |', 'AGREES'),
    ('L478.5', 478, '(7 to 11% of the views)', '(7 to 8% of the views)', 'AGREES'),
    ('L160.3', 160, '| .291 |', '| .219 |', 'DIFFERS'),
    ('L238.3', 238, '| +.076 |', '| +.067 |', 'DIFFERS'),
    ('L163.4', 163, '| .164 |', '| .146 |', 'DIFFERS'),
    ('L291.w1', 291, 'five beat plain MoGe-2', 'four beat plain MoGe-2', 'DIFFERS'),
    ('L16.w2', 16, 'none when both get the true camera', 'one when both get the true camera', 'DIFFERS'),
    ('L277.1', 277, '| 7.9 [5.4, 10.7] |', '| 7.9 [4.9, 10.7] |', 'DIFFERS'),
    ('L279.1', 279, '| 20.6 [14.6, 26.8] |', '| 20.6 [14.6, 25.6] |', 'DIFFERS'),
]


def main(argc: int, *argv: str) -> int:
    lines = open('scratch/draft10.md', encoding='utf-8').read().split('\n')
    for rid, ln, old, new, exp in PLANTS:
        assert lines[ln - 1].count(old) == 1, (rid, old)
        lines[ln - 1] = lines[ln - 1].replace(old, new)
    open('scratch/draft10_planted.md', 'w', encoding='utf-8').write('\n'.join(lines))
    json.dump([dict(row=r, line=l, old=o, new=n, expected=e) for r, l, o, n, e in PLANTS], open('PLANTS.json', 'w'), indent=1, ensure_ascii=False)
    print(len(PLANTS), 'plants written')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
