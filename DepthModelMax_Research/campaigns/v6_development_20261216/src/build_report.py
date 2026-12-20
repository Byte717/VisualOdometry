"""Assemble V6_DEVELOPMENT_REPORT.md from report_template.md and report_tables/*.md."""
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))


def main(argc, *argv):
    from depthModelMax.v6 import campaign as C
    T = C.CAMPAIGN / 'report_tables'
    s = (Path(__file__).parent / 'report_template.md').read_text()

    def sub(m):
        f = T / f'{m.group(1)}.md'
        return f.read_text() if f.exists() else f'*(table {m.group(1)} not available)*'
    out = re.sub(r'@@(\w+)@@', sub, s)
    (C.CAMPAIGN / 'V6_DEVELOPMENT_REPORT.md').write_text(out)
    print(len(out), 'chars;', len(re.findall(r'not available', out)), 'missing tables')
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
