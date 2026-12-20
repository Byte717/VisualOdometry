"""Fill report_template.md with the rendered tables in report_tables/ -> INVESTIGATION_REPORT.md."""
import re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import camp

def main(argc, *argv):
    t = (camp.CAMPAIGN / 'src' / 'report_template.md').read_text()
    def sub(m):
        p = camp.CAMPAIGN / 'report_tables' / f'{m.group(1)}.md'
        return p.read_text().rstrip('\n') if p.exists() else f'**[table {m.group(1)} unavailable]**'
    out = re.sub(r'\{\{(\w+)\}\}', sub, t)
    (camp.CAMPAIGN / 'INVESTIGATION_REPORT.md').write_text(out)
    print(len(out.splitlines()), 'lines; unresolved:', re.findall(r'unavailable\]', out).__len__())
    return 0

if __name__ == '__main__':
    argv = sys.argv; exit(main(len(argv), *argv))
