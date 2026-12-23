"""Prints short windows round key words in saved public pages (data only)."""
import html, re, sys
from pathlib import Path


def main(argc, *argv):
    pat, n = argv[1], int(argv[2])
    for p in argv[3:]:
        t = Path(p).read_text(errors='ignore'); t = re.sub(r'<(script|style).*?</\1>', ' ', t, flags=re.S); t = html.unescape(re.sub(r'<[^>]+>', ' ', t)); t = re.sub(r'\s+', ' ', t)
        m = list(re.finditer(pat, t, re.I)); print('==', p, len(m))
        for q in m[:n]:
            print('   ..', t[max(0, q.start()-130):q.end()+170])
    return 0


if __name__ == '__main__':
    exit(main(len(sys.argv), *sys.argv))
