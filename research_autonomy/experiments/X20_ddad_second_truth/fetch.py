"""X20: read parts of the open DDAD archive (one tar of 275 GB) without fetching it whole. Cluster only.

python fetch.py probe OUT.json N          names at N evenly spaced spots of the archive (names only)
python fetch.py walk OUT.json START STOP  every file name, position and size between two spots
python fetch.py take LIST.json DIR        fetch the files of a list [[name, position, size], ...]
Every byte received, also of failed reads, is added to one ledger for X20 and X21 together. The program reads the
ledger's sum at the start and stops at LIMIT for DDAD. Run it in one process at a time.
"""
import http.client
import json
import os
import sys
import time

HOST, PATH = 'tri-ml-public.s3.amazonaws.com', '/github/DDAD/datasets/DDAD.tar'
SIZE = 275266242560
LIMIT = 4.5e9          # DDAD's share of the 10 GB that X20 and X21 have together
LEDGER = os.path.expandvars('/freespace/local/$USER/x20x21_bytes.txt')      # lines: set, bytes


class Archive:
    def __init__(s):
        s.c, s.got = None, 0
        lines = [l.split() for l in open(LEDGER)] if os.path.exists(LEDGER) else []
        s.before = sum(int(b) for a, b in lines if a == 'ddad')

    def read(s, a, n):
        for k in range(6):
            try:
                if s.c is None:
                    s.c = http.client.HTTPSConnection(HOST, timeout=30)
                s.c.request('GET', PATH, headers={'Range': f'bytes={a}-{min(a + n, SIZE) - 1}', 'User-Agent': 'python-http'})
                r = s.c.getresponse()
                x = r.read() if r.status == 206 else b''        # never read a whole-file answer
                s.got += len(x)
                if s.before + s.got > LIMIT:
                    raise SystemExit('limit reached')
                if r.status == 206 and len(x) == min(a + n, SIZE) - a:
                    return x
                s.c.close()
                s.c = None
            except (OSError, http.client.HTTPException):
                s.c = None
            time.sleep(1 + k)
        raise SystemExit(f'cannot read at {a}')

    def close(s):
        with open(LEDGER, 'a') as f:
            f.write(f'ddad {s.got}\n')


def header(b):
    """(name, size, kind) of a tar header block, or None."""
    if len(b) < 512 or b[257:262] != b'ustar':
        return None
    try:
        if int(b[148:156].split(b'\0')[0].strip() or b'0', 8) != sum(b[:148]) + 256 + sum(b[156:512]):
            return None
        size = int.from_bytes(b[125:136], 'big') if b[124] & 0x80 else int(b[124:136].strip(b' \0') or b'0', 8)
    except ValueError:
        return None
    name = b[:100].split(b'\0')[0].decode()
    front = b[345:500].split(b'\0')[0].decode() if b[257:263] == b'ustar\0' else ''
    return (front + '/' + name if front else name), size, chr(b[156])


def next_header(ar, a, step=2 ** 19, most=2 ** 26):
    """First header at or after position a."""
    a -= a % 512
    for off in range(0, most, step):
        x = ar.read(a + off, step)
        for i in range(0, len(x), 512):
            if x[i + 257:i + 262] == b'ustar' and header(x[i:i + 512]):
                return a + off + i
    return None


def walk(ar, a, stop):
    out = []
    while a < min(stop, SIZE):
        h = header(ar.read(a, 512))
        if h is None:
            break                                  # end of the archive
        out.append([h[0], a + 512, h[1], h[2]])
        a += 512 + (h[1] + 511) // 512 * 512
    return out


def main(argc: int, *argv: str) -> int:
    ar = Archive()
    try:
        return work(ar, argv)
    finally:
        ar.close()


def work(ar, argv) -> int:
    what = argv[1]
    if what == 'probe':
        out = []
        for i in range(int(argv[3])):
            a = next_header(ar, SIZE * i // int(argv[3]))
            if a is not None:
                out.append([a, *header(ar.read(a, 512))])
        json.dump(out, open(argv[2], 'w'))
    elif what == 'walk':
        json.dump(walk(ar, int(argv[3]), int(argv[4])), open(argv[2], 'w'))
    elif what == 'take':
        for name, a, n in json.load(open(argv[2])):
            name = os.path.normpath(name)
            assert not name.startswith(('/', '..')), name
            dst = os.path.join(argv[3], name)
            if os.path.exists(dst) and os.path.getsize(dst) == n:
                continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            x = ar.read(a, n)
            with open(dst, 'wb') as f:
                f.write(x)
    else:
        print(__doc__)
        return 1
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
