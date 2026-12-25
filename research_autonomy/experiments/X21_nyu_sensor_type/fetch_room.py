"""X21: fetch the makers' files of one room. Cluster only. Written after the freeze; changes no rule.

python -I fetch_room.py NAME DIR          NAME: one of FILES; writes DIR/NAME
Leaves with 3 if Google answers with a page instead of the file.
Every byte received goes into the ledger that X20 and X21 share; stops at LIMIT for this set.
"""
import os
import sys
import urllib.request

LEDGER = os.path.expandvars('/freespace/local/$USER/x20x21_bytes.txt')
LIMIT = 5.0e9
DRIVE = 'https://drive.usercontent.google.com/download?export=download&confirm=t&id='
FILES = {
    'registration.zip': 'http://redwood-data.org/indoor_lidar_rgbd/download/ours_registration.zip',
    'poses.log': DRIVE + '14hdnAxJ_KZ5TK3Xv_LtMUcJlcMPY2uFW',
    'laser': DRIVE + '0B-ePgl6HF260N0tCdzA2Zm5JdTQ&resourcekey=0-JMwfqI8eYnmH0Dzyg20Lew',
    'sequence': DRIVE + '1SN318pHOQn7ioSABJLY6SQ1O7gVMDvB2',
}


def main(argc: int, *argv: str) -> int:
    name, folder = argv[1], argv[2]
    lines = [l.split() for l in open(LEDGER)] if os.path.exists(LEDGER) else []
    before, got = sum(int(b) for a, b in lines if a == 'redwood'), 0
    os.makedirs(folder, exist_ok=True)
    try:
        q = urllib.request.Request(FILES[name], headers={'User-Agent': 'python-urllib'})
        with urllib.request.urlopen(q, timeout=60) as r:
            print(name, r.status, r.headers.get('Content-Type'), r.headers.get('Content-Length'), r.headers.get('Content-Disposition'), flush=True)
            assert before + int(r.headers.get('Content-Length') or 0) < LIMIT, 'too large'
            if 'html' in (r.headers.get('Content-Type') or ''):
                print('a web page, not the file (Google: quota exceeded)')
                return 3
            with open(f'{folder}/{name}', 'xb') as f:
                while True:
                    x = r.read(2 ** 20)
                    if not x:
                        break
                    got += len(x)
                    assert before + got < LIMIT, 'limit reached'
                    f.write(x)
    finally:
        with open(LEDGER, 'a') as f:
            f.write(f'redwood {got}\n')
        print('bytes', got)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
