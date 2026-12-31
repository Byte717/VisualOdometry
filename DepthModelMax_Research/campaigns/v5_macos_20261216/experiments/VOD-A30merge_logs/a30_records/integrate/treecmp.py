"""Read-only: vodstage6 vs live research_reset/ (sha256 per file, both directions)."""
import hashlib
import os
from pathlib import Path

SP = Path('/private/tmp/claude-502/s/825626827942/scratchpad')
LIVE = Path('/Users/Shared/Code/Projects/VisualOdometry')


def walk(root: Path, sub: str):
    out = {}
    for dp, dn, fn in os.walk(root / sub, followlinks=False):
        dn[:] = [d for d in dn if d not in ('__pycache__', '.pytest_cache')]
        for f in fn:
            p = Path(dp) / f
            if p.suffix == '.pyc':
                continue
            out[str(p.relative_to(root))] = ('symlink:' + os.readlink(p)) if p.is_symlink() else hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def main(argc: int, *argv: str) -> int:
    s, l = walk(SP / 'vodstage6', 'research_reset'), walk(LIVE, 'research_reset')
    print('staging research_reset files', len(s), '| live', len(l))
    both = [k for k in sorted(set(s) & set(l)) if s[k] != l[k]]
    print('differ:', len(both))
    for k in both:
        print('  ', k, '\n      live', l[k], '\n      stg ', s[k])
    print('only staging:', [(k, s[k]) for k in sorted(set(s) - set(l))])
    only_live = sorted(set(l) - set(s))
    print('only live:', len(only_live), 'of which under vodepth/:', [k for k in only_live if '/vodepth/' in k])
    print('top entries of vodstage6:', sorted(os.listdir(SP / 'vodstage6')))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
