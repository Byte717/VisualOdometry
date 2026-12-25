"""X23: where the code it imports lives, on the Mac (this repository) and on the cluster (VO layout of X17: code/ra, code/x17, code/third_party).
Nothing is copied: X17's frame code, models.py, depth_guard.py, prep_mogeeval.py and MoGe's pinned code are imported in place.
Override with the environment: X23_RA (research_autonomy/code), X23_X17 (folder of X17's steps.py), X23_MOGE, X23_UTILS3D (pinned MoGe / utils3d_moge roots).
setup() also stops Python from writing __pycache__ files into those folders (they are read-only for X23)."""
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))


def _root(p):
    """The repository root on the Mac: the first folder above HERE that holds research_autonomy/ and research_reset/ (else HERE's grandparent)."""
    q = p
    while q != os.path.dirname(q):
        if os.path.isdir(os.path.join(q, 'research_autonomy')) and os.path.isdir(os.path.join(q, 'research_reset')):
            return q
        q = os.path.dirname(q)
    return os.path.dirname(os.path.dirname(p))


ROOT = _root(HERE)                                     # repository root on the Mac
_done = {}


def _first(env, *cands):
    if os.environ.get(env):
        return os.environ[env]
    for c in cands:
        if c and os.path.isdir(c):
            return c
    return cands[0]


def setup(standin_ok=True):
    """Put the read-only code on sys.path. Returns dict(ra, x17, moge, utils3d, cv2_standin). Idempotent."""
    if _done:
        return dict(_done)
    sys.dont_write_bytecode = True
    vo = os.environ.get('VO')
    ra = _first('X23_RA', f'{ROOT}/research_autonomy/code', vo and f'{vo}/code/ra')
    x17 = _first('X23_X17', f'{ra}/x17', vo and f'{vo}/code/x17')
    moge = _first('X23_MOGE', f'{ROOT}/research_reset/third_party/moge_pinned', vo and f'{vo}/code/third_party/moge_pinned')
    u3d = _first('X23_UTILS3D', f'{ROOT}/research_reset/third_party/utils3d_moge_pinned', vo and f'{vo}/code/third_party/utils3d_moge_pinned')
    if not vo:                                       # X17's steps.py reads os.environ['VO'] at import; models.py takes code from VO/code
        os.environ['VO'] = os.path.dirname(ra)
    for p in (u3d, moge, x17, ra, HERE):
        if p not in sys.path:
            sys.path.insert(0, p)
    standin = False
    if standin_ok:
        import x23_cv2_standin
        standin = x23_cv2_standin.install()
    _done.update(ra=ra, x17=x17, moge=moge, utils3d=u3d, cv2_standin=standin)
    return dict(_done)


def device():
    """cuda if available, else cpu. Never calls torch.cuda unconditionally."""
    import torch
    return 'cuda' if torch.cuda.is_available() else 'cpu'
