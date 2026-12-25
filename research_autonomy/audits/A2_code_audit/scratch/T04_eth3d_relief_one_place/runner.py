"""Run a repo script with ETH3D relief_2 merged into relief (MERGE=1) or unchanged (MERGE=0). Read-only."""
import sys, os, importlib, numpy as np
RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
MERGE = os.environ.get('MERGE', '1') == '1'
target = sys.argv[1]; d = os.path.dirname(os.path.abspath(target)); name = os.path.basename(target)[:-3]
for p in (RA+'/code', RA+'/code/x12', d): sys.path.insert(0, p)
import paper_numbers as P, c1_score as c1, e28_without_diode as D
fx = lambda s, v: 'relief' if MERGE and s == 'ETH3D' and v == 'relief_2' else v
op, oc, orp = P.place, c1.site, D.read_public
P.place = lambda s, f: fx(s, op(s, f))
c1.site = lambda f, r: fx(f, oc(f, r))
def rp():
    E, ds, block, pl, lost = orp()
    g = lambda a: np.where((ds == 'ETH3D') & (a == 'relief_2'), 'relief', a) if MERGE else a
    return E, ds, g(block), g(pl), lost
D.read_public = rp
m = importlib.import_module(name)
if os.environ.get('NOSHOWN'):
    import judge as _J; _J.SHOWN.clear()  # merged counting cannot give the printed Table 5 back

if os.environ.get('BIGDRAWS'): m.DRAWS = int(os.environ['BIGDRAWS'])
argv = [target]+sys.argv[2:]
sys.exit(m.main(len(argv), *argv))
