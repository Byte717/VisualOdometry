"""Shared machinery for the T02_repair_trial_odds repros (audit A2). Read-only on the repo.

`run(seed, N, rows, **opt)` is experiments/X6_claim1/repair_trial/judge_checks/chance.py, line for line, with the same
RNG calls in the same order (so `run(s, 1200, ROWS)` prints exactly what `chance.py s 1200` printed), plus options:
  blindT: also score the trucks makers' arm with part (b) blind to the height, own = t(*r). Uses no RNG, so the draws
          (and every as-filed number) are unchanged; the blind arm is scored on the same worlds (paired).
  lens:   foot fault hits drawn per lens set (scanner), np.repeat(g.random(7) < share, LENS), not per group (other stream).
  beta:   parameters of the share draw when not 'all' (filed (2, 1)); sensitivity only.
  lens_size: with lens, also one size per lens set in the k == 0 branch (normal(.027, .015) per scanner); sensitivity only.
sizes.npy (from g2.py 300 5, as in output.txt) is rebuilt in WORK if missing; its g2 stdout is checked against output.txt.
"""
import os, sys, subprocess, hashlib, pathlib, numpy as np

RA = pathlib.Path(__file__).resolve().parents[3]
J = RA/'experiments/X6_claim1/repair_trial/judge_checks'
WORK = pathlib.Path(os.environ.get('T02_WORK', '/private/tmp/claude-501/s/696709316433/scratchpad/T02v'))
sys.path.insert(0, str(J))
from g1 import bounds, L                                   # noqa: E402  (the judge's own bounds, imported, not copied)

LENS = [3, 7, 3, 4, 3, 9, 2]                               # ruler groups per lens set, m1.py output (output.txt:68); sum 31
ROWS = (('rest between the two readings of (b)', (.012, .021), (.012, .015), None, .5, .8), ('rest by the mended reading of (b)', (.018, .021), (.0146, .0155), None, .5, .8), ('rest by the old reading of (b)', (.012, .0145), (.0115, .0125), None, .5, .8), ('as row 1, fault common to all places', (.012, .021), (.012, .015), None, 1, 1), ('as row 1, share quite unknown', (.012, .021), (.012, .015), None, 0, 0), ('as row 1, height as paint reads it, 5.1 cm', (.012, .021), (.012, .015), 5.1, .5, .8))
SHORT = dict(zip([r[0] for r in ROWS], ('mid', 'mended', 'old', 'all', 'unknown', 'h5.1')))


def sizes():
    f = WORK/'sizes.npy'
    if not f.exists():
        WORK.mkdir(parents=True, exist_ok=True)
        out = subprocess.run([sys.executable, '-I', '-c', f"import runpy,sys; sys.path.insert(0, {str(J)!r}); sys.argv=['g2.py','300','5']; runpy.run_path({str(J/'g2.py')!r}, run_name='__main__')"], cwd=WORK, capture_output=True, text=True, check=True).stdout
        filed = open(J/'output.txt').read().split('== g2.py 300 5\n')[1].split('== g3.py')[0]
        assert out == filed, 'g2 output differs from output.txt'
    return np.load(f), hashlib.sha256(f.read_bytes()).hexdigest()[:16]


def run(seed, N, rows=ROWS, blindT=False, lens=False, lens_size=False, S=None, beta=(2, 1)):
    """Returns {row label: dict(F=array N x 3 (lit, own, un), T=array N x 3, TB=array N (trucks own, (b) blind) or None)}."""
    g = np.random.default_rng(seed)
    def rest(n, split, R):
        s = np.sqrt(np.array(split))*R; return [s[0]*np.abs(g.normal(1, .5, n))/np.sqrt(1.25)]+[x*g.standard_normal(n) for x in s[1:]]
    def share(p_all): return 1. if g.random() < p_all else g.beta(*beta)
    def foot(p_all, RF):
        k = g.integers(4)
        if k == 0: d = np.repeat(g.normal(.027, .015, 7), LENS) if lens_size else g.normal(.027, .015, 31)
        else:
            w = np.array([(1, 1, 1, 1, 1), (3, 3, 3, 1, 0), (.5, .5, .5, 3, 3)][k-1], float); q = S[g.choice(5, 31, p=w/w.sum()), g.integers(0, S.shape[1], 31), 0]; d = -np.nan_to_num(q)
        if lens: return d*np.repeat(g.random(7) < share(p_all), LENS), rest(31, (.64, .36), g.uniform(*RF)), .007
        return d*(g.random(31) < share(p_all)), rest(31, (.64, .36), g.uniform(*RF)), .007
    def trucks(p_all, RT, HT):
        h = g.uniform(3.6, 5.1)/4.4 if HT is None else HT/4.4; return g.normal(.0155, .004, 26)*h*(g.random(26) < share(p_all)), rest(26, (.49, .33, .18), g.uniform(*RT)), .005
    def gates(x, blind=False):
        d, r, u = x; n = len(d); hit = d != 0; t = lambda *c: bounds(np.column_stack(c))[0] <= L
        lit = t(*r, d); own = t(r[0], r[1]+d, *r[2:]); un = t(*r, g.normal(0, u, n)*hit)
        return (lit, own, un, t(*r)) if blind else (lit, own, un)
    out = {}
    for label, RF, RT, HT, pf, pt in rows:
        F = np.array([gates(foot(pf, RF)) for _ in range(N)]); T = np.array([gates(trucks(pt, RT, HT), blindT) for _ in range(N)])
        out[label] = dict(F=F, T=T[:, :3], TB=T[:, 3] if blindT else None)
    return out


def filed_line(label, F, T):
    """The exact line chance.py prints."""
    f, t = F.mean(0), T.mean(0); b = lambda X: (X[:, 0] & X[:, 1]).mean()
    return f'{label:46s} foot: words {f[0]:.2f}, makers own {f[1]:.2f}, both {b(F):.2f}, uncertainty only {f[2]:.2f} | trucks {t[0]:.2f} {t[1]:.2f} {b(T):.2f} {t[2]:.2f} | BOTH SETS: words and makers {b(F)*b(T):.3f}, words, .025 of repaired truth only {f[0]*t[0]:.3f}, uncertainty and makers {(F[:,1]&F[:,2]).mean()*(T[:,1]&T[:,2]).mean():.3f}, uncertainty, repaired only {f[2]*t[2]:.2f}'


def filed_block(seed):
    return open(J/'output.txt').read().split(f'== chance.py {seed} 1200\n')[1].split('\n==')[0].split('\n')


def both(X): return (X[:, 0] & X[:, 1]).mean()
