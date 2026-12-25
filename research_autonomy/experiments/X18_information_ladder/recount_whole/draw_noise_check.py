import sys, io, contextlib, numpy as np
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/X18_information_ladder/code')
import x18_ladder as X
X.TAG = 'diag'
D, _ = X.read_npz()
with contextlib.redirect_stdout(io.StringIO()): W, info, nrec, files = X.read_whole('/private/tmp/claude-501/s/457653932754/scratchpad/x22_records', D)
C = X.prepare(W, X.SEVEN, lambda s: [W[x] for x in X.SEVEN if x != s])
for n in (1, 3, 5):
    r4 = X.score([(W[s], np.abs(W[s].e['moge2','K']), None) for s in X.SEVEN])
    out = []
    for rows in (slice(None), slice(0, 1000), slice(1000, None), slice(0, 500), slice(500, 1000), slice(1000, 1500), slice(1500, 2000)):
        x = X.score([(W[s], X.r5(W[s], W[s].e['moge2','K'], n, *C[s,'moge2'][:2], 'shrunk', rows=rows)[0], None) for s in X.SEVEN])
        out.append(X.gain(x, r4)[0])
    print(n, 'all', round(out[0],2), 'halves', [round(v,2) for v in out[1:3]], 'quarters', [round(v,2) for v in out[3:]])
