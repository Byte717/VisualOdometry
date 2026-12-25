"""G02_sec55_cut replication engine (written by the blind replicator; reads raw per-photo errors only)."""
import numpy as np

ROOT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
SETS7 = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']


def load_npz():
    z = np.load(ROOT + '/results/dimed_errors/errors_44runs.npz', allow_pickle=False)
    E = z['E']; runs = [str(r) for r in z['runs']]
    ds = z['ds'].astype(str); pl = z['pl'].astype(str); fn = z['fn'].astype(str)
    return E, runs, ds, pl, fn


def place_labels(ds, pl, fn, mode='std'):
    """mode std: NYUv2 blocks of 8 photo numbers, DDAD blocks of 80 frame numbers, iBims-1 photo,
    DIODE scan, KITTI drive, ETH3D scene, HAMMER scene.
    mode s5: NYUv2, DDAD, iBims-1 every photo its own place; others as std.
    mode scenes: as std but DIODE place = scene (indoors/scene_x or outdoor/scene_x)."""
    out = []
    for d, p, f in zip(ds, pl, fn):
        if d == 'NYUv2':
            lab = f if mode == 's5' else str(int(f) // 8)
        elif d == 'DDAD':
            frame = int(f.split('/')[1])
            lab = f if mode == 's5' else str(frame // 80)
        elif d == 'DIODE' and mode == 'scenes':
            lab = p.rsplit('/', 1)[0]
        else:
            lab = p
        out.append(d + '|' + lab)
    return np.array(out)


class Design:
    """Per set: place index of each photo, number of places, photo counts per place."""
    def __init__(self, ds, labels, sets):
        self.sets = list(sets)
        self.idx = {}      # set -> photo indices (into the full arrays)
        self.pidx = {}     # set -> place index per photo (0..P-1)
        self.P = {}
        self.npl = {}      # photos per place
        for s in self.sets:
            ii = np.where(ds == s)[0]
            labs = labels[ii]
            u, inv = np.unique(labs, return_inverse=True)
            self.idx[s] = ii; self.pidx[s] = inv; self.P[s] = len(u)
            self.npl[s] = np.bincount(inv, minlength=len(u)).astype(float)

    def place_sums(self, s, X):
        """X: photos(all) x V matrix of per-photo values -> P x V sums over photos in place."""
        Xi = X[self.idx[s]]
        P = self.P[s]
        out = np.zeros((P, Xi.shape[1]))
        np.add.at(out, self.pidx[s], Xi)
        return out


def draws(P, B, rng):
    """B x P matrix of counts of each place in a redraw of P places with replacement."""
    k = rng.integers(0, P, size=(B, P))
    C = np.zeros((B, P))
    rows = np.repeat(np.arange(B), P)
    np.add.at(C, (rows, k.ravel()), 1.0)
    return C


def set_means(design, s, absX, weighting='place', C=None):
    """Set-level mean |e| for every column of absX (photos x V).
    weighting 'place': photos equal within place, places equal within set.
    weighting 'photo': photos equal within set (place sums / total photos).
    C: None -> point value (V,), else B x P counts -> B x V."""
    S = design.place_sums(s, absX)              # P x V
    n = design.npl[s]
    if weighting == 'place':
        A = S / n[:, None]
        if C is None:
            return A.mean(0)
        return (C @ A) / C.sum(1, keepdims=True)
    else:
        if C is None:
            return S.sum(0) / n.sum()
        return (C @ S) / (C @ n)[:, None]


def pct(x, q, method='linear'):
    return np.percentile(x, q, method=method)
