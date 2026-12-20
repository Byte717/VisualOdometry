"""Shared session-2 experiment machinery: world loading, one-fold training/prediction, evaluation tables."""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
import numpy as np
import torch

from depthModelMax.v6 import campaign as C, cachedata as cd, s2cohort as S2, robust as R

DATASETS = ('av2', 'sunrgbd', 'arkitscenes', 'tum')
NEW_FAMS = ('arkit_ipad', 'tum_fr1', 'tum_fr2', 'tum_fr3')


class World:
    """Everything for one foundation and regime over the train+dev buckets of all datasets (originals only)."""

    def __init__(self, foundation, regime, datasets=DATASETS, load_tokens=False):
        self.f, self.regime = foundation, regime
        co = S2.Cohort2(foundation, views=('orig',), buckets=('train', 'dev'), datasets=datasets, load_tokens=load_tokens)
        self.co = co
        self.logD = R.logD_of(co, regime)
        self.ystar = cd.oracle_log_scale(self.logD, co.gt)
        self.ok = np.isfinite(self.ystar)
        self.G, self.P = R.geom(co, regime), R.pooled_of(co)
        self.base = cd.absrel_rows(self.logD, co.gt)
        self.oracle = cd.absrel_rows(self.logD, co.gt, np.where(self.ok, self.ystar, 0))
        self.fam, self.dset, self.gkey = co.family, co.dataset, co.gkey
        _, self.fam_i = np.unique(self.fam, return_inverse=True)
        _, self.dset_i = np.unique(self.dset, return_inverse=True)
        _, self.scene_i = np.unique(self.gkey, return_inverse=True)
        _, self.cam_i = np.unique(co.camera_id, return_inverse=True)
        self.T = (torch.from_numpy(self.logD), torch.from_numpy(co.gt), torch.from_numpy(np.where(self.ok, self.ystar, 0).astype(np.float32)))

    def fold(self, train_mask, spec='C', strategy='R0', seed=0, val_frac=0.15, lam=1.0, epochs=40, patience=8, hidden=128, scaler='z', paired=None, **kw):
        """Fit on train_mask (finite-oracle views); returns y_hat for ALL views (clipped to train percentile range) and info."""
        ood, off = None, None
        if '+' in strategy:
            strategy, ood = strategy.split('+')
            if ood in ('offD', 'offF', 'offC'):
                off, ood = ood, None
        tr_all = train_mask & self.ok
        gtr = np.unique(self.gkey[tr_all])
        rng = np.random.default_rng(0)
        vg = set(rng.choice(gtr, max(2, int(val_frac * len(gtr))), replace=False))
        va = tr_all & np.isin(self.gkey, list(vg))
        tr = tr_all & ~va
        Gx, Px = R.feature_sets(self.G, self.P, spec)
        kind = 'robust' if spec == 'G2_robust' else scaler
        def prep(X, clip=None, Xc=None):
            if X is None:
                return (None, None) if Xc is not None else None
            mu, sd = R.fit_scalers(X, tr, kind)
            f_ = lambda A: torch.from_numpy(R.apply_scaler(A, mu, sd, 5.0 if kind == 'robust' else clip).astype(np.float32))
            return (f_(X), f_(Xc)) if Xc is not None else f_(X)
        paired_arg = None
        if paired is not None:
            Gc, Pc, dy, pm, lamp = paired
            Gxc, Pxc = R.feature_sets(Gc, Pc, spec)
            Zg, Zgc = prep(Gx, Xc=Gxc) if Gx is not None else (None, None)
            Zp, Zpc = prep(Px, Xc=Pxc) if Px is not None else (None, None)
            paired_arg = (Zgc, Zpc, dy, pm, lamp)
        else:
            Zg, Zp = prep(Gx), prep(Px)
        base_fam = None
        if strategy == 'R4n':
            base_fam = {f: float(self.base[tr & (self.fam_i == f)].mean()) for f in np.unique(self.fam_i[tr])}
        model, hist = R.fit(Zg, Zp, *self.T[:2], self.T[2], np.nonzero(tr)[0], np.nonzero(va)[0], seed, strategy=strategy, fam=self.fam_i, dset=self.dset_i,
                            scene=self.scene_i, base_fam=base_fam, lam=lam, epochs=epochs, patience=patience, hidden=hidden,
                            paired=paired_arg, unit=(None if off is None else {'offD': self.dset_i, 'offF': self.fam_i, 'offC': self.cam_i}[off]), **kw)
        lo, hi = np.percentile(self.ystar[tr_all], [0.5, 99.5])
        y = np.clip(R.predict(model, Zg, Zp), lo, hi)
        const = R.best_constant(self.logD, self.co.gt, tr_all)
        if ood:
            w = self.ood_weight(tr)
            y = (w * y) if ood == 'oodz' else const + w * (y - const)
        yc_out = np.clip(R.predict(model, paired_arg[0], paired_arg[1]), lo, hi) if paired_arg is not None else None
        return y, {'y_crop': yc_out, 'n_fit': int(tr.sum()), 'n_val': int(va.sum()), 'epochs': len(hist), 'const': const, 'params': int(sum(p.numel() for p in model.parameters()))}

    def ood_weight(self, tr, q=90):
        """Train-only novelty shrinkage weight w in (0,1]: squared Mahalanobis distance d2 of [standardised geometry statistics, 16 PCA components of the pooled tokens]
        from the fitting views; w = exp(-max(0, d2 - q90)/q90) with q90 the 90th percentile of d2 on the fitting views (no evaluation data enters)."""
        mu, sd = R.fit_scalers(self.G, tr)
        Zg = (self.G - mu) / sd
        mp, sp = R.fit_scalers(self.P, tr)
        Zp = (self.P - mp) / sp
        U, S_, Vt = np.linalg.svd(Zp[tr] - Zp[tr].mean(0), full_matrices=False)
        pcs = (Zp - Zp[tr].mean(0)) @ Vt[:16].T
        X = np.concatenate([Zg, pcs], 1)
        m = X[tr].mean(0)
        cov = np.cov((X[tr] - m).T) + 1e-3 * np.eye(X.shape[1])
        d2 = np.einsum('ij,jk,ik->i', X - m, np.linalg.inv(cov), X - m)
        qv = np.percentile(d2[tr], q)
        return np.exp(-np.maximum(0.0, d2 - qv) / qv)

    def ar(self, y):
        return cd.absrel_rows(self.logD, self.co.gt, np.where(np.isfinite(y), y, 0.0) if np.ndim(y) else y)

    def evaluate(self, y, mask, n=500, seed=0):
        """Per-family rel. change (paired scene-cluster bootstrap) and aggregate over adequate families on `mask`."""
        return R.cluster_boot(self.base, self.ar(y), self.fam, self.gkey, mask & self.ok, n=n, seed=seed)

    def lofo_masks(self, family):
        return (self.co.bucket == 'train') & (self.fam != family), np.isin(self.co.bucket, ['train', 'dev']) & (self.fam == family)

    def lodo_masks(self, dataset):
        return (self.co.bucket == 'train') & (self.dset != dataset), np.isin(self.co.bucket, ['train', 'dev']) & (self.dset == dataset)


class FusedWorld(World):
    """Geometric-mean fusion of two foundations (log depth averaged where both valid); inputs = concatenated geometry statistics and pooled tokens of both."""

    def __init__(self, fa, fb, regime, datasets=DATASETS):
        Wa, Wb = World(fa, regime, datasets), World(fb, regime, datasets)
        assert (Wa.co.view_id == Wb.co.view_id).all()
        self.Wa, self.Wb = Wa, Wb
        self.f, self.regime, self.co = f'fused({fa}+{fb})', regime, Wa.co
        self.logD = (0.5 * (Wa.logD + Wb.logD)).astype(np.float32)
        co = self.co
        self.ystar = cd.oracle_log_scale(self.logD, co.gt)
        self.ok = np.isfinite(self.ystar)
        self.G, self.P = np.concatenate([Wa.G, Wb.G], 1), np.concatenate([Wa.P, Wb.P], 1)
        self.base = cd.absrel_rows(self.logD, co.gt)
        self.oracle = cd.absrel_rows(self.logD, co.gt, np.where(self.ok, self.ystar, 0))
        self.fam, self.dset, self.gkey = Wa.fam, Wa.dset, Wa.gkey
        self.fam_i, self.dset_i, self.scene_i, self.cam_i = Wa.fam_i, Wa.dset_i, Wa.scene_i, Wa.cam_i
        self.T = (torch.from_numpy(self.logD), torch.from_numpy(co.gt), torch.from_numpy(np.where(self.ok, self.ystar, 0).astype(np.float32)))


def make_world(name, regime, datasets=DATASETS):
    if name.startswith('fused:'):
        a, b = name[6:].split('+')
        return FusedWorld(a, b, regime, datasets)
    return World(name, regime, datasets)
