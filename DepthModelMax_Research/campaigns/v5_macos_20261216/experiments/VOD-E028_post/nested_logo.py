"""Amendment 29 §3: descriptive, nested LOGO comparison on saved E028 train features."""

import csv
import hashlib
import json
import resource
import time
from itertools import combinations
from pathlib import Path

import numpy as np


IDENTITY = 'a1671169fff1c23289e5eefbf12420f2b02dd688b78a5c9f931ab354f7569c8f'
RANKS = (4, 8, 16)
SHRINKAGE = 0.1
MAX_SECONDS = 5400


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path):
    return json.loads(path.read_text())


def read_features(path, frame_ids, frame_hash):
    meta = load_json(path.with_suffix('.json'))
    identity = meta['identity']
    if (
        path.is_symlink()
        or meta['format'] != 'vod-scalefit-features-v1'
        or not meta['complete']
        or identity['code'] != IDENTITY
        or identity['frames'] != frame_hash
        or path.stat().st_size != meta['bytes']
        or sha256(path) != meta['sha256']
    ):
        raise ValueError(f'feature identity or checksum mismatch: {path}')
    with np.load(path, allow_pickle=False) as archive:
        features = archive['phi'].astype(np.float64)
        target = archive['ell'].astype(np.float64)
        ids = archive['ids'].tolist()
    if (
        ids != frame_ids
        or target.shape != features.shape[:2]
        or target.shape != (len(frame_ids), identity['views'])
        or target.size != meta['n']
        or not np.isfinite(features).all()
        or not np.isfinite(target).all()
    ):
        raise ValueError(f'feature shape, train ids, or values do not match: {path}')
    return features, target, meta


def fold_errors(gram, residual, train, test, width, exponents, ranks):
    """Residual ridge with a free intercept and the original weights as its center.

    The training Gram eigensystem is shared by all candidate penalties and ranks.
    Test rows use only the training means and eigensystem.
    """
    fit_gram = gram[np.ix_(train, train)]
    cross = gram[np.ix_(test, train)]
    means = fit_gram.mean(axis=0)
    grand = means.mean()
    fit_gram -= means[:, None] + means[None, :] - grand
    cross -= cross.mean(axis=1, keepdims=True) + means[None, :] - grand
    eigenvalues, eigenvectors = np.linalg.eigh(fit_gram)
    eigenvalues = np.maximum(eigenvalues, 0.0)
    trace = eigenvalues.sum()
    if trace <= 0:
        raise ValueError('nonpositive feature variance in a fitting fold')

    mean = residual[train].mean()
    coefficients = np.dot(eigenvectors.T, residual[train] - mean)
    basis = np.dot(cross, eigenvectors)
    bias_errors = residual[test] - mean
    multipliers = np.power(10.0, exponents)
    penalties = multipliers * trace / width
    fitted = np.dot(basis, coefficients[:, None] / (eigenvalues[:, None] + penalties))
    errors = [bias_errors - fitted.T]
    for rank in ranks:
        retained = eigenvalues[-rank:]
        if len(retained) != rank or retained[0] <= np.finfo(float).eps * eigenvalues[-1]:
            raise ValueError(f'not enough feature rank for k={rank} in a fitting fold')
        shrink = ((1.0 - SHRINKAGE) * retained + SHRINKAGE * trace / width) / (len(train) - 1)
        whitened_trace = (retained / shrink).sum()
        penalties = multipliers * whitened_trace / rank
        fitted = np.dot(
            basis[:, -rank:],
            coefficients[-rank:, None] / (retained[:, None] + shrink[:, None] * penalties),
        )
        errors.append(bias_errors - fitted.T)
    errors = np.concatenate(errors)
    if not (np.isfinite(errors).all() and np.isfinite(bias_errors).all()):
        raise ValueError('nonfinite held-out prediction errors')
    return errors, bias_errors


def nested_logo(features, target, group_ids, w0, exponents, ranks, deadline):
    n, views, width = features.shape
    features = features.reshape(n * views, width)
    residual = target.ravel() - np.dot(features, w0)
    gram = np.dot(features, features.T)
    groups = np.repeat(group_ids, views)
    labels = sorted(set(groups))
    members = [np.flatnonzero(groups == g) for g in labels]
    keys = [(rank, exp) for rank in (0, *ranks) for exp in exponents]
    inner_sse = np.zeros((len(labels), len(keys)))

    # When outer and inner held-out groups trade places, the fitting set is the same.
    for first, second in combinations(range(len(labels)), 2):
        if time.monotonic() > deadline:
            raise TimeoutError('S1 CPU time budget expired')
        held_a, held_b = members[first], members[second]
        train = np.flatnonzero((groups != labels[first]) & (groups != labels[second]))
        error, _ = fold_errors(gram, residual, train, np.r_[held_a, held_b], width, exponents, ranks)
        inner_sse[first] += np.square(error[:, len(held_a):]).sum(axis=1)
        inner_sse[second] += np.square(error[:, :len(held_a)]).sum(axis=1)

    methods = ['ridge', 'bias_only'] + (['whitened_truncated_ridge'] if ranks else [])
    predictions = {method: np.full(n * views, np.nan) for method in methods}
    selections = {method: [] for method in methods}
    ridge_indices = range(len(exponents))
    truncated_indices = range(len(exponents), len(keys))
    for outer, (label, test) in enumerate(zip(labels, members)):
        train = np.flatnonzero(groups != label)
        error, bias_error = fold_errors(gram, residual, train, test, width, exponents, ranks)
        predictions['bias_only'][test] = bias_error
        choices = {'ridge': ridge_indices}
        if ranks:
            choices['whitened_truncated_ridge'] = truncated_indices
        for method, candidates in choices.items():
            best = min(candidates, key=lambda i: (inner_sse[outer, i], -keys[i][1], keys[i][0]))
            rank, exponent = keys[best]
            predictions[method][test] = error[best]
            selections[method].append({
                'group': label,
                'k': rank or None,
                'lambda_exponent': exponent,
                'inner_rms_log_scale': float(np.sqrt(inner_sse[outer, best] / len(train))),
            })
    if not all(np.isfinite(error).all() for error in predictions.values()):
        raise ValueError('each view must be predicted exactly once in the outer folds')
    return {method: error.reshape(n, views) for method, error in predictions.items()}, selections


def main(argc: int, *argv: str) -> int:
    out = Path(__file__).resolve().parent
    source = out.with_name('VOD-E028_spr')
    if argc != 1:
        raise SystemExit('usage: nested_logo.py (reads the adjacent registered E028 train cache)')
    start = time.monotonic()
    with (source / 'frames.csv').open(newline='') as f:
        frames = list(csv.DictReader(f))
    ids = [r['id'] for r in frames]
    groups = [f"{r['dataset']}/{r['group']}" for r in frames]
    if len(set(ids)) != len(ids) or ids != sorted(ids) or any(r['role'] != 'train' for r in frames):
        raise ValueError('expected distinct, sorted train-only frame IDs')
    frame_hash = hashlib.sha256('\n'.join(ids).encode()).hexdigest()
    setup = load_json(source / 'setup.json')['frames']
    if (setup['ids_sha256'], setup['n_train'], setup['train_groups']) != (
        frame_hash, len(ids), len(set(groups))
    ):
        raise ValueError('saved train frame membership disagrees with the E028 firewall')
    teacher_path = source / 'features/teacher.npz'
    teacher_phi, target, teacher_meta = read_features(teacher_path, ids, frame_hash)

    summary = {
        'status': 'complete',
        'descriptive': True,
        'protocol': 'E028 train-only; nested leave-one-dataset/group-out; target teacher log metric scale; '
                    'errors pooled over held-out views (view-0 separately); no depth labels or dev frames',
        'feature_code_identity': IDENTITY,
        'script_sha256': sha256(Path(__file__)),
        'train_ids_sha256': frame_hash,
        'train_groups': len(set(groups)),
        'train_frames': len(ids),
        'views': target.shape[1],
        'shrinkage': SHRINKAGE,
        'rank_grid': list(RANKS),
        'numpy': np.__version__,
        'subjects': {},
    }
    with (out / 'held_out.csv').open('x', newline='') as f:
        fields = ('subject', 'method', 'group', 'frame_id', 'view', 'error_log_metric_scale')
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        for path in sorted(teacher_path.parent.glob('*.npz')):
            if path == teacher_path:
                tag = 'SL'
                features, metadata = teacher_phi, teacher_meta
            else:
                tag = path.stem
                features, _, metadata = read_features(path, ids, frame_hash)
                if metadata['views_sha256'] != teacher_meta['views_sha256']:
                    raise ValueError(f'augmentation provenance disagrees: {path}')
                if metadata['identity']['subject']['tag'] != tag or features.shape != teacher_phi.shape:
                    raise ValueError(f'subject identity or feature geometry disagrees: {path}')
            fit_dir = source / 'subjects' / tag
            fit_path = fit_dir / 'fit.npz'
            fit = load_json(fit_dir / 'fit.json')
            fit_sha = sha256(fit_path)
            if (
                not fit['train_only']
                or fit['ids_sha256'] != frame_hash
                or fit['groups'] != sorted(set(groups))
                or fit_sha != fit['fit_npz_sha256']
            ):
                raise ValueError(f'fit metadata disagrees with saved train features: {fit_path}')
            with np.load(fit_path, allow_pickle=False) as z:
                w0 = z['w0']
            exponents = tuple(fit['lambda_exps'])
            print(f'{tag}: start nested train-only folds', flush=True)
            all_views, selections = nested_logo(features, target, groups, w0, exponents, RANKS, start + MAX_SECONDS)
            v0, selections_v0 = nested_logo(
                features[:, :1], target[:, :1], groups, w0, exponents, (), start + MAX_SECONDS
            )
            subject = {
                'feature_sha256': metadata['sha256'],
                'fit_sha256': fit_sha,
                'lambda_exponents': list(exponents),
                'methods': {},
            }
            for suffix, errors, choices in (('', all_views, selections), ('_view0', v0, selections_v0)):
                for method, error in errors.items():
                    name = method + suffix
                    subject['methods'][name] = {
                        'n_held_out': error.size,
                        'rms_lp': float(100 * np.sqrt(np.mean(error ** 2))),
                        'view0_rms_lp': float(100 * np.sqrt(np.mean(error[:, 0] ** 2))),
                        'selected_in_outer_fold': choices[method],
                    }
                    for index, (fid, group) in enumerate(zip(ids, groups)):
                        writer.writerows(
                            dict(subject=tag, method=name, group=group, frame_id=fid, view=view,
                                 error_log_metric_scale=value)
                            for view, value in enumerate(error[index])
                        )
            f.flush()
            summary['subjects'][tag] = subject
            print(json.dumps({'subject': tag, 'rms_lp': {
                name: data['rms_lp'] for name, data in subject['methods'].items()
            }}), flush=True)
    summary['elapsed_s'] = time.monotonic() - start
    summary['peak_rss_bytes_macos'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    with (out / 'summary.json').open('x') as f:
        json.dump(summary, f, indent=2, allow_nan=False)
        f.write('\n')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
