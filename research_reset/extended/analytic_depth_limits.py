"""Numerical proofs and counterexamples for the two queued depth decoders."""

import argparse
import math
from pathlib import Path

import numpy as np

from depthModelMax.v5.config import code_identity
from research_reset.architecture_v1.s12.probe import save
from research_reset.prep.net import sha256_file


HERE = Path(__file__).resolve().parent


def two_worlds():
    truth = np.array([[1., 4.], [4., 1.]])
    actions = {'coherent_mode': [1., 4.], 'log_mean': [2., 2.], 'raw_absrel_bayes_point': [1., 1.]}
    raw_risk = {name: float(np.mean(np.abs(point/truth - 1))) for name, point in actions.items()}
    # Per-ray absolute relative risk is absolute loss in metres under inverse-depth-weighted probabilities.
    weights = (.5 / truth[:, 0])
    normalised = weights / weights.sum()
    assert normalised[0] == .8 and raw_risk['raw_absrel_bayes_point'] < raw_risk['coherent_mode']
    return dict(action_raw_absrel=raw_risk, joint_incoherent_mass=0., independent_incoherent_mass=.5,
                risk_weighted_mass_near=float(normalised[0]))


def contrast_check():
    seed = 88131
    rng = np.random.default_rng(seed)
    samples = 200_000
    log_scale = math.log(2)
    scale = rng.choice([-log_scale, log_scale], size=(samples, 2))
    deviations = rng.laplace(0, .10, (samples, 2))
    measured = [float(np.diff(values, axis=1).var()) for values in (deviations, scale+deviations)]
    formula = [.04, .04 + 2*log_scale**2]
    np.testing.assert_allclose(measured, formula, atol=.01, rtol=0.)
    return dict(seed=seed, scenes=samples, shared_empirical_variance=measured[0],
                independent_empirical_variance=measured[1], predicted_variance=formula)


def coarse_visibility():
    endpoints = np.linspace(-4, 4, 801)
    midpoint = (endpoints[:, None] + endpoints) / 2
    negative_loss = np.logaddexp(0., endpoints)
    cross_entropy = (negative_loss[:, None] + np.logaddexp(0., -midpoint) + negative_loss) / 3
    optimum = -math.log(2)
    entropy = -(math.log(1/3) + 2*math.log(2/3)) / 3
    measured = float(cross_entropy.min())
    assert entropy <= measured < entropy + 1e-5
    return dict(optimal_near_probability=1/3, optimal_logit=optimum, bound_cross_entropy=entropy,
                grid_min_cross_entropy=measured, output_sample_spacing=4,
                worst_correct_bin_midpoint_absrel=math.exp(math.log(16/.35)/(2*16))-1.)


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', required=True, type=Path)
    args = parser.parse_args(argv[1:])
    out = HERE / 'experiments' / 'E027' / 'done.json'
    if out.exists():
        raise FileExistsError('The E027 analytic checks have a receipt')
    save(out, dict(role='mathematical_diagnostic', source_sha256=sha256_file(args.snapshot),
                   code_identity=code_identity(), two_worlds=two_worlds(), contrasts=contrast_check(),
                   routed_visibility=coarse_visibility()))
    print('Verified decision, contrast-variance and visibility limits')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
