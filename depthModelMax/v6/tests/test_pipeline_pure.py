import math

import numpy as np

from depthModelMax.v6 import pipeline as PL


def test_feature_vector_layout_matches_scale_geometry_features():
    inp = {'log_f': 0.3, 'scale': 2.0, 'shift': 0.1, 'valid_frac': 0.9, 'mask_mean': 0.8, 'nonpos_frac': 0.0, 'logD_mean': 1.1, 'logD_std': 0.4, 'q': [0, 1, 2, 3, 4], 'hw': (384, 512)}
    x = PL.feature_vector(inp, 'U', 0.3)
    assert x.shape == (16,)
    assert x[0] == 0.3 and x[1] == 0.0 and abs(x[2] - math.log(2.0)) < 1e-12 and x[3] == 0.0 and abs(x[4] - math.log(512 / 384)) < 1e-12
    assert list(x[5:11]) == [0.1, 0.9, 0.8, 0.0, 1.1, 0.4] and list(x[11:]) == [0, 1, 2, 3, 4]
    assert PL.feature_vector(inp, 'K', 0.25)[3] == 1.0
