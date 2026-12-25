"""L06: which DIODE focal did the published K runs most likely get? Metric3D's depth scales with the given focal (canonical camera);
DA3 with the mean of fx and fy. Prints the median signed error per set for a few K and U runs."""
import numpy as np
z = np.load('/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/results/dimed_errors/errors_44runs.npz')
E, runs, ds = z['E'], [str(r) for r in z['runs']], z['ds'].astype(str)
S = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
for r in ['metric3d_v2', 'metric3d_v2_vitg_withK', 'metric3d_v2_vits_withK', 'da3_metric_withK', 'depthvlm_withK', 'moge2', 'moge2_withK', 'depth_pro', 'depth_pro_withK', 'depthpro2', 'depthpro2_withK', 'unidepth_v2', 'unidepth_v2_withK', 'unik3d', 'unik3d_withK', 'foundationgeo', 'foundationgeo_withK', 'metricanything_pointmap', 'metricanything_pointmap_withK']:
    j = runs.index(r); print(f'{r:32s}', ' '.join(f'{s}:{np.nanmedian(E[ds == s, j]):+.3f}' for s in S))
k = ds == 'DIODE'
import collections
print('ln(1321.38/886.81) =', np.log(1321.38/886.81), ' ln(1321.56/906.94) =', np.log(np.mean([1321.38,1321.74])/np.mean([886.81,927.06])))
