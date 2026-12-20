"""R06 — is the SUN RGB-D Xtion 'true' focal consistent with the RGB camera? (read-only; manifests + saved per-view focal errors)
External reference (read from the TUM RGB-D 'file formats' page on 2026-12-17, https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats):
  Freiburg 3 (Asus Xtion) RGB fx = 535.4, fy = 539.2 px;  Freiburg 3 IR fx = 567.6, fy = 570.2 px  (640x480, undistorted).
Different physical Xtion units can differ; this is a consistency check, not a calibration."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
CAMP = HERE.parent


def main(argc: int, *argv: str) -> int:
    import numpy as np
    import pandas as pd
    m = pd.DataFrame([json.loads(l) for l in (CAMP / 'manifests' / 'cache_A.vitl.jsonl').read_text().splitlines()])
    m = m[(m.view == 'orig') & (m.camera_id.str.contains('/xtion/'))]
    fx = float(np.median([k[0] for k in m.K_view]))
    out = {'sun_xtion_fx_px': fx, 'sun_xtion_image_wh': [int(m.hw_view.iloc[0][1]), int(m.hw_view.iloc[0][0])],
           'tum_fr3_rgb_fx': 535.4, 'tum_fr3_ir_fx': 567.6,
           'log_ratio_sun_vs_tum_rgb': float(np.log(fx / 535.4)), 'log_ratio_sun_vs_tum_ir': float(np.log(fx / 567.6))}
    # observed solver focal error on Xtion relative to each foundation's dev-wide solver bias (R01-3)
    fe = pd.read_csv(HERE / 'data' / 'r01_focal_elasticity.csv').set_index('foundation')
    out['xtion_dlogf_minus_devwide_bias'] = {f: float(fe.loc[f, 'mean_dlogf_sun_xtion'] - fe.loc[f, 'mean_dlogf']) for f in fe.index}
    out['prediction_if_sun_K_is_IR_focal'] = -out['log_ratio_sun_vs_tum_rgb']
    (HERE / 'data' / 'r06_xtion_intrinsics.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
