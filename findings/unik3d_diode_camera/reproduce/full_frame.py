"""rhoA of fixed predicted cameras against UniK3D's DIODE-Indoor ground-truth camera, on the full
1024x768 frame (every pixel valid), plus positive controls. Usage:
    python full_frame.py --unik3d /path/to/UniK3D --out ../results/full_frame.json"""
import argparse
import json

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--unik3d', required=True, help='path to a UniK3D checkout (commit 29f7862)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args(list(argv[1:]))
    commit = c.checkout_commit(a.unik3d)
    rho, l0, l1 = c.load_unik3d_rho(a.unik3d)
    gt_cam, cam_line = c.load_diode_indoor_camera(a.unik3d)
    gt = c.rays(*gt_cam)
    out = {'unik3d_commit': commit, 'expected_commit': c.UNIK3D_COMMIT,
           'rho_source': f'unik3d/utils/evaluation_depth.py L{l0}-L{l1}',
           'gt_camera_fx_fy_cx_cy': gt_cam, 'gt_camera_source': f'unik3d/datasets/diode.py L{cam_line}',
           'cameras': {}, 'controls': {}}
    for name, cam in [('dataset_file_itself', gt_cam),
                      ('measured_lens_1336_1321', (*c.MEASURED_LENS, 512.0, 384.0)),
                      ('refit_lens_1336.05_1320.03', (*c.REFIT_LENS, 512.0, 384.0)),
                      ('moge_copy_lens_1321_1322', (*c.MOGE_LENS, 512.0, 384.0))]:
        code = c.rho_eval3d(rho, gt, c.rays(*cam))
        exact, emax = c.rho_closed_form(gt_cam, cam)
        out['cameras'][name] = {'fx_fy_cx_cy': cam, 'rhoA_code_path': round(code, 2),
                                'rhoA_closed_form': round(exact, 2), 'max_ray_error_deg': round(emax, 2)}
    # positive controls on a generic 640x480 pinhole: identity, and a planted 10% focal error
    base = (559.62, 558.37, 361.87, 241.13)
    planted = (base[0] * 1.1, base[1] * 1.1, base[2], base[3])
    g2 = c.rays(*base, h=480, w=640)
    out['controls']['generic_pinhole_itself'] = round(c.rho_eval3d(rho, g2, c.rays(*base, h=480, w=640)), 2)
    out['controls']['generic_pinhole_focal_plus_10pct'] = {
        'rhoA_code_path': round(c.rho_eval3d(rho, g2, c.rays(*planted, h=480, w=640)), 2),
        'rhoA_closed_form': round(c.rho_closed_form(base, planted, h=480, w=640)[0], 2)}
    json.dump(out, open(a.out, 'w'), indent=1)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
