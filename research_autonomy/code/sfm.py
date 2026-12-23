"""Self-calibrated structure from motion per scene (Gate 2). Sees RGB and the ensemble's predicted field of view only.
usage: python sfm.py <panel dir> <results dir with <member>.jsonl> <out dir> [workers]
Writes <out>/<scene>.npz: per registered image keypoints (x, y in pixels) and SfM depth, plus focal; and <out>/focal.json."""
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

cv2.setNumThreads(1)

ENS = ['metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d']


def run(a):
    panel, out, scene, rows, fov = a; import pycolmap
    pycolmap.logging.minloglevel = 2; t0 = time.time(); w = f"{os.environ.get('TMPDIR', out)}/sfm_{os.getpid()}_{scene}"; os.makedirs(w+'/im', exist_ok=True); size = set()
    for r in rows:
        im = np.load(f"{panel}/{r['npz']}")['rgb']; size.add(im.shape[:2]); cv2.imwrite(f"{w}/im/{r['npz'][:-4]}.png", im[..., ::-1])
    info = dict(scene=scene, frames=len(rows), sizes=len(size))
    try:
        H, W = next(iter(size)); f0 = W/2/np.tan(np.radians(fov)/2); db = w+'/db.db'; info['f0'] = f0
        ro = pycolmap.ImageReaderOptions(); ro.camera_model = 'SIMPLE_RADIAL'; ro.camera_params = f'{f0},{W/2},{H/2},0'
        eo = pycolmap.FeatureExtractionOptions(); eo.num_threads = 8; mo = pycolmap.FeatureMatchingOptions(); mo.num_threads = 8; io = pycolmap.IncrementalPipelineOptions(); io.num_threads = 8
        pycolmap.extract_features(db, w+'/im', camera_mode=pycolmap.CameraMode.SINGLE if len(size) == 1 else pycolmap.CameraMode.AUTO, reader_options=ro, extraction_options=eo, device=pycolmap.Device.cpu)
        pycolmap.match_exhaustive(db, matching_options=mo, device=pycolmap.Device.cpu); pycolmap.set_random_seed(0)
        rec = pycolmap.incremental_mapping(db, w+'/im', w+'/sp', options=io); d = {}
        if rec:
            m = max(rec.values(), key=lambda x: x.num_reg_images()); cam = next(iter(m.cameras.values())); info.update(models=len(rec), registered=m.num_reg_images(), f=float(cam.params[0]), k=float(cam.params[3]), reproj=float(m.compute_mean_reprojection_error()))
            for i in m.images.values():
                if not i.has_pose:
                    continue
                T = i.cam_from_world() if callable(i.cam_from_world) else i.cam_from_world; p = [(q.xy, q.point3D_id) for q in i.points2D if q.has_point3D()]
                p = [(x, m.points3D[j]) for x, j in p]; p = [(x, q.xyz) for x, q in p if q.track.length() >= 3 and q.error < 2]
                if p:
                    X = np.array([x for x, _ in p]); Z = (T*np.array([q for _, q in p]))[:, 2]; d[i.name[:-4]] = np.c_[X, Z][Z > 0]
        np.savez(f'{out}/{scene}.npz', **d)
    except Exception as e:
        info['error'] = repr(e)[:300]
    shutil.rmtree(w, ignore_errors=True); info['seconds'] = round(time.time()-t0); print(json.dumps(info), flush=True); return info


def main(argc, *argv):
    panel, res, out = argv[1:4]; os.makedirs(out, exist_ok=True); rows = [json.loads(l) for l in open(f'{panel}/index.jsonl')]; by = {}
    for r in rows:
        by.setdefault(r['scene'], []).append(r)
    fov = {}
    for m in ENS:
        for r in map(json.loads, open(f'{res}/{m}.jsonl')):
            if r['reg'] == 'U':
                fov.setdefault(r['scene'], []).append(r['fov'])
    with ProcessPoolExecutor(int(argv[4]) if argc > 4 else 4) as ex:
        infos = list(ex.map(run, [(panel, out, s, v, float(np.median(fov[s]))) for s, v in by.items()]))
    json.dump(infos, open(f'{out}/info.json', 'w'), indent=1)
    json.dump({i['scene']: i['f'] if i.get('f') and .5 < i['f']/i['f0'] < 2 else None for i in infos}, open(f'{out}/focal.json', 'w'))
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
