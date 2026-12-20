"""Session 3: fetch a handful of real samples (Hypersim, TartanAir) by HTTP range requests under a hard byte budget.

Only openly licensed, login-free public URLs are used (Hypersim: CC BY-SA 3.0 on Apple's CDN; TartanAir: BSD-3-Clause per the
Hugging Face dataset card).  Output goes to the campaign scratch directory; the manifest (URL, member, bytes, sha256) is
written to research_reset/manifests/real_samples_s3.json so that the samples can be re-fetched bit-identically.
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research_reset.data.remote_zip import Budget, RemoteZip  # noqa: E402

SCRATCH = ROOT / 'DepthModelMax_Research/.scratch/research_reset_s3_20261219'
CAP = 1_000_000_000

HYP_URL = 'https://docs-assets.developer.apple.com/ml-research/datasets/hypersim/v1/scenes/{scene}.zip'
HYP_SCENES = {'ai_001_001': [0, 30, 60], 'ai_037_002': [0, 30], 'ai_023_005': [0, 30]}
HYP_FILES = ['images/scene_cam_00_final_preview/frame.{f:04d}.tonemap.jpg', 'images/scene_cam_00_final_preview/frame.{f:04d}.color.jpg',
             'images/scene_cam_00_geometry_hdf5/frame.{f:04d}.depth_meters.hdf5', 'images/scene_cam_00_geometry_hdf5/frame.{f:04d}.normal_cam.hdf5',
             'images/scene_cam_00_geometry_hdf5/frame.{f:04d}.render_entity_id.hdf5']
HYP_META = ['_detail/metadata_scene.csv', '_detail/metadata_cameras.csv']
HYP_CAM_CSV = 'https://raw.githubusercontent.com/apple/ml-hypersim/master/contrib/mikeroberts3000/metadata_camera_parameters.csv'

TA_BASE = 'https://huggingface.co/datasets/theairlabcmu/tartanair/resolve/main/{env}/{lvl}/{kind}.zip'
TA_SAMPLES = {('abandonedfactory', 'Easy', 'P000'): [0, 200, 400], ('neighborhood', 'Easy', 'P000'): [0, 300]}


def main(argc: int, *argv: str) -> int:
    out = SCRATCH / 'real'
    budget = Budget(SCRATCH / 'budget.json', CAP)
    manifest = {'cap_bytes': CAP, 'files': []}

    def save(path: Path, data: bytes, url: str, member: str):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        manifest['files'].append({'path': str(path.relative_to(out)), 'url': url, 'member': member, 'bytes': len(data),
                                  'sha256': hashlib.sha256(data).hexdigest()})

    for scene, frames in HYP_SCENES.items():
        url = HYP_URL.format(scene=scene)
        z = RemoteZip(url, budget)
        for m in HYP_META:
            save(out / 'hypersim' / scene / m, z.read(f'{scene}/{m}'), url, f'{scene}/{m}')
        for f in frames:
            for t in HYP_FILES:
                name = f'{scene}/{t.format(f=f)}'
                save(out / 'hypersim' / name, z.read(name), url, name)
        print(scene, 'budget used', budget.state['bytes'])
    import requests
    r = requests.get(HYP_CAM_CSV, timeout=60); r.raise_for_status(); budget.charge(HYP_CAM_CSV, len(r.content))
    save(out / 'hypersim' / 'metadata_camera_parameters.csv', r.content, HYP_CAM_CSV, 'metadata_camera_parameters.csv')

    for (env, lvl, traj), frames in TA_SAMPLES.items():
        for kind, pat in (('image_left', '{env}/{lvl}/{traj}/image_left/{f:06d}_left.png'),
                          ('depth_left', '{env}/{lvl}/{traj}/depth_left/{f:06d}_left_depth.npy')):
            url = TA_BASE.format(env=env, lvl=lvl, kind=kind)
            z = RemoteZip(url, budget)
            for f in frames:
                name = pat.format(env=env, lvl=lvl, traj=traj, f=f)
                save(out / 'tartanair' / name, z.read(name), url, name)
        print(env, 'budget used', budget.state['bytes'])
    (ROOT / 'research_reset/manifests/real_samples_s3.json').write_text(json.dumps(manifest, indent=1))
    print('files', len(manifest['files']), 'sample bytes', sum(f['bytes'] for f in manifest['files']), 'network bytes', budget.state['bytes'])
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
